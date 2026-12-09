"""A same-sized PSD branch can represent physical levels or sampled XYZ."""

import logging
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import h5py
import numpy as np
from mpi4py import MPI

from lisatools.globalfit import midit_checkpoint

from lisatools.globalfit.engine import GeneralSetup
from lisatools.globalfit.run import GlobalFit


def identity(callback=None):
    setup = SimpleNamespace(data_t0=0.0, logger=logging.getLogger(__name__))
    GeneralSetup._resolve_deferred_noise_model(setup, {"xyz_covariance_fn": callback})
    return setup.noise_model_identity


def named(model_id):
    def covariance(settings, params):
        raise AssertionError("Opening a store should not evaluate the covariance")

    covariance.model_identity = model_id
    return covariance


class NamedXYZ:
    model_identity = "xyz-test-v1"

    def __call__(self, settings, params):
        from tests.test_psd_move_xyz import xyz
        return xyz(settings, params)


class TestSampledXYZRestart(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "chain.h5"
        self.general = SimpleNamespace(
            main_file_path=str(self.path), nwalkers=4, ntemps=1,
            domain_settings=None, midit_checkpoint=False,
        )
        self.run = SimpleNamespace(
            curr=SimpleNamespace(general_info=self.general),
            engine_info=SimpleNamespace(branch_names=["psd"], ndims={"psd": 2},
                                        nleaves_max={"psd": 1}, branch_backends=None,
                                        branch_states=None),
            comm=None, results_rank=None, logger=logging.getLogger(__name__),
        )

    def open(self, callback):
        self.general.noise_model_identity = identity(callback)
        return GlobalFit._open_run_backend(
            self.run, SimpleNamespace(sub_states={}),
            {"psd": SimpleNamespace(key_order=["x", "y"])},
        )

    def mark_sampled(self):
        # The restart gate only reads HDF metadata. Keep every test at ndim=2.
        with h5py.File(self.path, "r+") as store:
            store["global_fit"].attrs["iteration"] = 1

    def test_named_callback_resume_checks_model_and_kind(self):
        # Even a callback deliberately named after the physical model stays distinct.
        a = named("InstrumentNoise")
        self.open(a)
        self.mark_sampled()
        self.open(named("InstrumentNoise"))
        for callback in (named("different"), None, lambda *_: None):
            with self.subTest(callback=callback), self.assertRaises(ValueError):
                self.open(callback)

    def test_anonymous_store_is_fresh_only(self):
        callback = lambda *_: None
        self.open(callback)
        self.mark_sampled()
        for other in (callback, named("new-id"), None):
            with self.subTest(callback=other), self.assertRaises(ValueError):
                self.open(other)

    def test_legacy_physical_and_missing_identity(self):
        self.open(None)
        self.mark_sampled()
        for remove_record in (False, True):
            if remove_record:
                with h5py.File(self.path, "r+") as store:
                    del store["global_fit/noise_model_identity"]
            self.open(None)
            with self.assertRaisesRegex(ValueError, "instrument_component"):
                self.open(named("InstrumentNoise"))

    def test_unmarked_callback_store_is_refused_even_if_id_matches(self):
        callback = named("my-covariance-v1")
        self.open(callback)
        self.mark_sampled()
        with h5py.File(self.path, "r+") as store:
            del store["global_fit/noise_model_identity"].attrs["sampled_xyz"]
        with self.assertRaisesRegex(ValueError, "sampled_xyz"):
            self.open(callback)

    def test_invalid_model_id(self):
        for value in ("", "  ", 123):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "nonempty string"):
                identity(named(value))

    def make_fit(self, directory, past=None, checkpoint=False):
        from eryn.priors import ProbDistContainer, UniformDistribution
        from lisatools.domains import FDSettings
        from lisatools.globalfit.stock import erebor
        from lisatools.globalfit.stock.erebor.injections import UserDataProcessor

        samples = np.random.default_rng(4).normal(0, 1e-20, (3, 128))
        fd = FDSettings(65, 1 / 256, min_freq=4 / 256, max_freq=31 / 256, force_backend="cpu")

        fit = erebor.noise_only_lite(
            data_mode="synthetic", use_gpu=False, unequal_arm=False,
            nwalkers=4, num_iterations=1, Tobs=256., dt=2., nf=16, nt=8,
            min_freq=fd.min_freq, max_freq=fd.max_freq, domain_settings=fd,
            window_taper_wavelets=0, window_taper_duration=0., midit_checkpoint=checkpoint,
            file_store_dir=str(directory) + "/", past_file_for_start=past,
            make_diagnostic_plots=False, data_processor_class=UserDataProcessor,
            processor_init_kwargs={"data": samples, "dt": 2.},
            sensitivity_init_kwargs={"xyz_covariance_fn": NamedXYZ()},
        )
        fit.remove_branch("galfor")
        fit.psd.ndim, fit.psd.ntemps, fit.psd.num_prop_repeats = 1, 1, 1
        fit.psd.log_sampling = False
        fit.psd.priors = {"psd": ProbDistContainer({0: UniformDistribution(-0.2, 0.2)})}
        fit.general.psd_injection = [0.1]
        return fit

    def test_noise_only_resume_and_past_file_load_the_saved_row(self):
        directory = self.path.parent
        fit = self.make_fit(directory)
        fit.run(comm=MPI.COMM_SELF)
        saved_path = fit.general_info.main_file_path
        with h5py.File(saved_path) as store:
            saved_row = store["global_fit/chain/psd"][-1, 0]
        for fit in (self.make_fit(directory), self.make_fit(directory / "restart", saved_path)):
            curr = fit.build()
            gf = GlobalFit(curr, MPI.COMM_SELF)
            state = gf.load_info(curr.source_info["psd"].priors)
            np.testing.assert_array_equal(state.branches_coords["psd"], saved_row)

    def test_checkpoint_has_its_own_identity(self):
        self.addCleanup(midit_checkpoint.disarm)
        fit = self.make_fit(self.path.parent, checkpoint=True)
        fit.run(comm=MPI.COMM_SELF)
        gf = GlobalFit(fit, MPI.COMM_SELF)
        priors = fit.source_info["psd"].priors
        state = gf.load_info(priors)
        hdf_row = state.branches_coords["psd"].copy()
        # A same-iteration sidecar can contain progress after the last HDF row.
        state.branches_coords["psd"][:] = 0.175
        state.sub_states["psd"].coords[:] = 0.175
        self.assertTrue(midit_checkpoint.maybe_write(state, force=True))
        path = Path(midit_checkpoint.checkpoint_path(fit.general_info.main_file_path))
        payload = pickle.loads(path.read_bytes())
        model = payload["meta"]["noise_model_identity"]
        self.assertEqual(model["instrument_component"], NamedXYZ.model_identity)
        np.testing.assert_array_equal(gf.load_info(priors).branches_coords["psd"], 0.175)
        # A different named model, physical model or legacy unmarked sidecar
        # beside the same HDF must all fall back to the HDF's coordinates.
        for mismatched in (identity(named("other")), identity(None), None):
            if mismatched is None:
                del payload["meta"]["noise_model_identity"]
            else:
                payload["meta"]["noise_model_identity"] = mismatched
            path.write_bytes(pickle.dumps(payload))
            np.testing.assert_array_equal(gf.load_info(priors).branches_coords["psd"], hdf_row)
