"""A pinned foreground survives proposal scoring and publication without a branch."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from eryn.priors import ProbDistContainer, UniformDistribution
from mpi4py import MPI

from lisatools.domains import FDSettings
from lisatools.globalfit.recipe import build_noise_moves
from lisatools.globalfit.run import GlobalFit
from lisatools.globalfit.stock import erebor
from lisatools.globalfit.stock.erebor.injections import UserDataProcessor
from tests.test_psd_move_xyz import xyz


def test_rejected_xyz_move_preserves_pinned_foreground(tmp_path):
    band = dict(min_freq=0.002, max_freq=0.012)
    fit = erebor.noise_only(
        nwalkers=4, use_gpu=False, data_mode="synthetic", nf=32, nt=64, dt=5.0,
        file_store_dir=str(tmp_path), domain_settings=FDSettings.make_factory(**band),
        data_processor_class=UserDataProcessor,
        processor_init_kwargs=dict(data=np.random.default_rng(2).normal(0, 1e-20, (3, 2048)), dt=5.0),
        sensitivity_init_kwargs=dict(xyz_covariance_fn=xyz), **band,
    )
    fit.remove_branch("galfor")
    fit.general.fixed_psd_kwargs = dict(galfor_params=fit.general.galfor_injection)
    fit.general.psd_injection = [0.1]
    fit.psd.ndim = fit.psd.ntemps = 1
    fit.psd.priors = {"psd": ProbDistContainer({0: UniformDistribution(-0.2, 0.2)})}
    curr = fit.build()
    runner = GlobalFit(curr, MPI.COMM_SELF)
    priors = curr.source_info["psd"].priors
    state = runner.load_info(priors)
    acs = runner.setup_acs(state)
    _, move = build_noise_moves(
        curr.engine_info, curr, acs, priors, sampled_branches=["psd"], num_repeats=1
    )
    model = SimpleNamespace(analysis_container_arr=acs, map_fn=map, random=np.random.RandomState(19))
    original = state.branches_coords["psd"].copy()
    packed = acs.linear_psd_arr[0].copy()
    initial = acs.likelihood().copy()
    state.log_like = initial[None].copy()
    state.log_prior = move.compute_log_prior(state.branches_coords)
    np.testing.assert_allclose(
        move.compute_psd_rows(np.arange(len(acs)), original[0, :, 0], None, None),
        initial, rtol=0, atol=1e-9,
    )

    def rejected(sample, *args, **kwargs):
        coords = sample["psd"]
        return {"psd": -coords}, np.full(coords.shape[:2], -np.inf)

    with patch.object(move, "get_proposal", rejected):
        updated, accepted = move.propose(model, state)
    assert not accepted.any()
    np.testing.assert_array_equal(updated.branches_coords["psd"], original)
    np.testing.assert_array_equal(acs.linear_psd_arr[0], packed)
    np.testing.assert_allclose(updated.log_like[0], initial, rtol=0, atol=1e-9)
