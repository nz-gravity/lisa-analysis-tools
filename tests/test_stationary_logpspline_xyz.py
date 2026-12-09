"""Stationary spline coordinates, physical XYZ units and the live FD target."""

from copy import deepcopy
from dataclasses import replace
import pickle

import numpy as np
import pytest
from scipy.stats import halfnorm, norm

pytest.importorskip("log_psplines")
from log_psplines import StationaryConfig, TimeSeries
from log_psplines.inference.model import prepare_model
from log_psplines.models.reconstruction import reconstruct_stationary_spectrum
from log_psplines.preprocessing.spectral import preprocess_to_freq_domain
import xarray as xr

from lisatools.domains import FDSettings
from lisatools.logpspline_xyz import StationaryLogPSplineXYZ


@pytest.fixture
def xyz():
    # A one-sample lag gives the XY cross spectrum a nonzero imaginary part.
    n, dt = 128, 2.0
    x, y, z = np.random.default_rng(17).normal(size=(3, n))
    samples = 1e-20 * np.array([x, 1.5 * y + np.roll(x, 1), 3 * z - x])
    ts = TimeSeries(samples.T, t=dt * np.arange(n))
    df = 1 / (n * dt)
    band = dict(min_freq=4 * df, max_freq=31 * df)
    fd = FDSettings(n // 2 + 1, df, **band, force_backend="cpu")
    config = StationaryConfig(n_knots=4, fmin=band["min_freq"], fmax=band["max_freq"],
                              wishart_floor_fraction=1e-3, knot_kwargs={"method": "uniform"})
    import jax

    with jax.enable_x64():
        yield ts, config, fd


def test_physical_covariance_and_grid(xyz):
    ts, config, fd = xyz
    spline = StationaryLogPSplineXYZ(ts, config, fd)
    data = preprocess_to_freq_domain(ts, config)
    _, components = prepare_model(data, config)
    # The library's reconstructed posterior is the reference for column order,
    # cross-spectrum phase, and restoring each pair's physical channel units.
    rng = np.random.default_rng(49)
    draws, off_pilot = {}, []
    for key in components.expected_component_order:
        component = components.component(key)
        initial = np.asarray(component.weights)
        weights = initial + rng.normal(scale=0.2, size=initial.size)
        sigma = rng.uniform(0.4, 1.5)
        off_pilot.append(sigma)
        off_pilot.extend(np.linalg.cholesky(component.penalty_matrix).T @ weights / sigma)
        draws["weights_" + key.name] = (
            ("chain", "draw", "k_" + key.name), np.stack([initial, weights])[None],
        )
    truth = reconstruct_stationary_spectrum(xr.Dataset(draws), components, data).values[0]
    assert np.max(np.abs(truth[:, :, 1, 0].imag)) > 1e-41
    for row, expected in zip((spline.initial, off_pilot), truth):
        np.testing.assert_allclose(spline.spectral_density(row), expected,
                                   rtol=1e-11, atol=1e-53)
    shifted = FDSettings(fd.N, fd.df, min_freq=fd.min_freq + fd.df,
                         max_freq=fd.max_freq + fd.df, force_backend="cpu")
    with pytest.raises(ValueError, match="active Erebor frequencies"):
        StationaryLogPSplineXYZ(ts, config, shifted)
    with pytest.raises(ValueError, match="active Erebor frequencies"):
        spline(shifted, spline.initial)


def test_walkers_share_prepared_design(xyz):
    from lisatools.sensitivity import CompositeSensitivityBackend

    ts, config, fd = xyz
    spline = StationaryLogPSplineXYZ(ts, config, fd)
    matrix = CompositeSensitivityBackend(fd, xyz_covariance_fn=spline)("walker", spline.initial)
    other = deepcopy(matrix)
    assert not np.shares_memory(matrix.components[0].params, other.components[0].params)
    assert not np.shares_memory(matrix.sens_mat, other.sens_mat)
    assert other.components[0].covariance_fn.blocks is spline.blocks
    restored = pickle.loads(pickle.dumps(spline))
    assert all(not design.flags.writeable for _, _, design in restored.blocks)
    np.testing.assert_array_equal(restored(fd, spline.initial), spline(fd, spline.initial))


def noise_fit(ts, fd, tmp_path, nwalkers):
    from lisatools.globalfit.stock import erebor
    from lisatools.globalfit.stock.erebor.injections import UserDataProcessor

    dt = 1 / ts.fs
    return erebor.noise_only_lite(
        data_mode="synthetic", use_gpu=False, joint_noise_move=False, unequal_arm=False,
        Tobs=len(ts.t) * dt, dt=dt, nf=16, nt=8, min_freq=fd.min_freq, max_freq=fd.max_freq,
        window_taper_wavelets=0, window_taper_duration=0.0,
        nwalkers=nwalkers, num_iterations=2, random_seed=72,
        midit_checkpoint=False, file_store_dir=str(tmp_path) + "/",
        make_diagnostic_plots=False, data_processor_class=UserDataProcessor,
        processor_init_kwargs={"data": ts.data.T, "dt": dt},
    )


def test_spline_rejects_source_branch_added_after_install(xyz, tmp_path):
    from mpi4py import MPI

    ts, config, fd = xyz
    spline = StationaryLogPSplineXYZ(ts, config, fd)
    fit = noise_fit(ts, fd, tmp_path, 1)
    spline.install(fit, fd)
    fit.add_branch("line", ndim=1, priors={0: norm()})
    with pytest.raises(ValueError, match="noise-only.*line"):
        spline.install(fit, fd)
    with pytest.raises(ValueError, match="noise-only.*line"):
        fit.run(comm=MPI.COMM_SELF)


@pytest.mark.parametrize("wide_ensemble", [False, True], ids=["one_walker", "stretch"])
def test_noise_only_lite_stores_live_spline_likelihood(xyz, tmp_path, wide_ensemble):
    import h5py
    from mpi4py import MPI

    ts, config, fd = xyz
    spline = StationaryLogPSplineXYZ(ts, config, fd)
    fit = noise_fit(ts, fd, tmp_path, 2 * spline.initial.size if wide_ensemble else 1)
    fit.remove_branch("galfor")
    spline.install(fit, fd)
    fit.psd.ntemps = 1
    fit.psd.num_prop_repeats = 1 if wide_ensemble else 8
    fit.run(comm=MPI.COMM_SELF)

    with h5py.File(fit.general_info.main_file_path) as store:
        assert store["global_fit/noise_model_identity"].attrs["instrument_component"] == spline.model_identity
        rows = store["global_fit/chain/psd"][:, 0, 0, :, 0, :]
        scores = store["global_fit/log_like"][:, 0, 0, :]
        log_prior = store["global_fit/log_prior"][:, 0, 0, :]
        np.testing.assert_array_equal(store["global_fit/sub_backend/psd/betas"][...], 1.0)
    scales = np.zeros(spline.initial.size, dtype=bool)
    scales[[start for start, _, _ in spline.blocks]] = True
    expected_prior = halfnorm.logpdf(rows[..., scales], scale=config.roughness_scale).sum(-1)
    expected_prior += norm.logpdf(rows[..., ~scales]).sum(-1)
    np.testing.assert_allclose(log_prior, expected_prior)
    assert len(rows) == 2
    moved = np.flatnonzero(np.any(rows[1] != rows[0], axis=-1))
    assert moved.size
    w = moved[0]
    assert scores[0, w] != scores[1, w]
    residual = (np.fft.rfft(ts.data, axis=0) / ts.fs)[fd.active_slice]
    for row, score in zip(rows[:, w], scores[:, w]):
        cov = spline.spectral_density(row)
        solved = np.linalg.solve(cov, residual[..., None])[..., 0]
        expected = -2 * fd.df * np.vdot(residual, solved).real - np.linalg.slogdet(cov)[1].sum()
        np.testing.assert_allclose(score, expected, rtol=1e-10)

    # Equal-sized chains cannot be resumed with a different smoothing prior.
    fit.reset_build()
    changed = StationaryLogPSplineXYZ(ts, replace(config, roughness_scale=0.5), fd)
    changed.install(fit, fd)
    with pytest.raises(ValueError, match="instrument_component"):
        fit.run(comm=MPI.COMM_SELF)
