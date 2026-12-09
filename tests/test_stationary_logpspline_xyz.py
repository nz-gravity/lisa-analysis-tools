"""Stationary spline coordinates, physical XYZ units and the live FD target."""

from dataclasses import replace

import numpy as np
import pytest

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


def test_physical_initial_covariance_and_grid(xyz):
    ts, config, fd = xyz
    spline = StationaryLogPSplineXYZ(ts, config, fd)
    data = preprocess_to_freq_domain(ts, config)
    _, components = prepare_model(data, config)
    # The library's reconstructed posterior is the reference for column order,
    # cross-spectrum phase, and restoring each pair's physical channel units.
    posterior = xr.Dataset({
        "weights_" + key.name: (
            ("chain", "draw", "k_" + key.name),
            np.asarray(components.component(key).weights)[None, None],
        ) for key in components.expected_component_order
    })
    truth = reconstruct_stationary_spectrum(posterior, components, data).values[0, 0]
    assert np.max(np.abs(truth[:, 1, 0].imag)) > 1e-41
    np.testing.assert_allclose(spline.spectral_density(spline.initial), truth,
                               rtol=1e-11, atol=1e-53)
    shifted = FDSettings(fd.N, fd.df, min_freq=fd.min_freq + fd.df,
                         max_freq=fd.max_freq + fd.df, force_backend="cpu")
    with pytest.raises(ValueError, match="active Erebor frequencies"):
        StationaryLogPSplineXYZ(ts, config, shifted)


def test_noise_only_lite_stores_live_spline_likelihood(xyz, tmp_path):
    import h5py
    from mpi4py import MPI

    from lisatools.globalfit.stock import erebor
    from lisatools.globalfit.stock.erebor.injections import UserDataProcessor

    ts, config, fd = xyz
    spline = StationaryLogPSplineXYZ(ts, config, fd)
    dt = 1 / ts.fs
    fit = erebor.noise_only_lite(
        data_mode="synthetic", use_gpu=False, joint_noise_move=False, unequal_arm=False,
        Tobs=len(ts.t) * dt, dt=dt, nf=16, nt=8, min_freq=fd.min_freq, max_freq=fd.max_freq,
        window_taper_wavelets=0, window_taper_duration=0.0,
        nwalkers=2 * spline.initial.size, num_iterations=2, random_seed=72,
        midit_checkpoint=False, file_store_dir=str(tmp_path) + "/",
        make_diagnostic_plots=False, data_processor_class=UserDataProcessor,
        processor_init_kwargs={"data": ts.data.T, "dt": dt},
    )
    fit.remove_branch("galfor")
    spline.install(fit, fd)
    fit.psd.ntemps = 1
    fit.psd.num_prop_repeats = 1
    fit.run(comm=MPI.COMM_SELF)

    with h5py.File(fit.general_info.main_file_path) as store:
        assert store["global_fit/noise_model_identity"].attrs["instrument_component"] == spline.model_identity
        rows = store["global_fit/chain/psd"][:, 0, 0, :, 0, :]
        scores = store["global_fit/log_like"][:, 0, 0, :]
    assert len(rows) == 2
    moved = np.flatnonzero(np.any(rows[1] != rows[0], axis=-1))
    assert moved.size
    w = moved[0]
    assert scores[0, w] != scores[1, w]
    residual = (dt * np.fft.rfft(ts.data, axis=0))[fd.active_slice]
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
