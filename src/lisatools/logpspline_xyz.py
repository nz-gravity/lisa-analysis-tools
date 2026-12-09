"""Stationary LogPSplinePSD coefficients for Erebor's XYZ covariance move."""

from hashlib import sha256

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import halfnorm, norm

from .domains import FDSettings
from .utils.utility import asnumpy


class StationaryLogPSplineXYZ:
    """Prepare a stationary spline on the active positive Fourier frequencies.

    Supply a LogPSplinePSD TimeSeries (columns X, Y, Z) and StationaryConfig.
    Eryn samples one roughness scale and standard-normal coefficients per
    spline. For precision penalty P = L L.T, physical weights are
    sigma * L**(-T) z. This samples the library's full Gaussian model,
    including the complex cross spectra, conditional on Erebor's residual.
    """

    def __init__(self, timeseries, config, settings):
        from log_psplines import SpectralMatrix
        from log_psplines.inference.model import prepare_model
        from log_psplines.preprocessing.spectral import preprocess_to_freq_domain

        if timeseries.p != 3 or not isinstance(settings, FDSettings):
            raise ValueError("Stationary XYZ requires three channels and FDSettings")
        if not (0 < settings.ind_min <= settings.ind_max < settings.N - 1):
            raise ValueError("Select interior Fourier bins, excluding DC and Nyquist")
        data = preprocess_to_freq_domain(timeseries, config)
        self.frequency = np.asarray(data.freq)
        self._check_grid(settings)
        _, model = prepare_model(data, config)
        self.matrix = SpectralMatrix(3)
        self.scale = np.outer(data.channel_stds, data.channel_stds)
        self.blocks = []
        self.priors = {}
        normal = norm()
        smoothing = halfnorm(scale=config.roughness_scale)
        # A stored row is meaningful only in this basis, prior and unit system.
        identity = sha256(b"LogPSplinePSD/XYZ/noncentered/v1")
        identity.update(self.frequency.tobytes())
        identity.update(self.scale.tobytes())
        identity.update(np.float64(config.roughness_scale).tobytes())
        initial = []
        for key in model.expected_component_order:
            component = model.component(key)
            chol = np.linalg.cholesky(component.penalty_matrix)
            design = solve_triangular(chol, np.asarray(component.basis).T, lower=True).T
            start = len(initial)
            stop = start + 1 + design.shape[1]
            self.blocks.append((start, stop, design))
            identity.update(key.name.encode())
            identity.update(design.tobytes())
            self.priors["sigma_" + key.name] = smoothing
            for i in range(design.shape[1]):
                self.priors[f"z_{key.name}_{i}"] = normal
            initial.append(config.roughness_scale)
            initial.extend((chol.T @ component.weights) / config.roughness_scale)
        self.initial = np.asarray(initial, dtype=float)
        self.model_identity = "LogPSplinePSD-XYZ:" + identity.hexdigest()

    def install(self, fit, settings):
        """Configure the existing psd branch of an unbuilt FD Erebor fit."""
        from eryn.priors import ProbDistContainer

        if fit.built:
            raise ValueError("Install the spline before building Erebor")
        if "psd" not in fit.branches:
            raise ValueError("Keep Erebor's psd branch to sample the spline")
        self._check_grid(settings)
        fit.general.domain_settings = settings
        fit.general.likelihood_source_only = False
        fit.general.sensitivity_init_kwargs = dict(
            fit.general.sensitivity_init_kwargs or {}, xyz_covariance_fn=self
        )
        fit.psd.ndim = self.initial.size
        # A stretch ensemble of this width is confined to a strict affine subspace.
        if fit.psd.inner_move_kind is None and fit.general.nwalkers <= fit.psd.ndim:
            fit.psd.inner_move_kind = "eigen"
        fit.psd.log_sampling = False
        fit.psd.transform = None
        fit.psd.priors = {"psd": ProbDistContainer(self.priors)}
        fit.psd.start_coords = self.initial
        fit.psd.injection = None

    def _check_grid(self, settings):
        target = asnumpy(settings.f_arr)
        if target.shape != self.frequency.shape or not np.allclose(
            target, self.frequency, rtol=8 * np.finfo(float).eps, atol=0
        ):
            raise ValueError("LogPSplinePSD must use the active Erebor frequencies in Hz")

    def spectral_density(self, params):
        """Return physical one-sided S_ij = E[X_i conj(X_j)] on each bin."""
        params = np.asarray(params)
        if params.shape != self.initial.shape:
            raise ValueError(f"Expected one spline row of shape {self.initial.shape}")
        fields = [
            params[start] * (design @ params[start + 1 : stop])
            for start, stop, design in self.blocks
        ]
        # SpectralComponents orders the three diagonals, lower real, lower imag.
        log_variance, real, imag = np.split(np.stack(fields, axis=-1), 3, axis=-1)
        return self.scale * self.matrix(log_variance, real, imag)

    def __call__(self, settings, params):
        self._check_grid(settings)
        return np.moveaxis(self.spectral_density(params), 0, -1)
