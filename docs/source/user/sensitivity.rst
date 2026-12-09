Sensitivity Information
~~~~~~~~~~~~~~~~~~~~~~~~~~

The analytic sensitivity code is heavily based on an original code by Stas Babak, Antoine Petiteau for the LDC team.

The module has four layers: single-channel PSD classes (:class:`~lisatools.sensitivity.Sensitivity`
subclasses), sensitivity (covariance) matrices, the composite noise model of the global fit, and
the native XYZ backend. The 9-month and 12-month global-fit runs use the composite model
(:class:`~lisatools.sensitivity.CompositeSensitivityBackend`) on XYZ TDI 2.0 channels with the
unequal-arm instrument noise (:class:`~lisatools.sensitivity.UnequalArmInstrumentNoise`,
``UNEQUAL_ARM=1``) on the WDM domain (``WDM_PSD_METHOD=layer_calibrated``). The analytic
equal-arm curves and matrices below are the quick-study building blocks; the global-fit noise
model is the unequal-arm composite one.

References for noise models:
  * 'Proposal': LISA Consortium Proposal for L3 mission: LISA_L3_20170120 (https://atrium.in2p3.fr/13414ec1-c9ac-44b4-bace-7004468f684c)
  * 'SciRDv1': Science Requirement Document: ESA-L3-EST-SCI-RS-001 14/05/2018 (https://atrium.in2p3.fr/f5a78d3e-9e19-47a5-aa11-51c81d370f5f)
  * 'MRDv1': Mission Requirement Document: ESA-L3-EST-MIS-RS-001 08/12/2017
  * 'sangria': Model used for LDC2A data generation.

.. autofunction:: lisatools.sensitivity.get_sensitivity

.. autofunction:: lisatools.sensitivity.get_stock_sensitivity_options

.. autofunction:: lisatools.sensitivity.get_stock_sensitivity_matrix_options

.. autofunction:: lisatools.sensitivity.get_stock_sensitivity_from_str

.. autofunction:: lisatools.sensitivity.check_sensitivity

Sensitivity Matrix
---------------------
The sensitivity matrix is designed to house sensitivity information that will enter into the Likelihood function. 
It is a matrix because the 3 channels in LISA will be correlated. Therefore, in XYZ channels, this is a 3x3 matrix that includes correlated cross-terms between the channels. 
When working with AET channels (uncorrelated in idealized noise situations), then the sensitivity matrix will be an array of length 2 for AE or 3 for AET. 
The :func:`lisatools.diagnostic.inner_product` will adjust its computation based on the shape of the sensitivity matrix input. 
The user does not have to do anything special for this change to work. It happens under the hood.

.. autoclass:: lisatools.sensitivity.SensitivityMatrixBase
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.SensitivityMatrix
    :members:
    :show-inheritance:

Stock Sensitivity Matrices
******************************

.. autoclass:: lisatools.sensitivity.XYZ2SensitivityMatrix
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.XYZ1SensitivityMatrix
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.AET2SensitivityMatrix
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.AET1SensitivityMatrix
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.AE2SensitivityMatrix
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.AE1SensitivityMatrix
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.LISASensSensitivityMatrix
    :members:
    :show-inheritance:


Sensitivity Base Class
--------------------------

.. autoclass:: lisatools.sensitivity.Sensitivity
    :members:
    :show-inheritance:

Stock Sensitivity Models
*************************

.. autoclass:: lisatools.sensitivity.LISASens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.CornishLISASens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.FlatPSDFunction
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.X1TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.Y1TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.Z1TDISens
    :members:
    :show-inheritance:  

.. autoclass:: lisatools.sensitivity.XY1TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.YZ1TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.ZX1TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.A1TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.E1TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.T1TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.X2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.Y2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.Z2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.XY2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.YZ2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.ZX2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.A2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.E2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.T2TDISens
    :members:
    :show-inheritance:

Unequal-arm TDI 2.0 elements
*****************************

The XYZ TDI 2.0 covariance elements for six independent link light travel times (the
production instrument model, through :class:`~lisatools.sensitivity.UnequalArmInstrumentNoise`).

.. autoclass:: lisatools.sensitivity.UnequalArmXX2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.UnequalArmYY2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.UnequalArmZZ2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.UnequalArmXY2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.UnequalArmXZ2TDISens
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.UnequalArmYZ2TDISens
    :members:
    :show-inheritance:

Composite Noise Model (global fit)
------------------------------------

A :class:`~lisatools.sensitivity.CompositeSensitivityMatrix` sums noise components: the
instrument (:class:`~lisatools.sensitivity.UnequalArmInstrumentNoise` with its
:class:`~lisatools.sensitivity.LinkDelayTable` in production), the galactic foreground
(:class:`~lisatools.sensitivity.GalacticForeground`, optionally time-modulated by
:class:`~lisatools.sensitivity.GalForTimeModulation`), an optional
:class:`~lisatools.sensitivity.SGWB` and the tabulated
:class:`~lisatools.sensitivity.MojitoNoiseEstimates`.
:class:`~lisatools.sensitivity.CompositeSensitivityBackend` builds one such matrix per walker
from the sampled ``psd`` and ``galfor`` parameters.

For a noise-only FD fit, set ``fit.general.sensitivity_init_kwargs["xyz_covariance_fn"]``
to a callable (initialize the kwargs dict if needed). Configure the existing ``psd``
branch with the real-valued dimensions, prior and optional transform for that model.
Sampled XYZ supports the ``psd``, ``galfor`` and ``sgwb`` branches. The compiled
FD Galactic-binary likelihood uses only the real part of the precision matrix.
To resume a sampled run, give the callable a nonempty string ``model_identity``
that identifies its covariance model and parameterization. Change the identifier
when the meaning of a stored row changes. An anonymous callable can start a fresh run.

The callable receives ``(settings, params)``, one transformed row at a time, and returns
a physical one-sided XYZ spectral matrix of shape ``(3, 3, settings.N_active)`` on
``settings.f_arr``. Entry ``[i, j, k]`` uses the convention :math:`E[z_i z_j^*]`.
This supplies the instrument term. Include foreground, SGWB or extra components
only for noise contributions outside that matrix. Each bin must be finite,
Hermitian and positive definite. A proposal outside that support scores
:math:`-\infty`; a wrong array shape raises a configuration error.

Stationary LogPSplinePSD noise
^^^^^^^^^^^^^^^^^^^^^^^^^^

Install the optional ``logpspline`` extra and enable JAX float64
(``JAX_ENABLE_X64=true``). For an FD ``erebor.noise_only_lite`` fit with
user-supplied XYZ data, set up its existing PSD move before building::

    from log_psplines import StationaryConfig, TimeSeries
    from lisatools.logpspline_xyz import StationaryLogPSplineXYZ

    # fd is the FDSettings for the data, excluding DC and Nyquist.
    config = StationaryConfig(fmin=fd.f_arr[0], fmax=fd.f_arr[-1],
                              wishart_floor_fraction=1e-3)
    spline = StationaryLogPSplineXYZ(TimeSeries(xyz.T, t=times), config, fd)
    fit.remove_branch("galfor")  # the spline describes the total noise here
    spline.install(fit, fd)
    fit.run()

The grid must match every active Erebor bin. A fresh run starts near the
library's empirical spline coefficients. Eryn stores the sampled ``psd`` rows.
Pass a stored row to ``spline.spectral_density(row)`` to recover a one-sided
``(frequency, X/Y/Z, X/Y/Z)`` matrix in the original data units. Recreate the
spline from the same XYZ series and config to interpret a saved chain.
The stock monitor reports chain health for this model. Use the HDF chain
for spline coordinates. The stock L3C stochastic export expects link-noise
levels.

Eryn proposes noise updates using the walkers on each rank. With enough local
walkers to span the sampled parameters, the default is a stretch move. Smaller
blocks use a symmetric Gaussian step along a randomly chosen coordinate with
a fixed width. The PSD move scores the full complex likelihood and publishes
the accepted cold covariance.

Use the spline for noise-only fits. Before enabling joint source fitting,
the source move must reproduce the complex Gaussian likelihood when an
imaginary cross-spectrum changes sign, and a noise update must preserve the
active source prior in the stored joint posterior. The current FD Galactic-binary
scorer drops the imaginary cross terms, and the noise move writes only the
noise-branch priors. Native Eryn NUTS would also need gradients of the
walker's current likelihood and spline prior.

.. autoclass:: lisatools.sensitivity.SensitivityBackendBase
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.CompositeSensitivityBackend
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.CompositeSensitivityMatrix
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.MojitoNoiseSensitivityMatrix
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.NoiseComponent
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.SeparableComponent
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.InstrumentNoise
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.UnequalArmInstrumentNoise
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.LinkDelayTable
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.GalacticForeground
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.GalForTimeModulation
    :members:
    :show-inheritance:

.. autodata:: lisatools.sensitivity.GALFOR_MODULATION_TABLE

.. autofunction:: lisatools.sensitivity.packaged_galfor_modulation_path

.. autofunction:: lisatools.sensitivity.modulation_from_elements

.. autoclass:: lisatools.sensitivity.SGWB
    :members:
    :show-inheritance:

.. autoclass:: lisatools.sensitivity.MojitoNoiseEstimates
    :members:
    :show-inheritance:

.. autofunction:: lisatools.sensitivity.estimate_noise_params_from_file

.. autofunction:: lisatools.sensitivity.tdi_generation_from_channel

Native XYZ Backend
----------------------

An alternative ``sensitivity_backend`` computed by the C++/CUDA ``SensitivityMatrixWrap``
kernel; the production runs use :class:`~lisatools.sensitivity.CompositeSensitivityBackend`.

.. autoclass:: lisatools.sensitivity.XYZSensitivityBackend
    :members:
    :show-inheritance:

Synthetic Noise Generation
-----------------------------

Time-domain noise and foreground realizations, used by the stock fits' synthetic data streams
(:mod:`lisatools.globalfit.preprocessing`, :mod:`lisatools.globalfit.stock.erebor.injections`).
The instrument-noise draw uses the equal-arm :class:`~lisatools.sensitivity.InstrumentNoise`
covariance.

.. autofunction:: lisatools.sensitivity.generate_correlated_instrument_noise_td

.. autofunction:: lisatools.sensitivity.generate_foreground_td

.. autofunction:: lisatools.sensitivity.annual_amplitude_envelope

.. autofunction:: lisatools.sensitivity.annual_modulation_matrix
