# Step 1. Import packages.
import numpy as np
from eryn.prior import uniform_dist
from lisatools.globalfit.stock import erebor
from lisatools.globalfit.stock.erebor.injections import SyntheticNoiseProcessingStep

# Step 2. Set the 10-day observation (10 one-day segments at 0.1 Hz), the injected noise amplitudes, our own parameters with priors, and the constants.
T_seg = 1 * 86400
N_seg = 10
fs = 0.1
N_acc = 3e-15
delta_x = 15e-12
parameters = {'N_acc': uniform_dist(1e-15, 2e-13), 'delta_x': uniform_dist(6e-12, 2e-10)}
L = 2.5e9
c = 299792458.0

# Step 3. Our own PSD model (the 3x3 TDI-2 XYZ noise PSD matrix as a function of the parameters (N_acc, delta_x) and frequency) and our own likelihood (Whittle on the data (3, Nf, Nt), where every data point at frequency f has covariance PSD(f) / 2).
def PSDmodel(parameters, frequency):
    f = frequency
    x = 2 * np.pi * f * L / c
    S_oms = parameters[1] ** 2 * (1 + (2e-3 / f) ** 4) * (2 * np.pi * f / c) ** 2
    S_acc = parameters[0] ** 2 * (1 + (0.4e-3 / f) ** 2) * (1 + (f / 8e-3) ** 4) / (2 * np.pi * f * c) ** 2
    S_XX = 64 * np.sin(x) ** 2 * np.sin(2 * x) ** 2 * (S_oms + (3 + np.cos(2 * x)) * S_acc)
    S_XY = -16 * np.sin(x) * np.sin(2 * x) ** 3 * (S_oms + 4 * S_acc)
    return np.array([[S_XX, S_XY, S_XY], [S_XY, S_XX, S_XY], [S_XY, S_XY, S_XX]])
def likelihood(data, frequency, PSD):
    C = np.moveaxis(PSD, (0, 1), (1, 2)) / 2
    quad = np.einsum('aft,fab,bft->', data, np.linalg.inv(C), data)
    return -0.5 * quad - 0.5 * data.shape[2] * np.sum(np.linalg.slogdet(C)[1])

# Step 4. Simulate instrument noise only and set up the noise fit with flexible=True.
fit = erebor.noise_only(
    flexible=True, PSDmodel=PSDmodel, parameters=parameters, likelihood=likelihood,
    use_gpu=True, dt=1 / fs, nf=round(T_seg * fs), nt=N_seg, nwalkers=8, num_iterations=500, file_store_dir='result', base_file_name='noise10d_flexible',
    make_diagnostic_plots=False, midit_checkpoint=False,
    data_processor_class=SyntheticNoiseProcessingStep,
    processor_init_kwargs=dict(Tobs=T_seg * N_seg, dt=1 / fs, psd_injection=[delta_x, N_acc]),
)
fit.psd.ntemps = 1
fit.psd.betas = np.array([1.0])
fit.build()

# Step 5. Sample our own parameters with PSDMove.
fit.run()

# Step 6. Print the posterior quantiles from the chain stored in the h5 file.
chain = fit.backend.get_chain()['psd'][125:, 0, :, 0, :].reshape(-1, 2)
print('5/50/95% quantiles of (N_acc, delta_x):', np.quantile(chain, [0.05, 0.5, 0.95], axis=0), 'truth:', [N_acc, delta_x])
