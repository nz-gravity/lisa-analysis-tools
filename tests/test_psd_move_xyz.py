"""Full complex XYZ proposals through PSDMove's FD likelihood and Eryn update."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from eryn.moves.tempering import TemperatureControl
from eryn.priors import ProbDistContainer, UniformDistribution
from eryn.state import BranchSupplemental

from lisatools.analysiscontainer import AnalysisContainer, AnalysisContainerArray
from lisatools.domains import FDSettings, FDSignal
from lisatools.globalfit.moves.psdmove import PSDMove
from lisatools.globalfit.state import GFState, ModuleSubState
from lisatools.sensitivity import CompositeSensitivityBackend, InvalidXYZCovariance


def xyz(settings, params):
    # A frequency-dependent covariance with fixed auto-spectra. Only XY moves.
    matrix = np.tile(np.eye(3, dtype=complex)[:, :, None], (1, 1, settings.N_active))
    matrix[0, 1] = 0.1 + 1j * params[0] * (1 + settings.f_arr)
    matrix[0, 2], matrix[1, 2] = 0.07j, -0.06j
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        matrix[j, i] = matrix[i, j].conj()
    return 1e-40 * matrix


class SampledXYZTest(unittest.TestCase):
    def setUp(self):
        self.settings = FDSettings(N=12, df=0.05, min_freq=0.1, max_freq=0.4)
        self.backend = CompositeSensitivityBackend(self.settings, xyz_covariance_fn=xyz)
        self.rows = np.array([-0.30, -0.12, 0.12, 0.30])
        rng = np.random.default_rng(411)
        shape = (len(self.rows), 3, self.settings.N_active)
        self.data = 1e-20 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
        self.acs = AnalysisContainerArray(
            [
                AnalysisContainer(
                    FDSignal(r.copy(), self.settings), self.backend(str(w), [p])
                )
                for w, (p, r) in enumerate(zip(self.rows, self.data))
            ]
        )
        self.move = PSDMove(
            self.acs,
            {"psd": ProbDistContainer({0: UniformDistribution(-3.0, 3.0)})},
            sensitivity_backend=self.backend,
            sampled_branches=["psd"],
            temperature_control=TemperatureControl(1, len(self.rows), ntemps=1),
            permute_every=0,
            live_dangerously=True,
            name="sampled XYZ",
        )

    def reference(self, walker, p):
        covariance = np.moveaxis(xyz(self.settings, [p]), -1, 0)
        r = self.data[walker].T
        solved = np.linalg.solve(covariance, r[..., None])[..., 0]
        return (
            -2 * self.settings.df * np.vdot(r, solved).real
            - np.linalg.slogdet(covariance)[1].sum()
        )

    def test_cross_spectrum_changes_likelihood_and_trials_are_isolated(self):
        # Opposite imaginary XY has the same diagonal and determinant. The scores
        # distinguish the sign only if the complex quadratic form reaches the move.
        proposals = np.stack([self.rows, -self.rows, self.rows + 0.05])
        proposals[2, 1] = 2.0  # indefinite, inside the parameter prior
        coords = {"psd": proposals[:, :, None, None]}
        walkers = np.broadcast_to(np.arange(len(self.rows)), proposals.shape)
        supps = BranchSupplemental({"walker_inds": walkers}, base_shape=proposals.shape)
        packed = self.acs.linear_psd_arr[0].copy()
        previous = [ac.sens_mat for ac in self.acs.flatten()]
        scores, _ = self.move.compute_log_like(coords, supps=supps)
        for (t, w), p in np.ndenumerate(proposals):
            if (t, w) == (2, 1):
                self.assertEqual(scores[t, w], -np.inf)
            else:
                self.assertAlmostEqual(scores[t, w], self.reference(w, p), places=10)
        self.assertTrue(np.all(np.abs(scores[0] - scores[1]) > 1e-6))
        np.testing.assert_array_equal(self.acs.linear_psd_arr[0], packed)
        for ac, old in zip(self.acs.flatten(), previous):
            self.assertIs(ac.sens_mat, old)
        np.testing.assert_allclose(self.acs.likelihood(), scores[0])

    def test_eryn_publishes_only_accepted_cold_rows(self):
        coords = {"psd": self.rows[None, :, None, None].copy()}
        state = GFState(coords, copy=True, sub_state_bases={"psd": ModuleSubState})
        state.sub_states["psd"].initialize_tempered(
            *coords["psd"].shape, coords=coords["psd"]
        )
        state.log_prior = self.move.compute_log_prior(coords)
        state.log_like = self.acs.likelihood()[None, :].copy()
        before = state.log_like.copy()
        model = SimpleNamespace(
            analysis_container_arr=self.acs,
            map_fn=map,
            random=np.random.RandomState(59),
        )

        packed = self.acs.linear_psd_arr[0].copy()
        with self.assertRaisesRegex(ValueError, "invalid XYZ covariance"):
            self.move.forced_noise_step(model, state, {"psd": [0.85]})
        np.testing.assert_array_equal(self.acs.linear_psd_arr[0], packed)

        def propose(sample, *args, **kwargs):
            p = sample["psd"]
            # Deterministic draws and Hastings factors. Eryn makes the decisions.
            return {"psd": -p}, np.where(p[:, :, 0, 0] > 0, 100.0, -100.0)

        with patch.object(self.move, "get_proposal", propose):
            updated, accepted = self.move.propose(model, state)
        expected = -np.abs(self.rows)
        np.testing.assert_array_equal(accepted[0], self.rows > 0)
        np.testing.assert_array_equal(updated.branches_coords["psd"].ravel(), expected)
        np.testing.assert_array_equal(state.branches_coords["psd"].ravel(), self.rows)
        np.testing.assert_array_equal(state.log_like, before)
        np.testing.assert_array_equal(state.sub_states["psd"].coords.ravel(), self.rows)
        np.testing.assert_array_equal(
            updated.sub_states["psd"].coords.ravel(), expected
        )
        for w, p in enumerate(expected):
            matrix = self.acs[w].sens_mat
            np.testing.assert_array_equal(matrix.sens_mat, xyz(self.settings, [p]))
            np.testing.assert_array_equal(
                matrix.sens_mat, matrix.sens_mat.swapaxes(0, 1).conj()
            )
            self.assertTrue(
                np.all(np.linalg.eigvalsh(np.moveaxis(matrix.sens_mat, -1, 0)) > 0)
            )
            self.assertAlmostEqual(
                updated.log_like[0, w], self.reference(w, p), places=10
            )
        np.testing.assert_allclose(self.acs.likelihood(), updated.log_like[0])

    def test_invalid_matrices_and_layout(self):
        matrix = xyz(self.settings, [0.1])
        self.backend.xyz_covariance_fn = lambda settings, params: matrix
        for value in [np.nan, np.inf, 1e-40j]:
            with self.subTest(value=value):
                matrix[0, 1, 0] = value
                with self.assertRaises(InvalidXYZCovariance):
                    self.backend("walker", [0])
        matrix = matrix.T
        with self.assertRaisesRegex(ValueError, "shape|Expected"):
            self.backend("walker", [0])

    def test_nonhermitian_additive_component_rejects_the_trial(self):
        extra = np.zeros_like(xyz(self.settings, [0.1]))
        extra[0, 1] = 1e-41j  # Cholesky alone would ignore this upper triangle.
        self.backend.extra_components.append(SimpleNamespace(covariance=lambda settings: extra))
        packed = self.acs.linear_psd_arr[0].copy()
        scores = self.move.compute_psd_rows(np.arange(4), self.rows[:, None], None, None)
        np.testing.assert_array_equal(scores, np.full(4, -np.inf))
        np.testing.assert_array_equal(self.acs.linear_psd_arr[0], packed)
        with self.assertRaisesRegex(InvalidXYZCovariance, "Hermitian"):
            self.backend.matrix_from_params("cached", None, fixed_covariances={"psd": xyz(self.settings, [0.1])})

    def test_precision_and_logdet_survive_conditioning_and_scale(self):
        # Row zero is positive definite but its cofactor expansion loses the
        # determinant's sign. The other determinants underflow or overflow.
        scales = [1e-40, 1e-180, 1e180]
        covariances = []
        for w, scale in enumerate(scales):
            correlation = np.full((3, 3), 1 - 1e-9 if w == 0 else 0.2)
            np.fill_diagonal(correlation, 1)
            covariances.append(scale * correlation)
            self.acs[w].data_res_arr.arr[:] = np.sqrt(scale) * np.array([[1], [-1], [0]])

        def covariance(settings, params):
            return np.repeat(covariances[int(params[0])][:, :, None], settings.N_active, axis=2)

        self.backend.xyz_covariance_fn = covariance
        rows = np.array([[0], [1], [2], [0]])
        scores = self.move.compute_psd_rows(np.arange(4), rows, None, None)
        self.move._publish_noise_rows({"psd": rows[None, :, None, :]})
        published = self.acs.likelihood()
        for w, cov in enumerate(covariances):
            matrix = self.acs[w].sens_mat
            residual = self.acs[w].data_res_arr.arr
            logdet = np.linalg.slogdet(cov)[1]
            expected = (
                -2 * self.settings.df * np.vdot(residual, np.linalg.solve(cov, residual)).real
                - self.settings.N_active * logdet
            )
            tolerance = 5e-7 if w == 0 else 1e-12
            np.testing.assert_allclose([scores[w], published[w]], expected, rtol=tolerance)
            np.testing.assert_allclose(matrix.invC[:, :, 0], np.linalg.inv(cov), rtol=tolerance)
            np.testing.assert_allclose(matrix.logdetC, logdet, rtol=tolerance)

    def test_quadratic_form_along_a_nearly_coherent_complex_mode(self):
        u = np.exp(1j * np.array([0, 0.3, 0.7]))
        eps = 1e-11
        cov = 1e-40 * ((1 - eps) * np.outer(u, u.conj()) + eps * np.eye(3))
        self.backend.xyz_covariance_fn = lambda s, p: np.repeat(cov[:, :, None], s.N_active, axis=2)
        for ac in self.acs.flatten():
            ac.data_res_arr.arr[:] = 1e-17 * u[:, None]
        rows = self.rows[:, None]
        scores = self.move.compute_psd_rows(np.arange(4), rows, None, None)
        self.move._publish_noise_rows({"psd": rows[None, :, None, :]})
        # u is an eigenvector with eigenvalue 1e-40*(3-2 eps).
        n = self.settings.N_active
        source = -2 * self.settings.df * n * 1e6 * 3 / (3 - 2 * eps)
        np.testing.assert_allclose(self.acs.likelihood(source_only=True), source, rtol=1e-13)
        expected = source - n * np.linalg.slogdet(cov)[1]
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-3)
        np.testing.assert_allclose(self.acs.likelihood(), scores, rtol=0, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
