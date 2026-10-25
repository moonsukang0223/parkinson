"""Tests for the theoretical properties and the main components."""
import unittest

import numpy as np

from vbgnn import causal, fdr, regularizers as R
from vbgnn.metrics import count_accuracy
from vbgnn.model import VBGNN, VBGNNConfig
from vbgnn.simulation import simulate_dag, simulate_nonlinear_sem


class TestTheory(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.d = 8
        A = rng.normal(size=(self.d, self.d))
        self.Sigma = A @ A.T / self.d + np.eye(self.d)
        self.rng = rng

    def test_permutation_invariance_theorem2(self):
        Pi = self.rng.uniform(size=(self.d, self.d))
        P = np.eye(self.d)[self.rng.permutation(self.d)]
        for norm in (True, False):
            self.assertAlmostEqual(R.gini_simpson(Pi, norm), R.gini_simpson(P @ Pi @ P.T, norm))

    def test_egs_gradient_bounded_prop1(self):
        bound = R.egs_gradient_bound(self.Sigma, self.d)
        worst = 0.0
        for _ in range(200):
            Pi = self.rng.choice([0.0, 1e-12, 1 - 1e-12, 1.0], size=(self.d, self.d))
            Pi = np.where(self.rng.random(Pi.shape) < 0.5, Pi, self.rng.random(Pi.shape))
            _, g = R.egs_struct_loss(Pi, self.Sigma)
            worst = max(worst, np.abs(g).max())
        self.assertTrue(np.isfinite(worst))
        self.assertLessEqual(worst, bound)

    def test_shannon_gradient_diverges(self):
        g = [abs(R.shannon_struct_loss(np.array([[p]]), eps=0)[1][0, 0]) for p in (1e-2, 1e-6, 1e-12)]
        self.assertTrue(g[0] < g[1] < g[2])
        self.assertGreater(g[2], 25)

    def test_normalized_D_in_unit_interval(self):
        for _ in range(50):
            Pi = self.rng.random((self.d, self.d))
            self.assertTrue(0.0 <= R.gini_simpson(Pi) <= 1.0)


class TestFDRandMetrics(unittest.TestCase):
    def test_bayesian_fdr(self):
        P = np.array([[0, .99, .98], [.2, 0, .9], [.1, .5, 0]])
        sel, thr, efdr = fdr.bayesian_fdr_select(P, 0.05)
        self.assertEqual(sel.sum(), 3)
        self.assertLessEqual(efdr, 0.05)

    def test_by(self):
        p = np.array([1e-5, 1e-4, 0.03, 0.5, 0.9])
        self.assertEqual(fdr.benjamini_yekutieli(p, 0.05).sum(), 2)
        self.assertGreaterEqual(fdr.benjamini_yekutieli(p, 0.05, positive_dependency=True).sum(), 2)

    def test_count_accuracy(self):
        B = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
        E = np.array([[0, 0, 0], [1, 0, 1], [1, 0, 0]])  # one reversed, one correct, one extra
        r = count_accuracy(B, E)
        self.assertEqual(r["shd"], 2)
        self.assertAlmostEqual(r["fdr"], 2 / 3)
        self.assertAlmostEqual(r["tpr"], 0.5)


class TestEndToEnd(unittest.TestCase):
    def test_fit_recovers_signal(self):
        B = simulate_dag(8, 1, "ER", 3)
        X, _, _ = simulate_nonlinear_sem(B, 400, seed=3)
        X = (X - X.mean(0)) / X.std(0)
        m = VBGNN(VBGNNConfig(max_iter=800, batch_size=200)).fit(X)
        P = m.posterior_
        off = ~np.eye(8, dtype=bool)
        skel = (B + B.T) > 0
        self.assertGreater((P + P.T)[skel].mean(), (P + P.T)[off & ~skel].mean())

    def test_adversarial_and_interventions(self):
        rng = np.random.default_rng(0)
        n = 300
        age = rng.normal(size=n)
        x0 = rng.normal(size=n)
        x1 = np.tanh(2 * x0) + 0.5 * age + 0.3 * rng.normal(size=n)
        x2 = x1 + 0.5 * age + 0.3 * rng.normal(size=n)
        X = np.c_[x0, x1, x2]
        X = (X - X.mean(0)) / X.std(0)
        m = VBGNN(VBGNNConfig(max_iter=600, batch_size=150)).fit(X, nuisance=age)
        self.assertTrue(all(np.isfinite(h["total"]) for h in m.history))
        eff = causal.intervention_effect(m, X, 0, -2.0, 2, nuisance=age[:, None], n_graphs=5)
        self.assertTrue(np.isfinite(eff["delta_mean"]))
        flux = causal.causal_flux(m, X, 0, 2, nuisance=age[:, None], n_graphs=3)
        self.assertEqual(flux.shape, (n,))
        self.assertEqual(causal.jacobian_flux(m, X).shape, (n,))
        res = causal.flux_by_group(flux, rng.integers(0, 2, n), n_perm=200)
        self.assertEqual(len(res), 2)
        self.assertAlmostEqual(causal.causal_match_score([1, 2, 3], [3, 2, 1], 0.1), -0.9)


if __name__ == "__main__":
    unittest.main()
