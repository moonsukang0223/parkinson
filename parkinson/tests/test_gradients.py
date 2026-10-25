"""Finite-difference verification of every analytic gradient in VB-GNN."""
import unittest

import numpy as np

from vbgnn import regularizers as R
from vbgnn.model import VBGNN, VBGNNConfig, feature_covariance


def _num_grad(f, v, h=1e-6):
    num = np.zeros_like(v)
    it = np.nditer(v, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        o = v[i]
        v[i] = o + h
        lp = f()
        v[i] = o - h
        lm = f()
        v[i] = o
        num[i] = (lp - lm) / (2 * h)
    return num


def _rel_err(a, b):
    return np.max(np.abs(a - b)) / (np.max(np.abs(a)) + 1e-8)


class TestRegularizerGradients(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.Pi = rng.uniform(0.05, 0.95, size=(5, 5))
        A = rng.normal(size=(5, 5))
        self.Sigma = A @ A.T + 5 * np.eye(5)

    def test_egs(self):
        for norm in (True, False):
            _, g = R.egs_struct_loss(self.Pi, self.Sigma, 0.7, 1.3, norm)
            num = _num_grad(lambda: R.egs_struct_loss(self.Pi, self.Sigma, 0.7, 1.3, norm)[0], self.Pi)
            self.assertLess(_rel_err(num, g), 1e-6)

    def test_shannon(self):
        _, g = R.shannon_struct_loss(self.Pi, 0.5)
        num = _num_grad(lambda: R.shannon_struct_loss(self.Pi, 0.5)[0], self.Pi)
        self.assertLess(_rel_err(num, g), 1e-6)

    def test_acyclicity(self):
        _, g = R.acyclicity(self.Pi)
        num = _num_grad(lambda: R.acyclicity(self.Pi)[0], self.Pi)
        self.assertLess(_rel_err(num, g), 1e-6)


class TestModelGradients(unittest.TestCase):
    def _check(self, param, reg, acyc, adv):
        rng = np.random.default_rng(0)
        n, d, k = 7, 4, 2
        X = rng.normal(size=(n, d))
        N = rng.normal(size=(n, k))
        cfg = VBGNNConfig(hidden=3, param=param, reg=reg, acyc_weight=acyc, adv_weight=adv,
                          l1=0.1, weight_decay=1e-3, n_mc=2)
        A = np.zeros((d, d))
        A[0, 1] = 1
        m = VBGNN(cfg, A)
        m.rng = rng
        m._init_params(d, k)
        for key in m.params:
            m.params[key] = m.params[key] + rng.normal(0, 0.3, size=m.params[key].shape)
        if param == "prob":
            m.params["pi"] = rng.uniform(0.2, 0.8, size=(d, d))
        m.disc["U"] = rng.normal(size=(d, k)) * 0.5
        Sig = feature_covariance(X)
        noise = [m._logistic_noise(d) for _ in range(2)]
        perm = rng.permutation(n)

        def f(key="total"):
            return m.loss_and_grads(X, N, noise, perm, 50, Sig)[0][key]

        _, g, dg = m.loss_and_grads(X, N, noise, perm, 50, Sig, compute_disc=True)
        for key, v in m.params.items():
            num = _num_grad(f, v)
            gg = g[key]
            if key in ("theta", "pi"):
                num, gg = num * m.offdiag, gg * m.offdiag
            self.assertLess(_rel_err(num, gg), 1e-5, msg=f"{param}/{reg}: {key}")
        for key, v in m.disc.items():
            num = _num_grad(lambda: f("adv"), v) / adv
            self.assertLess(_rel_err(num, dg[key]), 1e-5, msg=f"disc {key}")

    def test_logit_egs(self):
        self._check("logit", "egs", 0.5, 1.0)

    def test_prob_egs(self):
        self._check("prob", "egs", 0.5, 1.0)

    def test_logit_shannon(self):
        self._check("logit", "shannon", 0.0, 0.5)

    def test_prob_shannon(self):
        self._check("prob", "shannon", 0.3, 2.0)


if __name__ == "__main__":
    unittest.main()
