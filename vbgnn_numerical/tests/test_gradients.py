"""Finite-difference checks of every analytic gradient used in training.

Run:  python -m pytest -q tests   (or  python tests/test_gradients.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vbgnn import regularizers as R  # noqa: E402
from vbgnn.model import VBGNN  # noqa: E402


def _setup(seed=0, n=20, d=5, H=3):
    rng = np.random.default_rng(seed)
    m = VBGNN(hidden=H, seed=seed)
    m._init_params(d, None, rng)
    m.theta["E"] = rng.normal(size=d)
    m.theta["c"] = rng.normal(size=d)
    m.s2 = rng.uniform(0.5, 2.0, size=d)
    X = rng.normal(size=(n, d))
    Zh = rng.uniform(size=(d, d)) * m.mask
    return m, X, Zh


def _fd(f, x, h=1e-6):
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + h; fp = f()
        x[i] = old - h; fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * h)
    return g


def test_decoder_gradients():
    m, X, Zh = _setup()
    _, g, dZh, _ = m.nll_and_grads(X, Zh, scale=1.7)
    for k in ["W", "A", "b", "C", "E", "c"]:
        num = _fd(lambda: m.nll_and_grads(X, Zh, 1.7)[0], m.theta[k])
        if k == "W":
            num = num * m.mask
        assert np.allclose(g[k], num, rtol=1e-5, atol=1e-6), k
    num = _fd(lambda: m.nll_and_grads(X, Zh, 1.7)[0], Zh) * m.mask
    assert np.allclose(dZh * m.mask, num, rtol=1e-5, atol=1e-6)


def test_logdet_gradients():
    m, X, Zh = _setup(seed=5)
    m.theta["W"] *= 0.5            # keep I - J well conditioned
    f = lambda: m.nll_and_grads(X, Zh, 1.3, logdet=True)[0]
    _, g, dZh, _ = m.nll_and_grads(X, Zh, 1.3, logdet=True)
    for k in ["W", "A", "b", "C", "E", "c"]:
        num = _fd(f, m.theta[k])
        if k == "W":
            num = num * m.mask
        assert np.allclose(g[k], num, rtol=1e-4, atol=1e-6), k
    num = _fd(f, Zh) * m.mask
    assert np.allclose(dZh * m.mask, num, rtol=1e-4, atol=1e-6)


def test_gumbel_chain_rule():
    rng = np.random.default_rng(1)
    Pi = rng.uniform(0.05, 0.95, size=(4, 4))
    L = R.logistic_noise(Pi.shape, rng)
    _, dZ = R.gumbel_sigmoid(Pi, L, 0.5)
    num = _fd(lambda: R.gumbel_sigmoid(Pi, L, 0.5)[0].sum(), Pi)
    assert np.allclose(dZ, num, rtol=1e-5, atol=1e-8)


def test_reg_gradients():
    rng = np.random.default_rng(2)
    d = 5
    Pi = rng.uniform(0.05, 0.95, size=(d, d))
    S = np.cov(rng.normal(size=(50, d)), rowvar=False) + 0.1 * np.eye(d)
    num = _fd(lambda: R.egs_loss(Pi, S, 0.3, 2.0), Pi)
    assert np.allclose(R.egs_grad(Pi, S, 0.3, 2.0), num, rtol=1e-6, atol=1e-8)
    num = _fd(lambda: R.shannon_loss(Pi, 0.7), Pi)
    assert np.allclose(R.shannon_grad(Pi, 0.7), num, rtol=1e-6, atol=1e-8)
    mu0 = rng.uniform(size=(d, d))
    num = _fd(lambda: R.kl_gaussian(Pi, mu0, 0.8)[0], Pi)
    assert np.allclose(R.kl_gaussian(Pi, mu0, 0.8)[1], num, rtol=1e-6, atol=1e-8)


def test_flux_matches_jacobian():
    m, X, Zh = _setup(seed=3, n=6)
    flux = m.causal_flux(X, Z=Zh)[0]
    # brute-force Jacobian of the decoder output w.r.t. each input column
    d = X.shape[1]
    J = np.zeros(d)
    for j in range(d):
        def f():
            return m.predict(X, Z=Zh)
        h = 1e-6
        Xp = X.copy(); Xp[:, j] += h
        Xm = X.copy(); Xm[:, j] -= h
        # per-sample derivative (samples do not interact), Frobenius norm over samples x outputs
        D = (m.predict(Xp, Z=Zh) - m.predict(Xm, Z=Zh)) / (2 * h)
        J[j] = np.linalg.norm(D)
    assert np.allclose(flux, J, rtol=1e-5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
