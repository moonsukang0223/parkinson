"""Baseline causal discovery methods for the benchmark (main text Table 1).

* ``notears_linear`` — self-contained re-implementation of NOTEARS
  (Zheng et al., 2018): least squares + L1 with the augmented-Lagrangian
  acyclicity constraint h(W) = tr(exp(W o W)) - d = 0.
* ``pc`` — PC algorithm with Fisher-z tests via the optional ``causal-learn``
  package (``pip install causal-learn``).
* DAG-GNN, GraN-DAG and DCDI are not re-implemented here. Run the authors'
  reference code (links in README) on the CSVs written by
  ``scripts/run_benchmark.py --export-data`` and score them with
  ``scripts/score_external.py``.
"""
from __future__ import annotations

import numpy as np
import scipy.optimize as sopt
from scipy.linalg import expm


def notears_linear(X, lambda1=0.1, max_iter=100, h_tol=1e-8, rho_max=1e16, w_threshold=0.3):
    n, d = X.shape
    X = X - X.mean(0)

    def _adj(w):
        return (w[: d * d] - w[d * d:]).reshape(d, d)

    def _loss(W):
        R = X - X @ W
        return 0.5 / n * (R ** 2).sum(), -1.0 / n * X.T @ R

    def _h(W):
        E = expm(W * W)
        return np.trace(E) - d, E.T * W * 2

    def _func(w):
        W = _adj(w)
        loss, G_loss = _loss(W)
        h, G_h = _h(W)
        obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
        G = G_loss + (rho * h + alpha) * G_h
        return obj, np.concatenate((G + lambda1, -G + lambda1), axis=None)

    w_est, rho, alpha, h = np.zeros(2 * d * d), 1.0, 0.0, np.inf
    bnds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    for _ in range(max_iter):
        w_new, h_new = None, None
        while rho < rho_max:
            sol = sopt.minimize(_func, w_est, method="L-BFGS-B", jac=True, bounds=bnds)
            w_new = sol.x
            h_new, _ = _h(_adj(w_new))
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        w_est, h = w_new, h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max:
            break
    W = _adj(w_est)
    W[np.abs(W) < w_threshold] = 0
    return (W != 0).astype(int)


def pc(X, alpha=0.01):
    try:
        from causallearn.search.ConstraintBased.PC import pc as cl_pc
    except ImportError as e:  # pragma: no cover
        raise ImportError("PC baseline requires `pip install causal-learn`") from e
    cg = cl_pc(X, alpha=alpha, indep_test="fisherz", show_progress=False)
    G = cg.G.graph  # G[j,i]=1 & G[i,j]=-1 => i -> j ; -1/-1 => undirected
    d = X.shape[1]
    B = np.zeros((d, d), dtype=int)
    for i in range(d):
        for j in range(d):
            if G[j, i] == 1 and G[i, j] == -1:
                B[i, j] = 1
            elif G[i, j] == -1 and G[j, i] == -1 and i < j:
                B[i, j] = 1  # undirected edge: count once, arbitrary orientation
    return B


AVAILABLE = {"notears": notears_linear, "pc": pc}
