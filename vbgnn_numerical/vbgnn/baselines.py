"""Baselines of Table 1 that can be implemented with NumPy/SciPy alone.

* PC algorithm (Spirtes et al. 2000): Fisher-z CI tests, stable skeleton phase,
  v-structures, Meek rules R1-R3; returns a CPDAG.
* NOTEARS (Zheng et al. 2018), linear version with least-squares loss, l1 penalty and the
  acyclicity constraint h(W) = tr(exp(W o W)) - d = 0 via augmented Lagrangian (L-BFGS-B),
  following the authors' reference implementation.
* DAG-GNN, GraN-DAG, DCDI need PyTorch.  ``run_external`` calls the gCastle package
  (pip install gcastle torch) when it is installed and otherwise reports that the
  method is unavailable; nothing is substituted.
"""
from __future__ import annotations

import itertools

import numpy as np
import scipy.linalg as sla
import scipy.optimize as sopt
from scipy.stats import norm


# ---------------------------------------------------------------- PC
def _partial_corr(C, i, j, S):
    idx = [i, j] + list(S)
    P = np.linalg.pinv(C[np.ix_(idx, idx)])
    return -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1])


def pc(X, alpha=0.01, max_cond=3):
    """Returns (B, undirected): B[i,j]=1 for i->j, undirected[i,j]=True for i-j."""
    n, d = X.shape
    C = np.corrcoef(X, rowvar=False)
    adj = ~np.eye(d, dtype=bool)
    sepset = {}
    for level in range(max_cond + 1):
        adj_snapshot = adj.copy()                 # "stable" PC
        removed = False
        for i, j in itertools.permutations(range(d), 2):
            if not adj[i, j]:
                continue
            nbrs = [k for k in np.nonzero(adj_snapshot[i])[0] if k != j]
            if len(nbrs) < level:
                continue
            for S in itertools.combinations(nbrs, level):
                r = np.clip(_partial_corr(C, i, j, S), -0.999999, 0.999999)
                z = 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(n - len(S) - 3)
                if 2 * (1 - norm.cdf(abs(z))) > alpha:
                    adj[i, j] = adj[j, i] = False
                    sepset[(i, j)] = sepset[(j, i)] = set(S)
                    removed = True
                    break
        if not removed and level > 0 and not adj.any():
            break
    # orientation: G[i,j]=1 and G[j,i]=1 -> undirected; G[i,j]=1, G[j,i]=0 -> i->j
    G = adj.astype(int)
    for j in range(d):
        pa = np.nonzero(adj[:, j])[0]
        for i, k in itertools.combinations(pa, 2):
            if not adj[i, k] and j not in sepset.get((i, k), set()):
                G[j, i] = 0
                G[j, k] = 0
    changed = True
    while changed:
        changed = False
        for i, j in itertools.permutations(range(d), 2):
            if not (G[i, j] and G[j, i]):
                continue
            # R1: k->i, i-j, k not adj j  => i->j
            if any(G[k, i] and not G[i, k] and not adj[k, j] for k in range(d) if k not in (i, j)):
                G[j, i] = 0; changed = True; continue
            # R2: i->k->j and i-j => i->j
            if any(G[i, k] and not G[k, i] and G[k, j] and not G[j, k] for k in range(d) if k not in (i, j)):
                G[j, i] = 0; changed = True; continue
            # R3: i-k1->j, i-k2->j, k1 not adj k2 => i->j
            ks = [k for k in range(d) if k not in (i, j) and G[i, k] and G[k, i] and G[k, j] and not G[j, k]]
            if any(not adj[a, b] for a, b in itertools.combinations(ks, 2)):
                G[j, i] = 0; changed = True
    und = (G == 1) & (G.T == 1)
    B = ((G == 1) & ~und).astype(int)
    return B, np.triu(und)


# ---------------------------------------------------------------- NOTEARS (linear)
def notears_linear(X, lambda1=0.1, max_iter=100, h_tol=1e-8, rho_max=1e16, w_threshold=0.3):
    n, d = X.shape
    X = X - X.mean(0)

    def _adj(w):
        return (w[: d * d] - w[d * d:]).reshape(d, d)

    def _loss(W):
        R = X - X @ W
        return 0.5 / n * (R ** 2).sum(), -1.0 / n * X.T @ R

    def _h(W):
        E = sla.expm(W * W)
        return np.trace(E) - d, E.T * W * 2

    def _func(w):
        W = _adj(w)
        loss, G_loss = _loss(W)
        h, G_h = _h(W)
        obj = loss + 0.5 * rho * h * h + alpha * h + lambda1 * w.sum()
        G_smooth = G_loss + (rho * h + alpha) * G_h
        g = np.concatenate((G_smooth + lambda1, -G_smooth + lambda1), axis=None)
        return obj, g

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
    return (W != 0).astype(int), W


# ---------------------------------------------------------------- optional external (PyTorch) methods
def run_external(name, X):
    """DAG-GNN / GraN-DAG / DCDI through gCastle if available. Returns B or None."""
    try:
        from castle import algorithms as ca  # type: ignore
    except Exception:
        return None
    cls = {"DAG-GNN": "DAG_GNN", "GraN-DAG": "GraNDAG", "DCDI": None}.get(name)
    if cls is None or not hasattr(ca, cls):
        return None
    algo = getattr(ca, cls)(input_dim=X.shape[1]) if cls == "GraNDAG" else getattr(ca, cls)()
    algo.learn(X)
    return (np.asarray(algo.causal_matrix) != 0).astype(int)
