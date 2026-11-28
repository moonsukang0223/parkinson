"""Synthetic data for the simulation study (main text Section 3.1).

* ER-k : Erdos-Renyi DAG with expected k*d edges (ER-2 sparse, ER-4 dense)
* SF-k : scale-free DAG (Barabasi-Albert, k parents per new node, hubs = master regulators)
* Non-linear additive noise model on the DAG:
      x_j = f_j( sum_{i in Pa(j)} w_ij x_i ) + eps_j
  with f_j drawn from {tanh, sin, x + 0.3 x^2/(1+|x|)} (smooth, non-linear).
* Noise is correlated *within* functional modules ("mitochondrial modules"):
  nodes are split into modules of size ``module_size`` and noise inside a
  module is equicorrelated with correlation ``rho``; it is independent across
  modules.  rho > 0 deliberately violates the independent-noise ANM assumption.
"""
from __future__ import annotations

import numpy as np


def _random_perm_dag(B, rng):
    P = np.eye(B.shape[0])[rng.permutation(B.shape[0])]
    return P.T @ B @ P


def simulate_dag(d: int, k: int, graph_type: str, rng) -> np.ndarray:
    """Binary adjacency B with B[i, j] = 1 meaning i -> j."""
    if graph_type.upper() == "ER":
        p = min(1.0, 2.0 * k / (d - 1))          # expected k*d edges
        B = np.tril((rng.uniform(size=(d, d)) < p).astype(int), k=-1)
        return _random_perm_dag(B, rng).astype(int)
    if graph_type.upper() == "SF":
        import networkx as nx
        G = nx.barabasi_albert_graph(d, k, seed=int(rng.integers(1 << 31)))
        B = np.zeros((d, d), dtype=int)
        for u, v in G.edges():                   # orient from older (hub) to newer node
            a, b = min(u, v), max(u, v)
            B[a, b] = 1
        return _random_perm_dag(B, rng).astype(int)
    raise ValueError(graph_type)


def simulate_weights(B, rng, w_range=((-2.0, -0.5), (0.5, 2.0))):
    W = np.zeros(B.shape)
    S = rng.integers(len(w_range), size=B.shape)
    for i, (lo, hi) in enumerate(w_range):
        W += B * (S == i) * rng.uniform(lo, hi, size=B.shape)
    return W


def module_noise_cov(d, module_size, rho, noise_scale=1.0):
    """Block-diagonal equicorrelated noise covariance."""
    C = np.eye(d)
    for start in range(0, d, module_size):
        idx = slice(start, min(start + module_size, d))
        m = C[idx, idx].shape[0]
        C[idx, idx] = rho * np.ones((m, m)) + (1 - rho) * np.eye(m)
    return noise_scale ** 2 * C


_FUNCS = [
    np.tanh,
    np.sin,
    lambda z: z + 0.3 * z * z / (1.0 + np.abs(z)),
]


def topological_order(B):
    import networkx as nx
    return list(nx.topological_sort(nx.DiGraph(B)))


def simulate_nonlinear_anm(B, W, n, rng, rho=0.0, module_size=10, noise_scale=1.0,
                           funcs=None, standardize=True):
    """Draw X (n x d) from the non-linear ANM with module-correlated noise."""
    d = B.shape[0]
    order = topological_order(B)
    # modules are defined on a random partition of nodes (not on the causal order)
    perm = rng.permutation(d)
    C = module_noise_cov(d, module_size, rho, noise_scale)
    L = np.linalg.cholesky(C)
    E = (rng.normal(size=(n, d)) @ L.T)[:, np.argsort(perm)]
    fidx = rng.integers(len(_FUNCS if funcs is None else funcs), size=d)
    F = _FUNCS if funcs is None else funcs
    X = np.zeros((n, d))
    for j in order:
        pa = np.nonzero(B[:, j])[0]
        if pa.size:
            z = X[:, pa] @ W[pa, j]
            z = z / (np.std(z) + 1e-12)           # keep signal-to-noise comparable across nodes
            X[:, j] = F[fidx[j]](z) + E[:, j]
        else:
            X[:, j] = E[:, j]
    if standardize:
        X = (X - X.mean(0)) / X.std(0)
    modules = np.empty(d, dtype=int)
    for m, start in enumerate(range(0, d, module_size)):
        modules[perm[start:start + module_size]] = m
    return X, {"noise_cov_perm": perm, "modules": modules, "funcs": fidx}


def make_dataset(d=100, n=1000, graph="ER", k=2, rho=0.0, module_size=10, noise_scale=0.5, seed=0):
    rng = np.random.default_rng(seed)
    B = simulate_dag(d, k, graph, rng)
    W = simulate_weights(B, rng)
    X, info = simulate_nonlinear_anm(B, W, n, rng, rho=rho, module_size=module_size, noise_scale=noise_scale)
    return X, B, W, info
