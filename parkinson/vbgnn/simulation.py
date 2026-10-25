"""Synthetic data generation (main text Sec. 3.1).

* Erdos-Renyi (ER-k) and scale-free (SF-k) DAGs with expected k*d edges.
* Non-linear additive noise model  x_j = f_j(x_Pa_j) + eps_j  with f_j a random
  MLP.
* Inter-entity dependency: noise terms of nodes in the same functional module
  are correlated with coefficient ``rho`` (the "Sigma" axis of Fig. 1a).
"""
from __future__ import annotations

import networkx as nx
import numpy as np


def _random_permutation_dag(B_lower: np.ndarray, rng) -> np.ndarray:
    d = B_lower.shape[0]
    P = np.eye(d)[rng.permutation(d)]
    return (P.T @ B_lower @ P).astype(int)


def simulate_dag(d: int, k: int, graph_type: str = "ER", seed: int = 0) -> np.ndarray:
    """Binary adjacency B with B[i, j] = 1 meaning i -> j."""
    rng = np.random.default_rng(seed)
    graph_type = graph_type.upper()
    if graph_type == "ER":
        p = min(1.0, 2.0 * k / (d - 1))  # expected k*d edges in the DAG
        B = np.tril((rng.random((d, d)) < p).astype(int), k=-1)
        return _random_permutation_dag(B, rng)
    if graph_type == "SF":
        G = nx.barabasi_albert_graph(d, max(1, k), seed=int(seed))
        B = np.zeros((d, d), dtype=int)
        for u, v in G.edges():  # orient from older (hub) node to newer node
            a, b = (u, v) if u < v else (v, u)
            B[a, b] = 1
        return _random_permutation_dag(B.T, rng).T
    raise ValueError(f"unknown graph_type {graph_type!r}")


def module_assignment(d: int, n_modules: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_modules, size=d)


def module_noise_covariance(modules: np.ndarray, rho: float, noise_scale: float = 1.0) -> np.ndarray:
    """Block covariance: Var = s^2, Cov = rho*s^2 inside a module, 0 otherwise."""
    same = modules[:, None] == modules[None, :]
    C = np.where(same, rho, 0.0)
    np.fill_diagonal(C, 1.0)
    return C * noise_scale ** 2


def topological_order(B: np.ndarray):
    G = nx.DiGraph(B)
    return list(nx.topological_sort(G))


def simulate_nonlinear_sem(
    B: np.ndarray,
    n: int,
    rho: float = 0.0,
    n_modules: int = 10,
    hidden: int = 10,
    noise_scale: float = 1.0,
    seed: int = 0,
):
    """Sample X (n, d) from a non-linear ANM over DAG ``B``.

    Returns X, noise covariance Sigma_eps, module labels.
    """
    rng = np.random.default_rng(seed)
    d = B.shape[0]
    modules = module_assignment(d, n_modules, seed + 1)
    Sig = module_noise_covariance(modules, rho, noise_scale)
    eps = rng.multivariate_normal(np.zeros(d), Sig, size=n)
    X = np.zeros((n, d))
    for j in topological_order(B):
        pa = np.flatnonzero(B[:, j])
        if pa.size == 0:
            X[:, j] = eps[:, j]
            continue
        W1 = rng.uniform(0.5, 2.0, size=(pa.size, hidden)) * rng.choice([-1, 1], size=(pa.size, hidden))
        W2 = rng.uniform(0.5, 2.0, size=hidden) * rng.choice([-1, 1], size=hidden)
        h = 1.0 / (1.0 + np.exp(-(X[:, pa] @ W1)))
        f = h @ W2
        f = (f - f.mean()) / (f.std() + 1e-8)
        X[:, j] = f + eps[:, j]
    return X, Sig, modules
