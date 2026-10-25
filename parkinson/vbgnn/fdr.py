"""Dependency-aware false discovery rate control for posterior edge probabilities.

Two procedures are provided:

``bayesian_fdr_select``  (default for VB-GNN)
    Treats ``1 - pi_ij`` as the posterior probability that edge (i, j) is a
    false discovery and selects the largest set of top-ranked edges whose
    *expected* FDR, mean(1 - pi) over the set, is <= alpha (Mueller et al.,
    2004; Newton et al., 2004). It is valid under arbitrary dependence among
    edges because it is an expectation under the joint posterior.

``benjamini_yekutieli``  (Benjamini & Yekutieli, 2001)
    Classical step-up procedure on p-values, valid under arbitrary
    dependency (the c(m) = sum 1/i correction). With ``positive_dependency=True``
    it reduces to Benjamini-Hochberg, which is valid under PRDS. Use it when
    edge p-values are available (e.g. from a permutation or bootstrap test).
"""
from __future__ import annotations

import numpy as np


def bayesian_fdr_select(Pi: np.ndarray, alpha: float = 0.05, exclude_diag: bool = True):
    """Return (binary selection matrix, threshold, expected FDR of selection)."""
    P = np.array(Pi, dtype=float)
    mask = np.ones_like(P, dtype=bool)
    if exclude_diag:
        np.fill_diagonal(mask, False)
    vals = P[mask]
    order = np.argsort(-vals)
    lfdr = 1.0 - vals[order]
    cum = np.cumsum(lfdr) / np.arange(1, lfdr.size + 1)
    ok = np.flatnonzero(cum <= alpha)
    sel = np.zeros_like(P, dtype=int)
    if ok.size == 0:
        return sel, 1.0, 0.0
    k = ok[-1] + 1
    thr = float(vals[order][k - 1])
    idx = np.flatnonzero(mask)[order[:k]]
    sel.flat[idx] = 1
    return sel, thr, float(cum[k - 1])


def benjamini_yekutieli(pvals: np.ndarray, alpha: float = 0.05, positive_dependency: bool = False):
    """Step-up FDR procedure. Returns boolean rejection array (same shape)."""
    p = np.asarray(pvals, dtype=float)
    flat = p.ravel()
    m = np.isfinite(flat).sum()
    order = np.argsort(np.where(np.isfinite(flat), flat, np.inf))
    cm = 1.0 if positive_dependency else np.sum(1.0 / np.arange(1, m + 1))
    crit = alpha * np.arange(1, m + 1) / (m * cm)
    below = flat[order[:m]] <= crit
    rej = np.zeros(flat.size, dtype=bool)
    if below.any():
        k = np.max(np.flatnonzero(below)) + 1
        rej[order[:k]] = True
    return rej.reshape(p.shape)


def resolve_bidirected(sel: np.ndarray, Pi: np.ndarray) -> np.ndarray:
    """If both i->j and j->i are selected keep the higher-probability direction.

    Use for evaluation against a DAG ground truth; keep both directions when
    feedback loops are of interest.
    """
    S = sel.copy()
    both = (S == 1) & (S.T == 1)
    drop = both & (Pi < Pi.T)
    S[drop] = 0
    tie = both & (Pi == Pi.T)
    S[np.tril(tie, -1)] = 0
    return S
