"""Structure-recovery metrics: SHD, FDR, TPR, F1."""
from __future__ import annotations

import numpy as np


def count_accuracy(B_true: np.ndarray, B_est: np.ndarray) -> dict:
    """Compare binary adjacency matrices (B[i, j] = 1 means i -> j).

    SHD counts missing edges + extra edges + reversed edges, with a reversed
    edge counted once (standard NOTEARS convention). FDR = (reversed + extra)
    / predicted edges, TPR = correctly oriented / true edges.
    """
    B_true = (np.asarray(B_true) != 0).astype(int)
    B_est = (np.asarray(B_est) != 0).astype(int)
    np.fill_diagonal(B_true, 0)
    np.fill_diagonal(B_est, 0)
    d = B_true.shape[0]
    pred = np.flatnonzero(B_est)
    cond = np.flatnonzero(B_true)
    cond_rev = np.flatnonzero(B_true.T)
    true_pos = np.intersect1d(pred, cond)
    false_pos = np.setdiff1d(pred, np.union1d(cond, cond_rev))
    reverse = np.intersect1d(np.setdiff1d(pred, cond), cond_rev)
    pred_size = len(pred)
    fdr = (len(reverse) + len(false_pos)) / max(pred_size, 1)
    tpr = len(true_pos) / max(len(cond), 1)
    # SHD on skeleton + orientation
    pred_lower = np.flatnonzero(np.tril(B_est + B_est.T))
    cond_lower = np.flatnonzero(np.tril(B_true + B_true.T))
    extra_lower = np.setdiff1d(pred_lower, cond_lower)
    missing_lower = np.setdiff1d(cond_lower, pred_lower)
    shd = len(extra_lower) + len(missing_lower) + len(reverse)
    prec = len(true_pos) / max(pred_size, 1)
    f1 = 2 * prec * tpr / max(prec + tpr, 1e-12)
    return {"shd": int(shd), "fdr": float(fdr), "tpr": float(tpr), "f1": float(f1),
            "nnz": int(pred_size), "n_true": int(len(cond)), "d": int(d)}
