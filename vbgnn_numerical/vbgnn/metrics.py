"""Structure-recovery metrics against a ground-truth DAG.

Each unordered node pair {i, j} has a true state in {none, i->j, j->i} and a predicted
state in {none, i->j, j->i, undirected (CPDAG), 2-cycle (i->j and j->i)}.

* SHD : number of pairs whose predicted state differs from the true state
        (an undirected CPDAG edge counts as correct when the pair is adjacent in the truth,
        as in the NOTEARS evaluation code; a predicted 2-cycle always counts as one error).
* FDR : (reversed + false-positive predicted edges) / predicted edges, counting each
        directed edge once, an undirected edge once and a 2-cycle as two directed edges.
* TPR : correctly oriented (or undirected-but-adjacent) true edges / true edges.
"""
import numpy as np


def structure_metrics(B_true, B_est, undirected=None):
    B_true = (np.asarray(B_true) != 0).astype(int)
    B_est = (np.asarray(B_est) != 0).astype(int)
    d = B_true.shape[0]
    np.fill_diagonal(B_est, 0)
    U = np.zeros((d, d), bool) if undirected is None else np.asarray(undirected, bool)
    U = U | U.T
    shd = tp = fp = rev = pred = 0
    for i in range(d):
        for j in range(i + 1, d):
            t_ij, t_ji = B_true[i, j], B_true[j, i]
            adj_true = t_ij or t_ji
            if U[i, j]:
                pred += 1
                if adj_true:
                    tp += 1
                else:
                    fp += 1; shd += 1
                continue
            e_ij, e_ji = B_est[i, j], B_est[j, i]
            pred += e_ij + e_ji
            for e, t, tr in ((e_ij, t_ij, t_ji), (e_ji, t_ji, t_ij)):
                if e:
                    if t:
                        tp += 1
                    elif tr:
                        rev += 1
                    else:
                        fp += 1
            if (e_ij, e_ji) != (t_ij, t_ji):
                shd += 1
    n_true = int(B_true.sum())
    return {
        "shd": int(shd),
        "fdr": float((rev + fp) / max(pred, 1)),
        "tpr": float(tp / max(n_true, 1)),
        "n_pred": int(pred),
        "n_true": n_true,
        "reversed": int(rev),
        "false_pos": int(fp),
    }
