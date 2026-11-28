"""Table 1: SHD / FDR of causal discovery methods on PD-like synthetic networks.

Paper setting (default):  d=100, n=1000, 100 Monte-Carlo runs, ER-2 / ER-4 / SF-4,
module-correlated noise.  ``--quick`` runs a reduced version (d=20, 5 runs).

Methods
  PC              : NumPy implementation (Fisher-z, alpha=0.01, max_cond=3)
  NOTEARS         : linear NOTEARS (lambda1=0.1, threshold 0.3)
  VB-GNN (SI)     : Algorithm 1 exactly as written in the SI (EGS loss, Pi init = Sigmoid(A_prior))
  VB-GNN (fixed)  : same model with the optional corrections (normalised Gini-Simpson + l1 on Pi)
  DAG-GNN, GraN-DAG, DCDI : only if gCastle + PyTorch are installed (otherwise skipped)

Output: results/benchmark_runs.csv (one row per run) and results/benchmark_table.csv (means).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vbgnn.baselines import notears_linear, pc, run_external  # noqa: E402
from vbgnn.graphs import make_dataset  # noqa: E402
from vbgnn.metrics import structure_metrics  # noqa: E402
from vbgnn.model import VBGNN  # noqa: E402

SETTINGS = [("ER-2 (Sparse)", "ER", 2), ("ER-4 (Dense)", "ER", 4), ("SF-4 (Scale-Free)", "SF", 4)]

VB_SI = dict(reg="egs", lam=1.0, beta=1.0, n_iter=3000)
VB_FIXED = dict(reg="egs_norm", lam=1.0, beta=1.0, pi_init=0.05, l1_pi=50.0, lr_pi=1e-2, K=2,
                n_iter=2500, alpha_fdr=0.1)


def run_method(name, X, seed):
    if name == "PC":
        B, U = pc(X)
        return B, U
    if name == "NOTEARS":
        return notears_linear(X)[0], None
    if name == "VB-GNN (SI)":
        return VBGNN(seed=seed, **VB_SI).fit(X).A_hat, None
    if name == "VB-GNN (fixed)":
        return VBGNN(seed=seed, **VB_FIXED).fit(X).A_hat, None
    B = run_external(name, X)
    return B, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=100)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--rho", type=float, default=0.5, help="within-module noise correlation")
    ap.add_argument("--module-size", type=int, default=10)
    ap.add_argument("--noise-scale", type=float, default=0.5)
    ap.add_argument("--methods", default="PC,NOTEARS,DAG-GNN,GraN-DAG,DCDI,VB-GNN (SI),VB-GNN (fixed)")
    ap.add_argument("--quick", action="store_true", help="d=20, reps=5")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.quick:
        a.d, a.reps = 20, 5
    os.makedirs(a.out, exist_ok=True)
    methods = [m.strip() for m in a.methods.split(",")]
    rows, skipped = [], set()
    for label, gtype, k in SETTINGS:
        for rep in range(a.reps):
            seed = 1000 * k + rep + (0 if gtype == "ER" else 50000)
            X, B, _, _ = make_dataset(d=a.d, n=a.n, graph=gtype, k=k, rho=a.rho,
                                      module_size=a.module_size, noise_scale=a.noise_scale, seed=seed)
            for meth in methods:
                if meth in skipped:
                    continue
                t0 = time.time()
                B_est, U = run_method(meth, X, seed)
                if B_est is None:
                    print(f"  [skip] {meth}: needs PyTorch + gCastle (pip install gcastle torch)")
                    skipped.add(meth)
                    continue
                r = structure_metrics(B, B_est, U)
                r.update(setting=label, method=meth, rep=rep, seconds=time.time() - t0)
                rows.append(r)
                print(f"{label:18s} rep {rep:3d} {meth:15s} SHD {r['shd']:4d}  FDR {r['fdr']:.3f}  "
                      f"TPR {r['tpr']:.3f}  ({r['seconds']:.1f}s)", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "benchmark_runs.csv"), index=False)
    df = pd.DataFrame(rows)
    order = [m for m in methods if m not in skipped]
    tab = df.groupby(["method", "setting"])[["shd", "fdr", "tpr"]].mean().unstack("setting")
    tab = tab.reindex(order)
    tab.to_csv(os.path.join(a.out, "benchmark_table.csv"))
    pd.set_option("display.width", 200)
    print(f"\nMean over {a.reps} runs (d={a.d}, n={a.n}, rho={a.rho}):")
    print(tab.round(3))


if __name__ == "__main__":
    main()
