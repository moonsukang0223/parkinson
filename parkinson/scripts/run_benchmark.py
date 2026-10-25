"""Quantitative benchmarking on synthetic graphs (main text Sec. 3, Table 1).

    # paper setting (d=100, n=1000, 3 topologies, 5 seeds) — slow on CPU
    python scripts/run_benchmark.py --d 100 --n 1000 --seeds 0 1 2 3 4

    # quick check
    python scripts/run_benchmark.py --quick

Writes one row per (graph, seed, method) to results/benchmark/runs.csv and a
mean +/- sd table to results/benchmark/table.md. Methods not installed
(e.g. PC without causal-learn) are skipped with a message.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vbgnn import baselines  # noqa: E402
from vbgnn.metrics import count_accuracy  # noqa: E402
from vbgnn.model import VBGNN, VBGNNConfig  # noqa: E402
from vbgnn.simulation import simulate_dag, simulate_nonlinear_sem  # noqa: E402


def run_vbgnn(X, reg, args, seed):
    cfg = VBGNNConfig(reg=reg, max_iter=args.max_iter, seed=seed, param=args.param)
    m = VBGNN(cfg).fit(X)
    return m.select_edges(args.alpha, dag=True)


METHODS = {
    "vbgnn": lambda X, a, s: run_vbgnn(X, "egs", a, s),
    "vbgnn_shannon": lambda X, a, s: run_vbgnn(X, "shannon", a, s),
    "vbgnn_noreg": lambda X, a, s: run_vbgnn(X, "none", a, s),
    "notears": lambda X, a, s: baselines.notears_linear(X),
    "pc": lambda X, a, s: baselines.pc(X),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="ER2,ER4,SF4", help="comma list of <ER|SF><k>")
    ap.add_argument("--d", type=int, default=100)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--rho", type=float, default=0.3, help="within-module noise correlation")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--methods", default="vbgnn,vbgnn_shannon,notears,pc")
    ap.add_argument("--max-iter", type=int, default=3000)
    ap.add_argument("--param", default="logit", choices=["logit", "prob"])
    ap.add_argument("--alpha", type=float, default=0.05, help="FDR level for VB-GNN edge selection")
    ap.add_argument("--out", default="results/benchmark")
    ap.add_argument("--export-data", default=None, help="also write X / ground truth CSVs here "
                                                       "(for DAG-GNN, GraN-DAG, DCDI reference code)")
    ap.add_argument("--quick", action="store_true", help="d=20, n=500, 1 seed, 1500 iterations")
    a = ap.parse_args()
    if a.quick:
        a.d, a.n, a.seeds, a.max_iter = 20, 500, [0], 1500
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for g in a.graphs.split(","):
        gt, k = g[:2], int(g[2:])
        for seed in a.seeds:
            B = simulate_dag(a.d, k, gt, seed)
            X, _, _ = simulate_nonlinear_sem(B, a.n, rho=a.rho, seed=seed)
            X = (X - X.mean(0)) / X.std(0)
            if a.export_data:
                ed = Path(a.export_data)
                ed.mkdir(parents=True, exist_ok=True)
                np.savetxt(ed / f"{g}_seed{seed}_X.csv", X, delimiter=",")
                np.savetxt(ed / f"{g}_seed{seed}_B.csv", B, delimiter=",", fmt="%d")
            for meth in a.methods.split(","):
                t = time.time()
                try:
                    B_est = METHODS[meth](X, a, seed)
                except ImportError as e:
                    print(f"[skip] {meth}: {e}")
                    continue
                r = count_accuracy(B, B_est)
                r.update(graph=g, seed=seed, method=meth, n=a.n, rho=a.rho, sec=round(time.time() - t, 1))
                rows.append(r)
                print(f"{g} seed={seed} {meth:14s} SHD={r['shd']:4d} FDR={r['fdr']:.3f} "
                      f"TPR={r['tpr']:.3f} nnz={r['nnz']} ({r['sec']}s)", flush=True)
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    df = pd.DataFrame(rows)
    agg = df.groupby(["method", "graph"]).agg(SHD=("shd", "mean"), SHD_sd=("shd", "std"),
                                              FDR=("fdr", "mean"), FDR_sd=("fdr", "std"),
                                              TPR=("tpr", "mean")).reset_index()
    lines = [f"Benchmark: d={a.d}, n={a.n}, rho={a.rho}, seeds={a.seeds}", "",
             "| Method | Graph | SHD | FDR | TPR |", "|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        sd = "" if np.isnan(r.SHD_sd) else f" ± {r.SHD_sd:.1f}"
        fsd = "" if np.isnan(r.FDR_sd) else f" ± {r.FDR_sd:.2f}"
        lines.append(f"| {r.method} | {r.graph} | {r.SHD:.1f}{sd} | {r.FDR:.2f}{fsd} | {r.TPR:.2f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
