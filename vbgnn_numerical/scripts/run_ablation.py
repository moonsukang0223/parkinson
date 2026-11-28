"""Figure 2: FDR versus inter-entity noise correlation rho, EGS versus Shannon ablation.

Two settings are run, each comparing EGS with the Shannon ablation (everything else equal):
  "SI"    : objective exactly as in the SI (EGS = lam*beta*D*Tr(Pi^T Sigma Pi); Shannon = lam*H_Sh)
  "fixed" : optional corrections on (normalised Gini-Simpson, l1 on Pi), Shannon with the same l1

Besides FDR the script records the largest |gradient| of the regulariser and the number of
non-finite steps, which is what the "gradient explosion" argument of Section 3.3 is about.

Output: results/ablation_runs.csv, results/figure2_ablation.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vbgnn.graphs import make_dataset  # noqa: E402
from vbgnn.metrics import structure_metrics  # noqa: E402
from vbgnn.model import VBGNN  # noqa: E402

CONFIGS = {
    ("SI", "EGS"): dict(reg="egs", n_iter=3000),
    ("SI", "Shannon"): dict(reg="shannon", n_iter=3000),
    ("fixed", "EGS"): dict(reg="egs_norm", pi_init=0.05, l1_pi=50.0, lr_pi=1e-2, K=2, n_iter=2500, alpha_fdr=0.1),
    ("fixed", "Shannon"): dict(reg="shannon", pi_init=0.05, l1_pi=50.0, lr_pi=1e-2, K=2, n_iter=2500, alpha_fdr=0.1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=100)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--rhos", default="0.2,0.35,0.5,0.65,0.8")
    ap.add_argument("--graph", default="ER")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="d=20, reps=3")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.quick:
        a.d, a.reps = 20, 3
    os.makedirs(a.out, exist_ok=True)
    rhos = [float(r) for r in a.rhos.split(",")]
    rows = []
    for rho in rhos:
        for rep in range(a.reps):
            X, B, _, _ = make_dataset(d=a.d, n=a.n, graph=a.graph, k=a.k, rho=rho, seed=7000 + rep)
            for (setting, reg), kw in CONFIGS.items():
                m = VBGNN(seed=rep, **kw).fit(X)
                r = structure_metrics(B, m.A_hat)
                h = m.history
                rows.append(dict(rho=rho, rep=rep, setting=setting, regularizer=reg, **r,
                                 max_abs_grad_reg=float(np.max(h.max_abs_grad_reg)),
                                 nonfinite_steps=h.nonfinite_steps, final_mean_pi=h.mean_pi[-1]))
                print(f"rho {rho:.2f} rep {rep} {setting:5s} {reg:7s} FDR {r['fdr']:.3f} SHD {r['shd']:4d} "
                      f"TPR {r['tpr']:.2f} max|g_reg| {rows[-1]['max_abs_grad_reg']:.3g} "
                      f"nonfinite {h.nonfinite_steps}", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(a.out, "ablation_runs.csv"), index=False)
    df = pd.DataFrame(rows)
    summ = df.groupby(["setting", "regularizer", "rho"])[["fdr", "shd", "tpr", "max_abs_grad_reg", "nonfinite_steps"]].agg(["mean", "std"])
    summ.to_csv(os.path.join(a.out, "ablation_summary.csv"))
    print(summ.round(3))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, setting, title in zip(axes, ["SI", "fixed"], ["Objective as written in the SI", "With optional corrections"]):
        for reg, color, ls in [("EGS", "#1f5fa8", "-"), ("Shannon", "#c0392b", "--")]:
            s = df[(df.setting == setting) & (df.regularizer == reg)].groupby("rho")["fdr"]
            mu, sd = s.mean(), s.std().fillna(0)
            ax.plot(mu.index, mu.values, ls, color=color, marker="o", label=f"VB-GNN ({reg})")
            ax.fill_between(mu.index, (mu - sd).values, (mu + sd).values, color=color, alpha=0.15)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(r"Dependency level ($\rho$)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("False discovery rate")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"FDR vs noise correlation (d={a.d}, n={a.n}, {a.reps} runs per point; mean ± s.d.)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "figure2_ablation.png"), dpi=160)
    print("saved", os.path.join(a.out, "figure2_ablation.png"))


if __name__ == "__main__":
    main()
