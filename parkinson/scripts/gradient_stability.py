"""Gradient stability of EGS vs Shannon regularisation (Proposition 1, Theorem 1, Fig. 1a).

Panel a (analytic): |dL/dpi| and |d^2L/dpi^2| of the Shannon entropy and of the
EGS structural loss as pi -> 0.
Panel b (--empirical): VB-GNN trained with the paper-literal parameterisation
(param='prob', Pi updated directly as in Algorithm 1) using EGS vs Shannon
regularisation, across increasing inter-entity dependency rho; reports FDR,
SHD and the largest |dL/dPi| observed during training.

    python scripts/gradient_stability.py --empirical --d 20 --n 500 --seeds 0 1 2
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vbgnn import regularizers as R  # noqa: E402
from vbgnn.metrics import count_accuracy  # noqa: E402
from vbgnn.model import VBGNN, VBGNNConfig  # noqa: E402
from vbgnn.simulation import simulate_dag, simulate_nonlinear_sem  # noqa: E402


def analytic(ax1, ax2, d=20, rho=0.6):
    pis = np.logspace(-8, np.log10(0.5), 200)
    Sigma = (1 - rho) * np.eye(d) + rho * np.ones((d, d))
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 0.3, size=(d, d))
    g_egs, h_egs = [], []
    for p in pis:
        P = base.copy()
        P[0, 1] = p
        _, g = R.egs_struct_loss(P, Sigma)
        g_egs.append(abs(g[0, 1]))
        e = 1e-5
        P2 = P.copy(); P2[0, 1] = p + e
        _, g2 = R.egs_struct_loss(P2, Sigma)
        h_egs.append(abs((g2[0, 1] - g[0, 1]) / e))
    g_sh = np.abs(np.log(1 - pis) - np.log(pis))
    h_sh = np.abs(R.shannon_second_derivative(pis))
    ax1.loglog(pis, g_sh, label="Shannon  |dH/dπ|", color="#d62728")
    ax1.loglog(pis, g_egs, label="EGS  |dL_struct/dπ|", color="#1f77b4")
    ax1.set_xlabel("edge probability π"); ax1.set_ylabel("gradient magnitude")
    ax1.set_title("a  First derivative"); ax1.legend(frameon=False)
    ax2.loglog(pis, h_sh, label="Shannon  |d²H/dπ²|", color="#d62728")
    ax2.loglog(pis, np.maximum(h_egs, 1e-12), label="EGS  |d²L_struct/dπ²|", color="#1f77b4")
    ax2.set_xlabel("edge probability π"); ax2.set_ylabel("curvature magnitude")
    ax2.set_title("b  Second derivative"); ax2.legend(frameon=False)
    return pd.DataFrame({"pi": pis, "shannon_grad": g_sh, "egs_grad": g_egs,
                         "shannon_curv": h_sh, "egs_curv": h_egs})


def empirical(args):
    rows = []
    for rho in args.rhos:
        for seed in args.seeds:
            B = simulate_dag(args.d, 2, "SF", seed)
            X, _, _ = simulate_nonlinear_sem(B, args.n, rho=rho, seed=seed)
            X = (X - X.mean(0)) / X.std(0)
            for reg in ("egs", "shannon"):
                m = VBGNN(VBGNNConfig(reg=reg, param="prob", lam=args.lam, max_iter=args.max_iter,
                                      seed=seed, log_every=1)).fit(X)
                r = count_accuracy(B, m.select_edges(0.05, dag=True))
                gmax = max(h["grad_pi_max"] for h in m.history)
                rows.append(dict(rho=rho, seed=seed, reg=reg, shd=r["shd"], fdr=r["fdr"], tpr=r["tpr"],
                                 max_grad_pi=gmax, diverged=bool(m.history[-1].get("diverged", False))))
                print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/stability")
    ap.add_argument("--empirical", action="store_true")
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--d", type=int, default=20)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--lam", type=float, default=0.01, help="regulariser weight for both variants")
    ap.add_argument("--max-iter", type=int, default=1500)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ncol = 3 if a.empirical else 2
    fig, axes = plt.subplots(1, ncol, figsize=(4.6 * ncol, 3.8))
    analytic(axes[0], axes[1]).to_csv(out / "analytic_gradients.csv", index=False)
    if a.empirical:
        df = empirical(a)
        df.to_csv(out / "empirical_fdr_vs_rho.csv", index=False)
        s = df.groupby(["reg", "rho"]).fdr.agg(["mean", "std"]).reset_index()
        for reg, col in (("shannon", "#d62728"), ("egs", "#1f77b4")):
            t = s[s.reg == reg]
            axes[2].errorbar(t.rho, t["mean"], yerr=t["std"].fillna(0), marker="o", color=col,
                             label=reg.upper() if reg == "egs" else "Shannon", capsize=3)
        axes[2].set_xlabel("inter-entity dependency ρ"); axes[2].set_ylabel("FDR")
        axes[2].set_title("c  FDR vs dependency"); axes[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "gradient_stability.png", dpi=200)
    fig.savefig(out / "gradient_stability.pdf")
    print(f"saved figures to {out}")


if __name__ == "__main__":
    main()
