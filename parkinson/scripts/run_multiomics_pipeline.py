"""End-to-end multi-omics causal discovery pipeline (main text Sec. 4).

    python scripts/run_multiomics_pipeline.py --config configs/pd_synthetic.json --out results/pd_synthetic

Steps: load + residualise layers -> fit VB-GNN with adversarial nuisance
suppression -> dependency-aware FDR edge selection -> in silico do()
intervention -> causal flux per cell type -> clinical correlation ->
signature-reversal drug scores. Every number in the outputs is computed from
the data given in the config.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vbgnn import causal  # noqa: E402
from vbgnn.data import load_from_config  # noqa: E402
from vbgnn.metrics import count_accuracy  # noqa: E402
from vbgnn.model import VBGNN, VBGNNConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--max-iter", type=int, default=None, help="override model.max_iter")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X, N, cov, cell, A, cfg = load_from_config(a.config)
    base = Path(a.config).parent / cfg.get("data_dir", ".")
    names = list(X.columns)
    Xv = X.to_numpy()
    print(f"[data] n={Xv.shape[0]} samples, d={Xv.shape[1]} features, "
          f"prior edges={int(A.sum())}, nuisance dims={0 if N is None else N.shape[1]}")

    mcfg = dict(cfg.get("model", {}))
    if a.max_iter:
        mcfg["max_iter"] = a.max_iter
    model = VBGNN(VBGNNConfig(**mcfg), A_prior=A).fit(Xv, nuisance=N)
    print(f"[fit] done in {time.time() - t0:.1f}s; final terms: "
          + ", ".join(f"{k}={v:.3g}" for k, v in model.history[-1].items() if isinstance(v, float)))

    alpha = cfg.get("fdr_alpha", 0.05)
    S = model.select_edges(alpha)
    P = model.posterior_
    np.save(out / "posterior_edge_prob.npy", P)
    pd.DataFrame(P, index=names, columns=names).to_csv(out / "posterior_edge_prob.csv")
    rows = [(names[i], names[j], P[i, j], P[j, i]) for i, j in zip(*np.nonzero(S))]
    edges = pd.DataFrame(rows, columns=["source", "target", "pi", "pi_reverse"]).sort_values("pi", ascending=False)
    edges.to_csv(out / "selected_edges.csv", index=False)
    cycles = [(s, t) for s, t, *_ in rows if S[names.index(t), names.index(s)]]
    summary = {"n": int(Xv.shape[0]), "d": int(Xv.shape[1]), "fdr_alpha": alpha,
               "n_selected_edges": int(S.sum()), "posterior_threshold": model.threshold_,
               "expected_fdr": model.expected_fdr_, "two_cycles": cycles,
               "model_config": model.get_config()}
    print(f"[fdr] {int(S.sum())} edges at expected FDR {model.expected_fdr_:.3f} (alpha={alpha})")

    if cfg.get("truth"):
        T = pd.read_csv(base / cfg["truth"])
        B = np.zeros_like(S)
        for s, t in zip(T.source, T.target):
            if s in names and t in names:
                B[names.index(s), names.index(t)] = 1
        acc = count_accuracy(B, S)
        summary["recovery_vs_planted"] = acc
        found = [(s, t, round(float(P[names.index(s), names.index(t)]), 3)) for s, t in zip(T.source, T.target)]
        summary["planted_edge_posteriors"] = found
        print(f"[truth] SHD={acc['shd']} FDR={acc['fdr']:.2f} TPR={acc['tpr']:.2f}")

    iv = cfg.get("intervention")
    if iv:
        src, tgt = names.index(iv["source"]), names.index(iv["target"])
        val = iv.get("value", "low")
        if val == "low":
            val = float(np.quantile(Xv[:, src], 0.05))
        elif val == "zero":
            val = 0.0
        ng = cfg.get("n_graphs", 50)
        eff = causal.intervention_effect(model, Xv, src, val, tgt, N, n_graphs=ng)
        sd_y = float(Xv[:, tgt].std())
        summary["intervention"] = {"do": f"{iv['source']} = {val:.3f} (standardised units)",
                                   "target": iv["target"],
                                   "delta_E_target": eff["delta_mean"],
                                   "delta_sd_over_graphs": eff["delta_sd"],
                                   "posterior_P_decrease": eff["p_negative"],
                                   "delta_in_target_sd_units": eff["delta_mean"] / sd_y}
        print(f"[do] Delta E[{iv['target']}] = {eff['delta_mean']:.3f} +/- {eff['delta_sd']:.3f}; "
              f"P(decrease)={eff['p_negative']:.2f}")
        flux = causal.causal_flux(model, Xv, src, tgt, N, n_graphs=min(ng, 20))
        jflux = causal.jacobian_flux(model, Xv)
        fdf = pd.DataFrame({"sample_id": X.index, "causal_flux": flux, "jacobian_flux": jflux})
        if cell is not None:
            fdf["cell_type"] = cell
            summary["flux_by_cell_type"] = causal.flux_by_group(flux, cell, n_perm=5000)
            for g, r in summary["flux_by_cell_type"].items():
                print(f"[flux] {g:10s} mean={r['mean_flux']:.3f} n={r['n']} p_perm={r['p_perm']:.4f}")
        fdf.to_csv(out / "causal_flux_per_sample.csv", index=False)
        if cfg.get("clinical"):
            clin = pd.read_csv(base / cfg["clinical"], index_col=0)
            clin.index = clin.index.astype(str)
            clin = clin.reindex(X.index)
            summary["clinical_correlation"] = {}
            for c in clin.columns:
                ok = clin[c].notna().to_numpy()
                r, p = stats.spearmanr(flux[ok], clin[c].to_numpy()[ok])
                summary["clinical_correlation"][c] = {"spearman_r": float(r), "p": float(p)}
                print(f"[clinical] flux vs {c}: rho={r:.2f} p={p:.2g}")
        if cfg.get("drug_signatures"):
            g_model = causal.model_signature(model, Xv, src, val, N, n_graphs=ng)
            gm = pd.Series(g_model, index=names)
            sig = pd.read_csv(base / cfg["drug_signatures"], index_col=0)
            common = [f for f in sig.columns if f in gm.index]
            # signature reversal: compare drug effect with the disease direction (-g_model)
            fdr_used = model.expected_fdr_
            scores = {c: causal.causal_match_score(-gm[common], sig.loc[c, common], fdr_used)
                      for c in sig.index}
            sdf = pd.Series(scores, name="S_drug").sort_values()
            sdf.to_csv(out / "drug_scores.csv", header=True)
            summary["drug_scores"] = sdf.to_dict()
            print("[drugs] most negative S_drug (strongest reversal):")
            print(sdf.head(5).to_string())

    summary["runtime_sec"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[done] outputs in {out}")


if __name__ == "__main__":
    main()
