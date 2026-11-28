"""Real-data pipeline (main text Sections 2.3, 4, 5): multi-omic layers -> causal graph ->
causal flux per cell type -> in-silico do-interventions.

Inputs (CSV, first column = sample ID):
  --layers      one or more files  name=path  (samples x features), e.g. rna=rna.csv atac=h3k27ac.csv
  --nuisance    samples x covariates (PMI, RIN, age, sex, batch ...); categorical columns are one-hot coded
  --prior       optional feature x feature 0/1 matrix (e.g. KEGG PD pathway mapping), header = features
  --groups      optional samples x 1 file with a group label per sample (e.g. cell type / pseudobulk)
  --status      optional samples x 1 file with 1 = PD case, 0 = control (for the signature score)
  --intervene   optional "feature=value" items, value in standard units or 'control' (control mean)

Outputs (in --out): edges.csv (selected edges with posterior probabilities), edge_probabilities.csv,
causal_flux.csv, interventions.csv, run_config.json.

Missing layers: by default only samples present in every layer are used ("--missing intersect");
"--missing mean" mean-imputes missing layers instead.  (The paper says missing layers are handled
inside the variational model; that is not specified in enough detail to implement, so it is not
claimed here.)

The 'signature score' printed for interventions is this code's operationalisation of the paper's
"causal match score" (which the paper does not define): the cosine similarity between the
intervention-induced shift of the features and the PD-minus-control mean difference.  Negative =
the intervention moves samples away from the PD signature.

Run `python scripts/run_real_data.py --demo` for an end-to-end example on synthetic layers.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vbgnn.adversarial import AdversarialAdjuster  # noqa: E402
from vbgnn.model import VBGNN, VBGNNConfig  # noqa: E402


def load_layers(specs, missing):
    frames = {}
    for spec in specs:
        name, path = spec.split("=", 1)
        df = pd.read_csv(path, index_col=0)
        df.columns = [f"{name}:{c}" for c in df.columns]
        frames[name] = df
    if missing == "intersect":
        ids = sorted(set.intersection(*(set(f.index) for f in frames.values())))
        X = pd.concat([f.loc[ids] for f in frames.values()], axis=1)
    else:
        X = pd.concat(frames.values(), axis=1, join="outer")
        X = X.fillna(X.mean())
    X = X.loc[:, X.std() > 0]
    return (X - X.mean()) / X.std()


def make_demo(out):
    """Synthetic 3-layer data with a planted loop  mito -> metab -> h3k27ac -> snca -> mito."""
    rng = np.random.default_rng(0)
    n = 400
    status = rng.integers(0, 2, n)
    pmi = rng.normal(size=n); batch = rng.integers(0, 3, n)
    mito = -0.8 * status + rng.normal(0, 0.6, n)
    for _ in range(3):                                   # settle the feedback loop
        metab = 0.9 * mito + rng.normal(0, 0.4, n)
        ac = -0.8 * np.tanh(metab) + 0.5 * pmi + rng.normal(0, 0.4, n)
        snca = 0.9 * ac + 0.3 * batch + rng.normal(0, 0.4, n)
        mito = -0.8 * status - 0.3 * snca + rng.normal(0, 0.4, n)
    ids = [f"S{i:03d}" for i in range(n)]
    noise = lambda k: rng.normal(size=(n, k))
    pd.DataFrame(np.c_[mito, metab, noise(4)], index=ids,
                 columns=["ComplexI", "NAD_ratio"] + [f"met{i}" for i in range(4)]).to_csv(f"{out}/metab.csv")
    pd.DataFrame(np.c_[ac, noise(4)], index=ids,
                 columns=["H3K27ac_SNCA"] + [f"peak{i}" for i in range(4)]).to_csv(f"{out}/epi.csv")
    pd.DataFrame(np.c_[snca, noise(4)], index=ids,
                 columns=["SNCA"] + [f"gene{i}" for i in range(4)]).to_csv(f"{out}/rna.csv")
    pd.DataFrame({"PMI": pmi, "batch": batch.astype(str)}, index=ids).to_csv(f"{out}/nuisance.csv")
    pd.DataFrame({"status": status}, index=ids).to_csv(f"{out}/status.csv")
    pd.DataFrame({"group": np.where(rng.uniform(size=n) < 0.5, "DA_neuron", "microglia")}, index=ids).to_csv(f"{out}/groups.csv")
    return [f"metab={out}/metab.csv", f"epi={out}/epi.csv", f"rna={out}/rna.csv"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", nargs="*")
    ap.add_argument("--nuisance")
    ap.add_argument("--prior")
    ap.add_argument("--groups")
    ap.add_argument("--status")
    ap.add_argument("--intervene", nargs="*", default=[])
    ap.add_argument("--missing", choices=["intersect", "mean"], default="intersect")
    ap.add_argument("--config", default="fixed", choices=["SI", "fixed"],
                    help="SI = objective exactly as in the SI; fixed = with optional corrections")
    ap.add_argument("--alpha-fdr", type=float, default=0.1)
    ap.add_argument("--n-iter", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/real_data")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.demo:
        d = os.path.join(a.out, "demo_inputs"); os.makedirs(d, exist_ok=True)
        a.layers = make_demo(d)
        a.nuisance, a.status, a.groups = f"{d}/nuisance.csv", f"{d}/status.csv", f"{d}/groups.csv"
        a.intervene = a.intervene or ["metab:ComplexI=control"]

    X = load_layers(a.layers, a.missing)
    ids, feats = X.index, list(X.columns)
    print(f"{len(ids)} samples x {len(feats)} features")
    status = pd.read_csv(a.status, index_col=0).iloc[:, 0].reindex(ids).values if a.status else None
    groups = pd.read_csv(a.groups, index_col=0).iloc[:, 0].reindex(ids).values if a.groups else None

    Xv = X.values
    if a.nuisance:
        Nf = pd.get_dummies(pd.read_csv(a.nuisance, index_col=0).reindex(ids), drop_first=True).astype(float)
        Xv = AdversarialAdjuster(seed=a.seed).fit_transform(Xv, Nf.values)
        Xv = (Xv - Xv.mean(0)) / Xv.std(0)
        print(f"adjusted for {Nf.shape[1]} nuisance columns")

    A_prior = None
    if a.prior:
        P = pd.read_csv(a.prior, index_col=0).reindex(index=feats, columns=feats).fillna(0).values
        A_prior = np.where(P > 0, 2.0, -2.0)            # Sigmoid(+-2) = 0.88 / 0.12

    if a.config == "SI":
        cfg = VBGNNConfig(reg="egs", n_iter=a.n_iter, alpha_fdr=a.alpha_fdr, seed=a.seed)
    else:
        cfg = VBGNNConfig(reg="egs_norm", pi_init=None if A_prior is not None else 0.05, l1_pi=50.0,
                          lr_pi=1e-2, K=2, n_iter=a.n_iter, alpha_fdr=a.alpha_fdr, seed=a.seed,
                          logdet=len(feats) <= 60)
    m = VBGNN(cfg).fit(Xv, A_prior=A_prior)

    Pi = pd.DataFrame(m.Pi, index=feats, columns=feats)
    Pi.to_csv(f"{a.out}/edge_probabilities.csv")
    src, dst = np.nonzero(m.A_hat)
    edges = pd.DataFrame({"source": [feats[i] for i in src], "target": [feats[j] for j in dst],
                          "posterior_prob": m.Pi[src, dst], "weight": m.theta["W"][src, dst]})
    edges = edges.sort_values("posterior_prob", ascending=False)
    edges.to_csv(f"{a.out}/edges.csv", index=False)
    print(f"{len(edges)} edges selected at posterior FDR {a.alpha_fdr} (posterior mean FDP {m.posterior_fdr:.3f})")
    print(edges.head(15).to_string(index=False))

    flux = m.causal_flux(Xv, groups)
    pd.DataFrame(flux, index=feats).to_csv(f"{a.out}/causal_flux.csv")

    rows = []
    sig = None
    if status is not None:
        sig = Xv[status == 1].mean(0) - Xv[status == 0].mean(0)
    for item in a.intervene:
        name, val = item.split("=")
        j = feats.index(name)
        if val == "control":
            if status is None:
                raise SystemExit("'control' needs --status")
            v = np.full(len(ids), Xv[status == 0, j].mean())
            target = status == 1
        else:
            v = np.full(len(ids), float(val)); target = np.ones(len(ids), bool)
        Xdo, conv, its = m.intervene(Xv, {j: v}, counterfactual=True)
        shift = (Xdo - Xv)[target].mean(0)
        keep = np.arange(len(feats)) != j                 # score only downstream features, not the clamped node
        s_k = shift[keep]
        if sig is None or np.linalg.norm(s_k) < 1e-10:
            score = np.nan                                 # no downstream effect -> no score
        else:
            score = float(s_k @ sig[keep] / (np.linalg.norm(s_k) * np.linalg.norm(sig[keep])))
        for k, f in enumerate(feats):
            rows.append({"intervention": item, "feature": f, "mean_shift": shift[k],
                         "converged": conv, "iterations": its, "signature_score": score})
        print(f"do({item}): converged={conv} ({its} it), signature score={score:+.3f}")
        top = np.argsort(-np.abs(shift))[:6]
        print("   largest shifts:", ", ".join(f"{feats[k]} {shift[k]:+.3f}" for k in top))
    pd.DataFrame(rows).to_csv(f"{a.out}/interventions.csv", index=False)
    with open(f"{a.out}/run_config.json", "w") as f:
        json.dump({k: (v if not isinstance(v, np.ndarray) else "array") for k, v in vars(cfg).items()}, f, indent=2, default=str)


if __name__ == "__main__":
    main()
