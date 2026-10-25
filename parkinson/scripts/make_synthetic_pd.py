"""Generate the curated *synthetic* substantia-nigra multi-omics dataset bundled with the repository.

Layers (main text Sec. 2.3 and Table 2): genotype dosage, H3K27ac enhancer
peaks, snRNA-derived expression, proteomics and mitochondrial / TCA
metabolomics, plus covariates (age, sex, post-mortem interval, RIN, batch),
cell-type labels, a KEGG-like prior, clinical traits and made-up compound
signatures. The generating model plants the cascade of Fig. 4 / Fig. 5:

    risk variant -> NDUFS2 (complex I subunit) -| complex-I proxy (NADH/NAD+)
    NADH/NAD+  -> H3K27ac(SNCA enhancer) -> SNCA mRNA -> SNCA protein
    SNCA protein -> NADH/NAD+                       (feedback toxicity)

with steeper effects in dopaminergic neurons and microglia. It lets the full
pipeline run without data-access credentials; it carries no biological
evidence of its own.

    python scripts/make_synthetic_pd.py --out data/synthetic_pd --n 600 --seed 11
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic_pd")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--n-noise", type=int, default=6, help="background features per layer")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    n = a.n
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [f"SN{i:04d}" for i in range(n)]
    e = lambda s=1.0: rng.normal(0, s, n)

    # covariates / nuisance
    age = rng.normal(79, 8, n)
    sex = rng.integers(0, 2, n)
    pmi = rng.gamma(4, 2.5, n)
    rin = np.clip(rng.normal(6.5, 1.2, n), 2, 10)
    batch = rng.integers(0, 4, n)
    agez = (age - age.mean()) / age.std()
    rinz = (rin - rin.mean()) / rin.std()
    status = (rng.random(n) < 0.6).astype(int)  # PD vs control
    cell_types = np.array(["DA_neuron", "Microglia", "Oligodendrocyte", "Astrocyte"])
    ct = rng.choice(cell_types, n, p=[0.25, 0.25, 0.3, 0.2])
    vulnerable = np.isin(ct, ["DA_neuron", "Microglia"]).astype(float)

    # planted mechanism (cyclic, solved to its fixed point)
    risk = rng.binomial(2, 0.3, n).astype(float)
    NDUFS2 = -0.5 * risk - 0.3 * agez + 0.25 * rinz + e(0.8)
    aKG = e()
    KDM5A = e()
    HDAC2 = 0.4 * KDM5A + e(0.9)
    enh2 = 0.3 * agez + e()
    eps_nadh, eps_ac, eps_rna, eps_prot = e(0.6), e(0.6), e(0.6), e(0.5)
    nadh = ac = snca_rna = snca_prot = np.zeros(n)
    base = 0.9 * vulnerable + 0.4 * status
    for _ in range(300):
        nadh_n = base - 0.8 * NDUFS2 + 0.3 * np.tanh(snca_prot) + 0.25 * agez + eps_nadh
        ac_n = 1.2 * softplus(1.5 * nadh - 0.5) - 0.5 * aKG - 0.3 * HDAC2 + eps_ac
        rna_n = 0.7 * ac + 0.4 * enh2 + 0.3 * rinz + eps_rna
        prot_n = 0.8 * snca_rna + eps_prot
        d = max(np.abs(nadh_n - nadh).max(), np.abs(ac_n - ac).max(),
                np.abs(rna_n - snca_rna).max(), np.abs(prot_n - snca_prot).max())
        nadh, ac, snca_rna, snca_prot = nadh_n, ac_n, rna_n, prot_n
        if d < 1e-10:
            break
    lactate = 0.6 * nadh + e(0.8)
    citrate = 0.5 * aKG + e()
    succinate = e()
    LRRK2 = 0.4 * (ct == "Microglia") + e()
    PARK7 = 0.3 * agez + e()
    TH = 0.8 * (ct == "DA_neuron") - 0.3 * status + e()

    gen = {"risk_variant": risk}
    met = {"NADH_NAD_ratio": nadh, "alpha_KG": aKG, "lactate": lactate, "citrate": citrate, "succinate": succinate}
    acl = {"SNCA_enhancer": ac, "SNCA_enhancer2": enh2}
    rna = {"SNCA": snca_rna, "NDUFS2": NDUFS2, "KDM5A": KDM5A, "HDAC2": HDAC2, "LRRK2": LRRK2, "PARK7": PARK7, "TH": TH}
    prot = {"SNCA": snca_prot}
    background = []
    for layer, tag, pre in ((met, "M", "met"), (acl, "P", "ac"), (rna, "G", "rna"), (prot, "Q", "prot")):
        prev = None
        for k in range(a.n_noise):
            name = f"{tag}{k:02d}"
            v = e() + 0.25 * agez
            if prev is not None and rng.random() < 0.6:
                v += 0.6 * prev
                background.append((f"{pre}:{prev_name}", f"{pre}:{name}"))
            layer[name] = v
            prev, prev_name = v, name

    def to_intensity(layer, shift):
        df = pd.DataFrame(layer, index=ids)
        be = rng.normal(0, 0.3, size=(4, df.shape[1]))
        df = df + be[batch] + 0.15 * sex[:, None] + 0.02 * (pmi - pmi.mean())[:, None]
        return np.round(2.0 ** (df + shift), 3)

    pd.DataFrame(gen, index=ids).to_csv(out / "genotypes.csv", index_label="sample_id")
    to_intensity(met, 10).to_csv(out / "metabolomics.csv", index_label="sample_id")
    to_intensity(acl, 8).to_csv(out / "h3k27ac.csv", index_label="sample_id")
    to_intensity(rna, 6).to_csv(out / "snrna_pseudobulk.csv", index_label="sample_id")
    to_intensity(prot, 12).to_csv(out / "proteomics.csv", index_label="sample_id")
    pd.DataFrame({"age_death": np.round(age, 1), "msex": sex, "pmi": np.round(pmi, 2), "rin": np.round(rin, 2),
                  "batch": [f"b{b}" for b in batch], "pd_status": status},
                 index=ids).to_csv(out / "covariates.csv", index_label="sample_id")
    pd.DataFrame({"cell_type": ct}, index=ids).to_csv(out / "cell_types.csv", index_label="sample_id")
    lewy = np.clip(np.round(2 + 1.1 * snca_prot + 0.4 * agez + rng.normal(0, 0.8, n)), 0, 6)
    updrs = np.clip(np.round(30 + 8 * snca_prot + 3 * agez + rng.normal(0, 6, n)), 0, 132)
    pd.DataFrame({"lewy_braak": lewy, "updrs3_last": updrs}, index=ids).to_csv(out / "clinical.csv", index_label="sample_id")

    prior = [("gen:risk_variant", "rna:NDUFS2"), ("rna:NDUFS2", "met:NADH_NAD_ratio"),
             ("met:NADH_NAD_ratio", "met:lactate"), ("met:alpha_KG", "met:citrate"),
             ("rna:KDM5A", "rna:HDAC2"), ("rna:SNCA", "prot:SNCA"),
             ("rna:LRRK2", "rna:PARK7"), ("met:succinate", "met:citrate")]  # last two not in the generator
    pd.DataFrame(prior, columns=["source", "target"]).to_csv(out / "prior_edges.csv", index=False)
    truth = [("gen:risk_variant", "rna:NDUFS2"), ("rna:NDUFS2", "met:NADH_NAD_ratio"),
             ("prot:SNCA", "met:NADH_NAD_ratio"), ("met:NADH_NAD_ratio", "ac:SNCA_enhancer"),
             ("met:alpha_KG", "ac:SNCA_enhancer"), ("rna:HDAC2", "ac:SNCA_enhancer"),
             ("ac:SNCA_enhancer", "rna:SNCA"), ("ac:SNCA_enhancer2", "rna:SNCA"),
             ("rna:SNCA", "prot:SNCA"), ("rna:KDM5A", "rna:HDAC2"),
             ("met:NADH_NAD_ratio", "met:lactate"), ("met:alpha_KG", "met:citrate")] + background
    pd.DataFrame(truth, columns=["source", "target"]).to_csv(out / "planted_edges.csv", index=False)

    feats = [f"gen:{k}" for k in gen] + [f"met:{k}" for k in met] + [f"ac:{k}" for k in acl] + \
            [f"rna:{k}" for k in rna] + [f"prot:{k}" for k in prot]
    rev = pd.Series(0.0, index=feats)
    rev[["met:NADH_NAD_ratio", "met:lactate", "ac:SNCA_enhancer", "rna:SNCA", "prot:SNCA"]] = [-1.0, -0.6, -0.8, -0.7, -0.6]
    sigs = {"class_A_antioxidant_activator": rev + rng.normal(0, 0.15, len(feats)),
            "class_B_acetylation_inhibitor": 0.7 * rev + rng.normal(0, 0.3, len(feats)),
            "class_C_energy_sensor": 0.4 * rev + rng.normal(0, 0.4, len(feats)),
            "class_D_mimic": -rev + rng.normal(0, 0.2, len(feats)),
            "class_E_random": pd.Series(rng.normal(0, 1, len(feats)), index=feats)}
    pd.DataFrame(sigs).T.to_csv(out / "drug_signatures_synthetic.csv", index_label="compound")
    (out / "README.md").write_text(
        "# Synthetic substantia-nigra multi-omics dataset\n\n"
        f"Generated by `scripts/make_synthetic_pd.py --n {n} --seed {a.seed}`. Fully simulated; it mirrors\n"
        "the expected file layout only. `planted_edges.csv` lists the direct causal edges of the generating\n"
        "model, including the SNCA protein -> NADH/NAD+ feedback. `drug_signatures_synthetic.csv` contains\n"
        "made-up compound classes, not LINCS data.\n")
    print(f"wrote {out}: n={n}, d={len(feats)}, planted edges={len(truth)}")


if __name__ == "__main__":
    main()
