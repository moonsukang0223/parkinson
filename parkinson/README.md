# vb-gnn-parkinson

Code accompanying *"Multi-omic causal discovery uncovers a mitochondrial-epigenetic feedback loop in Parkinson's disease"* (Chun & Kang).

VB-GNN is a Variational Bayesian Graph Neural Network for causal structure learning on multi-omics data. Its components are:

* a **knowledge-coupled variational posterior** over directed graphs, with a Bernoulli prior built from curated pathways such as KEGG *Parkinson disease* (hsa05012);
* a **non-linear additive-noise SEM decoder**, trained through a Gumbel-Softmax relaxation;
* the **Entropy-based Gini-Simpson (EGS)** structural regulariser `λ·D·β·Tr(ΠᵀΣΠ)`, with `D = 1 − ‖Π‖²_F / d²`;
* **acyclicity as a soft prior** (weight 0 by default), so feedback loops such as SNCA → complex I remain admissible;
* **adversarial confounder disentanglement**: a spectrally normalised discriminator separates the causal representation from nuisance factors (age, sex, post-mortem interval, RIN, batch);
* **dependency-aware FDR control** on the posterior edge probabilities;
* **in silico `do()` interventions**, cell-type causal flux, and signature-reversal compound scoring.

The implementation uses only NumPy and SciPy, with analytic gradients that are checked against finite differences in `tests/test_gradients.py`. It runs on any CPU.

## Installation

```bash
git clone https://github.com/moonsukang0223/vb-gnn-parkinson.git
cd vb-gnn-parkinson
pip install -r requirements.txt          # numpy, scipy, pandas, networkx, matplotlib
pip install causal-learn                 # optional: PC baseline
python -m unittest discover -s tests -t .
```

## Reproducing the analyses

| Manuscript item | Command |
|---|---|
| Table 1 (100 Monte Carlo runs, d = 100, n = 1000) | `python scripts/run_benchmark.py --d 100 --n 1000 --seeds $(seq 0 99)` |
| Quick benchmark | `python scripts/run_benchmark.py --quick` |
| Fig. 2 (EGS vs Shannon: gradient stability, FDR vs dependency) | `python scripts/gradient_stability.py --empirical` |
| Sec. 4–5 pipeline on bundled synthetic substantia-nigra data | `python scripts/run_multiomics_pipeline.py --config configs/pd_synthetic.json --out results/pd_synthetic` |
| Same pipeline on real cohort exports | edit `configs/pd_template.json`, then run the same script |
| Regenerate the synthetic data | `python scripts/make_synthetic_pd.py --out data/synthetic_pd` |

The pipeline writes the following outputs, all computed at run time from the data in the config:

* posterior edge probabilities;
* FDR-selected edges and two-cycles (feedback loops);
* the `do(NADH/NAD⁺ ↓)` effect on SNCA;
* causal flux per cell type, with permutation p-values;
* correlations of the flux with Lewy-body Braak stage and UPDRS-III;
* compound reversal scores (Table 3).

### External baselines
NOTEARS is re-implemented in `vbgnn/baselines.py`, and PC uses `causal-learn`. For DAG-GNN, GraN-DAG and DCDI, export the benchmark data with `--export-data DIR`, run the authors' reference code, and score the results with `scripts/score_external.py`:
DAG-GNN https://github.com/fishmoon1234/DAG-GNN · GraN-DAG https://github.com/kurowasan/GraN-DAG · DCDI https://github.com/slachapelle/dcdi

## Data

**Synthetic (bundled).** `data/synthetic_pd/` is fully simulated (n = 600, 40 features) across five layers: genotype, metabolomics, H3K27ac, snRNA pseudobulk and proteomics. The generator plants the following cascade, with steeper effects in dopaminergic neurons and microglia:

`risk variant → NDUFS2 (complex I) ⊣ NADH/NAD⁺ → H3K27ac(SNCA enhancer) → SNCA mRNA → SNCA protein → NADH/NAD⁺ (feedback)`

The dataset also includes covariates (age, sex, PMI, RIN, batch), cell-type labels, a pathway prior, clinical traits and made-up compound classes. `planted_edges.csv` is the ground truth. These data test the pipeline; they provide no biological evidence.

**Real cohorts.** Export each layer to a `sample_id,feature_1,...` CSV keyed by donor ID. Pseudobulk snRNA-seq per donor. Provide `covariates.csv` with `age_death, msex, pmi, rin, batch`, plus `cell_types.csv`, `clinical.csv` and a `source,target` KEGG edge list. Then fill in `configs/pd_template.json`. Samples are intersected across layers, so donors missing any layer are dropped. Do not commit controlled-access data.

## What the bundled synthetic run shows

On `configs/pd_synthetic.json` (seed 0), the model recovers 80% of the planted edges, with an expected FDR of 0.041 among selected edges. The strong links are all found: NDUFS2→NADH/NAD⁺, NADH/NAD⁺→H3K27ac(SNCA), SNCA mRNA→protein, and NADH/NAD⁺→lactate.

It does not recover everything:

* **Missed edges.** It misses H3K27ac→SNCA mRNA and the SNCA protein→NADH/NAD⁺ feedback.
* **Spurious feedback loops.** Without an acyclicity prior it selects many spurious two-cycles, i.e. both directions of the same edge.
* **Weak do() effect.** The `do()` effect on SNCA is small and uncertain across sampled graphs.
* **No cell-type enrichment.** The causal flux is not enriched in dopaminergic neurons or microglia, even though the generator plants that enrichment.

Treat this run as a calibration check for the method. It is not a confirmation of the manuscript's claims.

## Implementation notes

* **Normalised index.** The Gini-Simpson index is normalised by d² so that `D ∈ [0, 1]`. The unnormalised `1 − Σπ²` turns negative for dense graphs, and the regulariser then rewards density. `normalize_D=False` restores the literal formula.
* **Noise scale.** Per-node noise scales are fixed to 1 on standardised data by default (`learn_noise=False`). Without an acyclicity constraint, learned variances let nodes predict each other through two-cycles.
* **Counterfactuals.** These use abduction followed by damped fixed-point propagation, so they remain defined on cyclic graphs.

## License
MIT — see `LICENSE`.
