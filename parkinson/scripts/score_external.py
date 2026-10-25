"""Score adjacency matrices produced by external reference implementations
(DAG-GNN, GraN-DAG, DCDI, ...) against the ground truth exported by
``run_benchmark.py --export-data DIR``.

    python scripts/score_external.py --truth DIR/ER2_seed0_B.csv --est dcdi_ER2_seed0.csv --method DCDI
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vbgnn.metrics import count_accuracy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True)
    ap.add_argument("--est", required=True, help="CSV/NPY adjacency, nonzero = edge i->j")
    ap.add_argument("--method", default="external")
    ap.add_argument("--threshold", type=float, default=0.0, help="|w| > threshold counts as an edge")
    a = ap.parse_args()
    B = np.loadtxt(a.truth, delimiter=",")
    W = np.load(a.est) if a.est.endswith(".npy") else np.loadtxt(a.est, delimiter=",")
    r = count_accuracy(B, (np.abs(W) > a.threshold).astype(int))
    print(a.method, r)


if __name__ == "__main__":
    main()
