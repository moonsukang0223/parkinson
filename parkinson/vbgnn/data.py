"""Multi-omics data mapping and preprocessing (SI Sec. "Human Brain Multi-Omics
Data Mapping and Preprocessing").

Expected input (one CSV per molecular layer; cohort files
must first be exported to this layout):

    sample_id,feature_1,feature_2,...        # rows = individuals (e.g. projid)

Covariates CSV:  sample_id,age_death,msex,pmi,batch,apoe4,...
Cell-type CSV (optional): sample_id,cell_type
Prior edge list (optional): source,target  (feature names after prefixing)

Features are prefixed with their layer tag (``met:``, ``ac:``, ``rna:`` ...)
so that names stay unique across layers.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_layer(path, prefix: str, log_transform: bool = True, max_missing: float = 0.2,
               top_variance: int | None = None, keep: list | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.loc[:, df.isna().mean() <= max_missing]
    if log_transform:
        if (df.min(numeric_only=True) < 0).any():
            raise ValueError(f"{path}: negative values; set log_transform=false for this layer")
        df = np.log2(df + 1.0)
    df = df.fillna(df.median())
    if top_variance and df.shape[1] > top_variance:
        var = df.var().sort_values(ascending=False)
        cols = list(var.index[:top_variance])
        for k in keep or []:
            if k in df.columns and k not in cols:
                cols.append(k)
        df = df[cols]
    df.columns = [f"{prefix}:{c}" for c in df.columns]
    return df


def merge_layers(layers: list[pd.DataFrame]) -> pd.DataFrame:
    common = set(layers[0].index)
    for L in layers[1:]:
        common &= set(L.index)
    common = sorted(common)
    if not common:
        raise ValueError("no samples shared by all layers")
    return pd.concat([L.loc[common] for L in layers], axis=1)


def design_matrix(cov: pd.DataFrame) -> np.ndarray:
    """Intercept + numeric covariates + one-hot categorical covariates."""
    parts = [np.ones((len(cov), 1))]
    for c in cov.columns:
        col = cov[c]
        if pd.api.types.is_numeric_dtype(col) and col.nunique() > 2:
            v = col.fillna(col.median()).to_numpy(float)
            parts.append(((v - v.mean()) / (v.std() + 1e-12))[:, None])
        else:
            dummies = pd.get_dummies(col.astype(str), drop_first=True).to_numpy(float)
            if dummies.size:
                parts.append(dummies)
    return np.hstack(parts)


def residualize(X: pd.DataFrame, cov: pd.DataFrame) -> pd.DataFrame:
    """OLS residuals of every feature on the covariates (age, sex, PMI, batch ...)."""
    cov = cov.loc[X.index]
    D = design_matrix(cov)
    beta, *_ = np.linalg.lstsq(D, X.to_numpy(float), rcond=None)
    R = X.to_numpy(float) - D @ beta
    return pd.DataFrame(R, index=X.index, columns=X.columns)


def standardize(X: pd.DataFrame) -> pd.DataFrame:
    sd = X.std(ddof=0).replace(0, 1.0)
    return (X - X.mean()) / sd


def load_prior(path, feature_names: list[str]) -> np.ndarray:
    """Binary prior adjacency A_prior from a 'source,target' edge list."""
    idx = {f: i for i, f in enumerate(feature_names)}
    A = np.zeros((len(feature_names), len(feature_names)), dtype=int)
    if path is None:
        return A
    E = pd.read_csv(path)
    missing = 0
    for s, t in zip(E.iloc[:, 0].astype(str), E.iloc[:, 1].astype(str)):
        if s in idx and t in idx and s != t:
            A[idx[s], idx[t]] = 1
        else:
            missing += 1
    if missing:
        print(f"[prior] {missing} edges skipped (features not in the data matrix)")
    return A


def load_from_config(config_path):
    """Build (X, covariates, cell types, A_prior) from a JSON config.

    See configs/pd_synthetic.json for the schema.
    """
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text())
    base = cfg_path.parent / cfg.get("data_dir", ".")
    layers = [load_layer(base / L["file"], L["prefix"], L.get("log_transform", True),
                         L.get("max_missing", 0.2), L.get("top_variance"), L.get("keep"))
              for L in cfg["layers"]]
    X = merge_layers(layers)
    cov = pd.read_csv(base / cfg["covariates"], index_col=0)
    cov.index = cov.index.astype(str)
    X = X.loc[[s for s in X.index if s in cov.index]]
    cov = cov.loc[X.index]
    resid_cols = cfg.get("residualize_on", [])
    if resid_cols:
        X = residualize(X, cov[resid_cols])
    X = standardize(X)
    nuis_cols = cfg.get("nuisance", [])
    N = design_matrix(cov[nuis_cols])[:, 1:] if nuis_cols else None
    cell = None
    if cfg.get("cell_types"):
        ct = pd.read_csv(base / cfg["cell_types"], index_col=0)
        ct.index = ct.index.astype(str)
        cell = ct.reindex(X.index).iloc[:, 0].to_numpy()
    A = load_prior(base / cfg["prior"] if cfg.get("prior") else None, list(X.columns))
    return X, N, cov, cell, A, cfg
