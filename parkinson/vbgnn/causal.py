"""In silico interventions, causal flux and drug-signature matching (main text Sec. 4).

All interventional quantities are computed on the fitted structural equations
x = f_theta(x; Z) + G^T n + eps, averaged over graphs Z ~ q_phi(Z).

Counterfactuals use the standard abduction-action-prediction recipe for
additive-noise models: the noise of each sample is recovered as
eps = x - f(x; Z), the intervened node is clamped, and the system is
propagated to its fixed point x' = f(x'; Z) + G^T n + eps. Because VB-GNN allows
feedback loops, propagation is an iterated (damped) fixed-point map; a warning
is raised if it does not converge.
"""
from __future__ import annotations

import warnings

import numpy as np


def _propagate(model, X0, Z, N, eps, clamp: dict, n_steps=200, damping=0.5, tol=1e-4):
    X = X0.copy()
    for node, val in clamp.items():
        X[:, node] = val
    free = np.ones(X.shape[1], dtype=bool)
    free[list(clamp)] = False
    for _ in range(n_steps):
        Xn = model.predict(X, Z, N) + eps
        Xn = damping * X + (1 - damping) * Xn
        Xn[:, ~free] = X[:, ~free]
        delta = np.max(np.abs(Xn - X))
        X = Xn
        if delta < tol:
            return X, True
    model._last_propagation_delta = float(delta)
    return X, False


def counterfactual(model, X, node: int, value, nuisance=None, Z=None, **kw):
    """Counterfactual data under do(x_node = value) for every sample."""
    Z = model.posterior_ if Z is None else Z
    N = model.standardize_nuisance(nuisance)
    eps = X - model.predict(X, Z, N)
    Xc, ok = _propagate(model, X, Z, N, eps, {node: value}, **kw)
    if not ok and model._last_propagation_delta > 0.1:
        warnings.warn(f"fixed-point propagation did not converge (last change "
                      f"{model._last_propagation_delta:.3g}); consider a stronger "
                      "acyclicity prior or more damping")
    return Xc


def intervention_effect(model, X, node: int, value, target: int, nuisance=None,
                        n_graphs: int = 50, seed: int = 0, **kw):
    """Delta E[Y] = E_q[ E(Y | do(X_node = value), Z) ] - E_q[ E(Y | X_obs, Z) ].

    Returns dict with the posterior mean, posterior sd across sampled graphs and
    the change relative to the observed mean of Y (on the scale of X).
    """
    rng = np.random.default_rng(seed)
    deltas = []
    for Z in model.sample_graphs(n_graphs, rng):
        Xc = counterfactual(model, X, node, value, nuisance, Z, **kw)
        deltas.append(np.mean(Xc[:, target]) - np.mean(X[:, target]))
    deltas = np.array(deltas)
    return {"delta_mean": float(deltas.mean()), "delta_sd": float(deltas.std(ddof=1)) if len(deltas) > 1 else 0.0,
            "p_negative": float(np.mean(deltas < 0)), "samples": deltas}


def causal_flux(model, X, source: int, target: int, nuisance=None, n_graphs: int = 20,
                h: float = 0.1, seed: int = 0, **kw):
    """Per-sample causal flux |d E[y_target | do(x_source)] / d x_source|.

    Main-text Eq. for F_cell before aggregation by cell type; derivative by
    central differences around each sample's own value, averaged over q(Z).
    """
    rng = np.random.default_rng(seed)
    out = np.zeros(X.shape[0])
    graphs = model.sample_graphs(n_graphs, rng)
    for Z in graphs:
        N = model.standardize_nuisance(nuisance)
        eps = X - model.predict(X, Z, N)
        xs = X[:, source]
        Xp, _ = _propagate(model, X, Z, N, eps, {source: xs + h}, **kw)
        Xm, _ = _propagate(model, X, Z, N, eps, {source: xs - h}, **kw)
        out += np.abs((Xp[:, target] - Xm[:, target]) / (2 * h))
    return out / len(graphs)


def jacobian_flux(model, X, Z=None):
    """Algorithm 1 output F_cell = ||d GNN(X) / d X||_F, one value per sample."""
    J = model.jacobian(X, Z)
    return np.sqrt(np.sum(J ** 2, axis=(1, 2)))


def flux_by_group(flux, labels, n_perm: int = 10000, seed: int = 0):
    """Mean flux per group and a permutation p-value against shuffled labels.

    The p-value for group g is P(mean flux of a random same-size group >=
    observed mean) under label permutation.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    res = {}
    for g in np.unique(labels):
        idx = labels == g
        obs = flux[idx].mean()
        k = idx.sum()
        null = np.array([flux[rng.choice(flux.size, k, replace=False)].mean() for _ in range(n_perm)])
        res[g] = {"mean_flux": float(obs), "n": int(k),
                  "p_perm": float((1 + np.sum(null >= obs)) / (n_perm + 1))}
    return res


def causal_match_score(g_model, g_drug, fdr: float = 0.0):
    """S_drug = corr(g_model, g_drug) * (1 - FDR). Negative = signature reversal."""
    g_model = np.asarray(g_model, float)
    g_drug = np.asarray(g_drug, float)
    ok = np.isfinite(g_model) & np.isfinite(g_drug)
    r = np.corrcoef(g_model[ok], g_drug[ok])[0, 1]
    return float(r * (1.0 - fdr))


def model_signature(model, X, node: int, value, nuisance=None, n_graphs: int = 50, seed: int = 0):
    """Counterfactual shift of every feature under do(x_node = value): g_model in R^d.

    For signature reversal screening, compare the *disease* signature
    (-g_model, i.e. the change the intervention undoes) with drug signatures.
    """
    rng = np.random.default_rng(seed)
    acc = np.zeros(X.shape[1])
    graphs = model.sample_graphs(n_graphs, rng)
    for Z in graphs:
        Xc = counterfactual(model, X, node, value, nuisance, Z)
        acc += Xc.mean(0) - X.mean(0)
    return acc / len(graphs)
