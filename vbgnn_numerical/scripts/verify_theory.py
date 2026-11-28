"""Numerical verification of the theoretical statements in the Supplementary Information.

Checks (each prints PASS/FAIL with the measured numbers):
  1. Analytic gradient of L_struct  == finite differences
  2. Analytic Hessian of L_struct   == finite differences
  3. Proposition 1  : |dL_struct/dpi_ij| <= M_struct on [0,1]^{dxd}, incl. boundary
  4. Proposition 1  : Shannon gradient diverges as pi -> 0+ / 1-
  5. Theorem 1(i)   : ||Hessian||_2 <= 12 lam beta lambda_max d^2
  6. Theorem 1(ii)  : H(0) = 2 lam beta (I kron Sigma), kappa(H(0)) = kappa(Sigma),
                      PD + kappa bound for ||Pi||_F^2 < 1/(6 kappa)
  7. Theorem 1(iii) : Shannon curvature 1/(pi(1-pi)) unbounded
  8. Theorem 2      : permutation invariance of D and L_struct
  9. Gumbel relaxation: P(Z_hat > 1/2) = pi, |dZ/dpi| <= C_tau
 10. Posterior-FDR rule: E[FDP | X] <= alpha (checked by simulation)
 11. Landscape diagnostic: sign of the EGS gradient as edge density grows

Usage:  python scripts/verify_theory.py  [--seed 0]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vbgnn import regularizers as R  # noqa: E402

RESULTS = []


def report(name, ok, **info):
    RESULTS.append({"check": name, "pass": bool(ok), **info})
    tag = "PASS" if ok else "FAIL"
    extra = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in info.items())
    print(f"[{tag}] {name}: {extra}")


def random_spd(d, rng, corr=0.6):
    """Covariance with dense dependency: module structure + noise."""
    B = rng.normal(size=(d, d // 2 + 1))
    S = B @ B.T / B.shape[1]
    S = (1 - corr) * np.eye(d) + corr * S / np.max(np.diag(S))
    return (S + S.T) / 2


def main(seed=0, out=None):
    rng = np.random.default_rng(seed)
    lam, beta = 0.7, 1.3

    # ---------- 1-2: derivatives vs finite differences (small d) ----------
    d = 6
    Sigma = random_spd(d, rng)
    Pi = rng.uniform(size=(d, d))
    h = 1e-6
    g = R.egs_grad(Pi, Sigma, lam, beta)
    g_fd = np.zeros_like(Pi)
    for i in range(d):
        for j in range(d):
            E = np.zeros_like(Pi); E[i, j] = h
            g_fd[i, j] = (R.egs_loss(Pi + E, Sigma, lam, beta) - R.egs_loss(Pi - E, Sigma, lam, beta)) / (2 * h)
    err = np.max(np.abs(g - g_fd)) / max(1.0, np.max(np.abs(g)))
    report("gradient == finite difference", err < 1e-6, rel_err=float(err))

    H = R.egs_hessian(Pi, Sigma, lam, beta)
    H_fd = np.zeros_like(H)
    for k in range(d * d):
        E = np.zeros(d * d); E[k] = h
        Ek = E.reshape(d, d, order="F")
        gp = R.egs_grad(Pi + Ek, Sigma, lam, beta).reshape(-1, order="F")
        gm = R.egs_grad(Pi - Ek, Sigma, lam, beta).reshape(-1, order="F")
        H_fd[:, k] = (gp - gm) / (2 * h)
    err = np.max(np.abs(H - H_fd)) / max(1.0, np.max(np.abs(H)))
    report("Hessian == finite difference", err < 1e-5, rel_err=float(err),
           symmetric=bool(np.allclose(H, H.T)))

    # ---------- 3: Proposition 1 bound (d = 100) ----------
    d = 100
    Sigma = random_spd(d, rng)
    b = R.egs_bounds(Sigma, d, lam, beta)
    worst = 0.0
    candidates = [np.ones((d, d)), np.zeros((d, d)), np.eye(d)]
    candidates += [rng.uniform(size=(d, d)) for _ in range(20)]
    candidates += [(rng.uniform(size=(d, d)) < p).astype(float) for p in (0.01, 0.1, 0.5, 0.9)]
    for P in candidates:
        worst = max(worst, float(np.max(np.abs(R.egs_grad(P, Sigma, lam, beta)))))
    report("Prop.1 |grad L_struct| <= M_struct (d=100, incl. corners)", worst <= b["M_struct"],
           max_abs_grad=worst, M_struct=b["M_struct"], ratio=worst / b["M_struct"])

    # ---------- 4: Shannon divergence ----------
    es = np.array([1e-2, 1e-4, 1e-8, 1e-12, 1e-100])
    vals = np.array([float(np.abs(R.shannon_grad(np.array([[e]]), lam))[0, 0]) for e in es])
    exact = lam * np.log((1 - es) / es)          # |grad| = lam ln((1-pi)/pi): grows without bound
    report("Prop.1 Shannon gradient diverges at pi->0+ (as lam*ln(1/pi))",
           np.allclose(vals, exact, rtol=1e-9) and np.all(np.diff(vals) > 0),
           grad_at_1e2=float(vals[0]), grad_at_1e12=float(vals[3]), grad_at_1e100=float(vals[-1]))
    egs_small = [float(np.abs(R.egs_grad(np.full((d, d), e), Sigma, lam, beta)).max()) for e in [1e-2, 1e-12]]
    report("Prop.1 EGS gradient stays finite at pi->0+", egs_small[1] <= egs_small[0] + 1e-12,
           grad_at_1e2=egs_small[0], grad_at_1e12=egs_small[1])

    # ---------- 5: Theorem 1(i) Hessian norm bound (small d for full Hessian) ----------
    d = 10
    Sigma = random_spd(d, rng)
    b = R.egs_bounds(Sigma, d, lam, beta)
    worst = 0.0
    for P in [np.ones((d, d)), np.zeros((d, d))] + [rng.uniform(size=(d, d)) for _ in range(50)]:
        worst = max(worst, float(np.linalg.norm(R.egs_hessian(P, Sigma, lam, beta), 2)))
    report("Thm.1(i) ||H||_2 <= 12 lam beta lmax d^2", worst <= b["L_hessian"],
           max_norm=worst, bound=b["L_hessian"], ratio=worst / b["L_hessian"])
    report("Alg.1 trace bound >= lambda_max bound", b["L_hessian_trace"] >= b["L_hessian"],
           trace_bound=b["L_hessian_trace"])

    # ---------- 6: Theorem 1(ii) ----------
    H0 = R.egs_hessian(np.zeros((d, d)), Sigma, lam, beta)
    same = np.allclose(H0, 2 * lam * beta * np.kron(np.eye(d), Sigma))
    ev = np.linalg.eigvalsh(H0)
    k0 = ev[-1] / ev[0]
    report("Thm.1(ii) H(0)=2 lam beta (I kron Sigma), kappa(H0)=kappa(Sigma)",
           same and np.isclose(k0, b["kappa_Sigma"]), kappa_H0=float(k0), kappa_Sigma=b["kappa_Sigma"])
    ok_all, n_tested, worst_ratio = True, 0, 0.0
    for _ in range(200):
        rho = rng.uniform(0, 0.999 * b["rho_pd"])
        P = rng.uniform(size=(d, d))
        P *= np.sqrt(rho) / np.linalg.norm(P)
        ev = np.linalg.eigvalsh(R.egs_hessian(P, Sigma, lam, beta))
        kb = R.egs_kappa_bound(Sigma, rho)
        pd = ev[0] > 0
        kap = ev[-1] / ev[0] if pd else np.inf
        ok_all &= pd and kap <= kb * (1 + 1e-9)
        worst_ratio = max(worst_ratio, kap / kb)
        n_tested += 1
    report("Thm.1(ii) PD and kappa bound for ||Pi||_F^2 < 1/(6 kappa)", ok_all,
           n=n_tested, rho_pd=b["rho_pd"], max_kappa_over_bound=worst_ratio)

    # ---------- 7: Theorem 1(iii) ----------
    c = [float(R.shannon_curvature(np.array([[e]]))[0, 0]) for e in (1e-2, 1e-6, 1e-10)]
    report("Thm.1(iii) Shannon curvature unbounded", c[-1] > 1e9, curv_1e2=c[0], curv_1e10=c[-1])

    # ---------- 8: Theorem 2 ----------
    d = 30
    Sigma = random_spd(d, rng)
    Pi = rng.uniform(size=(d, d))
    errs_D, errs_L = [], []
    for _ in range(20):
        P = np.eye(d)[rng.permutation(d)]
        Pi2, S2 = P @ Pi @ P.T, P @ Sigma @ P.T
        errs_D.append(abs(R.gini_simpson(Pi2) - R.gini_simpson(Pi)))
        errs_L.append(abs(R.egs_loss(Pi2, S2, lam, beta) - R.egs_loss(Pi, Sigma, lam, beta)))
    report("Thm.2 D(P Pi P^T) = D(Pi)", max(errs_D) < 1e-9, max_err=float(max(errs_D)))
    report("Thm.2 L_struct(P Pi P^T; P Sigma P^T) = L_struct", max(errs_L) < 1e-8 * max(1, abs(R.egs_loss(Pi, Sigma, lam, beta))),
           max_err=float(max(errs_L)))

    # ---------- 9: Gumbel relaxation ----------
    tau = 0.5
    pis = np.array([0.01, 0.2, 0.5, 0.9, 0.999])
    N = 200000
    L = R.logistic_noise((N, pis.size), rng)
    Z, dZ = R.gumbel_sigmoid(np.broadcast_to(pis, (N, pis.size)), L, tau)
    freq = (Z > 0.5).mean(0)
    report("Gumbel: P(Z_hat>1/2) = pi", np.max(np.abs(freq - pis)) < 5e-3,
           max_abs_dev=float(np.max(np.abs(freq - pis))))
    Cb = R.gumbel_derivative_bound(L, tau)
    report("Gumbel: |dZ/dpi| <= (4/tau) e^{|L|/tau}", bool(np.all(np.abs(dZ) <= Cb * (1 + 1e-9))),
           max_ratio=float(np.max(np.abs(dZ) / Cb)))

    # ---------- 10: posterior FDR ----------
    d = 40
    alpha = 0.1
    Pi_hat = rng.beta(0.3, 1.5, size=(d, d)); np.fill_diagonal(Pi_hat, 0)
    A, k, pfdr = R.posterior_fdr_select(Pi_hat, alpha)
    mask = ~np.eye(d, dtype=bool)
    # draw "true" graphs from the posterior, independent and strongly dependent (Gaussian copula)
    from scipy.stats import norm
    fdps = {"independent": [], "dependent": []}
    m = mask.sum()
    for _ in range(4000):
        U_ind = rng.uniform(size=m)
        shared = rng.normal()
        U_dep = norm.cdf(0.9 * shared + np.sqrt(1 - 0.81) * rng.normal(size=m))
        for key, U in (("independent", U_ind), ("dependent", U_dep)):
            Ztrue = (U < Pi_hat[mask]).astype(int)
            sel = A[mask] == 1
            fdps[key].append(np.sum(sel & (Ztrue == 0)) / max(sel.sum(), 1))
    for key, v in fdps.items():
        mean = float(np.mean(v)); se = float(np.std(v) / np.sqrt(len(v)))
        report(f"Posterior FDR: E[FDP|X] <= alpha ({key} edges)", mean <= alpha + 3 * se,
               k_selected=k, rule_value=pfdr, simulated_mean_FDP=mean, alpha=alpha)

    # ---------- 11: landscape diagnostic ----------
    print("\n--- Landscape diagnostic: direction of the EGS force on a uniform Pi = c (off-diagonal) ---")
    d = 100
    Sigma = np.eye(d)
    rows = []
    for c in [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5, 0.9]:
        P = np.full((d, d), c); np.fill_diagonal(P, 0)
        g = R.egs_grad(P, Sigma, 1, 1)
        D = R.gini_simpson(P)
        mean_g = float(g[~np.eye(d, dtype=bool)].mean())
        rows.append({"c": c, "D": D, "L_struct": R.egs_loss(P, Sigma), "mean_grad": mean_g,
                     "effect": "shrinks edges (penalty)" if mean_g > 0 else "GROWS edges"})
        print(f"  c={c:<6} D={D:>10.2f}  L_struct={rows[-1]['L_struct']:>12.4g}  mean dL/dpi={mean_g:>12.4g}  -> {rows[-1]['effect']}")
    P1 = np.ones((d, d)) - np.eye(d)
    print(f"  L_struct(Pi=0) = 0,  L_struct(Pi=1 off-diag) = {R.egs_loss(P1, Sigma):.4g}  (global minimiser on the hypercube)")
    print("  Note: for Sigma = I and uniform Pi, dL/dpi = 2c(1 - 2||Pi||_F^2), so gradient descent on\n"
          "  L_struct shrinks edges only while ||Pi||_F^2 < 1/2; a sparse true graph with 200 edges\n"
          "  already has ||Pi||_F^2 = 200, where the term pushes every edge probability towards 1.")

    n_fail = sum(not r["pass"] for r in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed.")
    if out:
        with open(out, "w") as f:
            json.dump({"checks": RESULTS, "landscape": rows}, f, indent=2)
    return n_fail


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/theory_checks.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    sys.exit(main(a.seed, a.out))
