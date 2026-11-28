"""Structural regularizers of VB-GNN (Supplementary Information, Sections 1.2, 2, 3).

Notation follows the SI:
    Pi     : d x d matrix of variational edge probabilities, entries in [0, 1]
    Sigma  : d x d feature covariance (symmetric positive definite)
    D      : Gini-Simpson structural diversity  D = 1 - ||Pi||_F^2
    T      : Sigma-weighted trace               T = Tr(Pi^T Sigma Pi)
    L_struct = lam * beta * D * T               (Algorithm 1, Step 2)

All functions are plain NumPy and have closed-form derivatives, so every
statement of Proposition 1 and Theorems 1-2 can be checked numerically.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Covariance
# ---------------------------------------------------------------------------

def shrinkage_covariance(X: np.ndarray, s: float | None = None) -> np.ndarray:
    """Sigma = (1 - s) * Sigma_hat + s * I  (SI Section 1.2).

    If ``s`` is None the Ledoit-Wolf optimal intensity (towards the scaled
    identity) is used; the result is then rescaled so that the target is
    exactly I as in the SI.  lambda_min(Sigma) >= s is guaranteed.
    """
    Xc = X - X.mean(0, keepdims=True)
    n, d = Xc.shape
    S = Xc.T @ Xc / n
    if s is None:
        from sklearn.covariance import ledoit_wolf_shrinkage
        s = float(ledoit_wolf_shrinkage(Xc, assume_centered=True))
        s = min(max(s, 1e-3), 1.0)
    return (1.0 - s) * S + s * np.eye(d)


# ---------------------------------------------------------------------------
# Entropy-based Gini-Simpson (EGS) structural loss
# ---------------------------------------------------------------------------

def gini_simpson(Pi: np.ndarray) -> float:
    """D = 1 - sum_ij pi_ij^2."""
    return 1.0 - float(np.sum(Pi * Pi))


def sigma_trace(Pi: np.ndarray, Sigma: np.ndarray) -> float:
    """T = Tr(Pi^T Sigma Pi)."""
    return float(np.sum(Pi * (Sigma @ Pi)))


def egs_loss(Pi, Sigma, lam=1.0, beta=1.0) -> float:
    """L_struct = lam * beta * D * Tr(Pi^T Sigma Pi)."""
    return lam * beta * gini_simpson(Pi) * sigma_trace(Pi, Sigma)


def egs_grad(Pi, Sigma, lam=1.0, beta=1.0) -> np.ndarray:
    """dL_struct/dpi_ij = 2 lam beta [ -pi_ij T + D [Sigma Pi]_ij ]   (SI eq. struct_grad_final)."""
    D = gini_simpson(Pi)
    SP = Sigma @ Pi
    T = float(np.sum(Pi * SP))
    return 2.0 * lam * beta * (-Pi * T + D * SP)


def egs_hessian(Pi, Sigma, lam=1.0, beta=1.0) -> np.ndarray:
    """Full d^2 x d^2 Hessian w.r.t. vec(Pi) (column stacking), SI eq. (hess_matrix):

        H = lam beta [ -2 T I - 4 (p s^T + s p^T) + 2 D (I_d kron Sigma) ]
    """
    d = Pi.shape[0]
    p = Pi.reshape(-1, order="F")
    s = (Sigma @ Pi).reshape(-1, order="F")
    D = gini_simpson(Pi)
    T = float(p @ s)
    H = -2.0 * T * np.eye(d * d) - 4.0 * (np.outer(p, s) + np.outer(s, p))
    H += 2.0 * D * np.kron(np.eye(d), Sigma)
    return lam * beta * H


def egs_bounds(Sigma, d, lam=1.0, beta=1.0) -> dict:
    """Closed-form constants stated in Proposition 1 and Theorem 1."""
    ev = np.linalg.eigvalsh(Sigma)
    lmax, lmin = float(ev[-1]), float(ev[0])
    return {
        "lambda_max": lmax,
        "lambda_min": lmin,
        "kappa_Sigma": lmax / lmin,
        # Proposition 1: |dL/dpi_ij| <= M_struct
        "M_struct": 2.0 * lam * beta * lmax * (d ** 2 + d ** 2.5),
        # Theorem 1(i): ||Hessian||_2 <= 12 lam beta lmax d^2
        "L_hessian": 12.0 * lam * beta * lmax * d ** 2,
        # Algorithm 1 initialisation: bound using Tr(Sigma) instead of lmax
        "L_hessian_trace": 12.0 * lam * beta * float(np.trace(Sigma)) * d ** 2,
        # Theorem 1(ii): PD region ||Pi||_F^2 < 1/(6 kappa)
        "rho_pd": 1.0 / (6.0 * lmax / lmin),
    }


def egs_kappa_bound(Sigma, rho) -> float:
    """Theorem 1(ii): kappa(H) <= kappa(Sigma)(1+6 rho)/(1-6 rho kappa(Sigma))."""
    ev = np.linalg.eigvalsh(Sigma)
    k = ev[-1] / ev[0]
    den = 1.0 - 6.0 * rho * k
    return np.inf if den <= 0 else k * (1.0 + 6.0 * rho) / den


# ---------------------------------------------------------------------------
# Shannon ablation (SI eq. L_total^Shannon)
# ---------------------------------------------------------------------------

def _clip01(Pi, eps=1e-300):
    return np.clip(Pi, eps, 1.0 - 1e-16)


def shannon_entropy(Pi) -> float:
    """H_Sh = -sum [pi ln pi + (1-pi) ln(1-pi)]."""
    P = _clip01(Pi)
    return float(-np.sum(P * np.log(P) + (1 - P) * np.log1p(-P)))


def shannon_loss(Pi, lam=1.0) -> float:
    """Term added to L_total in the ablation: -lam sum[pi ln pi + (1-pi) ln(1-pi)] = lam * H_Sh."""
    return lam * shannon_entropy(Pi)


def shannon_grad(Pi, lam=1.0) -> np.ndarray:
    """d/dpi of lam*H_Sh = -lam (ln pi - ln(1-pi)); diverges at 0 and 1."""
    P = _clip01(Pi)
    return -lam * (np.log(P) - np.log1p(-P))


def shannon_curvature(Pi) -> np.ndarray:
    """|d^2 H_Sh / dpi^2| = 1/(pi(1-pi)) (Theorem 1(iii)); unbounded on [0,1]."""
    P = _clip01(Pi)
    return 1.0 / (P * (1.0 - P))


# ---------------------------------------------------------------------------
# KL term (Assumption A2) and Bernoulli alternative
# ---------------------------------------------------------------------------

def kl_gaussian(Pi, mu0, sigma0=1.0):
    """D_KL = sum (pi - mu0)^2 / (2 sigma0^2) and its gradient (A2)."""
    R = Pi - mu0
    return float(np.sum(R * R)) / (2 * sigma0 ** 2), R / sigma0 ** 2


def kl_bernoulli(Pi, rho0):
    """Edge-wise Bernoulli KL(q||p) and gradient (log-odds difference)."""
    P = _clip01(Pi)
    r = np.clip(rho0, 1e-12, 1 - 1e-12)
    val = np.sum(P * np.log(P / r) + (1 - P) * np.log((1 - P) / (1 - r)))
    grad = np.log(P / (1 - P)) - np.log(r / (1 - r))
    return float(val), grad


# ---------------------------------------------------------------------------
# Gumbel-sigmoid (binary Concrete) relaxation, SI eq. for Z_hat
# ---------------------------------------------------------------------------

def logistic_noise(shape, rng):
    """L = g1 - g2 with g1, g2 ~ Gumbel(0,1) i.i.d. (standard logistic)."""
    return rng.gumbel(size=shape) - rng.gumbel(size=shape)


def gumbel_sigmoid(Pi, L, tau):
    """Z_hat = sigmoid((ln pi - ln(1-pi) + L)/tau) and dZ_hat/dpi."""
    P = np.clip(Pi, 1e-12, 1 - 1e-12)
    s = np.log(P) - np.log1p(-P)
    u = (s + L) / tau
    Z = 0.5 * (1.0 + np.tanh(0.5 * u))          # numerically stable sigmoid
    dZ = Z * (1 - Z) / (tau * P * (1 - P))
    return Z, dZ


def gumbel_derivative_bound(L, tau):
    """C_tau = (4/tau) exp(|L|/tau)  (proof of Proposition 1, tau in (0,1])."""
    return 4.0 / tau * np.exp(np.abs(L) / tau)


# ---------------------------------------------------------------------------
# Posterior FDR rule (SI Section 1.2, Algorithm 1 Step 5)
# ---------------------------------------------------------------------------

def posterior_fdr_select(Pi_hat, alpha=0.05, mask=None):
    """Select the k* edges with smallest l_ij = 1 - pi_ij such that the running
    mean of the sorted l's is <= alpha.  Returns (A_hat, k*, posterior_mean_FDP)."""
    d = Pi_hat.shape[0]
    if mask is None:
        mask = ~np.eye(d, dtype=bool)
    ell = (1.0 - Pi_hat)[mask]
    order = np.argsort(ell, kind="stable")
    running = np.cumsum(ell[order]) / np.arange(1, ell.size + 1)
    ok = np.nonzero(running <= alpha)[0]
    k = int(ok[-1] + 1) if ok.size else 0
    sel = np.zeros(ell.size, dtype=bool)
    sel[order[:k]] = True
    A = np.zeros((d, d), dtype=int)
    A[mask] = sel.astype(int)
    pfdr = float(running[k - 1]) if k else 0.0
    return A, k, pfdr
