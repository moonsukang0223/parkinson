"""Structural regularizers used by VB-GNN.

Implements the Entropy-based Gini-Simpson (EGS) structural loss of SI Sec. 1.2 /
Algorithm 1 (Step 2) and the Shannon-entropy baseline used in the proofs of
Proposition 1 and Theorem 1, together with their analytic gradients with
respect to the edge-probability matrix ``Pi``.

Notation (matches the Supplementary Information)
------------------------------------------------
Pi     : (d, d) matrix of variational edge probabilities pi_ij in [0, 1]
Sigma  : (d, d) symmetric positive-definite feature covariance
D      : Gini-Simpson structural diversity index, D = 1 - sum_ij pi_ij^2
T      : Tr(Pi^T Sigma Pi)
L_struct = lambda * D * beta * T

Normalisation note
------------------
With d^2 edge probabilities, ``1 - sum pi^2`` lies in [1 - d^2, 1], not [0, 1]
as stated for the Algorithm 1 output. When it becomes negative, minimising
``D * T`` would *reward* dense graphs. ``normalize=True`` (the default) uses
``D = 1 - ||Pi||_F^2 / d^2`` which is guaranteed to lie in [0, 1]. Set
``normalize=False`` to reproduce the literal manuscript formula.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def gini_simpson(Pi: np.ndarray, normalize: bool = True) -> float:
    """Structural diversity index D (SI Eq. for D)."""
    d2 = Pi.size if normalize else 1.0
    return float(1.0 - np.sum(Pi ** 2) / d2)


def gini_simpson_grad(Pi: np.ndarray, normalize: bool = True) -> np.ndarray:
    d2 = Pi.size if normalize else 1.0
    return -2.0 * Pi / d2


def trace_form(Pi: np.ndarray, Sigma: np.ndarray) -> float:
    """T_Sigma(Pi) = Tr(Pi^T Sigma Pi)."""
    return float(np.sum(Pi * (Sigma @ Pi)))


def trace_form_grad(Pi: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """dT/dPi = 2 Sigma Pi (Sigma symmetric), SI Eq. (prop_deriv_t)."""
    return 2.0 * Sigma @ Pi


def egs_struct_loss(Pi, Sigma, lam=1.0, beta=1.0, normalize=True):
    """L_struct = lambda * D * beta * Tr(Pi^T Sigma Pi)  and its gradient dL/dPi.

    Gradient (product rule, SI Eq. struct_grad_final):
        dL/dpi_ij = lambda*beta * [ dD/dpi_ij * T + D * 2[Sigma Pi]_ij ]
    """
    D = gini_simpson(Pi, normalize)
    T = trace_form(Pi, Sigma)
    loss = lam * beta * D * T
    grad = lam * beta * (gini_simpson_grad(Pi, normalize) * T + D * trace_form_grad(Pi, Sigma))
    return loss, grad


def shannon_entropy(Pi: np.ndarray) -> float:
    """H_Sh(Pi) = -sum [pi ln pi + (1-pi) ln(1-pi)] (binary entropy per edge)."""
    P = np.clip(Pi, EPS, 1 - EPS)
    return float(-np.sum(P * np.log(P) + (1 - P) * np.log(1 - P)))


def shannon_struct_loss(Pi, lam=1.0, eps=EPS):
    """Shannon baseline: L = lambda * H_Sh(Pi), gradient lambda*(ln(1-pi) - ln pi).

    The gradient diverges as pi -> 0 or pi -> 1 (Proposition 1, SI Eqs. for the
    Shannon limits). ``eps`` only prevents literal inf/NaN in floating point.
    """
    P = np.clip(Pi, eps, 1 - eps)
    loss = lam * shannon_entropy(P)
    grad = lam * (np.log(1 - P) - np.log(P))
    return loss, grad


def shannon_second_derivative(pi):
    """d^2 H_Sh / dpi^2 = -1/pi - 1/(1-pi) (SI, proof of Theorem 1)."""
    pi = np.asarray(pi, dtype=float)
    return -1.0 / pi - 1.0 / (1.0 - pi)


def egs_gradient_bound(Sigma, d, lam=1.0, beta=1.0, normalize=True):
    """Upper bound M_struct on |dL_struct/dpi_ij| over [0,1]^{d x d}.

    Literal manuscript bound (normalize=False): 2*lam*beta*lmax*(d^2 + d).
    With the normalised index, |dD/dpi| <= 2/d^2 and 0 <= D <= 1, giving
    lam*beta*(2/d^2 * lmax*d^2 + 2*lmax*d) = 2*lam*beta*lmax*(1 + d).
    The manuscript bound assumes |dD/dpi| <= 1 and |D| <= 1; without
    normalisation |D| can reach d^2 - 1, so we report the bound that is
    actually valid: 2*lam*beta*lmax*(d^2 + (d^2-1)*d).
    """
    lmax = float(np.max(np.linalg.eigvalsh(Sigma)))
    if normalize:
        return 2.0 * lam * beta * lmax * (1 + d)
    return 2.0 * lam * beta * lmax * (d ** 2 + (d ** 2 - 1) * d)


def acyclicity(Pi: np.ndarray):
    """Soft acyclicity prior h(Pi) = tr(exp(Pi o Pi)) - d and its gradient.

    VB-GNN treats acyclicity as a (soft) prior rather than the hard NOTEARS
    constraint h = 0, so feedback loops remain admissible (SI Sec. 1.1).
    """
    from scipy.linalg import expm

    E = expm(Pi * Pi)
    h = float(np.trace(E) - Pi.shape[0])
    grad = E.T * 2.0 * Pi
    return h, grad
