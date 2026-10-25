"""Variational Bayesian Graph Neural Network (VB-GNN) for causal discovery.

NumPy implementation of Algorithm 1 (Supplementary Information) with
analytic, finite-difference-verified gradients (see tests/test_gradients.py).

Model
-----
* Variational posterior q_phi(Z): independent Bernoulli edges with
  probabilities Pi = [pi_ij] (diagonal fixed to 0).
* Relaxation: binary-concrete / Gumbel-Softmax (Jang et al., 2016)
      Z_hat_ij = sigmoid((ln pi_ij - ln(1-pi_ij) + g1 - g2) / tau).
* Decoder (non-linear SEM, one message-passing layer per node):
      x_j = f_theta_j( Z_hat[:, j] o x ) + G_j^T n + eps_j,  eps_j ~ N(0, s_j^2)
  with f_theta_j(u) = w2_j^T tanh( sum_i u_i W1[i, j, :] + b1_j ) + b2_j and
  n the nuisance vector (covariates / surrogate variables).
* Prior p(Z): Bernoulli(p0_ij); p0 is high on edges of the curated prior
  adjacency A_prior (e.g. KEGG) and low elsewhere.
* Objective (Algorithm 1, Step 4), minimised with Adam:
      L_total = -E_q[ln p(X|Z)] + KL(q||p)/n + L_struct + rho*h(Pi) + gamma*L_adv
  - L_struct: EGS regulariser lambda*D*beta*Tr(Pi^T Sigma Pi) (or Shannon
    baseline for ablation).
  - h(Pi): soft acyclicity prior (rho = 0 by default so feedback loops are
    allowed).
  - L_adv: adversarial independence loss between the causal representation
    c_i = f_theta(x_i) and the nuisance n_i. The discriminator
    D_psi(c, n) = sigmoid(c^T U n + b) separates joint pairs (sample of Q)
    from shuffled pairs (sample of the factorised T); the spectral norm of U
    is clipped to 1 (Lipschitz discriminator, as assumed in Proposition 1).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from . import regularizers as R
from .fdr import bayesian_fdr_select, resolve_bidirected


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def logit(p):
    return np.log(p) - np.log1p(-p)


@dataclass
class VBGNNConfig:
    hidden: int = 16
    tau: float = 0.5                 # Gumbel-Softmax temperature
    n_mc: int = 1                    # Gumbel samples per step (K)
    lr: float = 1e-2                 # Adam learning rate (alpha)
    max_iter: int = 3000
    batch_size: Optional[int] = 256
    lam: float = 0.01                # structural scaling lambda
    beta: float = 1.0                # dependency multiplier beta
    reg: str = "egs"                 # "egs" | "shannon" | "none"
    normalize_D: bool = True         # see regularizers.py docstring
    kl_weight: float = 1.0
    prior_on: float = 0.7            # p0 for edges present in A_prior
    prior_off: float = 0.05          # p0 for all other edges
    l1: float = 0.005                # extra L1 sparsity on Pi
    acyc_weight: float = 0.0         # rho; 0 => feedback loops allowed
    adv_weight: float = 1.0          # gamma
    disc_lr: float = 1e-2
    disc_steps: int = 1
    param: str = "logit"             # "logit" (stable) | "prob" (literal Algorithm 1)
    init_logit: float = 0.0          # initial logit for edges absent from A_prior
    learn_noise: bool = False        # learn per-node noise scale s_j (else s_j = 1)
    min_log_s: float = -1.0          # lower bound on log s_j when learned
    weight_decay: float = 1e-4
    grad_clip: Optional[float] = None
    seed: int = 0
    verbose: int = 0
    log_every: int = 200


class Adam:
    def __init__(self, params: dict, lr: float, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, sign: float = -1.0):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] += sign * self.lr * mh / (np.sqrt(vh) + self.eps)


class VBGNN:
    """Dependency-aware VB-GNN causal discovery model.

    Parameters
    ----------
    config : VBGNNConfig
    A_prior : optional (d, d) binary prior adjacency (i -> j)
    """

    def __init__(self, config: Optional[VBGNNConfig] = None, A_prior: Optional[np.ndarray] = None):
        self.cfg = config or VBGNNConfig()
        self.A_prior = A_prior
        self.history = []

    # ------------------------------------------------------------------ init
    def _init_params(self, d: int, k: int):
        c = self.cfg
        rng = self.rng
        h = c.hidden
        A = np.zeros((d, d)) if self.A_prior is None else (np.asarray(self.A_prior) != 0).astype(float)
        np.fill_diagonal(A, 0)
        # Algorithm 1: pi_ij <- Sigmoid([A_prior]_ij) (+ init_logit offset)
        theta = A + c.init_logit
        p = {
            "W1": rng.normal(0, 1.0 / np.sqrt(max(1, d)), size=(d, d, h)),
            "b1": np.zeros((d, h)),
            "w2": rng.normal(0, 1.0 / np.sqrt(h), size=(d, h)),
            "b2": np.zeros(d),
            "log_s": np.zeros(d),
            "G": np.zeros((k, d)),
        }
        if c.param == "logit":
            p["theta"] = theta
        elif c.param == "prob":
            p["pi"] = sigmoid(theta)
        else:
            raise ValueError("param must be 'logit' or 'prob'")
        self.params = p
        p0 = np.where(A > 0, c.prior_on, c.prior_off)
        np.fill_diagonal(p0, 0.5)
        self.p0 = p0
        self.disc = {"U": rng.normal(0, 0.01, size=(d, k)), "b": np.zeros(1)}
        self.offdiag = 1.0 - np.eye(d)

    @property
    def Pi(self) -> np.ndarray:
        if self.cfg.param == "logit":
            P = sigmoid(self.params["theta"])
        else:
            P = np.clip(self.params["pi"], 1e-6, 1 - 1e-6)
        return P * self.offdiag

    # --------------------------------------------------------------- decoder
    def _decode(self, X, Z, N, params=None):
        """Return F (n, d) incl. nuisance, F_causal, hidden activations Hh."""
        p = params or self.params
        n, d = X.shape
        h = p["W1"].shape[2]
        ZW = (Z[:, :, None] * p["W1"]).reshape(d, d * h)
        A = (X @ ZW).reshape(n, d, h) + p["b1"][None]
        Hh = np.tanh(A)
        Fc = np.einsum("njh,jh->nj", Hh, p["w2"]) + p["b2"][None]
        F = Fc + (N @ p["G"] if N.shape[1] else 0.0)
        return F, Fc, Hh

    def jacobian(self, X, Z=None):
        """Analytic decoder Jacobian J[n, i, j] = dF_j / dX_i."""
        Z = self.Pi if Z is None else Z
        N = np.zeros((X.shape[0], self.params["G"].shape[0]))
        _, _, Hh = self._decode(X, Z, N)
        S = (1 - Hh ** 2) * self.params["w2"][None]          # n, j, h
        return np.einsum("njh,ijh->nij", S, Z[:, :, None] * self.params["W1"])

    # ---------------------------------------------------------- loss & grads
    def loss_and_grads(self, X, N, noise, perm, n_total, Sigma, compute_disc=False):
        """Full objective and gradients for one mini-batch.

        ``noise``: list of K logistic-noise matrices (g1 - g2); ``perm``:
        permutation used to build shuffled (factorised) nuisance pairs.
        """
        c = self.cfg
        p = self.params
        n, d = X.shape
        k = N.shape[1]
        Pi = self.Pi
        Pc = np.clip(Pi, 1e-6, 1 - 1e-6)
        lg = logit(Pc)
        g = {key: np.zeros_like(v) for key, v in p.items()}
        g_logit = np.zeros((d, d))   # gradient wrt logit(pi)
        g_pi = np.zeros((d, d))      # gradient wrt pi
        terms = {"nll": 0.0, "kl": 0.0, "struct": 0.0, "acyc": 0.0, "adv": 0.0, "wd": 0.0}
        s2 = np.exp(2 * p["log_s"])
        K = len(noise)
        U, bU = self.disc["U"], self.disc["b"][0]
        dU = np.zeros_like(U)
        db = 0.0
        for L in noise:
            Z = sigmoid((lg + L) / c.tau) * self.offdiag
            F, Fc, Hh = self._decode(X, Z, N)
            Rr = X - F
            nll = np.sum(Rr ** 2 / (2 * s2) + p["log_s"]) / n
            terms["nll"] += nll / K
            dF = -Rr / s2 / n / K
            g["log_s"] += np.sum(1 - Rr ** 2 / s2, axis=0) / n / K
            g["G"] += N.T @ dF if k else 0.0
            dFc = dF.copy()
            if k and c.adv_weight > 0:
                Nsh = N[perm]
                sj = np.einsum("nd,dk,nk->n", Fc, U, N) + bU
                ss = np.einsum("nd,dk,nk->n", Fc, U, Nsh) + bU
                Dj, Ds = sigmoid(sj), sigmoid(ss)
                ladv = np.mean(np.log(Dj + 1e-12)) + np.mean(np.log(1 - Ds + 1e-12))
                terms["adv"] += c.adv_weight * ladv / K
                coef_j = (1 - Dj) / n
                coef_s = -Ds / n
                dFc += c.adv_weight / K * (coef_j[:, None] * (N @ U.T) + coef_s[:, None] * (Nsh @ U.T))
                if compute_disc:
                    dU += (Fc.T @ (coef_j[:, None] * N) + Fc.T @ (coef_s[:, None] * Nsh)) / K
                    db += (coef_j.sum() + coef_s.sum()) / K
            g["b2"] += dFc.sum(0)
            g["w2"] += np.einsum("njh,nj->jh", Hh, dFc)
            dA = dFc[:, :, None] * p["w2"][None] * (1 - Hh ** 2)
            g["b1"] += dA.sum(0)
            M = (X.T @ dA.reshape(n, -1)).reshape(d, d, -1)
            g["W1"] += M * Z[:, :, None]
            dZ = np.sum(M * p["W1"], axis=2) * self.offdiag
            g_logit += dZ * Z * (1 - Z) / c.tau
        # KL( Bernoulli(pi) || Bernoulli(p0) ), scaled per sample
        kw = c.kl_weight / n_total
        kl = np.sum(self.offdiag * (Pc * (np.log(Pc) - np.log(self.p0)) +
                                    (1 - Pc) * (np.log1p(-Pc) - np.log1p(-self.p0))))
        terms["kl"] = kw * kl
        g_logit += kw * (lg - logit(self.p0)) * Pc * (1 - Pc) * self.offdiag
        # structural regulariser
        if c.reg == "egs":
            ls, gs = R.egs_struct_loss(Pi, Sigma, c.lam, c.beta, c.normalize_D)
        elif c.reg == "shannon":
            ls, gs = R.shannon_struct_loss(Pi, c.lam * c.beta / Pi.size)
        elif c.reg == "none":
            ls, gs = 0.0, np.zeros_like(Pi)
        else:
            raise ValueError(c.reg)
        terms["struct"] = ls
        g_pi += gs * self.offdiag
        if c.l1 > 0:
            terms["struct"] += c.l1 * Pi.sum()
            g_pi += c.l1 * self.offdiag
        if c.acyc_weight > 0:
            h, gh = R.acyclicity(Pi)
            terms["acyc"] = c.acyc_weight * h
            g_pi += c.acyc_weight * gh * self.offdiag
        # chain to the free edge parameter
        if c.param == "logit":
            g["theta"] = g_logit + g_pi * Pc * (1 - Pc)
        else:
            g["pi"] = g_logit / (Pc * (1 - Pc)) + g_pi
        self._last_grad_pi = g_logit / (Pc * (1 - Pc)) + g_pi  # dL/dPi for monitoring
        # weight decay on decoder weights
        if c.weight_decay:
            for key in ("W1", "w2"):
                g[key] += c.weight_decay * p[key]
                terms["wd"] += 0.5 * c.weight_decay * float(np.sum(p[key] ** 2))
        total = sum(terms.values())
        terms["total"] = total
        disc_grads = {"U": dU, "b": np.array([db])} if compute_disc else None
        return terms, g, disc_grads

    # -------------------------------------------------------------- training
    def fit(self, X, nuisance=None, Sigma=None):
        """Fit on X (n, d). ``nuisance``: optional (n, k) covariates/SVs."""
        c = self.cfg
        self.rng = np.random.default_rng(c.seed)
        X = np.asarray(X, dtype=float)
        n, d = X.shape
        N = np.zeros((n, 0)) if nuisance is None else np.asarray(nuisance, dtype=float)
        if N.ndim == 1:
            N = N[:, None]
        self.nuis_mean_ = N.mean(0) if N.shape[1] else np.zeros(0)
        self.nuis_std_ = N.std(0) + 1e-8 if N.shape[1] else np.zeros(0)
        if N.shape[1]:
            N = (N - self.nuis_mean_) / self.nuis_std_
        if Sigma is None:
            Sigma = feature_covariance(X)
        self.Sigma = Sigma
        self._init_params(d, N.shape[1])
        opt = Adam(self.params, c.lr)
        dopt = Adam(self.disc, c.disc_lr)
        bs = n if not c.batch_size or c.batch_size >= n else c.batch_size
        self.history = []
        for it in range(c.max_iter):
            idx = self.rng.choice(n, bs, replace=False) if bs < n else np.arange(n)
            Xb, Nb = X[idx], N[idx]
            noise = [self._logistic_noise(d) for _ in range(c.n_mc)]
            perm = self.rng.permutation(bs)
            use_adv = Nb.shape[1] > 0 and c.adv_weight > 0
            # discriminator ascent on L_adv (psi step)
            for _ in range(c.disc_steps if use_adv else 0):
                _, _, dg = self.loss_and_grads(Xb, Nb, noise, perm, n, Sigma, compute_disc=True)
                dopt.step(self.disc, dg, sign=+1.0)
                self._spectral_clip()
            terms, grads, _ = self.loss_and_grads(Xb, Nb, noise, perm, n, Sigma)
            if c.grad_clip:
                for k, v in grads.items():
                    nv = np.linalg.norm(v)
                    if nv > c.grad_clip:
                        grads[k] = v * (c.grad_clip / nv)
            if not c.learn_noise:
                grads["log_s"][:] = 0.0
            opt.step(self.params, grads)
            np.maximum(self.params["log_s"], c.min_log_s, out=self.params["log_s"])
            if c.param == "prob":
                np.clip(self.params["pi"], 1e-6, 1 - 1e-6, out=self.params["pi"])
            terms["grad_pi_norm"] = float(np.linalg.norm(self._last_grad_pi))
            terms["grad_pi_max"] = float(np.max(np.abs(self._last_grad_pi)))
            if not np.isfinite(terms["total"]):
                terms["diverged"] = True
                self.history.append(terms)
                break
            if it % c.log_every == 0 or it == c.max_iter - 1:
                terms["iter"] = it
                self.history.append(terms)
                if c.verbose:
                    print(f"[{it:5d}] " + " ".join(f"{k}={v:.4g}" for k, v in terms.items()
                                                    if isinstance(v, float)))
        self.posterior_ = self.Pi
        self.n_features_ = d
        return self

    def _logistic_noise(self, d):
        u = self.rng.uniform(1e-6, 1 - 1e-6, size=(d, d))
        return np.log(u) - np.log1p(-u)

    def _spectral_clip(self, max_norm: float = 1.0):
        s = np.linalg.norm(self.disc["U"], 2)
        if s > max_norm:
            self.disc["U"] *= max_norm / s

    # ------------------------------------------------------------- inference
    def select_edges(self, alpha: float = 0.05, dag: bool = False):
        """Dependency-aware FDR selection (Algorithm 1, Step 5)."""
        sel, thr, efdr = bayesian_fdr_select(self.posterior_, alpha)
        if dag:
            sel = resolve_bidirected(sel, self.posterior_)
        self.selection_ = sel
        self.threshold_, self.expected_fdr_ = thr, efdr
        return sel

    def sample_graphs(self, S: int, rng=None):
        rng = rng or np.random.default_rng(self.cfg.seed + 1)
        return [(rng.random(self.posterior_.shape) < self.posterior_).astype(float) * self.offdiag
                for _ in range(S)]

    def standardize_nuisance(self, nuisance):
        if nuisance is None or self.params["G"].shape[0] == 0:
            return None
        N = np.asarray(nuisance, dtype=float)
        N = N[:, None] if N.ndim == 1 else N
        return (N - self.nuis_mean_) / self.nuis_std_

    def predict(self, X, Z=None, nuisance=None):
        """Decoder mean; ``nuisance`` must already be standardised."""
        Z = self.posterior_ if Z is None else Z
        N = np.zeros((X.shape[0], self.params["G"].shape[0])) if nuisance is None else nuisance
        return self._decode(X, Z, N)[0]

    def get_config(self):
        return asdict(self.cfg)


def feature_covariance(X: np.ndarray, shrink: float = 0.1) -> np.ndarray:
    """Shrunk correlation matrix, guaranteed symmetric positive definite."""
    C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(C)
    return (1 - shrink) * C + shrink * np.eye(C.shape[0])
