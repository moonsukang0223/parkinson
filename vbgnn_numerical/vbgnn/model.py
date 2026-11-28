"""VB-GNN: Algorithm 1 of the Supplementary Information, implemented in NumPy.

Generative model (SI Section 1.1)
    Z_hat ~ q_phi(Z)  via the Gumbel-sigmoid relaxation of edge probabilities Pi
    x_j   = f_theta_j( m_j ) + eps_j ,    m = X (Z_hat o W)        (one GNN message-passing layer)
    f_j(m) = sum_h C_jh tanh(A_jh m + b_jh) + E_j m + c_j         (node-wise non-linear read-out)
    eps_j ~ N(0, sigma_j^2)

Objective (minimised; SI Algorithm 1, Step 4)
    L_total = -E_q[ln p(X|Z_hat)] + KL(q || p) + L_reg (+ L_adversarial, see adversarial.py)
    KL      : Gaussian surrogate (Assumption A2)  sum (pi - mu0)^2 / (2 sigma0^2)
    L_reg   : 'egs'      -> lam*beta*D*Tr(Pi^T Sigma Pi)    (proposed)
              'shannon'  -> lam_sh * H_Sh(Pi)                (ablation of Section 3.3)
              'none'

Updates: Adam on (W, theta) and on Pi followed by clipping to [eps_Pi, 1 - eps_Pi]
(Algorithm 1).  Self-loops are excluded.  Acyclicity is NOT enforced: Pi may encode cycles.
After convergence the posterior-FDR rule selects edges (Algorithm 1, Step 5).

All gradients are analytic; tests/test_gradients.py checks them by finite differences.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import regularizers as R


@dataclass
class VBGNNConfig:
    hidden: int = 8                 # H, hidden units of each node read-out
    reg: str = "egs"                # 'egs' | 'shannon' | 'none'
    lam: float = 1.0                # lambda (structural scaling)
    beta: float = 1.0               # beta (dependency multiplier)
    lam_shannon: float | None = None  # coefficient of the Shannon ablation (default lam*beta)
    sigma0: float = 1.0             # KL prior scale (A2)
    mu0: float | np.ndarray = 0.0   # prior mean edge probability (scalar or d x d)
    tau: float = 0.5                # Gumbel-sigmoid temperature, tau in (0, 1]
    eps_pi: float = 1e-4            # clipping margin eps_Pi
    pi_init: float | None = None    # None -> Sigmoid(A_prior) as in Algorithm 1
    lr: float = 3e-3                # Adam step for (W, theta)
    lr_pi: float = 3e-3             # Adam step for Pi
    weight_decay: float = 1e-4
    n_iter: int = 3000
    batch_size: int = 256
    K: int = 1                      # Monte-Carlo samples of Z_hat per step
    # ---- optional corrections (NOT in the SI; off by default = faithful to the paper) ----
    logdet: bool = False            # add -log|det(I - J_f(x))| per sample: a normalised density for
                                    # cyclic equilibrium SEMs (the SI uses an un-normalised pseudo-likelihood)
    l1_pi: float = 0.0              # linear sparsity term l1_pi * sum(pi_ij)  (constant gradient)
    shrinkage: float | None = None  # covariance shrinkage s (None = Ledoit-Wolf)
    alpha_fdr: float = 0.05
    seed: int = 0
    verbose: int = 0
    log_every: int = 100


class _Adam:
    def __init__(self, shapes, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = {k: np.zeros(s) for k, s in shapes.items()}
        self.v = {k: np.zeros(s) for k, s in shapes.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        b1t, b2t = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k, g in grads.items():
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            params[k] -= self.lr * (self.m[k] / b1t) / (np.sqrt(self.v[k] / b2t) + self.eps)


@dataclass
class FitHistory:
    step: list = field(default_factory=list)
    nll: list = field(default_factory=list)
    kl: list = field(default_factory=list)
    reg: list = field(default_factory=list)
    max_abs_grad_reg: list = field(default_factory=list)
    max_abs_grad_pi: list = field(default_factory=list)
    mean_pi: list = field(default_factory=list)
    frac_pi_at_bounds: list = field(default_factory=list)
    nonfinite_steps: int = 0


class VBGNN:
    def __init__(self, config: VBGNNConfig | None = None, **kw):
        self.cfg = config or VBGNNConfig(**kw)
        if config is not None and kw:
            for k, v in kw.items():
                setattr(self.cfg, k, v)

    # ------------------------------------------------------------------ params
    def _init_params(self, d, A_prior, rng):
        H = self.cfg.hidden
        self.mask = ~np.eye(d, dtype=bool)
        if self.cfg.pi_init is None:
            A0 = np.zeros((d, d)) if A_prior is None else np.asarray(A_prior, float)
            Pi = 1.0 / (1.0 + np.exp(-A0))          # Algorithm 1: Sigmoid(A_prior)
        else:
            Pi = np.full((d, d), float(self.cfg.pi_init))
        Pi = np.clip(Pi, self.cfg.eps_pi, 1 - self.cfg.eps_pi) * self.mask
        self.theta = {
            "W": rng.normal(0, 0.3, size=(d, d)) * self.mask,
            "A": rng.normal(0, 1.0, size=(d, H)),
            "b": rng.normal(0, 0.5, size=(d, H)),
            "C": rng.normal(0, 0.3, size=(d, H)),
            "E": np.zeros(d),
            "c": np.zeros(d),
        }
        self.Pi = Pi
        self.s2 = np.ones(d)

    # ------------------------------------------------------------------ forward / backward
    def _forward(self, X, Zh):
        th = self.theta
        Weff = Zh * th["W"]
        M = X @ Weff
        U = M[:, :, None] * th["A"][None] + th["b"][None]
        T = np.tanh(U)
        out = np.einsum("ndh,dh->nd", T, th["C"]) + M * th["E"] + th["c"]
        return out, (Weff, M, T)

    def _backward(self, X, Zh, dout, cache):
        th = self.theta
        Weff, M, T = cache
        g = {}
        g["C"] = np.einsum("nd,ndh->dh", dout, T)
        dU = dout[:, :, None] * th["C"][None] * (1.0 - T * T)
        g["A"] = np.einsum("ndh,nd->dh", dU, M)
        g["b"] = dU.sum(0)
        dM = np.einsum("ndh,dh->nd", dU, th["A"]) + dout * th["E"]
        g["E"] = (dout * M).sum(0)
        g["c"] = dout.sum(0)
        dWeff = X.T @ dM
        g["W"] = dWeff * Zh * self.mask
        dZh = dWeff * th["W"]
        return g, dZh

    def nll_and_grads(self, X, Zh, scale=1.0, logdet=None):
        """Gaussian negative log-likelihood (summed, times ``scale``) and gradients.

        With ``logdet`` the change-of-variables term -sum_s log|det(I - J_s)| is added, where
        J_s[i, j] = d f_i / d x_j = f_i'(M_si) * Weff[j, i]; this makes the product of
        Gaussian residual densities a proper density of X also when Zh contains cycles.
        """
        logdet = self.cfg.logdet if logdet is None else logdet
        out, cache = self._forward(X, Zh)
        Rz = out - X
        nll = scale * (0.5 * np.sum(Rz * Rz / self.s2) + 0.5 * X.shape[0] * np.sum(np.log(2 * np.pi * self.s2)))
        dout = scale * Rz / self.s2
        g, dZh = self._backward(X, Zh, dout, cache)
        if logdet:
            ld, g2, dZh2 = self._logdet_term(X, Zh, cache, scale)
            nll += ld
            for k in g:
                g[k] += g2[k]
            dZh += dZh2
        return nll, g, dZh, Rz

    def _logdet_term(self, X, Zh, cache, scale):
        th = self.theta
        Weff, M, T = cache
        S1 = 1.0 - T * T                                   # tanh'
        CA = th["C"] * th["A"]                             # d x H
        fp = np.einsum("ndh,dh->nd", S1, CA) + th["E"]     # f_i'(M_si), n x d
        J = fp[:, :, None] * Weff.T[None]                  # J[s,i,j] = fp[s,i] * Weff[j,i]
        Amat = np.eye(Weff.shape[0])[None] - J
        sign, lad = np.linalg.slogdet(Amat)
        val = -scale * float(np.sum(lad))
        G = scale * np.transpose(np.linalg.inv(Amat), (0, 2, 1))   # d(-log|det A|)/dJ = A^{-T}
        g_fp = np.einsum("sij,ji->si", G, Weff)            # sum_j G[s,i,j] Weff[j,i]
        dWeff = np.einsum("sij,si->ji", G, fp)             # [j,i] += G[s,i,j] fp[s,i]
        # fp = sum_h C A (1 - T^2) + E,  T = tanh(U), U = A M + b
        dS1dU = -2.0 * T * S1
        q = g_fp[:, :, None] * CA[None] * dS1dU            # d(.)/dU, n x d x H
        g = {k: np.zeros_like(v) for k, v in th.items()}
        g["C"] = np.einsum("nd,ndh->dh", g_fp, S1 * th["A"][None])
        g["A"] = np.einsum("nd,ndh->dh", g_fp, S1 * th["C"][None]) + np.einsum("ndh,nd->dh", q, M)
        g["b"] = q.sum(0)
        g["E"] = g_fp.sum(0)
        dM = np.einsum("ndh,dh->nd", q, th["A"])
        dWeff += X.T @ dM
        g["W"] = dWeff * Zh * self.mask
        dZh = dWeff * th["W"]
        return val, g, dZh

    def _reg(self, Pi):
        c = self.cfg
        if c.reg == "egs":
            return R.egs_loss(Pi, self.Sigma, c.lam, c.beta), R.egs_grad(Pi, self.Sigma, c.lam, c.beta)
        if c.reg == "egs_norm":
            # NOT in the SI: Gini-Simpson normalised by the number of candidate edges m,
            # D_m = 1 - ||Pi||_F^2 / m in [0, 1], so L >= 0 and it acts as a penalty at any density.
            m = self.mask.sum()
            D = 1.0 - float(np.sum(Pi * Pi)) / m
            SP = self.Sigma @ Pi
            T = float(np.sum(Pi * SP))
            lb = c.lam * c.beta
            return lb * D * T, 2.0 * lb * (-Pi * T / m + D * SP) * self.mask
        if c.reg == "shannon":
            lam_sh = c.lam * c.beta if c.lam_shannon is None else c.lam_shannon
            P = np.where(self.mask, Pi, 0.5)
            return R.shannon_loss(P, lam_sh), R.shannon_grad(P, lam_sh) * self.mask
        if c.reg == "none":
            return 0.0, np.zeros_like(Pi)
        raise ValueError(c.reg)

    # ------------------------------------------------------------------ fit
    def fit(self, X, A_prior=None, Sigma=None):
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        X = np.asarray(X, float)
        n, d = X.shape
        self._init_params(d, A_prior, rng)
        self.Sigma = R.shrinkage_covariance(X, c.shrinkage) if Sigma is None else Sigma
        mu0 = np.broadcast_to(np.asarray(c.mu0, float), (d, d)) * self.mask
        opt_t = _Adam({k: v.shape for k, v in self.theta.items()}, c.lr)
        opt_p = _Adam({"Pi": (d, d)}, c.lr_pi)
        hist = FitHistory()
        bs = min(c.batch_size, n)
        for it in range(1, c.n_iter + 1):
            idx = rng.choice(n, bs, replace=False)
            Xb = X[idx]
            g_th = {k: np.zeros_like(v) for k, v in self.theta.items()}
            g_pi_lik = np.zeros((d, d))
            nll = 0.0
            res2 = np.zeros(d)
            for _ in range(c.K):
                Lnoise = R.logistic_noise((d, d), rng)
                Zh, dZ = R.gumbel_sigmoid(self.Pi, Lnoise, c.tau)
                Zh = Zh * self.mask
                nk, gk, dZh, Rz = self.nll_and_grads(Xb, Zh, scale=n / bs / c.K)
                nll += nk
                for k in g_th:
                    g_th[k] += gk[k]
                g_pi_lik += dZh * dZ
                res2 += (Rz * Rz).mean(0) / c.K
            # residual variances (MLE, exponential moving average)
            self.s2 = np.maximum(0.95 * self.s2 + 0.05 * res2, 1e-2)
            g_th["W"] += c.weight_decay * self.theta["W"]
            kl, g_kl = R.kl_gaussian(self.Pi, mu0, c.sigma0)
            reg, g_reg = self._reg(self.Pi)
            g_pi = (g_pi_lik + g_kl * self.mask + g_reg + c.l1_pi) * self.mask
            if not np.all(np.isfinite(g_pi)) or not all(np.all(np.isfinite(v)) for v in g_th.values()):
                hist.nonfinite_steps += 1
                g_pi = np.nan_to_num(g_pi, nan=0.0, posinf=0.0, neginf=0.0)
                g_th = {k: np.nan_to_num(v) for k, v in g_th.items()}
            opt_t.step(self.theta, g_th)
            P = {"Pi": self.Pi}
            opt_p.step(P, {"Pi": g_pi})
            self.Pi = np.clip(P["Pi"], c.eps_pi, 1 - c.eps_pi) * self.mask
            if it % c.log_every == 0 or it == c.n_iter:
                off = self.Pi[self.mask]
                hist.step.append(it); hist.nll.append(nll); hist.kl.append(kl); hist.reg.append(reg)
                hist.max_abs_grad_reg.append(float(np.max(np.abs(g_reg))))
                hist.max_abs_grad_pi.append(float(np.max(np.abs(g_pi))))
                hist.mean_pi.append(float(off.mean()))
                hist.frac_pi_at_bounds.append(float(np.mean((off <= 2 * c.eps_pi) | (off >= 1 - 2 * c.eps_pi))))
                if c.verbose:
                    print(f"it {it:5d} nll {nll:11.2f} kl {kl:9.2f} reg {reg:11.4g} "
                          f"mean_pi {hist.mean_pi[-1]:.4f} |g_reg|max {hist.max_abs_grad_reg[-1]:.3g}")
        self.history = hist
        self.A_hat, self.k_selected, self.posterior_fdr = R.posterior_fdr_select(self.Pi, c.alpha_fdr, self.mask)
        return self

    # ------------------------------------------------------------------ inference helpers
    def edge_probabilities(self):
        return self.Pi.copy()

    def predict(self, X, Z=None):
        """Decoder mean f(X) under adjacency Z (default: selected graph A_hat)."""
        Z = (self.A_hat if Z is None else Z) * self.mask
        return self._forward(np.asarray(X, float), Z)[0]

    def causal_flux(self, X, groups=None, Z=None):
        """[F_g]_j = || d GNN(X_g) / d x_{g,j} ||_F  (Algorithm 1, final step).

        d out_{s,i} / d x_{s,j} = f_i'(M_{s,i}) * Weff_{j,i}; samples do not interact.
        Returns {group: vector of length d}.
        """
        X = np.asarray(X, float)
        Z = (self.A_hat if Z is None else Z) * self.mask
        out, (Weff, M, T) = self._forward(X, Z)
        th = self.theta
        fprime = np.einsum("ndh,dh->nd", (1 - T * T) * th["A"][None], th["C"]) + th["E"]  # n x d (per output i)
        groups = np.zeros(X.shape[0], int) if groups is None else np.asarray(groups)
        res = {}
        for gname in np.unique(groups):
            s = groups == gname
            # sum over samples s and outputs i of (f_i'(M_si) Weff_ji)^2
            res[gname] = np.sqrt(((fprime[s] ** 2).sum(0)[None, :] * Weff ** 2).sum(1))
        return res

    def intervene(self, X, do: dict, counterfactual=True, Z=None, n_iter=500, tol=1e-8):
        """Pearl do-intervention on the fitted (possibly cyclic) SEM.

        do = {node_index: value}  (value scalar or array of length n).
        counterfactual=True  : abduct eps = X - f(X) per sample, then solve x = f(x) + eps
                               with intervened nodes clamped (fixed-point iteration).
        counterfactual=False : interventional mean with eps = 0 except observed exogenous noise
                               replaced by its sample mean (zero for standardised data).
        Returns (X_do, converged, n_iterations).  Cyclic graphs are handled as equilibrium
        (fixed-point) models; convergence is reported, not assumed.
        """
        X = np.asarray(X, float)
        Z = (self.A_hat if Z is None else Z) * self.mask
        eps = X - self.predict(X, Z) if counterfactual else np.zeros_like(X)
        x = X.copy()
        for j, v in do.items():
            x[:, j] = v
        for it in range(1, n_iter + 1):
            xn = self.predict(x, Z) + eps
            for j, v in do.items():
                xn[:, j] = v
            delta = np.max(np.abs(xn - x))
            x = xn
            if not np.isfinite(delta):
                return x, False, it
            if delta < tol:
                return x, True, it
        return x, False, n_iter
