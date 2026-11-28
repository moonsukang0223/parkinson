"""Adversarial confounder disentanglement (main text Fig. 3, SI Section 1.1).

Encoder     :  X_tilde = X - N Gamma                       (N: n x r measured nuisance covariates)
Discriminator:  predicts N from X_tilde with a linear map Psi (least squares)
Minimax     :  min_Gamma  max_Psi  [ -||N - X_tilde Psi||^2 / n ]  +  mu * ||X_tilde - X||^2 / n
               (the encoder fools the discriminator while staying close to the data)

With a linear discriminator the saddle point removes every linear trace of N from X, i.e. it
coincides with regressing N out of each feature; ``residualize`` gives that closed form, and
``AdversarialAdjuster`` reaches it by alternating gradient steps (useful as a template for a
non-linear discriminator).  As the paper states, only *measured* nuisance variables are
addressed; unmeasured confounding is untouched.
"""
from __future__ import annotations

import numpy as np


def residualize(X, N):
    """Closed form: X - N (N^T N)^+ N^T X  (with an intercept column added to N)."""
    N1 = np.column_stack([np.ones(len(N)), N])
    beta, *_ = np.linalg.lstsq(N1, X, rcond=None)
    return X - N1 @ beta + X.mean(0)


class AdversarialAdjuster:
    def __init__(self, mu=1e-3, lr=1.0, n_iter=3000, disc_steps=1, seed=0):
        self.mu, self.lr, self.n_iter, self.disc_steps, self.seed = mu, lr, n_iter, disc_steps, seed

    def fit_transform(self, X, N):
        X = np.asarray(X, float)
        N = np.asarray(N, float)
        N = (N - N.mean(0)) / (N.std(0) + 1e-12)
        n, d = X.shape
        r = N.shape[1]
        rng = np.random.default_rng(self.seed)
        Gamma = np.zeros((r, d))
        Psi = rng.normal(0, 0.01, size=(d, r))
        Xc = X - X.mean(0)
        self.history = []
        for it in range(self.n_iter):
            Xt = Xc - N @ Gamma
            # discriminator: exact least-squares best response (ridge-stabilised)
            for _ in range(self.disc_steps):
                Psi = np.linalg.solve(Xt.T @ Xt / n + 1e-6 * np.eye(d), Xt.T @ N / n)
            pred = Xt @ Psi
            disc_loss = np.mean((N - pred) ** 2)
            # encoder: gradient descent on  -disc_loss + mu * ||N Gamma||^2 / n
            Rz = N - pred                                 # n x r
            # d(-mean||N - Xt Psi||^2)/dXt = +2 R Psi^T / (n r);  dXt/dGamma = -N
            gX = 2.0 * Rz @ Psi.T / (n * r)
            gGamma = -N.T @ gX + 2.0 * self.mu * N.T @ (N @ Gamma) / n
            Gamma -= self.lr * gGamma
            if it % 100 == 0:
                self.history.append(disc_loss)
        self.Gamma = Gamma
        return Xc - N @ Gamma + X.mean(0)
