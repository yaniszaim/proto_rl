"""Gaussian hidden Markov model fitted by EM (Baum-Welch), with a causal forward filter.

Used to learn regimes from data: in I5 on real returns, later (C1) on simulated trajectories.
Scalar observations y_t with z_t ~ Markov(A) and y_t | z_t = k ~ N(mean_k, var_k). States are
sorted by variance after fitting, so state R-1 is the most volatile.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GaussianHMM:
    pi: np.ndarray      # (R,) initial law
    A: np.ndarray       # (R, R) transition matrix
    mean: np.ndarray    # (R,)
    var: np.ndarray     # (R,)
    loglik: float = float("nan")

    def _emissions(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=float)[:, None]
        return np.exp(-0.5 * (y - self.mean) ** 2 / self.var) / np.sqrt(2 * np.pi * self.var)

    def _forward(self, y: np.ndarray):
        B = self._emissions(y)
        T, R = B.shape
        alpha = np.empty((T, R))
        c = np.empty(T)
        a = self.pi * B[0]
        for t in range(T):
            if t:
                a = (alpha[t - 1] @ self.A) * B[t]
            c[t] = a.sum()
            alpha[t] = a / c[t]
        return alpha, c, B

    def filter(self, y: np.ndarray) -> np.ndarray:
        """Causal state probabilities P(z_t = k | y_1..y_t), shape (T, R)."""
        return self._forward(y)[0]

    def log_likelihood(self, y: np.ndarray) -> float:
        return float(np.log(self._forward(y)[1]).sum())

    @classmethod
    def fit(cls, y: np.ndarray, R: int = 2, n_init: int = 10, seed: int = 0, max_iter: int = 500,
            tol: float = 1e-8, var_floor: float = 1e-10) -> "GaussianHMM":
        """Best of `n_init` EM runs from random starts; states sorted by increasing variance."""
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(n_init):
            q = np.quantile(y, np.sort(rng.uniform(0.2, 0.8, R)))
            m = cls(pi=np.full(R, 1.0 / R), A=np.full((R, R), 0.05 / max(R - 1, 1)) + np.eye(R) * (0.95 - 0.05 / max(R - 1, 1)),
                    mean=q, var=y.var() * rng.uniform(0.3, 3.0, R))
            prev = -np.inf
            for _ in range(max_iter):
                alpha, c, B = m._forward(y)
                beta = np.empty_like(alpha)
                beta[-1] = 1.0
                for t in range(len(y) - 2, -1, -1):
                    beta[t] = (m.A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
                gamma = alpha * beta
                gamma /= gamma.sum(axis=1, keepdims=True)
                xi = (alpha[:-1, :, None] * m.A[None] * (B[1:] * beta[1:])[:, None, :]) / c[1:, None, None]
                m.pi = gamma[0]
                m.A = xi.sum(0) / xi.sum(0).sum(1, keepdims=True)
                w = gamma.sum(0)
                m.mean = (gamma * y[:, None]).sum(0) / w
                m.var = np.maximum((gamma * (y[:, None] - m.mean) ** 2).sum(0) / w, var_floor)
                ll = float(np.log(c).sum())
                if ll - prev < tol * max(1.0, abs(ll)):
                    break
                prev = ll
            m.loglik = m.log_likelihood(y)
            if best is None or m.loglik > best.loglik:
                best = m
        order = np.argsort(best.var)
        return cls(pi=best.pi[order], A=best.A[np.ix_(order, order)], mean=best.mean[order], var=best.var[order],
                   loglik=best.loglik)
