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


@dataclass
class MultiGaussianHMM:
    """Gaussian HMM with vector observations (e.g. daily return pairs), fitted by EM; causal forward filter.
    States are sorted by the correlation between the first two coordinates (state 0 = most negative)."""
    pi: np.ndarray       # (R,)
    A: np.ndarray        # (R, R)
    mean: np.ndarray     # (R, D)
    cov: np.ndarray      # (R, D, D)
    loglik: float = float("nan")

    def _loglik_obs(self, y: np.ndarray) -> np.ndarray:
        R, D = self.mean.shape
        out = np.empty((len(y), R))
        for k in range(R):
            inv = np.linalg.inv(self.cov[k])
            _, logdet = np.linalg.slogdet(self.cov[k])
            d = y - self.mean[k]
            out[:, k] = -0.5 * (np.einsum("ni,ij,nj->n", d, inv, d) + logdet + D * np.log(2 * np.pi))
        return out

    def _forward(self, y):
        le = self._loglik_obs(y)
        T, R = le.shape
        alpha, logc = np.empty((T, R)), np.empty(T)
        prior = self.pi
        for t in range(T):
            m = le[t].max()
            a = prior * np.exp(le[t] - m)
            c = a.sum()
            alpha[t], logc[t] = a / c, np.log(c) + m
            prior = alpha[t] @ self.A
        return alpha, logc, le

    def filter(self, y: np.ndarray) -> np.ndarray:
        """P(z_t = k | y_1..y_t), shape (T, R)."""
        return self._forward(y)[0]

    def predict(self, y: np.ndarray) -> np.ndarray:
        """P(z_t = k | y_1..y_{t-1}), shape (T, R): the belief available before day t's observation."""
        f = self.filter(y)
        return np.vstack([self.pi, f[:-1] @ self.A])

    def corr(self) -> np.ndarray:
        return self.cov[:, 0, 1] / np.sqrt(self.cov[:, 0, 0] * self.cov[:, 1, 1])

    @classmethod
    def fit(cls, y: np.ndarray, R: int = 2, n_init: int = 10, seed: int = 0, max_iter: int = 300,
            tol: float = 1e-8, correlation_only: bool = False) -> "MultiGaussianHMM":
        """EM from `n_init` random starts. With `correlation_only` (two coordinates), the states share their means
        and variances and differ only in the correlation: regimes defined by co-movement, not by volatility."""
        y = np.asarray(y, dtype=float)
        T, D = y.shape
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(n_init):
            idx = rng.choice(T, R, replace=False)
            base = np.cov(y.T)
            m = cls(pi=np.full(R, 1.0 / R), A=np.full((R, R), 0.02 / max(R - 1, 1)) + np.eye(R) * (0.98 - 0.02 / max(R - 1, 1)),
                    mean=y[idx] * 0.0 + y.mean(0), cov=np.stack([base * rng.uniform(0.5, 2.0) for _ in range(R)]))
            for k in range(R):                                   # random correlation tilt per start
                r = rng.uniform(-0.8, 0.8)
                s = np.sqrt(np.diag(m.cov[k]))
                m.cov[k][0, 1] = m.cov[k][1, 0] = r * s[0] * s[1]
            prev = -np.inf
            for _ in range(max_iter):
                alpha, logc, le = m._forward(y)
                beta = np.ones((T, R))
                for t in range(T - 2, -1, -1):
                    w = np.exp(le[t + 1] - le[t + 1].max()) * beta[t + 1]
                    beta[t] = m.A @ w
                    beta[t] /= beta[t].sum()
                gam = alpha * beta
                gam /= gam.sum(1, keepdims=True)
                em = np.exp(le[1:] - le[1:].max(1, keepdims=True)) * beta[1:]
                xi = alpha[:-1, :, None] * m.A[None] * em[:, None, :]
                xi /= xi.sum((1, 2), keepdims=True)
                m.pi = gam[0]
                m.A = xi.sum(0) / xi.sum(0).sum(1, keepdims=True)
                w = gam.sum(0)
                m.mean = (gam.T @ y) / w[:, None]
                for k in range(R):
                    d = y - m.mean[k]
                    m.cov[k] = (gam[:, k, None] * d).T @ d / w[k] + 1e-12 * np.eye(D)
                if correlation_only:                              # shared means and variances, state-specific correlation
                    mu = y.mean(0)
                    var = ((y - mu) ** 2).mean(0)
                    sd = np.sqrt(var)
                    for k in range(R):
                        d = y - mu
                        r = np.clip(((gam[:, k] * d[:, 0] * d[:, 1]).sum() / w[k]) / (sd[0] * sd[1]), -0.99, 0.99)
                        m.mean[k] = mu
                        m.cov[k] = np.array([[var[0], r * sd[0] * sd[1]], [r * sd[0] * sd[1], var[1]]])
                ll = float(logc.sum())
                if ll - prev < tol * abs(ll):
                    break
                prev = ll
            m.loglik = float(m._forward(y)[1].sum())
            if best is None or m.loglik > best.loglik:
                best = m
        order = np.argsort(best.corr())
        return cls(pi=best.pi[order], A=best.A[np.ix_(order, order)], mean=best.mean[order], cov=best.cov[order],
                   loglik=best.loglik)
