"""Learning the regime model from data (stage C): a hidden Markov switching regression.

In a SwitchingLQ world the next state is x' = A x + g_z a + d_z + sigma_z * eps with a Markov regime z. Given
trajectories (x_t, a_t, x_{t+1}), this fits A, (g_z, d_z), a common sigma (or one per regime, `shared_sigma=False`)
and the transition matrix T:
  * supervised: regime labels are available (least squares per regime, counted transitions);
  * unsupervised: EM (forward-backward E-step, weighted least squares M-step) from several random starts,
    keeping the start with the best held-out log-likelihood.
`to_env(env)` returns a copy of the world with the fitted parameters, which the agent then uses everywhere it
used the true model: the tracker (ExactFilter on the fitted world), SIW's information term and the stakes.
`bic(n)` scores the number of regimes by fit (stage C2).
Fitted regimes can come out in either order; nothing downstream depends on the order, and `align_to` reorders
them to match a reference world for reporting.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SwitchingRegression:
    A: float
    g: np.ndarray        # (R,)
    d: np.ndarray        # (R,)
    sigma: float | np.ndarray     # common, or (R,) per regime
    T: np.ndarray        # (R, R)
    pi: np.ndarray       # (R,)
    loglik: float = float("nan")

    # ------------------------------------------------------------------ likelihoods
    def _emis(self, x, a, xn) -> np.ndarray:
        """Log emission densities, shape (..., R)."""
        mean = self.A * x[..., None] + self.g * a[..., None] + self.d
        s = self.sigma if np.ndim(self.sigma) == 0 else np.asarray(self.sigma)
        return -0.5 * ((xn[..., None] - mean) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))

    def log_likelihood(self, X, Aa, Xn) -> float:
        """Total log-likelihood of trajectories, each array of shape (N, H)."""
        return float(self._forward(X, Aa, Xn)[1].sum())

    @property
    def R(self) -> int:
        return len(self.g)

    def n_params(self) -> int:
        """Free parameters: A, (g, d) per regime, the noise level(s), the rows of T and the initial law."""
        R = self.R
        return 1 + 2 * R + (1 if np.ndim(self.sigma) == 0 else R) + R * (R - 1) + (R - 1)

    def bic(self, n_obs: int) -> float:
        """Bayesian information criterion of the fitted log-likelihood (lower is better); n_obs = transitions."""
        return -2.0 * self.loglik + self.n_params() * np.log(n_obs)

    def _forward(self, X, Aa, Xn):
        le = self._emis(X, Aa, Xn)                                  # (N, H, R)
        N, H, R = le.shape
        alpha = np.empty((N, H, R))
        logc = np.empty((N, H))
        prior = np.tile(self.pi, (N, 1))
        for t in range(H):
            m = le[:, t].max(1, keepdims=True)
            p = prior * np.exp(le[:, t] - m)
            c = p.sum(1, keepdims=True)
            alpha[:, t] = p / c
            logc[:, t] = (np.log(c) + m)[:, 0]
            prior = alpha[:, t] @ self.T
        return alpha, logc, le

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit_supervised(cls, X, Aa, Xn, Z, R: int = 2, shared_sigma: bool = True) -> "SwitchingRegression":
        x, a, xn, z = X.ravel(), Aa.ravel(), Xn.ravel(), Z.ravel()
        # shared A, regime-specific (g, d): regress x' on [x, a*1{z=i}, 1{z=i}]
        cols = [x] + [a * (z == i) for i in range(R)] + [(z == i).astype(float) for i in range(R)]
        M = np.stack(cols, 1)
        coef, *_ = np.linalg.lstsq(M, xn, rcond=None)
        A, g, d = coef[0], coef[1:1 + R], coef[1 + R:1 + 2 * R]
        resid = xn - M @ coef
        sigma = float(np.sqrt(np.mean(resid ** 2))) if shared_sigma else \
            np.array([np.sqrt(np.mean(resid[z == i] ** 2)) for i in range(R)])
        counts = np.ones((R, R))                                    # add-one smoothing
        for i in range(R):
            for j in range(R):
                counts[i, j] += np.sum((Z[:, :-1] == i) & (Z[:, 1:] == j))
        T = counts / counts.sum(1, keepdims=True)
        pi = np.bincount(Z[:, 0], minlength=R) + 1.0
        m = cls(A=float(A), g=g, d=d, sigma=sigma, T=T, pi=pi / pi.sum())
        m.loglik = m.log_likelihood(X, Aa, Xn)
        return m

    @classmethod
    def fit_em(cls, X, Aa, Xn, R: int = 2, n_init: int = 5, seed: int = 0, max_iter: int = 200, tol: float = 1e-6,
               X_val=None, A_val=None, Xn_val=None, shared_sigma: bool = True,
               fix_A: float | None = None, sigma_floor: float | None = None) -> tuple["SwitchingRegression", list[dict]]:
        """EM from `n_init` random starts; keeps the best held-out log-likelihood (or training, without held-out data).
        With `shared_sigma=False` each regime has its own noise level (the M-step for A, g, d then weights regime i's
        residuals by 1 / sigma_i^2). `fix_A` keeps A fixed instead of estimating it (e.g. 0 for a signal that does not
        depend on a state, as in the HalfCheetah benchmarks). `sigma_floor` keeps every noise level at or above a floor
        (a regime collapsing onto a few points otherwise drives its noise to 0 and the likelihood to infinity); a start
        that still fails numerically is skipped. Returns (model, per-start records)."""
        if R == 1:                                                  # one regime: ordinary least squares
            x, a, xn = X.ravel(), Aa.ravel(), Xn.ravel()
            M = np.stack([x, a, np.ones_like(x)], 1)
            coef, *_ = np.linalg.lstsq(M, xn, rcond=None)
            m = cls(A=float(coef[0]), g=coef[1:2].copy(), d=coef[2:3].copy(),
                    sigma=float(np.sqrt(np.mean((xn - M @ coef) ** 2))), T=np.ones((1, 1)), pi=np.ones(1))
            m.loglik = m.log_likelihood(X, Aa, Xn)
            val = m.log_likelihood(X_val, A_val, Xn_val) if X_val is not None else m.loglik
            return m, [{"start": 0, "train_loglik": m.loglik, "val_loglik": val, "iterations": 1, "A": m.A,
                        "g": m.g.tolist(), "d": m.d.tolist(), "sigma": m.sigma, "T": m.T.tolist()}]
        rng = np.random.default_rng(seed)
        x, a, xn = X.ravel(), Aa.ravel(), Xn.ravel()
        A0 = float(fix_A) if fix_A is not None else float(np.polyfit(x, xn, 1)[0])
        s0 = float(np.std(xn - A0 * x))
        records, best, best_score = [], None, -np.inf
        for k in range(n_init):
            m = cls(A=A0, g=rng.normal(0, 0.5, R), d=rng.normal(0, 0.1, R), sigma=s0 if shared_sigma else np.full(R, s0),
                    T=np.full((R, R), 0.1 / (R - 1)) + np.eye(R) * (0.9 - 0.1 / (R - 1)), pi=np.full(R, 1.0 / R))
            prev = -np.inf
            try:
                for it in range(max_iter):
                    alpha, logc, le = m._forward(X, Aa, Xn)
                    N, H, _ = le.shape
                    beta = np.ones((N, H, R))
                    for t in range(H - 2, -1, -1):
                        w = np.exp(le[:, t + 1] - le[:, t + 1].max(1, keepdims=True)) * beta[:, t + 1]
                        beta[:, t] = w @ m.T.T
                        beta[:, t] /= beta[:, t].sum(1, keepdims=True)
                    gam = alpha * beta
                    gam /= gam.sum(2, keepdims=True)
                    em = np.exp(le[:, 1:] - le[:, 1:].max(2, keepdims=True)) * beta[:, 1:]       # (N, H-1, R)
                    xi = alpha[:, :-1, :, None] * m.T[None, None] * em[:, :, None, :]
                    xi /= xi.sum((2, 3), keepdims=True)
                    # M-step: weighted least squares with shared A (and shared sigma unless per-regime)
                    Wt = gam.reshape(-1, R)
                    cols = [x] + [a * Wt[:, i] ** 0.5 for i in range(R)]
                    design = np.zeros((len(x) * R, 1 + 2 * R))
                    target = np.zeros(len(x) * R)
                    for i in range(R):
                        sw = np.sqrt(Wt[:, i]) if shared_sigma else np.sqrt(Wt[:, i]) / m.sigma[i]
                        rows = slice(i * len(x), (i + 1) * len(x))
                        design[rows, 0] = sw * x
                        design[rows, 1 + i] = sw * a
                        design[rows, 1 + R + i] = sw
                        target[rows] = sw * xn
                    if fix_A is not None:                                  # A known: regress the rest on (g, d) only
                        target = target - float(fix_A) * design[:, 0]
                        coef, *_ = np.linalg.lstsq(design[:, 1:], target, rcond=None)
                        coef = np.r_[float(fix_A), coef]
                    else:
                        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
                    m.A, m.g, m.d = float(coef[0]), coef[1:1 + R].copy(), coef[1 + R:1 + 2 * R].copy()
                    if shared_sigma:
                        resid2 = sum(Wt[:, i] * (xn - (m.A * x + m.g[i] * a + m.d[i])) ** 2 for i in range(R))
                        m.sigma = float(np.sqrt(resid2.sum() / len(x)))
                    else:
                        m.sigma = np.array([np.sqrt((Wt[:, i] * (xn - (m.A * x + m.g[i] * a + m.d[i])) ** 2).sum()
                                                    / max(Wt[:, i].sum(), 1e-12)) for i in range(R)])
                    if sigma_floor is not None:
                        m.sigma = np.maximum(m.sigma, sigma_floor) if np.ndim(m.sigma) else max(m.sigma, sigma_floor)
                    Tn = xi.sum((0, 1)) + 1e-6
                    m.T = Tn / Tn.sum(1, keepdims=True)
                    m.pi = gam[:, 0].mean(0)
                    ll = float(logc.sum())
                    if ll - prev < tol * abs(ll):
                        break
                    prev = ll
            except (np.linalg.LinAlgError, FloatingPointError):
                records.append({"start": k, "failed": True})
                continue
            m.loglik = m.log_likelihood(X, Aa, Xn)
            val = m.log_likelihood(X_val, A_val, Xn_val) if X_val is not None else m.loglik
            records.append({"start": k, "train_loglik": m.loglik, "val_loglik": val, "iterations": it + 1,
                            "A": m.A, "g": m.g.tolist(), "d": m.d.tolist(), "sigma": np.asarray(m.sigma).tolist(),
                            "T": m.T.tolist()})
            if val > best_score:
                best, best_score = m, val
        return best, records

    # ------------------------------------------------------------------ use
    def align_to(self, env) -> "SwitchingRegression":
        """Reorder regimes to best match a reference world's (g, d) (for reporting only; two regimes)."""
        if self.R != 2 or env.R != 2:
            return self
        ref = np.stack([env.g_arr, env.d_arr], 1)
        mine = np.stack([self.g, self.d], 1)
        perm = [0, 1] if np.sum((mine - ref) ** 2) <= np.sum((mine[::-1] - ref) ** 2) else [1, 0]
        p = np.asarray(perm)
        sigma = self.sigma if np.ndim(self.sigma) == 0 else np.asarray(self.sigma)[p]
        return SwitchingRegression(A=self.A, g=self.g[p], d=self.d[p], sigma=sigma, T=self.T[np.ix_(p, p)],
                                   pi=self.pi[p], loglik=self.loglik)

    def to_env(self, env):
        """The world as the agent believes it: same horizon, costs and bounds, fitted dynamics and switching.
        A model with a different number of regimes than `env` needs a common cost weight h."""
        h = env.h
        if self.R != env.R:
            if not np.allclose(env.h_arr, env.h_arr[0]):
                raise ValueError("a model with a different number of regimes needs a common cost weight h")
            h = (float(env.h_arr[0]),) * self.R
        sigma = float(self.sigma) if np.ndim(self.sigma) == 0 else tuple(float(v) for v in self.sigma)
        return env.replace(A=float(self.A), g=tuple(float(v) for v in self.g), d=tuple(float(v) for v in self.d),
                           h=h, sigma=sigma, T=tuple(tuple(float(v) for v in row) for row in self.T))
