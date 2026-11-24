"""A regime filter learned from data, for the robots (plan S1): a hidden Markov switching linear regression.

The direction signal of the robot benchmarks is y_t = u_{z_t} . v_t + sigma eps_t (HalfCheetah: v the forward velocity,
u = +-1; Ant: v the horizontal velocity, u a unit direction). The exact filter knows u, sigma, the switching matrix and
the number of regimes, which only the simulator knows (the privilege the 2026-11-18 audit lists). This model learns
    y_t | z_t = i  ~  N(w_i . v_t + d_i, sigma^2),     z Markov with matrix T,
by EM from sequences (v_t, y_t) alone: no regime label, no known noise or switching rate. The number of regimes R is
the one modelling choice left; `select_R` scores R by held-out likelihood, as a check.

Conventions match the benchmarks' filters: a belief b is the prior of the current step's regime; `filter_step` folds
in the signal and then applies one transition; a fresh episode starts from the uniform belief. Fitted regimes come out
in any order: `aligned_to` reorders them to match another fit (for refits during training), and `perm_by_reward`
(in scripts/s1_no_privilege.py) matches them to libraries by the rewards the libraries earn, never by labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class SwitchingLinear:
    W: np.ndarray                 # (R, p) gains
    d: np.ndarray                 # (R,) offsets
    sigma: float                  # common noise
    T: np.ndarray                 # (R, R) switching matrix, rows sum to one
    pi: np.ndarray                # (R,) initial law (used in fitting; episodes are filtered from the uniform belief)
    loglik: float = float("nan")  # training log-likelihood
    val_loglik: float = float("nan")
    history: list = field(default_factory=list)

    @property
    def R(self) -> int:
        return len(self.d)

    @property
    def p(self) -> int:
        return self.W.shape[1]

    # ------------------------------------------------------------------ densities and filtering
    def log_emission(self, U: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """log N(y; w_i . v + d_i, sigma^2) for every regime: U (..., p), Y (...) -> (..., R)."""
        mean = U @ self.W.T + self.d
        return -0.5 * ((Y[..., None] - mean) / self.sigma) ** 2 - np.log(self.sigma * np.sqrt(2 * np.pi))

    def means(self, U: np.ndarray) -> np.ndarray:
        """Signal means under each regime, (..., R)."""
        return U @ self.W.T + self.d

    def filter_step(self, b: np.ndarray, u: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Posterior after the signal y given the velocity u, then one transition: b (n, R), u (n, p), y (n,)."""
        logq = np.log(np.clip(b, 1e-300, None)) + self.log_emission(u, y)
        logq -= logq.max(1, keepdims=True)
        q = np.exp(logq)
        q /= q.sum(1, keepdims=True)
        return q @ self.T

    def as_tracker(self) -> dict:
        """The parameter dict the benchmarks' batches take as `tracker`."""
        out = {"W": self.W, "d": self.d, "sigma": float(self.sigma), "T": self.T}
        if self.p == 1:                                          # HalfCheetah's fitted_update reads scalar gains g
            out["g"] = self.W[:, 0]
        return out

    # ------------------------------------------------------------------ forward-backward
    def _fb(self, U, Y, M, backward: bool = True):
        """Scaled forward-backward over sequences U (N, H, p), Y (N, H), mask M (N, H) (False: no signal that step).
        Returns (gamma (N, H, R), xi_sum (R, R), loglik per sequence (N,))."""
        N, H = Y.shape
        R = self.R
        le = self.log_emission(U, Y)
        le = np.where(M[..., None], le, 0.0)
        le_max = le.max(-1, keepdims=True)
        L = np.exp(le - le_max)                                   # (N, H, R), scaled likelihoods
        alpha = np.empty((N, H, R))
        c = np.empty((N, H))
        a = self.pi[None] * L[:, 0]
        c[:, 0] = a.sum(1)
        alpha[:, 0] = a / c[:, :1]
        for t in range(1, H):
            a = (alpha[:, t - 1] @ self.T) * L[:, t]
            c[:, t] = a.sum(1)
            alpha[:, t] = a / c[:, t:t + 1]
        ll = (np.log(c) + le_max[..., 0]).sum(1)
        if not backward:
            return None, None, ll
        beta = np.empty((N, H, R))
        beta[:, -1] = 1.0
        xi = np.zeros((R, R))
        for t in range(H - 2, -1, -1):
            bl = L[:, t + 1] * beta[:, t + 1]                       # (N, R)
            beta[:, t] = (bl @ self.T.T) / c[:, t + 1:t + 2]
            xi += np.einsum("ni,ij,nj->ij", alpha[:, t], self.T, bl / c[:, t + 1:t + 2])
        gamma = alpha * beta
        gamma /= gamma.sum(-1, keepdims=True)
        return gamma, xi, ll

    def smooth(self, U, Y, M=None) -> np.ndarray:
        """Smoothed posteriors P(z_t | the whole sequence), (N, H, R)."""
        M = np.ones(Y.shape, bool) if M is None else M
        return self._fb(U, Y, M)[0]

    def log_likelihood(self, U, Y, M=None) -> float:
        M = np.ones(Y.shape, bool) if M is None else M
        return float(self._fb(U, Y, M, backward=False)[2].sum())

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit_em(cls, U, Y, R: int, M=None, n_init: int = 5, seed: int = 0, max_iter: int = 200, tol: float = 1e-5,
               U_val=None, Y_val=None, M_val=None, init: "SwitchingLinear | None" = None, ridge: float = 1e-6,
               stay0: float = 0.99) -> "SwitchingLinear":
        """EM from `n_init` random starts (plus `init`, if given: a warm start), keeping the start with the best held-out
        log-likelihood (training log-likelihood when no held-out data is given). U (N, H, p), Y (N, H)."""
        U = np.asarray(U, dtype=float)
        U = U[..., None] if U.ndim == 2 else U
        Y = np.asarray(Y, dtype=float)
        M = np.ones(Y.shape, bool) if M is None else np.asarray(M, bool)
        has_val = U_val is not None
        if has_val:
            U_val = np.asarray(U_val, dtype=float)
            U_val = U_val[..., None] if U_val.ndim == 2 else U_val
            Y_val = np.asarray(Y_val, dtype=float)
            M_val = np.ones(Y_val.shape, bool) if M_val is None else np.asarray(M_val, bool)
        rng = np.random.default_rng(seed)
        p = U.shape[-1]
        u_scale = np.sqrt((U[M] ** 2).mean(0)) + 1e-8               # (p,)
        y_sd = float(Y[M].std()) + 1e-8
        starts = [init.copy()] if init is not None else []
        for _ in range(n_init):
            W0 = rng.normal(0, 1, (R, p)) * (y_sd / u_scale)[None] / np.sqrt(p)
            T0 = np.full((R, R), (1 - stay0) / max(R - 1, 1))
            np.fill_diagonal(T0, stay0 if R > 1 else 1.0)
            starts.append(cls(W=W0, d=rng.normal(0, 0.1 * y_sd, R), sigma=y_sd, T=T0, pi=np.full(R, 1.0 / R)))
        best = None
        for m in starts:
            m = m._em(U, Y, M, max_iter, tol, ridge, y_sd)
            m.val_loglik = m.log_likelihood(U_val, Y_val, M_val) if has_val else m.loglik
            if best is None or m.val_loglik > best.val_loglik:
                best = m
        return best

    def _em(self, U, Y, M, max_iter, tol, ridge, y_sd) -> "SwitchingLinear":
        m = self.copy()
        X = np.concatenate([U, np.ones(U.shape[:-1] + (1,))], -1)    # (N, H, p + 1)
        Xf, Yf, Mf = X[M], Y[M], M
        prev = -np.inf
        for it in range(max_iter):
            gamma, xi, ll = m._fb(U, Y, Mf)
            tot = float(ll.sum())
            m.history.append(tot)
            if tot - prev < tol * max(1.0, abs(prev)):
                break
            prev = tot
            G = gamma[M]                                              # (n, R)
            resid2 = 0.0
            for i in range(m.R):
                w = G[:, i]
                A_ = (Xf * w[:, None]).T @ Xf + ridge * np.eye(Xf.shape[1])
                coef = np.linalg.solve(A_, (Xf * w[:, None]).T @ Yf)
                m.W[i], m.d[i] = coef[:-1], coef[-1]
                resid2 += float((w * (Yf - Xf @ coef) ** 2).sum())
            m.sigma = max(np.sqrt(resid2 / len(Yf)), 1e-3 * y_sd)
            T = xi + 1e-8
            m.T = T / T.sum(1, keepdims=True)
            m.pi = gamma[:, 0].mean(0) + 1e-8
            m.pi /= m.pi.sum()
        m.loglik = prev if np.isfinite(prev) else tot
        return m

    def copy(self) -> "SwitchingLinear":
        return SwitchingLinear(W=self.W.copy(), d=self.d.copy(), sigma=float(self.sigma), T=self.T.copy(),
                               pi=self.pi.copy(), loglik=self.loglik, val_loglik=self.val_loglik)

    # ------------------------------------------------------------------ order of the regimes
    def permuted(self, perm) -> "SwitchingLinear":
        """Regime i of the result is regime perm[i] of this model."""
        perm = np.asarray(perm)
        return SwitchingLinear(W=self.W[perm].copy(), d=self.d[perm].copy(), sigma=float(self.sigma),
                               T=self.T[np.ix_(perm, perm)].copy(), pi=self.pi[perm].copy(), loglik=self.loglik,
                               val_loglik=self.val_loglik)

    def aligned_to(self, ref: "SwitchingLinear") -> "SwitchingLinear":
        """Reorder the regimes to match `ref` (smallest total distance between the gains and offsets)."""
        cost = ((self.W[None] - ref.W[:, None]) ** 2).sum(-1) + ((self.d[None] - ref.d[:, None]) ** 2)
        rows, cols = linear_sum_assignment(cost)                      # ref regime r <- this model's cols[r]
        return self.permuted(cols[np.argsort(rows)])


def select_R(U, Y, Rs=(2, 3, 4, 5, 6), M=None, U_val=None, Y_val=None, M_val=None, **kw) -> dict:
    """Held-out log-likelihood of the fitted model for each number of regimes (a check on the one modelling choice)."""
    out = {}
    for R in Rs:
        m = SwitchingLinear.fit_em(U, Y, R, M=M, U_val=U_val, Y_val=Y_val, M_val=M_val, **kw)
        out[R] = {"val_loglik": m.val_loglik, "loglik": m.loglik, "sigma": float(m.sigma)}
    return out
