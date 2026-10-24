"""Regime-known oracle: coupled affine Riccati recursion for a SwitchingLQ cell.

If the agent could see the regime, the value function is quadratic in x for each regime:
    V_t(x, i) = P_i(t) x^2 + q_i(t) x + c_i(t),          V_H = 0.
With x' = e + g_i a + sigma_i*eps, e = A x + d_i, and S_i = h_i + gamma * sum_j T_ij P_j(t+1),
u_i = gamma * sum_j T_ij q_j(t+1), the action value is
    Q_t(x, a, i) = D_i a^2 + B_i(x) a + const,   D_i = S_i g_i^2 + rho,   B_i = g_i (2 S_i e + u_i)
so the unconstrained optimum is a* = -g_i (S_i e + u_i / 2) / D_i. Clipping it to the action
bounds is validated against the constrained DP in `mode_dp.py` (it matches within Monte Carlo
error on the E1 cells). D_i is the regime's action curvature: the *stakes* used by SIW.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RegimeKnownSolution:
    env: object
    P: np.ndarray   # (H+1, R)
    q: np.ndarray   # (H+1, R)
    c: np.ndarray   # (H+1, R)
    S: np.ndarray   # (H, R)
    u: np.ndarray   # (H, R)
    D: np.ndarray   # (H, R) action curvature (stakes)

    def _e(self, x: np.ndarray) -> np.ndarray:
        env = self.env
        return env.A * np.asarray(x)[:, None] + env.d_arr[None, :]

    def unclipped_bank(self, t: int, x: np.ndarray) -> np.ndarray:
        """Unconstrained regime-optimal action for every regime. Shape (N, R)."""
        g = self.env.g_arr[None, :]
        return -g * (self.S[t][None, :] * self._e(x) + 0.5 * self.u[t][None, :]) / self.D[t][None, :]

    def bank_actions(self, t: int, x: np.ndarray) -> np.ndarray:
        """Ideal libraries: the clipped regime-optimal action of every regime. Shape (N, R)."""
        return self.env.clip(self.unclipped_bank(t, x))

    def q_linear(self, t: int, x: np.ndarray) -> np.ndarray:
        """B_i(x) in Q_i = D_i a^2 + B_i a + const. Shape (N, R)."""
        g = self.env.g_arr[None, :]
        return g * (2.0 * self.S[t][None, :] * self._e(x) + self.u[t][None, :])

    def stakes(self, t: int) -> np.ndarray:
        return self.D[t]

    def value(self, t: int, x: np.ndarray, i: int) -> np.ndarray:
        x = np.asarray(x)
        return self.P[t, i] * x ** 2 + self.q[t, i] * x + self.c[t, i]

    def policy(self):
        """Oracle policy: uses the true regime z (pass oracle=True to rollout)."""
        def act(t, x, b, z):
            bank = self.unclipped_bank(t, x)
            return bank[np.arange(len(x)), z]
        return act


def solve_regime_known(env) -> RegimeKnownSolution:
    H, R = env.horizon, env.R
    g, d, h, T = env.g_arr, env.d_arr, env.h_arr, env.T_arr
    A, rho, gamma, sigma = env.A, env.rho, env.gamma, env.sigma_arr        # noise of the current regime
    P = np.zeros((H + 1, R)); q = np.zeros((H + 1, R)); c = np.zeros((H + 1, R))
    S = np.zeros((H, R)); u = np.zeros((H, R)); D = np.zeros((H, R))
    for t in range(H - 1, -1, -1):
        Pbar, qbar, cbar = T @ P[t + 1], T @ q[t + 1], T @ c[t + 1]
        S[t] = h + gamma * Pbar
        u[t] = gamma * qbar
        D[t] = S[t] * g ** 2 + rho
        beta2 = S[t] * rho / D[t]
        beta1 = u[t] * rho / D[t]
        beta0 = -(g ** 2) * u[t] ** 2 / (4.0 * D[t]) + S[t] * sigma ** 2 + gamma * cbar
        P[t] = beta2 * A ** 2
        q[t] = 2.0 * beta2 * A * d + beta1 * A
        c[t] = beta2 * d ** 2 + beta1 * d + beta0
    return RegimeKnownSolution(env=env, P=P, q=q, c=c, S=S, u=u, D=D)
