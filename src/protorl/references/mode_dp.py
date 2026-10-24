"""Constrained regime-known optimum by dynamic programming on an x-grid.

Used to validate the clipped Riccati oracle: with action bounds the Riccati formula is only
approximately optimal when it saturates, so we solve
    V_t(x, i) = min_{|a| <= a_max} E[ h_i x'^2 + rho a^2 + gamma * sum_j T_ij V_{t+1}(x', j) ]
on a grid (linear interpolation, clamped at the grid edge; Gauss–Hermite quadrature for noise).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ModeDPSolution:
    env: object
    xs: np.ndarray
    V: np.ndarray      # (H+1, nx, R)
    pol: np.ndarray    # (H, nx, R)

    def policy(self):
        def act(t, x, b, z):
            out = np.empty(len(x))
            for i in range(self.env.R):
                m = z == i
                if m.any():
                    out[m] = np.interp(x[m], self.xs, self.pol[t, :, i])
            return out
        return act


def solve_mode_dp(env, nx: int = 401, xmax: float = 5.0, na: int = 201, ne: int = 16) -> ModeDPSolution:
    H, R = env.horizon, env.R
    xs = np.linspace(-xmax, xmax, nx)
    acts = np.linspace(-env.a_max, env.a_max, na)
    e, w = np.polynomial.hermite_e.hermegauss(ne)
    w = w / w.sum()
    g, d, h, T = env.g_arr, env.d_arr, env.h_arr, env.T_arr
    V = np.zeros((H + 1, nx, R))
    pol = np.zeros((H, nx, R))
    for t in range(H - 1, -1, -1):
        Vbar = V[t + 1] @ T.T          # Vbar[:, i] = sum_j T_ij V_{t+1}(., j)
        for i in range(R):
            xn = env.A * xs[:, None, None] + g[i] * acts[None, :, None] + d[i] + env.sigma_arr[i] * e[None, None, :]
            v = np.interp(xn, xs, Vbar[:, i])
            q = ((h[i] * xn ** 2 + env.rho * acts[None, :, None] ** 2 + env.gamma * v) * w).sum(-1)
            k = q.argmin(axis=1)
            V[t, :, i] = q[np.arange(nx), k]
            pol[t, :, i] = acts[k]
    return ModeDPSolution(env=env, xs=xs, V=V, pol=pol)
