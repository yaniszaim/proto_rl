"""Bayes-optimal reference for two-regime SwitchingLQ cells: dynamic programming over (x, belief, t).

The agent cannot see z_t; it knows (x_t, p_t) with p_t = b_t(regime 0). The Bayes-optimal value
    V_t(x, p) = min_a  sum_z P(z) E_eps[ h_z x'^2 + rho a^2 + gamma V_{t+1}(x', p') ],
where P(z) = (p, 1-p), x' = A x + g_z a + d_z + sigma_z*eps, and p' is the filter update of p after
observing x' (posterior, then one step of T). Because the likelihood ratio depends only on the
innovation x' - A x, the next belief p' depends on (p, a, z, eps) and not on x.

Solved on an (x, p) grid with bilinear interpolation (clamped at the edges), Gauss–Hermite
quadrature for the noise and a discrete action grid. The greedy policy is evaluated by Monte
Carlo on scenario tapes; grid accuracy is checked by refining every grid dimension.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass
class BeliefDPSolution:
    env: object
    xs: np.ndarray
    ps: np.ndarray
    acts: np.ndarray
    e: np.ndarray
    w: np.ndarray
    V: np.ndarray       # (H+1, nx, np)
    secs: float

    def _interp(self, V: np.ndarray, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        xs, ps = self.xs, self.ps
        fx = np.clip((x - xs[0]) / (xs[1] - xs[0]), 0.0, len(xs) - 1 - 1e-9)
        ix = fx.astype(np.int64)
        tx = fx - ix
        fp = np.clip(p * (len(ps) - 1), 0.0, len(ps) - 1 - 1e-9)
        ip = fp.astype(np.int64)
        tp = fp - ip
        return ((1 - tx) * (1 - tp) * V[ix, ip] + tx * (1 - tp) * V[ix + 1, ip]
                + (1 - tx) * tp * V[ix, ip + 1] + tx * tp * V[ix + 1, ip + 1])

    def grid_value(self, n_x0: int = 401) -> float:
        """E[V_0(x0, p0)] with x0 ~ U[x0_low, x0_high] and p0 the initial belief in regime 0."""
        env = self.env
        x0 = np.linspace(env.x0_low, env.x0_high, n_x0)
        p0 = np.full(n_x0, env.initial_belief()[0])
        return float(self._interp(self.V[0], x0, p0).mean())

    def greedy_actions(self, t: int, x: np.ndarray, p: np.ndarray, chunk: int = 1500) -> np.ndarray:
        """One-step lookahead with V_{t+1}: the (grid) Bayes-optimal action for each (x, p)."""
        env = self.env
        g, d, h, T = env.g_arr, env.d_arr, env.h_arr, env.T_arr
        acts, e, w = self.acts, self.e, self.w
        sg = env.sigma_arr
        innov = g[None, :, None] * acts[:, None, None] + d[None, :, None] + sg[None, :, None] * e[None, None, :]  # (na,2,ne)
        l0 = np.exp(-0.5 * ((innov - g[0] * acts[:, None, None] - d[0]) / sg[0]) ** 2)
        l1 = np.exp(-0.5 * ((innov - g[1] * acts[:, None, None] - d[1]) / sg[1]) ** 2) * (sg[0] / sg[1])
        out = np.empty(len(x))
        Vn = self.V[t + 1]
        for s in range(0, len(x), chunk):
            xs_, ps_ = x[s:s + chunk], p[s:s + chunk]
            P = ps_[:, None, None, None]
            post = P * l0[None] / (P * l0[None] + (1 - P) * l1[None] + 1e-300)
            pn = post * T[0, 0] + (1 - post) * T[1, 0]
            xn = env.A * xs_[:, None, None, None] + innov[None]
            stage = h[None, None, :, None] * xn ** 2 + env.rho * acts[None, :, None, None] ** 2
            tot = stage + env.gamma * self._interp(Vn, xn, pn)
            tot = (tot * w).sum(-1)                                   # (n, na, 2)
            tot = ps_[:, None] * tot[:, :, 0] + (1 - ps_[:, None]) * tot[:, :, 1]
            out[s:s + chunk] = acts[np.argmin(tot, axis=1)]
        return out

    def policy(self):
        def act(t, x, b):
            return self.greedy_actions(t, x, b[:, 0])
        return act


def solve_belief_dp(env, nx: int = 201, xmax: float = 5.0, n_belief: int = 51, na: int = 41,
                    ne: int = 12, chunk: int = 32, dtype=np.float32) -> BeliefDPSolution:
    if env.R != 2:
        raise ValueError("belief DP is implemented for two regimes")
    t0 = time.time()
    H = env.horizon
    g, d, h, T = env.g_arr, env.d_arr, env.h_arr, env.T_arr
    xs = np.linspace(-xmax, xmax, nx)
    ps = np.linspace(0.0, 1.0, n_belief)
    acts = np.linspace(-env.a_max, env.a_max, na)
    e, w = np.polynomial.hermite_e.hermegauss(ne)
    w = (w / w.sum()).astype(dtype)

    sg = env.sigma_arr                                                      # likelihoods relative to regime 0's
    innov = g[None, :, None] * acts[:, None, None] + d[None, :, None] + sg[None, :, None] * e[None, None, :]  # (na,2,ne)
    l0 = np.exp(-0.5 * ((innov - g[0] * acts[:, None, None] - d[0]) / sg[0]) ** 2)
    l1 = np.exp(-0.5 * ((innov - g[1] * acts[:, None, None] - d[1]) / sg[1]) ** 2) * (sg[0] / sg[1])
    P = ps[:, None, None, None]
    post = P * l0[None] / (P * l0[None] + (1 - P) * l1[None] + 1e-300)      # (np,na,2,ne)
    pnext = post * T[0, 0] + (1 - post) * T[1, 0]
    fp = np.clip(pnext * (n_belief - 1), 0, n_belief - 1 - 1e-9)
    ip = fp.astype(np.int64)
    tp = (fp - ip).astype(dtype)

    xnext = env.A * xs[:, None, None, None] + innov[None]                     # (nx,na,2,ne)
    fx = np.clip((xnext - xs[0]) / (xs[1] - xs[0]), 0, nx - 1 - 1e-9)
    ix = fx.astype(np.int64)
    tx = (fx - ix).astype(dtype)
    stage = (h[None, None, :, None] * xnext ** 2 + env.rho * acts[None, :, None, None] ** 2).astype(dtype)
    pz = np.stack([ps, 1 - ps], axis=1).astype(dtype)                       # (np, 2)

    V = np.zeros((H + 1, nx, n_belief), dtype=dtype)
    IP = ip[None]                                                           # (1,np,na,2,ne)
    TP = tp[None]
    for t in range(H - 1, -1, -1):
        Vn = V[t + 1]
        for s in range(0, nx, chunk):
            IX = ix[s:s + chunk, None]                                      # (c,1,na,2,ne)
            TX = tx[s:s + chunk, None]
            v = ((1 - TX) * (1 - TP) * Vn[IX, IP] + TX * (1 - TP) * Vn[IX + 1, IP]
                 + (1 - TX) * TP * Vn[IX, IP + 1] + TX * TP * Vn[IX + 1, IP + 1])  # (c,np,na,2,ne)
            q = (stage[s:s + chunk, None] + env.gamma * v) @ w               # (c,np,na,2)
            q = (q * pz[None, :, None, :]).sum(-1)                         # (c,np,na)
            V[t, s:s + chunk] = q.min(axis=-1)
    return BeliefDPSolution(env=env, xs=xs, ps=ps, acts=acts, e=e, w=w.astype(float), V=V, secs=time.time() - t0)
