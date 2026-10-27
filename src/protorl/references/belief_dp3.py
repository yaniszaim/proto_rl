"""Bayes-optimal reference for three-regime SwitchingLQ cells: dynamic programming over (x, belief, t).

The same backup as belief_dp.py (two regimes), with the belief b = (b_0, b_1, b_2) on a regular triangular grid of the
probability simplex: the points (i, j, n - i - j) / n. Values between grid points are interpolated linearly inside the
small triangle that contains the belief, and linearly in x. Because the likelihood ratios depend only on the innovation
x' - A x, the next belief depends on (b, a, z, eps) and not on x, so it is located on the simplex once, before the
backward pass.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


class Simplex3:
    """Regular triangular grid on the 2-simplex with linear interpolation inside each small triangle."""

    def __init__(self, n: int):
        self.n = n
        ij = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)])
        self.ij = ij
        self.index = -np.ones((n + 2, n + 2), dtype=np.int64)
        self.index[ij[:, 0], ij[:, 1]] = np.arange(len(ij))
        self.points = np.c_[ij / n, 1.0 - ij.sum(1) / n]               # (M, 3) beliefs

    def __len__(self) -> int:
        return len(self.ij)

    def locate(self, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Grid indices (..., 3) and barycentric weights (..., 3) of the triangle containing each belief."""
        n = self.n
        u = np.clip(b[..., 0] * n, 0.0, n)
        v = np.clip(b[..., 1] * n, 0.0, n - u)
        i = np.minimum(np.floor(u), n).astype(np.int64)
        j = np.minimum(np.floor(v), n - i).astype(np.int64)
        r, s = u - i, v - j
        lower = (r + s) <= 1.0
        # lower triangle: (i, j), (i+1, j), (i, j+1); upper: (i+1, j+1), (i, j+1), (i+1, j)
        i0 = np.where(lower, i, i + 1); j0 = np.where(lower, j, j + 1)
        i1 = np.where(lower, i + 1, i); j1 = np.where(lower, j, j + 1)
        i2 = np.where(lower, i, i + 1); j2 = np.where(lower, j + 1, j)
        w0 = np.where(lower, 1.0 - r - s, r + s - 1.0)
        w1 = np.where(lower, r, 1.0 - r)
        w2 = np.where(lower, s, 1.0 - s)
        base = self.index[i, j]
        idx = []
        for ii, jj in ((i0, j0), (i1, j1), (i2, j2)):
            k = self.index[np.minimum(ii, n + 1), np.minimum(jj, n + 1)]
            idx.append(np.where(k >= 0, k, base))                       # off-grid vertices only ever get weight 0
        w = np.stack([w0, w1, w2], axis=-1)
        return np.stack(idx, axis=-1), np.clip(w, 0.0, 1.0)


@dataclass
class BeliefDP3Solution:
    env: object
    xs: np.ndarray
    grid: Simplex3
    acts: np.ndarray
    e: np.ndarray
    w: np.ndarray
    V: np.ndarray       # (H+1, nx, M)
    secs: float

    def _interp(self, V: np.ndarray, x: np.ndarray, b: np.ndarray) -> np.ndarray:
        xs = self.xs
        fx = np.clip((x - xs[0]) / (xs[1] - xs[0]), 0.0, len(xs) - 1 - 1e-9)
        ix = fx.astype(np.int64)
        tx = fx - ix
        k, wk = self.grid.locate(b)
        out = np.zeros(x.shape)
        for m in range(3):
            out += wk[..., m] * ((1 - tx) * V[ix, k[..., m]] + tx * V[ix + 1, k[..., m]])
        return out

    def greedy_actions(self, t: int, x: np.ndarray, b: np.ndarray, chunk: int = 400) -> np.ndarray:
        """One-step lookahead with V_{t+1}: the (grid) Bayes-optimal action for each (x, b)."""
        env = self.env
        g, d, h, T, sg = env.g_arr, env.d_arr, env.h_arr, env.T_arr, env.sigma_arr
        acts, e, w = self.acts, self.e, self.w
        innov = g[None, :, None] * acts[:, None, None] + d[None, :, None] + sg[None, :, None] * e[None, None, :]  # (na,3,ne)
        L = np.stack([np.exp(-0.5 * ((innov - g[j] * acts[:, None, None] - d[j]) / sg[j]) ** 2) * (sg[0] / sg[j])
                      for j in range(3)], axis=-1)                                                            # (na,3,ne,3)
        out = np.empty(len(x))
        for s in range(0, len(x), chunk):
            xs_, bs = x[s:s + chunk], b[s:s + chunk]
            q = bs[:, None, None, None, :] * L[None]                                                          # (c,na,3,ne,3)
            q = q / (q.sum(-1, keepdims=True) + 1e-300)
            bn = q @ T
            xn = env.A * xs_[:, None, None, None] + innov[None]                                               # (c,na,3,ne)
            stage = h[None, None, :, None] * xn ** 2 + env.rho * acts[None, :, None, None] ** 2
            tot = ((stage + env.gamma * self._interp(self.V[t + 1], xn, bn)) * w).sum(-1)                     # (c,na,3)
            tot = (tot * bs[:, None, :]).sum(-1)
            out[s:s + chunk] = acts[np.argmin(tot, axis=1)]
        return out

    def policy(self):
        def act(t, x, b):
            return self.greedy_actions(t, x, b)
        return act

    def grid_value(self, n_x0: int = 401) -> float:
        env = self.env
        x0 = np.linspace(env.x0_low, env.x0_high, n_x0)
        b0 = np.tile(env.initial_belief(), (n_x0, 1))
        return float(self._interp(self.V[0], x0, b0).mean())


def solve_belief_dp3(env, nx: int = 151, xmax: float = 5.0, n_simplex: int = 20, na: int = 31, ne: int = 12,
                     chunk: int = 8, dtype=np.float32) -> BeliefDP3Solution:
    if env.R != 3:
        raise ValueError("solve_belief_dp3 is for three regimes")
    t0 = time.time()
    H = env.horizon
    g, d, h, T, sg = env.g_arr, env.d_arr, env.h_arr, env.T_arr, env.sigma_arr
    xs = np.linspace(-xmax, xmax, nx)
    grid = Simplex3(n_simplex)
    acts = np.linspace(-env.a_max, env.a_max, na)
    e, w = np.polynomial.hermite_e.hermegauss(ne)
    w = (w / w.sum()).astype(dtype)

    innov = g[None, :, None] * acts[:, None, None] + d[None, :, None] + sg[None, :, None] * e[None, None, :]  # (na,3,ne)
    L = np.stack([np.exp(-0.5 * ((innov - g[j] * acts[:, None, None] - d[j]) / sg[j]) ** 2) * (sg[0] / sg[j])
                  for j in range(3)], axis=-1)                                                                # (na,3,ne,3)
    B = grid.points                                                                                           # (M,3)
    q = B[:, None, None, None, :] * L[None]                                                                   # (M,na,3,ne,3)
    q = q / (q.sum(-1, keepdims=True) + 1e-300)
    kb, wb = grid.locate(q @ T)                                                                               # (M,na,3,ne,3)
    wb = wb.astype(dtype)

    xnext = env.A * xs[:, None, None, None] + innov[None]                                                     # (nx,na,3,ne)
    fx = np.clip((xnext - xs[0]) / (xs[1] - xs[0]), 0, nx - 1 - 1e-9)
    ix = fx.astype(np.int64)
    tx = (fx - ix).astype(dtype)
    stage = (h[None, None, :, None] * xnext ** 2 + env.rho * acts[None, :, None, None] ** 2).astype(dtype)
    pz = B.astype(dtype)                                                                                      # (M,3)

    M = len(grid)
    V = np.zeros((H + 1, nx, M), dtype=dtype)
    KB, WB = kb[None], wb[None]                                                                               # (1,M,na,3,ne,3)
    for t in range(H - 1, -1, -1):
        Vn = V[t + 1]
        for s in range(0, nx, chunk):
            IX = ix[s:s + chunk, None]                                                                        # (c,1,na,3,ne)
            TX = tx[s:s + chunk, None]
            v = np.zeros(IX.shape[:1] + (M,) + IX.shape[2:], dtype=dtype)                                     # (c,M,na,3,ne)
            for m in range(3):
                km, wm = KB[..., m], WB[..., m]
                v += wm * ((1 - TX) * Vn[IX, km] + TX * Vn[IX + 1, km])
            qv = (stage[s:s + chunk, None] + env.gamma * v) @ w                                               # (c,M,na,3)
            qv = (qv * pz[None, :, None, :]).sum(-1)                                                          # (c,M,na)
            V[t, s:s + chunk] = qv.min(axis=-1)
    return BeliefDP3Solution(env=env, xs=xs, grid=grid, acts=acts, e=e, w=w.astype(float), V=V, secs=time.time() - t0)
