"""Exact references for the inventory family (stage D1): the regime-known DP and the Bayes DP over (position, belief).

Both work on the post-order level T. Given the regime (or the belief), the cost-to-go of ordering up to T,
    G_t(T) = E_D[ c(T - D) + gamma * V_{t+1}(T - D, .) ],
does not depend on the current position y, which only requires T >= y. So V_t(y) = min_{T >= y} G_t(T) is a reverse
cumulative minimum over a grid shared by y and T, and the optimal level is the minimiser of G_t raised to y (a
base-stock policy when G_t is convex). The expected period cost is exact (the normal loss function); continuation
values, which are smooth, use a fine evenly spaced normal rule (Gauss-Hermite's few nodes would snap the newsvendor's
kinked cost to point masses).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def _grid(env, step: float, lo: float, hi: float) -> np.ndarray:
    return np.arange(lo, hi + 1e-9, step)


def _quadrature(ne: int):
    """Evenly spaced standard-normal nodes on [-6, 6] with normalised density weights."""
    e = np.linspace(-6.0, 6.0, ne)
    w = np.exp(-0.5 * e ** 2)
    return e, w / w.sum()


def expected_stage_cost(env, T: np.ndarray) -> np.ndarray:
    """E[h (T - D)^+ + p (D - T)^+] for D ~ N(mu_i, sd_i^2), exactly; shape (len(T), R)."""
    mu, sd = env.mu_arr[None, :], env.sd_arr[None, :]
    z = (np.asarray(T, dtype=float)[:, None] - mu) / sd
    shortfall = sd * (norm.pdf(z) - z * norm.sf(z))                          # E[(D - T)^+]
    return env.h * (T[:, None] - mu + shortfall) + env.p * shortfall


def _refined_argmin(G: np.ndarray, grid: np.ndarray, axis: int) -> np.ndarray:
    """Minimiser along `axis`, refined by the vertex of the parabola through the grid minimum and its neighbours."""
    G = np.moveaxis(G, axis, -1)
    j = np.clip(np.argmin(G, axis=-1), 1, G.shape[-1] - 2)
    take = lambda k: np.take_along_axis(G, k[..., None], -1)[..., 0]
    g0, g1, g2 = take(j - 1), take(j), take(j + 1)
    den = g0 - 2.0 * g1 + g2
    off = np.where(den > 1e-15, 0.5 * (g0 - g2) / np.where(den > 1e-15, den, 1.0), 0.0)
    return grid[j] + np.clip(off, -0.5, 0.5) * (grid[1] - grid[0])


def _rev_cummin(G: np.ndarray, axis: int = 0) -> np.ndarray:
    """min over grid points at or above each point (the constraint T >= y)."""
    return np.flip(np.minimum.accumulate(np.flip(G, axis), axis=axis), axis)


@dataclass
class InventoryRegimeKnown:
    env: object
    grid: np.ndarray       # (n,) shared grid of positions and order-up-to levels
    G: np.ndarray          # (H, n, R) regime-known cost-to-go of ordering up to T
    S: np.ndarray          # (H, R) base-stock levels (minimisers of G, refined between grid points)

    def G_at(self, t: int, T: np.ndarray, i: int) -> np.ndarray:
        return np.interp(T, self.grid, self.G[t, :, i])

    def levels(self, t: int, y: np.ndarray) -> np.ndarray:
        """Each library's order-up-to level at position y: its base-stock level, raised to y. Shape (N, R)."""
        return np.maximum(self.S[t][None, :], np.asarray(y, dtype=float)[:, None])

    def curvature(self, t: int, T: np.ndarray, i: int, delta: float = 0.5) -> np.ndarray:
        """G_i'' at T by a central second difference (G is smooth: an expectation over Normal demand)."""
        g = lambda u: self.G_at(t, u, i)
        return (g(T + delta) - 2.0 * g(T) + g(T - delta)) / delta ** 2


def solve_inventory_regime_known(env, step: float = 0.25, lo: float = -60.0, hi: float = 80.0,
                                 ne: int = 97) -> InventoryRegimeKnown:
    grid = _grid(env, step, lo, hi)
    e, w = _quadrature(ne)
    H, R, Tm = env.horizon, env.R, env.T_arr
    D = env.mu_arr[:, None] + env.sd_arr[:, None] * e[None, :]               # (R, ne)
    yn = grid[:, None, None] - D[None]                                       # (n, R, ne)
    stage = expected_stage_cost(env, grid)                                   # (n, R)
    V = np.zeros((len(grid), R))
    G = np.zeros((H, len(grid), R))
    for t in range(H - 1, -1, -1):
        Vbar = V @ Tm.T                                                      # Vbar[:, i] = sum_k T_ik V(., k)
        cont = np.stack([(np.interp(yn[:, i, :], grid, Vbar[:, i]) * w).sum(-1) for i in range(R)], 1)
        G[t] = stage + env.gamma * cont
        V = _rev_cummin(G[t], axis=0)
    return InventoryRegimeKnown(env=env, grid=grid, G=G, S=_refined_argmin(G, grid, axis=1))


@dataclass
class InventoryBayes:
    env: object
    grid: np.ndarray       # (n,)
    bgrid: np.ndarray      # (m,) belief in regime 1
    W: np.ndarray          # (H, n, m) cost-to-go of ordering up to T with belief b
    seconds: float = 0.0

    def W_rows(self, t: int, b1: np.ndarray) -> np.ndarray:
        """W_t(., b) for each sample's belief, by linear interpolation in b. Shape (N, n)."""
        f = np.clip(b1 * (len(self.bgrid) - 1), 0, len(self.bgrid) - 1 - 1e-9)
        k = f.astype(int)
        u = (f - k)[:, None]
        return (1 - u) * self.W[t][:, k].T + u * self.W[t][:, k + 1].T

    def levels(self, t: int, y: np.ndarray, b1: np.ndarray) -> np.ndarray:
        rows = self.W_rows(t, b1)
        rows = np.where(self.grid[None, :] >= np.asarray(y)[:, None] - 1e-12, rows, np.inf)
        return np.maximum(self.grid[np.argmin(rows, axis=1)], y)

    def value(self, t: int, y: np.ndarray, b1: np.ndarray) -> np.ndarray:
        rows = self.W_rows(t, b1)
        rows = np.where(self.grid[None, :] >= np.asarray(y)[:, None] - 1e-12, rows, np.inf)
        return rows.min(1)

    def policy(self):
        return lambda t, y, b: self.levels(t, y, b[:, 1])


def solve_inventory_bayes(env, step: float = 0.25, lo: float = -60.0, hi: float = 80.0, n_belief: int = 51,
                          ne: int = 97) -> InventoryBayes:
    if env.R != 2:
        raise ValueError("the inventory Bayes DP is implemented for two regimes")
    t0 = time.time()
    grid, bgrid = _grid(env, step, lo, hi), np.linspace(0.0, 1.0, n_belief)
    e, w = _quadrature(ne)
    H, Tm, mu, sd = env.horizon, env.T_arr, env.mu_arr, env.sd_arr
    D = mu[:, None] + sd[:, None] * e[None, :]                               # (2, ne): demand draws by true regime
    # belief update for each prior b and draw: posterior on regime 1, then one transition
    l = np.exp(-0.5 * ((D[None, :, :, None] - mu[None, None, None, :]) / sd) ** 2) / sd   # (1, 2, ne, 2) by candidate
    B = bgrid[:, None, None]
    post = B * l[..., 1] / (B * l[..., 1] + (1 - B) * l[..., 0])             # (m, 2, ne)
    bnext = post * Tm[1, 1] + (1 - post) * Tm[0, 1]
    fb = np.clip(bnext * (n_belief - 1), 0, n_belief - 1 - 1e-9)
    kb, ub = fb.astype(int), fb - fb.astype(int)                             # (m, 2, ne)
    yn = grid[:, None, None] - D[None]                                       # (n, 2, ne)
    fy = np.clip((yn - grid[0]) / step, 0, len(grid) - 1 - 1e-9)
    ky, uy = fy.astype(int), fy - fy.astype(int)                             # (n, 2, ne)
    stage = expected_stage_cost(env, grid)                                   # (n, 2)
    pz = np.stack([1 - bgrid, bgrid], 1)                                     # (m, 2)
    V = np.zeros((len(grid), n_belief))
    W = np.zeros((H, len(grid), n_belief))
    for t in range(H - 1, -1, -1):
        # bilinear interpolation of V at (yn, bnext): shapes (n, m, 2, ne)
        Ky, Uy = ky[:, None], uy[:, None]
        Kb, Ub = kb[None], ub[None]
        v = ((1 - Uy) * (1 - Ub) * V[Ky, Kb] + Uy * (1 - Ub) * V[Ky + 1, Kb]
             + (1 - Uy) * Ub * V[Ky, Kb + 1] + Uy * Ub * V[Ky + 1, Kb + 1])
        cont = (v * w).sum(-1)                                               # (n, m, 2)
        W[t] = (pz[None] * (stage[:, None, :] + env.gamma * cont)).sum(-1)
        V = _rev_cummin(W[t], axis=0)
    return InventoryBayes(env=env, grid=grid, bgrid=bgrid, W=W, seconds=time.time() - t0)
