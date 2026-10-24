"""Combination rules for the inventory family (stage D1), on ideal libraries: the regime-known base-stock policies.

Each library proposes an order-up-to level mu_i at the current position (its base-stock level, raised to the position).
A rule combines the two proposals through the belief b:
    avg      sum_i b_i mu_i
    map      the most likely regime's proposal
    stakes   SIW's curvature stakes: weights proportional to b_i k_i, where k_i = G_i''(S_i) is how fast regime i's cost
             grows when the level misses its best level S_i (the quadratic form used in the LQ worlds)
    regret   SIW's regret stakes: the level between the proposals that minimises sum_i b_i [G_i(T) - G_i(mu_i)], the
             belief-weighted regret of the regimes' costs; identical to the curvature form when every G_i is quadratic
Demand is observed whatever the order, so SIW's information term is zero here (P4). Every rule returns an exact
combination c * mu_0 + (1 - c) * mu_1 with c in [0, 1].
"""
from __future__ import annotations

import numpy as np

RULES = ("avg", "map", "stakes", "regret")


class InventoryLibraryPolicy:
    def __init__(self, sol, rule: str, n_grid: int = 201):
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")
        self.sol, self.rule, self.n_grid = sol, rule, n_grid

    def stakes(self, t: int) -> np.ndarray:
        """k_i = G_i'' at regime i's best level S_i(t), shape (R,)."""
        sol = self.sol
        return np.array([max(float(sol.curvature(t, np.array([sol.S[t, i]]), i)[0]), 1e-12) for i in range(sol.env.R)])

    def weights(self, t: int, y: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The weight c on regime 0's proposal, shape (N,)."""
        mu = self.sol.levels(t, y)
        if self.rule == "avg":
            return b[:, 0]
        if self.rule == "map":
            return (b[:, 0] >= b[:, 1]).astype(float)
        if self.rule == "stakes":
            bk = b * self.stakes(t)[None, :]
            return bk[:, 0] / bk.sum(1)
        cs = np.linspace(0.0, 1.0, self.n_grid)
        T = cs[None, :] * mu[:, :1] + (1 - cs[None, :]) * mu[:, 1:]          # (N, n_grid)
        obj = b[:, :1] * self.sol.G_at(t, T, 0) + b[:, 1:] * self.sol.G_at(t, T, 1)
        return cs[obj.argmin(1)]

    def __call__(self, t: int, y: np.ndarray, b: np.ndarray) -> np.ndarray:
        mu = self.sol.levels(t, y)
        c = self.weights(t, y, b)
        return c * mu[:, 0] + (1 - c) * mu[:, 1]
