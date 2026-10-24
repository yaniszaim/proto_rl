"""Inventory with Markov demand regimes (stage D1): a second problem family, with non-quadratic costs.

Periodic review, zero lead time, backorders. At the start of period t the inventory position is y_t; the agent orders
up to T_t >= y_t (orders cannot be negative). Demand D_t ~ N(mu[z_t], sd[z_t]^2) then arrives, y_{t+1} = T_t - D_t and
the period costs
    h * max(y_{t+1}, 0) + p * max(-y_{t+1}, 0)          (holding and backorder cost; no ordering cost)
Demand is observed whatever the order, so the regime is revealed passively: SIW's information term vanishes (P4) and
only its stakes term matters. With p > h shortages cost more than leftover stock, the newsvendor asymmetry that makes
the regime-known costs non-quadratic in the order.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class InventorySwitching:
    name: str
    mu: tuple = (5.0, 10.0)               # mean demand per regime
    sd: tuple = (1.5, 3.0)                # demand standard deviation per regime
    h: float = 1.0                        # holding cost per unit left over
    p: float = 9.0                        # backorder cost per unit short
    T: tuple = ((0.95, 0.05), (0.05, 0.95))
    horizon: int = 60
    gamma: float = 0.99
    y0_low: float = 0.0
    y0_high: float = 10.0
    description: str = ""

    @property
    def R(self) -> int:
        return len(self.mu)

    @property
    def mu_arr(self) -> np.ndarray:
        return np.asarray(self.mu, dtype=float)

    @property
    def sd_arr(self) -> np.ndarray:
        return np.asarray(self.sd, dtype=float)

    @property
    def T_arr(self) -> np.ndarray:
        return np.asarray(self.T, dtype=float)

    def initial_belief(self) -> np.ndarray:
        """Stationary law of T (also the law of z_0)."""
        w, v = np.linalg.eig(self.T_arr.T)
        pi = np.abs(np.real(v[:, np.argmin(np.abs(w - 1.0))]))
        return pi / pi.sum()

    def stage_cost(self, y_next: np.ndarray) -> np.ndarray:
        return self.h * np.maximum(y_next, 0.0) + self.p * np.maximum(-y_next, 0.0)

    def demand_loglik(self, D: np.ndarray) -> np.ndarray:
        """log N(D; mu_i, sd_i^2) for every regime, shape (N, R)."""
        s = self.sd_arr[None, :]
        return -0.5 * ((D[:, None] - self.mu_arr[None, :]) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))

    def replace(self, **changes) -> "InventorySwitching":
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        out.update(mu=list(self.mu), sd=list(self.sd), T=[list(r) for r in self.T])
        return out

    @classmethod
    def from_dict(cls, cfg: dict) -> "InventorySwitching":
        cfg = dict(cfg)
        for k in ("mu", "sd"):
            if k in cfg:
                cfg[k] = tuple(float(v) for v in cfg[k])
        if "T" in cfg:
            cfg["T"] = tuple(tuple(float(v) for v in row) for row in cfg["T"])
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in cfg.items() if k in known})


@dataclass
class InventoryTape:
    """Paired scenarios: initial positions, regime paths and standardised demand shocks (D = mu_z + sd_z * eps)."""
    y0: np.ndarray        # (N,)
    z: np.ndarray         # (H, N)
    eps: np.ndarray       # (H, N)

    @property
    def n(self) -> int:
        return len(self.y0)


def make_inventory_tape(env: InventorySwitching, n: int, seed: int) -> InventoryTape:
    rng = np.random.default_rng(seed)
    y0 = rng.uniform(env.y0_low, env.y0_high, n)
    z = np.empty((env.horizon, n), dtype=np.int64)
    z[0] = rng.choice(env.R, size=n, p=env.initial_belief())
    u = rng.random((env.horizon, n))
    cum = np.cumsum(env.T_arr, axis=1)
    for t in range(1, env.horizon):
        z[t] = (u[t][:, None] > cum[z[t - 1]]).sum(1)
    return InventoryTape(y0=y0, z=z, eps=rng.normal(0.0, 1.0, (env.horizon, n)))


def inventory_filter_update(env: InventorySwitching, b: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Posterior after observing demand D, then one regime transition: the belief for the next period."""
    logq = np.log(np.clip(b, 1e-300, None)) + env.demand_loglik(D)
    logq -= logq.max(1, keepdims=True)
    q = np.exp(logq)
    q /= q.sum(1, keepdims=True)
    return q @ env.T_arr


def inventory_rollout(env: InventorySwitching, tape: InventoryTape, policy, oracle: bool = False) -> np.ndarray:
    """Discounted cost per episode. policy(t, y, b) (or policy(t, y, b, z) with oracle=True) returns order-up-to levels;
    orders below the current position are impossible, so the level is raised to y."""
    y, cost, disc = tape.y0.copy(), np.zeros(tape.n), 1.0
    b = np.tile(env.initial_belief(), (tape.n, 1))
    for t in range(env.horizon):
        z = tape.z[t]
        T = policy(t, y, b, z) if oracle else policy(t, y, b)
        T = np.maximum(np.asarray(T, dtype=float), y)
        D = env.mu_arr[z] + env.sd_arr[z] * tape.eps[t]
        y_next = T - D
        cost += disc * env.stage_cost(y_next)
        disc *= env.gamma
        b = inventory_filter_update(env, b, D)
        y = y_next
    return cost
