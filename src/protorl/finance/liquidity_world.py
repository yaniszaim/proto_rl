"""A simulated market whose trading costs switch between a cheap and an expensive regime (liquidity regimes).

Spot follows geometric Brownian motion with constant volatility. The proportional trading cost on day t is
c_{z_t}, with z_t a Markov chain. Each day a noisy spread is quoted, log s_t = log c_{z_t} + eta * noise, so
the regime is revealed passively (it does not depend on the trades); the tracker is the exact forward filter
on the quoted spreads, using only spreads quoted up to the decision. A burn-in of quotes before the episode
gives it history. Trades do not move prices.

Both regimes push the hedge toward delta and differ only in how much it pays to trade, so this is a
same-direction world: the theory predicts no turn-off, and with linear costs the regimes' stakes (action
curvatures) are equal, so stakes weighting coincides with averaging. What the world tests is the value of
regime-specific libraries (a "trade freely" and a "trade sparingly" playbook).

`torch_data` has the layout of `deephedging.world_torch.SimpleWorld_Spot_ATM`; the per-day cost enters through
market["cost"], which the existing gym already charges on every trade.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .regime_world import bs_call_delta


@dataclass(frozen=True)
class RegimeCostConfig:
    n_samples: int = 10_000
    steps: int = 20                     # daily hedge decisions
    dt: float = 1.0 / 252.0
    vol: float = 0.20
    costs: tuple = (0.0001, 0.0050)     # proportional cost per unit traded, cheap and expensive regimes
    stay: float = 0.97                  # daily probability of staying in the regime
    spread_noise: float = 0.6           # standard deviation of the log quoted spread around log c_z
    drift: float = 0.0
    strike: float = 1.0
    action_bound: float = 5.0
    burn_in: int = 10
    seed: int = 1234

    @property
    def transition(self) -> np.ndarray:
        s = self.stay
        return np.array([[s, 1 - s], [1 - s, s]])

    @property
    def stakes(self) -> np.ndarray:
        """Equal: with linear costs neither regime has more action curvature (stakes weighting = averaging)."""
        return np.array([0.5, 0.5])


def spread_belief(log_spread: np.ndarray, cfg: RegimeCostConfig) -> np.ndarray:
    """belief[:, k] = P(z_k = expensive | spreads quoted on days 0..k). The day-k quote is known before the
    day-k trade, so it is used. Causal: later quotes never enter."""
    mu = np.log(np.asarray(cfg.costs, dtype=float))
    T, eta = cfg.transition, cfg.spread_noise
    N, n = log_spread.shape
    prior = np.full((N, 2), 0.5)
    belief = np.empty((N, n))
    for k in range(n):
        lik = np.exp(-0.5 * ((log_spread[:, k, None] - mu) / eta) ** 2)
        post = prior * lik
        post /= post.sum(1, keepdims=True)
        belief[:, k] = post[:, 1]
        prior = post @ T
    return belief


class RegimeCostWorld:
    def __init__(self, cfg: RegimeCostConfig, dtype=np.float32):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        N, H, B, dt = cfg.n_samples, cfg.steps, cfg.burn_in, cfg.dt
        n = B + H
        z = np.empty((N, n), dtype=np.int64)
        z[:, 0] = rng.integers(0, 2, N)
        for t in range(1, n):
            switch = rng.random(N) < (1 - cfg.stay)
            z[:, t] = np.where(switch, 1 - z[:, t - 1], z[:, t - 1])
        costs = np.asarray(cfg.costs, dtype=float)
        log_spread = np.log(costs)[z] + cfg.spread_noise * rng.standard_normal((N, n))
        belief = spread_belief(log_spread, cfg)[:, B:]
        zz = z[:, B:]
        r = (cfg.drift - 0.5 * cfg.vol ** 2) * dt + cfg.vol * np.sqrt(dt) * rng.standard_normal((N, H))
        spot = np.exp(np.concatenate([np.zeros((N, 1)), np.cumsum(r, axis=1)], axis=1))
        time_left = (H - np.arange(H)) * dt
        payoff = -np.maximum(spot[:, H] - cfg.strike, 0.0)
        f = lambda a: np.asarray(a, dtype=dtype)
        self.data_np = dict(
            market=dict(hedges=f((spot[:, H][:, None] - spot[:, :H])[..., None]),
                        cost=f((costs[zz] * spot[:, :H])[..., None]),
                        ubnd_a=f(np.full((N, H, 1), cfg.action_bound)), lbnd_a=f(np.full((N, H, 1), -cfg.action_bound)),
                        payoff=f(payoff)),
            features=dict(per_step=dict(price=f(spot[:, :H]), spot=f(spot[:, :H]),
                                        time_left=f(np.tile(time_left, (N, 1))),
                                        sqrt_time_left=f(np.tile(np.sqrt(time_left), (N, 1))),
                                        spread=f(log_spread[:, B:]), belief=f(belief), regime=f(zz.astype(float))),
                          per_path=dict()))
        self.torch_data = self.data_np
        self.sample_weights = np.full(N, 1.0 / N, dtype=dtype)
        self.details = dict(spot=spot, regime=zz, belief=belief, cost=costs[zz], time_left=time_left)

    def config_dict(self) -> dict:
        return asdict(self.cfg)

    def banded_delta(self, half_width: np.ndarray) -> np.ndarray:
        """Liability offset of Black-Scholes delta hedging with a no-trade band: the position is moved to the
        nearest edge of [delta - w_t, delta + w_t] when outside it. `half_width` broadcasts to (N, steps)."""
        cfg, d = self.cfg, self.details
        N, H = cfg.n_samples, cfg.steps
        S = d["spot"]
        delta = bs_call_delta(S[:, :-1], cfg.strike, cfg.vol, np.tile(d["time_left"], (N, 1)))
        w = np.broadcast_to(np.asarray(half_width, dtype=float), (N, H))
        pos, pnl, cost = np.zeros(N), np.zeros(N), np.zeros(N)
        for t in range(H):
            target = np.clip(pos, delta[:, t] - w[:, t], delta[:, t] + w[:, t])
            cost += np.abs(target - pos) * d["cost"][:, t] * S[:, t]
            pos = target
            pnl += pos * (S[:, t + 1] - S[:, t])
        return self.data_np["market"]["payoff"].astype(float) + pnl - cost
