"""A simulated market whose volatility switches between regimes, in the Deep Hedging data layout.

Spot follows geometric Brownian motion whose volatility is sigma_{z_t}, with z_t a Markov chain (daily steps).
A short at-the-money European call is hedged with the spot over `steps` days. A burn-in of returns before
the episode gives the regime tracker some history, as on real data.

The tracker is the exact forward filter on daily log returns, r_t ~ N((mu - sigma_z^2/2) dt, sigma_z^2 dt),
using the true parameters (stage C will fit them). The belief at a decision uses returns up to that time
only. Per-step features: price, time_left, sqrt_time_left, belief (P(high volatility)), regime (true, for
oracle baselines only).

`torch_data` has the same structure as `deephedging.world_torch.SimpleWorld_Spot_ATM`, so the existing gym
and trainer run unchanged. Hedge P&L uses trade-to-terminal returns (S_T - S_t), as in that world.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class RegimeVolConfig:
    n_samples: int = 10_000
    steps: int = 20                 # daily hedge decisions per episode
    dt: float = 1.0 / 252.0
    vols: tuple = (0.15, 0.35)      # regime 0 calm, regime 1 volatile
    stay: float = 0.98              # daily probability of staying in the regime
    drift: float = 0.0
    strike: float = 1.0             # relative to the spot at the episode start
    cost_s: float = 0.0002          # proportional trading cost on the spot
    action_bound: float = 5.0
    burn_in: int = 20               # days of returns observed before the episode
    seed: int = 1234

    @property
    def transition(self) -> np.ndarray:
        s = self.stay
        return np.array([[s, 1 - s], [1 - s, s]])

    @property
    def stakes(self) -> np.ndarray:
        """Regime stakes for stakes weighting: a hedge error of size e costs about e^2 S^2 sigma_i^2 dt."""
        v = np.asarray(self.vols, dtype=float)
        return v ** 2 / (v ** 2).sum()


def bs_call_delta(spot: np.ndarray, strike: float, vol, time_left: np.ndarray) -> np.ndarray:
    tau = np.maximum(time_left, 1e-12)
    d1 = (np.log(spot / strike) + 0.5 * vol ** 2 * tau) / (vol * np.sqrt(tau))
    return norm.cdf(d1)


def regime_belief(returns: np.ndarray, cfg: RegimeVolConfig) -> np.ndarray:
    """Exact forward filter on daily log returns: belief[:, k] = P(z_k = volatile | r_0 .. r_{k-1}).

    `returns` has shape (N, n), returns[:, k] being the return over day k. Causal by construction."""
    vols, T, dt = np.asarray(cfg.vols, dtype=float), cfg.transition, cfg.dt
    mean = (cfg.drift - 0.5 * vols ** 2) * dt
    sd = vols * np.sqrt(dt)
    N, n = returns.shape
    prior = np.full((N, 2), 0.5)
    belief = np.empty((N, n))
    for k in range(n):
        belief[:, k] = prior[:, 1]
        lik = np.exp(-0.5 * ((returns[:, k, None] - mean) / sd) ** 2) / sd
        post = prior * lik
        post /= post.sum(1, keepdims=True)
        prior = post @ T
    return belief


class RegimeVolWorld:
    def __init__(self, cfg: RegimeVolConfig, dtype=np.float32):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        N, H, B, dt = cfg.n_samples, cfg.steps, cfg.burn_in, cfg.dt
        vols, T = np.asarray(cfg.vols, dtype=float), cfg.transition
        n = B + H
        z = np.empty((N, n), dtype=np.int64)
        z[:, 0] = rng.integers(0, 2, N)                      # stationary law of a symmetric chain
        for t in range(1, n):
            switch = rng.random(N) < (1 - cfg.stay)
            z[:, t] = np.where(switch, 1 - z[:, t - 1], z[:, t - 1])
        sig = vols[z]
        r = (cfg.drift - 0.5 * sig ** 2) * dt + sig * np.sqrt(dt) * rng.standard_normal((N, n))   # r[:, k]: return over day k

        belief = regime_belief(r, cfg)

        logS = np.concatenate([np.zeros((N, 1)), np.cumsum(r[:, B:], axis=1)], axis=1)
        spot = np.exp(logS)                                  # (N, H + 1), S_0 = 1 at the episode start
        time_left = (H - np.arange(H)) * dt
        payoff = -np.maximum(spot[:, H] - cfg.strike, 0.0)   # short call: the hedger pays the call
        hedges = (spot[:, H][:, None] - spot[:, :H])[..., None]

        f = lambda a: np.asarray(a, dtype=dtype)
        self.data_np = dict(
            market=dict(hedges=f(hedges), cost=f(cfg.cost_s * spot[:, :H, None]),
                        ubnd_a=f(np.full((N, H, 1), cfg.action_bound)), lbnd_a=f(np.full((N, H, 1), -cfg.action_bound)),
                        payoff=f(payoff)),
            features=dict(per_step=dict(price=f(spot[:, :H]), spot=f(spot[:, :H]),
                                        time_left=f(np.tile(time_left, (N, 1))),
                                        sqrt_time_left=f(np.tile(np.sqrt(time_left), (N, 1))),
                                        belief=f(belief[:, B:]), regime=f(z[:, B:].astype(float))),
                          per_path=dict()))
        self.torch_data = self.data_np
        self.sample_weights = np.full(N, 1.0 / N, dtype=dtype)
        self.details = dict(spot=spot, regime=z[:, B:], belief=belief[:, B:], vol=sig[:, B:], time_left=time_left)

    def config_dict(self) -> dict:
        return asdict(self.cfg)

    def delta_states(self, vol_source: str = "belief") -> np.ndarray:
        """States (price, position, time_left) visited by Black-Scholes delta hedging, used to pick prototype
        cases from realistic positions (as the empirical study's 'spot_delta' source). The volatility is the
        belief-weighted one (`belief`) or the true regime's (`regime`). Shape (N * steps, 3)."""
        d, cfg = self.details, self.cfg
        v = np.asarray(cfg.vols)
        vol = v[d["regime"]] if vol_source == "regime" else (1 - d["belief"]) * v[0] + d["belief"] * v[1]
        tl = np.tile(d["time_left"], (cfg.n_samples, 1))
        pos = bs_call_delta(d["spot"][:, :-1], cfg.strike, vol, tl)
        prev = np.concatenate([np.zeros((cfg.n_samples, 1)), pos[:, :-1]], axis=1)   # position held when deciding
        return np.stack([d["spot"][:, :-1], prev, tl], axis=-1).reshape(-1, 3)
