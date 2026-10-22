"""Cross-hedging under correlation-sign regimes.

The hedger is short an at-the-money call on asset E, which cannot be traded, and hedges with a proxy H. Daily
log returns (r_E, r_H) are bivariate normal with E's volatility fixed and H's volatility and the E-H correlation
set by a Markov regime: in the calm regime the correlation is positive and H is quiet; in the stressed regime the
correlation is negative and H is volatile (as with stock-bond correlation in risk-off periods). The
minimum-variance hedge holds h* = Delta_call(E) * rho_z * (sigma_E E) / (sigma_H,z H) units of H, so the right
hedge flips sign with the regime: the regimes call for opposite actions, as in the paper's opposite-action worlds.

The regime is revealed passively by how E and H co-move; the tracker is the exact forward filter on the daily
return pairs. Trades do not move prices, so SIW reduces to stakes weighting (Proposition P4), with stakes
proportional to the variance of the hedge instrument, k_z ~ sigma_H,z^2.

`torch_data` has the layout of `deephedging.world_torch.SimpleWorld_Spot_ATM`; features per step: price (E),
hedge_price (H), time_left, sqrt_time_left, belief (P(stressed)), regime (true, for references only).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .regime_world import bs_call_delta


@dataclass(frozen=True)
class RegimeCorrConfig:
    n_samples: int = 10_000
    steps: int = 20                         # daily hedge decisions
    dt: float = 1.0 / 252.0
    vol_e: float = 0.20                     # volatility of the exposure asset E
    vol_h: tuple = (0.10, 0.20)             # volatility of the hedge H: calm, stressed
    rho: tuple = (0.8, -0.6)                # E-H correlation: calm, stressed (calibrated, decision log 2026-10-22)
    stay: float = 0.98                      # daily probability of staying in the regime
    strike: float = 1.0
    cost_h: float = 0.0002                  # proportional trading cost on H
    action_bound: float = 5.0
    burn_in: int = 20                       # days of returns seen before the episode
    seed: int = 1234

    @property
    def transition(self) -> np.ndarray:
        s = self.stay
        return np.array([[s, 1 - s], [1 - s, s]])

    @property
    def stakes(self) -> np.ndarray:
        v = np.asarray(self.vol_h, dtype=float) ** 2
        return v / v.sum()

    def cov(self, z: int) -> np.ndarray:
        se, sh, r = self.vol_e * np.sqrt(self.dt), self.vol_h[z] * np.sqrt(self.dt), self.rho[z]
        return np.array([[se * se, r * se * sh], [r * se * sh, sh * sh]])


def pair_belief(r: np.ndarray, cfg: RegimeCorrConfig) -> np.ndarray:
    """belief[:, k] = P(z_k = stressed | return pairs on days 0..k-1). `r` has shape (N, n, 2). Causal."""
    N, n, _ = r.shape
    T = cfg.transition
    means = [np.array([-0.5 * cfg.vol_e ** 2, -0.5 * cfg.vol_h[z] ** 2]) * cfg.dt for z in (0, 1)]
    inv = [np.linalg.inv(cfg.cov(z)) for z in (0, 1)]
    logdet = [np.log(np.linalg.det(cfg.cov(z))) for z in (0, 1)]
    prior = np.full((N, 2), 0.5)
    belief = np.empty((N, n))
    for k in range(n):
        belief[:, k] = prior[:, 1]
        ll = np.stack([-0.5 * (np.einsum("ni,ij,nj->n", r[:, k] - means[z], inv[z], r[:, k] - means[z]) + logdet[z])
                       for z in (0, 1)], 1)
        ll -= ll.max(1, keepdims=True)
        post = prior * np.exp(ll)
        post /= post.sum(1, keepdims=True)
        prior = post @ T
    return belief


class RegimeCorrWorld:
    def __init__(self, cfg: RegimeCorrConfig, dtype=np.float32):
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        N, H, B = cfg.n_samples, cfg.steps, cfg.burn_in
        n = B + H
        z = np.empty((N, n), dtype=np.int64)
        z[:, 0] = rng.integers(0, 2, N)
        for t in range(1, n):
            switch = rng.random(N) < (1 - cfg.stay)
            z[:, t] = np.where(switch, 1 - z[:, t - 1], z[:, t - 1])
        chol = [np.linalg.cholesky(cfg.cov(k)) for k in (0, 1)]
        eps = rng.standard_normal((N, n, 2))
        r = np.empty((N, n, 2))
        for k in (0, 1):
            m = z == k
            r[m] = eps[m] @ chol[k].T + np.array([-0.5 * cfg.vol_e ** 2, -0.5 * cfg.vol_h[k] ** 2]) * cfg.dt
        belief = pair_belief(r, cfg)[:, B:]
        zz = z[:, B:]
        logp = np.concatenate([np.zeros((N, 1, 2)), np.cumsum(r[:, B:], axis=1)], axis=1)
        E, Hh = np.exp(logp[..., 0]), np.exp(logp[..., 1])          # (N, steps + 1), both start at 1
        time_left = (H - np.arange(H)) * cfg.dt
        payoff = -np.maximum(E[:, H] - cfg.strike, 0.0)
        f = lambda a: np.asarray(a, dtype=dtype)
        self.data_np = dict(
            market=dict(hedges=f((Hh[:, H][:, None] - Hh[:, :H])[..., None]),
                        cost=f((cfg.cost_h * Hh[:, :H])[..., None]),
                        ubnd_a=f(np.full((N, H, 1), cfg.action_bound)), lbnd_a=f(np.full((N, H, 1), -cfg.action_bound)),
                        payoff=f(payoff)),
            features=dict(per_step=dict(price=f(E[:, :H]), hedge_price=f(Hh[:, :H]),
                                        time_left=f(np.tile(time_left, (N, 1))),
                                        sqrt_time_left=f(np.tile(np.sqrt(time_left), (N, 1))),
                                        belief=f(belief), regime=f(zz.astype(float))),
                          per_path=dict()))
        self.torch_data = self.data_np
        self.sample_weights = np.full(N, 1.0 / N, dtype=dtype)
        self.details = dict(E=E, H=Hh, regime=zz, belief=belief, time_left=time_left)

    def config_dict(self) -> dict:
        return asdict(self.cfg)

    def regime_hedge(self) -> np.ndarray:
        """Minimum-variance cross-hedge in each regime, shape (N, steps, 2): units of H to hold."""
        cfg, d = self.cfg, self.details
        N = cfg.n_samples
        delta = bs_call_delta(d["E"][:, :-1], cfg.strike, cfg.vol_e, np.tile(d["time_left"], (N, 1)))
        ratio = np.stack([cfg.rho[k] * cfg.vol_e / cfg.vol_h[k] for k in (0, 1)])          # (2,)
        return (delta * d["E"][:, :-1] / d["H"][:, :-1])[..., None] * ratio

    def offset(self, position: np.ndarray) -> np.ndarray:
        """Liability offset of holding `position` (N, steps) units of H, with trading costs."""
        d, cfg = self.details, self.cfg
        trades = np.diff(np.concatenate([np.zeros((cfg.n_samples, 1)), position], 1), axis=1)
        pnl = (position * np.diff(d["H"], axis=1)).sum(1)
        cost = (np.abs(trades) * cfg.cost_h * d["H"][:, :-1]).sum(1)
        return self.data_np["market"]["payoff"].astype(float) + pnl - cost
