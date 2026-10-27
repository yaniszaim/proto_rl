"""HalfCheetah with a hidden, switching target direction (stage X3): a MuJoCo benchmark where acting reveals the regime.

Gymnasium's HalfCheetah-v5 (17-dimensional observation, 6 torques in [-1, 1], 1000-step episodes) with the reward
    r_t = z_t * v_t - 0.1 ||a_t||^2,
where v_t is the forward velocity and the hidden direction z_t is +1 (regime 0, run forward) or -1 (regime 1, run
backward), switching by a Markov chain. For z = +1 this is HalfCheetah-v5's own reward. The agent sees the usual
observation and a noisy direction signal y_t = z_t v_t + sigma eps_t (a noisy reward), so it learns the direction only
while it moves. Averaging the forward and backward gaits stands still and learns nothing: a large-scale mirror world.
The tracker is the exact filter on y_t; the dynamics do not depend on the direction, only the reward does.
`wrong_way` (X3b) multiplies the reward of moving against regime i's direction by wrong_way[i]: the regime-known best
policies are unchanged (they move the right way), but a wrong guess costs more in one regime (unequal stakes).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

SIGNS = np.array([1.0, -1.0])
V_MAX = 10.0                      # forward speeds of trained cheetahs stay well inside +-10 m/s


@dataclass(frozen=True)
class CheetahSwitch:
    name: str = "C-Dir"
    stay: float = 0.995           # about 5 switches per 1000-step episode
    sigma: float = 1.0            # noise of the direction signal (m/s)
    horizon: int = 1000
    gamma: float = 0.99
    ctrl_cost: float = 0.1
    wrong_way: tuple = (1.0, 1.0)

    @property
    def T_arr(self) -> np.ndarray:
        s = self.stay
        return np.array([[s, 1 - s], [1 - s, s]])

    def info_equivalent(self):
        """The information structure in LQ form: y = g_z v + sigma eps with gains (+1, -1), the velocity as the action."""
        from ..envs import SwitchingLQ
        return SwitchingLQ(name=f"{self.name}-info", g=(1.0, -1.0), d=(0.0, 0.0), sigma=self.sigma,
                           T=tuple(map(tuple, self.T_arr)), a_max=V_MAX)

    def replace(self, **changes) -> "CheetahSwitch":
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def filter_update(cfg: CheetahSwitch, b: np.ndarray, v: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Posterior after the direction signal y given velocity v, then one regime transition."""
    ll = -0.5 * ((y[:, None] - SIGNS[None] * v[:, None]) / cfg.sigma) ** 2
    logq = np.log(np.clip(b, 1e-300, None)) + ll
    logq -= logq.max(1, keepdims=True)
    q = np.exp(logq)
    q /= q.sum(1, keepdims=True)
    return q @ cfg.T_arr


def fitted_update(tracker, b: np.ndarray, v: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The filter under a fitted signal model: y | regime i ~ N(g_i v + d_i, sigma_i^2), switching matrix T."""
    g, d, s, T = (np.asarray(tracker[k], dtype=float) for k in ("g", "d", "sigma", "T"))
    ll = -0.5 * ((y[:, None] - g[None] * v[:, None] - d[None]) / s) ** 2 - np.log(s) * np.ones_like(g)[None]
    logq = np.log(np.clip(b, 1e-300, None)) + ll
    logq -= logq.max(1, keepdims=True)
    q = np.exp(logq)
    q /= q.sum(1, keepdims=True)
    return q @ T


class CheetahBatch:
    """n parallel HalfCheetah-v5 environments with the hidden direction and the exact tracker."""

    def __init__(self, cfg: CheetahSwitch, n: int):
        import gymnasium as gym
        self.cfg, self.n = cfg, n
        self.envs = [gym.make("HalfCheetah-v5") for _ in range(n)]
        self.obs = np.zeros((n, 17))
        self.z = np.zeros(n, dtype=np.int64)
        self.b = np.full((n, 2), 0.5)
        self.tracker = None           # a fitted model (g, d, sigma, T) replaces the exact filter when set (E3)

    def reset(self, seeds, z0, b0=None):
        self.obs = np.stack([e.reset(seed=int(s))[0] for e, s in zip(self.envs, seeds)])
        self.z = np.asarray(z0, dtype=np.int64).copy()
        self.b = np.full((self.n, 2), 0.5) if b0 is None else np.asarray(b0, dtype=float).copy()
        return self.obs

    def step(self, a: np.ndarray, eps: np.ndarray, switch_u: np.ndarray | None, fixed: bool = False):
        """Apply torques a (n, 6). Returns (reward, velocity). The direction then switches unless `fixed`."""
        out = [e.step(ai) for e, ai in zip(self.envs, a)]
        self.obs = np.stack([o[0] for o in out])
        v = np.array([o[4]["x_velocity"] for o in out])
        progress = SIGNS[self.z] * v
        progress = np.where(progress >= 0, progress, np.asarray(self.cfg.wrong_way)[self.z] * progress)
        reward = progress - self.cfg.ctrl_cost * (a ** 2).sum(1)
        y = SIGNS[self.z] * v + self.cfg.sigma * eps
        self.b = filter_update(self.cfg, self.b, v, y) if self.tracker is None else fitted_update(self.tracker, self.b, v, y)
        if not fixed and switch_u is not None:
            self.z = np.where(switch_u < self.cfg.stay, self.z, 1 - self.z)
        return reward, v


@dataclass
class CheetahTape:
    """Paired scenarios: reset seeds, regime paths and signal noise."""
    reset_seeds: np.ndarray       # (N,)
    z: np.ndarray                 # (H, N)
    eps: np.ndarray               # (H, N)

    @property
    def n(self) -> int:
        return len(self.reset_seeds)


def make_cheetah_tape(cfg: CheetahSwitch, n: int, seed: int, regime: int | None = None) -> CheetahTape:
    rng = np.random.default_rng(seed)
    z = np.empty((cfg.horizon, n), dtype=np.int64)
    z[0] = rng.integers(0, 2, n) if regime is None else regime
    u = rng.random((cfg.horizon, n))
    for t in range(1, cfg.horizon):
        z[t] = z[t - 1] if regime is not None else np.where(u[t] < cfg.stay, z[t - 1], 1 - z[t - 1])
    return CheetahTape(reset_seeds=rng.integers(0, 2**31 - 1, n), z=z, eps=rng.normal(0, 1, (cfg.horizon, n)))


def cheetah_rollout(cfg: CheetahSwitch, tape: CheetahTape, policy, oracle: bool = False, batch: CheetahBatch | None = None,
                    tracker=None):
    """Undiscounted return per episode (the usual MuJoCo score). policy(obs, b) -> torques (n, 6), or
    policy(obs, b, z) with oracle=True. The belief starts at 50/50. `tracker`: a fitted signal model (g, d, sigma, T)
    used instead of the exact filter (E3)."""
    batch = batch or CheetahBatch(cfg, tape.n)
    batch.tracker = tracker
    obs = batch.reset(tape.reset_seeds, tape.z[0])
    ret = np.zeros(tape.n)
    for t in range(cfg.horizon):
        batch.z = tape.z[t].copy()
        a = policy(obs, batch.b, batch.z) if oracle else policy(obs, batch.b)
        a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        r, _ = batch.step(a, tape.eps[t], None, fixed=True)
        ret += r
        obs = batch.obs
    return ret
