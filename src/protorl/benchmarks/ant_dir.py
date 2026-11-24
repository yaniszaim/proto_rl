"""Ant with a hidden, switching goal direction (plan A2): a second robot, with R = 2 or 4 regimes.

Gymnasium's Ant-v5 without contact forces in the observation (27 dimensions), 8 torques in [-1, 1], 1000-step episodes,
and no termination when the ant flips (it then loses the survival reward). The reward keeps Ant-v5's survival, control
and contact terms and replaces its forward term by the progress along a hidden goal direction:
    r_t = w(progress_t) + survive_t - ctrl_t - contact_t,     progress_t = u_{z_t} . v_t,
where v_t is the ant's horizontal velocity and u_z the unit vector of direction z: +x, -x (R = 2) and also +y, -y
(R = 4). The direction switches by a Markov chain that stays with probability `stay` and otherwise moves to one of the
other directions uniformly. As in the HalfCheetah benchmark, `wrong_way[z]` multiplies negative progress in regime z
(unequal stakes), and the agent sees the observation and a noisy direction signal y_t = u_{z_t} . v_t + sigma eps_t.
Moving along x separates +x from -x and both from the y directions, but says nothing about +y against -y: which
regimes an action can tell apart depends on the action, the situation SIW's information term is built for.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

DIRS = {2: np.array([[1.0, 0.0], [-1.0, 0.0]]), 4: np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])}
OBS_DIM, ACT_DIM = 27, 8


@dataclass(frozen=True)
class AntDir:
    name: str = "Ant-Dir"
    R: int = 4
    stay: float = 0.995
    sigma: float = 1.0
    horizon: int = 1000
    gamma: float = 0.99
    wrong_way: tuple = (1.0, 1.0, 1.0, 1.0)

    @property
    def dirs(self) -> np.ndarray:
        return DIRS[self.R]

    @property
    def T_arr(self) -> np.ndarray:
        R, s = self.R, self.stay
        T = np.full((R, R), (1 - s) / (R - 1))
        np.fill_diagonal(T, s)
        return T

    def replace(self, **changes) -> "AntDir":
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def signal_means(cfg: AntDir, v: np.ndarray) -> np.ndarray:
    """Mean of the direction signal under each regime, (n, R), for horizontal velocities v (n, 2)."""
    return v @ cfg.dirs.T


def filter_update(cfg: AntDir, b: np.ndarray, v: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Posterior after the signal y given the velocity v, then one regime transition."""
    ll = -0.5 * ((y[:, None] - signal_means(cfg, v)) / cfg.sigma) ** 2
    logq = np.log(np.clip(b, 1e-300, None)) + ll
    logq -= logq.max(1, keepdims=True)
    q = np.exp(logq)
    q /= q.sum(1, keepdims=True)
    return q @ cfg.T_arr


def fitted_update(tracker, b: np.ndarray, v: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The filter under a fitted signal model (plan S1): y | regime i ~ N(w_i . v + d_i, sigma^2), switching matrix T
    (filters/switching_linear.SwitchingLinear.as_tracker)."""
    W, d, T = (np.asarray(tracker[k], dtype=float) for k in ("W", "d", "T"))
    ll = -0.5 * ((y[:, None] - v @ W.T - d[None]) / float(tracker["sigma"])) ** 2
    logq = np.log(np.clip(b, 1e-300, None)) + ll
    logq -= logq.max(1, keepdims=True)
    q = np.exp(logq)
    q /= q.sum(1, keepdims=True)
    return q @ T


def make_env():
    import gymnasium as gym
    return gym.make("Ant-v5", terminate_when_unhealthy=False, include_cfrc_ext_in_observation=False)


class AntBatch:
    """n parallel Ant-v5 environments with the hidden direction and the exact tracker."""

    def __init__(self, cfg: AntDir, n: int):
        self.cfg, self.n = cfg, n
        self.envs = [make_env() for _ in range(n)]
        self.obs = np.zeros((n, OBS_DIM))
        self.z = np.zeros(n, dtype=np.int64)
        self.b = np.full((n, cfg.R), 1.0 / cfg.R)
        self.tracker = None           # a fitted model (W, d, sigma, T) replaces the exact filter when set (S1)

    def reset(self, seeds, z0, b0=None):
        self.obs = np.stack([e.reset(seed=int(s))[0] for e, s in zip(self.envs, seeds)])
        self.z = np.asarray(z0, dtype=np.int64).copy()
        self.b = np.full((self.n, self.cfg.R), 1.0 / self.cfg.R) if b0 is None else np.asarray(b0, dtype=float).copy()
        return self.obs

    def step(self, a: np.ndarray, eps: np.ndarray, switch_u: np.ndarray | None, fixed: bool = False,
             jump_u: np.ndarray | None = None):
        """Apply torques a (n, 8). Returns (reward, velocity (n, 2), signal y). The direction then switches unless
        `fixed`; `switch_u` decides whether it switches and `jump_u` which other direction it takes."""
        out = [e.step(ai) for e, ai in zip(self.envs, a)]
        self.obs = np.stack([o[0] for o in out])
        v = np.array([[o[4]["x_velocity"], o[4]["y_velocity"]] for o in out])
        rest = np.array([o[4]["reward_survive"] + o[4]["reward_ctrl"] + o[4]["reward_contact"] for o in out])
        progress = (v * self.cfg.dirs[self.z]).sum(1)
        progress = np.where(progress >= 0, progress, np.asarray(self.cfg.wrong_way)[self.z] * progress)
        reward = progress + rest
        y = (v * self.cfg.dirs[self.z]).sum(1) + self.cfg.sigma * eps
        self.b = filter_update(self.cfg, self.b, v, y) if self.tracker is None else fitted_update(self.tracker, self.b, v, y)
        if not fixed and switch_u is not None:
            self.z = switch(self.cfg, self.z, switch_u, jump_u)
        return reward, v, y


def switch(cfg: AntDir, z: np.ndarray, u: np.ndarray, jump_u: np.ndarray | None) -> np.ndarray:
    """Stay with probability cfg.stay; otherwise move to one of the other R - 1 directions uniformly."""
    if cfg.R == 2:
        return np.where(u < cfg.stay, z, 1 - z)
    jump_u = np.zeros_like(u) if jump_u is None else jump_u
    other = (z + 1 + np.minimum((jump_u * (cfg.R - 1)).astype(np.int64), cfg.R - 2)) % cfg.R
    return np.where(u < cfg.stay, z, other)


@dataclass
class AntTape:
    """Paired scenarios: reset seeds, regime paths and signal noise."""
    reset_seeds: np.ndarray       # (N,)
    z: np.ndarray                 # (H, N)
    eps: np.ndarray               # (H, N)

    @property
    def n(self) -> int:
        return len(self.reset_seeds)


def make_ant_tape(cfg: AntDir, n: int, seed: int, regime: int | None = None) -> AntTape:
    rng = np.random.default_rng(seed)
    z = np.empty((cfg.horizon, n), dtype=np.int64)
    z[0] = rng.integers(0, cfg.R, n) if regime is None else regime
    u, ju = rng.random((cfg.horizon, n)), rng.random((cfg.horizon, n))
    for t in range(1, cfg.horizon):
        z[t] = z[t - 1] if regime is not None else switch(cfg, z[t - 1], u[t], ju[t])
    return AntTape(reset_seeds=rng.integers(0, 2**31 - 1, n), z=z, eps=rng.normal(0, 1, (cfg.horizon, n)))


def ant_rollout(cfg: AntDir, tape: AntTape, policy, oracle: bool = False, batch: AntBatch | None = None,
                tracker=None):
    """Undiscounted return per episode. policy(obs, b) -> torques (n, 8), or policy(obs, b, z) with oracle=True. The
    belief starts uniform. `tracker`: a fitted signal model used instead of the exact filter (S1)."""
    batch = batch or AntBatch(cfg, tape.n)
    batch.tracker = tracker
    obs = batch.reset(tape.reset_seeds, tape.z[0])
    ret = np.zeros(tape.n)
    for t in range(cfg.horizon):
        batch.z = tape.z[t].copy()
        a = policy(obs, batch.b, batch.z) if oracle else policy(obs, batch.b)
        a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        r, _, _ = batch.step(a, tape.eps[t], None, fixed=True)
        ret += r
        obs = batch.obs
    return ret
