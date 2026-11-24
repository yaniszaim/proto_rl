"""Three more HalfCheetah worlds with a hidden switching regime (plan S3). Two regimes switch as in X3 (stay 0.995 per
step), 1,000-step episodes, Gymnasium's HalfCheetah-v5.

  rev   actuator reversal: regime 1 applies -a. Reward: HalfCheetah-v5's (forward velocity - 0.1 ||a||^2) in both.
        The regime shows only in the dynamics. The two regimes' best policies are negatives of each other, so
        averaging them under a 50/50 belief applies zero torque, which reveals nothing: a mirror world at robot scale.
  fric  floor and body friction x 0.2 in regime 1 (slippery); same reward. Gaits differ, and every action informs.
  vel   a hidden target speed (regime 0: 1.5 m/s, regime 1: 4.0 m/s); reward -|v - v_z| - 0.05 ||a||^2 (the
        literature's Cheetah-Vel); the agent sees the task reward through a noisy signal y = -|v - v_z| + sigma eps.

Filters (each b is the prior of the current step's regime; update folds in the step, then one transition):
  ExactVelFilter  vel: the exact filter on y (the reward function is known in this world)
  DynFilter       rev, fric: a learned filter. Per regime, a ridge linear-Gaussian model of the next joint and root
                  velocities (obs[8:17]) given [observation, action, 1], fitted on labelled exploration; the regime's
                  likelihood is that of the observed response. SIW's information term uses the same models: for two
                  regimes, the information of the mixture along the Mahalanobis direction of the two predicted
                  responses (exact when the noise is shared).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

QV = slice(8, 17)                       # HalfCheetah-v5 observation: qpos[1:] (8), then qvel (9)


@dataclass(frozen=True)
class WorldCfg:
    kind: str = "rev"                   # rev | fric | vel
    stay: float = 0.995
    horizon: int = 1000
    gamma: float = 0.99
    friction: float = 0.2               # fric: regime 1 multiplies every geom's sliding friction by this
    targets: tuple = (1.5, 4.0)         # vel: target speeds of the two regimes (m/s)
    sigma: float = 1.0                  # vel: noise of the task-reward signal
    R: int = 2

    @property
    def T_arr(self) -> np.ndarray:
        s = self.stay
        return np.array([[s, 1 - s], [1 - s, s]])

    def replace(self, **changes) -> "WorldCfg":
        return dataclasses.replace(self, **changes)


class ExactVelFilter:
    def __init__(self, cfg: WorldCfg):
        self.cfg, self.tg = cfg, np.asarray(cfg.targets, float)

    def update(self, b, obs, a, obs2, v, y):
        ll = -0.5 * ((y[:, None] + np.abs(v[:, None] - self.tg[None])) / self.cfg.sigma) ** 2
        return _post(b, ll, self.cfg.T_arr)

    def means(self, v):                                 # signal means under each regime for velocities v (..., )
        return -np.abs(v[..., None] - self.tg)


class DynFilter:
    def __init__(self, W: np.ndarray, s2: np.ndarray, T: np.ndarray):
        self.W, self.s2, self.T = np.asarray(W, float), np.asarray(s2, float), np.asarray(T, float)   # (R, out, in), (R, out)

    @staticmethod
    def features(obs, a):
        return np.c_[obs, a, np.ones(len(obs))]

    def predict(self, obs, a):                          # (n, R, out)
        return np.einsum("roi,ni->nro", self.W, self.features(obs, a))

    def update(self, b, obs, a, obs2, v, y):
        err = obs2[:, QV][:, None] - self.predict(obs, a)
        ll = (-0.5 * err ** 2 / self.s2[None] - 0.5 * np.log(self.s2[None])).sum(-1)
        return _post(b, ll, self.T)

    @classmethod
    def fit(cls, X: list, Y: list, T: np.ndarray, ridge: float = 1e-3) -> "DynFilter":
        """X[r] (N, in) features and Y[r] (N, out) next velocities in regime r (labelled exploration)."""
        W, s2 = [], []
        for x, y in zip(X, Y):
            A = x.T @ x + ridge * len(x) * np.eye(x.shape[1])
            w = np.linalg.solve(A, x.T @ y).T                                   # (out, in)
            W.append(w)
            s2.append(np.maximum(((y - x @ w.T) ** 2).mean(0), 1e-6))
        return cls(np.stack(W), np.stack(s2), T)

    def to_dict(self) -> dict:
        return {"W": self.W.tolist(), "s2": self.s2.tolist(), "T": self.T.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "DynFilter":
        return cls(np.asarray(d["W"]), np.asarray(d["s2"]), np.asarray(d["T"]))


def _post(b, ll, T):
    logq = np.log(np.clip(b, 1e-300, None)) + ll
    logq -= logq.max(1, keepdims=True)
    q = np.exp(logq)
    q /= q.sum(1, keepdims=True)
    return q @ T


class WorldBatch:
    """n parallel worlds with the hidden regime and a filter (None: the belief stays uniform)."""

    def __init__(self, cfg: WorldCfg, n: int, filt=None):
        import gymnasium as gym
        self.cfg, self.n, self.filt = cfg, n, filt
        self.envs = [gym.make("HalfCheetah-v5") for _ in range(n)]
        self.obs = np.zeros((n, 17))
        self.z = np.zeros(n, dtype=np.int64)
        self.b = np.full((n, 2), 0.5)
        if cfg.kind == "fric":
            self.base_fric = [e.unwrapped.model.geom_friction.copy() for e in self.envs]

    def reset(self, seeds, z0, b0=None):
        self.obs = np.stack([e.reset(seed=int(s))[0] for e, s in zip(self.envs, seeds)])
        self.z = np.asarray(z0, dtype=np.int64).copy()
        self.b = np.full((self.n, 2), 0.5) if b0 is None else np.asarray(b0, dtype=float).copy()
        return self.obs

    def step(self, a: np.ndarray, eps: np.ndarray, switch_u, fixed: bool = False):
        """Torques a (n, 6). Returns (reward, velocity, signal y). The regime then switches unless fixed."""
        cfg = self.cfg
        a = np.asarray(a, dtype=float)
        if cfg.kind == "fric":
            for e, f0, z in zip(self.envs, self.base_fric, self.z):
                fr = f0.copy()
                fr[:, 0] *= cfg.friction if z == 1 else 1.0
                e.unwrapped.model.geom_friction[:] = fr
        applied = np.where((self.z == 1)[:, None], -a, a) if cfg.kind == "rev" else a
        out = [e.step(ai) for e, ai in zip(self.envs, applied)]
        obs2 = np.stack([o[0] for o in out])
        v = np.array([o[4]["x_velocity"] for o in out])
        if cfg.kind == "vel":
            task = -np.abs(v - np.asarray(cfg.targets)[self.z])
            reward, y = task - 0.05 * (a ** 2).sum(1), task + cfg.sigma * eps
        else:
            reward, y = v - 0.1 * (a ** 2).sum(1), np.zeros(self.n)
        if self.filt is not None:
            self.b = self.filt.update(self.b, self.obs, a, obs2, v, y)
        self.obs = obs2
        if not fixed and switch_u is not None:
            self.z = np.where(switch_u < cfg.stay, self.z, 1 - self.z)
        return reward, v, y


@dataclass
class WorldTape:
    reset_seeds: np.ndarray
    z: np.ndarray
    eps: np.ndarray

    @property
    def n(self) -> int:
        return len(self.reset_seeds)


def make_world_tape(cfg: WorldCfg, n: int, seed: int, regime: int | None = None) -> WorldTape:
    rng = np.random.default_rng(seed)
    z = np.empty((cfg.horizon, n), dtype=np.int64)
    z[0] = rng.integers(0, 2, n) if regime is None else regime
    u = rng.random((cfg.horizon, n))
    for t in range(1, cfg.horizon):
        z[t] = z[t - 1] if regime is not None else np.where(u[t] < cfg.stay, z[t - 1], 1 - z[t - 1])
    return WorldTape(reset_seeds=rng.integers(0, 2**31 - 1, n), z=z, eps=rng.normal(0, 1, (cfg.horizon, n)))


def world_rollout(cfg: WorldCfg, tape: WorldTape, policy, filt=None, oracle: bool = False) -> np.ndarray:
    """Undiscounted return per episode; policy(obs, b) or policy(obs, b, z) with oracle=True."""
    batch = WorldBatch(cfg, tape.n, filt)
    obs = batch.reset(tape.reset_seeds, tape.z[0])
    ret = np.zeros(tape.n)
    for t in range(cfg.horizon):
        batch.z = tape.z[t].copy()
        a = policy(obs, batch.b, batch.z) if oracle else policy(obs, batch.b)
        r, _, _ = batch.step(np.clip(np.asarray(a, float), -1, 1), tape.eps[t], None, fixed=True)
        ret += r
        obs = batch.obs
    return ret
