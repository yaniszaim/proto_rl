"""Pendulum with a hidden, switching actuator (stage X1): a nonlinear benchmark where acting reveals the regime.

Gymnasium's Pendulum-v1 dynamics (g = 10, m = l = 1, dt = 0.05, torque in [-2, 2], cost
angle^2 + 0.1 thetadot^2 + 0.001 u^2, 200 steps), with two changes:
  * the applied torque is gain[z] * u, where the hidden regime z follows a Markov chain (stay probability `stay`);
    gains (1, -1) make a mirror world (the actuator's polarity flips), gains (1, -0.5) an unequal one;
  * Gaussian process noise sigma on the angular velocity, and no speed clip, so the regime tracker is an exact filter:
        thetadot' = thetadot + (15 sin(theta) + 3 gain[z] u) dt + sigma * eps,   theta' = theta + thetadot' dt.
The torque's effect on thetadot' is linear with regime gain g_z = 3 dt gain[z], so SIW's information term is that of an
LQ world with gains g_z, zero drift and noise sigma: `lq_equivalent()` returns it.
`sigma_obs` adds measurement noise to the tracker's reading of thetadot' (not to the dynamics): it slows
identification without changing the control problem (X1b).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

G, M, L, DT, A_MAX = 10.0, 1.0, 1.0, 0.05, 2.0


def angle_normalize(x: np.ndarray) -> np.ndarray:
    return ((x + np.pi) % (2 * np.pi)) - np.pi


@dataclass(frozen=True)
class PendulumSwitch:
    name: str
    gains: tuple = (1.0, -1.0)
    stay: float = 0.98
    sigma: float = 0.2
    horizon: int = 200
    gamma: float = 0.99
    sigma_obs: float = 0.0

    @property
    def sigma_track(self) -> float:
        """Noise of the tracker's reading of the next angular velocity: process plus measurement noise."""
        return float(np.hypot(self.sigma, self.sigma_obs))

    @property
    def R(self) -> int:
        return len(self.gains)

    @property
    def T_arr(self) -> np.ndarray:
        s = self.stay
        return np.array([[s, 1 - s], [1 - s, s]])

    @property
    def g_eff(self) -> np.ndarray:
        """The torque's effect on the next angular velocity, per unit torque, by regime."""
        return 3.0 / (M * L ** 2) * DT * np.asarray(self.gains, dtype=float)

    def lq_equivalent(self):
        """An LQ world with the same information structure (gains g_eff, zero drift, noise sigma, bound 2)."""
        from ..envs import SwitchingLQ
        return SwitchingLQ(name=f"{self.name}-info", g=tuple(self.g_eff), d=(0.0, 0.0), sigma=self.sigma_track,
                           T=tuple(map(tuple, self.T_arr)), a_max=A_MAX, horizon=self.horizon, gamma=self.gamma)

    def replace(self, **changes) -> "PendulumSwitch":
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    # ------------------------------------------------------------------ dynamics
    def mean_thdot(self, th: np.ndarray, thdot: np.ndarray, u: np.ndarray, z: np.ndarray) -> np.ndarray:
        return thdot + (3 * G / (2 * L) * np.sin(th) + 3.0 / (M * L ** 2) * np.asarray(self.gains)[z] * u) * DT

    def step(self, th, thdot, u, z, eps):
        """One transition for a batch; u must be feasible. Returns (th', thdot', cost)."""
        cost = angle_normalize(th) ** 2 + 0.1 * thdot ** 2 + 0.001 * u ** 2
        nthdot = self.mean_thdot(th, thdot, u, z) + self.sigma * eps
        return th + nthdot * DT, nthdot, cost

    def log_likelihoods(self, th, thdot, u, nthdot) -> np.ndarray:
        """log N(reading; mean under regime i, sigma_track^2) for every regime, shape (N, R)."""
        mu = np.stack([self.mean_thdot(th, thdot, u, np.full(len(th), i)) for i in range(self.R)], 1)
        s = self.sigma_track
        return -0.5 * ((nthdot[:, None] - mu) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))

    @staticmethod
    def observe(th, thdot) -> np.ndarray:
        return np.stack([np.cos(th), np.sin(th), thdot], 1)


@dataclass
class PendulumTape:
    th0: np.ndarray
    thdot0: np.ndarray
    z: np.ndarray        # (H, N)
    eps: np.ndarray      # (H, N)
    eta: np.ndarray | None = None    # (H, N) measurement noise of the tracker's reading (sigma_obs > 0)

    @property
    def n(self) -> int:
        return len(self.th0)


def make_pendulum_tape(env: PendulumSwitch, n: int, seed: int, regime: int | None = None) -> PendulumTape:
    """Paired scenarios; `regime` fixes the regime for the whole episode (regime-known training and checks)."""
    rng = np.random.default_rng(seed)
    th0, thdot0 = rng.uniform(-np.pi, np.pi, n), rng.uniform(-1.0, 1.0, n)
    z = np.empty((env.horizon, n), dtype=np.int64)
    z[0] = rng.integers(0, env.R, n) if regime is None else regime
    u = rng.random((env.horizon, n))
    for t in range(1, env.horizon):
        z[t] = z[t - 1] if regime is not None else np.where(u[t] < env.stay, z[t - 1], 1 - z[t - 1])
    eps = rng.normal(0.0, 1.0, (env.horizon, n))
    eta = np.random.default_rng(seed + 7_919).normal(0.0, 1.0, (env.horizon, n))     # separate stream: tapes unchanged
    return PendulumTape(th0=th0, thdot0=thdot0, z=z, eps=eps, eta=eta)


def pendulum_filter_update(env: PendulumSwitch, b, th, thdot, u, nthdot) -> np.ndarray:
    """Posterior after the observed angular velocity, then one regime transition."""
    ll = env.log_likelihoods(th, thdot, u, nthdot)
    logq = np.log(np.clip(b, 1e-300, None)) + ll
    logq -= logq.max(1, keepdims=True)
    q = np.exp(logq)
    q /= q.sum(1, keepdims=True)
    return q @ env.T_arr


def pendulum_rollout(env: PendulumSwitch, tape: PendulumTape, policy, oracle: bool = False) -> np.ndarray:
    """Discounted cost per episode. policy(obs, b) -> torque (or policy(obs, b, z) with oracle=True); the belief is
    the exact filter's (uniform start)."""
    th, thdot = tape.th0.copy(), tape.thdot0.copy()
    b = np.full((tape.n, env.R), 1.0 / env.R)
    cost, disc = np.zeros(tape.n), 1.0
    for t in range(env.horizon):
        obs = env.observe(th, thdot)
        u = policy(obs, b, tape.z[t]) if oracle else policy(obs, b)
        u = np.clip(np.asarray(u, dtype=float), -A_MAX, A_MAX)
        nth, nthdot, c = env.step(th, thdot, u, tape.z[t], tape.eps[t])
        cost += disc * c
        disc *= env.gamma
        reading = nthdot + (env.sigma_obs * tape.eta[t] if env.sigma_obs > 0 else 0.0)
        b = pendulum_filter_update(env, b, th, thdot, u, reading)
        th, thdot = nth, nthdot
    return cost
