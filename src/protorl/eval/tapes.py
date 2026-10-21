"""Scenario tapes: pre-generated randomness shared by every method in a comparison.

A tape fixes, for each evaluation episode, the initial state, the whole regime path and the
noise sequence. Because the regime path does not depend on actions, every method faces the
same market/physics: differences in cost come from decisions alone (paired comparisons).

Seed namespaces (never mix them):
    0 – 9 999            development
    10 000 – 19 999      evaluation tapes for development comparisons
    1 000 000+           confirmation (touched only at the end, see the experiment plan)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ScenarioTape:
    x0: np.ndarray      # (N,)
    z: np.ndarray       # (H, N) regime z_t used for the transition at step t
    eps: np.ndarray     # (H, N) standard normal noise
    seed: int

    @property
    def n(self) -> int:
        return self.x0.shape[0]

    @property
    def horizon(self) -> int:
        return self.z.shape[0]


def make_tape(env, n_episodes: int, seed: int) -> ScenarioTape:
    rng = np.random.default_rng(seed)
    H, R = env.horizon, env.R
    x0 = rng.uniform(env.x0_low, env.x0_high, n_episodes)
    z = np.empty((H, n_episodes), dtype=np.int64)
    pi0 = env.initial_belief()
    z[0] = rng.choice(R, size=n_episodes, p=pi0)
    cum = np.cumsum(env.T_arr, axis=1)
    u = rng.random((H, n_episodes))
    for t in range(1, H):
        z[t] = (u[t][:, None] > cum[z[t - 1]]).sum(axis=1)
    z = np.minimum(z, R - 1)
    eps = rng.standard_normal((H, n_episodes))
    return ScenarioTape(x0=x0, z=z, eps=eps, seed=seed)
