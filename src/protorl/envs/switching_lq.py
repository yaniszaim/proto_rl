"""Scalar two-regime Markov jump linear system with quadratic cost (the benchmark "cells").

    x_{t+1} = A x_t + g[z_t] a_t + d[z_t] + sigma[z_t] * eps_t,      eps_t ~ N(0, 1)
    cost_t  = h[z_t] * x_{t+1}^2 + rho * a_t^2                  (reward_t = -cost_t)
    a_t in [-a_max, a_max],   z_t ~ Markov chain with transition matrix T

Conventions (see EXPERIMENT_PLAN / PHASE1_GUIDE):
  * The regime is observed only through the state transitions. Per-step costs are a
    training signal, not an observation; otherwise an unequal cost weight h would reveal
    the regime exactly.
  * A regime's *stakes* are its myopic action curvature k_i = h_i g_i^2 + rho: how fast the
    one-step cost grows when the action misses the regime's best action.
  * Identification is *action-dependent* when regimes differ in gain g (the likelihood ratio
    depends on the action) and *exogenous* when they differ only in drift d.
  * The noise level sigma is common (a float) or per regime (a tuple). Regimes that differ only in
    sigma need the same action (certainty equivalence): stage C2's nuisance regimes.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SwitchingLQ:
    name: str
    g: tuple = (0.35, -0.35)
    d: tuple = (0.0, 0.0)
    h: tuple = (1.0, 1.0)
    sigma: float | tuple = 0.15
    A: float = 0.92
    rho: float = 0.05
    T: tuple = ((0.98, 0.02), (0.02, 0.98))
    horizon: int = 200
    gamma: float = 0.99
    a_max: float = 1.0
    x0_low: float = -1.0
    x0_high: float = 1.0
    description: str = ""

    # ----- array views -------------------------------------------------------------------
    @property
    def R(self) -> int:
        return len(self.g)

    @property
    def g_arr(self) -> np.ndarray:
        return np.asarray(self.g, dtype=float)

    @property
    def d_arr(self) -> np.ndarray:
        return np.asarray(self.d, dtype=float)

    @property
    def h_arr(self) -> np.ndarray:
        return np.asarray(self.h, dtype=float)

    @property
    def sigma_arr(self) -> np.ndarray:
        """Noise level of each regime, shape (R,)."""
        s = np.asarray(self.sigma, dtype=float)
        return np.full(self.R, float(s)) if s.ndim == 0 else s

    @property
    def T_arr(self) -> np.ndarray:
        return np.asarray(self.T, dtype=float)

    @property
    def stakes(self) -> np.ndarray:
        """Myopic action curvature k_i = h_i g_i^2 + rho."""
        return self.h_arr * self.g_arr ** 2 + self.rho

    @property
    def identification(self) -> str:
        return "action-dependent" if not np.allclose(self.g_arr, self.g_arr[0]) else "exogenous"

    def initial_belief(self) -> np.ndarray:
        """Stationary distribution of T (uniform for symmetric T); also the law of z_0."""
        T = self.T_arr
        w, v = np.linalg.eig(T.T)
        pi = np.real(v[:, np.argmin(np.abs(w - 1.0))])
        pi = np.abs(pi) / np.abs(pi).sum()
        return pi

    # ----- dynamics -------------------------------------------------------------------------
    def clip(self, a: np.ndarray) -> np.ndarray:
        return np.clip(a, -self.a_max, self.a_max)

    def mean_next(self, x: np.ndarray, a: np.ndarray, z: np.ndarray) -> np.ndarray:
        return self.A * x + self.g_arr[z] * a + self.d_arr[z]

    def step(self, x: np.ndarray, a: np.ndarray, z: np.ndarray, eps: np.ndarray):
        """One transition for a batch. Returns (x_next, cost). `a` must already be feasible."""
        x_next = self.mean_next(x, a, z) + self.sigma_arr[z] * eps
        cost = self.h_arr[z] * x_next ** 2 + self.rho * a ** 2
        return x_next, cost

    def log_likelihoods(self, x: np.ndarray, a: np.ndarray, x_next: np.ndarray) -> np.ndarray:
        """log N(x_next; A x + g_i a + d_i, sigma_i^2) for every regime i. Shape (N, R)."""
        mu = self.A * x[:, None] + self.g_arr[None, :] * a[:, None] + self.d_arr[None, :]
        s = self.sigma_arr[None, :]
        return -0.5 * ((x_next[:, None] - mu) / s) ** 2 - np.log(s * np.sqrt(2 * np.pi))

    # ----- bookkeeping ----------------------------------------------------------------------
    def replace(self, **changes) -> "SwitchingLQ":
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        out["T"] = [list(r) for r in self.T]
        for k in ("g", "d", "h"):
            out[k] = list(out[k])
        if isinstance(out["sigma"], (tuple, list)):
            out["sigma"] = list(out["sigma"])
        return out

    @classmethod
    def from_dict(cls, cfg: dict) -> "SwitchingLQ":
        cfg = dict(cfg)
        for k in ("g", "d", "h"):
            if k in cfg:
                cfg[k] = tuple(float(v) for v in cfg[k])
        if isinstance(cfg.get("sigma"), (tuple, list)):
            cfg["sigma"] = tuple(float(v) for v in cfg["sigma"])
        if "T" in cfg:
            cfg["T"] = tuple(tuple(float(v) for v in row) for row in cfg["T"])
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in cfg.items() if k in known})


def stakes_weight(target_ratio: float, g0: float, g1: float, h0: float = 1.0, rho: float = 0.05) -> float:
    """Cost weight h1 that makes k1 = target_ratio * k0, where k_i = h_i g_i^2 + rho."""
    k0 = h0 * g0 ** 2 + rho
    return (target_ratio * k0 - rho) / g1 ** 2


def load_cells(path: str | Path) -> dict[str, SwitchingLQ]:
    """Load a YAML file of cells. Each cell may give `stakes_ratio` instead of h (h0 = 1)."""
    import yaml

    raw = yaml.safe_load(Path(path).read_text())
    defaults = raw.get("defaults", {})
    cells = {}
    for name, spec in raw["cells"].items():
        cfg = {**defaults, **spec, "name": name}
        if "stakes_ratio" in cfg and "h" not in spec:
            g0, g1 = cfg["g"]
            cfg["h"] = (1.0, stakes_weight(float(cfg["stakes_ratio"]), g0, g1, rho=cfg.get("rho", 0.05)))
        cells[name] = SwitchingLQ.from_dict(cfg)
    return cells
