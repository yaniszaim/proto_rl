"""Trainable actors (PyTorch) with the signature actor(s, c) -> bounded action.

TorchPrototypeActor mirrors protorl.actors.PrototypeLibrary: one library of K real cases per regime.
Case k of regime i sits at a real state p_ik and carries a learned bounded action
u_ik = a_max * tanh(theta_ik):
    w_ik(s) = softmax_k(-||s - p_ik||^2 / tau),   mu_i(s) = sum_k w_ik(s) u_ik,   a = sum_i c_i mu_i(s).
Only theta is trained; the case states stay fixed real states (k-means medoids, as in ProtoHedge).
`to_library()` exports the equivalent NumPy library, so the same reconstruction tests apply.

MLPActor is the plain neural-network baseline: it sees the same (s, c) and has no cases.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .prototypes import PrototypeLibrary


class TorchPrototypeActor(nn.Module):
    def __init__(self, states: np.ndarray, tau: float = 0.25, a_max: float = 1.0,
                 mean: np.ndarray | None = None, std: np.ndarray | None = None,
                 init_actions: np.ndarray | None = None):
        super().__init__()
        states = np.asarray(states, dtype=float)
        if states.ndim == 2:                                   # (R, K) scalar states -> (R, K, 1)
            states = states[..., None]
        dim = states.shape[-1]
        mean = np.zeros(dim) if mean is None else np.asarray(mean, dtype=float)
        std = np.ones(dim) if std is None else np.asarray(std, dtype=float)
        self.register_buffer("states", torch.as_tensor(states, dtype=torch.float32))   # raw units
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.tau, self.a_max = float(tau), float(a_max)
        init = np.zeros(states.shape[:2]) if init_actions is None else np.asarray(init_actions, dtype=float)
        init = np.clip(init / a_max, -0.995, 0.995)
        self.theta = nn.Parameter(torch.as_tensor(np.arctanh(init), dtype=torch.float32))

    @property
    def actions(self) -> torch.Tensor:
        """Learned case actions u_ik, shape (R, K)."""
        return self.a_max * torch.tanh(self.theta)

    def weights(self, s: torch.Tensor) -> torch.Tensor:
        """Similarity weights w_ik(s), shape (N, R, K); s has shape (N, dim) in raw units."""
        zs = (s - self.mean) / self.std
        zp = (self.states - self.mean) / self.std
        d2 = ((zs[:, None, None, :] - zp[None]) ** 2).sum(-1)
        return torch.softmax(-d2 / self.tau, dim=-1)

    def recommendations(self, s: torch.Tensor) -> torch.Tensor:
        """mu_i(s) for every regime, shape (N, R)."""
        return (self.weights(s) * self.actions[None]).sum(-1)

    def forward(self, s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return (c * self.recommendations(s)).sum(-1)

    def refresh_inputs(self, s: np.ndarray, obs: np.ndarray):
        """States and regime labels the cases are re-drawn from (labels: the tracker's most likely regime)."""
        return s, obs.argmax(1)

    def to_library(self) -> PrototypeLibrary:
        return PrototypeLibrary(self.states.cpu().numpy().astype(float),
                                self.actions.detach().cpu().numpy().astype(float), tau=self.tau,
                                mean=self.mean.cpu().numpy().astype(float),
                                std=self.std.cpu().numpy().astype(float), a_max=self.a_max)


class MLPActor(nn.Module):
    """Baseline actor: a_max * tanh(MLP([standardized s, c]))."""

    def __init__(self, dim: int, R: int, hidden: int = 128, a_max: float = 1.0,
                 mean: np.ndarray | None = None, std: np.ndarray | None = None):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(np.zeros(dim) if mean is None else mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.ones(dim) if std is None else std, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(dim + R, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        self.a_max = float(a_max)

    def forward(self, s: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        z = torch.cat([(s - self.mean) / self.std, c], dim=-1)
        return self.a_max * torch.tanh(self.net(z)).squeeze(-1)


class SingleLibraryActor(nn.Module):
    """ProtoSAC-style baseline: one library of cases located in (state, belief) space.

    Case k sits at a real visited pair (x_k, p_k), with p the belief in regime 0, and carries a learned bounded
    action; the action is the similarity-weighted sum of case actions. Unlike per-regime libraries combined by a
    rule, the belief is just another coordinate of the cases. Exact attribution to cases is kept.
    """

    def __init__(self, states_xp: np.ndarray, tau: float = 0.25, a_max: float = 1.0,
                 mean: np.ndarray | None = None, std: np.ndarray | None = None, init_actions: np.ndarray | None = None):
        super().__init__()
        states_xp = np.asarray(states_xp, dtype=float).reshape(1, -1, 2)
        self.lib = TorchPrototypeActor(states_xp, tau=tau, a_max=a_max, mean=mean, std=std,
                                       init_actions=None if init_actions is None else np.asarray(init_actions).reshape(1, -1))
        self.a_max = float(a_max)

    @property
    def states(self):
        return self.lib.states

    @property
    def theta(self):
        return self.lib.theta

    def recommendations(self, s_xp: torch.Tensor) -> torch.Tensor:
        return self.lib.recommendations(s_xp)

    def forward(self, s: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        xp = torch.cat([s, obs[:, :1]], dim=-1)
        return self.lib(xp, torch.ones(len(s), 1, dtype=s.dtype, device=s.device))

    def refresh_inputs(self, s: np.ndarray, obs: np.ndarray):
        return np.c_[s, obs[:, 0]], np.zeros(len(s), dtype=int)


class GatedPrototypeActor(nn.Module):
    """Neural-gate baseline: the per-regime libraries of SIW, but the decision weights come from a learned gate,
    c = softmax(g([x, b])), trained end to end with the libraries. Exact attribution to cases is kept; the
    weights are not interpretable as SIW's are."""

    def __init__(self, libraries: TorchPrototypeActor, R: int, hidden: int = 64,
                 mean: np.ndarray | None = None, std: np.ndarray | None = None):
        super().__init__()
        self.libs = libraries
        dim = libraries.states.shape[-1]
        self.register_buffer("mean", torch.as_tensor(np.zeros(dim) if mean is None else mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.ones(dim) if std is None else std, dtype=torch.float32))
        self.gate = nn.Sequential(nn.Linear(dim + R, hidden), nn.ReLU(), nn.Linear(hidden, R))
        self.a_max = libraries.a_max

    @property
    def states(self):
        return self.libs.states

    @property
    def theta(self):
        return self.libs.theta

    def weights(self, s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.gate(torch.cat([(s - self.mean) / self.std, b], -1)), -1)

    def recommendations(self, s: torch.Tensor) -> torch.Tensor:
        return self.libs.recommendations(s)

    def forward(self, s: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (self.weights(s, b) * self.libs.recommendations(s)).sum(-1)

    def refresh_inputs(self, s: np.ndarray, obs: np.ndarray):
        return s, obs.argmax(1)


def _refresh_inputs_default(s: np.ndarray, obs: np.ndarray):
    return s, obs.argmax(1)
