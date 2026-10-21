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
