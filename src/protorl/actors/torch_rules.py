"""Combination rules inside a learner (PyTorch), for training under hidden regimes (stage B).

The decision weights c are chosen without gradient (SIW's argmax is not differentiable); the
action a = sum_i c_i mu_i(s) is then differentiated through the libraries, so the policy gradient
reaches the case actions in proportion to how much each library is used.

SIW needs the information I(z; x' | b, a) for many candidate actions at every update. For a
two-regime world it depends only on (p, a), with p = b(0), so it is tabulated once per world on a
fine grid (MITable) and read by bilinear interpolation.

Stakes either come from the model (exact regime-known curvatures D_i) or are read from the
critic: k_i(s) = -[Q(s, e_i, m+h) - 2 Q(s, e_i, m) + Q(s, e_i, m-h)] / (2 h^2), a second difference
centred near mu_i(s) (moved inside the action bounds). For Q_i = -D_i (a - mu_i)^2 + const this
returns D_i for any h, and it works with piecewise-linear (ReLU) critics.
"""
from __future__ import annotations

import numpy as np
import torch

from .rules import mutual_information


class MITable:
    """I(z; x' | p, a) for a two-regime world on a (p, a) grid, with bilinear lookup."""

    def __init__(self, env, n_p: int = 201, n_a: int = 401, nodes: int = 32):
        if env.R != 2:
            raise NotImplementedError("MITable is implemented for two regimes")
        self.ps = np.linspace(0.0, 1.0, n_p)
        self.acts = np.linspace(-env.a_max, env.a_max, n_a)
        b = np.stack([self.ps, 1.0 - self.ps], axis=1)
        self.table = mutual_information(env, np.tile(self.acts, (n_p, 1)), b, nodes=nodes)   # (n_p, n_a)
        self.t_table = torch.as_tensor(self.table, dtype=torch.float32)
        self.a_max = float(env.a_max)

    def lookup(self, p: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """p: (N, 1) or broadcastable to a; a: (N, C). Returns (N, C)."""
        n_p, n_a = self.t_table.shape
        fp = p.clamp(0.0, 1.0) * (n_p - 1)
        fa = (a.clamp(-self.a_max, self.a_max) + self.a_max) / (2 * self.a_max) * (n_a - 1)
        ip = fp.floor().long().clamp(0, n_p - 2)          # clamp the integer index: float32 rounds at the edge
        ia = fa.floor().long().clamp(0, n_a - 2)
        tp, ta = fp - ip, fa - ia
        ip, ia = torch.broadcast_tensors(ip, ia)
        tp, ta = torch.broadcast_tensors(tp, ta)
        T = self.t_table
        return ((1 - tp) * (1 - ta) * T[ip, ia] + tp * (1 - ta) * T[ip + 1, ia]
                + (1 - tp) * ta * T[ip, ia + 1] + tp * ta * T[ip + 1, ia + 1])


@torch.no_grad()
def decision_weights(rule: str, mu: torch.Tensor, b: torch.Tensor, k: torch.Tensor | None = None,
                     mi: MITable | None = None, lam: float = 0.0, kappa: float | None = None,
                     n_grid: int = 65) -> torch.Tensor:
    """Decision weights c (N, 2) for rule in {avg, stakes, map, siw}; mu, b, k have shape (N, 2)."""
    if rule == "avg":
        return b.clone()
    if rule == "map":
        return torch.nn.functional.one_hot((b[:, 1] > b[:, 0]).long(), 2).to(b.dtype)   # ties -> regime 0
    bk = b * k
    c_stk = bk[:, :1] / bk.sum(1, keepdim=True)
    if rule == "stakes":
        return torch.cat([c_stk, 1 - c_stk], 1)
    if rule != "siw":
        raise ValueError(rule)
    N = len(mu)
    grid = torch.linspace(0.0, 1.0, n_grid, dtype=mu.dtype)
    c = torch.cat([grid.expand(N, n_grid), c_stk], 1)                                       # (N, C)
    a = c * mu[:, :1] + (1 - c) * mu[:, 1:]
    score = -(bk[:, :1] * (a - mu[:, :1]) ** 2 + bk[:, 1:] * (a - mu[:, 1:]) ** 2)
    lam_eff = kappa * bk.sum(1) * (mu[:, 0] - mu[:, 1]) ** 2 if kappa is not None else torch.full((N,), float(lam))
    score = score + lam_eff[:, None] * mi.lookup(b[:, :1], a)
    side = torch.where(b[:, :1] >= b[:, 1:], 1.0, -1.0)
    score = score + 1e-12 * (1.0 + score.abs().amax(1, keepdim=True)) * side * (c - 0.5)
    c0 = c.gather(1, score.argmax(1, keepdim=True))
    return torch.cat([c0, 1 - c0], 1)


@torch.no_grad()
def critic_stakes(q_fn, s: torch.Tensor, mu: torch.Tensor, a_max: float, h: float = 0.2,
                  floor: float = 1e-3) -> torch.Tensor:
    """Stakes k_i(s) read from the critic by a second difference at belief e_i, shape (N, R)."""
    N, R = mu.shape
    m = mu.clamp(-a_max + h, a_max - h)
    ks = []
    for i in range(R):
        e = torch.zeros(N, R, dtype=s.dtype)
        e[:, i] = 1.0
        q = [q_fn(s, e, m[:, i] + d) for d in (-h, 0.0, h)]
        ks.append(-(q[0] - 2 * q[1] + q[2]) / (2 * h * h))
    return torch.stack(ks, 1).clamp_min(floor)
