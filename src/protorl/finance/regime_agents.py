"""Regime-aware ProtoHedge: one ProtoHedge library per volatility regime, combined through the belief.

Each library is the existing `deephedging.agents_torch.ProtoHedgeAgent` (real prototype states, a learned
projection, bounded learned prototype trades) and sees the market features only. The last feature column
is the tracker's belief p = P(volatile). With b = (1 - p, p) the decision weights are
    stakes:  c_i proportional to b_i k_i  (k_i proportional to sigma_i^2; SIW reduces to this, Proposition P4)
    avg:     c = b
    map:     one-hot on the more likely regime (ties to the calm regime)
    oracle:  one-hot on the true regime (requires the true regime as the last column instead of the belief)
and the trade is sum_i c_i mu_i(x): every trade decomposes exactly into prototype contributions.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class RegimeProtoHedgeAgent(nn.Module):
    def __init__(self, libraries: list, rule: str, stakes, ):
        super().__init__()
        if rule not in {"stakes", "avg", "map", "oracle"}:
            raise ValueError(rule)
        self.libraries = nn.ModuleList(libraries)
        self.rule = rule
        self.register_buffer("stakes", torch.as_tensor(np.asarray(stakes, dtype=np.float32)))
        self.internally_bounded_actions = all(getattr(l, "internally_bounded_actions", False) for l in libraries)

    def decision_weights(self, p: torch.Tensor) -> torch.Tensor:
        b = torch.stack([1 - p, p], -1)
        if self.rule == "stakes":
            w = b * self.stakes
            return w / w.sum(-1, keepdim=True)
        if self.rule == "avg":
            return b
        return torch.nn.functional.one_hot((p > 0.5).long(), 2).to(p.dtype)      # map and oracle

    def forward(self, features, return_weights=False):
        market, p = features[..., :-1], features[..., -1]
        mus = torch.stack([lib(market) for lib in self.libraries], -1)           # (..., n_inst, R)
        c = self.decision_weights(p)                                              # (..., R)
        action = (mus * c.unsqueeze(-2)).sum(-1)
        if return_weights:
            return action, c
        return action

    @property
    def prototypes(self):                                                         # for the gym's optional regularisers
        return torch.cat([lib.prototypes for lib in self.libraries], 0)


class MultiRegimeProtoHedgeAgent(RegimeProtoHedgeAgent):
    """RegimeProtoHedgeAgent with R >= 2 regimes: the last R feature columns are the belief b = (b_1, ..., b_R).
    stakes: c_i proportional to b_i k_i (k_i = regime i's return variance); avg: c = b; map: one-hot on argmax b.
    For R = 2 with b = (1 - p, p) it is the two-regime agent."""

    def __init__(self, libraries: list, rule: str, stakes):
        super().__init__(libraries, rule, stakes)
        self.R = len(libraries)

    def decision_weights(self, b: torch.Tensor) -> torch.Tensor:
        if self.rule == "stakes":
            w = b * self.stakes
            return w / w.sum(-1, keepdim=True)
        if self.rule == "avg":
            return b / b.sum(-1, keepdim=True)
        return torch.nn.functional.one_hot(b.argmax(-1), self.R).to(b.dtype)

    def forward(self, features, return_weights=False):
        market, b = features[..., :-self.R], features[..., -self.R:]
        mus = torch.stack([lib(market) for lib in self.libraries], -1)           # (..., n_inst, R)
        c = self.decision_weights(b)                                              # (..., R)
        action = (mus * c.unsqueeze(-2)).sum(-1)
        if return_weights:
            return action, c
        return action
