"""Per-regime case libraries learned without regime labels (plan M3): routing by the tracker's belief.

R case libraries (ProjectedCasePolicy, each on the observation alone) are trained together in the switching world,
with the regime hidden. At every step the transition is routed to the library of the regime the tracker currently
believes most likely (MAP routing): that library acts, and the TD3 actor gradient reaches only it. The critic sees the
observation and the belief. No regime label is used; the belief can come from the exact filter (known observation
model) or from a fitted switching model. Because the libraries learn in the switching world, they also experience
reversals (plan M4). At test time the libraries are combined by any rule (SIW, MAP, averaging).

Input layout: x = [observation (n_obs), belief of regimes 0..R-2]; the last regime's belief is one minus the rest.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .td3_vec import ProjectedCasePolicy


class RoutedLibraries(nn.Module):
    def __init__(self, libs: list, n_obs: int):
        super().__init__()
        self.libs = nn.ModuleList(libs)
        self.n_obs, self.R = n_obs, len(libs)

    def beliefs(self, x):
        head = x[:, self.n_obs:self.n_obs + self.R - 1]
        return torch.cat([head, 1.0 - head.sum(1, keepdim=True)], 1)

    def forward(self, x):
        o = x[:, :self.n_obs]
        w = nn.functional.one_hot(self.beliefs(x).argmax(1), self.R).to(x.dtype)       # MAP routing, no gradient
        return torch.stack([lib(o) for lib in self.libs], 1).mul(w[..., None]).sum(1)

    def refresh_cases(self, recent: np.ndarray, seed: int, extract_medoids) -> "RoutedLibraries":
        """Recipe R1 per library: new cases from the recently visited observations routed to it (all of them if a
        library was rarely routed), keeping each library's current actions at its new cases."""
        o = recent[:, :self.n_obs]
        head = recent[:, self.n_obs:self.n_obs + self.R - 1]
        route = np.argmax(np.c_[head, 1.0 - head.sum(1)], 1)
        new = []
        for i, lib in enumerate(self.libs):
            pool = o[route == i]
            K = len(lib.cases)
            if len(pool) < 20 * K:
                pool = o
            z = (pool - pool.mean(0)) / (pool.std(0) + 1e-8)
            new.append(lib.rebuilt(pool[extract_medoids(z, K, seed=seed + i)]))
        return RoutedLibraries(new, self.n_obs)


def make_routed(O: np.ndarray, n_obs: int, R: int, K: int, seed: int, extract_medoids, **lib_kw) -> RoutedLibraries:
    """Initial libraries from warm-up observations: K medoid cases each (from the observations routed to it by the
    belief, or from all of them while the belief has not yet favoured that regime)."""
    o = O[:, :n_obs]
    head = O[:, n_obs:n_obs + R - 1]
    route = np.argmax(np.c_[head, 1.0 - head.sum(1)], 1)
    m, s = o.mean(0), o.std(0) + 1e-6
    libs = []
    for i in range(R):
        pool = o[route == i]
        if len(pool) < 20 * K:
            pool = o
        libs.append(ProjectedCasePolicy(pool[extract_medoids((pool - m) / s, K, seed=seed + i)], 1.0, mean=m, std=s, **lib_kw))
    return RoutedLibraries(libs, n_obs)
