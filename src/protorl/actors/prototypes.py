"""Prototype libraries: one library of real reference cases per regime (ProtoHedge structure).

Library i holds K real (standardized) training states p_ik with attached actions u_ik:
    w_ik(s) = softmax_k( -||s - p_ik||^2 / tau ),     mu_i(s) = sum_k w_ik(s) u_ik.
Given decision weights c (from a combination rule), the action and its exact decomposition are
    a = sum_i c_i mu_i(s) = sum_{i,k} c_i w_ik(s) u_ik.
With one regime (R = 1) this is exactly ProtoHedge's actor.

This NumPy version is used for analysis and tests; the trainable PyTorch actor (experiment I4)
mirrors it and must pass the same reconstruction tests.
"""
from __future__ import annotations

import numpy as np


class PrototypeLibrary:
    def __init__(self, states: np.ndarray, actions: np.ndarray, tau: float = 0.25,
                 mean: np.ndarray | None = None, std: np.ndarray | None = None, a_max: float = 1.0):
        states = np.asarray(states, dtype=float)
        if states.ndim == 2:                     # (R, K) scalar states -> (R, K, 1)
            states = states[..., None]
        self.states = states                     # (R, K, dim), raw units
        self.actions = np.clip(np.asarray(actions, dtype=float), -a_max, a_max)  # (R, K)
        self.tau = float(tau)
        dim = states.shape[-1]
        self.mean = np.zeros(dim) if mean is None else np.asarray(mean, dtype=float)
        self.std = np.ones(dim) if std is None else np.asarray(std, dtype=float)
        self.a_max = a_max

    @property
    def R(self) -> int:
        return self.states.shape[0]

    @property
    def K(self) -> int:
        return self.states.shape[1]

    def _z(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)
        if s.ndim == 1:
            s = s[:, None]
        return (s - self.mean) / self.std

    def weights(self, s: np.ndarray) -> np.ndarray:
        """Similarity weights w_ik(s). Shape (N, R, K); each library's weights sum to one."""
        zs = self._z(s)                                          # (N, dim)
        zp = (self.states - self.mean) / self.std                # (R, K, dim)
        d2 = ((zs[:, None, None, :] - zp[None]) ** 2).sum(-1)    # (N, R, K)
        logits = -d2 / self.tau
        logits -= logits.max(axis=-1, keepdims=True)
        w = np.exp(logits)
        return w / w.sum(axis=-1, keepdims=True)

    def recommendations(self, s: np.ndarray) -> np.ndarray:
        """mu_i(s) for every regime. Shape (N, R)."""
        return (self.weights(s) * self.actions[None]).sum(axis=-1)

    def decompose(self, s: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Contribution of every case: c_i w_ik(s) u_ik. Shape (N, R, K); sums to the action."""
        return np.asarray(c)[:, :, None] * self.weights(s) * self.actions[None]

    def act(self, s: np.ndarray, c: np.ndarray) -> np.ndarray:
        return self.decompose(s, c).sum(axis=(1, 2))


def extract_medoids(states: np.ndarray, K: int, seed: int = 0, max_points: int = 20000) -> np.ndarray:
    """Indices of K distinct real states nearest to k-means centres (ProtoHedge's extraction).

    Raises instead of silently returning fewer than K prototypes.
    """
    from sklearn.cluster import KMeans

    X = np.asarray(states, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    rng = np.random.default_rng(seed)
    pool = np.arange(len(X)) if len(X) <= max_points else rng.choice(len(X), max_points, replace=False)
    uniq, first = np.unique(X[pool], axis=0, return_index=True)
    if len(uniq) < K:
        raise ValueError(f"only {len(uniq)} distinct states available for K={K} prototypes")
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(X[pool])
    chosen: list[int] = []
    for centre in km.cluster_centers_:
        order = np.argsort(((X[pool] - centre) ** 2).sum(axis=1))
        for j in order:
            idx = int(pool[j])
            if idx not in chosen and not any(np.array_equal(X[idx], X[c]) for c in chosen):
                chosen.append(idx)
                break
    if len(chosen) != K:
        raise ValueError("medoid extraction did not produce K distinct states")
    return np.asarray(chosen)
