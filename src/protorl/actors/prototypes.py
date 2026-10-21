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


class BeliefSpaceLibrary:
    """A single library of cases located in (state, belief) space (two regimes): G-BEL.

    Case j sits at (x_j, p_j), with p the belief in regime 0, and carries action u_j:
        w_j(x, p) ∝ exp(-(x - x_j)^2 / tau_x - (p - p_j)^2 / tau_b),     a = sum_j w_j u_j.
    This is the ProtoSAC-style alternative to one library per regime: the belief is just another
    input coordinate, and cases at uncertain beliefs can carry their own (e.g. probing) actions.
    """

    def __init__(self, xs: np.ndarray, ps: np.ndarray, actions: np.ndarray, tau_x: float, tau_b: float,
                 a_max: float = 1.0):
        self.xs = np.asarray(xs, dtype=float)
        self.ps = np.asarray(ps, dtype=float)
        self.actions = np.clip(np.asarray(actions, dtype=float), -a_max, a_max)
        self.tau_x, self.tau_b = float(tau_x), float(tau_b)

    @classmethod
    def grid(cls, n_x: int, n_p: int, x_range: tuple = (-2.0, 2.0)):
        """Case locations on a regular grid; temperatures set from the grid spacing."""
        gx = np.linspace(*x_range, n_x)
        gp = np.linspace(0.0, 1.0, n_p)
        X, P = np.meshgrid(gx, gp, indexing="ij")
        tau_x = 0.5 * (gx[1] - gx[0]) ** 2   # neighbouring cases get weight e^-2 in each coordinate
        tau_b = 0.5 * (gp[1] - gp[0]) ** 2
        return X.ravel(), P.ravel(), tau_x, tau_b

    def weights(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        logits = (-(np.asarray(x)[:, None] - self.xs[None]) ** 2 / self.tau_x
                  - (np.asarray(p)[:, None] - self.ps[None]) ** 2 / self.tau_b)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        return w / w.sum(axis=1, keepdims=True)

    def act(self, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        return self.weights(x, p) @ self.actions

    def policy(self):
        def act(t, x, b):
            return self.act(x, b[:, 0])
        return act


def kmeans(X: np.ndarray, K: int, seed: int = 0, n_init: int = 10, max_iter: int = 300) -> np.ndarray:
    """Lloyd's k-means with k-means++ starts; returns the centres of the best of `n_init` runs.

    Plain NumPy on purpose: scikit-learn's OpenMP runtime can crash a process that has also loaded
    PyTorch's (macOS), and the prototype sets here are small.
    """
    rng = np.random.default_rng(seed)
    best, best_inertia = None, np.inf
    for _ in range(n_init):
        C = X[[rng.integers(len(X))]]
        for _ in range(1, K):
            d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1).min(axis=1)
            C = np.vstack([C, X[rng.choice(len(X), p=d2 / d2.sum())]])
        labels = None
        for _ in range(max_iter):
            new = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(axis=1)
            if labels is not None and np.array_equal(new, labels):
                break
            labels = new
            for k in range(K):
                if np.any(labels == k):
                    C[k] = X[labels == k].mean(axis=0)
        inertia = ((X - C[labels]) ** 2).sum()
        if inertia < best_inertia:
            best, best_inertia = C.copy(), inertia
    return best


def extract_medoids(states: np.ndarray, K: int, seed: int = 0, max_points: int = 20000) -> np.ndarray:
    """Indices of K distinct real states nearest to k-means centres (ProtoHedge's extraction).

    Raises instead of silently returning fewer than K prototypes.
    """
    X = np.asarray(states, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    rng = np.random.default_rng(seed)
    pool = np.arange(len(X)) if len(X) <= max_points else rng.choice(len(X), max_points, replace=False)
    uniq = np.unique(X[pool], axis=0)
    if len(uniq) < K:
        raise ValueError(f"only {len(uniq)} distinct states available for K={K} prototypes")
    centres = kmeans(X[pool], K, seed=seed)
    chosen: list[int] = []
    for centre in centres:
        order = np.argsort(((X[pool] - centre) ** 2).sum(axis=1))
        for j in order:
            idx = int(pool[j])
            if idx not in chosen and not any(np.array_equal(X[idx], X[c]) for c in chosen):
                chosen.append(idx)
                break
    if len(chosen) != K:
        raise ValueError("medoid extraction did not produce K distinct states")
    return np.asarray(chosen)
