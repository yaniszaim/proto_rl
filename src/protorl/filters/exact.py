"""The regime tracker: exact forward HMM filter for a SwitchingLQ environment.

Timing (identical in the Bayes reference and in every agent):
    b_t(i)   = P(z_t = i | x_0..x_t, a_0..a_{t-1})           belief used to choose a_t
    q_t(i)  ∝ b_t(i) * N(x_{t+1}; A x_t + g_i a_t + d_i, sigma^2)   update with the observed move
    b_{t+1} = q_t T                                           allow for a regime switch
The filter must be given the action actually executed (after clipping and exploration noise).
"""
from __future__ import annotations

import numpy as np


def entropy(b: np.ndarray) -> np.ndarray:
    """Shannon entropy (nats) of beliefs along the last axis."""
    b = np.clip(b, 1e-300, None)
    return -(b * np.log(b)).sum(axis=-1)


class ExactFilter:
    def __init__(self, env):
        self.env = env
        self.T = env.T_arr

    def initial(self, n: int) -> np.ndarray:
        return np.tile(self.env.initial_belief(), (n, 1))

    def update(self, b: np.ndarray, x: np.ndarray, a: np.ndarray, x_next: np.ndarray) -> np.ndarray:
        ll = self.env.log_likelihoods(x, a, x_next)
        logq = np.log(np.clip(b, 1e-300, None)) + ll
        logq -= logq.max(axis=1, keepdims=True)
        q = np.exp(logq)
        q /= q.sum(axis=1, keepdims=True)
        return q @ self.T
