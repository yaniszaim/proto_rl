"""E0: the one-step two-regime decision with quadratic costs (analytic answer key).

Regime z in {0, 1}; with probability p the regime is 1. Choosing a costs (1/2) h_z (a - m_z)^2.
The Bayes action weighs each regime by probability times stakes:
    a_B(p) = ((1-p) h0 m0 + p h1 m1) / ((1-p) h0 + p h1).
Averaging ((1-p) m0 + p m1) is optimal only when h0 = h1 or m0 = m1.
"""
from __future__ import annotations

import numpy as np


def e0_bayes_action(p, m, h):
    p = np.asarray(p, dtype=float)
    return ((1 - p) * h[0] * m[0] + p * h[1] * m[1]) / ((1 - p) * h[0] + p * h[1])


def e0_expected_cost(p, a, m, h):
    p = np.asarray(p, dtype=float)
    a = np.asarray(a, dtype=float)
    return 0.5 * ((1 - p) * h[0] * (a - m[0]) ** 2 + p * h[1] * (a - m[1]) ** 2)


def e0_regret(p, a, m, h):
    return e0_expected_cost(p, a, m, h) - e0_expected_cost(p, e0_bayes_action(p, m, h), m, h)
