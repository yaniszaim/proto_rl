"""Metrics used throughout the experiment plan.

REC (relative excess cost) is the primary metric: how much more a method pays than the
Bayes-optimal agent, as a fraction. "Near-Bayes" means REC <= 0.10.
"""
from __future__ import annotations

import numpy as np


def summarize(costs: np.ndarray) -> tuple[float, float]:
    costs = np.asarray(costs, dtype=float)
    return float(costs.mean()), float(costs.std(ddof=1) / np.sqrt(len(costs)))


def rec(J: float, J_bayes: float) -> float:
    """Relative excess cost over the Bayes-optimal agent."""
    return (J - J_bayes) / J_bayes


def gap_closed(J: float, J_avg: float, J_bayes: float) -> float:
    """Fraction of the averaging-to-Bayes gap closed by a method (unstable when the gap is ~0)."""
    return (J_avg - J) / (J_avg - J_bayes)


def paired(costs_a: np.ndarray, costs_b: np.ndarray) -> tuple[float, float]:
    """Mean and standard error of the per-episode difference a - b on shared tapes."""
    d = np.asarray(costs_a, dtype=float) - np.asarray(costs_b, dtype=float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
