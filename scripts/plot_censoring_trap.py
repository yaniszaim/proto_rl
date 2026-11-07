#!/usr/bin/env python
"""Figure: the censoring trap on one M5 item of the R5c/R5d panel, under R5d's equal-information protocol (critical
ratio 0.7, burn-in observed uncensored, only sales afterwards). Item: the first in panel order on which exponential
smoothing with the stockout correction orders nothing for at least 90 consecutive days of the last year (a rule fixed
before plotting; the figure illustrates the mechanism, not performance). Our policy is R5c fitted to this item alone.

Usage:  python scripts/plot_censoring_trap.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import r4_inventory_calibration as C
import r5_newsvendor_benchmark as R
import r5c_level_regimes as L
import r5d_censored_equal as D

CR = 0.7
OUT = ROOT / "docs" / "paper" / "censoring_trap.png"


def longest_zero_run(q: np.ndarray) -> int:
    best = cur = 0
    for v in q:
        cur = cur + 1 if v <= 0 else 0
        best = max(best, cur)
    return best


def main() -> None:
    series = D.scaled(R.load("m5"))
    cal = pd.read_csv(C.M5 / "calendar.csv", usecols=["date"], parse_dates=["date"])
    n_end = int((cal.date <= "2016-05-22").sum())
    for s in series:
        x = s["x"]
        last = slice(len(x) - 365, len(x))
        q_es = D.es_policy(x, CR)
        if longest_zero_run(np.round(q_es[last] * s["d"][:R.BURN].mean())) >= 90:
            break
    sc = s["d"][:R.BURN].mean()
    T = len(x)
    W = int(np.ceil(np.sqrt(T)))
    q_km = D.km_policy(x, s["wday"], CR, W, adj="online")
    q_ours = L.run_level([s], (CR,), 0.3, 4, censored=True)[0][CR]
    dates = pd.to_datetime(cal.date.values[n_end - T:n_end])[last]
    fig, ax = plt.subplots(figsize=(6.9, 2.2), facecolor="white")
    ax.bar(dates, s["d"][last], width=1.0, color="#d9d7d0", label="demand", zorder=1)
    ax.step(dates, q_es[last] * sc, where="mid", color="#d1495b", lw=1.1, label="exponential smoothing, stockout-corrected", zorder=3)
    ax.step(dates, q_km[last] * sc, where="mid", color="#8f8f8f", lw=1.0, ls="--", label="Kaplan-Meier moving window", zorder=3)
    ax.step(dates, q_ours[last] * sc, where="mid", color="#2a6fb0", lw=1.2, label="ours (tracked level, censored likelihood)", zorder=4)
    ax.set_ylabel("units per day", fontsize=8)
    ax.tick_params(labelsize=7.5, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=6.8, frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT, dpi=220)
    cost = lambda q: float(R.cost(q[R.BURN:], x[R.BURN:], CR).sum())
    print(f"{OUT}: item {s['id']} ({s.get('group', '')}); zero-stock share last year: ES "
          f"{(np.round(q_es[last] * sc) == 0).mean():.2f}, KM window {(np.round(q_km[last] * sc) == 0).mean():.2f}, "
          f"ours {(np.round(q_ours[last] * sc) == 0).mean():.2f}; item cost ES {cost(q_es):.0f}, KM window "
          f"{cost(q_km):.0f}, ours {cost(q_ours):.0f}")


if __name__ == "__main__":
    main()
