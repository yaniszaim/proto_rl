#!/usr/bin/env python
"""D2 calibration (liquidity regimes): is knowing the cost regime worth something, before any learning?

For each candidate expensive-regime cost, Black-Scholes delta hedging with a no-trade band is tuned on the
training paths and scored on separate test paths:
  single band     one half-width for both regimes (regime-blind)
  regime bands    one half-width per regime, using the true regime (oracle)
  belief bands    the regime bands applied to the tracker's most likely regime (what an agent can do)
Objectives: CVaR50 (the training objective with risk aversion 1) and CVaR5 (reported in the empirical study).
Value of regime knowledge = improvement of belief bands over the best single band.

Usage:  python scripts/d2_liquidity_calibration.py
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from protorl.finance.liquidity_world import RegimeCostConfig, RegimeCostWorld
from protorl.utils import run_manifest, save_json

EXPENSIVE = [0.0020, 0.0050, 0.0100]
GRID = np.r_[0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]


def cvar(x, a):
    k = max(1, int(np.ceil(a * len(x))))
    return float(np.sort(x)[:k].mean())


def main() -> None:
    out = ROOT / "results" / "d2_liquidity_calibration"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c_hi in EXPENSIVE:
        base = replace(RegimeCostConfig(), costs=(0.0001, c_hi))
        train = RegimeCostWorld(replace(base, n_samples=10_000, seed=101))
        test = RegimeCostWorld(replace(base, n_samples=20_000, seed=103))
        single = {w: cvar(train.banded_delta(w), 0.5) for w in GRID}
        w1 = max(single, key=single.get)
        pairs = {(a, b): cvar(train.banded_delta(np.where(train.details["regime"] == 1, b, a)), 0.5) for a in GRID for b in GRID}
        wa, wb = max(pairs, key=pairs.get)
        res = {"full delta": test.banded_delta(0.0), f"single band {w1:g}": test.banded_delta(w1),
               f"regime bands ({wa:g}, {wb:g})": test.banded_delta(np.where(test.details["regime"] == 1, wb, wa)),
               f"belief bands ({wa:g}, {wb:g})": test.banded_delta(np.where(test.details["belief"] > 0.5, wb, wa)),
               "no hedge": test.data_np["market"]["payoff"].astype(float)}
        for name, lo in res.items():
            rows.append({"expensive_cost": c_hi, "policy": name, "cvar50": cvar(lo, 0.5), "cvar05": cvar(lo, 0.05), "mean": lo.mean()})
        sb = [r for r in rows if r["expensive_cost"] == c_hi]
        s1 = next(r for r in sb if r["policy"].startswith("single"))
        bb = next(r for r in sb if r["policy"].startswith("belief"))
        rb = next(r for r in sb if r["policy"].startswith("regime"))
        print(f"expensive cost {c_hi * 1e4:.0f} bp: single band w={w1:g}, regime bands ({wa:g}, {wb:g}); "
              f"CVaR50 gain of belief bands over single band {(bb['cvar50'] - s1['cvar50']) / abs(s1['cvar50']):+.1%} "
              f"(oracle {(rb['cvar50'] - s1['cvar50']) / abs(s1['cvar50']):+.1%}); "
              f"CVaR5 gain {(bb['cvar05'] - s1['cvar05']) / abs(s1['cvar05']):+.1%} (oracle {(rb['cvar05'] - s1['cvar05']) / abs(s1['cvar05']):+.1%})",
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "calibration.csv", index=False)
    save_json(run_manifest(experiment="d2_liquidity_calibration", expensive=EXPENSIVE, grid=GRID.tolist()), out / "manifest.json")
    print(df.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
