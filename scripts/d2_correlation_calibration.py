#!/usr/bin/env python
"""D2 calibration (correlation-sign regimes): what is knowing the regime worth for an analytic cross-hedger?

Analytic minimum-variance cross-hedges on separate test paths (no learning):
  regime-blind   the best constant hedge ratio (tuned on training paths), ignoring the regime
  oracle         the regime's own hedge, using the true regime
  averaging      sum_i b_i h_i, using the tracker's belief
  stakes         stakes-weighted (k ~ sigma_H^2) blend of the regime hedges (= SIW here, P4)
  MAP            the most likely regime's hedge
  no hedge
Objectives: CVaR50 (the training objective, risk aversion 1) and CVaR5.

Usage:  python scripts/d2_correlation_calibration.py
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from protorl.finance.correlation_world import RegimeCorrConfig, RegimeCorrWorld
from protorl.utils import run_manifest, save_json


def cvar(x, a):
    k = max(1, int(np.ceil(a * len(x))))
    return float(np.sort(x)[:k].mean())


def main() -> None:
    out = ROOT / "results" / "d2_correlation_calibration"
    out.mkdir(parents=True, exist_ok=True)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, nargs=2, default=None, help="calm and stressed correlations")
    args = ap.parse_args()
    cfg = RegimeCorrConfig() if args.rho is None else replace(RegimeCorrConfig(), rho=tuple(args.rho))
    if args.rho is not None:
        out = out.parent / f"{out.name}_rho{args.rho[0]:g}_{args.rho[1]:g}"
        out.mkdir(parents=True, exist_ok=True)
    train, test = RegimeCorrWorld(replace(cfg, seed=101)), RegimeCorrWorld(replace(cfg, n_samples=20_000, seed=103))
    print("belief when stressed vs calm:", round(float(test.details["belief"][test.details["regime"] == 1].mean()), 3),
          round(float(test.details["belief"][test.details["regime"] == 0].mean()), 3))

    def blend(world, c):                      # c: weight on the calm regime's hedge, shape (N, steps)
        h = world.regime_hedge()
        return c * h[..., 0] + (1 - c) * h[..., 1]

    # regime-blind: hedge = theta * (calm hedge); tune theta on training paths
    thetas = np.linspace(-1.0, 1.5, 51)
    th = max(thetas, key=lambda t: cvar(train.offset(t * train.regime_hedge()[..., 0]), 0.5))
    b = test.details["belief"]
    k = np.asarray(cfg.stakes)
    c_stk = (1 - b) * k[0] / ((1 - b) * k[0] + b * k[1])
    policies = {f"regime-blind (theta {th:+.2f})": th * test.regime_hedge()[..., 0],
                "oracle (true regime)": np.where(test.details["regime"] == 0, test.regime_hedge()[..., 0], test.regime_hedge()[..., 1]),
                "averaging": blend(test, 1 - b), "stakes (= SIW here)": blend(test, c_stk),
                "MAP": blend(test, (b <= 0.5).astype(float)), "no hedge": np.zeros_like(b)}
    rows = []
    for name, pos in policies.items():
        lo = test.offset(pos)
        rows.append({"policy": name, "cvar50": cvar(lo, 0.5), "cvar05": cvar(lo, 0.05), "mean": lo.mean()})
    df = pd.DataFrame(rows)
    df.to_csv(out / "calibration.csv", index=False)
    blind = df.iloc[0]
    for _, r in df.iterrows():
        print(f"{r.policy:28s} CVaR50 {r.cvar50:+.4f} ({(r.cvar50 - blind.cvar50) / abs(blind.cvar50):+.1%} vs blind)   "
              f"CVaR5 {r.cvar05:+.4f} ({(r.cvar05 - blind.cvar05) / abs(blind.cvar05):+.1%})")
    save_json(run_manifest(experiment="d2_correlation_calibration", config=cfg.__dict__), out / "manifest.json")


if __name__ == "__main__":
    main()
