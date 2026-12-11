#!/usr/bin/env python
"""S7: our regime machinery on top of the strongest machine-learning forecaster (limitation L3: do regimes add anything
beyond modern forecasting?). Protocol: the decision log's S7 entry (frozen before any S7 run).

  choose   the forecaster: the S6 method and variant with the lowest total first-half cost on m5_fresh_items at a
           critical ratio of 0.95 (the rule is fixed in advance; first halves only, as R12's temporal protocol)
  run      in R12's closed loop: the chosen forecaster's median is the level; K-regime Gaussian HMM on the log
           deviations from it (censored on stockout days, refitted every 28 days) and the stakes rule over the
           regimes' case libraries (inventory/ml_forecasters.simulate_regimes); K = 1 and K = 4
  grade    S7-1: K = 4 beats K = 1; S7-2: K = 4 beats the forecaster's own quantile (S6); both on m5_fresh_items at
           0.95, second halves, bootstrap over series. Reported: the other panel and ratios; against ours (R12's v2)

Usage:  python scripts/s7_regimes_on_forecaster.py --choose
        python scripts/s7_regimes_on_forecaster.py --panel m5_fresh_items --cr 0.95 --K 4
        python scripts/s7_regimes_on_forecaster.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import r12_high_service as R12
import s6_ml_baselines as S6

OUT = ROOT / "results" / "s7"


def choose() -> dict:
    best, cost = None, np.inf
    for m, vs in S6.VARIANTS.items():
        for v in vs:
            f = S6.OUT / "m5_fresh_items" / f"{m}_{v}_cr0.95.csv"
            if f.exists():
                c = pd.read_csv(f).h1.sum()
                if np.isfinite(c) and c < cost:
                    best, cost = (m, v), c
    if best is None:
        raise SystemExit("no S6 result on m5_fresh_items at 0.95")
    rec = {"method": best[0], "variant": best[1], "first_half_cost": float(cost),
           "rule": "lowest total first-half cost on m5_fresh_items at cr 0.95 among S6's variants"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "choice.json").write_text(json.dumps(rec, indent=1))
    return rec


def level_model(cr: float):
    from protorl.inventory.ml_forecasters import ChronosForecaster, DeepARForecaster, LGBMForecaster
    ch = json.loads((OUT / "choice.json").read_text())
    v = S6.VARIANTS[ch["method"]][ch["variant"]]
    if ch["method"] == "lgbm":
        return LGBMForecaster(0.5, num_leaves=v["num_leaves"], min_data=v["min_data"])   # the median: the level
    if ch["method"] == "deepar":
        return DeepARForecaster(cr, hidden=v["hidden"])
    return ChronosForecaster(cr, context=v["context"])


def run(panel: str, cr: float, K: int) -> dict:
    from protorl.inventory.ml_forecasters import simulate_regimes
    from protorl.utils.device import describe
    t0 = time.time()
    series = S6.load_panel(panel)
    q = simulate_regimes(series, level_model(cr), K, cr)
    h = [R12.halves(qi, s["x"], cr) for qi, s in zip(q, series)]
    (OUT / panel).mkdir(parents=True, exist_ok=True)
    f = OUT / panel / f"k{K}_cr{cr}.csv"
    tmp = f.with_suffix(".tmp")
    pd.DataFrame({"id": [s["id"] for s in series], "h1": [a for a, _ in h], "h2": [b for _, b in h]}).to_csv(tmp, index=False)
    tmp.replace(f)
    return {"panel": panel, "cr": cr, "K": K, "secs": time.time() - t0, **describe()}


def grade() -> None:
    ch = json.loads((OUT / "choice.json").read_text())
    rows = []
    for panel in S6.FRESH:
        for cr in S6.CRS:
            ar = S6.arms(panel, cr)
            for K in (1, 4):
                f = OUT / panel / f"k{K}_cr{cr}.csv"
                if f.exists():
                    x = pd.read_csv(f).set_index("id")
                    ar[f"k{K}"] = (x[["h1"]].rename(columns={"h1": f"k{K}"}), x[["h2"]].rename(columns={"h2": f"k{K}"}))
            f = S6.OUT / panel / f"{ch['method']}_{ch['variant']}_cr{cr}.csv"
            if f.exists():
                x = pd.read_csv(f).set_index("id")
                ar["forecaster"] = (x[["h1"]].rename(columns={"h1": "forecaster"}), x[["h2"]].rename(columns={"h2": "forecaster"}))
            seed = [20261124, 7, S6.FRESH.index(panel), int(round(cr * 100))]
            for a, c, tag in (("k4", "k1", "K=4 vs K=1 on the forecaster"), ("k4", "forecaster", "K=4 vs the forecaster alone"),
                              ("ours", "k4", "ours (R12 v2) vs K=4 on the forecaster")):
                if a in ar and c in ar:
                    rows.append({"panel": panel, "cr": cr, "comparison": tag, **S6.temporal(ar[a], ar[c], seed)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "comparisons.csv", index=False)
    get = lambda tag: df[(df.panel == "m5_fresh_items") & (df.cr == 0.95) & (df.comparison == tag)]
    checks = []
    for i, tag in enumerate(("K=4 vs K=1 on the forecaster", "K=4 vs the forecaster alone")):
        r = get(tag)
        checks.append({"id": f"S7-{i + 1}: m5_fresh_items, cr 0.95: {tag}", "pass": bool(len(r) and r.lo.iloc[0] > 0),
                       "detail": f"{r.gain.iloc[0]:+.1%} [{r.lo.iloc[0]:+.1%}, {r.hi.iloc[0]:+.1%}]" if len(r) else "missing"})
    ck = pd.DataFrame(checks)
    ck.to_csv(OUT / "predictions_check.csv", index=False)
    lines = [f"# S7: regimes on the strongest forecaster ({ch['method']} {ch['variant']})", "",
             f"**Pre-registered:** {int(ck['pass'].sum())}/{len(ck)} checks hold.", "", "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in ck.iterrows()]
    lines += ["", "| Panel | CR | Comparison | Temporal | 95% interval |", "|---|---|---|---|---|"]
    lines += [f"| {r.panel} | {r.cr} | {r.comparison} | {r.gain:+.1%} | [{r.lo:+.1%}, {r.hi:+.1%}] |" for r in df.itertuples()]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--panel", choices=S6.FRESH)
    ap.add_argument("--cr", type=float)
    ap.add_argument("--K", type=int, choices=(1, 4))
    a = ap.parse_args()
    if a.choose:
        print(json.dumps(choose()))
    elif a.grade:
        grade()
    else:
        print(json.dumps(run(a.panel, a.cr, a.K), default=float))


if __name__ == "__main__":
    main()
