#!/usr/bin/env python
"""R5e: does the regime part of R5c matter? R5c with one regime (K = 1: the same tracked level, weekday offsets,
Kaplan-Meier library of past deviations and censored level update, but no regimes) against the frozen K = 4, under
R5d's equal-information protocol, critical ratio 0.7, uncensored and censored, on the three R5c panels.
Protocol: docs/decision_log.md (R5e).

Usage:  python scripts/r5e_no_regime_ablation.py --dataset rossmann
        python scripts/r5e_no_regime_ablation.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import r5_newsvendor_benchmark as R
import r5c_confirm as C5
import r5c_level_regimes as L
import r5d_censored_equal as D

OUT = ROOT / "results" / "r5e"
CR, ALPHA = 0.7, 0.3


def costs(series, K, censored):
    q = L.run_level(series, (CR,), ALPHA, K, censored=censored)
    return np.array([R.cost(qi[CR][R.BURN:], s["x"][R.BURN:], CR).sum() for qi, s in zip(q, series)])


def run_dataset(name: str) -> None:
    t0 = time.time()
    series = D.scaled(C5.load(name))
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    f = out / "costs.csv"
    df = pd.read_csv(f) if f.exists() else pd.DataFrame({"id": [s["id"] for s in series]})
    for col, K, cens in (("cens_K1", 1, True), ("unc_K1", 1, False), ("unc_K4", 4, False)):
        if col not in df:
            df[col] = costs(series, K, cens)
            df.to_csv(f, index=False)
            print(f"[{time.time() - t0:6.0f}s] {name} {col} done", flush=True)


def grade() -> None:
    rows = []
    for name in D.DATASETS:
        f = OUT / name / "costs.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        c4 = D.OUT / name / "ours.csv"                       # R5d's candidate: the same code with K = 4, censored
        if c4.exists():
            cens4 = pd.read_csv(c4)
            assert list(cens4.id) == list(df.id)
            df["cens_K4"] = cens4.r5c_cens.values
        n = len(df)
        rng = np.random.default_rng([20261107, D.DATASETS.index(name)])
        idx = rng.integers(0, n, (2000, n))
        for setting in ("cens", "unc"):
            if f"{setting}_K1" not in df or f"{setting}_K4" not in df:
                continue
            o, b = df[f"{setting}_K4"].values, df[f"{setting}_K1"].values
            bs = 1 - o[idx].sum(1) / b[idx].sum(1)
            rows.append({"dataset": name, "setting": "censored" if setting == "cens" else "uncensored",
                         "regimes_vs_none": 1 - o.sum() / b.sum(), "lo": float(np.quantile(bs, 0.025)),
                         "hi": float(np.quantile(bs, 0.975)), "series_better": int((o < b).sum()), "n": n})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    pct = lambda v: f"{v:+.1%}"
    lines = ["# R5e: four regimes against none (K = 4 vs K = 1), critical ratio 0.7", "",
             "Cost reduction from the regimes (positive = K = 4 cheaper); 95% interval: bootstrap over series.", "",
             "| Dataset | Setting | Regimes vs none | 95% interval | Series better |", "|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.dataset} | {r.setting} | {pct(r.regimes_vs_none)} | [{pct(r.lo)}, {pct(r.hi)}] | {r.series_better}/{r.n} |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=D.DATASETS)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        series = D.scaled(D.synthetic())
        print({f"{c}_K{K}": round(float(costs(series, K, c == 'cens').sum()), 1) for c in ("cens", "unc") for K in (1, 4)})
        return
    if args.grade:
        grade()
        return
    run_dataset(args.dataset)


if __name__ == "__main__":
    main()
