#!/usr/bin/env python
"""R5c confirmation: the frozen level-tracking regime variant (alpha 0.3, K 4) against the published non-stationary
newsvendor methods on data not used to design it: Rossmann (1,115 stores), M5 (600 series) and 55 countries' daily
COVID-19 tests (Our World in Data, the US excluded). Uncensored and censored. Protocol: docs/decision_log.md (R5c).

Usage:  python scripts/r5c_confirm.py --dataset rossmann [--workers 6]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import r5_newsvendor_benchmark as R
import r5b_censored as B
import r5c_level_regimes as L

OUT = ROOT / "results" / "r5c"
ALPHA, K = 0.3, 4
CRS = (0.5, 0.7, 0.9)
CENS_CRS = (0.7,)


def load(name: str) -> list[dict]:
    if name == "owid_countries":
        d = pd.read_csv(R.DATA / "owid_countries_daily.csv", parse_dates=["date"])
        out = []
        for iso, g in d.groupby("iso"):
            g = g.sort_values("date")
            out.append({"id": iso, "d": g.tests_per_thousand.values.astype(float), "wday": g.date.dt.dayofweek.values})
        return out
    return R.load(name)


def baselines_one(s: dict) -> dict:
    """Per-series total costs (after burn-in) of every baseline, uncensored and censored."""
    x, wd, T = s["x"], s["wday"], len(s["x"])
    res = {}
    specs = {"saa": (R.run_saa, {}), "mw": (R.run_window, {"w": int(np.ceil(np.sqrt(T)))}), "sw": (R.run_sw, {"T": T}),
             "nsaa": (R.run_nsaa, {"T": T})}
    for name, (fn, kw) in specs.items():
        for adj in (False, True):
            q = R.adjusted(fn, x, wd, CRS, **kw) if adj else fn(x, CRS, **kw)
            q = q[0] if isinstance(q, tuple) else q
            for cr in CRS:
                res[(f"{name}{'_adj' if adj else ''}", cr)] = R.cost(q[cr][R.BURN:], x[R.BURN:], cr).sum()
    for a in (0.1, 0.3):
        q = R.run_es(x, CRS, alpha=a)
        for cr in CRS:
            res[(f"es_{a}", cr)] = R.cost(q[cr][R.BURN:], x[R.BURN:], cr).sum()
    q = R.adjusted(R.run_window, x, wd, CRS, w=7)
    for cr in CRS:
        res[("mw7_adj", cr)] = R.cost(q[cr][R.BURN:], x[R.BURN:], cr).sum()
    for cr in CENS_CRS:                                                # censored baselines (pre-registered at 0.7)
        res[("km_cens", cr)] = R.cost(B.run_km(x, cr)[R.BURN:], x[R.BURN:], cr).sum()
        res[("chen_cens", cr)] = R.cost(B.run_chen_censored(x, cr, T, xbar=3 * x[:R.BURN].max())[R.BURN:], x[R.BURN:], cr).sum()
        res[("es_cens", cr)] = R.cost(B.run_es_cens(x, cr)[R.BURN:], x[R.BURN:], cr).sum()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out = OUT / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    series = []
    for s in load(args.dataset):
        sc = s["d"][:R.BURN].mean()
        series.append({**s, "x": s["d"] / (sc if sc > 0 else 1.0)})
    print(f"{args.dataset}: {len(series)} series", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        base = list(pool.map(baselines_one, series, chunksize=4))
    print(f"[{time.time() - t0:6.0f}s] baselines done", flush=True)
    costs = {k: np.array([b[k] for b in base]) for k in base[0]}
    q = L.run_level(series, CRS, ALPHA, K)
    for cr in CRS:
        costs[("r5c", cr)] = np.array([R.cost(q[i][cr][R.BURN:], s["x"][R.BURN:], cr).sum() for i, s in enumerate(series)])
    print(f"[{time.time() - t0:6.0f}s] r5c uncensored done", flush=True)
    for cr in CENS_CRS:                                    # censored: one run per ratio (the order sets what is seen)
        qc = L.run_level(series, [cr], ALPHA, K, censored=True)
        costs[("r5c_cens", cr)] = np.array([R.cost(qc[i][cr][R.BURN:], s["x"][R.BURN:], cr).sum() for i, s in enumerate(series)])
    print(f"[{time.time() - t0:6.0f}s] r5c censored done", flush=True)
    rng = np.random.default_rng(20261106)
    n = len(series)
    idx = rng.integers(0, n, (2000, n))
    rows = []
    published = [f"{p}{a}" for p in ("saa", "mw", "sw", "nsaa") for a in ("", "_adj")]
    for cr in CRS:
        best = min(published, key=lambda m: costs[(m, cr)].sum())
        comps = [("r5c", best, "best published"), ("r5c", "nsaa_adj", ""), ("r5c", "mw_adj", ""), ("r5c", "es_0.1", ""),
                 ("r5c", "mw7_adj", "hindsight 7-day window"), ("r5c", "es_0.3", "hindsight ES"),
                 ("r5c_cens", "km_cens", "censored"), ("r5c_cens", "chen_cens", "censored"), ("r5c_cens", "es_cens", "censored")]
        for cand, b, note in comps:
            if (cand, cr) not in costs or (b, cr) not in costs:
                continue
            c, bb = costs[(cand, cr)], costs[(b, cr)]
            bs = 1 - c[idx].sum(1) / bb[idx].sum(1)
            rows.append({"dataset": args.dataset, "critical_ratio": cr, "candidate": cand, "baseline": b, "note": note,
                         "cost_reduction": 1 - c.sum() / bb.sum(), "lo": float(np.quantile(bs, 0.025)),
                         "hi": float(np.quantile(bs, 0.975)), "series_better": int((c < bb).sum()), "n": n})
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "comparisons.csv", index=False)
    pd.DataFrame([{"method": m, "critical_ratio": cr, "total_cost": float(v.sum())} for (m, cr), v in costs.items()]).to_csv(
        out / "totals.csv", index=False)
    f = lambda v: f"{v:+.1%}"
    lines = [f"# R5c confirmation: {args.dataset} ({n} series)", "",
             "| CR | Candidate | Baseline | Note | Cost reduction | 95% interval | Series better |", "|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.critical_ratio} | {r.candidate} | {r.baseline} | {r.note} | {f(r.cost_reduction)} | "
                     f"[{f(r.lo)}, {f(r.hi)}] | {r.series_better}/{r.n} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
