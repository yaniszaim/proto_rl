#!/usr/bin/env python
"""R5f: the uncensored newsvendor against simple adaptive baselines tuned in hindsight. Our costs are R5e's K = 4
uncensored column (R5c's code). Baselines, all seeing demand: moving windows of 7-112 days and sqrt(T), online
quantile tracking (the subgradient update of Huh & Rusmevichientong 2009, which only uses whether demand exceeded the
order, so it is the same rule with demand observed), and exponential smoothing with ratio quantiles; each raw or
weekday-adjusted with online factors (R5's `adjusted`), the best of each family chosen on the evaluation data.
Critical ratio 0.7, 60-day burn-in, the three R5c panels. Protocol: docs/decision_log.md (R5f).

Usage:  python scripts/r5f_uncensored_hindsight.py --dataset rossmann [--workers 2]
        python scripts/r5f_uncensored_hindsight.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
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
import r5c_confirm as C5
import r5d_censored_equal as D

OUT = ROOT / "results" / "r5f"
CR = 0.7
WINDOWS = (7, 14, 28, 56, 112)
GAMMAS = D.GAMMAS
ES_ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def tracking(x: np.ndarray, cr: float) -> dict:
    """Quantile tracking with demand observed: q <- max(0, q - step * (1{x < q} h - 1{x >= q} b) / max(h, b)), warm
    start at the burn-in quantile, from day BURN; constant or 1/sqrt(n) step. Returns {(decay, gamma): orders}."""
    out = {}
    wd = np.zeros(len(x), int)
    for decay in (True, False):
        Q = D.aim_policy(x, wd, cr, decay)             # with demand observed, AIM's indicator update is the same rule
        for gi, g in enumerate(GAMMAS):
            out[(decay, g)] = Q[gi]
    return out


def baselines_one(s: dict) -> dict:
    x, wd, T = s["x"], s["wday"], len(s["x"])
    c = lambda q: float(R.cost(q[R.BURN:], x[R.BURN:], CR).sum())
    res = {}
    for name, w in [(str(w), w) for w in WINDOWS] + [("sqrt", int(np.ceil(np.sqrt(T))))]:
        res[f"mw{name}"] = c(R.run_window(x, (CR,), w=w)[CR])
        res[f"mw{name}_adj"] = c(R.adjusted(R.run_window, x, wd, (CR,), w=w)[CR])
    for a in ES_ALPHAS:
        res[f"es_{a}"] = c(R.run_es(x, (CR,), alpha=a)[CR])
        res[f"es_{a}_adj"] = c(R.adjusted(R.run_es, x, wd, (CR,), alpha=a)[CR])
    for (decay, g), q in tracking(x, CR).items():
        res[f"track_{'dec' if decay else 'const'}_{g}"] = c(q)
    # adjusted tracking: the level runs on weekday-adjusted demand with online factors from the full history
    f = np.ones((T, 7)); cur = np.ones(7)
    for t in range(T):
        if t >= 14 and t % 7 == 0:
            cur = R.weekday_factors(x, wd, t)
        f[t] = cur
    fw = f[np.arange(T), wd]
    for (decay, g), q in tracking(x / fw, CR).items():
        res[f"track_{'dec' if decay else 'const'}_adj_{g}"] = c(q * fw)
    return res


def run_dataset(name: str, workers: int) -> None:
    t0 = time.time()
    series = D.scaled(C5.load(name))
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        base = list(pool.map(baselines_one, series, chunksize=8))
    df = pd.DataFrame(base)
    df.insert(0, "id", [s["id"] for s in series])
    df.to_csv(out / "baselines.csv", index=False)
    print(f"[{time.time() - t0:6.0f}s] {name}: {len(series)} series done", flush=True)


def grade() -> None:
    rows = []
    for name in D.DATASETS:
        fb, fo = OUT / name / "baselines.csv", ROOT / "results" / "r5e" / name / "costs.csv"
        if not (fb.exists() and fo.exists()):
            continue
        b, o = pd.read_csv(fb), pd.read_csv(fo)
        if "unc_K4" not in o:
            continue
        assert list(b.id) == list(o.id)
        ours = o.unc_K4.values
        n = len(b)
        rng = np.random.default_rng([20261107, D.DATASETS.index(name)])
        idx = rng.integers(0, n, (2000, n))
        cols = [c for c in b.columns if c != "id"]
        tot = b[cols].sum()
        fam = {"moving window, as published (sqrt T)": ["mwsqrt", "mwsqrt_adj"],
               "moving window, length tuned in hindsight": [c for c in cols if c.startswith("mw")],
               "exponential smoothing, tuned in hindsight": [c for c in cols if c.startswith("es_")],
               "quantile tracking (AIM rule), tuned in hindsight": [c for c in cols if c.startswith("track_")],
               "best of all, tuned in hindsight": cols}
        for label, cand in fam.items():
            best = tot[cand].idxmin()
            bb = b[best].values
            bs = 1 - ours[idx].sum(1) / bb[idx].sum(1)
            rows.append({"dataset": name, "baseline": label, "variant": best, "cost_reduction": 1 - ours.sum() / bb.sum(),
                         "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)),
                         "series_better": int((ours < bb).sum()), "n": n})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    pct = lambda v: f"{v:+.1%}"
    lines = ["# R5f: uncensored newsvendor against adaptive baselines tuned in hindsight (critical ratio 0.7)", "",
             "Cost reduction of R5c (K = 4, uncensored) relative to each baseline family's best variant (positive = ours "
             "cheaper); 95% interval: bootstrap over series.", "",
             "| Dataset | Baseline | Variant | Cost reduction | 95% interval | Series better |", "|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.dataset} | {r.baseline} | {r.variant} | {pct(r.cost_reduction)} | [{pct(r.lo)}, {pct(r.hi)}] | {r.series_better}/{r.n} |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=D.DATASETS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        series = D.scaled(D.synthetic())
        tot = pd.DataFrame([baselines_one(s) for s in series]).sum().sort_values()
        print(tot.head(6).round(1).to_string())
        return
    if args.grade:
        grade()
        return
    run_dataset(args.dataset, args.workers)


if __name__ == "__main__":
    main()
