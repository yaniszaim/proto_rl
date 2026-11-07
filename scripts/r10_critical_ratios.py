#!/usr/bin/env python
"""R10: does the censored newsvendor result hold at other service levels? Critical ratios 0.5 and 0.9 (0.7 is R8/R8b),
only sales observed after the 60-day burn-in (R5d's equal-information protocol). Ours: R5c (R9's fast code with fixed
weekday offsets, which equals R5c up to rounding-level ties) over the level-speed grid {0.1, 0.3, 0.5, 0.7, 0.9};
baselines: every R5d family (KM-SAA, KM windows, Chen Algorithm 2, ES-cens, AIM; raw, fixed or online weekday factors).
Graded by R8b's protocol (every method tuned on 30% of the series, scored on the other 70%) and in hindsight.
Protocol: docs/decision_log.md (R10).

Usage:  python scripts/r10_critical_ratios.py --dataset rossmann --cr 0.9 --alpha 0.3
        python scripts/r10_critical_ratios.py --dataset rossmann --cr 0.9 --baselines [--workers 4]
        python scripts/r10_critical_ratios.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import r5_newsvendor_benchmark as R
import r5c_confirm as C5
import r5d_censored_equal as D
import r9_online_offsets as N

OUT = ROOT / "results" / "r10"
ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)
CRS = (0.5, 0.9)


def baselines_one(s: dict, cr: float) -> dict:
    """R5d.baselines_one at critical ratio cr."""
    x, wd, T = s["x"], s["wday"], len(s["x"])
    fw = R.weekday_factors(x, wd, R.BURN)[wd]
    W = int(np.ceil(np.sqrt(T)))
    c = lambda q: float(R.cost(q[R.BURN:], x[R.BURN:], cr).sum())
    res = {}
    for tag, adj in (("", None), ("_adj", "fixed"), ("_onl", "online")):
        res["km_saa" + tag] = c(D.km_policy(x, wd, cr, adj=adj))
        res["km_mw" + tag] = c(D.km_policy(x, wd, cr, W, adj=adj))
        for w in D.WINDOWS:
            res[f"km_w{w}{tag}"] = c(D.km_policy(x, wd, cr, w, adj=adj))
        for decay in (True, False):
            Q = D.aim_policy(x, wd, cr, decay, adj=adj)
            for gi, g in enumerate(D.GAMMAS):
                res[f"aim_{'dec' if decay else 'const'}{tag}_{g}"] = c(Q[gi])
    res["chen"] = c(D.chen_policy(x, cr, xbar=3 * x[:R.BURN].max()))
    res["chen_adj"] = c(D.chen_policy(x / fw, cr, xbar=3 * (x / fw)[:R.BURN].max()) * fw)
    res["es_cens"] = c(D.es_policy(x, cr))
    return res


def run_baselines(name: str, cr: float, workers: int) -> None:
    t0 = time.time()
    series = D.scaled(C5.load(name))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        base = list(pool.map(partial(baselines_one, cr=cr), series, chunksize=4))
    df = pd.DataFrame(base)
    df.insert(0, "id", [s["id"] for s in series])
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"baselines_cr{cr}.csv", index=False)
    print(f"[{time.time() - t0:6.0f}s] {name} cr {cr} baselines done", flush=True)


def run_ours(name: str, cr: float, alpha: float) -> None:
    t0 = time.time()
    series = D.scaled(C5.load(name))
    ck = OUT / name / "checkpoints" / f"ours_cr{cr}_a{alpha}.pkl"
    q = N.run_level(series, alpha, 4, True, False, cr=cr, ckpt=ck)
    c = [R.cost(qi[R.BURN:], s["x"][R.BURN:], cr).sum() for qi, s in zip(q, series)]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": [s["id"] for s in series], "cost": c}).to_csv(out / f"ours_cr{cr}_a{alpha}.csv", index=False)
    ck.unlink(missing_ok=True)
    print(f"[{time.time() - t0:6.0f}s] {name} cr {cr} alpha {alpha} done", flush=True)


def grade() -> None:
    rows = []
    for name in D.DATASETS:
        for cr in CRS:
            fb = OUT / name / f"baselines_cr{cr}.csv"
            fo = [OUT / name / f"ours_cr{cr}_a{a}.csv" for a in ALPHAS]
            if not fb.exists() or not all(f.exists() for f in fo):
                continue
            b = pd.read_csv(fb).set_index("id")
            O = pd.DataFrame({a: pd.read_csv(f).set_index("id").cost.loc[b.index] for a, f in zip(ALPHAS, fo)})
            n = len(b)
            seed = [20261107, D.DATASETS.index(name), int(cr * 10)]
            # hindsight: every method tuned on all series
            a_h, v_h = O.sum().idxmin(), b.sum().idxmin()
            # R8b: tuned on 30% of the series, scored on the other 70%; split 0 is primary, 20 splits for spread
            spread = []
            for split in range(20):
                rng = np.random.default_rng([20261107, split])
                tune = np.zeros(n, bool); tune[rng.choice(n, int(round(0.3 * n)), replace=False)] = True
                a_s, v_s = O[tune].sum().idxmin(), b[tune].sum().idxmin()
                o, bb = O.loc[~tune, a_s].values, b.loc[~tune, v_s].values
                spread.append(1 - o.sum() / bb.sum())
                if split == 0:
                    idx = np.random.default_rng(seed).integers(0, len(o), (2000, len(o)))
                    bs = 1 - o[idx].sum(1) / bb[idx].sum(1)
                    prim = {"alpha": a_s, "baseline": v_s, "cost_reduction": spread[0], "lo": float(np.quantile(bs, 0.025)),
                            "hi": float(np.quantile(bs, 0.975)), "series_better": int((o < bb).sum()), "n_eval": len(o)}
            oh, bh = O[a_h].values, b[v_h].values
            idx = np.random.default_rng(seed).integers(0, n, (2000, n))
            bs = 1 - oh[idx].sum(1) / bh[idx].sum(1)
            rows.append({"dataset": name, "cr": cr, **prim, "split_min": min(spread), "split_max": max(spread),
                         "hindsight_alpha": a_h, "hindsight_baseline": v_h, "hindsight_reduction": 1 - oh.sum() / bh.sum(),
                         "hindsight_lo": float(np.quantile(bs, 0.025)), "hindsight_hi": float(np.quantile(bs, 0.975))})
    comp = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    pct = lambda v: f"{v:+.1%}"
    lines = ["# R10: censored newsvendor at other critical ratios (equal information)", "",
             "| Dataset | CR | Tuned on 30% of series: ours vs best | 95% interval | 20 splits | Series better | Hindsight: ours vs best |",
             "|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.dataset} | {r.cr} | {pct(r.cost_reduction)} (alpha {r.alpha}; {r.baseline}) | [{pct(r.lo)}, {pct(r.hi)}] | "
                     f"{pct(r.split_min)} to {pct(r.split_max)} | {r.series_better}/{r.n_eval} | {pct(r.hindsight_reduction)} "
                     f"[{pct(r.hindsight_lo)}, {pct(r.hindsight_hi)}] (alpha {r.hindsight_alpha}; {r.hindsight_baseline}) |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=D.DATASETS)
    ap.add_argument("--cr", type=float)
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--grade", action="store_true")
    args = ap.parse_args()
    if args.grade:
        grade()
        return
    if args.baselines:
        run_baselines(args.dataset, args.cr, args.workers)
    else:
        run_ours(args.dataset, args.cr, args.alpha)


if __name__ == "__main__":
    main()
