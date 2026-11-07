#!/usr/bin/env python
"""R8: a symmetric comparison in which every method, ours included, is tuned in hindsight. R5c's level-tracking speed
alpha (frozen at 0.3, the top of its development grid) is chosen on the evaluation data from {0.1, 0.3, 0.5, 0.7, 0.9},
like the baselines' parameters in R5d (censored) and R5f (uncensored); everything else is frozen (K = 4, refits every 28
days, 5 EM starts). Critical ratio 0.7, the three R5c panels. The alpha = 0.3 costs come from R5e (uncensored) and R5d
(censored), same code. Protocol: docs/decision_log.md (R8).

Usage:  python scripts/r8_symmetric_tuning.py --dataset rossmann --alpha 0.7 --setting unc
        python scripts/r8_symmetric_tuning.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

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

OUT = ROOT / "results" / "r8"
CR, K = 0.7, 4
ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)


def run(name: str, alpha: float, setting: str) -> None:
    t0 = time.time()
    series = D.scaled(C5.load(name))
    q = L.run_level(series, (CR,), alpha, K, censored=setting == "cens")
    c = [R.cost(qi[CR][R.BURN:], s["x"][R.BURN:], CR).sum() for qi, s in zip(q, series)]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": [s["id"] for s in series], "cost": c}).to_csv(out / f"{setting}_a{alpha}.csv", index=False)
    print(f"[{time.time() - t0:6.0f}s] {name} {setting} alpha {alpha} done", flush=True)


def ours_costs(name: str, setting: str) -> dict:
    """alpha -> per-series costs (alpha 0.3 from R5e/R5d, the same code)."""
    out = {}
    if setting == "unc":
        f = ROOT / "results" / "r5e" / name / "costs.csv"
        if f.exists() and "unc_K4" in pd.read_csv(f):
            d = pd.read_csv(f); out[0.3] = d.set_index("id").unc_K4
    else:
        f = D.OUT / name / "ours.csv"
        if f.exists():
            out[0.3] = pd.read_csv(f).set_index("id").r5c_cens
    for a in ALPHAS:
        g = OUT / name / f"{setting}_a{a}.csv"
        if g.exists():
            out[a] = pd.read_csv(g).set_index("id").cost
    return out


def grade() -> None:
    rows = []
    for name in D.DATASETS:
        for setting in ("unc", "cens"):
            ours = ours_costs(name, setting)
            if len(ours) < len(ALPHAS):
                continue
            if setting == "unc":
                fb = ROOT / "results" / "r5f" / name / "baselines.csv"
            else:
                fb = D.OUT / name / "costs.csv"
            if not fb.exists():
                continue
            b = pd.read_csv(fb).set_index("id")
            cols = [c for c in b.columns if c not in ("r5c_cens",)]
            best_b = b[cols].sum().idxmin()
            a_star = min(ours, key=lambda a: ours[a].sum())
            o = ours[a_star].loc[b.index].values
            bb = b[best_b].values
            n = len(b)
            rng = np.random.default_rng([20261107, D.DATASETS.index(name), setting == "cens"])
            idx = rng.integers(0, n, (2000, n))
            bs = 1 - o[idx].sum(1) / bb[idx].sum(1)
            rows.append({"dataset": name, "setting": setting, "ours_alpha": a_star, "baseline": best_b,
                         "cost_reduction": 1 - o.sum() / bb.sum(), "lo": float(np.quantile(bs, 0.025)),
                         "hi": float(np.quantile(bs, 0.975)), "series_better": int((o < bb).sum()), "n": n,
                         **{f"ours_total_a{a}": float(ours[a].sum()) for a in ALPHAS}, "baseline_total": float(bb.sum())})
    comp = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    pct = lambda v: f"{v:+.1%}"
    lines = ["# R8: every method tuned in hindsight (critical ratio 0.7)", "",
             "Cost reduction of R5c with alpha chosen on the evaluation data against the best baseline variant chosen the "
             "same way (positive = ours cheaper); 95% interval: bootstrap over series.", "",
             "| Dataset | Setting | Our alpha | Best baseline | Cost reduction | 95% interval | Series better |",
             "|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.dataset} | {r.setting} | {r.ours_alpha} | {r.baseline} | {pct(r.cost_reduction)} | "
                     f"[{pct(r.lo)}, {pct(r.hi)}] | {r.series_better}/{r.n} |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def crossval(n_splits: int = 20, frac: float = 0.3) -> None:
    """R8b: every method picks its variant on 30% of the series and is compared on the other 70%."""
    rows = []
    for name in D.DATASETS:
        for setting in ("unc", "cens"):
            ours = ours_costs(name, setting)
            if len(ours) < len(ALPHAS):
                continue
            fb = ROOT / "results" / "r5f" / name / "baselines.csv" if setting == "unc" else D.OUT / name / "costs.csv"
            if not fb.exists():
                continue
            b = pd.read_csv(fb).set_index("id")
            b = b[[c for c in b.columns if c != "r5c_cens"]]
            O = pd.DataFrame({a: ours[a].loc[b.index] for a in ALPHAS})
            n = len(b)
            for split in range(n_splits):
                rng = np.random.default_rng([20261107, split])
                tune = np.zeros(n, bool); tune[rng.choice(n, int(round(frac * n)), replace=False)] = True
                a_star = O[tune].sum().idxmin()
                v_star = b[tune].sum().idxmin()
                o, bb = O.loc[~tune, a_star].values, b.loc[~tune, v_star].values
                row = {"dataset": name, "setting": setting, "split": split, "ours_alpha": a_star, "baseline": v_star,
                       "cost_reduction": 1 - o.sum() / bb.sum(), "series_better": int((o < bb).sum()), "n_eval": len(o)}
                if split == 0:
                    m = len(o)
                    idx = np.random.default_rng([20261107, 99]).integers(0, m, (2000, m))
                    bs = 1 - o[idx].sum(1) / bb[idx].sum(1)
                    row.update({"lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975))})
                rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "crossval.csv", index=False)
    pct = lambda v: f"{v:+.1%}"
    lines = ["# R8b: variants chosen on 30% of the series, compared on the other 70% (critical ratio 0.7)", "",
             "| Dataset | Setting | Our alpha | Baselines' variant | Cost reduction (split 0) | 95% interval | Series better | "
             "Range over 20 splits |", "|---|---|---|---|---|---|---|---|"]
    for (name, setting), g in df.groupby(["dataset", "setting"], sort=False):
        r = g[g.split == 0].iloc[0]
        lines.append(f"| {name} | {setting} | {r.ours_alpha} | {r.baseline} | {pct(r.cost_reduction)} | "
                     f"[{pct(r.lo)}, {pct(r.hi)}] | {r.series_better}/{r.n_eval} | "
                     f"{pct(g.cost_reduction.min())} to {pct(g.cost_reduction.max())} |")
    (OUT / "CROSSVAL.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=D.DATASETS)
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--setting", choices=("unc", "cens"))
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--crossval", action="store_true")
    args = ap.parse_args()
    if args.grade:
        grade()
        return
    if args.crossval:
        crossval()
        return
    run(args.dataset, args.alpha, args.setting)


if __name__ == "__main__":
    main()
