#!/usr/bin/env python
"""Grade R5 (pre-registered P1, P2) for all four datasets. COVID and ILI come from R5's own runs; for Rossmann and M5,
R5's original level-band method is recomputed here with the R5 code unchanged, and the deterministic published
baselines are read from R5c's runner (identical code and settings). Usage: python scripts/r5_grade.py [--compute]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

import r5_newsvendor_benchmark as R

OUT = ROOT / "results" / "r5"


def compute(ds: str) -> None:
    series = []
    for s in R.load(ds):
        sc = s["d"][:R.BURN].mean()
        series.append({**s, "x": s["d"] / (sc if sc > 0 else 1.0)})
    q = R.run_ours(series, R.CRS)
    tot = {cr: float(sum(R.cost(q[i][cr][R.BURN:], s["x"][R.BURN:], cr).sum() for i, s in enumerate(series))) for cr in R.CRS}
    (OUT / ds).mkdir(parents=True, exist_ok=True)
    (OUT / ds / "ours_level_band_totals.json").write_text(json.dumps({str(k): v for k, v in tot.items()}, indent=2))
    print(ds, tot, flush=True)


def grade() -> None:
    pub = [f"{p}{a}" for p in ("saa", "mw", "sw", "nsaa") for a in ("", "_adj")]
    rows = []
    for ds in ("covid", "ili", "rossmann", "m5"):
        if ds in ("covid", "ili"):
            t = pd.read_csv(OUT / ds / "totals.csv")
            get = lambda m, cr: float(t[(t.method == m) & (t.critical_ratio == cr)].total_cost.iloc[0])
            ours = lambda cr: get("ours", cr)
        else:
            t = pd.read_csv(ROOT / "results" / "r5c" / ds / "totals.csv")
            get = lambda m, cr: float(t[(t.method == m) & (t.critical_ratio == cr)].total_cost.iloc[0])
            ob = json.loads((OUT / ds / "ours_level_band_totals.json").read_text())
            ours = lambda cr: float(ob[str(cr)])
        for cr in R.CRS:
            best = min(pub, key=lambda m: get(m, cr))
            rows.append({"dataset": ds, "critical_ratio": cr, "ours": ours(cr), "nsaa": get("nsaa", cr),
                         "best_published": best, "best_published_cost": get(best, cr),
                         "vs_nsaa": 1 - ours(cr) / get("nsaa", cr), "vs_best": 1 - ours(cr) / get(best, cr)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "grade_totals.csv", index=False)
    d7 = df[df.critical_ratio == 0.7]
    p1 = bool((d7.vs_nsaa > 0).all())
    p2 = int((d7.vs_best > 0).sum()) >= 3
    lines = ["# R5 grade (original level-band method), pre-registered", "",
             f"P1 (cheaper than NSAA on every dataset at 0.7): {'✓' if p1 else '✗'}; "
             f"P2 (cheaper than the best published method on >= 3 of 4 at 0.7): {'✓' if p2 else '✗'} "
             f"({int((d7.vs_best > 0).sum())}/4).", "",
             "| Dataset | CR | vs NSAA | Best published | vs best published |", "|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r.dataset} | {r.critical_ratio} | {r.vs_nsaa:+.1%} | {r.best_published} | {r.vs_best:+.1%} |")
    (OUT / "GRADE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if "--compute" in sys.argv:
        for ds in ("rossmann", "m5"):
            compute(ds)
    else:
        grade()
