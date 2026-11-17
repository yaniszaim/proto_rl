"""Audit checks of 2026-11-16 (docs/decision_log.md): recompute, from the stored per-series and per-seed files and without
the graders, the numbers behind three headline claims, and stress them.

  r12     the censored newsvendor at critical ratio 0.95 (results/r12): the primary comparison recomputed; ours (level
          speed chosen on the first halves) against the baseline variant that is best on the SCORED halves (hindsight for
          the baselines only); ours at its WORST level speed against the baseline chosen on the first halves; the number
          of baseline variants.
  cheetah the hard HalfCheetah world (results/a5/x3b/runs.csv): the rule that needs no selection and no velocity model
          (the stakes blend, kappa = 0) against SIW, whose kappa is chosen on development episodes.
  hedge   X9's confirmation records (results/x9): in-sample against test CVaR5 for every arm.

Read-only. Usage:  /opt/anaconda3/bin/python scripts/audit_checks.py [r12] [cheetah] [hedge]
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)
PANELS = ("rossmann", "owid_countries", "m5", "m5_item_state", "m5_store_dept")


def r12(cr: float = 0.95) -> None:
    print(f"R12 at critical ratio {cr} (+ = ours cheaper; costs summed over series on the second halves)")
    print(f"{'panel':<16} {'variants':>8} {'primary':>9} {'vs best-on-scored-half':>23} {'worst alpha':>12}  choices")
    for p in PANELS:
        b = pd.read_csv(ROOT / "results/r12" / p / f"baselines_cr{cr}.csv").set_index("id")
        B1 = b[[c for c in b if c.endswith("|h1")]].rename(columns=lambda c: c[:-3])
        B2 = b[[c for c in b if c.endswith("|h2")]].rename(columns=lambda c: c[:-3])
        o = {a: pd.read_csv(ROOT / "results/r12" / p / f"k4_cr{cr}_a{a}.csv").set_index("id").loc[b.index] for a in ALPHAS}
        a_star = min(ALPHAS, key=lambda a: o[a].h1.sum())            # ours: chosen on the first halves
        b_star = B1.sum().idxmin()                                   # baseline: chosen on the first halves
        ours = o[a_star].h2.sum()
        primary = 1 - ours / B2[b_star].sum()
        stress = 1 - ours / B2.sum().min()                           # baseline: the best variant on the scored halves
        a_worst = max(ALPHAS, key=lambda a: o[a].h2.sum())           # ours: the worst level speed on the scored halves
        worst = 1 - o[a_worst].h2.sum() / B2[b_star].sum()
        print(f"{p:<16} {B1.shape[1]:>8} {primary:>+9.2%} {stress:>+23.2%} {worst:>+12.2%}  "
              f"alpha {a_star} / {b_star} / best on scored half {B2.sum().idxmin()} / worst alpha {a_worst}")


def cheetah() -> None:
    d = pd.read_csv(ROOT / "results/a5/x3b/runs.csv")
    hard = d[(d.sigma == 10) & (d["lambda"] == 8) & (d.costly == 1.0)]
    print("HalfCheetah, hard world (signal noise 10, stakes ratio 8, the costly mistake in regime 1), test seeds",
          sorted(int(s) for s in hard.seed.unique()))
    print(hard.groupby("agent")["return"].mean().sort_values(ascending=False).round(0).to_string())
    siw = hard[hard.agent == "siw"]                                  # three fits of the velocity model per seed
    print("SIW by velocity-model fit:", siw.groupby("refit")["return"].mean().round(0).to_dict())
    w = hard.pivot_table(index="seed", columns="agent", values="return")   # SIW: mean over the three fits
    diff = (w["siw"] - w["stakes"]).values
    rng = np.random.default_rng(0)
    bs = rng.choice(diff, (10000, len(diff))).mean(1)
    print(f"SIW - stakes blend: {diff.mean():+.0f} [{np.quantile(bs, .025):+.0f}, {np.quantile(bs, .975):+.0f}] "
          f"(seed bootstrap), per seed {np.round(diff).astype(int).tolist()}")
    print("kappa chosen on development episodes (seed x fit):", siw.kappa.value_counts().sort_index().to_dict())
    for other in ("avg", "map", "map_stakes"):
        g = (w["stakes"] - w[other]).values
        print(f"stakes blend - {other}: {g.mean():+.0f}, better on {(g > 0).sum()}/{len(g)} seeds")


def hedge() -> None:
    rows = []
    for f in sorted(glob.glob(str(ROOT / "results/x9/runs/confirm_*.json"))):
        r = json.load(open(f))
        if "in_cvar05" in r and "test_cvar05" in r:
            rows.append({"arm": Path(f).stem.split("_s")[0].replace("confirm_SV_", ""), "seed": r.get("seed"),
                         "in": r["in_cvar05"], "test": r["test_cvar05"]})
    if not rows:
        print("no X9 confirmation records with in-sample and test CVaR5 found")
        return
    d = pd.DataFrame(rows).groupby("arm").agg(n=("seed", "count"), in_sample=("in", "mean"), test=("test", "mean"))
    d["test worse by"] = (d.test / d.in_sample - 1).map("{:+.1%}".format)
    print("X9 confirmation (SV, seeds 3-12, test worlds 71-80): CVaR5, seed means")
    print(d.round(5).to_string())


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["r12", "cheetah", "hedge"]):
        {"r12": r12, "cheetah": cheetah, "hedge": hedge}[name]()
        print()
