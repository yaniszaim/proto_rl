#!/usr/bin/env python
"""Development diagnostic (after the passive learning check): which recipe fixes learning in passive,
low-noise worlds? Development worlds only; nothing here is a benchmark result. Selection rule: decision log.

Condition Z (regime known), as in A4: K = 8 cases per regime, temperature 0.25, TD3 defaults.
Recipes:  R0  K = 8, cases from warm-up states (the A4/B1 recipe)     R1  K = 8, cases re-drawn at 40k/80k/120k
          R2  K = 16, no refresh                                     R3  K = 16, cases re-drawn at 40k/80k/120k
Worlds:   dev_X-S2, dev_X-S2U, dev_X-O2 (passive, low noise) for every recipe; dev_E1-S and dev_E1-A for R2 and R3
          (no-harm check; R0 and R1 there come from results/dev_case_refresh). Seeds 0 and 1.
Score:    REC against the regime-known oracle on the shared tape (seed 10001, N = 4000).

Usage:  python scripts/dev_case_refresh.py [--workers 8]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd

from protorl.envs import load_cells
from protorl.utils import run_manifest, save_json
from run_i4_learning_check import run_one

RECIPES = {"R0": (8, ()), "R1": (8, (40_000, 80_000, 120_000)), "R2": (16, ()), "R3": (16, (40_000, 80_000, 120_000))}
WORLDS_PASSIVE = ["dev_X-S2", "dev_X-S2U", "dev_X-O2"]
WORLDS_ACTION = ["dev_E1-S", "dev_E1-A"]
SEEDS = [0, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "dev_recipe_passive"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = {**load_cells(ROOT / "configs" / "i1_cells_frozen.yaml"),
             **load_cells(ROOT / "configs" / "dev_cells_passive.yaml")}
    from protorl.agents import TD3Config
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = []
        for recipe, (K, steps) in RECIPES.items():
            cfg = asdict(replace(TD3Config(), refresh_steps=steps))
            worlds = WORLDS_PASSIVE + (WORLDS_ACTION if K == 16 else [])
            for w in worlds:
                for s in SEEDS:
                    futs.append((recipe, pool.submit(run_one, w, cells[w].to_dict(), "proto", K, 0.25, s, cfg, 4000,
                                                     str(out), recipe)))
        for recipe, f in futs:
            r = f.result()
            rows.append({"recipe": recipe, **r["row"]})
            print(f"[{time.time() - t0:6.0f}s] {recipe:8s} {r['row']['world']:9s} seed {r['row']['seed']}: "
                  f"REC vs oracle {r['row']['rec']:+.2%}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    summ = runs.groupby(["world", "recipe"]).rec.agg(["mean", "max"]).unstack("recipe")
    save_json(run_manifest(experiment="dev_recipe_passive", recipes={k: [v[0], list(v[1])] for k, v in RECIPES.items()},
                           wall_seconds=time.time() - t0), out / "manifest.json")
    lines = ["# Development diagnostic: learning recipes in passive, low-noise worlds (regime known)", "",
             "REC against the regime-known oracle, mean over 2 seeds (worst seed in brackets). Development worlds only.",
             "R0 = K 8 no refresh (A4 recipe); R1 = K 8 with refresh; R2 = K 16; R3 = K 16 with refresh.", "",
             "| World | R0 | R1 | R2 | R3 |", "|---|---|---|---|---|"]
    for w in WORLDS_PASSIVE + WORLDS_ACTION:
        cells_ = [f"{summ.loc[w, ('mean', r)]:+.1%} [{summ.loc[w, ('max', r)]:+.1%}]" if ('mean', r) in summ.columns
                  and not pd.isna(summ.loc[w, ('mean', r)]) else "(previous diagnostic)" for r in RECIPES]
        lines.append(f"| {w} | " + " | ".join(cells_) + " |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
