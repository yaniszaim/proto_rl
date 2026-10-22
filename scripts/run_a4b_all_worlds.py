#!/usr/bin/env python
"""A4b: the A4 learning check with recipe R1 (case refresh) in all eight benchmark worlds.

Regime known (condition Z), K = 8 cases per regime, temperature 0.25, cases re-drawn from the last 20k
visited states at 40k, 80k and 120k steps; seeds 0-2. Pre-registered pass (decision log, 2026-10-22):
mean REC against the regime-known oracle <= 5% in every world. Exit code 0 on pass, 3 otherwise
(B1b starts only on a pass).

Usage:  python scripts/run_a4b_all_worlds.py [--workers 8]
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

WORLDS = ["AO-E", "AO-U", "AS-E", "AS-U", "XO-E", "XO-U", "XS-E", "XS-U"]
SEEDS, REFRESH = [0, 1, 2], (40_000, 80_000, 120_000)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = ROOT / "results" / "a4b"
    out.mkdir(parents=True, exist_ok=True)
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    from protorl.agents import TD3Config
    cfg = asdict(replace(TD3Config(), refresh_steps=REFRESH))
    t0, rows, cases = time.time(), [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, w, cells[w].to_dict(), "proto", 8, 0.25, s, cfg, 4000, str(out), "z")
                for w in WORLDS for s in SEEDS]
        for f in futs:
            r = f.result()
            rows.append(r["row"]); cases += r["cases"]
            print(f"[{time.time() - t0:6.0f}s] {r['row']['world']} seed {r['row']['seed']}: REC vs oracle {r['row']['rec']:+.2%}",
                  flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    pd.DataFrame(cases).to_csv(out / "cases.csv", index=False)
    s = runs.groupby("world").rec.agg(["mean", "max"]).reindex(WORLDS)
    passed = bool((s["mean"] <= 0.05).all())
    save_json(run_manifest(experiment="A4b", refresh_steps=list(REFRESH), seeds=SEEDS, passed=passed,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    lines = ["# A4b: learning check with case refresh (recipe R1), regime known, all eight worlds", "",
             f"**Pre-registered pass:** mean REC vs oracle <= 5% in every world -> **{'PASS' if passed else 'FAIL'}**.", "",
             "| World | Mean REC vs oracle (3 seeds) | Worst seed | A4 recipe (no refresh), for reference |",
             "|---|---|---|---|"]
    ref = {}
    for f in (ROOT / "results" / "i4" / "summary.csv", ROOT / "results" / "dev_a4_passive" / "runs.csv"):
        if f.exists():
            d = pd.read_csv(f)
            if "rec_mean" in d:
                d = d[(d.kind == "proto") & (d.K == 8)]
                ref.update(dict(zip(d.world, d.rec_mean)))
            else:
                ref.update(d.groupby("world").rec.mean().to_dict())
    for w in WORLDS:
        r0 = f"{ref[w]:+.2%}" if w in ref else ""
        lines.append(f"| {w} | {s.loc[w, 'mean']:+.2%} | {s.loc[w, 'max']:+.2%} | {r0} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s; {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 3)


if __name__ == "__main__":
    main()
