#!/usr/bin/env python
"""Diagnostic after B1: the A4 learning check (regime known, frozen A4 recipe) on the four passive
benchmark worlds, which A4 did not cover. It selects nothing; it locates the B1 control-world failure.

Usage:  python scripts/dev_a4_passive.py [--workers 8]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd

from protorl.envs import load_cells
from run_i4_learning_check import run_one

WORLDS, SEEDS = ["XS-E", "XS-U", "XO-E", "XO-U"], [0, 1, 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = ROOT / "results" / "dev_a4_passive"
    out.mkdir(parents=True, exist_ok=True)
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    from protorl.agents import TD3Config
    cfg = asdict(TD3Config())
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
    s = runs.groupby("world").rec.agg(["mean", "max"])
    lines = ["# Diagnostic: A4 learning check (regime known, frozen A4 recipe) on the passive benchmark worlds", "",
             "| World | Mean REC vs oracle (3 seeds) | Worst seed |", "|---|---|---|"]
    lines += [f"| {w} | {s.loc[w, 'mean']:+.2%} | {s.loc[w, 'max']:+.2%} |" for w in WORLDS]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
