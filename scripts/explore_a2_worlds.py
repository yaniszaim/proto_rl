#!/usr/bin/env python
"""Exploratory (A2 development, seed 0): which Ant worlds separate the rules? Protocol: docs/decision_log.md (A2
development outcome and this sweep's entry).

The seed-0 direction libraries (results/a2_dev) are scored by run_a2_ant.task_rules in variants of the four-direction
world: direction-signal noise sigma in {1, 5, 10} x stakes in {equal, running +x costs 8x when the direction is -x}.
Chooses the 'hard' Ant world for A2's frozen protocol.

Usage:  python scripts/explore_a2_worlds.py [--workers 3]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd
import yaml

from protorl.utils import run_manifest, save_json

SIGMAS = [1.0, 5.0, 10.0]
STAKES = {"equal": [1.0, 1.0, 1.0, 1.0], "minus_x_costly": [1.0, 8.0, 1.0, 1.0]}


def task(sigma: float, stakes: str, proto: dict, out: str) -> list[dict]:
    from run_a2_ant import task_rules
    p = copy.deepcopy(proto)
    p["world"].update(sigma=sigma, wrong_way=STAKES[stakes])
    sub = Path(out) / f"s{sigma:g}_{stakes}"
    for d in ("models", "episodes", "done"):
        (sub / d).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "results" / "a2_dev" / "models").glob("cases_r*_s0.pt"):
        dst = sub / "models" / f.name
        if not dst.exists():
            shutil.copy(f, dst)
    rows = task_rules(0, p, str(sub))
    return [{**r, "sigma": sigma, "stakes": stakes} for r in rows if r["agent"] != "_meta"] + \
           [{"agent": "_kappa", "return": r["kappa"], "sigma": sigma, "stakes": stakes} for r in rows if r["agent"] == "_meta"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    proto = yaml.safe_load(open(ROOT / "configs" / "a2_ant_protocol.yaml"))
    out = ROOT / "results" / "a2_worlds_explore"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(s, k) for s in SIGMAS for k in STAKES if not (out / f"s{s:g}_{k}" / "done" / "rules_s0.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed({pool.submit(task, s, k, proto, str(out)): (s, k) for s, k in jobs}):
            print(f"[{time.time() - t0:5.0f}s] world {f.result()[0]['sigma']:g} {f.result()[0]['stakes']} done", flush=True)
    rows = []
    for s in SIGMAS:
        for k in STAKES:
            for r in json.loads((out / f"s{s:g}_{k}" / "done" / "rules_s0.json").read_text()):
                rows.append({"sigma": s, "stakes": k, "agent": r["agent"], "return": r.get("return"),
                             "kappa": r.get("kappa")})
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    piv = df[df.agent != "_meta"].pivot_table(index=["sigma", "stakes"], columns="agent", values="return")
    kap = df[df.agent == "_meta"].set_index(["sigma", "stakes"]).kappa
    lines = ["# Exploratory: Ant worlds (seed-0 libraries; 20 test episodes)", "", "```", piv.round(0).to_string(), "```", "",
             "kappa chosen on development episodes:", "", "```", kap.to_string(), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="A2 worlds exploration", sigmas=SIGMAS, stakes=STAKES, wall_seconds=time.time() - t0),
              out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
