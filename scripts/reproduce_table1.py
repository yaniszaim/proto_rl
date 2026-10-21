#!/usr/bin/env python
"""I0 acceptance check: regenerate the proposal's preliminary table from the package.

Development cells E1-S, E1-A, E1-M with ideal (regime-optimal) libraries and exact beliefs:
no control, averaging, stakes weighting, QMDP, MAP, Thompson, SIW (lambda = 0.5), the regime-known
oracle and the Bayes-optimal agent (belief DP). The earlier exploratory scripts in
proposal/brainstorm_checks/ produced (Bayes / averaging / MAP / SIW):
    E1-S: 3.85 / 13.83 / 4.02 / 3.94     E1-A: 18.3 / 46.5 / 18.9 / 19.0     E1-M: 3.30 / 3.34 / 3.35 / 3.35
New tapes differ, so agreement is expected within a few percent, not exactly.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from protorl.actors import FrozenLibraryPolicy
from protorl.envs import load_cells
from protorl.eval import make_tape, rollout
from protorl.references import solve_belief_dp, solve_regime_known
from protorl.utils import run_manifest, save_json

PREVIOUS = {"dev_E1-S": {"bayes": 3.85, "avg": 13.83, "map": 4.02, "siw": 3.94},
            "dev_E1-A": {"bayes": 18.3, "avg": 46.5, "map": 18.9, "siw": 19.0},
            "dev_E1-M": {"bayes": 3.30, "avg": 3.34, "map": 3.35, "siw": 3.35}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n = 300 if args.quick else args.n
    grid = dict(nx=61, n_belief=21, na=21, ne=8) if args.quick else dict(nx=201, n_belief=51, na=41, ne=12)
    cells = load_cells(ROOT / "configs" / "i1_cells.yaml")
    rows = []
    for name in ("dev_E1-S", "dev_E1-A", "dev_E1-M"):
        env = cells[name]
        sol = solve_regime_known(env)
        tape = make_tape(env, n, seed=10_001)
        res = {"cell": name}
        res["oracle"] = rollout(env, tape, sol.policy(), oracle=True, track_delays=False).mean
        res["bayes"] = rollout(env, tape, solve_belief_dp(env, xmax=5.0, **grid).policy(), track_delays=False).mean
        for rule, kw in [("none", {}), ("avg", {}), ("stakes", {}), ("qmdp", {}), ("map", {}),
                         ("thompson", {}), ("siw", {"lam": 0.5})]:
            res[rule] = rollout(env, tape, FrozenLibraryPolicy(sol, rule, **kw), track_delays=False).mean
        for k, v in PREVIOUS[name].items():
            res[f"{k}_previous"] = v
            res[f"{k}_rel_diff"] = (res[k] - v) / v
        rows.append(res)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    out = ROOT / "results" / "i0"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "table1_reproduction.csv", index=False)
    save_json(run_manifest(experiment="I0-table1", n=n, grid=grid, quick=args.quick), out / "manifest.json")
    worst = df[[c for c in df.columns if c.endswith("_rel_diff")]].abs().max().max()
    print(f"largest relative difference from the earlier exploratory numbers: {worst:.1%}")


if __name__ == "__main__":
    main()
