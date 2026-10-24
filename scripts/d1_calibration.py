#!/usr/bin/env python
"""D1 design calibration (before any rule comparison): is knowing the demand regime worth something, and are the exact
references accurate?

For candidate inventory worlds this computes only (a) the regime-known oracle and the best regime-blind base-stock
policy (one level for all periods, chosen by grid search on the calibration tape), whose gap is the value of knowing
the regime, and (b) the Bayes DP's value on its default grid and on a refined grid. No combination rule is evaluated,
so the worlds cannot be chosen by how the rules compare.

Usage:  python scripts/d1_calibration.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from protorl.envs.inventory import InventorySwitching, inventory_rollout, make_inventory_tape
from protorl.references.inventory_dp import solve_inventory_bayes, solve_inventory_regime_known
from protorl.utils import run_manifest, save_json

CAL_SEED, N = 31, 2000                                       # calibration tape; D1's tapes use other seeds
BASE = InventorySwitching(name="base", mu=(5.0, 10.0), sd=(1.5, 3.0), h=1.0, horizon=60)
CANDIDATES = {f"p{p:g}_stay{s:g}": BASE.replace(name=f"p{p:g}_stay{s:g}", p=float(p), T=((s, 1 - s), (1 - s, s)))
              for p in (1, 3, 9) for s in (0.9, 0.95)}


def main() -> None:
    out = ROOT / "results" / "d1_calibration"
    out.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    for name, env in CANDIDATES.items():
        tape = make_inventory_tape(env, N, seed=CAL_SEED)
        sol = solve_inventory_regime_known(env)
        oracle = inventory_rollout(env, tape, lambda t, y, b, z: sol.levels(t, y)[np.arange(len(y)), z], oracle=True).mean()
        blind = min(inventory_rollout(env, tape, lambda t, y, b, S=S: np.full(len(y), S)).mean()
                    for S in np.arange(4.0, 22.01, 0.25))
        bay = solve_inventory_bayes(env)
        fine = solve_inventory_bayes(env, step=0.125, n_belief=101)
        y0 = np.linspace(env.y0_low, env.y0_high, 201)
        b0 = np.full(len(y0), env.initial_belief()[1])
        v, vf = bay.value(0, y0, b0).mean(), fine.value(0, y0, b0).mean()
        bayes = inventory_rollout(env, tape, bay.policy()).mean()
        rows.append({"world": name, "p": env.p, "stay": env.T[0][0], "oracle": oracle, "bayes": bayes, "blind": blind,
                     "value_of_regime_knowledge": (blind - oracle) / oracle, "bayes_gap_to_oracle": (bayes - oracle) / oracle,
                     "dp_value": v, "dp_value_fine_grid": vf, "dp_grid_change": (vf - v) / v, "dp_seconds": bay.seconds})
        print(f"[{time.time() - t0:5.0f}s] {name}: oracle {oracle:.2f}  Bayes {bayes:.2f}  blind {blind:.2f}  "
              f"value of knowing the regime {(blind - oracle) / oracle:+.1%}  grid change {(vf - v) / v:+.2%}", flush=True)
    pd.DataFrame(rows).to_csv(out / "calibration.csv", index=False)
    save_json(run_manifest(experiment="d1_calibration", seed=CAL_SEED, n=N, base=BASE.to_dict(), wall_seconds=time.time() - t0),
              out / "manifest.json")


if __name__ == "__main__":
    main()
