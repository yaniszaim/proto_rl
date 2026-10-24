#!/usr/bin/env python
"""E1 (L4), cheap part: robustness and limits with ideal libraries.
Protocol: docs/decision_log.md (E1 pre-registration).

  shift      frozen agents under shifted conditions: libraries, tracker and information weight built for the nominal
             world act in a shifted one (regime persistence, noise level, action gains), scored against the shifted
             world's own Bayes agent (the best agent that knows the shift)
  weight     SIW's sensitivity to its information weight: nu over a 16-fold range in the eight benchmark worlds,
             against the I2 Bayes runs
  cost       wall time per decision of each rule (4000 states)

Usage:  python scripts/run_e1_robustness.py [--workers 2] [--parts shift weight cost]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.utils import run_manifest, save_json
from run_b1_learned_libraries import kappa_crit

EVAL_SEED, N_EVAL, NU = 10_001, 4000, 12.0
BASE = dict(nx=201, n_belief=51, na=41, ne=12)
SHIFT_WORLDS = ["AO-E", "AO-U", "XO-U"]
SHIFTS = {"persistence 0.95": dict(T=((0.95, 0.05), (0.05, 0.95))), "persistence 0.995": dict(T=((0.995, 0.005), (0.005, 0.995))),
          "noise x0.5": "sigma*0.5", "noise x2": "sigma*2", "gains x0.8": "g*0.8", "gains x1.2": "g*1.2"}
RULES = ["siw", "avg", "stakes", "map"]
NUS = [3.0, 6.0, 12.0, 24.0, 48.0]
BENCH = ["AO-E", "AO-U", "XO-E", "XO-U", "XS-E", "XS-U", "AS-E", "AS-U"]


def shifted(env: SwitchingLQ, spec) -> SwitchingLQ:
    if isinstance(spec, dict):
        return env.replace(**spec)
    field, factor = spec.split("*")
    if field == "sigma":
        return env.replace(sigma=env.sigma * float(factor))
    return env.replace(g=tuple(v * float(factor) for v in env.g))


def task_shift(world: str, label: str, nominal_dict: dict, true_dict: dict) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_belief_dp, solve_regime_known
    nominal, true = SwitchingLQ.from_dict(nominal_dict), SwitchingLQ.from_dict(true_dict)
    tape = make_tape(true, N_EVAL, seed=EVAL_SEED)
    bayes = rollout(true, tape, solve_belief_dp(true, xmax=5.0, **BASE).policy(), track_delays=False).costs.mean()
    sol = solve_regime_known(nominal)
    rows = []
    for rule in RULES:
        pol = FrozenLibraryPolicy(sol, rule, kappa=NU * kappa_crit(nominal) if rule == "siw" else None)
        c = rollout(true, tape, pol, filt=ExactFilter(nominal), track_delays=False).costs.mean()
        rows.append({"world": world, "shift": label, "rule": rule, "rec": (c - bayes) / bayes})
    return rows


def task_weight(world: str, env_dict: dict, nu: float) -> dict:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.references import solve_regime_known
    env = SwitchingLQ.from_dict(env_dict)
    c = rollout(env, make_tape(env, N_EVAL, seed=EVAL_SEED), FrozenLibraryPolicy(solve_regime_known(env), "siw",
                kappa=nu * kappa_crit(env)), track_delays=False).costs
    b = np.load(ROOT / "results" / "i2" / "episodes" / "main" / f"{world}__bayes.npy")
    return {"world": world, "nu": nu, "rec": float((c - b).mean() / b.mean())}


def compute_cost(env: SwitchingLQ) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.references import solve_regime_known
    sol, rng = solve_regime_known(env), np.random.default_rng(0)
    x, b1 = rng.normal(0, 1, N_EVAL), rng.uniform(0, 1, N_EVAL)
    b = np.stack([b1, 1 - b1], 1)
    rows = []
    for rule in RULES:
        pol = FrozenLibraryPolicy(sol, rule, kappa=NU * kappa_crit(env) if rule == "siw" else None)
        pol(0, x, b)
        t0 = time.perf_counter()
        for t in range(5):
            pol(t, x, b)
        rows.append({"rule": rule, "microseconds_per_decision": (time.perf_counter() - t0) / (5 * N_EVAL) * 1e6})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--parts", nargs="+", default=["shift", "weight", "cost"])
    args = ap.parse_args()
    out = ROOT / "results" / "e1"
    out.mkdir(parents=True, exist_ok=True)
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    t0, lines = time.time(), ["# E1 (cheap part): robustness and limits with ideal libraries", ""]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if "shift" in args.parts:
            futs = [pool.submit(task_shift, w, lab, cells[w].to_dict(), shifted(cells[w], spec).to_dict())
                    for w in SHIFT_WORLDS for lab, spec in SHIFTS.items()]
            sh = pd.DataFrame([r for f in futs for r in f.result()])
            sh.to_csv(out / "shift.csv", index=False)
            piv = sh.pivot_table(index=["world", "shift"], columns="rule", values="rec")[RULES]
            n_ok = int(sum(piv.loc[w].siw.lt(piv.loc[w].avg).sum() for w in ("AO-E", "AO-U")))
            lines += ["## Frozen agents under shifted conditions",
                      "Nominal libraries, tracker and weight; REC against the shifted world's own Bayes agent. "
                      f"Pre-registered: SIW below averaging under every shift in AO-E and AO-U -> {n_ok}/12 "
                      f"(**{'MET' if n_ok == 12 else 'NOT MET'}**).", "",
                      "| World | Shift | SIW | Averaging | Stakes | MAP |", "|---|---|---|---|---|---|"]
            lines += [f"| {w} | {s} | " + " | ".join(f"{v:+.1%}" for v in r) + " |" for (w, s), r in piv.iterrows()]
            lines += [""]
            print(f"[{time.time() - t0:5.0f}s] shift done", flush=True)
        if "weight" in args.parts:
            futs = [pool.submit(task_weight, w, cells[w].to_dict(), nu) for w in BENCH for nu in NUS]
            wt = pd.DataFrame([f.result() for f in futs])
            wt.to_csv(out / "weight.csv", index=False)
            piv = wt.pivot_table(index="world", columns="nu", values="rec").reindex(BENCH)
            worst = piv.max()
            lines += ["## SIW's information weight (kappa = nu x kappa_crit), ideal libraries, REC vs I2's Bayes runs",
                      f"Pre-registered: worst-case REC within 5 points of the chosen nu = 12's for every nu from 6 to 24 -> "
                      f"**{'MET' if all(worst[n] <= worst[12.0] + 0.05 for n in (6.0, 12.0, 24.0)) else 'NOT MET'}**.", "",
                      "| World | " + " | ".join(f"nu {n:g}" for n in NUS) + " |", "|---|" + "---|" * len(NUS)]
            lines += [f"| {w} | " + " | ".join(f"{v:+.1%}" for v in r) + " |" for w, r in piv.iterrows()]
            lines += [f"| worst | " + " | ".join(f"{v:+.1%}" for v in worst) + " |", ""]
            print(f"[{time.time() - t0:5.0f}s] weight done", flush=True)
    if "cost" in args.parts:
        cc = pd.DataFrame(compute_cost(cells["AO-E"]))
        cc.to_csv(out / "compute_cost.csv", index=False)
        lines += ["## Compute cost per decision (AO-E, 4000 states, one CPU thread)", "",
                  "| Rule | Microseconds per decision |", "|---|---|"]
        lines += [f"| {r.rule} | {r.microseconds_per_decision:.1f} |" for r in cc.itertuples()]
    save_json(run_manifest(experiment="E1", parts=args.parts, nu=NU, shifts=list(SHIFTS), wall_seconds=time.time() - t0),
              out / "manifest.json")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
