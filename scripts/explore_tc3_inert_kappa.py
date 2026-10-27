#!/usr/bin/env python
"""Exploratory (development worlds only): SIW's information weight in three-regime worlds built like TC3b's Tb, where
a weak regime sits next to an inert one. Was Tb's kappa (set by the weak-inert pair) too large or too small?
Protocol: docs/decision_log.md (TC3b outcome; this sweep's entry). TC3b's test worlds are not used.

For each world: SIW's REC against the exact three-regime Bayes agent over an absolute kappa grid, and where TC3b's rule
(nu = 4 times the largest threshold over pairs that can turn off, inert pairs included) and the opposite-sign-only
alternative put kappa. Same dynamics, tape size and DP settings as TC3b.

Usage:  python scripts/explore_tc3_inert_kappa.py [--workers 2]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from protorl.eval import make_tape, rollout
from protorl.utils import run_manifest, save_json
from run_tc3b_three_regimes import N, SEED, bayes_costs, kappa_crit_turnoff, world

KAPPAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
NU = 4.0
# new development worlds like Tb: (strong gain, weak opposite gain, inert), stakes, noise
DEV_INERT = {"E1": ((0.45, -0.2, 0.0), (1.0, 2.0, 1.0), 0.25), "E2": ((0.5, -0.3, 0.0), (1.0, 1.0, 1.0), 0.25),
             "E3": ((0.4, -0.25, 0.0), (2.0, 1.0, 1.0), 0.25), "E4": ((0.6, -0.2, 0.0), (1.0, 3.0, 1.0), 0.3)}


def kappa_crit_opposite(env) -> float:
    s2 = float(np.mean(env.sigma_arr ** 2))
    th = [2 * s2 / ((gi - gj) ** 2 * env.a_max ** 2) for gi, gj in itertools.combinations(env.g, 2) if gi * gj < 0]
    return max(th) if th else 1.0


def task(name: str) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    env = world(name, DEV_INERT[name])
    tape, filt = make_tape(env, N, seed=SEED), ExactFilter(env)
    bayes, sol = bayes_costs(env, tape), solve_regime_known(env)
    k_rule, k_opp = NU * kappa_crit_turnoff(env), NU * kappa_crit_opposite(env)
    rows = []
    for kap in sorted(set(KAPPAS + [k_rule, k_opp])):
        c = rollout(env, tape, FrozenLibraryPolicy(sol, "siw", kappa=kap), filt=filt, track_delays=False).costs
        rows.append({"world": name, "kappa": kap, "rec": float((c - bayes).mean() / bayes.mean()),
                     "is_rule": bool(np.isclose(kap, k_rule)), "is_opposite_only": bool(np.isclose(kap, k_opp))})
    for rule in ("map", "stakes"):
        c = rollout(env, tape, FrozenLibraryPolicy(sol, rule), filt=filt, track_delays=False).costs
        rows.append({"world": name, "kappa": np.nan, "rule": rule, "rec": float((c - bayes).mean() / bayes.mean())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = ROOT / "results" / "tc3_inert_kappa_explore"
    (out / "done").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    todo = [w for w in DEV_INERT if not (out / "done" / f"{w}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed({pool.submit(task, w): w for w in todo}):
            rows = f.result()
            (out / "done" / f"{rows[0]['world']}.json").write_text(json.dumps(rows))
            print(f"[{time.time() - t0:5.0f}s] {rows[0]['world']} done", flush=True)
    df = pd.DataFrame([r for w in DEV_INERT for r in json.loads((out / "done" / f"{w}.json").read_text())])
    df.to_csv(out / "results.csv", index=False)
    siw = df[df.kappa.notna()]
    lines = ["# Exploratory: SIW's kappa in Tb-like development worlds (weak regime next to an inert one)", "",
             "REC of SIW by kappa (rows: worlds); TC3b's rule and the opposite-sign-only rule marked below", "", "```",
             (siw.pivot_table(index="world", columns="kappa", values="rec") * 100).round(1).to_string(), "```", ""]
    for w in DEV_INERT:
        d = siw[siw.world == w]
        best = d.loc[d.rec.idxmin()]
        r = d[d.is_rule].iloc[0]
        o = d[d.is_opposite_only].iloc[0]
        mp = df[(df.world == w) & (df.get("rule") == "map")].rec.iloc[0]
        lines.append(f"- {w}: best kappa {best.kappa:g} ({best.rec:+.1%}); TC3b rule kappa {r.kappa:.2f} ({r.rec:+.1%}); "
                     f"opposite-only kappa {o.kappa:.2f} ({o.rec:+.1%}); MAP {mp:+.1%}")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="TC3 inert-kappa exploration", kappas=KAPPAS, nu=NU, worlds=DEV_INERT,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
