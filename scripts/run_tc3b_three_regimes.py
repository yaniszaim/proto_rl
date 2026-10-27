#!/usr/bin/env python
"""TC3b: three regimes with a principled information weight, chosen on development worlds and tested on fresh ones.
Protocol: docs/decision_log.md (TC3b pre-registration).

TC3 showed SIW over-probing in worlds where two regimes push the same way: its kappa_crit took the largest two-regime
threshold over all pairs, including same-direction pairs whose blends never pass through an uninformative action and
so cannot turn off. Here kappa = nu * kappa_crit_turnoff, where kappa_crit_turnoff is the largest two-regime threshold
over the pairs that CAN turn off: gains of opposite sign, or one gain zero (an inert regime, whose own proposal is
uninformative; P6, P8, P11). nu is chosen on four development worlds (smallest worst-case REC; ties within 0.25 points
-> smallest mean REC) and the rule is tested on four fresh worlds. TC3's worlds are reported separately: an
exploratory sweep has already looked at them.

Usage:  python scripts/run_tc3b_three_regimes.py [--workers 4]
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

from protorl.envs import load_cells
from protorl.eval import make_tape, rollout
from protorl.utils import run_manifest, save_json

N, SEED, STAY = 4000, 10_001, 0.98
DP = dict(nx=151, n_simplex=20, na=31, ne=12)
NUS = [1.0, 2.0, 4.0, 8.0, 12.0]
H_U = 5.224489795918367
# name: (gains, stakes h, noise sigma)
DEV = {"D1": ((0.3, -0.4, 0.0), (1.0, 3.0, 1.0), 0.25), "D2": ((0.4, -0.3, 0.6), (2.0, 1.0, 1.0), 0.25),
       "D3": ((0.35, -0.5, -0.2), (1.0, 1.0, 4.0), 0.25), "D4": ((0.25, -0.25, 0.5), (1.0, 6.0, 1.0), 0.35)}
TEST = {"Ta": ((0.35, -0.35, 0.0), (1.0, 1.0, 3.0), 0.25), "Tb": ((0.5, -0.25, 0.0), (1.0, 2.0, 1.0), 0.25),
        "Tc": ((0.35, 0.7, -0.5), (1.0, 1.0, 2.0), 0.25), "Td": ((0.3, -0.3, -0.6), (2.0, 1.0, 1.0), 0.35)}
SEEN = {"M3-E": ((0.35, -0.35, 0.0), (1.0, 1.0, 1.0), 0.25), "M3-U": ((0.35, -0.35, 0.0), (1.0, H_U, 1.0), 0.25),
        "G3-E": ((0.35, -0.35, 0.7), (1.0, 1.0, 1.0), 0.25), "G3-U": ((0.35, -0.35, 0.7), (1.0, H_U, 2.0), 0.25)}
INERT = {"Ta", "Tb"}
MIRROR_INERT = {"Ta"}


def world(name: str, spec):
    g, h, sigma = spec
    q = (1 - STAY) / 2
    T = tuple(tuple(STAY if i == j else q for j in range(3)) for i in range(3))
    base = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")["AO-E"]
    return base.replace(name=name, g=g, d=(0.0, 0.0, 0.0), h=h, T=T, sigma=sigma)


def kappa_crit_turnoff(env) -> float:
    """Largest two-regime threshold (P6, dimensionless form) over the pairs whose blends can turn off."""
    s2 = float(np.mean(env.sigma_arr ** 2))
    th = [2 * s2 / ((gi - gj) ** 2 * env.a_max ** 2) for gi, gj in itertools.combinations(env.g, 2)
          if gi != gj and gi * gj <= 0]
    return max(th) if th else 1.0


def bayes_costs(env, tape):
    from protorl.references.belief_dp3 import solve_belief_dp3
    return rollout(env, tape, solve_belief_dp3(env, xmax=5.0, **DP).policy(), track_delays=False).costs


def task_dev(name: str) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    env = world(name, DEV[name])
    tape, filt = make_tape(env, N, seed=SEED), ExactFilter(env)
    bayes, sol, kc = bayes_costs(env, tape), solve_regime_known(env), kappa_crit_turnoff(env)
    rows = []
    for nu in NUS:
        c = rollout(env, tape, FrozenLibraryPolicy(sol, "siw", kappa=nu * kc), filt=filt, track_delays=False).costs
        rows.append({"world": name, "nu": nu, "kappa": nu * kc, "rec": float((c - bayes).mean() / bayes.mean())})
    return rows


def task_test(name: str, spec, nu: float) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    env = world(name, spec)
    tape, filt = make_tape(env, N, seed=SEED), ExactFilter(env)
    bayes, sol, kc = bayes_costs(env, tape), solve_regime_known(env), kappa_crit_turnoff(env)
    rows = []
    for rule in ["siw", "map", "avg", "stakes", "none"]:
        pol = FrozenLibraryPolicy(sol, rule, kappa=nu * kc if rule == "siw" else None)
        c = rollout(env, tape, pol, filt=filt, track_delays=False).costs
        rows.append({"world": name, "rule": rule, "rec": float((c - bayes).mean() / bayes.mean()), "kappa": nu * kc})
    return rows


def run_parallel(pool, tasks, path, t0):
    futs = {pool.submit(*args): key for key, args in tasks.items() if not path(key).exists()}
    for f in as_completed(futs):
        path(futs[f]).write_text(json.dumps(f.result()))
        print(f"[{time.time() - t0:5.0f}s] {futs[f]} done", flush=True)
    return [r for key in tasks for r in json.loads(path(key).read_text())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = ROOT / "results" / "tc3b_three_regimes"
    (out / "done").mkdir(parents=True, exist_ok=True)
    path = lambda key: out / "done" / f"{key}.json"
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        dev = pd.DataFrame(run_parallel(pool, {f"dev_{w}": (task_dev, w) for w in DEV}, path, t0))
        agg = dev.groupby("nu").rec.agg(["max", "mean"])
        best = agg["max"].min()
        nu = float(agg[agg["max"] <= best + 0.0025].sort_values("mean").index[0])
        print(f"chosen nu = {nu:g} (worst-case development REC {agg.loc[nu, 'max']:+.1%})", flush=True)
        tests = {f"test_{w}": (task_test, w, s, nu) for w, s in TEST.items()}
        tests.update({f"seen_{w}": (task_test, w, s, nu) for w, s in SEEN.items()})
        res = pd.DataFrame(run_parallel(pool, tests, path, t0))
    dev.to_csv(out / "development.csv", index=False)
    res.to_csv(out / "results.csv", index=False)
    rec = res.pivot(index="world", columns="rule", values="rec")
    test = rec.loc[list(TEST)]
    checks = pd.DataFrame([
        {"id": "siw_within_5pct_fresh_worlds", "pass": bool((test.siw <= 0.05).all()),
         "detail": ", ".join(f"{w} {v:+.1%}" for w, v in test.siw.items())},
        {"id": "map_trapped_by_inert_regime", "pass": bool(((test.loc[sorted(INERT), "map"] - test.loc[sorted(INERT), "siw"]) >= 0.05).all()),
         "detail": ", ".join(f"{w}: MAP {test.loc[w, 'map']:+.1%} vs SIW {test.loc[w, 'siw']:+.1%}" for w in sorted(INERT)) + " (needs a 5-point gap)"},
        {"id": "averaging_trapped_mirror_plus_inert", "pass": bool((test.loc[sorted(MIRROR_INERT), "avg"] >= 0.5).all()),
         "detail": ", ".join(f"{w} {test.loc[w, 'avg']:+.0%}" for w in sorted(MIRROR_INERT)) + " (needs >= +50%)"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines = ["# TC3b: three regimes with the turn-off-pair information weight (nu chosen on development worlds)", "",
             f"**Chosen on development worlds:** nu = {nu:g} (kappa = nu x kappa_crit over pairs that can turn off).", "",
             f"**Pre-registered (fresh worlds):** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "Development REC of SIW by nu (rows: worlds)", "", "```",
              (dev.pivot(index="world", columns="nu", values="rec") * 100).round(1).to_string(), "```",
              "", "REC by rule (fresh test worlds first; TC3's worlds were seen by an exploratory sweep)", "", "```",
              (rec.loc[list(TEST) + list(SEEN)] * 100).round(1).to_string(), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="TC3b", nus=NUS, chosen_nu=nu, dev=DEV, test=TEST, seen=SEEN, dp=DP, n=N, seed=SEED,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
