#!/usr/bin/env python
"""TC3 (plan items B3 and M1): three regimes. Do the rule rankings and the turn-off prediction carry over from two
regimes, with SIW extended to R > 2 (actors/rules.py: combine_siw_multi) and an exact three-regime Bayes agent
(references/belief_dp3.py)? Protocol: docs/decision_log.md (TC3 pre-registration).

Worlds share AO's dynamics (A = 0.92, rho = 0.05, sigma = 0.25, 200 steps, actions in [-1, 1]); the regime stays with
probability 0.98 and otherwise moves to either other regime with equal probability:
  M3-E   gains (+0.35, -0.35, 0): a mirror pair plus an inert regime, equal stakes
  M3-U   the same with unequal stakes, h = (1, 5.22, 1)
  G3-E   gains (+0.35, -0.35, +0.7): the third regime pushes the same way as the first, harder; equal stakes
  G3-U   the same with h = (1, 5.22, 2)
Ideal libraries (the regime-known controllers), exact tracker. SIW's information weight kappa = 12 kappa_crit with
kappa_crit the largest two-regime threshold over the pairs of regimes (the hardest pair to tell apart).

Usage:  python scripts/run_tc3_three_regimes.py [--workers 4]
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

import numpy as np
import pandas as pd

from protorl.envs import load_cells
from protorl.eval import make_tape, rollout
from protorl.utils import run_manifest, save_json

N, SEED, NU = 4000, 10_001, 12.0
DP = dict(nx=151, n_simplex=20, na=31, ne=12)
DP_FINE = dict(nx=151, n_simplex=30, na=31, ne=12)
WORLDS = {"M3-E": ((0.35, -0.35, 0.0), (1.0, 1.0, 1.0)), "M3-U": ((0.35, -0.35, 0.0), (1.0, 5.224489795918367, 1.0)),
          "G3-E": ((0.35, -0.35, 0.7), (1.0, 1.0, 1.0)), "G3-U": ((0.35, -0.35, 0.7), (1.0, 5.224489795918367, 2.0))}
RULES = ["siw", "map", "avg", "stakes", "none"]
STAY = 0.98


def world(name: str):
    g, h = WORLDS[name]
    q = (1 - STAY) / 2
    T = tuple(tuple(STAY if i == j else q for j in range(3)) for i in range(3))
    base = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")["AO-E"]
    return base.replace(name=name, g=g, d=(0.0, 0.0, 0.0), h=h, T=T)


def kappa_crit3(env) -> float:
    """The largest two-regime threshold (P6, dimensionless form) over the pairs of regimes with different gains."""
    s2 = float(np.mean(env.sigma_arr ** 2))
    th = [2 * s2 / ((gi - gj) ** 2 * env.a_max ** 2) for gi, gj in itertools.combinations(env.g, 2) if gi != gj]
    return max(th) if th else 1.0


def task(name: str, fine: bool = False) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    from protorl.references.belief_dp3 import solve_belief_dp3
    env = world(name)
    tape, filt = make_tape(env, N, seed=SEED), ExactFilter(env)
    dp = solve_belief_dp3(env, xmax=5.0, **(DP_FINE if fine else DP))
    bayes = rollout(env, tape, dp.policy(), track_delays=False).costs
    if fine:
        return [{"world": name, "rule": "bayes_fine_grid", "cost": float(bayes.mean()), "dp_secs": dp.secs}]
    sol = solve_regime_known(env)
    rows = [{"world": name, "rule": "bayes", "cost": float(bayes.mean()), "rec": 0.0, "dp_secs": dp.secs}]
    for rule in RULES:
        pol = FrozenLibraryPolicy(sol, rule, kappa=NU * kappa_crit3(env) if rule == "siw" else None)
        c = rollout(env, tape, pol, filt=filt, track_delays=False).costs
        rows.append({"world": name, "rule": rule, "cost": float(c.mean()), "rec": float((c - bayes).mean() / bayes.mean())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = ROOT / "results" / "tc3_three_regimes"
    (out / "done").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(w, False) for w in WORLDS] + [("M3-U", True)]
    path = lambda w, fine: out / "done" / f"{w}{'_fine' if fine else ''}.json"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(task, w, f): (w, f) for w, f in jobs if not path(w, f).exists()}
        for fu in as_completed(futs):
            path(*futs[fu]).write_text(json.dumps(fu.result()))
            print(f"[{time.time() - t0:5.0f}s] {futs[fu]} done", flush=True)
    df = pd.DataFrame([r for w, f in jobs for r in json.loads(path(w, f).read_text())])
    df.to_csv(out / "results.csv", index=False)
    rec = df[df.rule.isin(RULES)].pivot(index="world", columns="rule", values="rec").reindex(list(WORLDS))
    coarse = df[(df.world == "M3-U") & (df.rule == "bayes")].cost.iloc[0]
    fine = df[df.rule == "bayes_fine_grid"].cost.iloc[0]
    checks = pd.DataFrame([
        {"id": "siw_within_5pct_of_bayes", "pass": bool((rec.siw <= 0.05).all()),
         "detail": ", ".join(f"{w} {v:+.1%}" for w, v in rec.siw.items())},
        {"id": "averaging_trapped_mirror_plus_inert", "pass": bool((rec.loc[["M3-E", "M3-U"], "avg"] >= 0.5).all()),
         "detail": ", ".join(f"{w} {rec.loc[w, 'avg']:+.0%}" for w in ["M3-E", "M3-U"]) + " (needs >= +50%)"},
        {"id": "map_loses_with_unequal_stakes", "pass": bool(((rec.loc[["M3-U", "G3-U"], "map"] - rec.loc[["M3-U", "G3-U"], "siw"]) >= 0.05).all()),
         "detail": ", ".join(f"{w}: MAP {rec.loc[w, 'map']:+.1%} vs SIW {rec.loc[w, 'siw']:+.1%}" for w in ["M3-U", "G3-U"]) + " (needs a 5-point gap)"},
        {"id": "simplex_grid_accurate", "pass": bool(abs(fine - coarse) / fine <= 0.01),
         "detail": f"M3-U Bayes cost {coarse:.4f} (20 divisions) vs {fine:.4f} (30 divisions): {(coarse - fine) / fine:+.2%} (needs within 1%)"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines = ["# TC3: three regimes (ideal libraries, exact three-regime Bayes agent)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "REC against the Bayes agent (rows: worlds; columns: rules)", "", "```", (rec * 100).round(1).to_string(), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="TC3", worlds={k: list(map(list, v)) for k, v in WORLDS.items()}, dp=DP, dp_fine=DP_FINE,
                           n=N, seed=SEED, wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
