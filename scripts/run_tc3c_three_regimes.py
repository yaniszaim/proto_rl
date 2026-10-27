#!/usr/bin/env python
"""TC3c: three regimes, an information weight with separate scales for turn-offs and for inert regimes (P6(b)),
chosen on development worlds and tested on fresh ones. Protocol: docs/decision_log.md (TC3c pre-registration).

P6(b): only pairs of regimes whose recommendations have opposite signs produce genuine turn-offs, with the pair's
two-regime threshold kappa_opp = 2 sigma^2 / ((g_i - g_j)^2 a_max^2); there SIW needs a margin above the threshold. An
inert regime (gain 0) instead creates a slow region: with kappa = nu * kappa_inert, kappa_inert = 2 sigma^2 / (g_i^2
a_max^2), SIW jumps to an active regime's action once that regime's probability exceeds about 1 / nu. TC3b used one
multiplier for both (nu = 4) and over-probed in worlds with a weak regime next to an inert one (TC3b's Tb; the
exploratory sweep in Tb-like development worlds put the best kappa at 2-4). Here
    kappa = max(nu_t * kappa_opp, nu_s * kappa_inert),
with (nu_t, nu_s) chosen on eight development worlds (TC3b's D1-D4 and the sweep's E1-E4) by the smallest worst-case
REC (ties within 0.25 points -> the smallest mean REC), then tested on four fresh worlds. TC3's and TC3b's worlds are
reported separately (seen before).

Usage:  python scripts/run_tc3c_three_regimes.py [--workers 4]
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
from explore_tc3_inert_kappa import DEV_INERT
from run_tc3b_three_regimes import DEV as DEV_B, N, SEED, SEEN as SEEN_A, TEST as TEST_B, bayes_costs, kappa_crit_turnoff, world

NU_T = [2.0, 4.0, 8.0]
NU_S = [0.5, 1.0, 2.0]
DEV = {**DEV_B, **DEV_INERT}
TEST = {"Te": ((0.4, -0.2, 0.0), (1.0, 1.0, 2.0), 0.25), "Tf": ((0.3, -0.3, 0.0), (2.0, 1.0, 1.0), 0.3),
        "Tg": ((0.5, -0.35, 0.25), (1.0, 2.0, 1.0), 0.25), "Th": ((0.55, -0.15, 0.0), (1.0, 1.0, 1.0), 0.25)}
SEEN = {**SEEN_A, **TEST_B}
WEAK_INERT = ["Te", "Th"]
INERT = ["Te", "Tf", "Th"]


def kappa_parts(env) -> tuple[float, float]:
    """(kappa_opp, kappa_inert): the largest two-regime threshold over opposite-sign pairs, and over (active, inert) pairs
    (0 when there is no such pair)."""
    s2, a2 = float(np.mean(env.sigma_arr ** 2)), env.a_max ** 2
    g = list(env.g)
    opp = [2 * s2 / ((gi - gj) ** 2 * a2) for gi, gj in itertools.combinations(g, 2) if gi * gj < 0]
    inert = [2 * s2 / (gi ** 2 * a2) for gi in g if gi != 0] if any(x == 0 for x in g) else []
    return (max(opp) if opp else 0.0), (max(inert) if inert else 0.0)


def kappa_rule(env, nu_t: float, nu_s: float) -> float:
    ko, ki = kappa_parts(env)
    k = max(nu_t * ko, nu_s * ki)
    return k if k > 0 else 1.0


def task_dev(name: str) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    env = world(name, DEV[name])
    tape, filt = make_tape(env, N, seed=SEED), ExactFilter(env)
    bayes, sol = bayes_costs(env, tape), solve_regime_known(env)
    cache, rows = {}, []
    for nu_t, nu_s in itertools.product(NU_T, NU_S):
        kap = kappa_rule(env, nu_t, nu_s)
        key = round(kap, 9)
        if key not in cache:
            c = rollout(env, tape, FrozenLibraryPolicy(sol, "siw", kappa=kap), filt=filt, track_delays=False).costs
            cache[key] = float((c - bayes).mean() / bayes.mean())
        rows.append({"world": name, "nu_t": nu_t, "nu_s": nu_s, "kappa": kap, "rec": cache[key]})
    return rows


def task_test(name: str, spec, nu_t: float, nu_s: float) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    env = world(name, spec)
    tape, filt = make_tape(env, N, seed=SEED), ExactFilter(env)
    bayes, sol = bayes_costs(env, tape), solve_regime_known(env)
    kap, kap_b = kappa_rule(env, nu_t, nu_s), 4.0 * kappa_crit_turnoff(env)
    rows = []
    for rule, kw in [("siw", {"kappa": kap}), ("siw_tc3b_rule", {"kappa": kap_b}), ("map", {}), ("avg", {}), ("stakes", {}), ("none", {})]:
        r = "siw" if rule.startswith("siw") else rule
        c = rollout(env, tape, FrozenLibraryPolicy(sol, r, **kw), filt=filt, track_delays=False).costs
        rows.append({"world": name, "rule": rule, "rec": float((c - bayes).mean() / bayes.mean()), "kappa": kw.get("kappa", np.nan)})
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
    out = ROOT / "results" / "tc3c_three_regimes"
    (out / "done").mkdir(parents=True, exist_ok=True)
    path = lambda key: out / "done" / f"{key}.json"
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        dev = pd.DataFrame(run_parallel(pool, {f"dev_{w}": (task_dev, w) for w in DEV}, path, t0))
        agg = dev.groupby(["nu_t", "nu_s"]).rec.agg(["max", "mean"])
        best = agg["max"].min()
        nu_t, nu_s = agg[agg["max"] <= best + 0.0025].sort_values("mean").index[0]
        print(f"chosen nu_t = {nu_t:g}, nu_s = {nu_s:g} (worst-case development REC {agg.loc[(nu_t, nu_s), 'max']:+.1%})", flush=True)
        tests = {f"test_{w}": (task_test, w, s, nu_t, nu_s) for w, s in TEST.items()}
        tests.update({f"seen_{w}": (task_test, w, s, nu_t, nu_s) for w, s in SEEN.items()})
        res = pd.DataFrame(run_parallel(pool, tests, path, t0))
    dev.to_csv(out / "development.csv", index=False)
    res.to_csv(out / "results.csv", index=False)
    rec = res.pivot(index="world", columns="rule", values="rec")
    test = rec.loc[list(TEST)]
    checks = pd.DataFrame([
        {"id": "siw_within_5pct_fresh_worlds", "pass": bool((test.siw <= 0.05).all()),
         "detail": ", ".join(f"{w} {v:+.1%}" for w, v in test.siw.items())},
        {"id": "new_rule_beats_tc3b_rule_weak_inert", "pass": bool(((test.loc[WEAK_INERT, "siw_tc3b_rule"] - test.loc[WEAK_INERT, "siw"]) >= 0.02).all()),
         "detail": ", ".join(f"{w}: TC3b rule {test.loc[w, 'siw_tc3b_rule']:+.1%} vs new {test.loc[w, 'siw']:+.1%}" for w in WEAK_INERT) + " (needs a 2-point gap)"},
        {"id": "map_trapped_by_inert_regime", "pass": bool(((test.loc[INERT, "map"] - test.loc[INERT, "siw"]) >= 0.05).all()),
         "detail": ", ".join(f"{w}: MAP {test.loc[w, 'map']:+.1%} vs SIW {test.loc[w, 'siw']:+.1%}" for w in INERT) + " (needs a 5-point gap)"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines = ["# TC3c: three regimes, separate information-weight scales for turn-offs and inert regimes", "",
             f"**Chosen on development worlds:** nu_t = {nu_t:g}, nu_s = {nu_s:g} (kappa = max(nu_t kappa_opp, nu_s kappa_inert)).", "",
             f"**Pre-registered (fresh worlds):** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "Development: worst-case and mean REC by (nu_t, nu_s)", "", "```", (agg * 100).round(1).to_string(), "```",
              "", "Development REC of SIW at the chosen multipliers", "", "```",
              (dev[(dev.nu_t == nu_t) & (dev.nu_s == nu_s)].set_index("world")[["kappa", "rec"]].assign(rec=lambda d: (d.rec * 100).round(1))).to_string(), "```",
              "", "REC by rule (fresh test worlds first; the others were seen before)", "", "```",
              (rec.loc[list(TEST) + list(SEEN)] * 100).round(1).to_string(), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="TC3c", nu_t=NU_T, nu_s=NU_S, chosen=[nu_t, nu_s], dev=DEV, test=TEST, n=N, seed=SEED,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
