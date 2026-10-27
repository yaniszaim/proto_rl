#!/usr/bin/env python
"""TC1 (plan item B1): the separation curve. How does a case-based policy over (state, belief) pay for its smoothness?
Protocol: docs/decision_log.md (TC1 pre-registration).

P9's policy has cases at the certain beliefs (the regimes' ideal actions on a state grid) and Gaussian similarity of
width hx in the state and hp in the belief, so its blend between the regimes' actions is a logistic function of the
belief whose steepness is set by hp. Sweeping hp shows the trade-off the theory predicts:
  - a smooth policy (large hp) waits at its turn-off belief near 50/50, where it acts weakly and learns slowly;
  - a steep one (small hp) is MAP, which ignores stakes;
whereas SIW, with the same ideal libraries, pays only the cost of detecting each switch. Scored against the exact Bayes
agent (dynamic programming) on a shared tape in the mirror worlds AO-E (equal stakes) and AO-U (unequal stakes).

Usage:  python scripts/run_tc_separation.py [--workers 2]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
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
from scipy import stats

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.utils import run_manifest, save_json

N, SEED, NU = 4000, 10_001, 12.0
WORLDS = ["AO-E", "AO-U"]
HP = [0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 1.0]
HX = 0.25
BASE = dict(nx=201, n_belief=51, na=41, ne=12)
NEAR = (0.4, 0.6)                       # "near the turn-off belief": P(regime 0) in this band


def near_half(env, tape, policy, filt) -> tuple[float, float]:
    """Share of steps with the belief near 50/50, and the mean |action| on those steps."""
    x, b = tape.x0.copy(), filt.initial(tape.n)
    hits, acts = 0, []
    for t in range(env.horizon):
        a = env.clip(np.asarray(policy(t, x, b), float))
        m = (b[:, 0] > NEAR[0]) & (b[:, 0] < NEAR[1])
        hits += int(m.sum())
        acts.append(np.abs(a[m]))
        xn, _ = env.step(x, a, tape.z[t], tape.eps[t])
        b, x = filt.update(b, x, a, xn), xn
    acts = np.concatenate(acts) if acts else np.array([])
    return hits / (env.horizon * tape.n), float(acts.mean()) if len(acts) else float("nan")


def task(world: str, env_dict: dict) -> list[dict]:
    from check_state_theory import KernelPolicy
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_belief_dp, solve_regime_known
    from run_b1_learned_libraries import kappa_crit
    env = SwitchingLQ.from_dict(env_dict)
    sol, tape, filt = solve_regime_known(env), make_tape(env, N, seed=SEED), ExactFilter(env)
    xs = np.linspace(-3, 3, 25)
    vx, vp = np.tile(xs, 2), np.r_[np.ones(25), np.zeros(25)]
    vertex_actions = lambda t: np.r_[sol.bank_actions(t, xs)[:, 0], sol.bank_actions(t, xs)[:, 1]]
    pols = {f"kernel hp={hp:g}": KernelPolicy(vx, vp, vertex_actions, hx=HX, hp=hp) for hp in HP}
    pols.update({"siw": FrozenLibraryPolicy(sol, "siw", kappa=NU * kappa_crit(env)), "map": FrozenLibraryPolicy(sol, "map"),
                 "avg": FrozenLibraryPolicy(sol, "avg"), "stakes": FrozenLibraryPolicy(sol, "stakes"),
                 "none": FrozenLibraryPolicy(sol, "none")})
    dp = solve_belief_dp(env, xmax=5.0, **BASE)
    bayes = rollout(env, tape, dp.policy(), track_delays=False).costs
    switches = float((tape.z[1:] != tape.z[:-1]).sum(0).mean())
    rows = []
    for name, pol in pols.items():
        c = rollout(env, tape, pol, filt=filt, track_delays=False).costs
        share, act = near_half(env, tape, pol, filt)
        rows.append({"world": world, "policy": name, "hp": float(name.split("=")[1]) if name.startswith("kernel") else np.nan,
                     "rec": float((c - bayes).mean() / bayes.mean()),
                     "excess_per_switch": float((c - bayes).mean() / switches),
                     "share_near_half": share, "mean_abs_action_near_half": act, "switches_per_episode": switches})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = ROOT / "results" / "tc1_separation"
    (out / "done").mkdir(parents=True, exist_ok=True)
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    t0 = time.time()
    todo = [w for w in WORLDS if not (out / "done" / f"{w}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(task, w, cells[w].to_dict()): w for w in todo}
        for f in as_completed(futs):
            (out / "done" / f"{futs[f]}.json").write_text(json.dumps(f.result()))
            print(f"[{time.time() - t0:5.0f}s] {futs[f]} done", flush=True)
    df = pd.DataFrame([r for w in WORLDS for r in json.loads((out / "done" / f"{w}.json").read_text())])
    df.to_csv(out / "results.csv", index=False)

    ker = df[df.policy.str.startswith("kernel")]
    e, u = ker[ker.world == "AO-E"].sort_values("hp"), ker[ker.world == "AO-U"].sort_values("hp")
    siw = df[df.policy == "siw"].set_index("world")
    rho_e = stats.spearmanr(e.hp, e.rec).statistic
    rho_share = stats.spearmanr(e.hp, e.share_near_half).statistic
    wide = e[e.hp == 1.0].rec.iloc[0]
    gap_u = u.rec.min() - siw.loc["AO-U", "rec"]
    share_siw = siw.loc["AO-E", "share_near_half"]
    checks = pd.DataFrame([
        {"id": "AO-E_cost_rises_with_smoothness", "pass": bool(rho_e >= 0.9 and wide >= 2.0),
         "detail": f"Spearman(hp, REC) = {rho_e:.2f}; widest kernel REC {wide:+.0%} (needs >= 0.9 and >= +200%)"},
        {"id": "AO-U_no_width_matches_siw", "pass": bool(gap_u >= 0.05),
         "detail": f"best kernel REC {u.rec.min():+.1%} (hp {u.loc[u.rec.idxmin(), 'hp']:g}) vs SIW {siw.loc['AO-U', 'rec']:+.1%}: "
                   f"gap {gap_u * 100:+.1f} points (needs >= +5)"},
        {"id": "AO-E_waiting_at_half_rises_with_smoothness", "pass": bool(rho_share >= 0.9 and (e[e.hp >= 0.1].share_near_half > share_siw).all()),
         "detail": f"Spearman(hp, share of steps near 50/50) = {rho_share:.2f}; SIW {share_siw:.2%} vs kernels with hp >= 0.1 "
                   f"{e[e.hp >= 0.1].share_near_half.min():.2%}-{e[e.hp >= 0.1].share_near_half.max():.2%}"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines = ["# TC1: the separation curve (case-based policy over (state, belief) vs SIW, ideal libraries)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    for w in WORLDS:
        d = df[df.world == w]
        lines += ["", f"## {w} ({d.switches_per_episode.iloc[0]:.1f} switches per episode)", "",
                  "| Policy | REC | Excess cost per switch | Steps near 50/50 | Mean abs action near 50/50 |", "|---|---|---|---|---|"]
        for _, r in d.iterrows():
            lines.append(f"| {r.policy} | {r.rec:+.1%} | {r.excess_per_switch:.3f} | {r.share_near_half:.1%} | {r.mean_abs_action_near_half:.3f} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="TC1", hp=HP, hx=HX, n=N, seed=SEED, wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
