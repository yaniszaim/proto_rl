#!/usr/bin/env python
"""C1b: cap the threshold-relative information weight, then rerun C1 in the passive key worlds.
Protocol: configs/c1b_protocol.yaml.

C1 found that kappa = nu * kappa_crit(fitted world) explodes when the fitted gains are nearly equal (passive worlds),
because kappa_crit = 2 sigma^2 / ((g0 - g1)^2 a_max^2). The capped rule is kappa = min(nu * kappa_crit, kappa_max).

Step 0 (development worlds only, ideal libraries): models fitted exactly as in C1 (100 exploratory episodes,
        supervised); SIW with the fitted world's regime-known controllers, tracker, stakes and information term;
        candidate caps scored by worst-case development REC against the true-model Bayes agent.
Step 1: C1's SIW learning runs in XO-E and XO-U with the capped weight (supervised and unsupervised trackers).
        AO-E and AO-U are unchanged by construction (their kappa is about 3, below every candidate cap).

C1c (protocol configs/c1c/c1b_protocol.yaml) fixes the cap by its protocol's rule (kappa_max_fixed) and reruns step 1
on fresh data and training seeds, reading E2's references (PROTORL_RESULTS=results/e2, PROTORL_EVAL_SEED=20026).

Usage:  python scripts/run_c1b_kappa_cap.py [--workers 8]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.filters.switching_regression import SwitchingRegression
from protorl.references import solve_belief_dp
from protorl.utils import confirmation, development_results, eval_seed, results_root, run_manifest, save_json
from run_b1_learned_libraries import kappa_crit, reference_paths
from run_c1_learned_tracker import collect

EVAL_SEED, N_EVAL = eval_seed(), 4000           # 10001; a fresh tape in E2 confirmation runs
BASE = dict(nx=201, n_belief=51, na=41, ne=12)


def task_dev_bayes(name, env_dict, out):
    env = SwitchingLQ.from_dict(env_dict)
    dp = solve_belief_dp(env, xmax=5.0, **BASE)
    path = Path(out) / f"{name}__bayes.npy"
    np.save(path, rollout(env, make_tape(env, N_EVAL, seed=EVAL_SEED), dp.policy(), track_delays=False).costs)
    return str(path)


def task_ideal(name, env_dict, model_dict, nu, cap):
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    env, model = SwitchingLQ.from_dict(env_dict), SwitchingLQ.from_dict(model_dict)
    kappa = min(nu * kappa_crit(model), cap)
    pol = FrozenLibraryPolicy(solve_regime_known(model), "siw", kappa=kappa)
    res = rollout(env, make_tape(env, N_EVAL, seed=EVAL_SEED), pol, filt=ExactFilter(model), track_delays=False)
    return name, cap, kappa, res.costs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(results_root() / "c1b"))
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "c1b_protocol.yaml"))
    ap.add_argument("--smoke", action="store_true", help="tiny learning runs, one world and seed, to check the pipeline")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "episodes" / "dev").mkdir(parents=True, exist_ok=True)
    proto = yaml.safe_load(Path(args.protocol).read_text())
    c1 = yaml.safe_load((ROOT / proto.get("c1_protocol", "configs/c1_protocol.yaml")).read_text())
    cells = {**load_cells(ROOT / "configs" / "i1_cells_frozen.yaml"), **load_cells(ROOT / "configs" / "dev_cells_passive.yaml")}
    nu, data = float(c1["recipe"]["nu"]), c1["data"]
    caps = [float(c) for c in proto["caps"]]
    t0 = time.time()

    def fitted(w, tracker):
        env = cells[w]
        X, A, Xn, Z = collect(env, data["fit_episodes"], data["fit_seed"])
        if tracker == "supervised":
            m = SwitchingRegression.fit_supervised(X, A, Xn, Z)
        else:
            Xv, Av, Xnv, _ = collect(env, data["val_episodes"], data["val_seed"])
            m, _ = SwitchingRegression.fit_em(X, A, Xn, n_init=data["em_starts"], seed=data["em_seed"],
                                              X_val=Xv, A_val=Av, Xn_val=Xnv)
        return m.align_to(env).to_env(env)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # ---------------- step 0: the cap, on development worlds with ideal libraries ----------------
        if "kappa_max_fixed" in proto:                       # C1c: the cap is set by the protocol's rule
            cap_star = float(proto["kappa_max_fixed"])
            worst = pd.Series({cap_star: float("nan")})
            save_json({"kappa_max": cap_star, "fixed_by_protocol": True}, out / "cap_choice.json")
        elif confirmation():                                 # E2: the cap chosen in development is frozen
            cap_star = float(json.loads((development_results() / "c1b" / "cap_choice.json").read_text())["kappa_max"])
            worst = pd.Series({cap_star: float("nan")})
            save_json({"kappa_max": cap_star, "frozen": True}, out / "cap_choice.json")
        else:
            dev = proto["selection_worlds"]
            bayes = {}
            for w in dev:
                p = ROOT / "results" / "i2" / "episodes" / "main" / f"{w}__bayes.npy"
                p2 = ROOT / "results" / "b2" / "episodes" / "dev" / f"{w}__bayes.npy"
                bayes[w] = str(p) if p.exists() else (str(p2) if p2.exists() else None)
            futs = {w: pool.submit(task_dev_bayes, w, cells[w].to_dict(), str(out / "episodes" / "dev")) for w in dev if bayes[w] is None}
            bayes.update({w: f.result() for w, f in futs.items()})
            models = {w: fitted(w, "supervised") for w in dev}
            sims = [pool.submit(task_ideal, w, cells[w].to_dict(), models[w].to_dict(), nu, cap) for w in dev for cap in caps]
            rows = []
            for f in sims:
                w, cap, kappa, c = f.result()
                b = np.load(bayes[w])
                rows.append({"world": w, "cap": cap, "kappa": kappa, "rec": (c - b).mean() / b.mean()})
            sel = pd.DataFrame(rows)
            sel.to_csv(out / "cap_selection.csv", index=False)
            worst = sel.groupby("cap").rec.max()
            best = worst.min()
            cap_star = float(max(c for c, v in worst.items() if v <= best + 0.001))     # ties -> the largest cap
            save_json({"kappa_max": cap_star, "worst_dev_rec": float(worst[cap_star]),
                       "by_cap": {f"{c:g}": float(v) for c, v in worst.items()}}, out / "cap_choice.json")
            print(f"[{time.time() - t0:6.0f}s] step 0: kappa_max = {cap_star:g} (worst development REC {worst[cap_star]:+.2%})", flush=True)

        # ---------------- step 1: rerun C1 in the passive key worlds with the capped weight ----------------
        from run_c1_learned_tracker import task_learn as c1_task
        from protorl.agents import TD3Config
        cfg = replace(TD3Config(), refresh_steps=tuple(c1["recipe"]["refresh_steps"]))
        rerun, seeds = proto["rerun_worlds"], c1["seeds"]
        if args.smoke:
            cfg = replace(cfg, total_steps=12_000, warmup=4_000, eval_every=4_000, refresh_steps=(8_000,))
            rerun, seeds = rerun[:1], seeds[:1]
        jobs = []
        for w in rerun:
            for tr in ("supervised", "unsupervised"):
                m = fitted(w, tr)
                k = min(nu * kappa_crit(m), cap_star)
                for s in seeds:
                    jobs.append(pool.submit(c1_task, w, cells[w].to_dict(), m.to_dict(), tr, s, k / kappa_crit(m), asdict(cfg),
                                            str(reference_paths(w)[0]), str(out), "rerun"))
        runs = pd.DataFrame([f.result() for f in jobs])
    runs.to_csv(out / "runs.csv", index=False)
    b1b = pd.read_csv(results_root() / "b1b" / "summary.csv")
    b1b = b1b[b1b.stakes == "exact"].set_index(["world", "rule"]).rec_mean
    c1r = pd.read_csv(results_root() / "c1" / "summary.csv")
    c1r = c1r[c1r.budget == "main"].set_index(["world", "tracker"]).rec_mean
    s = runs.groupby(["world", "tracker"]).rec.mean()
    checks = []
    for (w, tr), v in s.items():
        gap = v - b1b[(w, "siw")]
        checks.append({"id": f"{w}_{tr}_within_3_of_exact", "pass": bool(gap <= 0.03),
                       "detail": f"SIW with fitted model {v:+.1%} vs exact tracker {b1b[(w, 'siw')]:+.1%} (C1 uncapped {c1r.get((w, tr), np.nan):+.1%})"})
    checks = pd.DataFrame(checks)
    checks.to_csv(out / "predictions_check.csv", index=False)
    name = proto.get("name", "C1b")
    save_json(run_manifest(experiment=name, kappa_max=cap_star, caps=caps, wall_seconds=time.time() - t0), out / "manifest.json")
    cap_line = (f"Cap fixed by the protocol's rule: kappa_max = {cap_star:g}." if "kappa_max_fixed" in proto else
                f"Cap chosen on development worlds (ideal libraries, fitted models): kappa_max = {cap_star:g}; worst development "
                "REC by cap: " + ", ".join(f"{c:g}: {v:+.1%}" for c, v in worst.items()) + ".")
    lines = [f"# {name}: capped information weight, passive key worlds", "", cap_line, "",
             f"**Pre-registered success:** with the cap, SIW with a fitted model is within 3 points of SIW with the exact tracker "
             f"in XO-E and XO-U, for both trackers -> **{'MET' if checks['pass'].all() else 'NOT MET'}**.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
