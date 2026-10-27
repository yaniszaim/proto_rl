#!/usr/bin/env python
"""X3c: SIW with X3's frozen libraries against end-to-end learners trained in the hard HalfCheetah world, where X3b's
stakes term should matter most. Protocol: docs/decision_log.md (X3b/X3c pre-registration).

Hard world: direction signal noise sigma = 10 (about ten steps to identify the direction at running speed) and running
the wrong way costs 8 times more when the direction is backward (wrong_way = (1, 8)). The end-to-end learners are X3's:
a network on (observation, belief) and a ProtoSAC-style library of 64 projected cases on (observation, belief), each
trained with TD3 for 600k steps (the two direction libraries' total budget) in the hard world itself. SIW, MAP,
cost-sensitive MAP and the oracle come from X3b's run in the same world (no retraining; SIW averaged over refits).
Scored on X3b's 100-episode test tape. Resumable: finished (agent, seed) runs are skipped.

With --world easy (X3d) the same learners are trained in X3's world (sigma = 1, equal stakes) and compared with X3b's
rules there, which re-tests X3's end-to-end comparison on 100 episodes with saved actors.

With --world hard_ft (X3e) the learners start from X3d's actors (trained in X3's world) and are fine-tuned in the hard
world for the same 600k steps, with the critic trained alone for the first FREEZE steps; X3d's actors are also scored
in the hard world without fine-tuning (zero shot).

Usage:  python scripts/run_x3c_end_to_end.py [--workers 3] [--smoke] [--world hard|easy|hard_ft]
        python scripts/run_x3c_end_to_end.py --grade      (grade from saved runs, after X3b has finished)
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
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from protorl.benchmarks.cheetah_switch import cheetah_rollout
from protorl.utils import protocol_path, results_root, run_manifest, save_json

HARD = {"sigma": 10.0, "wrong_way": (1.0, 8.0)}
EASY = {"sigma": 1.0, "wrong_way": (1.0, 1.0)}          # X3's world (X3d: X3's comparison on X3b's 100-episode tape)
WORLDS = {"hard": (HARD, "x3c"), "easy": (EASY, "x3d"), "hard_ft": (HARD, "x3e")}
FREEZE = 100_000                 # X3e: critic-only steps before the pretrained actor is updated
AGENTS = ["mlp_belief", "single_library"]


def task(agent: str, seed: int, proto: dict, out: str, world: dict = HARD, init_from: str | None = None) -> dict:
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy, VecTD3Config, train_td3_vec
    from run_x3_cheetah import A, as_policy, env_callables
    from run_x3b_stakes_sweep import cfg_of, test_tape
    torch.set_num_threads(1)
    cfg = cfg_of(proto, world["sigma"], world["wrong_way"])
    steps = proto["td3_end_to_end_steps"]
    td3 = VecTD3Config(**{**proto["td3"], "total_steps": steps,
                          "refresh_steps": tuple(int(steps * f) for f in (0.25, 0.5, 0.75))})
    if agent == "single_library":
        def make(O):
            m, s = O.mean(0), O.std(0) + 1e-6
            return ProjectedCasePolicy(O[extract_medoids((O - m) / s, 2 * proto["cases_per_regime"], seed=seed)], 1.0,
                                       tau=proto["tau"], mean=m, std=s, A=A, latent=proto["latent"], hidden=proto["proj_hidden"])
    else:
        make = lambda O: MLPPolicy(O.shape[1], A, 1.0, mean=O.mean(0), std=O.std(0) + 1e-6)
        td3 = replace(td3, refresh_steps=())
    if init_from:                                                   # X3e: fine-tune a pretrained actor
        pre = Path(init_from) / f"{agent}_s{seed}.pt"
        make = lambda O: torch.load(pre, weights_only=False)
        td3 = replace(td3, actor_freeze_steps=FREEZE)
    actor, info = train_td3_vec(*env_callables(cfg, td3.n_env, "belief"), make, A, 1.0, td3, seed)
    out = Path(out)
    torch.save(actor, out / "models" / f"{agent}_s{seed}.pt")
    ret = cheetah_rollout(cfg, test_tape(proto), as_policy(actor, extra=lambda o, b: b[:, :1]))
    np.save(out / "episodes" / f"s{seed}_{agent}.npy", ret)
    row = {"seed": seed, "agent": agent, "return": float(ret.mean()), "secs": info["secs"]}
    (out / "done" / f"{agent}_s{seed}.json").write_text(json.dumps(row))
    return row


def zero_shot(proto: dict, models: Path, world: dict) -> pd.DataFrame:
    """Actors trained elsewhere (X3d: X3's world), scored without retraining in `world` on X3b's test tape."""
    import torch
    from run_x3_cheetah import as_policy
    from run_x3b_stakes_sweep import cfg_of, test_tape
    torch.set_num_threads(1)
    cfg, tape, rows = cfg_of(proto, world["sigma"], world["wrong_way"]), test_tape(proto), []
    for agent in AGENTS:
        for seed in proto["seeds"]:
            actor = torch.load(models / f"{agent}_s{seed}.pt", weights_only=False)
            ret = cheetah_rollout(cfg, tape, as_policy(actor, extra=lambda o, b: b[:, :1]))
            rows.append({"seed": seed, "agent": f"{agent}_zero_shot", "return": float(ret.mean())})
    return pd.DataFrame(rows)


def grade(proto: dict, OUT: Path, x3b_dir: Path, world: dict = HARD) -> None:
    from run_x3b_stakes_sweep import test_tape
    rows = [json.loads(p.read_text()) for p in sorted((OUT / "done").glob("*.json"))]
    e2e = pd.DataFrame(rows).pivot_table(index="seed", columns="agent", values="return")
    x3b = pd.read_csv(x3b_dir / "runs.csv")
    lam = max(world["wrong_way"])
    sel = (x3b.sigma == world["sigma"]) & (x3b["lambda"] == lam) & ((x3b.costly == 1) if lam > 1 else x3b.costly.isna())
    rules = x3b[sel].groupby(["seed", "agent"])["return"].mean().unstack("agent")       # SIW: mean over refits
    piv = rules.join(e2e, how="inner")

    def ci(x):
        x = np.asarray(x, dtype=float)
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean(), x.mean() - h, x.mean() + h
    fmt = lambda t: f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"
    d_lib, d_mlp = ci(piv["siw"] - piv["single_library"]), ci(piv["siw"] - piv["mlp_belief"])
    checks = pd.DataFrame([
        {"id": "siw_beats_single_library", "pass": bool(d_lib[1] > 0), "detail": f"SIW minus single library {fmt(d_lib)}"},
        {"id": "siw_beats_mlp_belief", "pass": bool(d_mlp[1] > 0), "detail": f"SIW minus belief network {fmt(d_mlp)}"},
    ] + [{"id": f"exploratory_{a}_minus_{b}", "pass": None, "detail": fmt(ci(piv[a] - piv[b]))}
         for a in AGENTS for b in ("map", "map_stakes", "siw_equal_stakes", "oracle")])
    checks.to_csv(OUT / "predictions_check.csv", index=False)
    piv.to_csv(OUT / "per_seed.csv")
    order = ["oracle", "siw", "map_stakes", "siw_equal_stakes", "avg", "map", "single_library", "mlp_belief",
             "single_library_zero_shot", "mlp_belief_zero_shot"]
    title = ("X3c: SIW (X3's frozen libraries) against end-to-end learners in the hard HalfCheetah world" if lam > 1 else
             "X3d: SIW (X3's frozen libraries) against end-to-end learners in X3's world, on X3b's 100-episode tape")
    if OUT.name.startswith("x3e"):
        title = ("X3e: SIW (X3's frozen libraries) against end-to-end learners pretrained in X3's world (X3d) and "
                 "fine-tuned in the hard world")
        zs = OUT / "zero_shot.csv"
        if zs.exists():
            piv = piv.join(pd.read_csv(zs).pivot_table(index="seed", columns="agent", values="return"), how="left")
    stakes = (f"running forward while the direction is backward costs {lam:g} times more" if lam > 1 else "equal stakes")
    lines = [f"# {title}", "",
             f"World: direction-signal noise sigma {world['sigma']:g}, {stakes}. End-to-end learners trained in this world "
             f"({proto['td3_end_to_end_steps']:,} TD3 steps); rules from X3b (SIW averaged over refits). "
             f"{len(piv)} seeds, {test_tape(proto).n} test episodes.", "",
             f"**Pre-registered:** {int(d_lib[1] > 0) + int(d_mlp[1] > 0)}/2 checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'' if c['pass'] is None or pd.isna(c['pass']) else ('✓' if c['pass'] else '✗')} | {c['detail']} |"
              for _, c in checks.iterrows()]
    lines += ["", "| Agent | Mean return | By seed |", "|---|---|---|"]
    lines += [f"| {a} | {piv[a].mean():.0f} | {', '.join(f'{v:.0f}' for v in piv[a])} |" for a in order if a in piv]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--world", choices=list(WORLDS), default="hard")
    args = ap.parse_args()
    proto = yaml.safe_load(protocol_path("x3_protocol.yaml").read_text())
    world, name = WORLDS[args.world]
    init_from = str(results_root() / ("x3d_smoke" if args.smoke else "x3d") / "models") if args.world == "hard_ft" else None
    OUT = results_root() / (f"{name}_smoke" if args.smoke else name)
    x3b_dir = results_root() / ("x3b_smoke" if args.smoke else "x3b")
    if args.smoke:
        proto["td3"].update(warmup=500, n_env=2, eval_every=10**9)
        proto["td3_end_to_end_steps"] = 1_500
        proto["seeds"] = proto["seeds"][:2]
        proto["world"]["horizon"] = 60
        proto["x3b"] = {"test_tape": {"n": 3, "seed": 40101}}
    for d in ("models", "episodes", "done"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    if init_from and not (OUT / "zero_shot.csv").exists():
        zero_shot(proto, Path(init_from), world).to_csv(OUT / "zero_shot.csv", index=False)
    if not args.grade:
        todo = [(a, s) for a in ("single_library", "mlp_belief") for s in proto["seeds"]
                if not (OUT / "done" / f"{a}_s{s}.json").exists()]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(task, a, s, proto, str(OUT), world, init_from): (a, s) for a, s in todo}
            for f in as_completed(futs):
                r = f.result()
                print(f"[{time.time() - t0:6.0f}s] {r['agent']} seed {r['seed']}: return {r['return']:.0f} "
                      f"({r['secs']:.0f}s)", flush=True)
        save_json(run_manifest(experiment=name.upper(), smoke=args.smoke, world=world, agents=AGENTS,
                               wall_seconds=time.time() - t0), OUT / "manifest.json")
    if (x3b_dir / "runs.csv").exists():
        grade(proto, OUT, x3b_dir, world)
    else:
        print("X3b has not finished; grade later with --grade")


if __name__ == "__main__":
    main()
