#!/usr/bin/env python
"""Experiment I4 (A4): can TD3 fill the prototype libraries when the regime is known?

Condition Z: the agent is told the regime. Each regime has a library of K real cases (k-means
medoids of the warm-up states visited in that regime, as in ProtoHedge) with learned bounded
actions, trained with TD3. It is compared with the regime-known oracle from I1 on the shared
evaluation tape (seed 10001, N = 4000), and with a plain MLP actor trained the same way.

Phase 1 (temperature; development worlds only): K = 8, tau in {0.1, 0.25, 0.5}, worlds dev_E1-S
         and dev_E1-A, 2 seeds. tau* = smallest mean REC (ties -> 0.25).
Phase 2 (benchmark): the four worlds where acting reveals the regime (AO-E, AO-U, AS-E, AS-U),
         K in {4, 8, 16} at tau*, plus the MLP actor, 5 seeds each.
Success (experiment plan, A4): mean REC vs the oracle <= 5% for K = 8 in all four worlds; the MLP
         <= 3%; learned case actions resemble the oracle's actions at the case states.

Outputs: results/i4/{runs.csv, summary.csv, tau_selection.csv, cases.csv, curves.csv, SUMMARY.md,
manifest.json}; per-episode costs in results/i4/episodes/ (git-ignored).

Usage:  python scripts/run_i4_learning_check.py [--workers 8] [--smoke]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.references import solve_regime_known
from protorl.utils import run_manifest, save_json

EVAL_SEED = 10_001
CURVE_SEED, CURVE_N = 11, 500           # development tape for learning curves (never used for selection)
DEV = ["dev_E1-S", "dev_E1-A"]
BENCH = ["AO-E", "AO-U", "AS-E", "AS-U"]
TAUS = [0.1, 0.25, 0.5]
KS = [4, 8, 16]
DEV_SEEDS, BENCH_SEEDS = [5, 6], [0, 1, 2, 3, 4]


def run_one(world: str, env_dict: dict, kind: str, K: int, tau: float, seed: int, cfg_dict: dict,
            n_eval: int, out_dir: str, tag: str) -> dict:
    import torch

    from protorl.actors import extract_medoids
    from protorl.actors.torch_prototypes import MLPActor, TorchPrototypeActor
    from protorl.agents import TD3Config, actor_policy, train_td3

    torch.set_num_threads(1)
    env = SwitchingLQ.from_dict(env_dict)
    sol = solve_regime_known(env)
    cfg = TD3Config(**cfg_dict)
    curve_tape = make_tape(env, CURVE_N, seed=CURVE_SEED)
    curve_oracle = rollout(env, curve_tape, sol.policy(), oracle=True, track_delays=False).mean

    def make_actor(states, regimes):
        mean, std = np.array([states.mean()]), np.array([states.std()])
        if kind == "mlp":
            return MLPActor(1, env.R, hidden=cfg.hidden, a_max=env.a_max, mean=mean, std=std)
        protos = []
        for i in range(env.R):
            si = states[regimes == i]
            idx = extract_medoids((si - mean) / std, K, seed=seed)
            protos.append(np.sort(si[idx]))
        return TorchPrototypeActor(np.stack(protos), tau=tau, a_max=env.a_max, mean=mean, std=std)

    def curve(actor):
        return rollout(env, curve_tape, actor_policy(actor, env.R), oracle=True, track_delays=False).mean / curve_oracle - 1

    actor, info = train_td3(env, make_actor, cfg, seed=seed, eval_fn=curve, log=lambda m: None)
    tape = make_tape(env, n_eval, seed=EVAL_SEED)
    res = rollout(env, tape, actor_policy(actor, env.R), oracle=True, track_delays=False)
    orc = rollout(env, tape, sol.policy(), oracle=True, track_delays=False)
    d = res.costs - orc.costs
    label = f"{world}__{kind}{'' if kind == 'mlp' else K}_tau{tau}_s{seed}"
    ep = Path(out_dir) / "episodes" / tag
    ep.mkdir(parents=True, exist_ok=True)
    np.save(ep / f"{label}.npy", res.costs)
    row = {"tag": tag, "world": world, "kind": kind, "K": K if kind != "mlp" else 0, "tau": tau, "seed": seed,
           "mean": res.mean, "oracle": orc.mean, "rec": d.mean() / orc.mean,
           "rec_se": d.std(ddof=1) / np.sqrt(len(d)) / orc.mean, "saturation": res.saturation,
           "train_secs": info["secs"], "updates": info["updates"]}
    xg = np.linspace(-1.5, 1.5, 301)                       # policy fidelity: learned vs oracle action
    pol = actor_policy(actor, env.R)
    for i in range(env.R):
        a_learned = pol(0, xg, None, np.full(len(xg), i))
        row[f"policy_mae_r{i}"] = float(np.abs(a_learned - sol.bank_actions(0, xg)[:, i]).mean())
    cases = []
    if kind == "proto":
        lib = actor.to_library()
        for i in range(env.R):
            p = lib.states[i, :, 0]
            mu = sol.bank_actions(0, p)[:, i]
            row[f"fidelity_mae_r{i}"] = float(np.abs(lib.actions[i] - mu).mean())
            for k in range(lib.K):
                cases.append({"tag": tag, "world": world, "K": K, "tau": tau, "seed": seed, "regime": i, "case": k,
                              "state": float(p[k]), "learned_action": float(lib.actions[i, k]),
                              "oracle_action": float(mu[k])})
    curves = [{"tag": tag, "world": world, "kind": kind, "K": row["K"], "tau": tau, "seed": seed, **h}
              for h in info["history"]]
    return {"row": row, "cases": cases, "curves": curves}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="one short run to time the pipeline")
    ap.add_argument("--out", default=str(ROOT / "results" / "i4"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    from protorl.agents import TD3Config
    cfg = TD3Config()
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    if args.smoke:
        small = asdict(replace(cfg, total_steps=40_000, eval_every=10_000))
        r = run_one("AO-E", cells["AO-E"].to_dict(), "proto", 8, 0.25, 0, small, 1000, str(out / "smoke"), "smoke")
        print(pd.DataFrame([r["row"]]).T.to_string())
        print(pd.DataFrame(r["curves"]).to_string())
        print(pd.DataFrame(r["cases"]).to_string())
        return

    rows, cases, curves = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, w, cells[w].to_dict(), "proto", 8, tau, s, asdict(cfg), 4000, str(out), "tau")
                for w in DEV for tau in TAUS for s in DEV_SEEDS]
        for f in futs:
            r = f.result()
            rows.append(r["row"]); cases += r["cases"]; curves += r["curves"]
        sel = pd.DataFrame(rows).groupby("tau").rec.mean().reset_index()
        best = sel.rec.min()
        tau_star = 0.25 if np.isclose(sel.set_index("tau").rec[0.25], best) else float(sel.loc[sel.rec.idxmin(), "tau"])
        sel.to_csv(out / "tau_selection.csv", index=False)
        log(f"phase 1 done; tau* = {tau_star} (mean development REC by tau: {sel.set_index('tau').rec.round(4).to_dict()})")

        futs = [pool.submit(run_one, w, cells[w].to_dict(), "proto", K, tau_star, s, asdict(cfg), 4000, str(out), "main")
                for w in BENCH for K in KS for s in BENCH_SEEDS]
        futs += [pool.submit(run_one, w, cells[w].to_dict(), "mlp", 0, tau_star, s, asdict(cfg), 4000, str(out), "main")
                 for w in BENCH for s in BENCH_SEEDS]
        for f in futs:
            r = f.result()
            rows.append(r["row"]); cases += r["cases"]; curves += r["curves"]
        log("phase 2 done")

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    pd.DataFrame(cases).to_csv(out / "cases.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "curves.csv", index=False)
    main_runs = runs[runs.tag == "main"]
    summ = (main_runs.groupby(["world", "kind", "K"])
            .agg(rec_mean=("rec", "mean"), rec_sd=("rec", "std"), rec_max=("rec", "max"), n=("rec", "size"),
                 fid0=("fidelity_mae_r0", "mean"), fid1=("fidelity_mae_r1", "mean"),
                 pol0=("policy_mae_r0", "mean"), pol1=("policy_mae_r1", "mean"), secs=("train_secs", "mean"))
            .reset_index())
    summ.to_csv(out / "summary.csv", index=False)
    k8 = summ[(summ.kind == "proto") & (summ.K == 8)].set_index("world").rec_mean
    mlp = summ[summ.kind == "mlp"].set_index("world").rec_mean
    ok_k8, ok_mlp = bool((k8 <= 0.05).all()), bool((mlp <= 0.03).all())
    save_json(run_manifest(experiment="I4", td3=asdict(cfg), tau_star=tau_star, eval_seed=EVAL_SEED,
                           seeds=BENCH_SEEDS, wall_seconds=time.time() - t0), out / "manifest.json")
    lines = ["# I4 (A4) learning check: TD3 with prototype libraries, regime known", "",
             f"Temperature chosen on development worlds (K = 8): tau* = {tau_star} "
             f"(mean REC by tau: {', '.join(f'{t}: {v:+.2%}' for t, v in sel.set_index('tau').rec.items())}).", "",
             f"**Success criterion (plan A4):** K = 8 within 5% of the oracle in all four worlds -> "
             f"**{'MET' if ok_k8 else 'NOT MET'}**; MLP within 3% -> **{'MET' if ok_mlp else 'NOT MET'}**.", "",
             "## REC vs the regime-known oracle (mean over 5 seeds; sd across seeds; worst seed)", "",
             "| World | Actor | K | Mean REC | sd | Worst seed | Policy error vs oracle (r0 / r1) | Case-action error (r0 / r1) |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in summ.sort_values(["world", "kind", "K"]).iterrows():
        fid = "-" if r.kind == "mlp" else f"{r.fid0:.3f} / {r.fid1:.3f}"
        lines.append(f"| {r.world} | {'prototype' if r.kind == 'proto' else 'MLP'} | {r.K if r.kind == 'proto' else '-'} | "
                     f"{r.rec_mean:+.2%} | {r.rec_sd:.2%} | {r.rec_max:+.2%} | {r.pol0:.3f} / {r.pol1:.3f} | {fid} |")
    lines += ["", "Policy error: mean absolute difference between the learned and the oracle action over x in [-1.5, 1.5]. "
              "Case-action error: the same at the case states only. The learned case actions need not equal the "
              "oracle's, because the action is a similarity-weighted blend of neighbouring cases."]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
