#!/usr/bin/env python
"""Experiment B2 (M2): matched baselines against SIW, regime hidden. Protocol: configs/b2_protocol.yaml.

Every agent uses the same TD3 recipe (200k steps, twin 2x128 critics), interactions, scoring and seeds as B1b.
  mlp_belief      a network given (state, belief)                                  [tuned on development worlds]
  history         a network given the last 15 states and actions, no tracker       [tuned on development worlds]
  single_library  ProtoSAC-style: one library of 16 cases over (state, belief), case refresh as SIW's libraries
  gate            SIW's two libraries (8 cases each) combined by a learned gate softmax(g(x, b))
SIW, averaging and MAP come from B1b (same recipe, tape and seeds).

Step 0: the two networks' learning rate and width are chosen on development worlds (7 configurations each, the
        tuning budget the prototype recipe received); smallest worst-case development REC.
Step 1: the four baselines in the eight benchmark worlds (seeds 0-4 key, 0-2 control).

Outputs: results/b2/{tuning.csv, tuning_choice.json, runs.csv, summary.csv, predictions_check.csv, SUMMARY.md,
manifest.json}; per-episode costs in results/b2/episodes/ (git-ignored).

Usage:  python scripts/run_b2_baselines.py [--workers 8] [--smoke]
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
from scipy import stats

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.references import solve_belief_dp
from protorl.utils import confirmation, development_results, eval_seed, results_root, run_manifest, save_json
from run_b1_learned_libraries import reference_paths, world_env

EVAL_SEED, N_EVAL = eval_seed(), 4000           # 10001; a fresh tape in E2 confirmation runs
BASE = dict(nx=201, n_belief=51, na=41, ne=12)
HISTORY_W = 16
I2_EP = results_root() / "i2" / "episodes"


def build_actor(kind: str, states: np.ndarray, obs: np.ndarray, seed: int, hidden: int, a_max: float):
    from protorl.actors import extract_medoids
    from protorl.actors.torch_prototypes import (GatedPrototypeActor, MLPActor, SingleLibraryActor,
                                                 TorchPrototypeActor)
    mean, std = np.array([states.mean()]), np.array([states.std()])
    if kind in ("mlp_belief", "history"):
        return MLPActor(1, obs.shape[1], hidden=hidden, a_max=a_max, mean=mean, std=std)
    if kind == "single_library":
        xp = np.c_[states, obs[:, 0]]
        m, s = xp.mean(0), xp.std(0) + 1e-9
        idx = extract_medoids((xp - m) / s, 16, seed=seed)
        return SingleLibraryActor(xp[idx], tau=0.25, a_max=a_max, mean=m, std=s)
    if kind == "gate":
        labels, protos = obs.argmax(1), []
        for i in range(2):
            pool = states[labels == i]
            if len(pool) < 20 * 8:
                pool = states
            protos.append(np.sort(pool[extract_medoids((pool - mean) / std, 8, seed=seed)]))
        libs = TorchPrototypeActor(np.stack(protos), tau=0.25, a_max=a_max, mean=mean, std=std)
        return GatedPrototypeActor(libs, 2, hidden=64, mean=mean, std=std)
    raise ValueError(kind)


def task_learn(key: str, env_dict: dict, kind: str, seed: int, cfg_dict: dict, hidden: int,
               bayes_path: str, out: str, tag: str) -> dict:
    import torch

    from protorl.agents import TD3Config
    from protorl.agents.td3_belief import train_td3_belief

    torch.set_num_threads(1)
    env = SwitchingLQ.from_dict(env_dict)
    cfg = TD3Config(**cfg_dict)
    history = HISTORY_W if kind == "history" else 0
    agent, info = train_td3_belief(env, lambda st, ob: build_actor(kind, st, ob, seed, hidden, env.a_max), cfg,
                                   seed=seed, rule="direct", history=history, log=lambda m: None)
    res = rollout(env, make_tape(env, N_EVAL, seed=EVAL_SEED), agent.policy())
    bayes = np.load(bayes_path)
    d = res.costs - bayes
    ep = Path(out) / "episodes" / tag
    ep.mkdir(parents=True, exist_ok=True)
    np.save(ep / f"{key}__{kind}_h{hidden}_lr{cfg.lr_actor:g}_s{seed}.npy", res.costs)
    return {"tag": tag, "world": key, "kind": kind, "seed": seed, "hidden": hidden, "lr_actor": cfg.lr_actor,
            "mean": res.mean, "bayes": bayes.mean(), "rec": d.mean() / bayes.mean(),
            "rec_se": d.std(ddof=1) / np.sqrt(len(d)) / bayes.mean(), "detection_delay": res.mean_delay,
            "train_secs": info["secs"], "n_params": sum(p.numel() for p in agent.actor.parameters())}


def task_dev_bayes(name: str, env_dict: dict, out: str) -> str:
    env = SwitchingLQ.from_dict(env_dict)
    dp = solve_belief_dp(env, xmax=5.0, **BASE)
    res = rollout(env, make_tape(env, N_EVAL, seed=EVAL_SEED), dp.policy(), track_delays=False)
    path = Path(out) / f"{name}__bayes.npy"
    np.save(path, res.costs)
    return str(path)


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (w, k), g in runs.groupby(["world", "kind"]):
        n, m = len(g), g.rec.mean()
        half = stats.t.ppf(0.975, n - 1) * g.rec.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append({"world": w, "kind": k, "n_seeds": n, "rec_mean": m, "rec_lo": m - half, "rec_hi": m + half,
                     "rec_worst": g.rec.max(), "detection_delay": g.detection_delay.mean()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(results_root() / "b2"))
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "b2_protocol.yaml"))
    args = ap.parse_args()
    out = Path(args.out)
    (out / "episodes" / "dev").mkdir(parents=True, exist_ok=True)
    proto = yaml.safe_load(Path(args.protocol).read_text())
    cells = {**load_cells(ROOT / "configs" / "i1_cells_frozen.yaml"),
             **load_cells(ROOT / "configs" / "dev_cells_passive.yaml")}
    from protorl.agents import TD3Config
    base_cfg = replace(TD3Config(), refresh_steps=tuple(proto["recipe"]["refresh_steps"]))
    grid = [tuple(c) for c in proto["tuning"]["grid"]]                     # (lr_actor, hidden)
    dev_worlds, dev_seeds = proto["tuning"]["worlds"], proto["tuning"]["seeds"]
    seeds = proto["seeds"]
    if args.smoke:
        base_cfg = replace(base_cfg, total_steps=12_000, warmup=4_000, eval_every=4_000, refresh_steps=(8_000,))
        grid, dev_worlds, dev_seeds = grid[:2], dev_worlds[:1], dev_seeds[:1]
        seeds = {"key": [0], "control": [0]}
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # ---------------- step 0: tune the two networks on development worlds ----------------
        if confirmation():                                   # E2: the development tuning is frozen
            choice = json.loads((development_results() / "b2" / "tuning_choice.json").read_text())
            save_json(choice, out / "tuning_choice.json")
            log("step 0 skipped: network settings frozen in development")
        else:
            bayes = {w: str(I2_EP / "main" / f"{w}__bayes.npy") for w in dev_worlds if (I2_EP / "main" / f"{w}__bayes.npy").exists()}
            futs = {w: pool.submit(task_dev_bayes, w, cells[w].to_dict(), str(out / "episodes" / "dev"))
                    for w in dev_worlds if w not in bayes}
            bayes.update({w: f.result() for w, f in futs.items()})
            jobs = [pool.submit(task_learn, w, cells[w].to_dict(), kind, s, asdict(replace(base_cfg, lr_actor=lr)), h,
                                bayes[w], str(out), "tuning")
                    for kind in ("mlp_belief", "history") for (lr, h) in grid for w in dev_worlds for s in dev_seeds]
            tune = pd.DataFrame([f.result() for f in jobs])
            tune.to_csv(out / "tuning.csv", index=False)
            choice = {}
            default = tuple(proto["tuning"]["default"])
            for kind in ("mlp_belief", "history"):
                worst = (tune[tune.kind == kind].groupby(["lr_actor", "hidden", "world"]).rec.mean()
                         .groupby(level=["lr_actor", "hidden"]).max())
                best = worst.min()
                pick = default if worst.get(default, np.inf) <= best + 0.005 else worst.idxmin()
                choice[kind] = {"lr_actor": float(pick[0]), "hidden": int(pick[1]), "worst_dev_rec": float(worst[pick]),
                                "by_config": {f"lr {k[0]:g}, hidden {k[1]}": float(v) for k, v in worst.items()}}
            save_json(choice, out / "tuning_choice.json")
            log(f"step 0 done: {json.dumps({k: (v['lr_actor'], v['hidden']) for k, v in choice.items()})}")

        # ---------------- step 1: the four baselines in the eight worlds ----------------
        jobs = []
        for kind in proto["baselines"]:
            lr = choice[kind]["lr_actor"] if kind in choice else base_cfg.lr_actor
            h = choice[kind]["hidden"] if kind in choice else 128
            for w in proto["key_worlds"]:
                jobs += [(w, kind, s, lr, h) for s in seeds["key"]]
            for w in proto["control_worlds"]:
                jobs += [(w, kind, s, lr, h) for s in seeds["control"]]
        futs = []
        for w, kind, s, lr, h in jobs:
            env = world_env(cells, w)
            bp, _ = reference_paths(w)
            futs.append(pool.submit(task_learn, w, env.to_dict(), kind, s, asdict(replace(base_cfg, lr_actor=lr)), h,
                                    str(bp), str(out), "main"))
        rows = []
        for i, f in enumerate(futs):
            rows.append(f.result())
            if (i + 1) % 8 == 0:
                log(f"{i + 1}/{len(futs)} learning runs done")

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    b1b = pd.read_csv(results_root() / "b1b" / "runs.csv")
    b1b = b1b[b1b.stakes == "exact"].rename(columns={"rule": "kind"})
    allruns = pd.concat([runs, b1b[["world", "kind", "seed", "rec", "detection_delay"]]], ignore_index=True)
    summ = summarize(allruns)
    summ.to_csv(out / "summary.csv", index=False)
    checks = grade(summ, proto) if not args.smoke else pd.DataFrame()
    checks.to_csv(out / "predictions_check.csv", index=False)
    save_json(run_manifest(experiment="B2", smoke=args.smoke, td3=asdict(base_cfg), tuning=choice, seeds=seeds,
                           history_window=HISTORY_W, wall_seconds=time.time() - t0), out / "manifest.json")
    write_summary(out, summ, checks, choice, proto)
    log(f"done -> {out}")


def grade(summ: pd.DataFrame, proto: dict) -> pd.DataFrame:
    S = summ.set_index(["world", "kind"]).rec_mean
    worlds = proto["key_worlds"] + proto["control_worlds"]
    neural = proto["neural_baselines"]
    gaps = {w: S[(w, "siw")] - min(S[(w, k)] for k in neural) for w in worlds}
    rows = [{"id": "siw_within_5_of_best_neural", "pass": all(g <= 0.05 for g in gaps.values()),
             "detail": ", ".join(f"{w} {g:+.1%}" for w, g in gaps.items())}]
    g = S[("AO-U", "single_library")] - S[("AO-U", "siw")]
    rows.append({"id": "siw_beats_single_library_AO-U", "pass": g >= 0.05,
                 "detail": f"single library minus SIW in AO-U: {g:+.1%} (predicted >= +5 points)"})
    for w in worlds:                                                    # reported either way (plan B2)
        rows.append({"id": f"report_single_library_minus_siw_{w}", "pass": None,
                     "detail": f"{S[(w, 'single_library')] - S[(w, 'siw')]:+.1%}"})
    return pd.DataFrame(rows)


def write_summary(out: Path, summ: pd.DataFrame, checks: pd.DataFrame, choice: dict, proto: dict) -> None:
    order = ["siw", "map", "avg", "mlp_belief", "history", "single_library", "gate"]
    labels = {"siw": "SIW (B1b)", "map": "MAP (B1b)", "avg": "averaging (B1b)", "mlp_belief": "network given belief",
              "history": "network on history, no tracker", "single_library": "single library over (x, b), ProtoSAC-style",
              "gate": "learned gate over the libraries"}
    worlds = proto["key_worlds"] + proto["control_worlds"]
    S = summ.set_index(["world", "kind"])
    lines = ["# B2 (M2): matched baselines, regime hidden", "",
             "Networks tuned on development worlds: " + "; ".join(
                 f"{k}: lr {v['lr_actor']:g}, hidden {v['hidden']} (worst development REC {v['worst_dev_rec']:+.1%})"
                 for k, v in choice.items()) + ".", ""]
    if len(checks):
        main = checks.set_index("id").loc["siw_within_5_of_best_neural", "pass"]
        lines += [f"**Pre-registered success (plan B2):** SIW within 5 points of the best neural baseline in every world -> "
                  f"**{'MET' if main else 'NOT MET'}**.", "", "| Check | Pass | Detail |", "|---|---|---|"]
        for _, c in checks.iterrows():
            lines.append(f"| {c['id']} | {'' if c['pass'] is None else ('✓' if c['pass'] else '✗')} | {c['detail']} |")
        lines.append("")
    lines += ["## REC vs Bayes, mean over seeds", "", "| Agent | " + " | ".join(worlds) + " | worst |",
              "|---|" + "---|" * (len(worlds) + 1)]
    for k in order:
        vals = [S.loc[(w, k), "rec_mean"] if (w, k) in S.index else np.nan for w in worlds]
        lines.append(f"| {labels[k]} | " + " | ".join(f"{v:+.1%}" for v in vals) + f" | {np.nanmax(vals):+.1%} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
