#!/usr/bin/env python
"""Exploratory diagnosis of X3 (not pre-registered): where on the test tape do SIW, MAP and averaging gain or lose
return against the oracle? Replays X3's rules with X3's libraries and kappa per seed, recording every step.

Each step is classed by the time since the episode start or the last regime switch (start window, post-switch window,
steady running) and by the tracker's belief (uncertain when the larger probability is below 0.95). Writes aggregates
only to results/x3_diagnosis.

Usage:  python scripts/diagnose_x3.py [--workers 3]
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
import yaml

from protorl.benchmarks.cheetah_switch import CheetahBatch, CheetahSwitch, make_cheetah_tape

WINDOW = 50          # steps after the start or a switch counted as a transition window


def traced_rollout(cfg, tape, policy, mus, oracle=False):
    """Per-step reward, belief in the true regime, velocity, and the gait side (True when the action is closer to the
    forward gait than to the backward gait)."""
    batch = CheetahBatch(cfg, tape.n)
    obs = batch.reset(tape.reset_seeds, tape.z[0])
    H, N = cfg.horizon, tape.n
    rew, btrue, vel = np.zeros((H, N)), np.zeros((H, N)), np.zeros((H, N))
    side = np.zeros((H, N), dtype=bool)
    for t in range(H):
        batch.z = tape.z[t].copy()
        btrue[t] = batch.b[np.arange(N), batch.z]
        a = policy(obs, batch.b, batch.z) if oracle else policy(obs, batch.b)
        m0, m1 = mus(obs)
        side[t] = ((a - m0) ** 2).sum(1) <= ((a - m1) ** 2).sum(1)
        a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
        r, v = batch.step(a, tape.eps[t], None, fixed=True)
        rew[t], vel[t] = r, v
        obs = batch.obs
    return rew, btrue, vel, side


def task(seed: int, kappa: float, proto: dict) -> pd.DataFrame:
    import torch
    from run_x3_cheetah import fit_velocity_model, load_libraries, siw_policy
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = CheetahSwitch(**proto["world"])
    libs = load_libraries(seed, str(ROOT / "results" / "x3"))
    vmodel, _ = fit_velocity_model(cfg, libs, seed, proto)

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return libs[0](t).numpy(), libs[1](t).numpy()

    tape = make_cheetah_tape(cfg, proto["eval"]["n"], seed=proto["eval"]["seed"])
    # step class: time since the start or the last switch
    since = np.zeros_like(tape.z)
    for t in range(1, cfg.horizon):
        since[t] = np.where(tape.z[t] != tape.z[t - 1], 0, since[t - 1] + 1)
    first = np.zeros_like(tape.z, dtype=bool)
    first[:WINDOW] = True
    started = np.maximum.accumulate(np.r_[np.zeros((1, tape.n)), (tape.z[1:] != tape.z[:-1])].astype(bool), axis=0)
    phase = np.where(since >= WINDOW, "steady", np.where(started, "after_switch", "start"))
    pols = {"siw": siw_policy(libs, vmodel, cfg, kappa),
            "map": lambda o, b: np.where((b[:, 0] >= 0.5)[:, None], *mus(o)),
            "avg": lambda o, b: b[:, :1] * mus(o)[0] + b[:, 1:] * mus(o)[1]}
    traces = {n: traced_rollout(cfg, tape, p, mus) for n, p in pols.items()}
    traces["oracle"] = traced_rollout(cfg, tape, lambda o, b, z: np.where((z == 0)[:, None], *mus(o)), mus, oracle=True)
    rows = []
    for name, (rew, btrue, vel, side) in traces.items():
        flip = np.r_[np.zeros((1, tape.n), dtype=bool), side[1:] != side[:-1]]
        unc = np.minimum(btrue, 1 - btrue) > 0.05
        wrong = btrue < 0.5
        for ph in ("start", "after_switch", "steady"):
            m = phase == ph
            rows.append({"seed": seed, "agent": name, "phase": ph, "steps_per_episode": m.sum() / tape.n,
                         "return_per_episode": (rew * m).sum() / tape.n,
                         "uncertain_steps_per_episode": (unc & m).sum() / tape.n,
                         "wrong_belief_steps_per_episode": (wrong & m).sum() / tape.n,
                         "mean_speed": float(np.abs(vel[m]).mean()),
                         "gait_flips_per_episode": (flip & m).sum() / tape.n,
                         "progress_negative_steps_per_episode": ((np.sign(np.where(tape.z == 0, 1, -1) * vel) < 0) & m).sum() / tape.n})
        rows.append({"seed": seed, "agent": name, "phase": "total", "steps_per_episode": cfg.horizon,
                     "return_per_episode": rew.sum() / tape.n, "uncertain_steps_per_episode": unc.sum() / tape.n,
                     "wrong_belief_steps_per_episode": wrong.sum() / tape.n, "mean_speed": float(np.abs(vel).mean()),
                     "gait_flips_per_episode": flip.sum() / tape.n,
                     "progress_negative_steps_per_episode": ((np.sign(np.where(tape.z == 0, 1, -1) * vel) < 0)).sum() / tape.n})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    proto = yaml.safe_load((ROOT / "configs" / "x3_protocol.yaml").read_text())
    x3runs = pd.read_csv(ROOT / "results" / "x3" / "runs.csv")
    kappas = x3runs[x3runs.agent == "_meta"].set_index("seed").kappa.to_dict()
    out = ROOT / "results" / "x3_diagnosis"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(task, s, float(kappas[s]), proto) for s in proto["seeds"]]
        df = pd.concat([f.result() for f in futs])
    df.to_csv(out / "phases.csv", index=False)
    mean = df.groupby(["agent", "phase"]).mean(numeric_only=True).drop(columns="seed")
    lines = ["# X3 diagnosis (exploratory): where the return is won or lost", "",
             f"Replay of X3's rules on its test tape, mean over seeds per 1000-step episode. Transition windows are the "
             f"first {WINDOW} steps of an episode and the {WINDOW} steps after each regime switch.", "",
             "| Agent | Phase | Steps | Return | Gap to oracle | Uncertain steps | Wrong-belief steps | Moving-wrong-way steps | Gait flips | Mean speed |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for (agent, ph), r in mean.iterrows():
        gap = r.return_per_episode - mean.loc[("oracle", ph), "return_per_episode"]
        lines.append(f"| {agent} | {ph} | {r.steps_per_episode:.0f} | {r.return_per_episode:.0f} | {gap:+.0f} | "
                     f"{r.uncertain_steps_per_episode:.1f} | {r.wrong_belief_steps_per_episode:.1f} | "
                     f"{r.progress_negative_steps_per_episode:.1f} | {r.gait_flips_per_episode:.1f} | {r.mean_speed:.2f} |")
    lines += ["", "Steps per episode. Uncertain: the belief in the true regime is between 0.05 and 0.95. Wrong belief: below "
              "0.5. Moving the wrong way: velocity against the true direction. Gait flips: the action changes from nearer "
              "one direction's gait to nearer the other's. The oracle acts on the true direction; its belief is the "
              "tracker's, computed on its own trajectory. SIW's velocity model is refitted here (torch seed = seed), so "
              "its return differs from X3's single fit; the other agents reproduce X3 exactly."]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
