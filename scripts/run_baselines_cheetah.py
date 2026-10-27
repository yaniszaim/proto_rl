#!/usr/bin/env python
"""Meta-RL baselines on switching HalfCheetah (plan: baselines, A1, A6). Protocol: docs/decision_log.md (baseline entries).

Agents (same 600k-step budget and the same raw information as X3's end-to-end learners; none sees the exact belief):
  rnn_td3   recurrent TD3 (RL^2-style history agent, Ni et al. 2022): GRUs over (observation, previous action,
            previous velocity, previous direction signal); agents/rtd3.py
  mlp_label a network on (observation, P(forward)) trained with the TRUE direction in place of the belief (the label
            access our libraries have), deployed with the exact belief (plan A6(ii))
  varibad   VariBAD-style belief agent (Zintgraf et al. 2020): a GRU encoder trained as a VAE gives a Gaussian posterior
            over a task latent; an off-policy TD3 controller acts on (observation, posterior), as in BOReL. The decoder
            reconstructs the signal within +-window steps, since the direction switches within the episode;
            agents/varibad_td3.py
Worlds: 'easy' (X3's world: signal noise 1, equal stakes; compare X3d) and 'hard' (noise 10, running the wrong way
costs 8x when the direction is backward; compare X3c). Scored on X3b's 100-episode test tape, with a 10-episode
learning curve every 100k steps. Variants are named settings for development on development seeds; a confirmatory run
uses one frozen variant. Resumable: finished (agent, world, variant, seed) runs are skipped.

Usage:  python scripts/run_baselines_cheetah.py --agent rnn_td3 --world easy --variant u1 --seeds 0 [--out results/bl_dev]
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
import yaml

from protorl.benchmarks.cheetah_switch import SIGNS, CheetahBatch, make_cheetah_tape
from protorl.utils import protocol_path, run_manifest, save_json

WORLDS = {"easy": {"sigma": 1.0, "wrong_way": (1.0, 1.0)}, "hard": {"sigma": 10.0, "wrong_way": (1.0, 8.0)},
          # A1: the literature's protocol (the reward reveals the direction at once), with equal and unequal stakes,
          # and slow identification with equal stakes
          "lit": {"sigma": 0.1, "wrong_way": (1.0, 1.0)}, "lit_u": {"sigma": 0.1, "wrong_way": (1.0, 8.0)},
          "slow": {"sigma": 10.0, "wrong_way": (1.0, 1.0)}}
VARIANTS = {                                        # development settings (config overrides), per agent
    "rnn_td3": {"u1": {"updates_per_step": 1}, "u2": {"updates_per_step": 2}},
    "varibad": {"w16": {"window": 16}, "w16u2": {"window": 16, "updates_per_step": 2}},
    "mlp_label": {"td3": {}},                       # X3's TD3 settings, as for mlp_belief
}
CURVE_TAPE = {"n": 10, "seed": 52001}


def recurrent_rollout(cfg, tape, actor) -> np.ndarray:
    """Undiscounted return per episode for a RecActor that sees (obs, previous velocity, previous signal) and its own
    previous action; the direction follows the tape, as in cheetah_rollout."""
    import torch
    batch = CheetahBatch(cfg, tape.n)
    obs = batch.reset(tape.reset_seeds, tape.z[0])
    ret, last = np.zeros(tape.n), np.zeros((tape.n, 2))
    a_prev, h = torch.zeros(tape.n, 6), None
    for t in range(cfg.horizon):
        batch.z = tape.z[t].copy()
        with torch.no_grad():
            a, h = actor.step(torch.as_tensor(np.c_[obs, last], dtype=torch.float32), a_prev, h)
        a = np.clip(a.numpy().astype(float), -1.0, 1.0)
        r, v = batch.step(a, tape.eps[t], None, fixed=True)
        last = np.c_[v, SIGNS[tape.z[t]] * v + cfg.sigma * tape.eps[t]]
        ret += r
        obs, a_prev = batch.obs, torch.as_tensor(a, dtype=torch.float32)
    return ret


def task(agent: str, world: str, variant: str, seed: int, proto: dict, out: str, steps: int) -> dict:
    import torch
    from protorl.agents.rtd3 import RecTD3Config, train_rtd3
    from protorl.agents.varibad_td3 import VariBADConfig, train_varibad_td3
    from run_x3_cheetah import env_callables
    from run_x3b_stakes_sweep import cfg_of, test_tape
    torch.set_num_threads(1)
    w = WORLDS[world]
    cfg = cfg_of(proto, w["sigma"], w["wrong_way"])
    td3 = proto["td3"]
    shared = dict(total_steps=steps, n_env=td3["n_env"], horizon=td3["horizon"], warmup=td3["warmup"],
                  lr_actor=td3["lr_actor"], lr_critic=td3["lr_critic"], gamma=td3["gamma"], polyak=td3["polyak"],
                  expl_noise=td3["expl_noise"], policy_noise=td3["policy_noise"], noise_clip=td3["noise_clip"],
                  policy_delay=td3["policy_delay"], hidden=td3["hidden"])
    curve_tape = make_cheetah_tape(cfg, CURVE_TAPE["n"], seed=CURVE_TAPE["seed"])
    curve = lambda act: recurrent_rollout(cfg, curve_tape, act).mean()
    if agent == "mlp_label":
        from protorl.agents.td3_vec import MLPPolicy, VecTD3Config, train_td3_vec
        from run_x3_cheetah import as_policy
        from protorl.benchmarks.cheetah_switch import cheetah_rollout
        vc = VecTD3Config(**{**proto["td3"], "total_steps": steps, "refresh_steps": ()})
        make = lambda O: MLPPolicy(O.shape[1], 6, 1.0, mean=O.mean(0), std=O.std(0) + 1e-6)
        actor, info = train_td3_vec(*env_callables(cfg, vc.n_env, "label"), make, 6, 1.0, vc, seed)
        out = Path(out)
        key = f"{agent}_{world}_{variant}_s{seed}"
        torch.save(actor, out / "models" / f"{key}.pt")
        ret = cheetah_rollout(cfg, test_tape(proto), as_policy(actor, extra=lambda o, b: b[:, :1]))    # deployed with the belief
        np.save(out / "episodes" / f"{key}.npy", ret)
        row = {"agent": agent, "world": world, "variant": variant, "seed": seed, "steps": steps, "return": float(ret.mean()),
               "secs": info["secs"], "updates": info["updates"], "curve": [], "vae": []}
        (out / "done" / f"{key}.json").write_text(json.dumps(row))
        return row
    if agent == "rnn_td3":
        rc = replace(RecTD3Config(**shared), **VARIANTS[agent][variant])
        actor, info = train_rtd3(*env_callables(cfg, rc.n_env, "raw"), 6, 1.0, rc, seed, eval_fn=curve)
    else:
        rc = replace(VariBADConfig(**shared), **VARIANTS[agent][variant])
        actor, info = train_varibad_td3(*env_callables(cfg, rc.n_env, "raw"), 6, 1.0, rc, seed, n_obs=17, eval_fn=curve)
    out = Path(out)
    key = f"{agent}_{world}_{variant}_s{seed}"
    torch.save(actor, out / "models" / f"{key}.pt")
    ret = recurrent_rollout(cfg, test_tape(proto), actor)
    np.save(out / "episodes" / f"{key}.npy", ret)
    row = {"agent": agent, "world": world, "variant": variant, "seed": seed, "steps": steps, "return": float(ret.mean()),
           "secs": info["secs"], "updates": info["updates"], "curve": info["history"], "vae": info.get("vae", [])}
    (out / "done" / f"{key}.json").write_text(json.dumps(row))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="rnn_td3", choices=list(VARIANTS))
    ap.add_argument("--world", nargs="+", default=["easy"], choices=list(WORLDS))
    ap.add_argument("--variant", nargs="+", default=["u1"], choices=sorted({v for a in VARIANTS.values() for v in a}))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--steps", type=int, default=None, help="default: the protocol's end-to-end budget")
    ap.add_argument("--out", default=str(ROOT / "results" / "bl_dev"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    proto = yaml.safe_load(open(protocol_path(ROOT / "configs" / "x3_protocol.yaml")))
    steps = args.steps or proto["td3_end_to_end_steps"]
    out = Path(args.out)
    for sub in ("models", "episodes", "done"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    bad = [v for v in args.variant if v not in VARIANTS[args.agent]]
    if bad:
        raise SystemExit(f"variants {bad} are not defined for {args.agent}: {list(VARIANTS[args.agent])}")
    jobs = [(args.agent, w, v, s) for w in args.world for v in args.variant for s in args.seeds
            if not (out / "done" / f"{args.agent}_{w}_{v}_s{s}.json").exists()]
    t0 = time.time()
    print(f"{len(jobs)} runs to do ({steps:,} steps each)", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(task, *j, proto, str(out), steps): j for j in jobs}
        for f in as_completed(futs):
            r = f.result()
            curve = ", ".join(f"{c['eval']:.0f}" for c in r["curve"])
            print(f"[{time.time() - t0:6.0f}s] {futs[f]}: test return {r['return']:.0f} (curve {curve}; {r['secs'] / 3600:.1f} h)", flush=True)
    rows = [json.loads(p.read_text()) for p in sorted((out / "done").glob("*.json"))]
    save_json(run_manifest(experiment="baselines (cheetah)", variants=VARIANTS, worlds=WORLDS, runs=len(rows),
                           wall_seconds=time.time() - t0), out / "manifest.json")
    for r in rows:
        print(f"{r['agent']:8s} {r['world']:5s} {r['variant']:4s} seed {r['seed']}: {r['return']:7.0f}")


if __name__ == "__main__":
    main()
