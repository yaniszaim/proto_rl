#!/usr/bin/env python
"""A6(iii): network libraries combined by the rules. Protocol: docs/decision_log.md (A6 entries).

SIW combines per-regime case libraries. To separate the two ingredients (case-based actors, and the combination
rule), each direction here gets a black-box network instead (X3's gate network: an MLP trained with TD3 and the
direction known, X3's settings), and the pair is scored exactly as M3 scores its libraries (run_m3_label_free.task_rules:
velocity model, kappa on development episodes per noise level, SIW with regret stakes, MAP, cost-sensitive MAP,
averaging and oracle, easy and hard worlds, X3b's test tape).

Usage:  python scripts/run_a6_network_libraries.py --seeds 110 ... [--out results/a6_netlib] [--workers 5] [--smoke]
        (with PROTORL_X3_PROTOCOL=configs/a5/x3_protocol.yaml for A5's seeds and tapes)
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

import pandas as pd
import yaml

from protorl.utils import protocol_path, run_manifest, save_json


def task_train(regime: int, seed: int, proto: dict, out: str) -> dict:
    import torch
    from protorl.agents.td3_vec import MLPPolicy, VecTD3Config, train_td3_vec
    from protorl.benchmarks.cheetah_switch import CheetahSwitch
    from run_x3_cheetah import A, env_callables
    torch.set_num_threads(1)
    cfg = CheetahSwitch(**proto["world"])
    td3 = replace(VecTD3Config(**proto["td3"]), refresh_steps=())
    make = lambda O: MLPPolicy(17, A, 1.0, mean=O.mean(0), std=O.std(0) + 1e-6)
    actor, info = train_td3_vec(*env_callables(cfg, td3.n_env, f"regime{regime}"), make, A, 1.0, td3, seed)
    torch.save(actor, Path(out) / "models" / f"lib_r{regime}_s{seed}.pt")             # load_libraries' naming
    row = {"regime": regime, "seed": seed, "secs": info["secs"]}
    (Path(out) / "done" / f"net_r{regime}_s{seed}.json").write_text(json.dumps(row))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "a6_netlib"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    from run_m3_label_free import task_rules
    proto = yaml.safe_load(open(protocol_path(ROOT / "configs" / "x3_protocol.yaml")))
    if args.smoke:
        proto["td3"].update(total_steps=12_000, warmup=4_000)
        proto["velocity_model"].update(episodes=2, iterations=50)
        proto["kappa_grid"] = proto["kappa_grid"][:2]
        proto.setdefault("x3b", {}).update(dev_n=2, test_tape={"n": 2, "seed": 50101})
    out = Path(args.out)
    for sub in ("models", "episodes", "done"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        todo = [(r, s) for s in args.seeds for r in (0, 1) if not (out / "done" / f"net_r{r}_s{s}.json").exists()]
        for f in as_completed({pool.submit(task_train, r, s, proto, str(out)): (r, s) for r, s in todo}):
            print(f"[{time.time() - t0:6.0f}s] network r{f.result()['regime']} s{f.result()['seed']} trained", flush=True)
        todo = [s for s in args.seeds if not (out / "done" / f"rules_s{s}.json").exists()]
        for f in as_completed({pool.submit(task_rules, s, proto, str(out)): s for s in todo}):
            print(f"[{time.time() - t0:6.0f}s] rules done", flush=True)
    df = pd.DataFrame([r for p in sorted((out / "done").glob("rules_*.json")) for r in json.loads(p.read_text())])
    df.to_csv(out / "runs.csv", index=False)
    lines = ["# A6(iii): network libraries (one direction-known network per direction) combined by the rules", ""]
    for w in sorted(df.world.unique()):
        piv = df[df.world == w].pivot_table(index="seed", columns="agent", values="return")
        lines += [f"## {w} world", "", "```", piv.round(0).to_string(), "", piv.mean().round(0).to_string(), "```", ""]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="A6(iii) network libraries", seeds=args.seeds, smoke=args.smoke,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
