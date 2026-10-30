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


def grade_a5(out: Path) -> None:
    """Pre-registered checks (docs/decision_log.md, A6(iii)): SIW over network libraries against A5's end-to-end learners
    (X3c, hard world) and against SIW over A5's case libraries (X3b), paired over seeds 110-119."""
    import numpy as np
    from scipy import stats
    a5 = ROOT / "results" / "a5"
    net = pd.read_csv(out / "runs.csv").pivot_table(index=["world", "seed"], columns="agent", values="return")
    e2e = pd.DataFrame([json.loads(p.read_text()) for p in (a5 / "x3c" / "done").glob("*.json")]).pivot_table(
        index="seed", columns="agent", values="return")
    x3b = pd.read_csv(a5 / "x3b" / "runs.csv")
    cases = {w: x3b[(x3b.sigma == sg) & (x3b["lambda"] == lam) & ((x3b.costly == 1) if lam > 1 else x3b.costly.isna())
                    & (x3b.agent == "siw")].groupby("seed")["return"].mean() for w, sg, lam in (("easy", 1.0, 1.0), ("hard", 10.0, 8.0))}

    def ci(x):
        x = np.asarray(x, dtype=float)
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean(), x.mean() - h, x.mean() + h
    fmt = lambda t: f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"
    hard, easy = net.loc["hard"], net.loc["easy"]
    d_net, d_lib = ci(hard["siw"] - e2e["mlp_belief"]), ci(hard["siw"] - e2e["single_library"])
    rel = {w: cases[w].mean() / net.loc[w]["siw"].mean() - 1 for w in ("easy", "hard")}
    checks = pd.DataFrame([
        {"id": "hard_network_libraries_siw_beats_learners", "pass": bool(d_net[1] > 0 and d_lib[1] > 0),
         "detail": f"minus belief network {fmt(d_net)}, minus single library {fmt(d_lib)}"},
        {"id": "hard_case_libraries_within_15pct", "pass": bool(rel["hard"] >= -0.15),
         "detail": f"SIW over case libraries {cases['hard'].mean():.0f} vs over networks {hard['siw'].mean():.0f} ({rel['hard']:+.1%})"},
        {"id": "easy_case_libraries_within_15pct", "pass": bool(rel["easy"] >= -0.15),
         "detail": f"SIW over case libraries {cases['easy'].mean():.0f} vs over networks {easy['siw'].mean():.0f} ({rel['easy']:+.1%})"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    expl = [f"- hard: networks + SIW {hard['siw'].mean():.0f}, whole-action SIW {hard['siw_pure'].mean():.0f}, cost-sensitive MAP "
            f"{hard['map_stakes'].mean():.0f}, averaging {hard['avg'].mean():.0f}, oracle {hard['oracle'].mean():.0f}",
            f"- hard: SIW over networks minus over cases {fmt(ci(hard['siw'] - cases['hard']))}"]
    lines = ["# A6(iii): network libraries combined by the rules (A5 seeds 110-119)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "Exploratory:", ""] + expl
    (out / "SUMMARY_A5.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "a6_netlib"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grade-a5", action="store_true")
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
    if args.grade_a5:
        grade_a5(out)


if __name__ == "__main__":
    main()
