#!/usr/bin/env python
"""X5: regime-aware ProtoHedge against ProtoHedge on ProtoHedge's simulated benchmarks, on fresh seeds and fresh paths,
across the strength of stochastic volatility. Protocol: configs/x5_protocol.yaml; pre-registration in the decision log.

X2's design unchanged (scripts/run_x2_protohedge_sim.py: the Deep Hedging / ProtoHedge simple world, a short
at-the-money call over 10 steps; 2-state Gaussian HMM on training returns, filtered causally; one ProtoHedge library of 8
real delta-hedge states per regime; the study's CVaR objective and checkpoint selection), with:
  * worlds: Black-Scholes and the stochastic-volatility world at vol-of-vol 0.25, 0.5 (X2's) and 1.0 (realised and
    implied together), everything else at the simple world's defaults;
  * fresh model seeds and fresh path seeds.
One task per (world, agent, seed), so runs are resumable: a task whose result file exists is skipped.

Usage:  python scripts/run_x5_protohedge_sweep.py --task SV_vv1.0 regime_stakes 3
        python scripts/run_x5_protohedge_sweep.py --smoke
        python scripts/run_x5_protohedge_sweep.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml

import run_x2_protohedge_sim as X2

PROTO = yaml.safe_load((ROOT / "configs" / "x5_protocol.yaml").read_text())
OUT = ROOT / "results" / "x5"


def build_world(mode: str, n: int, seed: int, world_cfg: dict):
    """X2's build_world with the per-world overrides of the protocol (mode = a key of PROTO['worlds'])."""
    from protorl.finance import deephedging_module
    wt = deephedging_module("world_torch")
    over = PROTO["worlds"][mode]
    return wt.SimpleWorld_Spot_ATM({**world_cfg, **over, "samples": n, "seed": seed})


X2.build_world = build_world                     # X2.task builds its worlds through this module-level name


def run_task(mode: str, agent: str, seed: int, proto: dict, out: Path) -> None:
    f = out / "runs" / f"{mode}_{agent}_s{seed}.json"
    if f.exists():
        return
    r = X2.task(mode, agent, seed, proto, str(out))
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()}))
    print(f"{mode} {agent} seed {seed}: CVaR5 {r['cvar05']:+.4f}, mean {r['mean']:+.4f}, {r['train_secs']:.0f}s", flush=True)


def boot_change(out: Path, mode: str, a: str, b: str, seeds, idx: np.ndarray) -> np.ndarray:
    """Relative CVaR5 change (a - b) / |b| (CVaR averaged over seeds) for each bootstrap index row of idx."""
    A = np.stack([np.load(out / "episodes" / f"{mode}_{a}_s{s}.npy") for s in seeds])
    B = np.stack([np.load(out / "episodes" / f"{mode}_{b}_s{s}.npy") for s in seeds])
    res = []
    for i in idx:
        ca, cb = np.mean([X2.cvar(x[i]) for x in A]), np.mean([X2.cvar(x[i]) for x in B])
        res.append((ca - cb) / abs(cb))
    return np.array(res)


def grade() -> None:
    proto, out = PROTO, OUT
    runs = pd.DataFrame([json.loads(f.read_text()) for f in sorted((out / "runs").glob("*.json"))])
    seeds, n = proto["seeds"], proto["sizes"]["test"]
    rows, change = [], {}
    for k, mode in enumerate(proto["worlds"]):
        rng = np.random.default_rng([20261107, k])
        idx = np.vstack([np.arange(n), rng.integers(0, n, (2000, n))])          # row 0 = the point estimate
        for b in [x for x in proto["agents"] if x != "regime_stakes"]:
            try:
                ch = boot_change(out, mode, "regime_stakes", b, seeds, idx)
            except FileNotFoundError:
                continue
            change[(mode, b)] = ch
            rows.append({"world": mode, "comparison": f"regime_stakes vs {b}", "change": ch[0],
                         "lo": float(np.quantile(ch[1:], 0.025)), "hi": float(np.quantile(ch[1:], 0.975))})
    comp = pd.DataFrame(rows)
    checks = []
    get = lambda m: change.get((m, "proto_single"))
    if get("SV_vv0.5") is not None:
        c = get("SV_vv0.5")
        checks.append(("X5-1 SV (X2's world): regime-aware beats ProtoHedge, lower bound > 0", np.quantile(c[1:], 0.025) > 0,
                       f"{c[0]:+.2%} [{np.quantile(c[1:], 0.025):+.2%}, {np.quantile(c[1:], 0.975):+.2%}]"))
    if get("SV_vv1.0") is not None and get("SV_vv0.25") is not None:
        d = get("SV_vv1.0") - get("SV_vv0.25")                                   # independent paths per world
        checks.append(("X5-2 the gain grows with vol-of-vol: gain(1.0) - gain(0.25), lower bound > 0",
                       np.quantile(d[1:], 0.025) > 0, f"{d[0]:+.2%} [{np.quantile(d[1:], 0.025):+.2%}, {np.quantile(d[1:], 0.975):+.2%}]"))
    if get("BS") is not None:
        c = get("BS")
        checks.append(("X5-3 Black-Scholes: non-inferior, lower bound > -1%", np.quantile(c[1:], 0.025) > -0.01,
                       f"{c[0]:+.2%} [{np.quantile(c[1:], 0.025):+.2%}, {np.quantile(c[1:], 0.975):+.2%}]"))
    wins = [m for m in proto["worlds"] if get(m) is not None and np.quantile(get(m)[1:], 0.025) > 0]
    if all(get(m) is not None for m in proto["worlds"]):
        checks.append(("X5-4 beats ProtoHedge (lower bound > 0) in at least 3 of the 4 worlds", len(wins) >= 3, ", ".join(wins) or "none"))
    summ = runs.groupby(["world", "agent"])[["mean", "cvar50", "cvar05"]].mean() if len(runs) else pd.DataFrame()
    lines = ["# X5: regime-aware ProtoHedge vs ProtoHedge, fresh seeds and paths, across vol-of-vol", "",
             "| Pre-registered check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {a} | {'✓' if p else '✗'} | {d} |" for a, p, d in checks]
    lines += ["", "| World | Comparison (test CVaR5 change, + = less tail risk) | Change | 95% interval |", "|---|---|---|---|"]
    lines += [f"| {r.world} | {r.comparison} | {r.change:+.2%} | [{r.lo:+.2%}, {r.hi:+.2%}] |" for r in comp.itertuples()]
    if len(summ):
        lines += ["", "| World | Agent | Mean | CVaR50 | CVaR5 | runs |", "|---|---|---|---|---|---|"]
        cnt = runs.groupby(["world", "agent"]).size()
        lines += [f"| {w} | {a} | {r['mean']:+.4f} | {r.cvar50:+.4f} | {r.cvar05:+.4f} | {cnt[(w, a)]} |" for (w, a), r in summ.iterrows()]
        lines += ["", f"HMM volatilities (annualised): {runs.groupby('world').hmm_vols.first().to_dict()}"]
    comp.to_csv(out / "comparisons.csv", index=False)
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", nargs=3, metavar=("WORLD", "AGENT", "SEED"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grade", action="store_true")
    args = ap.parse_args()
    if args.grade:
        grade()
    elif args.smoke:
        proto = {**PROTO, "epochs": 3, "sizes": {"train": 500, "val": 200, "test": 500}}
        for mode in PROTO["worlds"]:
            for agent in PROTO["agents"]:
                run_task(mode, agent, PROTO["seeds"][0], proto, ROOT / "results" / "x5_smoke")
    else:
        mode, agent, seed = args.task
        assert mode in PROTO["worlds"] and agent in PROTO["agents"] and int(seed) in PROTO["seeds"]
        run_task(mode, agent, int(seed), PROTO, OUT)


if __name__ == "__main__":
    main()
