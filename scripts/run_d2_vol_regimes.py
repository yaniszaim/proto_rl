#!/usr/bin/env python
"""D2 (L1): hedging under volatility regimes, simulated, in the existing Deep Hedging / ProtoHedge code.

A short at-the-money call is hedged daily for 20 days in a market whose volatility switches between 15%
and 35% (daily persistence 0.98); the regime is inferred from returns by the exact filter. Every agent is
trained with the same objective (the CVaR objective of the empirical ProtoHedge study, risk aversion 1),
optimiser, budget, training paths and seeds, and scored on the same test paths.

Agents (feature order: delta = current position, price, time_left, then belief or regime):
  regime_stakes    one ProtoHedge library per regime (8 cases each), stakes weighting (= SIW here, P4)
  regime_avg       the same libraries trained with averaging, c = b
  regime_map       the same with MAP
  regime_oracle    the same with the true regime (reference)
  proto_single     single-library ProtoHedge, 16 cases, no belief
  proto_belief     single-library ProtoHedge, 16 cases, belief as an extra coordinate (ProtoSAC-style)
  dh_none / dh_belief / dh_regime   Deep Hedging network without the belief, with it, with the true regime
Cases are k-means medoids of states visited by Black-Scholes delta hedging at the belief-weighted
volatility (as the empirical study's 'spot_delta' source), pooled per regime by the tracker's most likely
regime for the regime libraries.

Usage:  python scripts/run_d2_vol_regimes.py [--workers 8] [--epochs 400] [--seeds 0 1 2] [--smoke]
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

from protorl.finance import RegimeVolConfig, RegimeVolWorld
from protorl.utils import run_manifest, save_json

AGENTS = ["regime_stakes", "regime_avg", "regime_map", "regime_oracle", "proto_single", "proto_belief",
          "dh_none", "dh_belief", "dh_regime"]
BASE_FEATURES = ["delta", "price", "time_left"]
WORLD_SEEDS = {"train": 101, "val": 102, "test": 103}


def cvar(x: np.ndarray, alpha: float = 0.05) -> float:
    k = max(1, int(np.ceil(alpha * len(x))))
    return float(np.sort(x)[:k].mean())


def task(agent_name: str, seed: int, cfg_dict: dict, sizes: dict, epochs: int, out: str) -> dict:
    import torch

    from protorl.actors import extract_medoids
    from protorl.finance import deephedging_modules
    from protorl.finance.regime_agents import RegimeProtoHedgeAgent

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    agents_m, gym_m, obj_m, trainer_m, base_m = deephedging_modules()
    base = RegimeVolConfig(**cfg_dict)
    worlds = {k: RegimeVolWorld(replace(base, n_samples=sizes[k], seed=WORLD_SEEDS[k])) for k in WORLD_SEEDS}
    data = {k: base_m.torchCast(w.torch_data) for k, w in worlds.items()}

    states = worlds["train"].delta_states("belief")[:, [1, 0, 2]]           # (position, price, time_left)
    bel = worlds["train"].details["belief"].reshape(-1)
    mean, std = states.mean(0), states.std(0)

    def cases(mask, K):
        s = states[mask]
        return s[extract_medoids((s - mean) / std, K, seed=seed)].astype(np.float32)

    def proto(P, extra=None):
        m, sd = mean, std
        if extra is not None:                                               # belief as an extra coordinate
            P = np.c_[P, extra].astype(np.float32)
            m, sd = np.r_[mean, 0.5], np.r_[std, 0.5]
        return agents_m.ProtoHedgeAgent(input_dim=P.shape[1], num_prototypes=len(P), output_dim=1, prototype_init=P,
                                        feature_mean=m.astype(np.float32), feature_std=sd.astype(np.float32),
                                        action_low=torch.tensor([-base.action_bound]),
                                        action_high=torch.tensor([base.action_bound]))

    if agent_name.startswith("regime_"):
        rule = agent_name.split("_", 1)[1]
        libs = [proto(cases(bel <= 0.5, 8)), proto(cases(bel > 0.5, 8))]
        agent = RegimeProtoHedgeAgent(libs, rule, base.stakes)
        feats = BASE_FEATURES + (["regime"] if rule == "oracle" else ["belief"])
    elif agent_name == "proto_single":
        agent, feats = proto(cases(np.ones(len(bel), bool), 16)), BASE_FEATURES
    elif agent_name == "proto_belief":
        idx = extract_medoids(np.c_[(states - mean) / std, (bel - 0.5) / 0.5], 16, seed=seed)
        agent, feats = proto(states[idx].astype(np.float32), extra=bel[idx]), BASE_FEATURES + ["belief"]
    else:
        extra = {"dh_none": [], "dh_belief": ["belief"], "dh_regime": ["regime"]}[agent_name]
        feats = BASE_FEATURES + extra
        agent = agents_m.VanillaHedgeAgent(input_dim=len(feats))
    gym = gym_m.DeepHedgingGymTorch(agent=agent, objective=obj_m.HedgingObjective("cvar", 1.0), feature_names=feats)
    trainer = trainer_m.TrainerTorch(gym, lr=1e-3)
    t0 = time.time()
    trainer.train(train_data=data["train"], val_data=data["val"], train_weights=worlds["train"].sample_weights,
                  val_weights=worlds["val"].sample_weights, n_epochs=epochs, epoch_refresh=max(1, epochs // 10),
                  selection_metric="val_loss", selection_alpha_action_abs=0.005,     # the empirical study's selection
                  selection_alpha_delta_abs=0.01, selection_alpha_bound_occupancy=0.1)
    with torch.no_grad():
        res = gym(data["test"])
    lo = res["liability_offset"].detach().cpu().numpy().astype(float)
    ep = Path(out) / "episodes"
    ep.mkdir(parents=True, exist_ok=True)
    np.save(ep / f"{agent_name}_s{seed}.npy", lo)
    z0 = worlds["test"].details["regime"][:, 0]
    return {"agent": agent_name, "seed": seed, "mean": lo.mean(), "cvar05": cvar(lo), "loss": float(res["loss"]),
            "cvar05_calm_start": cvar(lo[z0 == 0]), "cvar05_volatile_start": cvar(lo[z0 == 1]),
            "train_secs": time.time() - t0, "n_params": sum(p.numel() for p in agent.parameters())}


def paired_cvar_diff(out: Path, a: str, b: str, seeds, n_boot: int = 2000, seed: int = 0):
    """CVaR5(a) - CVaR5(b) on the shared test paths: metric per seed, then averaged over seeds; 95% bootstrap
    interval resampling test paths with the same indices for every seed and both agents."""
    A = np.stack([np.load(out / "episodes" / f"{a}_s{s}.npy") for s in seeds])
    B = np.stack([np.load(out / "episodes" / f"{b}_s{s}.npy") for s in seeds])
    est = float(np.mean([cvar(A[i]) - cvar(B[i]) for i in range(len(seeds))]))
    rng = np.random.default_rng(seed)
    n = A.shape[1]
    boots = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[k] = np.mean([cvar(A[i, idx]) - cvar(B[i, idx]) for i in range(len(seeds))])
    return est, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def grade(out: Path, summ: pd.DataFrame, seeds) -> pd.DataFrame:
    rows = []
    for other in ("proto_single", "regime_avg"):
        e, lo, hi = paired_cvar_diff(out, "regime_stakes", other, seeds)
        rows.append({"id": f"stakes_beats_{other}", "pass": lo > 0,
                     "detail": f"CVaR5 difference {e:+.4f} [{lo:+.4f}, {hi:+.4f}] (higher = less tail risk)"})
    c_s, c_d = summ.loc["regime_stakes", "cvar05"], summ.loc["dh_belief", "cvar05"]
    rows.append({"id": "close_to_dh_belief", "pass": c_s >= c_d - 0.10 * abs(c_d),
                 "detail": f"stakes {c_s:+.4f} vs Deep Hedging with belief {c_d:+.4f} (allowed: within 10%)"})
    for other in ("regime_map", "proto_belief", "regime_oracle", "dh_regime", "dh_none"):     # exploratory
        e, lo, hi = paired_cvar_diff(out, "regime_stakes", other, seeds)
        rows.append({"id": f"exploratory_stakes_vs_{other}", "pass": None, "detail": f"{e:+.4f} [{lo:+.4f}, {hi:+.4f}]"})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "d2"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = RegimeVolConfig()
    sizes = {"train": 10_000, "val": 4_000, "test": 20_000}
    epochs, seeds = args.epochs, args.seeds
    if args.smoke:
        sizes, epochs, seeds = {"train": 1_000, "val": 500, "test": 2_000}, 5, [0]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(task, a, s, asdict(cfg), sizes, epochs, str(out)) for s in seeds for a in AGENTS]
        for f in futs:
            r = f.result()
            rows.append(r)
            print(f"[{time.time() - t0:6.0f}s] {r['agent']:14s} seed {r['seed']}: mean {r['mean']:+.4f}  CVaR5 {r['cvar05']:+.4f}"
                  f"  ({r['train_secs']:.0f}s)", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    summ = runs.groupby("agent")[["mean", "cvar05", "cvar05_calm_start", "cvar05_volatile_start", "loss", "n_params"]].mean()
    summ = summ.reindex(AGENTS)
    summ.to_csv(out / "summary.csv")
    save_json(run_manifest(experiment="D2", smoke=args.smoke, world=asdict(cfg), sizes=sizes, epochs=epochs, seeds=seeds,
                           world_seeds=WORLD_SEEDS, wall_seconds=time.time() - t0), out / "manifest.json")
    lines = ["# D2: hedging under volatility regimes (simulated)", "",
             f"{len(seeds)} seeds, {epochs} epochs, test paths {sizes['test']}. Liability offset (higher is better); "
             "CVaR5 = mean of the worst 5% of test paths.", "",
             "| Agent | Mean | CVaR5 | CVaR5, calm start | CVaR5, volatile start | Parameters |", "|---|---|---|---|---|---|"]
    for a, r in summ.iterrows():
        lines.append(f"| {a} | {r['mean']:+.4f} | {r['cvar05']:+.4f} | {r['cvar05_calm_start']:+.4f} | "
                     f"{r['cvar05_volatile_start']:+.4f} | {int(r['n_params'])} |")
    if not args.smoke:
        checks = grade(out, summ, seeds)
        checks.to_csv(out / "predictions_check.csv", index=False)
        main3 = checks[checks.id.isin(["stakes_beats_proto_single", "stakes_beats_regime_avg", "close_to_dh_belief"])]
        ok = bool(main3["pass"].all())
        lines = lines[:3] + [f"**Pre-registered success (plan D2):** less tail risk than single-library ProtoHedge and than "
                             f"averaging, and close to Deep Hedging given the belief -> **{'MET' if ok else 'NOT MET'}**.", ""] \
            + ["| Check | Pass | Detail |", "|---|---|---|"] \
            + [f"| {c['id']} | {'' if c['pass'] is None else ('✓' if c['pass'] else '✗')} | {c['detail']} |"
               for _, c in checks.iterrows()] + [""] + lines[3:]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
