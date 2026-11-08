#!/usr/bin/env python
"""X6: ProtoHedge's own configuration (Faloughi, Guo & Luk, ICAIF 2025, Table 1). First reproduce the paper's gap between
ProtoHedge and Deep Hedging, then test regime-aware ProtoHedge in that configuration.
Protocol: configs/x6_protocol.yaml; pre-registration in the decision log (2026-11-08).

The paper's Table 1 is the simple world's defaults (costs, trade bounds, option maturity 4 steps, vol 0.2, vol-of-vol 0.5,
mean reversion 2.0 / 0.1) with 20 steps of dt = 0.02, 800 epochs, batch 32, Adam 1e-3, CVaR at 50% as the objective,
10,000 training paths, 1,000 validation paths, and K = 100 (Black-Scholes) or 500 (stochastic volatility) prototypes.

Agents (the world's K is the total number of cases, so every case-based agent has the same budget):
  dh_none        Deep Hedging (the paper's baseline)
  proto_single   ProtoHedge with K cases                     (X2's code, run_x2_protohedge_sim.task)
  regime_stakes  two regime libraries of K/2, stakes rule    (X2's code)
  regime_avg     the same libraries, averaged                (X2's code)
  r3_stakes      three regime libraries of about K/3 each, stakes rule (settings arm; 3-state HMM)
  small_single   ProtoHedge with 16 cases                    (settings arm: X5's library size)
  small_stakes   two regime libraries of 8 cases             (settings arm: X5's library size)

Usage:  python scripts/run_x6_protohedge_paper.py --task SV regime_stakes 6
        python scripts/run_x6_protohedge_paper.py --smoke
        python scripts/run_x6_protohedge_paper.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml

import run_x2_protohedge_sim as X2

PROTO = yaml.safe_load((ROOT / "configs" / "x6_protocol.yaml").read_text())
OUT = ROOT / "results" / "x6"


def build_world(mode: str, n: int, seed: int, world_cfg: dict):
    from protorl.finance import deephedging_module
    wt = deephedging_module("world_torch")
    return wt.SimpleWorld_Spot_ATM({**world_cfg, **PROTO["worlds"][mode]["overrides"], "samples": n, "seed": seed})


X2.build_world = build_world                     # X2.task builds its worlds through this module-level name


def path_beliefs_full(hmm, r: np.ndarray) -> np.ndarray:
    """The causal filter of X2.path_beliefs, returning every regime's probability: shape (n, steps, R)."""
    w, v = np.linalg.eig(hmm.A.T)
    pi = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
    b = np.tile(pi / pi.sum(), (len(r), 1))
    out = np.empty(r.shape + (len(pi),))
    for t in range(r.shape[1]):
        out[:, t] = b
        l = np.exp(-0.5 * (r[:, t:t + 1] - hmm.mean) ** 2 / hmm.var) / np.sqrt(hmm.var)
        q = b * l
        b = (q / q.sum(1, keepdims=True)) @ hmm.A
    return out


def task_r3(mode: str, seed: int, proto: dict, out: str, R: int = 3) -> dict:
    """X2.task's regime_stakes with R regimes: an R-state HMM on training returns, one library of about K_total/R cases
    per regime (cases from states where the regime is the most likely, or the 5K highest-belief states if fewer), the
    stakes rule c_i proportional to b_i sigma_i^2. Everything else as X2.task."""
    import torch
    from protorl.actors import extract_medoids
    from protorl.filters.hmm import GaussianHMM
    from protorl.finance import deephedging_modules
    from protorl.finance.regime_agents import MultiRegimeProtoHedgeAgent

    torch.set_num_threads(1)
    agents_m, gym_m, obj_m, trainer_m, base_m = deephedging_modules()
    sizes, ws = proto["sizes"], proto["world_seeds"]
    worlds = {k: build_world(mode, sizes[k], ws[k], proto["world"]) for k in ("train", "val", "test")}
    hmm = GaussianHMM.fit(X2.returns(worlds["train"]).reshape(-1), R=R, n_init=10, seed=0)
    names = [f"belief_{i}" for i in range(R)]
    for w in worlds.values():
        B = path_beliefs_full(hmm, X2.returns(w)).astype(np.float32)
        for i, nm in enumerate(names):
            w.data.features.per_step[nm] = B[..., i]
    torch.manual_seed(seed)
    data = {k: base_m.torchCast(w.torch_data) for k, w in worlds.items()}
    states = X2.delta_states(worlds["train"])
    bel = np.stack([np.asarray(worlds["train"].data.features.per_step[nm], float).reshape(-1) for nm in names], -1)
    mean, std = states.mean(0), states.std(0) + 1e-6
    low, high = data["train"]["market"]["lbnd_a"][0, 0, :].cpu(), data["train"]["market"]["ubnd_a"][0, 0, :].cpu()
    n_inst = worlds["train"].nInst
    K_total = proto["worlds"][mode]["K"]
    Ks = [K_total // R + (i < K_total % R) for i in range(R)]

    def library(mask, k):
        s = states[mask]
        P = s[extract_medoids((s - mean) / std, k, seed=seed)].astype(np.float32)
        return agents_m.ProtoHedgeAgent(input_dim=P.shape[1], num_prototypes=len(P), output_dim=n_inst, prototype_init=P,
                                        feature_mean=mean.astype(np.float32), feature_std=std.astype(np.float32),
                                        action_low=low, action_high=high)

    def regime_mask(i, k):
        m = bel.argmax(1) == i
        if m.sum() < 5 * k:
            m = np.zeros(len(bel), bool)
            m[np.argsort(-bel[:, i])[:5 * k]] = True
        return m

    libs = [library(regime_mask(i, Ks[i]), Ks[i]) for i in range(R)]
    agent = MultiRegimeProtoHedgeAgent(libs, "stakes", hmm.var)
    gym = gym_m.DeepHedgingGymTorch(agent=agent, objective=obj_m.HedgingObjective("cvar", 1.0), feature_names=X2.MARKET + names)
    trainer = trainer_m.TrainerTorch(gym, lr=1e-3)
    t0 = time.time()
    epochs = proto["epochs"]
    trainer.train(train_data=data["train"], val_data=data["val"], train_weights=worlds["train"].sample_weights,
                  val_weights=worlds["val"].sample_weights, n_epochs=epochs, epoch_refresh=max(1, epochs // 10),
                  selection_metric="val_loss", selection_alpha_action_abs=0.005, selection_alpha_delta_abs=0.01,
                  selection_alpha_bound_occupancy=0.1)
    with torch.no_grad():
        res = gym(data["test"])
    lo = res["liability_offset"].detach().cpu().numpy().astype(float)
    ep = Path(out) / "episodes"
    ep.mkdir(parents=True, exist_ok=True)
    np.save(ep / f"{mode}_r3_stakes_s{seed}.npy", lo)
    return {"world": mode, "agent": "r3_stakes", "seed": seed, "mean": lo.mean(), "cvar50": X2.cvar(lo, 0.5),
            "cvar05": X2.cvar(lo), "cvar01": X2.cvar(lo, 0.01), "train_secs": time.time() - t0,
            "hmm_vols": str(np.round(np.sqrt(hmm.var / proto["world"]["dt"]), 3).tolist()), "cases": str(Ks)}


AGENTS = {  # label -> (X2 agent, cases per regime library as a function of the world's K)
    "dh_none": ("dh_none", lambda K: 1),
    "proto_single": ("proto_single", lambda K: K // 2),        # X2 gives the single library 2 x cases_per_library
    "regime_stakes": ("regime_stakes", lambda K: K // 2),
    "regime_avg": ("regime_avg", lambda K: K // 2),
    "small_single": ("proto_single", lambda K: 8),
    "small_stakes": ("regime_stakes", lambda K: 8),
}


def run_task(mode: str, agent: str, seed: int, proto: dict, out: Path) -> None:
    f = out / "runs" / f"{mode}_{agent}_s{seed}.json"
    if f.exists():
        return
    t0 = time.time()
    if agent == "r3_stakes":
        r = task_r3(mode, seed, proto, str(out))
    else:
        base, k = AGENTS[agent]
        tmp = out / "tmp" / f"{mode}_{agent}_s{seed}"
        r = X2.task(mode, base, seed, {**proto, "cases_per_library": k(proto["worlds"][mode]["K"])}, str(tmp))
        lo = np.load(tmp / "episodes" / f"{mode}_{base}_s{seed}.npy")
        (out / "episodes").mkdir(parents=True, exist_ok=True)
        np.save(out / "episodes" / f"{mode}_{agent}_s{seed}.npy", lo)
        (tmp / "episodes" / f"{mode}_{base}_s{seed}.npy").unlink()
        r.update(agent=agent, cvar01=X2.cvar(lo, 0.01))
    r["wall_secs"] = time.time() - t0
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()}))
    print(f"{mode} {agent} seed {seed}: CVaR50 {r['cvar50']:+.4f}, CVaR5 {r['cvar05']:+.4f}, mean {r['mean']:+.4f}, "
          f"{r['train_secs']:.0f}s training, {r['wall_secs']:.0f}s wall", flush=True)


def boot_change(out: Path, mode: str, a: str, b: str, seeds, idx: np.ndarray, alpha: float) -> np.ndarray:
    """Relative change in CVaR_alpha, (a - b) / |b| with CVaR averaged over seeds, for each bootstrap row of idx
    (row 0 = the point estimate). + = a has less risk."""
    A = np.stack([np.load(out / "episodes" / f"{mode}_{a}_s{s}.npy") for s in seeds])
    B = np.stack([np.load(out / "episodes" / f"{mode}_{b}_s{s}.npy") for s in seeds])
    res = []
    for i in idx:
        ca, cb = np.mean([X2.cvar(x[i], alpha) for x in A]), np.mean([X2.cvar(x[i], alpha) for x in B])
        res.append((ca - cb) / abs(cb))
    return np.array(res)


def grade() -> None:
    proto, out = PROTO, OUT
    runs = pd.DataFrame([json.loads(f.read_text()) for f in sorted((out / "runs").glob("*.json"))])
    seeds, n = proto["seeds"], proto["sizes"]["test"]
    fmt = lambda c: f"{c[0]:+.2%} [{np.quantile(c[1:], 0.025):+.2%}, {np.quantile(c[1:], 0.975):+.2%}]"
    lo = lambda c: np.quantile(c[1:], 0.025)
    rows, ch = [], {}
    pairs = [("proto_single", "dh_none"), ("regime_stakes", "proto_single"), ("regime_stakes", "dh_none"),
             ("regime_stakes", "regime_avg"), ("regime_avg", "proto_single"), ("r3_stakes", "regime_stakes"),
             ("r3_stakes", "proto_single"), ("small_stakes", "small_single"), ("proto_single", "small_single")]
    for k, mode in enumerate(proto["worlds"]):
        rng = np.random.default_rng([20261108, k])
        idx = np.vstack([np.arange(n), rng.integers(0, n, (2000, n))])
        for a, b in pairs:
            for alpha, name in ((0.5, "CVaR50"), (0.05, "CVaR5"), (0.01, "CVaR1")):
                try:
                    c = boot_change(out, mode, a, b, seeds, idx, alpha)
                except FileNotFoundError:
                    continue
                ch[(mode, a, b, name)] = c
                rows.append({"world": mode, "comparison": f"{a} vs {b}", "metric": name, "change": c[0], "lo": lo(c),
                             "hi": float(np.quantile(c[1:], 0.975))})
    comp = pd.DataFrame(rows)
    checks = []
    gate = {}
    for mode, paper in (("BS", -0.0040), ("SV", -0.0033)):
        c = ch.get((mode, "proto_single", "dh_none", "CVaR50"))
        if c is not None:
            gate[mode] = c[0] > -0.01
            checks.append((f"X6-0 {mode}: ProtoHedge within 1% of Deep Hedging in CVaR50 (paper {paper:+.2%})", gate[mode], fmt(c)))
    c = ch.get(("SV", "regime_stakes", "proto_single", "CVaR5"))
    if c is not None:
        checks.append(("X6-1 SV: regime-aware beats ProtoHedge in CVaR5, lower bound > 0", lo(c) > 0, fmt(c)))
    c = ch.get(("SV", "regime_stakes", "proto_single", "CVaR50"))
    if c is not None:
        checks.append(("X6-2 SV: regime-aware non-inferior to ProtoHedge in CVaR50, lower bound > -1%", lo(c) > -0.01, fmt(c)))
    c = ch.get(("BS", "regime_stakes", "proto_single", "CVaR5"))
    if c is not None:
        checks.append(("X6-3 BS: regime-aware non-inferior to ProtoHedge in CVaR5, lower bound > -1%", lo(c) > -0.01, fmt(c)))
    c = ch.get(("SV", "small_stakes", "small_single", "CVaR5"))
    if c is not None:
        checks.append(("X6-4 SV, X5's library size (8 per regime vs 16): regime-aware beats ProtoHedge in CVaR5, lower bound > 0",
                       lo(c) > 0, fmt(c)))
    lines = ["# X6: ProtoHedge's own configuration (20 steps, 800 epochs, K = 100 / 500 cases)", "",
             "| Pre-registered check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {a} | {'✓' if p else '✗'} | {d} |" for a, p, d in checks]
    if gate and not all(gate.values()):
        lines += ["", "**The replication gate failed in at least one world: X6-1 to X6-3 are reported but do not count as a "
                  "test in the paper's regime (pre-registered).**"]
    lines += ["", "| World | Comparison | Metric | Change (+ = less risk) | 95% interval |", "|---|---|---|---|---|"]
    lines += [f"| {r.world} | {r.comparison} | {r.metric} | {r.change:+.2%} | [{r.lo:+.2%}, {r.hi:+.2%}] |" for r in comp.itertuples()]
    if len(runs):
        summ = runs.groupby(["world", "agent"])[["mean", "cvar50", "cvar05", "cvar01", "train_secs"]].mean()
        cnt = runs.groupby(["world", "agent"]).size()
        lines += ["", "| World | Agent | Mean | CVaR50 | CVaR5 | CVaR1 | Training (h) | runs |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {w} | {a} | {r['mean']:+.4f} | {r.cvar50:+.4f} | {r.cvar05:+.4f} | {r.cvar01:+.4f} | {r.train_secs / 3600:.1f} | "
                  f"{cnt[(w, a)]} |" for (w, a), r in summ.iterrows()]
        lines += ["", f"HMM volatilities (annualised): {runs.groupby('world').hmm_vols.first().to_dict()}",
                  "", "Paper (Table 2, CVaR50 utility): ProtoHedge vs DH -0.40% (BS), -0.33% (SV); implied DH utility about "
                  "-0.058 (BS) and -0.090 (SV); unhedged about -0.104 and -0.125."]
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
        proto = {**PROTO, "epochs": 2, "sizes": {"train": 500, "val": 200, "test": 500}}
        for mode in PROTO["worlds"]:
            for agent in PROTO["agents"]:
                run_task(mode, agent, PROTO["seeds"][0], proto, ROOT / "results" / "x6_smoke")
    else:
        mode, agent, seed = args.task
        assert mode in PROTO["worlds"] and agent in PROTO["agents"] and int(seed) in PROTO["seeds"]
        run_task(mode, agent, int(seed), PROTO, OUT)


if __name__ == "__main__":
    main()
