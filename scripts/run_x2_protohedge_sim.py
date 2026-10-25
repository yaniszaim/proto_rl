#!/usr/bin/env python
"""X2: regime-aware ProtoHedge on ProtoHedge's own simulated benchmarks (Black-Scholes and stochastic volatility).
Protocol: configs/x2_protocol.yaml.

The Deep Hedging / ProtoHedge simple world (deephedging.world_torch.SimpleWorld_Spot_ATM: a short at-the-money call
over 10 steps), in Black-Scholes mode (constant volatility, hedged with the spot only) and in its default
stochastic-volatility mode (mean-reverting log realised and implied volatilities, vol-of-vol 0.5, hedged with the spot
and a short-dated at-the-money call).
Neither world has discrete regimes: this asks whether the regime structure costs anything where regimes are only an
approximation (BS: none; SV: a continuous volatility). The belief comes from a 2-state Gaussian HMM fitted on the
training paths' spot returns, filtered causally along each path.
Agents (D2's, without the oracles): regime_stakes, regime_avg (one ProtoHedge library per regime), proto_single,
proto_belief (ProtoSAC-style), dh_none, dh_belief; the study's CVaR objective and checkpoint selection.

Usage:  python scripts/run_x2_protohedge_sim.py [--workers 3] [--smoke]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm

from protorl.utils import run_manifest, save_json

AGENTS = ["regime_stakes", "regime_avg", "proto_single", "proto_belief", "dh_none", "dh_belief"]
MARKET = ["delta", "price", "time_left"]


def cvar(x: np.ndarray, a: float = 0.05) -> float:
    k = max(1, int(np.ceil(a * len(x))))
    return float(np.sort(x)[:k].mean())


def build_world(mode: str, n: int, seed: int, world_cfg: dict):
    from protorl.finance import deephedging_module
    wt = deephedging_module("world_torch")
    return wt.SimpleWorld_Spot_ATM({**world_cfg, "black_scholes": mode == "BS", "samples": n, "seed": seed})


def returns(world) -> np.ndarray:
    s = np.asarray(world.details.spot_all, dtype=float)
    return np.diff(np.log(s), axis=1)                                    # (n, steps)


def path_beliefs(hmm, r: np.ndarray) -> np.ndarray:
    """P(volatile) before each decision, using the returns observed so far on that path (causal), shape (n, steps)."""
    w, v = np.linalg.eig(hmm.A.T)
    pi = np.abs(np.real(v[:, np.argmin(np.abs(w - 1))]))
    b = np.tile(pi / pi.sum(), (len(r), 1))
    out = np.empty(r.shape)
    for t in range(r.shape[1]):
        out[:, t] = b[:, 1]
        l = np.exp(-0.5 * (r[:, t:t + 1] - hmm.mean) ** 2 / hmm.var) / np.sqrt(hmm.var)
        q = b * l
        b = (q / q.sum(1, keepdims=True)) @ hmm.A
    return out


def delta_states(world) -> np.ndarray:
    """States (holdings, prices, time left) visited by Black-Scholes delta hedging of the liability with the spot at
    the implied volatility (the empirical study's 'spot_delta' source); other instruments are held at zero."""
    f = world.data.features.per_step
    spot, iv, tl = np.asarray(f.spot, float), np.asarray(f.ivol, float), np.asarray(f.time_left, float)
    m = world.nInst
    price = np.asarray(f.price, float).reshape(len(spot), spot.shape[1], m)
    d1 = (np.log(spot) + 0.5 * iv ** 2 * tl) / (iv * np.sqrt(tl))
    prev = np.c_[np.zeros(len(spot)), norm.cdf(d1)[:, :-1]]
    hold = np.zeros((len(spot), spot.shape[1], m))
    hold[..., 0] = prev
    st = np.concatenate([hold, price, tl[..., None]], -1)
    return st.reshape(-1, 2 * m + 1)


def task(mode: str, agent_name: str, seed: int, proto: dict, out: str) -> dict:
    import torch
    from protorl.actors import extract_medoids
    from protorl.filters.hmm import GaussianHMM
    from protorl.finance import deephedging_modules
    from protorl.finance.regime_agents import RegimeProtoHedgeAgent

    torch.set_num_threads(1)
    agents_m, gym_m, obj_m, trainer_m, base_m = deephedging_modules()
    sizes, ws = proto["sizes"], proto["world_seeds"]
    worlds = {k: build_world(mode, sizes[k], ws[k], proto["world"]) for k in ("train", "val", "test")}
    hmm = GaussianHMM.fit(returns(worlds["train"]).reshape(-1), R=2, n_init=10, seed=0)
    for w in worlds.values():
        w.data.features.per_step["belief"] = path_beliefs(hmm, returns(w)).astype(np.float32)
    torch.manual_seed(seed)
    data = {k: base_m.torchCast(w.torch_data) for k, w in worlds.items()}
    states = delta_states(worlds["train"])
    bel = np.asarray(worlds["train"].data.features.per_step["belief"], float).reshape(-1)
    mean, std = states.mean(0), states.std(0) + 1e-6
    low, high = data["train"]["market"]["lbnd_a"][0, 0, :].cpu(), data["train"]["market"]["ubnd_a"][0, 0, :].cpu()
    n_inst = worlds["train"].nInst
    K = proto["cases_per_library"]

    def cases(mask, k):
        s = states[mask]
        return s[extract_medoids((s - mean) / std, k, seed=seed)].astype(np.float32)

    def library(P, extra=None):
        m, sd = mean, std
        if extra is not None:
            P = np.c_[P, extra].astype(np.float32)
            m, sd = np.r_[mean, 0.5], np.r_[std, 0.5]
        return agents_m.ProtoHedgeAgent(input_dim=P.shape[1], num_prototypes=len(P), output_dim=n_inst, prototype_init=P,
                                        feature_mean=m.astype(np.float32), feature_std=sd.astype(np.float32),
                                        action_low=low, action_high=high)

    def regime_mask(i):
        """States where regime i is the most likely; if fewer than 5K (a regime the HMM never favours, as in
        Black-Scholes where there are no regimes), the 5K states with the highest belief in it."""
        p_i = bel if i == 1 else 1 - bel
        m = p_i > 0.5 if i == 1 else p_i >= 0.5
        if m.sum() < 5 * K:
            m = np.zeros(len(bel), bool)
            m[np.argsort(-p_i)[:5 * K]] = True
        return m

    if agent_name.startswith("regime_"):
        libs = [library(cases(regime_mask(0), K)), library(cases(regime_mask(1), K))]
        agent, feats = RegimeProtoHedgeAgent(libs, agent_name.split("_", 1)[1], hmm.var), MARKET + ["belief"]
    elif agent_name == "proto_single":
        agent, feats = library(cases(np.ones(len(bel), bool), 2 * K)), MARKET
    elif agent_name == "proto_belief":
        idx = extract_medoids(np.c_[(states - mean) / std, (bel - 0.5) / 0.5], 2 * K, seed=seed)
        agent, feats = library(states[idx].astype(np.float32), extra=bel[idx]), MARKET + ["belief"]
    else:
        feats = MARKET + (["belief"] if agent_name == "dh_belief" else [])
        agent = agents_m.VanillaHedgeAgent(input_dim=2 * n_inst + 1 + (agent_name == "dh_belief"), output_dim=n_inst)
    gym = gym_m.DeepHedgingGymTorch(agent=agent, objective=obj_m.HedgingObjective("cvar", 1.0), feature_names=feats)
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
    np.save(ep / f"{mode}_{agent_name}_s{seed}.npy", lo)
    vol0 = path_beliefs(hmm, returns(worlds["test"]))[:, -1] > 0.5
    return {"world": mode, "agent": agent_name, "seed": seed, "mean": lo.mean(), "cvar50": cvar(lo, 0.5), "cvar05": cvar(lo),
            "cvar05_late_volatile": cvar(lo[vol0]) if vol0.any() else np.nan, "train_secs": time.time() - t0,
            "hmm_vols": str(np.round(np.sqrt(hmm.var / proto["world"]["dt"]), 3).tolist())}


def paired(out: Path, mode: str, a: str, b: str, seeds, n_boot: int = 2000, seed: int = 0):
    """Relative CVaR5 change (a - b) / |b|, CVaR averaged over seeds; bootstrap over test paths (same indices for all)."""
    A = np.stack([np.load(out / "episodes" / f"{mode}_{a}_s{s}.npy") for s in seeds])
    B = np.stack([np.load(out / "episodes" / f"{mode}_{b}_s{s}.npy") for s in seeds])
    stat = lambda i: (np.mean([cvar(x[i]) for x in A]) - np.mean([cvar(x[i]) for x in B])) / abs(np.mean([cvar(x[i]) for x in B]))
    rng = np.random.default_rng(seed)
    n = A.shape[1]
    boots = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    return stat(np.arange(n)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    proto = yaml.safe_load((ROOT / "configs" / "x2_protocol.yaml").read_text())
    out = ROOT / "results" / ("x2_smoke" if args.smoke else "x2")
    if args.smoke:
        proto.update(epochs=3, seeds=proto["seeds"][:1])
        proto["sizes"] = {"train": 500, "val": 200, "test": 500}
    out.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(task, m, a, s, proto, str(out)) for m in proto["worlds"] for a in AGENTS for s in proto["seeds"]]
        for f in as_completed(futs):
            r = f.result()
            rows.append(r)
            print(f"[{time.time() - t0:5.0f}s] {r['world']} {r['agent']:14s} seed {r['seed']}: CVaR5 {r['cvar05']:+.4f} "
                  f"mean {r['mean']:+.4f}", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    summ = runs.groupby(["world", "agent"])[["mean", "cvar50", "cvar05"]].mean()
    summ.to_csv(out / "summary.csv")
    save_json(run_manifest(experiment="X2", smoke=args.smoke, protocol=proto, wall_seconds=time.time() - t0), out / "manifest.json")
    lines = ["# X2: regime-aware ProtoHedge on ProtoHedge's simulated benchmarks (Black-Scholes, stochastic volatility)", "",
             f"HMM volatilities (annualised) by world: {runs.groupby('world').hmm_vols.first().to_dict()}", "",
             "| World | Agent | Mean | CVaR50 | CVaR5 |", "|---|---|---|---|---|"]
    lines += [f"| {w} | {a} | {r['mean']:+.4f} | {r.cvar50:+.4f} | {r.cvar05:+.4f} |" for (w, a), r in summ.iterrows()]
    if not args.smoke:
        crit, rows2 = proto["criteria"], []
        for m in proto["worlds"]:
            e, lo, hi = paired(out, m, "regime_stakes", "proto_single", proto["seeds"])
            rows2.append({"id": f"{m}_noninferior_to_proto_single", "pass": bool(lo > -crit["noninferiority_margin"]),
                          "detail": f"CVaR5 change {e:+.1%} [{lo:+.1%}, {hi:+.1%}] (non-inferior if above -{crit['noninferiority_margin']:.0%})"})
            for b in ("regime_avg", "proto_belief", "dh_none", "dh_belief"):
                e, lo, hi = paired(out, m, "regime_stakes", b, proto["seeds"])
                rows2.append({"id": f"exploratory_{m}_stakes_vs_{b}", "pass": None, "detail": f"{e:+.1%} [{lo:+.1%}, {hi:+.1%}]"})
            e, lo, hi = paired(out, m, "dh_belief", "dh_none", proto["seeds"])
            rows2.append({"id": f"exploratory_{m}_dh_belief_vs_dh_none", "pass": None, "detail": f"{e:+.1%} [{lo:+.1%}, {hi:+.1%}]"})
        checks = pd.DataFrame(rows2)
        checks.to_csv(out / "predictions_check.csv", index=False)
        ok = bool(checks[checks["pass"].notna()]["pass"].all())
        lines = lines[:2] + [f"**Pre-registered (no cost where regimes are only an approximation):** regime-aware ProtoHedge "
                             f"non-inferior to single-library ProtoHedge in both worlds -> **{'MET' if ok else 'NOT MET'}**.", "",
                             "| Check | Pass | Detail |", "|---|---|---|"] \
            + [f"| {c['id']} | {'' if c['pass'] is None else ('✓' if c['pass'] else '✗')} | {c['detail']} |" for _, c in checks.iterrows()] \
            + [""] + lines[2:]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
