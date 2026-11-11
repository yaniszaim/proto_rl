#!/usr/bin/env python
"""X8: regime-aware ProtoHedge built on ProtoHedge's original TensorFlow code (see src/protorl/finance/tf_regime_proto.py),
against the original ProtoHedge and Deep Hedging trained by X7's pipeline (same worlds, trainer and prototype extraction).

  regime_<rule>   two original prototype layers of K/2 Deep-Hedging-visited states each, split by the HMM belief at the
                  state, combined by rule (stakes | avg | map) with the causal belief as a per-step input
  ph_belief       the original ProtoAgent with the belief as one more feature (prototypes in (belief, state))
  dh_belief       the original Deep Hedging network with the belief as one more feature
  ph, dh          X7's agents, re-evaluated here on the same test worlds (loaded from X7's training cache)

The HMM: 2-state Gaussian HMM on the training world's log returns (10 starts, seed 0), filtered causally on each path.
Test worlds: --phase dev uses seeds 41-45, --phase confirm seeds 61-70 (5,000 paths each), never used elsewhere.

Run with the TF 2.13 environment:
  /opt/anaconda3/envs/ph_tf213/bin/python scripts/x8_regime_ph_orig.py --world SV --seed 0 --agent regime_stakes --phase dev
  ... --grade --phase dev
Protocol: docs/decision_log.md (X8).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import x7_ph_orig as X7                                    # sets up the .ph_pkg import path and thread limits
import numpy as np

OUT = ROOT / "results" / "x8"
TEST = {"dev": list(range(41, 46)), "confirm": list(range(61, 71))}
X7_SEEDS = (0, 1, 2)                                       # model seeds whose Deep Hedging and ProtoHedge X7 trained
FAIL = -0.03                                               # a run "fails" if its test utility is >3% behind its seed's DH


def hmm_for(world):
    from protorl.filters.hmm import GaussianHMM
    from protorl.finance.tf_regime_proto import returns
    return GaussianHMM.fit(returns(world).reshape(-1), R=2, n_init=10, seed=0)


def tests(world_name: str, phase: str, hmm, smoke: bool):
    from protorl.finance.tf_regime_proto import add_belief
    X7.TEST_SEEDS = TEST[phase]
    ws = X7.test_worlds(world_name, 200 if smoke else None)
    for w in ws:
        add_belief(w, hmm)
    return ws


def trained(world_name: str, kind: str, seed: int, epochs: int, world, val_world, K: int | None = None,
            extra: dict | None = None, cache_tag: str | None = None, smoke: bool = False):
    """Build and train (or load from cache) one agent with X7's configuration."""
    from deephedging.gym import VanillaDeepHedgingGym
    from deephedging.trainer import train
    import tensorflow as tf
    tag = cache_tag or (f"{world_name}_ph{K}_s{seed}" if kind == "ph" else f"{world_name}_{kind}_s{seed}")  # X7's names
    base = X7.OUT if (kind in ("dh", "ph") and seed in X7_SEEDS) else OUT                     # X7's cache for its seeds
    cache = (OUT / "tf_cache" / f"smoke_{tag}") if smoke else base / "tf_cache" / tag
    c = X7.base_config(world_name, epochs, cache)
    if kind in ("dh", "dh_belief"):
        c.gym.agent.network.depth = 3
        c.gym.agent.network.activation = "softplus"
        c.gym.agent.init_delta.active = False
        if kind == "dh_belief":
            c.gym.agent.features = ["price", "delta", "time_left", "belief"]
    elif kind == "ph":
        c.gym.agent.agent_type = "protopnet"
        c.gym.agent.features = ["price", "delta", "time_left"]
        c.gym.agent.prototype_path = extra["path"]
    elif kind == "ph_belief":
        c.gym.agent.agent_type = "protopnet"
        c.gym.agent.features = ["price", "delta", "time_left", "belief"]
        c.gym.agent.prototype_path = extra["path"]
    else:                                                   # regime agents
        c.gym.agent.agent_type = "protopnet"
        c.gym.agent.features = ["price", "delta", "time_left"]
        c.gym.agent.regime_paths = extra["paths"]
        c.gym.agent.rule = extra["rule"]
        c.gym.agent.stakes = extra["stakes"]
    np.random.seed(seed)
    tf.random.set_seed(seed)
    gym = VanillaDeepHedgingGym(c.gym)
    t0 = time.time()
    train(gym=gym, world=world, val_world=val_world, config=c.trainer)
    return gym, time.time() - t0


def proto_paths(world_name: str, seed: int, K: int, smoke: bool) -> dict:
    """Prototype files of one model seed: ProtoHedge's (X7's file for X7's seeds), ProtoHedge-with-belief's, and the
    two regime libraries."""
    lib_dir = OUT / ("prototypes_smoke" if smoke else "prototypes")
    x7 = X7.OUT / "prototypes" / f"{world_name}_s{seed}_K{K}.pkl"
    return {"ph": x7 if seed in X7_SEEDS else lib_dir / f"{world_name}_s{seed}_K{K}.pkl",
            "belief": lib_dir / f"{world_name}_s{seed}_belief_K{K}.pkl",
            "regime": [lib_dir / f"{world_name}_s{seed}_regime{i}_K{K // 2}.pkl" for i in range(2)]}


def have_prototypes(P: dict) -> bool:
    return P["ph"].exists() and P["belief"].exists() and all(p.exists() for p in P["regime"])


def ensure_prototypes(dh, world, P: dict, K: int) -> None:
    """Write any missing prototype file from the trained Deep Hedging agent `dh`, with the authors' extraction.
    In the confirmation the dh job does this before it saves its result, so the dependent jobs only read."""
    import os
    import pickle
    from sklearn.preprocessing import StandardScaler
    from protorl.finance import tf_regime_proto as T
    P["belief"].parent.mkdir(parents=True, exist_ok=True)
    if not P["ph"].exists():
        X7.extract_prototypes(dh, world, K, P["ph"])
    if not P["belief"].exists():
        X = T.visited_states(dh, world, ["price", "delta", "time_left", "belief"])
        sc = StandardScaler().fit(X)
        tmp = P["belief"].with_suffix(".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump({"prototypes": T.medoids(sc.transform(X), K), "scaler": sc}, fh)
        os.replace(tmp, P["belief"])
    if not all(p.exists() for p in P["regime"]):
        X = T.visited_states(dh, world, ["price", "delta", "time_left"])
        bel = np.asarray(world.data.features.per_step["belief"]).reshape(-1)
        T.extract_libraries(X, bel, K // 2, [str(p) for p in P["regime"]], min_states=5 * K)


def wait_for(path: Path, hours: float = 24) -> None:
    t0 = time.time()
    while not path.exists():
        if time.time() - t0 > hours * 3600:
            raise SystemExit(f"timed out waiting for {path}")
        time.sleep(60)


def run(world_name: str, seed: int, agent: str, phase: str, epochs: int, smoke: bool) -> None:
    X7.tf_setup()
    from protorl.finance import tf_regime_proto as T
    T.install()
    K = X7.PAPER_K[world_name]
    tag = f"{phase}_{world_name}_{agent}_s{seed}" + ("_smoke" if smoke else "")
    if phase == "confirm" and agent not in ("dh", "dh_belief") and not smoke:
        wait_for(OUT / "runs" / f"confirm_{world_name}_dh_s{seed}.json")  # its Deep Hedging and prototypes first
    c = X7.base_config(world_name, epochs, OUT / "tmp")
    world, val_world = X7.make_worlds(c)
    hmm = hmm_for(world)
    for w in (world, val_world):
        T.add_belief(w, hmm)
    ts = tests(world_name, phase, hmm, smoke)
    meta = {"world": world_name, "agent": agent, "seed": seed, "phase": phase, "epochs": epochs,
            "hmm_vols": str(np.round(np.sqrt(hmm.var * 50), 3).tolist())}       # 50 steps a year (dt = 0.02)
    P = proto_paths(world_name, seed, K, smoke)
    if agent in ("dh", "dh_belief"):
        gym, secs = trained(world_name, agent, seed, epochs, world, val_world, smoke=smoke)
        if agent == "dh":
            ensure_prototypes(gym, world, P, K)
    else:
        if not have_prototypes(P):
            dh, _ = trained(world_name, "dh", seed, epochs, world, val_world, smoke=smoke)  # from its cache
            ensure_prototypes(dh, world, P, K)
        if agent == "ph":
            gym, secs = trained(world_name, agent, seed, epochs, world, val_world, K=K, extra={"path": str(P["ph"])},
                                smoke=smoke)
        elif agent == "ph_belief":
            gym, secs = trained(world_name, agent, seed, epochs, world, val_world, extra={"path": str(P["belief"])},
                                smoke=smoke)
        else:
            rule = agent.split("_", 1)[1]
            gym, secs = trained(world_name, agent, seed, epochs, world, val_world,
                                extra={"paths": [str(p) for p in P["regime"]], "rule": rule,
                                       "stakes": [float(v) for v in hmm.var]}, smoke=smoke)
    ev = X7.evaluate(gym, world, ts)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "episodes").mkdir(parents=True, exist_ok=True)
    for part in ("in", "test"):
        for k, v in ev[part].items():
            np.save(OUT / "episodes" / f"{tag}_{part}_{k}.npy", v.astype(np.float32))
    bel_t = np.concatenate([np.asarray(w.data.features.per_step["belief"])[:, -1] for w in ts])
    np.save(OUT / "episodes" / f"{tag}_test_belief_last.npy", bel_t.astype(np.float32))
    (OUT / "runs" / f"{tag}.json").write_text(json.dumps({**meta, "train_secs": secs, **X7.summarise(ev)}, indent=1))


def _cv(x: np.ndarray, alpha: float) -> float:
    """CVaR_alpha of gains (mean of the worst ceil(alpha n)); equal to X7.cvar, with a partition instead of a sort."""
    k = max(1, int(np.ceil(alpha * len(x))))
    return float(np.partition(x, k - 1)[:k].mean())


def boot(a: np.ndarray, b: np.ndarray, alpha: float, seed: int, B: int = 2000) -> tuple:
    """Relative change in CVaR_alpha, a vs b (+ = a has less risk), paired on the test paths; a, b: (seeds, paths).
    Returns the point estimate and two 95% intervals: over test paths with the trained models fixed, and over model
    seeds and test paths (resample seeds, then paths within each drawn seed), which includes training variation."""
    S, n = a.shape
    rel = lambda ca, cb: (ca - cb) / abs(cb)
    pt = rel(np.mean([_cv(x, alpha) for x in a]), np.mean([_cv(x, alpha) for x in b]))
    rng = np.random.default_rng(seed)
    r1, r2 = [], []
    for _ in range(B):
        i = rng.integers(0, n, n)
        r1.append(rel(np.mean([_cv(x[i], alpha) for x in a]), np.mean([_cv(x[i], alpha) for x in b])))
        ss = rng.integers(0, S, S)
        ca, cb = [], []
        for s_ in ss:
            j = rng.integers(0, n, n)
            ca.append(_cv(a[s_][j], alpha)); cb.append(_cv(b[s_][j], alpha))
        r2.append(rel(np.mean(ca), np.mean(cb)))
    q = lambda r: (float(np.quantile(r, .025)), float(np.quantile(r, .975)))
    return pt, q(r1), q(r2)


PAIRS = (("regime_stakes", "ph"), ("regime_avg", "ph"), ("regime_stakes", "regime_avg"), ("ph_belief", "ph"),
         ("regime_stakes", "ph_belief"), ("ph", "dh"), ("regime_stakes", "dh"), ("ph_belief", "dh"), ("dh_belief", "dh"))


def grade(phase: str) -> None:
    import pandas as pd
    runs = pd.DataFrame([json.loads(f.read_text()) for f in sorted((OUT / "runs").glob(f"{phase}_*.json"))
                         if "smoke" not in f.name])
    gains = lambda w, a, s: np.load(OUT / "episodes" / f"{phase}_{w}_{a}_s{s}_test_gains.npy").reshape(-1)
    lines = [f"# X8 ({phase}): regime-aware ProtoHedge on the original code", "",
             f"Test worlds: seeds {TEST[phase][0]}-{TEST[phase][-1]}; CVaR of the per-path gains (higher = less risk); "
             "utility = the gym's CVaR50 utility (the paper's metric).", "",
             "| World | Agent | Seeds | Utility | CVaR50 | CVaR5 | CVaR1 | Mean | Failures (>3% behind DH) |",
             "|---|---|---|---|---|---|---|---|---|"]
    dh_u = {(r.world, r.seed): r.test_utility for r in runs[runs.agent == "dh"].itertuples()}
    for (w, a), g in runs.groupby(["world", "agent"]):
        fails = [int(r.seed) for r in g.itertuples() if (w, r.seed) in dh_u and
                 (r.test_utility - dh_u[(w, r.seed)]) / abs(dh_u[(w, r.seed)]) < FAIL]
        lines.append(f"| {w} | {a} | {len(g)} | {g.test_utility.mean():.5f} | {g.test_cvar50.mean():.5f} | "
                     f"{g.test_cvar05.mean():.5f} | {g.test_cvar01.mean():.5f} | {g.test_mean.mean():.5f} | "
                     f"{len(fails)}/{len(g)}" + (f" (seeds {fails})" if fails else "") + " |")
    lines += ["", "| World | Comparison | Metric | Change (+ = less risk) | 95%, paths | 95%, seeds and paths | Seeds better |",
              "|---|---|---|---|---|---|---|"]
    for w in sorted(runs.world.unique()):
        have = {a: sorted(runs[(runs.world == w) & (runs.agent == a)].seed) for a in runs[runs.world == w].agent.unique()}
        for a, b in PAIRS:
            seeds = sorted(set(have.get(a, [])) & set(have.get(b, [])))
            if not seeds:
                continue
            A = np.stack([gains(w, a, s) for s in seeds])
            Bm = np.stack([gains(w, b, s) for s in seeds])
            for alpha, nm in ((0.5, "CVaR50"), (0.05, "CVaR5"), (0.01, "CVaR1")):
                pt, (lo, hi), (lo2, hi2) = boot(A, Bm, alpha, seed=20261110)
                better = sum(_cv(x, alpha) > _cv(y, alpha) for x, y in zip(A, Bm))
                lines.append(f"| {w} | {a} vs {b} | {nm} | {pt:+.2%} | [{lo:+.2%}, {hi:+.2%}] | "
                             f"[{lo2:+.2%}, {hi2:+.2%}] | {better}/{len(seeds)} |")
    lines += ["", "Per seed (test CVaR50 / CVaR5):", "", "| World | Seed | " +
              " | ".join(a for a in ("dh", "dh_belief", "ph", "ph_belief", "regime_avg", "regime_stakes")) + " |",
              "|---|---|---|---|---|---|---|---|"]
    for (w, sd), g in runs.groupby(["world", "seed"]):
        cell = {r.agent: f"{r.test_cvar50:.5f} / {r.test_cvar05:.4f}" for r in g.itertuples()}
        lines.append(f"| {w} | {sd} | " + " | ".join(cell.get(a, "") for a in
                     ("dh", "dh_belief", "ph", "ph_belief", "regime_avg", "regime_stakes")) + " |")
    (OUT / f"SUMMARY_{phase}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=["BS", "SV"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agent", choices=["dh", "ph", "dh_belief", "ph_belief", "regime_stakes", "regime_avg", "regime_map"])
    ap.add_argument("--phase", choices=["dev", "confirm"], default="dev")
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grade", action="store_true")
    a = ap.parse_args()
    if a.grade:
        grade(a.phase)
    else:
        run(a.world, a.seed, a.agent, a.phase, a.epochs, a.smoke)
