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
    cache = (OUT / "tf_cache" / f"smoke_{tag}") if smoke else (X7.OUT if kind in ("dh", "ph") else OUT) / "tf_cache" / tag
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
        c.gym.agent.prototype_path = str(X7.OUT / "prototypes" / f"{world_name}_s{seed}_K{K}.pkl")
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


def run(world_name: str, seed: int, agent: str, phase: str, epochs: int, smoke: bool) -> None:
    X7.tf_setup()
    from protorl.finance import tf_regime_proto as T
    T.install()
    K = X7.PAPER_K[world_name]
    tag = f"{phase}_{world_name}_{agent}_s{seed}" + ("_smoke" if smoke else "")
    c = X7.base_config(world_name, epochs, OUT / "tmp")
    world, val_world = X7.make_worlds(c)
    hmm = hmm_for(world)
    for w in (world, val_world):
        T.add_belief(w, hmm)
    ts = tests(world_name, phase, hmm, smoke)
    meta = {"world": world_name, "agent": agent, "seed": seed, "phase": phase, "epochs": epochs,
            "hmm_vols": str(np.round(np.sqrt(hmm.var * 50), 3).tolist())}       # 50 steps a year (dt = 0.02)
    if agent in ("dh", "ph"):
        gym, secs = trained(world_name, agent, seed, epochs, world, val_world, K=K, smoke=smoke)
    elif agent == "dh_belief":
        gym, secs = trained(world_name, agent, seed, epochs, world, val_world, smoke=smoke)
    else:
        dh, _ = trained(world_name, "dh", seed, epochs, world, val_world, smoke=smoke)   # X7's Deep Hedging, from its cache
        lib_dir = OUT / ("prototypes_smoke" if smoke else "prototypes")
        lib_dir.mkdir(parents=True, exist_ok=True)
        if agent == "ph_belief":
            X = T.visited_states(dh, world, ["price", "delta", "time_left", "belief"])
            from sklearn.preprocessing import StandardScaler
            import pickle
            sc = StandardScaler().fit(X)
            path = lib_dir / f"{world_name}_s{seed}_belief_K{K}.pkl"
            with open(path, "wb") as fh:
                pickle.dump({"prototypes": T.medoids(sc.transform(X), K), "scaler": sc}, fh)
            gym, secs = trained(world_name, agent, seed, epochs, world, val_world, extra={"path": str(path)}, smoke=smoke)
        else:
            rule = agent.split("_", 1)[1]
            X = T.visited_states(dh, world, ["price", "delta", "time_left"])
            bel = np.asarray(world.data.features.per_step["belief"]).reshape(-1)
            paths = [str(lib_dir / f"{world_name}_s{seed}_regime{i}_K{K // 2}.pkl") for i in range(2)]
            if not all(Path(p).exists() for p in paths):
                T.extract_libraries(X, bel, K // 2, paths, min_states=5 * K)
            gym, secs = trained(world_name, agent, seed, epochs, world, val_world,
                                extra={"paths": paths, "rule": rule, "stakes": [float(v) for v in hmm.var]}, smoke=smoke)
    ev = X7.evaluate(gym, world, ts)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "episodes").mkdir(parents=True, exist_ok=True)
    for part in ("in", "test"):
        for k, v in ev[part].items():
            np.save(OUT / "episodes" / f"{tag}_{part}_{k}.npy", v.astype(np.float32))
    bel_t = np.concatenate([np.asarray(w.data.features.per_step["belief"])[:, -1] for w in ts])
    np.save(OUT / "episodes" / f"{tag}_test_belief_last.npy", bel_t.astype(np.float32))
    (OUT / "runs" / f"{tag}.json").write_text(json.dumps({**meta, "train_secs": secs, **X7.summarise(ev)}, indent=1))


def boot(a: np.ndarray, b: np.ndarray, alpha: float, seed: int, B: int = 2000) -> tuple:
    """Relative change in CVaR_alpha (a vs b, + = a has less risk), point and 95% interval over test paths."""
    n = a.shape[1]
    rng = np.random.default_rng(seed)
    pt = (np.mean([X7.cvar(x, alpha) for x in a]) - np.mean([X7.cvar(x, alpha) for x in b])) / \
        abs(np.mean([X7.cvar(x, alpha) for x in b]))
    rs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        ca, cb = np.mean([X7.cvar(x[i], alpha) for x in a]), np.mean([X7.cvar(x[i], alpha) for x in b])
        rs.append((ca - cb) / abs(cb))
    return pt, float(np.quantile(rs, .025)), float(np.quantile(rs, .975))


def grade(phase: str) -> None:
    import pandas as pd
    runs = pd.DataFrame([json.loads(f.read_text()) for f in sorted((OUT / "runs").glob(f"{phase}_*.json"))
                         if "smoke" not in f.name])
    lines = [f"# X8 ({phase}): regime-aware ProtoHedge on the original code", "",
             "| World | Agent | Seeds | Utility | CVaR50 | CVaR5 | CVaR1 | Mean |", "|---|---|---|---|---|---|---|---|"]
    for (w, a), g in runs.groupby(["world", "agent"]):
        lines.append(f"| {w} | {a} | {len(g)} | {g.test_utility.mean():.5f} | {g.test_cvar50.mean():.5f} | "
                     f"{g.test_cvar05.mean():.5f} | {g.test_cvar01.mean():.5f} | {g.test_mean.mean():.5f} |")
    lines += ["", "| World | Comparison | Metric | Change (+ = less risk) | 95% interval | Seeds better |", "|---|---|---|---|---|---|"]
    for w in sorted(runs.world.unique()):
        have = {a: sorted(runs[(runs.world == w) & (runs.agent == a)].seed) for a in runs[runs.world == w].agent.unique()}
        for a, b in (("regime_stakes", "ph"), ("regime_avg", "ph"), ("regime_stakes", "regime_avg"),
                     ("ph_belief", "ph"), ("regime_stakes", "ph_belief"), ("ph", "dh"), ("regime_stakes", "dh"),
                     ("dh_belief", "dh")):
            seeds = sorted(set(have.get(a, [])) & set(have.get(b, [])))
            if not seeds:
                continue
            A = np.stack([np.load(OUT / "episodes" / f"{phase}_{w}_{a}_s{s}_test_gains.npy") for s in seeds])
            Bm = np.stack([np.load(OUT / "episodes" / f"{phase}_{w}_{b}_s{s}_test_gains.npy") for s in seeds])
            for alpha, nm in ((0.5, "CVaR50"), (0.05, "CVaR5"), (0.01, "CVaR1")):
                pt, lo, hi = boot(A, Bm, alpha, seed=20261110)
                better = sum(X7.cvar(x, alpha) > X7.cvar(y, alpha) for x, y in zip(A, Bm))
                lines.append(f"| {w} | {a} vs {b} | {nm} | {pt:+.2%} | [{lo:+.2%}, {hi:+.2%}] | {better}/{len(seeds)} |")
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
