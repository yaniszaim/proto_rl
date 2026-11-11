#!/usr/bin/env python
"""X7: ProtoHedge's ORIGINAL TensorFlow code (Faloughi, Guo & Luk, ICAIF 2025; protohedge-main/, MIT licence, kept out
of git), run as the authors' notebooks run it, to check that it reproduces the paper's Table 2.

Pipeline per (world, model seed), following notebooks/prototypes_extraction.ipynb and test-(stoch-)proto-trainer.ipynb:
  1. Deep Hedging: the notebooks' config (depth 3, softplus, CVaR at 50% via lmbda = 1, 800 epochs, batch 32, Adam;
     stochastic volatility adds lr 1e-3, clipvalue 1, global_clipnorm 1). Training world: the default seed; validation
     world: world.clone(samples=1000), as in the notebooks.
  2. Prototypes: states visited by the trained Deep Hedging agent on the training world (delta = cumsum(actions) -
     actions), sorted features [delta, price, time_left], StandardScaler, KMeans(K, random_state=0, n_init="auto"),
     medoid = the real point closest to each centre. Saved as the notebooks save them ({"prototypes", "scaler"}).
  3. ProtoHedge: agent_type "protopnet" with those prototypes, the notebooks' trainer config.
  4. Evaluation: the gym's per-path utility (OCE with the learned threshold; the paper's metric is its mean), the
     unhedged utility0, and the terminal gains, on the training world (in-sample, as run_train.py compares) and on 10
     fresh test worlds (seeds 21-30, world.clone(samples=5000), as test-stoch-proto-trainer.ipynb).

Run with the TF 2.13 environment:  /opt/anaconda3/envs/ph_tf213/bin/python scripts/x7_ph_orig.py --world SV --seed 0
  --stage dh | ph [--K 500] [--epochs 800] [--smoke]
  --grade
Protocol: docs/decision_log.md (X7).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".ph_pkg"))          # .ph_pkg/deephedging -> ../protohedge-main
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

OUT = ROOT / "results" / "x7"
TEST_SEEDS = list(range(21, 31))
PAPER_K = {"BS": 100, "SV": 500}
# Table 2 of the paper (CVaR@50% utility): absolute differences
PAPER = {"BS": {"dh_vs_unhedged": 0.04570, "ph_vs_unhedged": 0.04547, "ph_vs_dh": -0.00023, "ph_vs_dh_rel": -0.0040},
         "SV": {"dh_vs_unhedged": 0.03440, "ph_vs_unhedged": 0.03410, "ph_vs_dh": -0.00030, "ph_vs_dh_rel": -0.0033}}


def tf_setup(threads: int = 1):
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(threads)
    import matplotlib
    matplotlib.use("Agg")
    return tf


def base_config(world: str, epochs: int, cache_dir: Path):
    from cdxbasics.config import Config
    c = Config()
    c.world.samples = 10000
    c.world.steps = 20
    c.world.black_scholes = world == "BS"
    c.gym.objective.utility = "cvar"
    c.gym.objective.lmbda = 1.
    c.trainer.train.optimizer.name = "adam"
    if world == "SV":                                   # the stochastic-volatility notebooks; BS uses Keras defaults
        c.trainer.train.optimizer.learning_rate = 0.001
        c.trainer.train.optimizer.clipvalue = 1.
        c.trainer.train.optimizer.global_clipnorm = 1.
    c.trainer.train.batch_size = None
    c.trainer.train.epochs = epochs
    c.trainer.caching.mode = "on"
    c.trainer.caching.directory = str(cache_dir)
    c.trainer.output_level = "quiet"
    return c


def make_worlds(c):
    from deephedging.world import SimpleWorld_Spot_ATM
    world = SimpleWorld_Spot_ATM(c.world)
    val_world = world.clone(samples=world.nSamples // 10)
    return world, val_world


def test_worlds(world_name: str, n: int | None = None):
    from cdxbasics.config import Config
    from deephedging.world import SimpleWorld_Spot_ATM
    out = []
    for s in TEST_SEEDS:
        b = Config()
        b.world.samples = 10000
        b.world.steps = 20
        b.world.black_scholes = world_name == "BS"
        b.world.seed = s
        out.append(SimpleWorld_Spot_ATM(b.world).clone(samples=n or 5000))
    return out


def evaluate(gym, world, tests) -> dict:
    from deephedging.base import npCast
    def one(w):
        r = gym(w.tf_data)
        return {k: npCast(r[k]).reshape(-1) for k in ("utility", "utility0", "gains")}
    ins = one(world)
    outs = [one(w) for w in tests]
    cat = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
    return {"in": ins, "test": cat}


def cvar(x, a):
    k = max(1, int(np.ceil(a * len(x))))
    return float(np.sort(x)[:k].mean())


def summarise(ev: dict) -> dict:
    s = {}
    for part in ("in", "test"):
        d = ev[part]
        s[f"{part}_utility"] = float(d["utility"].mean())
        s[f"{part}_utility0"] = float(d["utility0"].mean())
        for a, nm in ((0.5, "cvar50"), (0.05, "cvar05"), (0.01, "cvar01")):
            s[f"{part}_{nm}"] = cvar(d["gains"], a)
        s[f"{part}_mean"] = float(d["gains"].mean())
    return s


def extract_prototypes(gym, world, K: int, path: Path) -> None:
    """notebooks/prototypes_extraction.ipynb, cells 2-6 (BS) and 14-19 (SV), verbatim in logic."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances_argmin_min
    from sklearn.preprocessing import StandardScaler
    r = gym(world.tf_data)
    f = world.data.features.per_step
    price, time_left = np.asarray(f["price"]), np.asarray(f["time_left"])
    actions = r["actions"].numpy()
    if world.nInst == 1:
        actions = actions[:, :, 0]
        delta = np.cumsum(actions, axis=1) - actions
        X = np.stack([delta, price.reshape(delta.shape), time_left], axis=2).reshape(-1, 3)   # sorted: delta, price, time
    else:
        delta = np.cumsum(actions, axis=1) - actions
        X = np.stack([delta[:, :, 0].reshape(-1), delta[:, :, 1].reshape(-1), price[:, :, 0].reshape(-1),
                      price[:, :, 1].reshape(-1), time_left.reshape(-1)], axis=1)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = KMeans(n_clusters=K, random_state=0, n_init="auto")
    lab = km.fit_predict(Xs)
    protos = []
    for c in range(K):
        pts = Xs[lab == c]
        if len(pts) == 0:
            continue
        idx, _ = pairwise_distances_argmin_min(km.cluster_centers_[c].reshape(1, -1), pts)
        protos.append(pts[idx[0]])
    protos = np.stack(protos, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump({"prototypes": protos, "scaler": scaler, "states_raw_shape": X.shape}, fh)


def save(tag: str, ev: dict, meta: dict) -> None:
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "episodes").mkdir(parents=True, exist_ok=True)
    for part in ("in", "test"):
        for k, v in ev[part].items():
            np.save(OUT / "episodes" / f"{tag}_{part}_{k}.npy", v.astype(np.float32))
    (OUT / "runs" / f"{tag}.json").write_text(json.dumps({**meta, **summarise(ev)}, indent=1))


def stage_dh(world_name: str, seed: int, epochs: int, Ks: list[int], smoke: bool) -> None:
    tf = tf_setup()
    from deephedging.gym import VanillaDeepHedgingGym
    from deephedging.trainer import train
    tag = f"{world_name}_dh_s{seed}" + ("_smoke" if smoke else "")
    c = base_config(world_name, epochs, OUT / "tf_cache" / tag)
    c.gym.agent.network.depth = 3
    c.gym.agent.network.activation = "softplus"
    c.gym.agent.init_delta.active = False
    np.random.seed(seed)
    tf.random.set_seed(seed)
    world, val_world = make_worlds(c)
    gym = VanillaDeepHedgingGym(c.gym)
    t0 = time.time()
    train(gym=gym, world=world, val_world=val_world, config=c.trainer)
    secs = time.time() - t0
    for K in Ks:
        extract_prototypes(gym, world, K, OUT / "prototypes" / f"{world_name}_s{seed}_K{K}.pkl")
    ev = evaluate(gym, world, test_worlds(world_name, 200 if smoke else None))
    save(tag, ev, {"world": world_name, "agent": "dh", "seed": seed, "epochs": epochs, "train_secs": secs})


def stage_ph(world_name: str, seed: int, epochs: int, K: int, smoke: bool) -> None:
    tf = tf_setup()
    from deephedging.gym import VanillaDeepHedgingGym
    from deephedging.trainer import train
    tag = f"{world_name}_ph{K}_s{seed}" + ("_smoke" if smoke else "")
    c = base_config(world_name, epochs, OUT / "tf_cache" / tag)
    c.gym.agent.agent_type = "protopnet"
    c.gym.agent.features = ["price", "delta", "time_left"]
    c.gym.agent.prototype_path = str(OUT / "prototypes" / f"{world_name}_s{seed}_K{K}.pkl")
    np.random.seed(seed)
    tf.random.set_seed(seed)
    world, val_world = make_worlds(c)
    gym = VanillaDeepHedgingGym(c.gym)
    t0 = time.time()
    train(gym=gym, world=world, val_world=val_world, config=c.trainer)
    secs = time.time() - t0
    ev = evaluate(gym, world, test_worlds(world_name, 200 if smoke else None))
    save(tag, ev, {"world": world_name, "agent": f"ph{K}", "seed": seed, "epochs": epochs, "K": K, "train_secs": secs})


def grade() -> None:
    import pandas as pd
    runs = pd.DataFrame([json.loads(f.read_text()) for f in sorted((OUT / "runs").glob("*.json"))
                         if "smoke" not in f.name])
    lines = ["# X7: ProtoHedge's original code against the paper's Table 2", ""]
    lines += ["| World | Agent | Seeds | Utility (test) | Utility (in-sample) | Unhedged (test) | CVaR50 | CVaR5 | CVaR1 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for (w, a), g in runs.groupby(["world", "agent"]):
        lines.append(f"| {w} | {a} | {len(g)} | {g.test_utility.mean():.5f} | {g.in_utility.mean():.5f} | "
                     f"{g.test_utility0.mean():.5f} | {g.test_cvar50.mean():.5f} | {g.test_cvar05.mean():.5f} | "
                     f"{g.test_cvar01.mean():.5f} |")
    lines += ["", "| World | Comparison | Ours (test) | Ours (in-sample) | Paper |", "|---|---|---|---|---|"]
    for w in ("BS", "SV"):
        g = runs[runs.world == w]
        dh, ph = g[g.agent == "dh"], g[g.agent == f"ph{PAPER_K[w]}"]
        if dh.empty or ph.empty:
            continue
        for part in ("test", "in"):
            pass
        u0 = g[f"test_utility0"].mean()
        for name, val_t, val_i, pap in (
                ("DH vs unhedged", dh.test_utility.mean() - dh.test_utility0.mean(),
                 dh.in_utility.mean() - dh.in_utility0.mean(), PAPER[w]["dh_vs_unhedged"]),
                ("PH vs unhedged", ph.test_utility.mean() - ph.test_utility0.mean(),
                 ph.in_utility.mean() - ph.in_utility0.mean(), PAPER[w]["ph_vs_unhedged"]),
                ("PH vs DH", ph.test_utility.mean() - dh.test_utility.mean(),
                 ph.in_utility.mean() - dh.in_utility.mean(), PAPER[w]["ph_vs_dh"])):
            lines.append(f"| {w} | {name} | {val_t:+.5f} | {val_i:+.5f} | {pap:+.5f} |")
        rel = (ph.test_utility.mean() - dh.test_utility.mean()) / abs(dh.test_utility.mean())
        lines.append(f"| {w} | PH vs DH, relative | {rel:+.2%} | "
                     f"{(ph.in_utility.mean() - dh.in_utility.mean()) / abs(dh.in_utility.mean()):+.2%} | "
                     f"{PAPER[w]['ph_vs_dh_rel']:+.2%} |")
        lines.append(f"| {w} | gate X7-0 (PH within 1% of DH, test) | {'met' if rel > -0.01 else 'NOT met'} | | |")
        per_seed = [(int(s), float((ph[ph.seed == s].test_utility.iloc[0] - dh[dh.seed == s].test_utility.iloc[0])
                                   / abs(dh[dh.seed == s].test_utility.iloc[0])))
                    for s in sorted(set(dh.seed) & set(ph.seed))]
        lines.append(f"| {w} | PH vs DH per seed | " + ", ".join(f"s{s} {r:+.2%}" for s, r in per_seed) + " | | |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=["BS", "SV"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", choices=["dh", "ph"])
    ap.add_argument("--K", type=int)
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grade", action="store_true")
    a = ap.parse_args()
    if a.grade:
        grade()
    elif a.stage == "dh":
        stage_dh(a.world, a.seed, a.epochs, sorted({PAPER_K[a.world], 16}), a.smoke)
    else:
        stage_ph(a.world, a.seed, a.epochs, a.K or PAPER_K[a.world], a.smoke)
