#!/usr/bin/env python
"""X10, the final hedging experiment: X9's frozen case hedger against ProtoHedge and Deep Hedging in ProtoHedge's two
simulated worlds (stochastic volatility, Black-Scholes) and on real SPY options, with fairness controls.

Everything runs on the authors' code (protohedge-main, unchanged): gym, trainer, world (SV, BS), prototype
extraction, Deep Hedging and ProtoHedge's ProtoAgent, with the settings of the authors' notebooks (800 epochs, batch
32, Adam, CVaR50 objective; SV adds lr 1e-3, clipvalue 1 and global clipnorm 1; SPY uses the SV notebook's optimiser).

Arms (every training run records the trainer's selection, the epoch with the lowest training loss, and the epoch with
the lowest loss on ProtoHedge's validation world, `+val`):
  dh        Deep Hedging, 800 epochs: the teacher and the source of the cases (SV: X8's runs, restored read-only).
  ph        ProtoHedge as published: random case values, 800 epochs (SV: X8's runs, restored read-only, trainer's
            selection only; BS and SPY: new runs).
  ph_rerun  SV only: the same, a new seeded run, for ProtoHedge with validation selection.
  ph_dh     ProtoHedge's own agent class (ProtoAgent), with its case values started at Deep Hedging's trade at each
            case state; 20 and 800 epochs.
  ours      X9's frozen hedger (`target_teacher`): ProtoHedge's layer, cases, trainer and settings; a case stores the
            holding to reach, started at Deep Hedging's holding after its trade at the case state; 20 and 800 epochs.
Worlds: SV (K = 500), BS (K = 100), SPY (the corrected panel, spot only, K = 100; src/protorl/finance/tf_spy_world.py).
Model seeds 3-12 everywhere, seeded as X9 (Python random, numpy, TensorFlow). Test: SV and BS worlds 81-90 (5,000
paths each, never used before); SPY episodes from 2019-01-01 to 2025-08-28 (train before 2016, validation 2016-2018).
SPY is licensed data: caches, case libraries and per-episode gains go to ~/deephedging/.deephedging_real_runs/protorl_x10;
the repository receives aggregates only.

  /opt/anaconda3/envs/ph_tf213/bin/python scripts/x10_hedge.py --world BS --arm dh --seed 3
  ... --world SPY --arm ours --seed 3 --epochs 20
  ... --grade
Protocol: docs/decision_log.md (X10).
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
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import x9_case_hedge as X9                                  # imports X8 and X7 (sets up .ph_pkg and thread limits)
X8, X7 = X9.X8, X9.X7
import numpy as np

OUT = ROOT / "results" / "x10"
REAL = Path.home() / "deephedging" / ".deephedging_real_runs" / "protorl_x10"
SEEDS = list(range(3, 13))
TEST_SEEDS = list(range(81, 91))
DEV_TEST_SEEDS = list(range(41, 46))                        # smoke tests only
K = {"SV": 500, "BS": 100, "SPY": 100}
BASE = ["price", "delta", "time_left"]
ARMS = {
    "dh": dict(kind="dh"),
    "ph": dict(kind="ph"),
    "ph_rerun": dict(kind="ph"),
    "ph_dh": dict(kind="ph", init="teacher"),
    "ours": dict(kind="case"),
}
WAIT_SECS = 60
WAIT_MAX = 24 * 3600


def store(world: str, smoke: bool = False) -> Path:
    """Where caches, case libraries and per-path gains go: outside the repository for SPY (licensed data)."""
    base = REAL if world == "SPY" else OUT
    return base / "smoke" if smoke else base


def case_lib(world: str, seed: int, smoke: bool = False) -> Path:
    if world == "SV" and not smoke:
        return X8.proto_paths("SV", seed, K["SV"], False)["ph"]          # X8's extraction from its Deep Hedging
    return store(world, smoke) / "prototypes" / f"{world}_s{seed}_K{K[world]}.pkl"


def teacher_lib(world: str, seed: int, smoke: bool = False) -> Path:
    if world == "SV" and not smoke:
        return X9.OUT / "prototypes" / f"SV_s{seed}_K{K['SV']}_teacher.pkl"   # X9's teacher libraries (same method)
    return store(world, smoke) / "prototypes" / f"{world}_s{seed}_K{K[world]}_teacher.pkl"


def config(world: str, epochs: int, cache: Path):
    return X7.base_config("SV" if world == "SPY" else world, epochs, cache)


def worlds(world: str, smoke: bool):
    """Training world, validation world and test worlds. Smoke tests never touch the test sets: SV and BS use the
    development worlds 41-45 (200 paths), SPY uses its validation years."""
    if world == "SPY":
        from protorl.finance.tf_spy_world import SPYWorld, load_panel
        p = load_panel()
        w, v = SPYWorld("train", panel=p), SPYWorld("val", panel=p)
        return w, v, [v if smoke else SPYWorld("test", panel=p)]
    c = X7.base_config(world, 1, OUT / "tmp")
    w, v = X7.make_worlds(c)
    X7.TEST_SEEDS = DEV_TEST_SEEDS if smoke else TEST_SEEDS
    return w, v, X7.test_worlds(world, 200 if smoke else None)


def teacher_library(dh, world, src: Path, dst: Path) -> None:
    """X9's teacher_library for any number of instruments: the case library `src` plus Deep Hedging's soft-clipped
    trade at each case state (`teacher_trade`) and its holding after that trade (`teacher_target`)."""
    import tensorflow as tf
    from protorl.finance.tf_case_hedge import sizes
    if dst.exists():
        return
    width = sizes(world.nInst)
    d = pickle.load(open(src, "rb"))
    raw = d["scaler"].inverse_transform(d["prototypes"])
    cols, i = {}, 0
    for k in sorted(BASE):                                  # the extraction stacks (delta, price, time_left)
        cols[k] = raw[:, i:i + width[k]]
        i += width[k]
    assert i == raw.shape[1], (src, raw.shape)
    out = dh.agent({k: tf.constant(cols[k], tf.float32) for k in BASE})[0]
    n = out.shape[0]
    m = world.data.market
    lb = tf.constant(np.repeat(np.asarray(m.lbnd_a)[:1, 0, :], n, 0), tf.float32)
    ub = tf.constant(np.repeat(np.asarray(m.ubnd_a)[:1, 0, :], n, 0), tf.float32)
    a = np.asarray(dh.softclip(out, lb, ub))
    d = {**d, "teacher_trade": a.astype(np.float32), "teacher_target": (cols["delta"] + a).astype(np.float32),
         "teacher_source": str(src)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        pickle.dump(d, fh)
    os.replace(tmp, dst)


def wait_for(paths: list[Path], what: str) -> None:
    t0 = time.time()
    while not all(p.exists() for p in paths):
        if time.time() - t0 > WAIT_MAX:
            raise TimeoutError(f"{what}: {[str(p) for p in paths if not p.exists()]} never appeared")
        time.sleep(WAIT_SECS)


def build_and_train(world: str, arm: str, seed: int, epochs: int, w, v, cache: Path, smoke: bool):
    from deephedging.gym import VanillaDeepHedgingGym
    from deephedging.trainer import train
    A = ARMS[arm]
    c = config(world, epochs, cache)
    if A["kind"] == "dh":                                   # the notebooks' Deep Hedging (as X7-X9)
        c.gym.agent.network.depth = 3
        c.gym.agent.network.activation = "softplus"
        c.gym.agent.init_delta.active = False
    elif A["kind"] == "ph":                                 # ProtoHedge's ProtoAgent
        c.gym.agent.agent_type = "protopnet"
        c.gym.agent.features = BASE
        c.gym.agent.prototype_path = str(case_lib(world, seed, smoke))
    else:                                                   # ours: X9's target_teacher
        c.gym.agent.agent_type = "protopnet"
        c.gym.agent.features = BASE
        c.gym.agent.case_form = "target"
        c.gym.agent.case_paths = [str(teacher_lib(world, seed, smoke))]
        c.gym.agent.case_init = "teacher"
        c.gym.agent.case_metric = "learned"
    X9.seed_all(seed)
    gym = VanillaDeepHedgingGym(c.gym)
    if A.get("init") == "teacher" and A["kind"] == "ph":
        # ProtoHedge's own agent with its case values set to Deep Hedging's trades. The gym creates its agent on the
        # first call; building it here draws the same initial weights as building it inside training would.
        from protorl.finance.tf_case_hedge import inverse_softclip
        gym(w.tf_data)
        layer = gym.agent.proto_layer
        t = pickle.load(open(teacher_lib(world, seed, smoke), "rb"))
        layer.prototype_actions_unbounded.assign(inverse_softclip(layer, np.asarray(t["teacher_trade"])))
    t0 = time.time()
    train(gym=gym, world=w, val_world=v, config=c.trainer)
    return gym, time.time() - t0


# ------------------------------------------------------------------------------------------------- interpretability

def _case_layer(agent):
    """(layer, input features in order, feature mean, feature std, form) of ProtoHedge's ProtoAgent or our agent."""
    if hasattr(agent, "proto_layer"):
        return agent.proto_layer, list(agent.features), agent.feature_mean, agent.feature_std, "trade"
    return agent.layers_[0], list(agent.kernel_features), agent.feature_mean, agent.feature_std, agent.form


def case_stats(gym, w, world: str, seed: int, smoke: bool, max_paths: int = 2000, top: int = 5) -> dict:
    """Inference only. On the decisions of the first max_paths test paths:
      fidelity  the gap between the position each case's stored value implies after the trade and Deep Hedging's
                position after its trade at the case state (X9's measure), median and 90th percentile over cases;
      n_eff     the effective number of cases behind a decision, 1 / sum_k w_k^2 (median over decisions);
      top_share the weight of the `top` heaviest cases (median);
      deletion  the change in the weighted case value when only the `top` heaviest cases are kept (weights
                renormalised), in units of each instrument (median and 90th percentile over decisions)."""
    import tensorflow as tf
    layer, feats, mu, sd, form = _case_layer(gym.agent)
    vals = np.asarray(layer.prototype_actions)                              # [K, nInst], ProtoHedge's soft clip
    t = pickle.load(open(teacher_lib(world, seed, smoke), "rb"))
    ref = np.asarray(t["teacher_target"] if form == "target" else t["teacher_trade"])
    gap = np.abs(vals - ref)
    out = {"fidelity_median": np.median(gap, 0).round(6).tolist(), "fidelity_p90": np.quantile(gap, .9, 0).round(6).tolist(),
           "teacher_trade_median_abs": np.median(np.abs(np.asarray(t["teacher_trade"])), 0).round(6).tolist()}
    r = gym(w.tf_data)
    acts = np.asarray(r["actions"])[:max_paths]                             # [n, steps, nInst]
    n, steps, ni = acts.shape
    held = np.cumsum(acts, axis=1) - acts                                   # the holding before each decision
    f = w.data.features.per_step
    cols = {"delta": held, "price": np.asarray(f["price"])[:n].reshape(n, steps, -1),
            "time_left": np.asarray(f["time_left"])[:n].reshape(n, steps, 1)}
    X = np.concatenate([cols[k] for k in feats], axis=2).reshape(n * steps, -1)
    Xs = ((X - np.asarray(mu)) / np.asarray(sd)).astype(np.float32)
    P = np.asarray(layer.pre_mlp(layer.prototypes))
    ne, sh, dg, chk = [], [], [], 0.0
    for ix in np.array_split(np.arange(len(Xs)), max(1, len(Xs) // 10000)):
        Z = np.asarray(layer.pre_mlp(tf.constant(Xs[ix])))
        d2 = (Z ** 2).sum(1)[:, None] - 2 * Z @ P.T + (P ** 2).sum(1)[None, :]
        wgt = np.exp(-(d2 - d2.min(1, keepdims=True)))
        wgt /= wgt.sum(1, keepdims=True)
        full = wgt @ vals
        chk = max(chk, float(np.abs(full - np.asarray(layer(tf.constant(Xs[ix])))).max()))
        idx = np.argpartition(-wgt, top, axis=1)[:, :top]
        wt = np.take_along_axis(wgt, idx, 1)
        part = (wt[:, :, None] * vals[idx]).sum(1) / wt.sum(1, keepdims=True)
        ne.append(1.0 / (wgt ** 2).sum(1)); sh.append(wt.sum(1)); dg.append(np.abs(part - full))
    ne, sh, dg = np.concatenate(ne), np.concatenate(sh), np.concatenate(dg)
    out.update(n_eff_median=float(np.median(ne)), top_share_median=float(np.median(sh)),
               deletion_median=np.median(dg, 0).round(6).tolist(), deletion_p90=np.quantile(dg, .9, 0).round(6).tolist(),
               decisions=int(len(ne)), recompute_max_abs=chk)
    return out


def spy_excess(gym, w) -> dict:
    """SPY only (inference): the holding minus the listed call's delta, and the P&L of that difference, sum_t
    (h_t - delta_t) (S_{t+1} - S_t) over the episode (price changes, in basis points of S0), averaged over episodes.
    It separates what an agent earns by holding more or less stock than the option's delta from the delta hedge."""
    r = gym(w.tf_data)
    h = np.cumsum(np.asarray(r["actions"])[:, :, 0], axis=1)
    dl = np.asarray(w.data.features.per_step["call_delta"])
    dS = np.diff(np.asarray(w.details.spot_all), axis=1)
    dev = h - dl
    return {"mean_dev": float(dev.mean()), "mean_abs_dev": float(np.abs(dev).mean()),
            "excess_pnl_bp": float((dev * dS).sum(1).mean() * 1e4)}


# ------------------------------------------------------------------------------------------------------------ runs

def _save(world: str, tag: str, ev: dict, meta: dict, smoke: bool) -> None:
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    ep = store(world, smoke) / "episodes"
    ep.mkdir(parents=True, exist_ok=True)
    for part in ("in", "test"):
        np.save(ep / f"{tag}_{part}_gains.npy", ev[part]["gains"].astype(np.float32))
    (OUT / "runs" / f"{tag}.json").write_text(json.dumps({**meta, **X7.summarise(ev)}, indent=1))


def run(world: str, arm: str, seed: int, epochs: int, smoke: bool = False, force: bool = False) -> None:
    tag = f"{world}_{arm}_s{seed}_e{epochs}" + ("_smoke" if smoke else "")
    vtag = f"{world}_{arm}+val_s{seed}_e{epochs}" + ("_smoke" if smoke else "")
    restore = world == "SV" and arm in ("dh", "ph") and not smoke          # X8's runs: trainer's selection only
    done = (OUT / "runs" / f"{tag}.json").exists() and (restore or (OUT / "runs" / f"{vtag}.json").exists())
    if done and not (smoke or force):
        print(f"{tag}: records exist, skipping")
        return
    if not X9._claim(f"x10_{tag}"):
        print(f"{tag}: running in another process, skipping")
        return
    X7.tf_setup()
    from protorl.finance import tf_case_hedge as C
    from protorl.finance import tf_regime_proto as T
    C.install()
    T.install()                                             # as in X8's runs (restoring X8's caches)
    X9.install_val_tracker()
    w, v, tests = worlds(world, smoke)
    if world == "SV":                                       # X8's worlds carried the belief feature; it is not an
        hmm = X9.cached_hmm(w)                              # input of any X10 agent, but keeps X8's world ids
        for x in [w, v] + list(tests):
            T.add_belief(x, hmm)
    meta = {"world": world, "arm": arm, "seed": seed, "epochs": epochs, **ARMS[arm], "smoke": smoke}
    if arm != "dh" and not restore:
        wait_for([case_lib(world, seed, smoke), teacher_lib(world, seed, smoke)], tag)
    if restore:
        gym, secs = X9.restored(arm, seed, w, v)
        meta.update(selection="train", restore_secs=secs, source="X8's trained run, restored read-only")
        if arm == "ph":
            meta["interp"] = case_stats(gym, tests[0], world, seed, smoke)
        _save(world, tag, X7.evaluate(gym, w, tests), meta, smoke)
        return
    cache = store(world, smoke) / "tf_cache" / tag
    gym, secs = build_and_train(world, arm, seed, epochs, w, v, cache, smoke)
    pd = X9.progress(cache)
    meta.update(train_secs=secs, best_epoch=int(pd.best_epoch), last_epoch=int(pd.epoch),
                curve_train=[round(float(x), 6) for x in pd.losses.training],
                curve_val=[round(float(x), 6) for x in pd.losses.val])
    case = ARMS[arm]["kind"] in ("ph", "case")
    for sel in ("train", "val"):
        if sel == "val":
            gym.set_weights(pd.x9_best_val_weights)
        m = {**meta, "selection": sel}
        if sel == "val":
            m.update(arm=f"{arm}+val", val_epoch=int(pd.x9_best_val_epoch))
        if case:
            m["interp"] = case_stats(gym, tests[0], world, seed, smoke)
        if world == "SPY":
            m["excess"] = spy_excess(gym, tests[0])
        if world == "SV" and arm in ("ours", "ph_dh") and epochs == 20 and not smoke:
            m["x9_max_abs_weight_diff"] = _x9_diff(gym, arm, seed, sel)
        _save(world, vtag if sel == "val" else tag, X7.evaluate(gym, w, tests), m, smoke)
        if arm == "dh" and sel == "train" and not (world == "SV" and not smoke):
            # the seed's case library (the authors' extraction from this Deep Hedging) and teacher values
            if not case_lib(world, seed, smoke).exists():
                tmp = case_lib(world, seed, smoke).with_suffix(f".tmp{os.getpid()}.pkl")
                X7.extract_prototypes(gym, w, K[world], tmp)
                os.replace(tmp, case_lib(world, seed, smoke))
            teacher_library(gym, w, case_lib(world, seed, smoke), teacher_lib(world, seed, smoke))


def _x9_diff(gym, arm: str, seed: int, sel: str) -> float:
    """Largest absolute difference between this run's weights and X9's confirmation run of the same seed (X9's
    target_teacher for ours, X9's trade form for ProtoHedge's agent started from Deep Hedging)."""
    v = {"ours": "target_teacher", "ph_dh": "trade_teacher"}[arm]
    fs = sorted((X9.OUT / "tf_cache" / f"confirm_SV_{v}_s{seed}_e20").glob("*.pck"))
    if len(fs) != 1:
        return float("nan")
    p = pickle.load(open(fs[0], "rb"))["progress_data"]
    ref = p.x9_best_val_weights if sel == "val" else p.best_weights
    mine = gym.get_weights()
    if len(mine) != len(ref) or any(np.shape(a) != np.shape(b) for a, b in zip(mine, ref)):
        return float("nan")
    return float(max(np.abs(np.asarray(a) - np.asarray(b)).max() for a, b in zip(mine, ref)))


# ------------------------------------------------------------------------------------------------------------ grade
# Frozen in the X10 pre-registration (docs/decision_log.md). Labels are `<arm>[+val]@<epochs>`. SV and BS: relative
# change in the seed-mean CVaR of the per-path test gains (+ = less risk), intervals resampling model seeds and then
# test paths within each seed (X8's scheme). SPY: difference in basis points of the initial spot, intervals resampling
# model seeds and moving blocks of BLOCK consecutive test episodes shared by all seeds (the episodes overlap and every
# seed sees the same history). A hypothesis is met if the lower bound clears its threshold: the primary family at the
# Bonferroni level 1 - 0.05/3, the others at 95%.
PRIMARY = (("P-SV", "SV", "ours+val@20", "ph@800", .05, 0.0),
           ("P-BS", "BS", "ours+val@20", "ph@800", .05, -0.01),
           ("P-SPY", "SPY", "ours+val@20", "ph@800", .05, -5.0))
SECONDARY = tuple(
    [(f"F20-{w}", w, "ours+val@20", "ph_dh+val@20", .05, 0.0) for w in ("SV", "BS", "SPY")]
    + [(f"F800-{w}", w, "ours+val@800", "ph_dh+val@800", .05, 0.0) for w in ("SV", "BS", "SPY")]
    + [("V-SV", "SV", "ours+val@20", "ph_rerun+val@800", .05, 0.0), ("V-BS", "BS", "ours+val@20", "ph+val@800", .05, -0.01),
       ("V-SPY", "SPY", "ours+val@20", "ph+val@800", .05, -5.0)]
    + [(f"D50-{w}", w, "ours+val@20", "dh@800", .5, t) for w, t in (("SV", -0.005), ("BS", -0.005), ("SPY", -2.0))]
    + [(f"D5-{w}", w, "ours+val@20", "dh@800", .05, t) for w, t in (("SV", -0.01), ("BS", -0.01), ("SPY", -5.0))])
INTERP = (("I-SV", "SV"), ("I-BS", "BS"), ("I-SPY", "SPY"))   # ours+val@20's median spot fidelity gap < ph@800's, every seed
BLOCK = 20
BOOT_SEED = 20261115
NAMES = {.5: "CVaR50", .05: "CVaR5", .01: "CVaR1"}


def _cv(x, a):
    return X8._cv(x, a)


def load(world: str, smoke: bool = False) -> tuple[dict, dict, dict]:
    """Test gains G[label][seed], test utilities U[label][seed] and records R[label][seed] of one world."""
    G, U, R = {}, {}, {}
    for f in sorted((OUT / "runs").glob(f"{world}_*.json")):
        r = json.loads(f.read_text())
        if bool(r.get("smoke")) != smoke:
            continue
        lab = f"{r['arm']}@{r['epochs']}"
        G.setdefault(lab, {})[r["seed"]] = np.load(store(world, smoke) / "episodes" / f"{f.stem}_test_gains.npy").reshape(-1)
        U.setdefault(lab, {})[r["seed"]] = r["test_utility"]
        R.setdefault(lab, {})[r["seed"]] = r
    return G, U, R


def spy_test_order(split: str = "test") -> tuple[np.ndarray, np.ndarray]:
    """Order of the SPY test episodes by start date (the runs store them in panel order) and their start dates.
    Smoke runs are scored on the validation years, so their grade uses split 'val'."""
    from protorl.finance.tf_spy_world import load_panel, split_index
    p = load_panel()
    idx = split_index(p["dates"], split)
    d0 = p["dates"][idx, 0]
    return np.argsort(d0, kind="stable"), np.sort(d0)


def spy_references(split: str = "test") -> dict:
    """Unhedged and the panel's delta hedge on the SPY test episodes, in ProtoHedge's gym accounting."""
    from protorl.finance.tf_spy_world import load_panel, split_index, COST_S, BOUND
    p = load_panel()
    idx = split_index(p["dates"], split)
    S, g, pay = p["S"][idx], p["g"][idx], p["payoff"][idx]
    hedges = np.cumsum(g[:, ::-1], axis=1)[:, ::-1]
    cost = COST_S * np.abs(S[:, :20])
    out = {}
    for name, h in (("unhedged", np.zeros((len(idx), 20))), ("delta", np.clip(p["call_delta"][idx], -BOUND, BOUND))):
        a = np.diff(h, axis=1, prepend=0.0)
        out[name] = pay + (a * hedges).sum(1) - (np.abs(a) * cost).sum(1)
    return out


def boot(A: np.ndarray, B: np.ndarray, alpha: float, kind: str, n_boot: int, seed: int = BOOT_SEED):
    """Point estimate and replicates (paths only; seeds and paths) of the statistic for agents A, B (seeds x paths,
    paired on paths). kind 'rel': relative change; 'abs': difference in basis points with shared moving blocks."""
    S, n = A.shape
    stat = (lambda ca, cb: (ca - cb) / abs(cb)) if kind == "rel" else (lambda ca, cb: (ca - cb) * 1e4)
    m = lambda X, i, ss: np.mean([_cv(X[s][i if i.ndim == 1 else i[k]], alpha) for k, s in enumerate(ss)])
    pt = stat(np.mean([_cv(x, alpha) for x in A]), np.mean([_cv(x, alpha) for x in B]))
    rng = np.random.default_rng(seed)
    rp, rs = [], []
    allseeds = np.arange(S)
    for _ in range(n_boot):
        if kind == "rel":                                   # X8: paths; then seeds, and paths within each drawn seed
            i = rng.integers(0, n, n)
            rp.append(stat(m(A, i, allseeds), m(B, i, allseeds)))
            ss = rng.integers(0, S, S)
            j = rng.integers(0, n, (S, n))
            rs.append(stat(m(A, j, ss), m(B, j, ss)))
        else:                                               # moving blocks of consecutive episodes, shared by seeds
            st = rng.integers(0, n - BLOCK + 1, int(np.ceil(n / BLOCK)))
            i = (st[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n]
            rp.append(stat(m(A, i, allseeds), m(B, i, allseeds)))
            ss = rng.integers(0, S, S)
            rs.append(stat(m(A, i, ss), m(B, i, ss)))
    return pt, np.asarray(rp), np.asarray(rs)


def _pair(G: dict, a: str, b, world: str):
    """Paired arrays (seeds x paths) of label a and label b (or a fixed reference array b, the same for every seed)."""
    if isinstance(b, np.ndarray):
        S = sorted(G.get(a, {}))
        if not S:
            return S, None, None
        return S, np.stack([G[a][s] for s in S]), np.stack([b for _ in S])
    S = sorted(set(G.get(a, {})) & set(G.get(b, {})))
    if not S:
        return S, None, None
    return S, np.stack([G[a][s] for s in S]), np.stack([G[b][s] for s in S])


def grade(smoke: bool = False, n_boot: int = 2000, n_boot_pairs: int = 1000) -> None:
    lines = ["# X10: the frozen case hedger against ProtoHedge and Deep Hedging, fairly compared, in three worlds", "",
             "ProtoHedge's original code and settings throughout. Labels `<arm>[+val]@<epochs>`: `+val` = the epoch with "
             "the lowest validation loss, otherwise the trainer's selection (lowest training loss). `ph@800` in SV is X8's "
             "run (trainer's selection only). SV and BS: relative change of the seed-mean CVaR of test gains (+ = less "
             "risk), test worlds 81-90; SPY: difference in basis points of the initial spot, test episodes 2019-01 to "
             "2025-08. Intervals: seeds and paths (SV, BS) or seeds and shared blocks of 20 episodes (SPY).", ""]
    data = {w: load(w, smoke) for w in ("SV", "BS", "SPY")}
    order = None
    if any(data["SPY"][0].values()):
        order, d0 = spy_test_order("val" if smoke else "test")
        for lab in data["SPY"][0]:
            for s in data["SPY"][0][lab]:
                data["SPY"][0][lab][s] = data["SPY"][0][lab][s][order]
        refs = {k: v[order] for k, v in spy_references("val" if smoke else "test").items()}
    kind = {"SV": "rel", "BS": "rel", "SPY": "abs"}
    fmt = lambda w, x: f"{x:+.2%}" if kind[w] == "rel" else f"{x:+.1f} bp"

    def test(name, w, a, b, al, thr, level, nb):
        G = data[w][0]
        S, A, B = _pair(G, a, b, w)
        if A is None or len(S) == 0:
            return f"| {name} | {w} | {a} vs {b} | {NAMES[al]} | > {fmt(w, thr)} | | | | | not graded (missing runs) |"
        pt, rp, rs = boot(A, B, al, kind[w], nb)
        q = (1 - level) / 2
        lo, hi = np.quantile(rs, [q, 1 - q])
        plo, phi = np.quantile(rp, [q, 1 - q])
        better = sum(_cv(x, al) > _cv(y, al) for x, y in zip(A, B))
        return (f"| {name} | {w} | {a} vs {b} | {NAMES[al]} | > {fmt(w, thr)} | {fmt(w, pt)} | [{fmt(w, lo)}, {fmt(w, hi)}] "
                f"| [{fmt(w, plo)}, {fmt(w, phi)}] | {better}/{len(S)} | {'**met**' if lo > thr else '**not met**'} |")

    head = ("| | World | Comparison | Metric | Threshold | Change | Interval, seeds and paths/blocks | Interval, paths/blocks "
            "| Seeds better | Verdict |", "|---|---|---|---|---|---|---|---|---|---|")
    lines += ["## Primary (Bonferroni: 98.33% intervals)", "", *head]
    lines += [test(*h, level=1 - 0.05 / 3, nb=n_boot) for h in PRIMARY]
    lines += ["", "## Secondary (95% intervals)", "", *head]
    lines += [test(*h, level=0.95, nb=n_boot) for h in SECONDARY]
    lines += ["", "## Interpretability (case fidelity: median gap over cases, spot, per seed)", "",
              "| | World | ours+val@20 below ph@800 on | Verdict |", "|---|---|---|---|"]
    for name, w in INTERP:
        R = data[w][2]
        S = sorted(set(R.get("ours+val@20", {})) & set(R.get("ph@800", {})))
        k = sum(R["ours+val@20"][s]["interp"]["fidelity_median"][0] < R["ph@800"][s]["interp"]["fidelity_median"][0] for s in S)
        lines.append(f"| {name} | {w} | {k}/{len(S)} seeds | {'**met**' if S and k == len(S) == len(SEEDS) else '**not met**'} |")
    for w in ("SV", "BS", "SPY"):
        G, U, R = data[w]
        if not G:
            continue
        lines += ["", f"## {w}: agents (mean over seeds)", "",
                  "| Agent | Seeds | Utility | CVaR50 | CVaR5 | CVaR1 | Mean | Failures | Epoch kept (median) | Train min (median) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for lab in sorted(G):
            S = sorted(G[lab])
            f = lambda al: np.mean([_cv(G[lab][s], al) for s in S])
            fail = ""
            if "dh@800" in U:
                thr = (lambda u, d: (u - d) / abs(d) < -0.03) if w != "SPY" else (lambda u, d: (u - d) * 1e4 < -2.0)
                fl = [s for s in S if s in U["dh@800"] and thr(U[lab][s], U["dh@800"][s])]
                fail = f"{len(fl)}/{len(S)}" + (f" ({fl})" if fl else "")
            ep = [R[lab][s].get("val_epoch", R[lab][s].get("best_epoch")) for s in S]
            ep = [e for e in ep if e is not None]
            ts = [R[lab][s].get("train_secs") for s in S if R[lab][s].get("train_secs")]
            lines.append(f"| {lab} | {len(S)} | {np.mean([U[lab][s] for s in S]):.5f} | {f(.5):.5f} | {f(.05):.4f} | "
                         f"{f(.01):.4f} | {np.mean([G[lab][s].mean() for s in S]):.5f} | {fail} | "
                         f"{np.median(ep) if ep else ''} | {np.median(ts) / 60 if ts else 0:.0f} |")
        if w == "SPY" and order is not None:
            for nm, x in refs.items():
                lines.append(f"| {nm} (no learning) | - | | {_cv(x, .5):.5f} | {_cv(x, .05):.4f} | {_cv(x, .01):.4f} | "
                             f"{x.mean():.5f} | | | |")
        lines += ["", f"## {w}: reported without prediction (95%, {n_boot_pairs} replicates)", "",
                  "| Comparison | Metric | Change | Interval, seeds and paths/blocks | Seeds better |", "|---|---|---|---|---|"]
        others = [l for l in sorted(G) if l not in ("ph@800", "dh@800")]
        refs_w = [("ph@800", None), ("dh@800", None)] + ([("delta", refs["delta"])] if w == "SPY" and order is not None else [])
        for a in others + ["ph@800"]:
            for bname, barr in refs_w:
                if a == bname:
                    continue
                S, A, B = _pair(G, a, barr if barr is not None else bname, w)
                if A is None or not S:
                    continue
                for al in (.5, .05, .01):
                    pt, _, rs = boot(A, B, al, kind[w], n_boot_pairs)
                    lo, hi = np.quantile(rs, [.025, .975])
                    better = sum(_cv(x, al) > _cv(y, al) for x, y in zip(A, B))
                    lines.append(f"| {a} vs {bname} | {NAMES[al]} | {fmt(w, pt)} | [{fmt(w, lo)}, {fmt(w, hi)}] | {better}/{len(S)} |")
        lines += ["", f"## {w}: interpretability (medians over seeds)", "",
                  "| Agent | Fidelity gap, median (per instrument) | Fidelity gap, p90 | Effective cases per decision | "
                  "Weight of the top 5 cases | Top-5 deletion change, median / p90 (spot) | Recompute check |",
                  "|---|---|---|---|---|---|---|"]
        for lab in sorted(R):
            rs_ = [R[lab][s]["interp"] for s in sorted(R[lab]) if "interp" in R[lab][s]]
            if not rs_:
                continue
            med = lambda key, j=0: float(np.median([r[key][j] for r in rs_]))
            fid = " / ".join(f"{med('fidelity_median', j):.4f}" for j in range(len(rs_[0]["fidelity_median"])))
            fid90 = " / ".join(f"{med('fidelity_p90', j):.4f}" for j in range(len(rs_[0]["fidelity_p90"])))
            lines.append(f"| {lab} | {fid} | {fid90} | {np.median([r['n_eff_median'] for r in rs_]):.1f} | "
                         f"{np.median([r['top_share_median'] for r in rs_]):.3f} | {med('deletion_median'):.4f} / "
                         f"{med('deletion_p90'):.4f} | {max(r['recompute_max_abs'] for r in rs_):.1e} |")
        lines += ["", f"## {w}: per seed (test CVaR50 / CVaR5 / CVaR1)", ""]
        main = [l for l in ("ours+val@20", "ph_dh+val@20", "ours+val@800", "ph_dh+val@800", "ph@800", "ph+val@800",
                            "ph_rerun+val@800", "dh@800") if l in G]
        lines += ["| Seed | " + " | ".join(main) + " |", "|---|" + "---|" * len(main)]
        for s in SEEDS:
            lines.append(f"| {s} | " + " | ".join(f"{_cv(G[l][s], .5):.5f} / {_cv(G[l][s], .05):.4f} / {_cv(G[l][s], .01):.4f}"
                                                  if s in G[l] else "" for l in main) + " |")
        if w == "SV":
            lines += ["", "## SV: reproduction of X9 (largest absolute weight difference to X9's run of the same seed)", "",
                      "| Agent | Seeds | Max difference |", "|---|---|---|"]
            for lab in ("ours@20", "ours+val@20", "ph_dh@20", "ph_dh+val@20"):
                v = [R[lab][s].get("x9_max_abs_weight_diff") for s in sorted(R.get(lab, {}))]
                v = [x for x in v if x is not None]
                if v:
                    lines.append(f"| {lab} | {len(v)} | {max(v):.2e} |")
        if w == "SPY":
            lines += ["", "## SPY: holding minus the listed call's delta, on the test episodes (medians over seeds)", "",
                      "| Agent | Mean | Mean absolute | P&L of the difference (bp per episode) |", "|---|---|---|---|"]
            for lab in sorted(R):
                ex = [R[lab][s]["excess"] for s in sorted(R[lab]) if "excess" in R[lab][s]]
                if ex:
                    lines.append(f"| {lab} | {np.median([e['mean_dev'] for e in ex]):+.3f} | "
                                 f"{np.median([e['mean_abs_dev'] for e in ex]):.3f} | {np.median([e['excess_pnl_bp'] for e in ex]):+.1f} |")
        if w == "SPY" and order is not None:
            yrs = pd_years(d0)
            lines += ["", "## SPY: test sub-windows (mean over seeds; no intervals)", "",
                      "| Agent | " + " | ".join(f"{a}-{b} CVaR50 / CVaR5" for a, b in SUBWIN) + " |", "|---|" + "---|" * len(SUBWIN)]
            for lab in main + ["delta", "unhedged"]:
                cells = []
                for a, b in SUBWIN:
                    msk = (yrs >= a) & (yrs <= b)
                    if lab in refs:
                        x = refs[lab][msk]
                        cells.append(f"{_cv(x, .5):.5f} / {_cv(x, .05):.4f}")
                    else:
                        S = sorted(G[lab])
                        cells.append(f"{np.mean([_cv(G[lab][s][msk], .5) for s in S]):.5f} / "
                                     f"{np.mean([_cv(G[lab][s][msk], .05) for s in S]):.4f}")
                lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    out = OUT / ("SUMMARY_smoke.md" if smoke else "SUMMARY.md")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


SUBWIN = ((2019, 2021), (2022, 2024), (2025, 2025))


def pd_years(d0: np.ndarray) -> np.ndarray:
    import pandas as pd
    return np.asarray(pd.to_datetime(d0, unit="D").year)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=["SV", "BS", "SPY"])
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--grade", action="store_true")
    a = ap.parse_args()
    if a.grade:
        X7.tf_setup()
        grade(a.smoke)
    else:
        run(a.world, a.arm, a.seed, a.epochs, a.smoke, a.force)
