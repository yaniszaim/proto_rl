#!/usr/bin/env python
"""X9: case-based hedgers on ProtoHedge's original code that store target holdings (src/protorl/finance/tf_case_hedge.py),
against the original ProtoHedge and Deep Hedging in the stochastic-volatility world of ProtoHedge's paper.

Variants (ours; ProtoHedge and Deep Hedging run with their code and the paper's SV settings):
  ph                         the original ProtoHedge (their ProtoAgent and prototypes)
  target                     cases store the holding to reach, not the trade; ProtoHedge's layer, initialisation, cases
  target_teacher             ... case values start at Deep Hedging's holding at each case state
  target_teacher_res         ... and the similarity starts from a Gaussian kernel (residual metric)
  target_belief              target form, library in (belief, state) as X8's ProtoHedge-with-belief
  target_teacher_res_belief  all of the above
  target_res                 target form, residual metric, random initialisation
  aim                        target form with a learned per-instrument trading rate: trade = rho * (case holding - holding)
  aim_mkt                    ... with cases matched on the market state only (their holding coordinates dropped)
  target_mkt                 target form, cases matched on the market state only
  target_regime              target form, X8's two regime libraries combined through the belief by stakes
  target_k100                target form with 100 cases: the authors' extraction with K = 100 from the seed's Deep
                             Hedging (the library size ProtoHedge's paper uses in its Black-Scholes world)
  target_teacher_k100        target_teacher with 100 cases (the target_k100 library)
  trade_teacher              ProtoHedge's form (cases store trades) with the teacher initialisation: case values start
                             at Deep Hedging's trade at each case state (the ablation of target_teacher's form)
Every run from round 2 on also records the epoch with the lowest validation loss and evaluates it as `<variant>+val`,
beside the trainer's own choice (lowest training loss). Records of runs with a learned trading rate carry the rates.
Cases are X7/X8's: the authors' extraction (k-means medoids of Deep-Hedging-visited states) from that seed's Deep
Hedging, which is also the teacher. Every run seeds Python's `random`, numpy and TensorFlow with the model seed before
the gym is built, so runs are reproducible (Keras draws initial weights through Python's `random`).

  /opt/anaconda3/envs/ph_tf213/bin/python scripts/x9_case_hedge.py --phase pilot --seed 0 --variant target
  ... --grade --phase pilot
Protocol: docs/decision_log.md (X9).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import x8_regime_ph_orig as X8                             # imports X7 (sets up .ph_pkg and thread limits)
X7 = X8.X7
import numpy as np

OUT = ROOT / "results" / "x9"
TEST = {"pilot": list(range(41, 46)), "dev": list(range(41, 46)), "confirm": list(range(71, 81))}
EPOCHS = {"pilot": 100, "dev": 800, "confirm": 800}
K = 500
SIZES = {"belief": 1, "delta": 2, "price": 2, "time_left": 1}
BASE = ["price", "delta", "time_left"]
VARIANTS = {
    "ph": dict(kind="ph"),
    "dh": dict(kind="dh"),
    "target": dict(form="target", lib="ph", init="random", metric="learned"),
    "target_res": dict(form="target", lib="ph", init="random", metric="residual"),
    "target_teacher": dict(form="target", lib="ph", init="teacher", metric="learned"),
    "target_teacher_res": dict(form="target", lib="ph", init="teacher", metric="residual"),
    "target_belief": dict(form="target", lib="belief", init="random", metric="learned"),
    "target_teacher_res_belief": dict(form="target", lib="belief", init="teacher", metric="residual"),
    "trade_teacher_res": dict(form="trade", lib="ph", init="teacher", metric="residual"),
    # round 2 (2026-11-14): a learned per-instrument trading rate, and cases matched on the market state only
    "aim": dict(form="target", lib="ph", init="random", metric="learned", rate="learned"),
    "aim_mkt": dict(form="target", lib="ph", init="random", metric="learned", rate="learned", state="market"),
    "target_mkt": dict(form="target", lib="ph", init="random", metric="learned", state="market"),
    "target_regime": dict(form="target", lib="regime", init="random", metric="learned", rule="stakes"),
    # round 3 (2026-11-14): fewer cases, against the overfitting of the 500-case target form at 800 epochs
    "target_k100": dict(form="target", lib="ph", init="random", metric="learned", K=100),
    # round 3, extended (2026-11-14): the teacher initialisation with 100 cases
    "target_teacher_k100": dict(form="target", lib="ph", init="teacher", metric="learned", K=100),
    # round 4 (2026-11-15): ProtoHedge's trade form with the teacher initialisation, at the leader's short budgets
    "trade_teacher": dict(form="trade", lib="ph", init="teacher", metric="learned"),
}


def seed_all(seed: int) -> None:
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def teacher_library(dh, world, src: Path, dst: Path, features: list[str]) -> None:
    """Copy of library `src` with Deep Hedging's soft-clipped trade at each case state (`teacher_trade`) and its
    holding after that trade (`teacher_target`). Written atomically, so concurrent jobs may race harmlessly."""
    import tensorflow as tf
    if dst.exists():
        return
    d = pickle.load(open(src, "rb"))
    raw = d["scaler"].inverse_transform(d["prototypes"])
    cols, i = {}, 0
    for k in sorted(features):                              # the agents concatenate features in sorted order
        cols[k] = raw[:, i:i + SIZES[k]]
        i += SIZES[k]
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


def sized_library(seed: int, k: int, world, val_world, smoke: bool) -> Path:
    """ProtoHedge's case library with k cases for this seed: the authors' extraction (X7.extract_prototypes, k-means
    medoids of the states the seed's Deep Hedging visits on the training world), written atomically to X9's own
    directory, so concurrent jobs may race harmlessly."""
    dst = OUT / ("prototypes_smoke" if smoke else "prototypes") / f"SV_s{seed}_K{k}.pkl"
    if not dst.exists():
        dh, _ = X8.trained("SV", "dh", seed, 800, world, val_world)      # the seed's Deep Hedging, from its cache
        tmp = dst.with_suffix(f".tmp{os.getpid()}")
        X7.extract_prototypes(dh, world, k, tmp)
        os.replace(tmp, dst)
    return dst


def libraries(variant: str, seed: int, world, val_world, smoke: bool) -> list[str]:
    """Library files for a variant: X7/X8's case files for this seed (or ProtoHedge's extraction with another number
    of cases), with teacher values added if needed."""
    v = VARIANTS[variant]
    P = X8.proto_paths("SV", seed, K, False)
    if v.get("K", K) != K:
        assert v["lib"] == "ph", "other library sizes exist for ProtoHedge's library only"
        P = {"ph": sized_library(seed, v["K"], world, val_world, smoke)}
    src = [P["ph"]] if v["lib"] == "ph" else [P["belief"]] if v["lib"] == "belief" else list(P["regime"])
    for p in src:
        assert p.exists(), f"missing case library {p} (its Deep Hedging run must extract it first)"
    if v["init"] != "teacher":
        return [str(p) for p in src]
    feats = BASE + (["belief"] if v["lib"] == "belief" else [])
    lib_dir = OUT / ("prototypes_smoke" if smoke else "prototypes")
    dst = [lib_dir / (p.stem + "_teacher.pkl") for p in src]
    if not all(p.exists() for p in dst):
        dh, _ = X8.trained("SV", "dh", seed, 800, world, val_world)      # the seed's Deep Hedging, from its cache
        for s, t in zip(src, dst):
            teacher_library(dh, world, s, t, feats)
    return [str(p) for p in dst]


def cached_hmm(world):
    """X8's HMM (2 states on the training world's log returns, 10 starts, seed 0), fitted once and cached: every X9 job
    uses the same training world, so the fit is the same in every job."""
    f = OUT / "hmm_SV.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    hmm = X8.hmm_for(world)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        pickle.dump(hmm, fh)
    os.replace(tmp, f)
    return hmm


def build_and_train(variant: str, seed: int, epochs: int, world, val_world, tag: str, smoke: bool, hmm):
    from deephedging.gym import VanillaDeepHedgingGym
    from deephedging.trainer import train
    v = VARIANTS[variant]
    cache = OUT / "tf_cache" / (f"smoke_{tag}" if smoke else tag)
    c = X7.base_config("SV", epochs, cache)
    if v.get("kind") == "dh":
        c.gym.agent.network.depth = 3
        c.gym.agent.network.activation = "softplus"
        c.gym.agent.init_delta.active = False
    elif v.get("kind") == "ph":
        c.gym.agent.agent_type = "protopnet"
        c.gym.agent.features = BASE
        c.gym.agent.prototype_path = str(X8.proto_paths("SV", seed, K, False)["ph"])
    else:
        c.gym.agent.agent_type = "protopnet"                 # as ProtoHedge: the gym adds no extra soft clip
        c.gym.agent.features = BASE + (["belief"] if v["lib"] == "belief" else [])
        c.gym.agent.case_form = v["form"]
        c.gym.agent.case_paths = libraries(variant, seed, world, val_world, smoke)
        c.gym.agent.case_init = v["init"]
        c.gym.agent.case_metric = v["metric"]
        if v["lib"] == "regime":
            c.gym.agent.rule = v["rule"]
            c.gym.agent.stakes = [float(x) for x in hmm.var]
        if v.get("rate") == "learned":                       # set only when used, so earlier caches keep their keys
            c.gym.agent.case_rate = "learned"
        if v.get("state") == "market":
            c.gym.agent.case_state = "market"
    seed_all(seed)
    gym = VanillaDeepHedgingGym(c.gym)
    t0 = time.time()
    if epochs == 0:                                         # untrained: build the agent with its initial values only
        gym(world.tf_data)
    else:
        train(gym=gym, world=world, val_world=val_world, config=c.trainer)
    return gym, time.time() - t0


def install_val_tracker() -> None:
    """Beside ProtoHedge's trainer, which keeps the epoch with the lowest training loss, record the weights of the epoch
    with the lowest validation loss (the validation world it already evaluates every epoch). This adds attributes to
    the trainer's progress record and changes nothing the trainer does; both selections are then evaluated."""
    import deephedging.trainer as TR
    P = TR.TrainingProgressData
    if getattr(P, "_x9_val", False):
        return
    orig = P.on_epoch_end

    def on_epoch_end(self, *, gym, world, val_world, loop_epoch, time_epoch, batch_loss):
        orig(self, gym=gym, world=world, val_world=val_world, loop_epoch=loop_epoch, time_epoch=time_epoch,
             batch_loss=batch_loss)
        v = float(self.losses.val[-1])
        if v < getattr(self, "x9_best_val", np.inf):
            self.x9_best_val, self.x9_best_val_epoch, self.x9_best_val_weights = v, self.epoch, gym.get_weights()

    P.on_epoch_end = on_epoch_end
    P._x9_val = True


def progress(cache: Path):
    """The trainer's progress record, from its cache file (written when training ends)."""
    fs = sorted(cache.glob("*.pck"))
    assert len(fs) == 1, (cache, fs)
    return pickle.load(open(fs[0], "rb"))["progress_data"]


def _claim(tag: str) -> bool:
    """Take results/x9/locks/<tag>.lock for this process (removed at exit); False if a live process holds it."""
    import atexit
    lk = OUT / "locks" / f"{tag}.lock"
    lk.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                os.kill(int(lk.read_text().strip()), 0)              # holder alive?
                return False
            except PermissionError:
                return False
            except (ValueError, ProcessLookupError, FileNotFoundError):
                lk.unlink(missing_ok=True)                            # stale lock: take it over
                continue
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        atexit.register(lambda: lk.unlink(missing_ok=True))
        return True
    return False


def _save(tag: str, ev: dict, meta: dict) -> None:
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "episodes").mkdir(parents=True, exist_ok=True)
    for part in ("in", "test"):
        np.save(OUT / "episodes" / f"{tag}_{part}_gains.npy", ev[part]["gains"].astype(np.float32))
    (OUT / "runs" / f"{tag}.json").write_text(json.dumps({**meta, **X7.summarise(ev)}, indent=1))


def run(seed: int, variant: str, phase: str, epochs: int, smoke: bool, force: bool = False) -> None:
    tag = f"{phase}_SV_{variant}_s{seed}_e{epochs}" + ("_smoke" if smoke else "")
    vjson = OUT / "runs" / f"{phase}_SV_{variant}+val_s{seed}_e{epochs}.json"
    if not (smoke or force) and (OUT / "runs" / f"{tag}.json").exists() and (epochs == 0 or vjson.exists()):
        print(f"{tag}: records exist, skipping (--force reruns)")   # a second lane runner may have run it already
        return
    if not _claim(tag):
        print(f"{tag}: running in another process, skipping")
        return
    X7.tf_setup()
    from protorl.finance import tf_case_hedge as C
    from protorl.finance import tf_regime_proto as T
    C.install()
    install_val_tracker()
    c = X7.base_config("SV", epochs, OUT / "tmp")
    world, val_world = X7.make_worlds(c)
    hmm = cached_hmm(world)
    for w in (world, val_world):
        T.add_belief(w, hmm)
    X7.TEST_SEEDS = TEST[phase]
    ts = X7.test_worlds("SV", 200 if smoke else None)
    for w in ts:
        T.add_belief(w, hmm)
    gym, secs = build_and_train(variant, seed, epochs, world, val_world, tag, smoke, hmm)
    meta = {"world": "SV", "variant": variant, "seed": seed, "phase": phase, "epochs": epochs,
            **{k: v for k, v in VARIANTS[variant].items()}, "train_secs": secs}
    pd = None
    if epochs > 0:
        pd = progress(OUT / "tf_cache" / (f"smoke_{tag}" if smoke else tag))
        meta.update(best_epoch=int(pd.best_epoch), last_epoch=int(pd.epoch),
                    curve_train=[round(float(x), 6) for x in pd.losses.training],
                    curve_val=[round(float(x), 6) for x in pd.losses.val])
    def rates() -> dict:                                    # learned trading rates (spot, option), if the model has them
        r = getattr(gym.agent, "rate_logit", None)
        return {} if r is None else {"rates": [round(float(x), 4) for x in 1.0 / (1.0 + np.exp(-r.numpy()))]}
    # 1) ProtoHedge's trainer's selection: the epoch with the lowest training loss (what the gym holds now)
    _save(tag, X7.evaluate(gym, world, ts), {**meta, "selection": "train", **rates()})
    # 2) the epoch with the lowest validation loss, recorded by install_val_tracker (runs from round 2 on)
    if pd is not None and hasattr(pd, "x9_best_val_weights"):
        gym.set_weights(pd.x9_best_val_weights)
        vtag = f"{phase}_SV_{variant}+val_s{seed}_e{epochs}" + ("_smoke" if smoke else "")
        _save(vtag, X7.evaluate(gym, world, ts), {**meta, "variant": f"{variant}+val", "selection": "val",
                                                   "val_epoch": int(pd.x9_best_val_epoch), **rates()})


# ---------------------------------------------------------------------------------------------------------------- grade

def _refs(phase: str) -> dict:
    """Reference agents on the same test paths: X8 development's 800-epoch runs on worlds 41-45 (X7's Deep Hedging and
    ProtoHedge re-evaluated there, and X8's ProtoHedge with the belief and regime agent)."""
    if phase not in ("pilot", "dev"):
        return {}
    out = {}
    for a in ("dh", "ph", "ph_belief", "regime_stakes"):
        for s in (0, 1, 2):
            f = ROOT / "results" / "x8" / "episodes" / f"dev_SV_{a}_s{s}_test_gains.npy"
            if f.exists():
                out.setdefault(f"{a}@800(X8)", {})[s] = np.load(f).reshape(-1)
    return out


def grade(phase: str) -> None:
    runs = [json.loads(f.read_text()) for f in sorted((OUT / "runs").glob(f"{phase}_*.json")) if "smoke" not in f.name]
    G = {}
    for r in runs:
        tag = f"{phase}_SV_{r['variant']}_s{r['seed']}_e{r['epochs']}"
        G.setdefault(f"{r['variant']}@{r['epochs']}", {})[r["seed"]] = np.load(OUT / "episodes" / f"{tag}_test_gains.npy")
    G.update(_refs(phase))
    cv = X8._cv
    lines = [f"# X9 ({phase}): case hedgers that store target holdings, on ProtoHedge's original code", "",
             f"Test worlds {TEST[phase][0]}-{TEST[phase][-1]}; CVaR of per-path gains (higher = less risk). "
             "Rows `x@800(X8)` are X8 development's runs on the same paths.", "",
             "| Agent | Seeds | CVaR50 | CVaR5 | CVaR1 | Mean |", "|---|---|---|---|---|---|"]
    for a in sorted(G):
        S = sorted(G[a])
        f = lambda al: np.mean([cv(G[a][s], al) for s in S])
        lines.append(f"| {a} | {S} | {f(.5):.5f} | {f(.05):.4f} | {f(.01):.4f} | "
                     f"{np.mean([G[a][s].mean() for s in S]):.5f} |")
    lines += ["", "Per seed (CVaR50 / CVaR5 / CVaR1):", "", "| Agent | " + " | ".join(f"seed {s}" for s in (0, 1, 2)) + " |",
              "|---|---|---|---|"]
    for a in sorted(G):
        lines.append(f"| {a} | " + " | ".join(
            f"{cv(G[a][s], .5):.5f} / {cv(G[a][s], .05):.4f} / {cv(G[a][s], .01):.4f}" if s in G[a] else ""
            for s in (0, 1, 2)) + " |")
    refs = [r for r in ("ph@800(X8)", "dh@800(X8)", f"ph@{EPOCHS[phase]}", f"ph+val@{EPOCHS[phase]}") if r in G]
    lines += ["", "| Comparison | Metric | Change (+ = less risk) | 95%, paths | Seeds better |", "|---|---|---|---|---|"]
    for a in sorted(G):
        if "(X8)" in a or a.startswith("ph@") or a.startswith("ph+val@"):
            continue
        for b in refs:
            S = sorted(set(G[a]) & set(G[b]))
            if not S:
                continue
            A = np.stack([G[a][s] for s in S]); B = np.stack([G[b][s] for s in S])
            for al, nm in ((.5, "CVaR50"), (.05, "CVaR5"), (.01, "CVaR1")):
                pt, (lo, hi), _ = X8.boot(A, B, al, seed=20261113, B=500)
                better = sum(cv(x, al) > cv(y, al) for x, y in zip(A, B))
                lines.append(f"| {a} vs {b} | {nm} | {pt:+.2%} | [{lo:+.2%}, {hi:+.2%}] | {better}/{len(S)} |")
    (OUT / f"SUMMARY_{phase}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", choices=sorted(VARIANTS))
    ap.add_argument("--phase", choices=sorted(TEST), default="pilot")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun even if the run's records exist")
    a = ap.parse_args()
    if a.grade:
        grade(a.phase)
    else:
        run(a.seed, a.variant, a.phase, a.epochs if a.epochs is not None else (2 if a.smoke else EPOCHS[a.phase]), a.smoke,
            a.force)
