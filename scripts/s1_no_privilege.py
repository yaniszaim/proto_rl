#!/usr/bin/env python
"""S1: the robots with no privileged information. Protocol: configs/s1/s1_protocol.yaml (development); the decision
log's S1 entries (the frozen confirmation).

The 2026-11-18 audit found that on the robots SIW is given three things its baselines lack: regime labels in training,
the exact regime filter (the simulator's signal noise, switching rate and gains), and stakes read from the reward
formula. M3 removed the labels and E3 the filter, one at a time, on HalfCheetah only. S1 removes all three together, on
hard HalfCheetah and on hard Ant:
  train   per-regime case libraries learned with the regime hidden (M3's routed training: each step goes to the library
          of the regime the filter believes most likely), where the filter itself is LEARNED during training: a
          switching linear regression of the signal on the velocity, fitted by EM on the signals seen so far and
          refitted as the libraries learn (filters/switching_linear.py). No label, no known noise or switching rate.
  rules   in each scored world: a filter fitted by EM on exploration with random blends of the libraries (E3); stakes
          estimated from the rewards each library earns in each fitted regime (smoothed regime posteriors as weights);
          libraries matched to regimes by those rewards; kappa (and on Ant the information horizon H) chosen on
          development episodes by SIW's own development return in that world. Scored on a new test tape: SIW over
          whole library actions (HalfCheetah, as M3 found for label-free gaits) or horizon SIW (Ant, as A2), MAP,
          cost-sensitive MAP, the stakes blend, averaging, all with the fitted filter and estimated stakes; the same
          libraries with the exact filter and formula stakes (what the privileges were worth); and the oracle.
  learners the end-to-end learners trained earlier on seeds 110-119 (A5, A1, A2), scored again on S1's test tape. The
          belief network and the single library keep the EXACT belief, which makes the comparison conservative for us.
Outputs go to results/s1/<phase>/<robot>/. Every job writes its record last, atomically, so the runner can resume.

Usage:  python scripts/s1_no_privilege.py --robot cheetah --part train --seed 0 --variant v1 [--phase dev] [--smoke]
        python scripts/s1_no_privilege.py --robot cheetah --part rules --seed 0 --variant v1
        python scripts/s1_no_privilege.py --robot cheetah --part learners --seed 110 --phase confirm
        python scripts/s1_no_privilege.py --robot cheetah --part summary --variant v1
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml

from protorl.filters.switching_linear import SwitchingLinear, select_R
from protorl.utils import run_manifest
from protorl.utils.device import describe

PROTO = ROOT / "configs" / "s1" / "s1_protocol.yaml"
N_OBS = {"cheetah": 17, "ant": 27}
N_ACT = {"cheetah": 6, "ant": 8}


# ----------------------------------------------------------------------------------------------- protocol and paths
def load_proto(path: Path = PROTO, smoke: bool = False) -> dict:
    proto = yaml.safe_load(path.read_text())
    for robot in ("cheetah", "ant"):
        proto[robot]["base_proto"] = yaml.safe_load((ROOT / proto[robot]["base"]).read_text())
    if smoke:                                              # pipeline check only: tiny budgets and tapes
        for robot in ("cheetah", "ant"):
            P = proto[robot]
            P["steps"] = 6000
            P["tapes"] = {k: ({**v, "n": 2} if isinstance(v, dict) else v) for k, v in P["tapes"].items()}
            b = P["base_proto"]
            b["td3"] = {**b["td3"], "warmup": 2000, "batch": 32, "hidden": 32, "eval_every": 10**9}
            b["velocity_model"] = {"episodes": 2, "iterations": 20}
            b["cases_per_regime"] = 4
            if "horizons" in b:
                b["horizons"] = [1, 5]
                b["kappa_grid"] = [0.5, 4.0]
            else:
                b["kappa_grid"] = [0.5, 4.0]
            for c in (b, P):
                c["horizon_override"] = 60
        proto["tracker"]["variants"] = {k: {"first_fit": 2000} for k in proto["tracker"]["variants"]}
        proto["tracker"]["refit_every"] = {"cheetah": 2000, "ant": 2000}
        proto["fit"] = {**proto["fit"], "episodes": 2, "val_episodes": 1, "n_init": 1, "max_iter": 5, "select_R": [1, 2]}
    return proto


def out_dir(phase: str, robot: str, smoke: bool) -> Path:
    d = ROOT / "results" / ("s1_smoke" if smoke else "s1") / phase / robot
    for sub in ("models", "done", "episodes", "trackers"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def write_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def horizon_of(P: dict) -> int | None:
    return P.get("horizon_override")


def world_cfg(robot: str, P: dict, w: dict):
    b = P["base_proto"]
    H = horizon_of(P)
    if robot == "cheetah":
        from run_x3b_stakes_sweep import cfg_of
        cfg = cfg_of(b, w["sigma"], tuple(w["wrong_way"]))
    else:
        from run_a2_ant import world
        cfg = world(b, sigma=w["sigma"], wrong_way=tuple(w["wrong_way"]))
    return cfg.replace(horizon=H) if H else cfg


def make_tape(robot: str, cfg, n: int, seed: int):
    if robot == "cheetah":
        from protorl.benchmarks.cheetah_switch import make_cheetah_tape
        return make_cheetah_tape(cfg, n, seed=seed)
    from protorl.benchmarks.ant_dir import make_ant_tape
    return make_ant_tape(cfg, n, seed=seed)


def rollout(robot: str, cfg, tape, policy, oracle: bool = False, tracker=None):
    if robot == "cheetah":
        from protorl.benchmarks.cheetah_switch import cheetah_rollout
        return cheetah_rollout(cfg, tape, policy, oracle=oracle, tracker=tracker)
    from protorl.benchmarks.ant_dir import ant_rollout
    return ant_rollout(cfg, tape, policy, oracle=oracle, tracker=tracker)


# ----------------------------------------------------------------------------------------------- the online filter
class OnlineTracker:
    """The filter learned during training. Records (velocity, signal) from every parallel episode; at `first_fit`
    transitions fits the switching regression by EM, then refits every `every` transitions on the latest
    `window` episodes, warm-started from and aligned to the current fit. Sets the batch's tracker each time; before
    the first fit the tracker carries no information (zero gains), so the belief stays uniform."""

    def __init__(self, batch, R: int, p: int, first_fit: int, every: int, window: int, n_init: int, max_iter: int,
                 seed: int):
        self.batch, self.R, self.p, self.n = batch, R, p, batch.n
        self.first, self.every, self.window, self.n_init, self.max_iter, self.seed = first_fit, every, window, n_init, max_iter, seed
        self.cur_u = [[] for _ in range(self.n)]
        self.cur_y = [[] for _ in range(self.n)]
        self.episodes: list[tuple[np.ndarray, np.ndarray]] = []
        self.seen, self.next_fit, self.model, self.fits = 0, first_fit, None, []
        T = np.full((R, R), 0.01 / max(R - 1, 1))
        np.fill_diagonal(T, 0.99 if R > 1 else 1.0)
        blank = SwitchingLinear(W=np.zeros((R, p)), d=np.zeros(R), sigma=1.0, T=T, pi=np.full(R, 1.0 / R))
        batch.tracker = blank.as_tracker()

    def new_episodes(self) -> None:
        for i in range(self.n):
            if self.cur_y[i]:
                self.episodes.append((np.asarray(self.cur_u[i], float).reshape(-1, self.p), np.asarray(self.cur_y[i], float)))
            self.cur_u[i], self.cur_y[i] = [], []
        self.episodes = self.episodes[-self.window:]

    def record(self, v: np.ndarray, y: np.ndarray) -> None:
        v = np.asarray(v, float).reshape(self.n, self.p)
        for i in range(self.n):
            self.cur_u[i].append(v[i])
            self.cur_y[i].append(float(y[i]))
        self.seen += self.n
        if self.seen >= self.next_fit:
            self.fit()
            self.next_fit = self.seen + self.every

    def fit(self) -> None:
        t0 = time.time()
        seqs = self.episodes[-self.window:] + [(np.asarray(u, float).reshape(-1, self.p), np.asarray(y, float))
                                               for u, y in zip(self.cur_u, self.cur_y) if len(y) >= 20]
        H = max(len(y) for _, y in seqs)
        N = len(seqs)
        U, Y, M = np.zeros((N, H, self.p)), np.zeros((N, H)), np.zeros((N, H), bool)
        for i, (u, y) in enumerate(seqs):
            U[i, :len(y)], Y[i, :len(y)], M[i, :len(y)] = u, y, True
        val = np.arange(N) % 5 == 4 if N >= 5 else np.zeros(N, bool)
        tr = ~val if val.any() else np.ones(N, bool)
        kw = dict(U_val=U[val], Y_val=Y[val], M_val=M[val]) if val.any() else {}
        m = SwitchingLinear.fit_em(U[tr], Y[tr], self.R, M=M[tr], n_init=self.n_init, seed=self.seed + len(self.fits),
                                   max_iter=self.max_iter, init=self.model, **kw)
        if self.model is not None:
            m = m.aligned_to(self.model)
        self.model = m
        self.batch.tracker = m.as_tracker()
        self.fits.append({"transitions": self.seen, "sequences": N, "secs": round(time.time() - t0, 2),
                          "W": m.W.round(4).tolist(), "d": m.d.round(4).tolist(), "sigma": round(float(m.sigma), 4),
                          "stay": np.diag(m.T).round(5).tolist(), "val_loglik": float(m.val_loglik)})


def online_env(robot: str, cfg, n: int, tk: dict, seed: int):
    """TD3 callables (td3_vec's interface) for routed label-free training: observation plus the learned filter's
    belief over regimes 0..R-2 (agents/routed.py's layout); the direction switches as in the scored worlds."""
    if robot == "cheetah":
        from protorl.benchmarks.cheetah_switch import SIGNS, CheetahBatch
        batch, R, p = CheetahBatch(cfg, n), 2, 1
    else:
        from protorl.benchmarks.ant_dir import AntBatch
        batch, R, p = AntBatch(cfg, n), cfg.R, 2
    trk = OnlineTracker(batch, R, p, **tk, seed=seed)

    def reset(n_, rng):
        trk.new_episodes()
        batch.reset(rng.integers(0, 2**31 - 1, n), rng.integers(0, R, n))
        return {}

    def observe(s):
        return np.c_[batch.obs, batch.b[:, :R - 1]]

    def step(s, a, rng):
        eps = rng.normal(0, 1, n)
        if robot == "cheetah":
            z_before = batch.z.copy()
            r, v = batch.step(a, eps, rng.random(n), fixed=False)
            y = SIGNS[z_before] * v + cfg.sigma * eps
        else:
            r, v, y = batch.step(a, eps, rng.random(n), fixed=False, jump_u=rng.random(n))
        trk.record(v, y)
        return s, -r
    return (reset, observe, step), trk


# ----------------------------------------------------------------------------------------------- training
def task_train(robot: str, seed: int, variant: str, proto: dict, out: Path) -> dict:
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.routed import make_routed
    from protorl.agents.td3_vec import VecTD3Config, train_td3_vec
    torch.set_num_threads(1)
    P = proto[robot]
    b = P["base_proto"]
    cfg = world_cfg(robot, P, P["train_world"])
    steps = P["steps"]
    first = proto["tracker"]["variants"][variant]["first_fit"]
    td3 = VecTD3Config(**{**b["td3"], "total_steps": steps, "warmup": max(b["td3"]["warmup"], first),
                          "horizon": cfg.horizon,
                          "refresh_steps": tuple(int(steps * f) for f in (0.25, 0.5, 0.75))})
    tk = {"first_fit": first, "every": proto["tracker"]["refit_every"][robot], "window": proto["tracker"]["window_episodes"],
          "n_init": proto["tracker"]["n_init"], "max_iter": proto["tracker"]["max_iter"]}
    callables, trk = online_env(robot, cfg, td3.n_env, tk, seed)
    R = P["R"]
    make = lambda O: make_routed(O, N_OBS[robot], R, b["cases_per_regime"], seed, extract_medoids, tau=b["tau"],
                                 A=N_ACT[robot], latent=b["latent"], hidden=b["proj_hidden"])
    t0 = time.time()
    actor, info = train_td3_vec(*callables, make, N_ACT[robot], 1.0, td3, seed)
    for r, lib in enumerate(actor.libs):
        torch.save(lib, out / "models" / f"lib_{variant}_r{r}_s{seed}.pt")
    write_atomic(out / "trackers" / f"train_{variant}_s{seed}.json", trk.fits)
    row = {"robot": robot, "seed": seed, "variant": variant, "steps": steps, "secs": time.time() - t0,
           "updates": info["updates"], "n_fits": len(trk.fits), **describe()}
    write_atomic(out / "done" / f"train_{variant}_s{seed}.json", row)
    return row


def load_libs(out: Path, robot: str, variant: str, seed: int, R: int) -> list:
    import torch
    return [torch.load(out / "models" / f"lib_{variant}_r{r}_s{seed}.pt", weights_only=False) for r in range(R)]


def lib_actions(libs, o) -> np.ndarray:
    import torch
    with torch.no_grad():
        t = torch.as_tensor(o, dtype=torch.float32)
        return np.stack([lib(t).numpy() for lib in libs], axis=1)        # (N, R, A)


# ----------------------------------------------------------------------------------------------- the scoring filter
def explore(robot: str, cfg, libs, seed: int, n: int, fit: dict):
    """Velocities and signals (and, for reporting only, the true regimes) under random blends of the libraries held
    for `redraw` steps, with small action noise (E3's exploration)."""
    rng = np.random.default_rng(seed)
    tape = make_tape(robot, cfg, n, seed)
    R, p = len(libs), (1 if robot == "cheetah" else 2)
    if robot == "cheetah":
        from protorl.benchmarks.cheetah_switch import SIGNS, CheetahBatch
        batch = CheetahBatch(cfg, n)
    else:
        from protorl.benchmarks.ant_dir import AntBatch
        batch = AntBatch(cfg, n)
    batch.reset(tape.reset_seeds, tape.z[0])
    U, Y = np.zeros((n, cfg.horizon, p)), np.zeros((n, cfg.horizon))
    c = rng.dirichlet(np.ones(R), n)
    for t in range(cfg.horizon):
        if t % fit["redraw"] == 0:
            c = rng.dirichlet(np.ones(R), n)
        batch.z = tape.z[t].copy()
        a = np.einsum("nr,nra->na", c, lib_actions(libs, batch.obs))
        a = np.clip(a + rng.normal(0, fit["noise"], a.shape), -1, 1)
        if robot == "cheetah":
            _, v = batch.step(a, tape.eps[t], None, fixed=True)
            U[:, t, 0], Y[:, t] = v, SIGNS[tape.z[t]] * v + cfg.sigma * tape.eps[t]
        else:
            _, v, y = batch.step(a, tape.eps[t], None, fixed=True)
            U[:, t], Y[:, t] = v, y
    return U, Y, tape.z.T


def lib_rollout_signals(robot: str, cfg, libs, i: int, tape):
    """Library i acting alone: per-step rewards, velocities and signals, (N, H) and (N, H, p)."""
    N, p = tape.n, (1 if robot == "cheetah" else 2)
    if robot == "cheetah":
        from protorl.benchmarks.cheetah_switch import SIGNS, CheetahBatch
        batch = CheetahBatch(cfg, N)
    else:
        from protorl.benchmarks.ant_dir import AntBatch
        batch = AntBatch(cfg, N)
    batch.reset(tape.reset_seeds, tape.z[0])
    Rw, U, Y = np.zeros((N, cfg.horizon)), np.zeros((N, cfg.horizon, p)), np.zeros((N, cfg.horizon))
    for t in range(cfg.horizon):
        batch.z = tape.z[t].copy()
        a = np.clip(lib_actions(libs, batch.obs)[:, i], -1, 1)
        if robot == "cheetah":
            r, v = batch.step(a, tape.eps[t], None, fixed=True)
            U[:, t, 0], Y[:, t] = v, SIGNS[tape.z[t]] * v + cfg.sigma * tape.eps[t]
        else:
            r, v, y = batch.step(a, tape.eps[t], None, fixed=True)
            U[:, t], Y[:, t] = v, y
        Rw[:, t] = r
    return Rw, U, Y


def estimate_stakes(robot: str, cfg, libs, model: SwitchingLinear, tape, floor: float):
    """Reward rate of each library in each fitted regime, r[i, j], weighting each step by the smoothed posterior of
    regime j; the matching of libraries to regimes that maximises the matched rates; and the regret stakes
    k_i = (r_ii - max_{j != i} r_ji) / mean_i r_ii after matching. No label is used anywhere."""
    from scipy.optimize import linear_sum_assignment
    R = len(libs)
    rate = np.zeros((R, R))
    for i in range(R):
        Rw, U, Y = lib_rollout_signals(robot, cfg, libs, i, tape)
        g = model.smooth(U, Y)                                            # (N, H, R)
        rate[i] = (g * Rw[..., None]).sum((0, 1)) / g.sum((0, 1))
    rows, cols = linear_sum_assignment(-rate)                             # library rows[i] <-> fitted regime cols[i]
    perm = cols[np.argsort(rows)]                                         # regime of library i
    model_m = model.permuted(perm)
    r = rate[:, perm]                                                     # r[i, j]: library i in (matched) regime j
    right = np.diag(r)
    wrong = np.array([max(r[j, i] for j in range(R) if j != i) for i in range(R)])
    # in units of the right gait's reward rate (the formula's 1 + w_i is the regret at unit speed); the second term
    # keeps the scale sane for libraries that barely move (smoke runs, failed training)
    scale = max(float(np.mean(right)), 0.05 * float(np.max(right - wrong)), 1e-6)
    k = np.maximum((right - wrong) / scale, floor)
    return model_m, k, r, perm


def true_matching(robot: str, cfg, libs, tape) -> np.ndarray:
    """PRIVILEGED, for the oracle and the privileged reference rules only: the library that earns most in each TRUE
    regime (label-free libraries come out in any order). lib_of_true[j] is the library for true regime j."""
    from scipy.optimize import linear_sum_assignment
    R = len(libs)
    rate = np.zeros((R, R))
    for i in range(R):
        Rw, _, _ = lib_rollout_signals(robot, cfg, libs, i, tape)
        z = tape.z.T                                                      # (N, H)
        rate[i] = [Rw[z == j].mean() if (z == j).any() else 0.0 for j in range(R)]   # unseen regime: indifferent
    rows, cols = linear_sum_assignment(-rate)                             # library rows[t] <-> true regime cols[t]
    return rows[np.argsort(cols)]


def reorder_weights(vm, lib_of_true: np.ndarray):
    """A horizon velocity model fitted on blend weights in library order, taking weights in true-regime order."""
    def model(o, c):
        c_lib = np.zeros_like(c)
        c_lib[:, lib_of_true] = c
        return vm(o, c_lib)
    return model


def info_env_cheetah(model: SwitchingLinear):
    """The fitted signal model in the form SIW's one-step information term takes (as E3's fitted model)."""
    from protorl.benchmarks.cheetah_switch import V_MAX
    from protorl.envs import SwitchingLQ
    return SwitchingLQ(name="fitted", g=tuple(model.W[:, 0]), d=tuple(model.d), sigma=float(model.sigma),
                       T=tuple(map(tuple, model.T)), a_max=V_MAX)


def ant_siw_fitted(libs, vmodel_h, model: SwitchingLinear, kappa: float, H: int, k, n_grid: int):
    """Horizon SIW (A2) with the fitted signal model: means w_i . v_bar(c) + d_i, noise sigma_hat / sqrt(H)."""
    from protorl.actors.rules import siw_vector
    W, d = model.W, model.d

    def pol(o, b):
        mu = lib_actions(libs, o)
        N, R = len(o), len(libs)

        def means(cs, acts):
            C = cs.shape[1]
            v = vmodel_h(np.repeat(o, C, axis=0), cs.reshape(N * C, R)).reshape(N, C, 2)
            return v @ W.T + d
        return siw_vector(mu, b, k, means, float(model.sigma) / np.sqrt(H), kappa, n_grid=n_grid, from_weights=True)
    return pol


def fixed_rules(libs, k) -> dict:
    k = np.asarray(k, dtype=float)

    def pick(o, idx):
        return lib_actions(libs, o)[np.arange(len(o)), idx]

    def blend(o, w):
        return np.einsum("nr,nra->na", w / w.sum(1, keepdims=True), lib_actions(libs, o))
    return {"map": lambda o, b: pick(o, np.argmax(b, 1)),
            "map_stakes": lambda o, b: pick(o, np.argmax(b * k, 1)),
            "avg": lambda o, b: blend(o, b),
            "stakes_blend": lambda o, b: blend(o, b * k)}


# ----------------------------------------------------------------------------------------------- rules
def task_rules(robot: str, seed: int, variant: str, proto: dict, out: Path, phase: str) -> list[dict]:
    import torch
    torch.set_num_threads(1)
    P, fit = proto[robot], proto["fit"]
    b = P["base_proto"]
    R = P["R"]
    libs = load_libs(out, robot, variant, seed, R)
    tp = P["tapes"]
    base_cfg = world_cfg(robot, P, P["train_world"])
    test = make_tape(robot, base_cfg, tp["test"]["n"], tp["test"]["seed"])
    dev = make_tape(robot, base_cfg, tp["dev"]["n"], tp["dev"]["seed"] + seed)
    stakes_tape = make_tape(robot, base_cfg, tp["stakes"]["n"], tp["stakes"]["seed"] + seed)
    lib_of_true = true_matching(robot, base_cfg, libs, stakes_tape)      # privileged: oracle and reference rules only
    libs_true = [libs[i] for i in lib_of_true]
    oracle_pol = lambda o, bb, z: lib_actions(libs_true, o)[np.arange(len(o)), z]
    if robot == "cheetah":
        from run_x3_cheetah import fit_velocity_model, siw_policy
        from run_x3b_stakes_sweep import regret_stakes
        vmodel, r2 = fit_velocity_model(world_cfg(robot, P, {"sigma": 1.0, "wrong_way": [1, 1]}), libs, seed, b)
        r2 = {"1": r2}
    else:
        from run_a2_ant import fit_horizon_velocity_model, regret_stakes as ant_regret_stakes
        vms = {H: fit_horizon_velocity_model(base_cfg, libs, seed, b, H) for H in b["horizons"]}
        r2 = {str(H): m[1] for H, m in vms.items()}
    rows, meta = [], {"seed": seed, "variant": variant, "velocity_r2": r2, "worlds": {}}
    for wname, w in P["worlds"].items():
        cfg = world_cfg(robot, P, w)
        n_fit, n_val = fit["episodes"], fit["val_episodes"]
        U, Y, Z = explore(robot, cfg, libs, tp["explore_seed"] + seed, n_fit + n_val, fit)
        model = SwitchingLinear.fit_em(U[:n_fit], Y[:n_fit], R, n_init=fit["n_init"], seed=seed, max_iter=fit["max_iter"],
                                       U_val=U[n_fit:], Y_val=Y[n_fit:])
        sel = select_R(U[:n_fit], Y[:n_fit], Rs=fit["select_R"], U_val=U[n_fit:], Y_val=Y[n_fit:], n_init=max(1, fit["n_init"] // 2),
                       seed=seed, max_iter=fit["max_iter"])
        model, k_hat, rate, perm = estimate_stakes(robot, cfg, libs, model, stakes_tape, proto["stakes"]["floor"])
        tracker = model.as_tracker()
        acc = float((model.smooth(U[n_fit:], Y[n_fit:]).argmax(-1) == Z[n_fit:]).mean())   # reporting only
        if robot == "cheetah":
            k_true = np.asarray(regret_stakes(w["wrong_way"]), dtype=float)
            ienv = info_env_cheetah(model)
            grid = b["kappa_grid"]
            dev_ret = [rollout(robot, cfg, dev, siw_policy(libs, vmodel, cfg, kap, k=k_hat, info_env=ienv, blend=False),
                               tracker=tracker).mean() for kap in grid]
            kappa = float(grid[int(np.argmax(dev_ret))])                  # ties -> the smaller kappa (first)
            H_sel = 1
            sym = world_cfg(robot, P, {"sigma": w["sigma"], "wrong_way": [1.0, 1.0]})   # the privileged protocol (M3)
            o_dev = rollout(robot, sym, dev, oracle_pol, oracle=True).mean()
            gaps = [(o_dev - rollout(robot, sym, dev, siw_policy(libs_true, vmodel, sym, kap, blend=False)).mean()) / abs(o_dev)
                    for kap in grid]
            kappa_priv = float(grid[int(np.argmin(gaps))])
            pols = {"siw": (siw_policy(libs, vmodel, cfg, kappa, k=k_hat, info_env=ienv, blend=False), tracker),
                    "siw_blend": (siw_policy(libs, vmodel, cfg, kappa, k=k_hat, info_env=ienv, blend=True), tracker),
                    "siw_privileged": (siw_policy(libs_true, vmodel, cfg, kappa_priv, k=k_true, blend=False), None)}
        else:
            k_true = ant_regret_stakes(cfg)
            sel_dev = {}
            for H, (vm, _) in vms.items():
                rets = [rollout(robot, cfg, dev, ant_siw_fitted(libs, vm, model, kap, H, k_hat, b["siw_grid"]),
                                tracker=tracker).mean() for kap in b["kappa_grid"]]
                sel_dev[H] = (float(b["kappa_grid"][int(np.argmax(rets))]), float(np.max(rets)))
            H_sel = max(sel_dev, key=lambda h: (sel_dev[h][1], -h))            # ties -> the shorter horizon
            kappa = sel_dev[H_sel][0]
            from run_a2_ant import siw_policy_horizon
            sym = world_cfg(robot, P, {"sigma": w["sigma"], "wrong_way": [1.0] * R})
            o_dev = rollout(robot, sym, dev, oracle_pol, oracle=True).mean()
            priv = {}
            for H, (vm, _) in vms.items():
                vm_t = reorder_weights(vm, lib_of_true)
                gaps = [(o_dev - rollout(robot, sym, dev, siw_policy_horizon(libs_true, vm_t, sym, kap, H, n_grid=b["siw_grid"])).mean())
                        / abs(o_dev) for kap in b["kappa_grid"]]
                priv[H] = (float(b["kappa_grid"][int(np.argmin(gaps))]), float(np.min(gaps)))
            H_priv = min(priv, key=lambda h: (priv[h][1], h))
            kappa_priv = priv[H_priv][0]
            pols = {"siw": (ant_siw_fitted(libs, vms[H_sel][0], model, kappa, H_sel, k_hat, b["siw_grid"]), tracker),
                    "siw_one_step": (ant_siw_fitted(libs, vms[1][0], model, sel_dev[1][0], 1, k_hat, b["siw_grid"]), tracker),
                    "siw_privileged": (siw_policy_horizon(libs_true, reorder_weights(vms[H_priv][0], lib_of_true), cfg,
                                                          kappa_priv, H_priv, n_grid=b["siw_grid"]), None)}
        for name, pol in fixed_rules(libs, k_hat).items():
            pols[name] = (pol, tracker)
        pols["map_stakes_privileged"] = (fixed_rules(libs_true, k_true)["map_stakes"], None)
        for agent, (pol, trk) in pols.items():
            ret = rollout(robot, cfg, test, pol, tracker=trk)
            np.save(out / "episodes" / f"{variant}_s{seed}_{wname}_{agent}.npy", ret)
            rows.append({"seed": seed, "variant": variant, "world": wname, "agent": agent, "return": float(ret.mean())})
        ret = rollout(robot, cfg, test, oracle_pol, oracle=True)
        np.save(out / "episodes" / f"{variant}_s{seed}_{wname}_oracle.npy", ret)
        rows.append({"seed": seed, "variant": variant, "world": wname, "agent": "oracle", "return": float(ret.mean())})
        meta["worlds"][wname] = {
            "kappa": kappa, "H": H_sel, "kappa_privileged": kappa_priv, "stakes_estimated": k_hat.round(3).tolist(),
            "stakes_formula": np.asarray(k_true).round(3).tolist(), "reward_rates": rate.round(3).tolist(),
            "library_to_regime": perm.tolist(), "library_of_true_regime_privileged": lib_of_true.tolist(),
            "fit_W": model.W.round(3).tolist(), "fit_d": model.d.round(3).tolist(),
            "fit_sigma": round(float(model.sigma), 3), "fit_stay": np.diag(model.T).round(4).tolist(),
            "regime_accuracy_heldout": acc, "select_R": {str(r): v["val_loglik"] for r, v in sel.items()}}
    write_atomic(out / "trackers" / f"rules_{variant}_s{seed}.json", meta)
    write_atomic(out / "done" / f"rules_{variant}_s{seed}.json", rows)
    return rows


# ----------------------------------------------------------------------------------------------- earlier learners
def task_learners(robot: str, seed: int, proto: dict, out: Path) -> list[dict]:
    """The earlier end-to-end learners of seed `seed`, scored on S1's test tape in the worlds they were trained in.
    Belief learners get the exact belief (as when they were trained); recurrent ones keep their own memory."""
    import torch
    torch.set_num_threads(1)
    P = proto[robot]
    tp = P["tapes"]
    test = make_tape(robot, world_cfg(robot, P, P["train_world"]), tp["test"]["n"], tp["test"]["seed"])
    rows = []
    for agent, spec in P["learners"].items():
        for wname in spec["worlds"]:
            path = ROOT / spec["path"].format(seed=seed, world=wname)
            if not path.exists():
                rows.append({"seed": seed, "world": wname, "agent": agent, "return": None, "missing": str(path)})
                continue
            actor = torch.load(path, weights_only=False)
            cfg = world_cfg(robot, P, P["worlds"][wname])
            if spec["kind"] == "recurrent":
                from run_baselines_cheetah import recurrent_rollout
                ret = recurrent_rollout(cfg, test, actor)
            else:
                width = 1 if robot == "cheetah" else cfg.R

                def pol(o, bb, actor=actor, width=width):
                    with torch.no_grad():
                        return actor(torch.as_tensor(np.c_[o, bb[:, :width]], dtype=torch.float32)).numpy()
                ret = rollout(robot, cfg, test, pol)
            np.save(out / "episodes" / f"learner_s{seed}_{wname}_{agent}.npy", ret)
            rows.append({"seed": seed, "world": wname, "agent": agent, "return": float(ret.mean())})
    write_atomic(out / "done" / f"learners_s{seed}.json", rows)
    return rows


# ----------------------------------------------------------------------------------------------- summary
def summarize(robot: str, variant: str, out: Path, phase: str) -> None:
    """Descriptive table and paired differences (95% t-intervals over seeds); the confirmation's frozen checks are
    added with its pre-registration."""
    from scipy import stats
    rows = [r for p in sorted(out.glob(f"done/rules_{variant}_s*.json")) for r in json.loads(p.read_text())]
    rows += [r for p in sorted(out.glob("done/learners_s*.json")) for r in json.loads(p.read_text()) if r.get("return") is not None]
    if not rows:
        print("nothing to summarise")
        return
    df = pd.DataFrame(rows)
    df.to_csv(out / f"returns_{variant}.csv", index=False)
    lines = [f"# S1 {phase}, {robot}, tracker variant {variant}: robots with no privileged information", ""]
    for w, g in df.groupby("world"):
        pv = g.pivot_table(index="seed", columns="agent", values="return")
        lines += [f"## {w}", "", "```", pv.round(0).to_string(), "", "mean", pv.mean().round(0).to_string(), "```", ""]
        if "siw" in pv and len(pv) >= 2:
            for other in [c for c in pv.columns if c != "siw"]:
                x = (pv["siw"] - pv[other]).dropna()
                if len(x) >= 2:
                    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
                    lines.append(f"- SIW minus {other}: {x.mean():+.0f} [{x.mean() - h:+.0f}, {x.mean() + h:+.0f}] (n = {len(x)})")
            lines.append("")
    trk = [json.loads(p.read_text()) for p in sorted(out.glob(f"trackers/rules_{variant}_s*.json"))]
    for t in trk:
        for w, m in t["worlds"].items():
            lines.append(f"- seed {t['seed']} {w}: stakes estimated {m['stakes_estimated']} (formula {m['stakes_formula']}), "
                         f"kappa {m['kappa']}, H {m['H']}, fitted sigma {m['fit_sigma']}, stay {m['fit_stay']}, "
                         f"held-out regime accuracy {m['regime_accuracy_heldout']:.3f}, held-out loglik by R {m['select_R']}")
    (out / f"SUMMARY_{variant}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=("cheetah", "ant"), required=True)
    ap.add_argument("--part", choices=("train", "rules", "learners", "summary"), required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--variant", default="v1")
    ap.add_argument("--phase", default="dev", choices=("dev", "confirm"))
    ap.add_argument("--protocol", type=Path, default=PROTO)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    proto = load_proto(args.protocol, args.smoke)
    out = out_dir(args.phase, args.robot, args.smoke)
    if not (out / "manifest.json").exists():
        write_atomic(out / "manifest.json", run_manifest(protocol=str(args.protocol.relative_to(ROOT)), phase=args.phase,
                                                         code_version=ROOT.name, smoke=args.smoke, **describe()))
    t0 = time.time()
    if args.part == "train":
        r = task_train(args.robot, args.seed, args.variant, proto, out)
    elif args.part == "rules":
        r = task_rules(args.robot, args.seed, args.variant, proto, out, args.phase)
    elif args.part == "learners":
        r = task_learners(args.robot, args.seed, proto, out)
    else:
        summarize(args.robot, args.variant, out, args.phase)
        return
    print(json.dumps(r, default=float)[:2000])
    print(f"[{time.time() - t0:.0f}s] {args.robot} {args.part} seed {args.seed} done", flush=True)


if __name__ == "__main__":
    main()
