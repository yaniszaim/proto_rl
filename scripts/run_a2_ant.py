#!/usr/bin/env python
"""A2: Ant with a hidden, switching goal direction (R = 4 by default) -- per-direction case libraries combined by SIW
on a second robot, with more than two regimes. Protocol: the YAML given by --protocol (development draft:
configs/a2_ant_protocol.yaml); decision log entries for A2.

  libraries   one library of K real cases per direction (similarity in a learned projection; X3's design), trained
              with TD3 and the direction known; gate: within the tolerance of a direction-known network (X3's gate)
  rules       under the hidden direction, through the exact belief (benchmarks/ant_dir.py):
                siw         actors.rules.siw_vector: simplex grid of blends, regret stakes k_i = 1 + wrong_way_i, and the
                            information of the next direction signal, whose means come from a learned next-velocity
                            model (horizontal velocity from observation and torques); kappa on development episodes
                map, map_stakes (argmax b_i k_i), avg, stakes (kappa = 0); oracle (true direction); none
Scored on a shared tape: undiscounted return per 1000-step episode, and the gap to the oracle.

Usage:  python scripts/run_a2_ant.py [--protocol configs/a2_ant_protocol.yaml] [--parts all|libraries|rules]
                                     [--workers 4] [--smoke] [--out results/a2_dev]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml

from protorl.benchmarks.ant_dir import ACT_DIM, OBS_DIM, AntBatch, AntDir, ant_rollout, make_ant_tape
from protorl.utils import run_manifest, save_json

A = ACT_DIM


def world(proto: dict, **changes) -> AntDir:
    w = dict(proto["world"])
    w["wrong_way"] = tuple(w.get("wrong_way", [1.0] * w["R"]))
    return AntDir(**{**w, **changes})


def env_callables(cfg: AntDir, n: int, mode: str):
    """mode: 'regime<r>' (direction known and fixed), 'belief' (obs + belief), 'raw' (obs + the previous step's
    velocity and signal, for agents with their own memory)."""
    batch = AntBatch(cfg, n)

    def reset(n_, rng):
        z0 = np.full(n, int(mode[6:])) if mode.startswith("regime") else rng.integers(0, cfg.R, n)
        batch.reset(rng.integers(0, 2**31 - 1, n), z0)
        return {"last": np.zeros((n, 3))}

    def observe(s):
        if mode.startswith("regime"):
            return batch.obs.copy()
        if mode == "belief":
            return np.c_[batch.obs, batch.b]
        return np.c_[batch.obs, s["last"]]

    def step(s, a, rng):
        fixed = mode.startswith("regime")
        r, v, y = batch.step(a, rng.normal(0, 1, n), rng.random(n), fixed=fixed, jump_u=rng.random(n))
        return {"last": np.c_[v, y]}, -r
    return reset, observe, step


def as_policy(actor):
    import torch

    def pol(o, b):
        with torch.no_grad():
            return actor(torch.as_tensor(o, dtype=torch.float32)).numpy()
    return pol


def task_library(regime: int, seed: int, proto: dict, out: str) -> dict:
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy, VecTD3Config, train_td3_vec
    torch.set_num_threads(1)
    cfg = world(proto)
    td3 = VecTD3Config(**{**proto["td3"], "refresh_steps": tuple(proto["td3"]["refresh_steps"])})
    K = proto["cases_per_regime"]

    def make_cases(O):
        m, s = O.mean(0), O.std(0) + 1e-6
        return ProjectedCasePolicy(O[extract_medoids((O - m) / s, K, seed=seed)], 1.0, tau=proto["tau"], mean=m, std=s,
                                   A=A, latent=proto["latent"], hidden=proto["proj_hidden"])

    def make_mlp(O):
        return MLPPolicy(OBS_DIM, A, 1.0, mean=O.mean(0), std=O.std(0) + 1e-6)

    tape = make_ant_tape(cfg, proto["eval"]["gate_n"], seed=proto["eval"]["gate_seed"] + regime, regime=regime)
    row = {"regime": regime, "seed": seed}
    kinds = [("cases", make_cases, td3)] + ([("mlp", make_mlp, replace(td3, refresh_steps=()))] if proto.get("gate", True) else [])
    for kind, make, c in kinds:
        actor, info = train_td3_vec(*env_callables(cfg, td3.n_env, f"regime{regime}"), make, A, 1.0, c, seed)
        pol = as_policy(actor)
        row[f"{kind}_return"] = float(ant_rollout(cfg, tape, lambda o, b, z: pol(o, b), oracle=True).mean())
        row[f"{kind}_secs"] = info["secs"]
        torch.save(actor, Path(out) / "models" / f"{kind}_r{regime}_s{seed}.pt")
    (Path(out) / "done" / f"lib_r{regime}_s{seed}.json").write_text(json.dumps(row))
    return row


def load_libraries(proto: dict, seed: int, out: str):
    import torch
    return [torch.load(Path(out) / "models" / f"cases_r{r}_s{seed}.pt", weights_only=False) for r in range(proto["world"]["R"])]


def library_actions(libs, o) -> np.ndarray:
    """Every library's recommendation, (N, R, A)."""
    import torch
    with torch.no_grad():
        t = torch.as_tensor(o, dtype=torch.float32)
        return np.stack([lib(t).numpy() for lib in libs], axis=1)


def fit_velocity_model(cfg: AntDir, libs, seed: int, proto: dict):
    """Next horizontal velocity from (observation, torques), fitted on rollouts of random blends of the R gaits
    (weights drawn on the simplex, redrawn every 50 steps). Returns (model, held-out R^2 per coordinate)."""
    import torch
    from torch import nn
    rng = np.random.default_rng(seed + 7)
    n = proto["velocity_model"]["episodes"]
    batch = AntBatch(cfg, n)
    batch.reset(rng.integers(0, 2**31 - 1, n), np.zeros(n, dtype=int))
    X, Y = [], []
    c = rng.dirichlet(np.ones(cfg.R), n)
    for t in range(cfg.horizon):
        if t % 50 == 0:
            c = rng.dirichlet(np.ones(cfg.R), n)
        mu = library_actions(libs, batch.obs)
        a = np.clip(np.einsum("nr,nra->na", c, mu) + rng.normal(0, 0.1, (n, A)), -1, 1)
        obs = batch.obs.copy()
        _, v, _ = batch.step(a, rng.normal(0, 1, n), None, fixed=True)
        X.append(np.c_[obs, a]); Y.append(v)
    X, Y = np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)
    m, s = X.mean(0), X.std(0) + 1e-6
    idx = rng.permutation(len(X))
    tr, te = idx[: int(0.9 * len(X))], idx[int(0.9 * len(X)):]
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, Yt = torch.as_tensor((X - m) / s), torch.as_tensor(Y)
    for it in range(proto["velocity_model"]["iterations"]):
        bi = torch.as_tensor(rng.choice(tr, 512))
        loss = ((net(Xt[bi]) - Yt[bi]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(Xt[te]).numpy()
    r2 = 1 - ((pred - Y[te]) ** 2).mean(0) / Y[te].var(0)

    def model(o, a):
        with torch.no_grad():
            return net(torch.as_tensor((np.c_[o, a] - m) / s, dtype=torch.float32)).numpy()
    return model, [float(x) for x in r2]


def fit_horizon_velocity_model(cfg: AntDir, libs, seed: int, proto: dict, H: int):
    """Mean horizontal velocity over the next H steps while the blend weights c are held, from (observation, c).
    Fitted on rollouts of random blends held for 50 steps (from rest at the start of each episode, and wherever a blend
    leaves the ant standing). Returns (model(o, c) -> (N, 2), held-out R^2 per coordinate)."""
    import torch
    from torch import nn
    rng = np.random.default_rng(seed + 11 + H)
    n, seg = proto["velocity_model"]["episodes"], 50
    batch = AntBatch(cfg, n)
    batch.reset(rng.integers(0, 2**31 - 1, n), np.zeros(n, dtype=int))
    O, C, V = np.zeros((n, cfg.horizon, OBS_DIM)), np.zeros((n, cfg.horizon, cfg.R)), np.zeros((n, cfg.horizon, 2))
    c = rng.dirichlet(np.ones(cfg.R), n)
    for t in range(cfg.horizon):
        if t % seg == 0:
            c = rng.dirichlet(np.ones(cfg.R), n)
        O[:, t], C[:, t] = batch.obs, c
        mu = library_actions(libs, batch.obs)
        a = np.clip(np.einsum("nr,nra->na", c, mu) + rng.normal(0, 0.1, (n, A)), -1, 1)
        _, v, _ = batch.step(a, rng.normal(0, 1, n), None, fixed=True)
        V[:, t] = v
    X, Y = [], []
    for t in range(cfg.horizon - H + 1):
        if t % seg + H <= seg:                                   # the blend is held over [t, t + H)
            X.append(np.c_[O[:, t], C[:, t]])
            Y.append(V[:, t:t + H].mean(1))
    X, Y = np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)
    m, s = X.mean(0), X.std(0) + 1e-6
    idx = rng.permutation(len(X))
    tr, te = idx[: int(0.9 * len(X))], idx[int(0.9 * len(X)):]
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, Yt = torch.as_tensor((X - m) / s), torch.as_tensor(Y)
    for it in range(proto["velocity_model"]["iterations"]):
        bi = torch.as_tensor(rng.choice(tr, 512))
        loss = ((net(Xt[bi]) - Yt[bi]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(Xt[te]).numpy()
    r2 = 1 - ((pred - Y[te]) ** 2).mean(0) / Y[te].var(0)

    def model(o, c):
        with torch.no_grad():
            return net(torch.as_tensor((np.c_[o, c] - m) / s, dtype=torch.float32)).numpy()
    return model, [float(x) for x in r2]


def siw_policy_horizon(libs, vmodel_h, cfg: AntDir, kappa: float, H: int, k=None, n_grid: int = 6):
    """SIW whose information term is that of the signal accumulated over H steps of the held blend: means u_i . v_bar(c),
    noise sigma / sqrt(H). H = 1 with a one-step model is the usual one-step term."""
    from protorl.actors.rules import siw_vector
    k = regret_stakes(cfg) if k is None else np.asarray(k, dtype=float)

    def pol(o, b):
        mu = library_actions(libs, o)
        N = len(o)

        def means(cs, acts):                                      # (N, C, R) weights -> (N, C, R) signal means
            C = cs.shape[1]
            v = vmodel_h(np.repeat(o, C, axis=0), cs.reshape(N * C, cfg.R)).reshape(N, C, 2)
            return v @ cfg.dirs.T
        return siw_vector(mu, b, k, means, cfg.sigma / np.sqrt(H), kappa, n_grid=n_grid, from_weights=True)
    return pol


def regret_stakes(cfg: AntDir) -> np.ndarray:
    """Regret of following the opposite gait at unit speed: 1 + wrong_way_i (X3b's stakes)."""
    return 1.0 + np.asarray(cfg.wrong_way, dtype=float)


def siw_policy(libs, vmodel, cfg: AntDir, kappa: float, k=None, n_grid: int = 6):
    from protorl.actors.rules import siw_vector
    k = regret_stakes(cfg) if k is None else np.asarray(k, dtype=float)

    def pol(o, b):
        mu = library_actions(libs, o)
        N = len(o)

        def means(acts):                                                  # (N, C, A) -> (N, C, R)
            C = acts.shape[1]
            v = vmodel(np.repeat(o, C, axis=0), acts.reshape(N * C, A)).reshape(N, C, 2)
            return v @ cfg.dirs.T
        return siw_vector(mu, b, k, means, cfg.sigma, kappa, n_grid=n_grid)
    return pol


def fixed_rules(libs, cfg: AntDir) -> dict:
    k = regret_stakes(cfg)

    def pick(o, idx):
        mu = library_actions(libs, o)
        return mu[np.arange(len(o)), idx]

    def stakes(o, b):
        bk = b * k
        return np.einsum("nr,nra->na", bk / bk.sum(1, keepdims=True), library_actions(libs, o))
    return {"map": lambda o, b: pick(o, np.argmax(b, 1)),
            "map_stakes": lambda o, b: pick(o, np.argmax(b * k, 1)),
            "avg": lambda o, b: np.einsum("nr,nra->na", b, library_actions(libs, o)),
            "stakes": stakes,
            "none": lambda o, b: np.zeros((len(o), A))}


def task_rules(seed: int, proto: dict, out: str) -> list[dict]:
    import torch
    torch.set_num_threads(1)
    cfg = world(proto)
    libs = load_libraries(proto, seed, out)
    vmodel, r2 = fit_velocity_model(cfg, libs, seed, proto)
    oracle_pol = lambda o, b, z: library_actions(libs, o)[np.arange(len(o)), z]
    dev = make_ant_tape(cfg, proto["eval"]["dev_n"], seed=proto["eval"]["dev_seed"] + seed)
    o_dev = ant_rollout(cfg, dev, oracle_pol, oracle=True).mean()
    kd = []
    for kap in proto["kappa_grid"]:                                         # ties -> the smaller kappa (first)
        r = ant_rollout(cfg, dev, siw_policy(libs, vmodel, cfg, kap, n_grid=proto["siw_grid"])).mean()
        kd.append({"kappa": kap, "gap": float((o_dev - r) / abs(o_dev))})
    kappa = float(proto["kappa_grid"][int(np.argmin([r["gap"] for r in kd]))])
    tape = make_ant_tape(cfg, proto["eval"]["n"], seed=proto["eval"]["seed"])
    pols = {"siw": siw_policy(libs, vmodel, cfg, kappa, n_grid=proto["siw_grid"]), **fixed_rules(libs, cfg)}
    rets = {name: ant_rollout(cfg, tape, p) for name, p in pols.items()}
    rets["oracle"] = ant_rollout(cfg, tape, oracle_pol, oracle=True)
    for name, r in rets.items():
        np.save(Path(out) / "episodes" / f"s{seed}_{name}.npy", r)
    rows = [{"seed": seed, "agent": n_, "return": float(r.mean())} for n_, r in rets.items()]
    rows.append({"seed": seed, "agent": "_meta", "return": np.nan, "velocity_r2": r2, "kappa": kappa, "kappa_dev": kd})
    (Path(out) / "done" / f"rules_s{seed}.json").write_text(json.dumps(rows))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "a2_ant_protocol.yaml"))
    ap.add_argument("--parts", default="all", choices=["all", "libraries", "rules"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "a2_dev"))
    args = ap.parse_args()
    proto = yaml.safe_load(open(args.protocol))
    if args.smoke:
        proto["td3"].update(total_steps=12_000, warmup=4_000, refresh_steps=[8_000], eval_every=10**9)
        proto["velocity_model"].update(episodes=2, iterations=50)
        proto["eval"].update(n=2, gate_n=2, dev_n=2)
        proto["kappa_grid"] = proto["kappa_grid"][:2]
        proto["seeds"] = proto["seeds"][:1]
    out = Path(args.out)
    for sub in ("models", "episodes", "done"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    R = proto["world"]["R"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.parts in ("all", "libraries"):
            todo = [(r, s) for s in proto["seeds"] for r in range(R) if not (out / "done" / f"lib_r{r}_s{s}.json").exists()]
            futs = {pool.submit(task_library, r, s, proto, str(out)): (r, s) for r, s in todo}
            for f in as_completed(futs):
                row = f.result()
                print(f"[{time.time() - t0:6.0f}s] library r{row['regime']} s{row['seed']}: cases {row['cases_return']:.0f}"
                      + (f", network {row['mlp_return']:.0f}" if "mlp_return" in row else ""), flush=True)
        if args.parts in ("all", "rules"):
            todo = [s for s in proto["seeds"] if not (out / "done" / f"rules_s{s}.json").exists()]
            futs = {pool.submit(task_rules, s, proto, str(out)): s for s in todo}
            for f in as_completed(futs):
                print(f"[{time.time() - t0:6.0f}s] rules s{futs[f]} done", flush=True)
    libs = pd.DataFrame([json.loads(p.read_text()) for p in sorted((out / "done").glob("lib_*.json"))])
    rules = [r for p in sorted((out / "done").glob("rules_*.json")) for r in json.loads(p.read_text())]
    lines = [f"# A2 ({proto['world'].get('name', 'Ant-Dir')}): per-direction libraries + rules", ""]
    if len(libs):
        lines += ["Libraries (direction known; returns on the gate tape)", "", "```", libs.round(0).to_string(index=False), "```", ""]
    if rules:
        df = pd.DataFrame([r for r in rules if r["agent"] != "_meta"])
        piv = df.pivot_table(index="seed", columns="agent", values="return")
        meta = [r for r in rules if r["agent"] == "_meta"]
        lines += ["Rules under the hidden direction (test tape)", "", "```", piv.round(0).to_string(), "```", "",
                  f"Velocity model R^2 (vx, vy): {[m['velocity_r2'] for m in meta]}; kappa: {[m['kappa'] for m in meta]}"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="A2 (Ant)", protocol=args.protocol, smoke=args.smoke, wall_seconds=time.time() - t0),
              out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
