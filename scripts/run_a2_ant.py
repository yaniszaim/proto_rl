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


# ------------------------------------------------------------------ A2 confirmation (configs/a2/ant_protocol.yaml)
def task_rules_confirm(seed: int, proto: dict, out: str) -> list[dict]:
    """Horizon SIW with (H, kappa) chosen jointly on development episodes (ties -> the shorter horizon), one-step SIW,
    the fixed rules and the oracle, in every world of proto['worlds'], on the test tape."""
    import torch
    torch.set_num_threads(1)
    base = world(proto)
    libs = load_libraries(proto, seed, out)
    oracle_pol = lambda o, b, z: library_actions(libs, o)[np.arange(len(o)), z]
    models = {H: fit_horizon_velocity_model(base, libs, seed, proto, H) for H in proto["horizons"]}
    rows = []
    for wname, w in proto["worlds"].items():
        cfg = world(proto, sigma=w["sigma"], wrong_way=tuple(w["wrong_way"]))
        sym = world(proto, sigma=w["sigma"], wrong_way=(1.0,) * base.R)
        dev = make_ant_tape(cfg, proto["eval"]["dev_n"], seed=proto["eval"]["dev_seed"] + seed)
        tape = make_ant_tape(cfg, proto["eval"]["n"], seed=proto["eval"]["seed"])
        o_dev = ant_rollout(sym, dev, oracle_pol, oracle=True).mean()
        sel = {}
        for H, (vm, _) in models.items():
            gaps = [(o_dev - ant_rollout(sym, dev, siw_policy_horizon(libs, vm, sym, kap, H, n_grid=proto["siw_grid"])).mean())
                    / abs(o_dev) for kap in proto["kappa_grid"]]
            sel[H] = (float(proto["kappa_grid"][int(np.argmin(gaps))]), float(np.min(gaps)))
        h_auto = min(sel, key=lambda h: (sel[h][1], h))
        pols = {"siw": (siw_policy_horizon(libs, models[h_auto][0], cfg, sel[h_auto][0], h_auto, n_grid=proto["siw_grid"]),
                        h_auto, sel[h_auto][0]),
                "siw_one_step": (siw_policy_horizon(libs, models[1][0], cfg, sel[1][0], 1, n_grid=proto["siw_grid"]), 1, sel[1][0])}
        pols.update({k: (v, None, None) for k, v in fixed_rules(libs, cfg).items() if k != "none"})
        for agent, (pol, H, kap) in pols.items():
            ret = ant_rollout(cfg, tape, pol)
            np.save(Path(out) / "episodes" / f"confirm_s{seed}_{wname}_{agent}.npy", ret)
            rows.append({"seed": seed, "world": wname, "agent": agent, "return": float(ret.mean()), "H": H, "kappa": kap})
        ret = ant_rollout(cfg, tape, oracle_pol, oracle=True)
        np.save(Path(out) / "episodes" / f"confirm_s{seed}_{wname}_oracle.npy", ret)
        rows.append({"seed": seed, "world": wname, "agent": "oracle", "return": float(ret.mean())})
        rows.append({"seed": seed, "world": wname, "agent": "_dev", "selection": {str(h): v for h, v in sel.items()}})
    rows.append({"seed": seed, "agent": "_meta", "velocity_r2": {str(h): m[1] for h, m in models.items()}})
    (Path(out) / "done" / f"confirm_rules_s{seed}.json").write_text(json.dumps(rows))
    return rows


def task_end_to_end(agent: str, wname: str, seed: int, proto: dict, out: str) -> dict:
    """An end-to-end learner on (observation, exact belief), trained with TD3 in the world it is scored in, with the four
    libraries' total budget: a network (mlp_belief) or a ProtoSAC-style library of 4K projected cases (single_library)."""
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy, VecTD3Config, train_td3_vec
    torch.set_num_threads(1)
    w = proto["worlds"][wname]
    cfg = world(proto, sigma=w["sigma"], wrong_way=tuple(w["wrong_way"]))
    steps = proto["td3_end_to_end_steps"]
    td3 = VecTD3Config(**{**proto["td3"], "total_steps": steps, "refresh_steps": tuple(int(steps * f) for f in (0.25, 0.5, 0.75))})
    if agent == "single_library":
        def make(O):
            m, sd = O.mean(0), O.std(0) + 1e-6
            K = cfg.R * proto["cases_per_regime"]
            return ProjectedCasePolicy(O[extract_medoids((O - m) / sd, K, seed=seed)], 1.0, tau=proto["tau"], mean=m, std=sd,
                                       A=A, latent=proto["latent"], hidden=proto["proj_hidden"])
    else:
        make = lambda O: MLPPolicy(O.shape[1], A, 1.0, mean=O.mean(0), std=O.std(0) + 1e-6)
        td3 = replace(td3, refresh_steps=())
    actor, info = train_td3_vec(*env_callables(cfg, td3.n_env, "belief"), make, A, 1.0, td3, seed)
    torch.save(actor, Path(out) / "models" / f"e2e_{agent}_{wname}_s{seed}.pt")

    def pol(o, b):
        with torch.no_grad():
            return actor(torch.as_tensor(np.c_[o, b], dtype=torch.float32)).numpy()
    ret = ant_rollout(cfg, make_ant_tape(cfg, proto["eval"]["n"], seed=proto["eval"]["seed"]), pol)
    np.save(Path(out) / "episodes" / f"confirm_s{seed}_{wname}_{agent}.npy", ret)
    row = {"seed": seed, "world": wname, "agent": agent, "return": float(ret.mean()), "secs": info["secs"]}
    (Path(out) / "done" / f"e2e_{agent}_{wname}_s{seed}.json").write_text(json.dumps(row))
    return row


def grade_confirm(proto: dict, out: Path) -> None:
    """Pre-registered checks of the A2 confirmation (docs/decision_log.md)."""
    from scipy import stats
    rows = [r for p in sorted(out.glob("done/confirm_rules_s*.json")) for r in json.loads(p.read_text())
            if r.get("agent") not in ("_dev", "_meta")]
    rows += [json.loads(p.read_text()) for p in sorted(out.glob("done/e2e_*.json"))]
    df = pd.DataFrame(rows)
    df.to_csv(out / "confirm_returns.csv", index=False)
    libs = pd.DataFrame([json.loads(p.read_text()) for p in sorted(out.glob("done/lib_*.json"))])

    def ci(x):
        x = np.asarray(x, dtype=float)
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean(), x.mean() - h, x.mean() + h
    fmt = lambda t: f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"
    piv = {w: df[df.world == w].pivot_table(index="seed", columns="agent", values="return") for w in proto["worlds"]}
    h, e = piv["hard"], piv["easy"]
    d = {b: ci((h["siw"] - h[b]).dropna()) for b in ("map", "map_stakes", "avg", "siw_one_step", *proto["end_to_end"]) if b in h}
    de = {b: ci((e["siw"] - e[b]).dropna()) for b in proto["end_to_end"] if b in e}
    gate = libs.groupby("regime")[["cases_return", "mlp_return"]].mean() if len(libs) else pd.DataFrame()
    gate_ok = bool(len(gate) and (gate.cases_return >= 0.85 * gate.mlp_return).all())
    checks = pd.DataFrame([
        {"id": "gate_libraries_within_15pct", "pass": gate_ok,
         "detail": ", ".join(f"r{r}: {g.cases_return:.0f} vs {g.mlp_return:.0f}" for r, g in gate.iterrows())},
        {"id": "hard_siw_beats_map_costmap_avg", "pass": bool(all(d[b][1] > 0 for b in ("map", "map_stakes", "avg"))),
         "detail": ", ".join(f"{b} {fmt(d[b])}" for b in ("map", "map_stakes", "avg"))},
        {"id": "hard_horizon_beats_one_step", "pass": bool(d["siw_one_step"][1] > 0), "detail": f"minus one-step SIW {fmt(d['siw_one_step'])}"},
        {"id": "hard_siw_beats_learners", "pass": bool(all(d[b][1] > 0 for b in proto["end_to_end"] if b in d) and all(b in d for b in proto["end_to_end"])),
         "detail": ", ".join(f"{b} {fmt(d[b])}" for b in proto["end_to_end"] if b in d)},
        {"id": "easy_siw_within_5pct_of_oracle", "pass": bool(e["siw"].mean() >= 0.95 * e["oracle"].mean()),
         "detail": f"SIW {e['siw'].mean():.0f} vs oracle {e['oracle'].mean():.0f}"},
        {"id": "easy_no_learner_beats_siw", "pass": bool(all(de[b][2] >= 0 for b in de) and len(de) == len(proto["end_to_end"])),
         "detail": ", ".join(f"{b} {fmt(de[b])}" for b in de)},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines = ["# A2 confirmation: Ant with four hidden directions (fresh seeds)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    for w, pv in piv.items():
        lines += ["", f"## {w}", "", "```", pv.round(0).to_string(), "", pv.mean().round(0).to_string(), "```"]
    hs = {w: {int(k): int(v) for k, v in g.H.value_counts().items()} for w, g in df[df.agent == "siw"].groupby("world")}
    lines += ["", f"Horizons chosen on development episodes (horizon: seeds): {hs}"]
    (out / "SUMMARY_CONFIRM.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def confirm(pool, proto: dict, out: Path, parts: set, t0: float) -> None:
    """Libraries and end-to-end learners together; each seed's rules start once its four libraries exist."""
    R = proto["world"]["R"]
    futs = {}
    if "libraries" in parts or "confirm_rules" in parts:
        for s in proto["seeds"]:
            for r in range(R):
                if not (out / "done" / f"lib_r{r}_s{s}.json").exists():
                    futs[pool.submit(task_library, r, s, proto, str(out))] = ("lib", r, s)
    if "e2e" in parts:
        for s in proto["seeds"]:
            for w in proto["worlds"]:
                for a in proto["end_to_end"]:
                    if not (out / "done" / f"e2e_{a}_{w}_s{s}.json").exists():
                        futs[pool.submit(task_end_to_end, a, w, s, proto, str(out))] = ("e2e", a, w, s)
    def ready(s):
        return all((out / "done" / f"lib_r{r}_s{s}.json").exists() for r in range(R))
    if "confirm_rules" in parts:
        for s in proto["seeds"]:
            if ready(s) and not (out / "done" / f"confirm_rules_s{s}.json").exists():
                futs[pool.submit(task_rules_confirm, s, proto, str(out))] = ("rules", s)
    while futs:
        f = next(as_completed(futs))
        tag = futs.pop(f)
        f.result()
        print(f"[{time.time() - t0:6.0f}s] {tag} done", flush=True)
        if tag[0] == "lib" and "confirm_rules" in parts and ready(tag[2]) and \
                not (out / "done" / f"confirm_rules_s{tag[2]}.json").exists() and ("rules", tag[2]) not in futs.values():
            futs[pool.submit(task_rules_confirm, tag[2], proto, str(out))] = ("rules", tag[2])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "a2_ant_protocol.yaml"))
    ap.add_argument("--parts", nargs="+", default=["all"], choices=["all", "libraries", "rules", "confirm_rules", "e2e", "grade"])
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
        proto["td3_end_to_end_steps"] = 12_000
        if "horizons" in proto:
            proto["horizons"] = proto["horizons"][:2]
    out = Path(args.out)
    for sub in ("models", "episodes", "done"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    R = proto["world"]["R"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        parts = set(args.parts) | ({"libraries", "rules"} if "all" in args.parts else set())
        if parts & {"confirm_rules", "e2e"}:
            confirm(pool, proto, out, parts, t0)
        if "libraries" in parts and not parts & {"confirm_rules", "e2e"}:
            todo = [(r, s) for s in proto["seeds"] for r in range(R) if not (out / "done" / f"lib_r{r}_s{s}.json").exists()]
            futs = {pool.submit(task_library, r, s, proto, str(out)): (r, s) for r, s in todo}
            for f in as_completed(futs):
                row = f.result()
                print(f"[{time.time() - t0:6.0f}s] library r{row['regime']} s{row['seed']}: cases {row['cases_return']:.0f}"
                      + (f", network {row['mlp_return']:.0f}" if "mlp_return" in row else ""), flush=True)
        if "rules" in parts:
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
    if "grade" in set(args.parts):
        grade_confirm(proto, out)


if __name__ == "__main__":
    main()
