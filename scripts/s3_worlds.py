#!/usr/bin/env python
"""S3: three more robot worlds (benchmarks/cheetah_worlds.py). Protocol: configs/s3/s3_protocol.yaml and the decision
log's S3 entry (frozen before any run; seeds 110-119, no development round: the worlds and every setting are fixed
from X3's design and the theory's predictions).

Per world and seed:
  library   one case library per regime (X3's design: 32 projected cases, 300k TD3 steps, refresh at 25/50/75%),
            trained with the regime known and fixed (S3 is about breadth; S1 covers label-free training)
  filter    rev/fric: the learned dynamics filter, fitted on exploration with random blends of the two libraries in
            each regime (labelled); vel: the exact filter on the noisy task-reward signal, plus a next-velocity model
  learner   on the switching world, 600k steps: mlp_belief and single_library on (observation, the world's filter
            belief) with TD3; rnn_td3 and varibad_td3 with their own memory of (observation, velocity, signal)
  rules     kappa chosen on development episodes by SIW's development return; SIW, MAP, averaging and the oracle on
            the test tape, with the world's filter (equal stakes in every S3 world)
  grade     the pre-registered checks (rev: averaging trapped, SIW escapes and nears the oracle; fric: SIW not worse
            than averaging; vel: SIW not beaten by the best learner)

Usage:  python scripts/s3_worlds.py --world rev --part library --regime 0 --seed 110
        python scripts/s3_worlds.py --world rev --part filter --seed 110
        python scripts/s3_worlds.py --world rev --part learner --agent rnn_td3 --seed 110
        python scripts/s3_worlds.py --world rev --part rules --seed 110
        python scripts/s3_worlds.py --world rev --part grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml

from protorl.benchmarks.cheetah_worlds import (QV, DynFilter, ExactVelFilter, WorldBatch, WorldCfg, make_world_tape,
                                               world_rollout)
from protorl.utils import run_manifest
from protorl.utils.device import describe

PROTO = ROOT / "configs" / "s3" / "s3_protocol.yaml"
A = 6


def write_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")         # one temporary file per process
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def load(smoke: bool) -> dict:
    p = yaml.safe_load(PROTO.read_text())
    if smoke:
        p["library_steps"], p["learner_steps"] = 3000, 3000
        p["td3"] = {**p["td3"], "warmup": 1000, "batch": 32, "hidden": 32}
        p["cases_per_regime"], p["horizon"] = 4, 60
        p["tapes"] = {k: {**v, "n": 2} for k, v in p["tapes"].items()}
        p["explore_episodes"], p["kappa_grid"] = 2, [0.5, 4.0]
        p["velocity_model"] = {"episodes": 2, "iterations": 20}
    return p


def cfg_of(proto: dict, world: str) -> WorldCfg:
    return WorldCfg(**{**proto["worlds"][world], "kind": world, "horizon": proto["horizon"]})


def out_dir(world: str, smoke: bool) -> Path:
    d = ROOT / "results" / ("s3_smoke" if smoke else "s3") / world
    for sub in ("models", "done", "episodes"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def load_filter(cfg: WorldCfg, out: Path, seed: int):
    if cfg.kind == "vel":
        return ExactVelFilter(cfg)
    return DynFilter.from_dict(json.loads((out / "models" / f"filter_s{seed}.json").read_text()))


def env_callables(cfg: WorldCfg, n: int, mode: str, filt=None):
    """td3_vec's interface. mode: 'regime0'/'regime1' (regime fixed), 'belief' (obs + the filter's P(regime 0)),
    'raw' (obs + the previous step's velocity and signal, for agents with their own memory)."""
    batch = WorldBatch(cfg, n, filt if mode == "belief" else None)

    def reset(n_, rng):
        z0 = np.full(n, int(mode[-1])) if mode.startswith("regime") else rng.integers(0, 2, n)
        batch.reset(rng.integers(0, 2**31 - 1, n), z0)
        return {"last": np.zeros((n, 2))}

    def observe(s):
        if mode.startswith("regime"):
            return batch.obs.copy()
        if mode == "belief":
            return np.c_[batch.obs, batch.b[:, :1]]
        return np.c_[batch.obs, s["last"]]

    def step(s, a, rng):
        r, v, y = batch.step(np.clip(a, -1, 1), rng.normal(0, 1, n), rng.random(n), fixed=mode.startswith("regime"))
        return {"last": np.c_[v, y]}, -r
    return reset, observe, step


def lib_actions(libs, o) -> np.ndarray:
    import torch
    with torch.no_grad():
        t = torch.as_tensor(o, dtype=torch.float32)
        return np.stack([lib(t).numpy() for lib in libs], 1)


# ----------------------------------------------------------------------------------------------- parts
def task_library(world: str, regime: int, seed: int, proto: dict, out: Path) -> dict:
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.td3_vec import ProjectedCasePolicy, VecTD3Config, train_td3_vec
    torch.set_num_threads(1)
    cfg = cfg_of(proto, world)
    steps = proto["library_steps"]
    td3 = VecTD3Config(**{**proto["td3"], "total_steps": steps, "horizon": cfg.horizon,
                          "refresh_steps": tuple(int(steps * f) for f in (0.25, 0.5, 0.75))})
    K = proto["cases_per_regime"]

    def make(O):
        m, s = O.mean(0), O.std(0) + 1e-6
        return ProjectedCasePolicy(O[extract_medoids((O - m) / s, K, seed=seed)], 1.0, tau=proto["tau"], mean=m, std=s, A=A,
                                   latent=proto["latent"], hidden=proto["proj_hidden"])
    t0 = time.time()
    actor, info = train_td3_vec(*env_callables(cfg, td3.n_env, f"regime{regime}"), make, A, 1.0, td3, seed)
    torch.save(actor, out / "models" / f"lib_r{regime}_s{seed}.pt")
    gate = make_world_tape(cfg, proto["tapes"]["gate"]["n"], proto["tapes"]["gate"]["seed"] + regime, regime=regime)
    pol = lambda o, b, z: lib_actions([actor], o)[:, 0]
    ret = float(world_rollout(cfg, gate, pol, oracle=True).mean())
    row = {"world": world, "regime": regime, "seed": seed, "return_regime_known": ret, "secs": time.time() - t0, **describe()}
    write_atomic(out / "done" / f"lib_r{regime}_s{seed}.json", row)
    return row


def libs_of(out: Path, seed: int) -> list:
    import torch
    return [torch.load(out / "models" / f"lib_r{r}_s{seed}.pt", weights_only=False) for r in (0, 1)]


def fit_velocity(cfg: WorldCfg, libs, seed: int, proto: dict):
    """Next forward velocity from (observation, torques) on random blends of the two gaits (X3's model)."""
    import torch
    from torch import nn
    rng = np.random.default_rng(seed + 7)
    n = proto["velocity_model"]["episodes"]
    batch = WorldBatch(cfg, n)
    batch.reset(rng.integers(0, 2**31 - 1, n), rng.integers(0, 2, n))
    X, Y = [], []
    c = rng.random(n)
    for t in range(cfg.horizon):
        if t % 50 == 0:
            c = rng.random(n)
        mu = lib_actions(libs, batch.obs)
        a = np.clip(c[:, None] * mu[:, 0] + (1 - c[:, None]) * mu[:, 1] + rng.normal(0, 0.1, (n, A)), -1, 1)
        o = batch.obs.copy()
        _, v, _ = batch.step(a, rng.normal(0, 1, n), rng.random(n))
        X.append(np.c_[o, a]); Y.append(v)
    X, Y = np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)
    m, s = X.mean(0), X.std(0) + 1e-6
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, Yt = torch.as_tensor((X - m) / s), torch.as_tensor(Y)
    for _ in range(proto["velocity_model"]["iterations"]):
        i = torch.as_tensor(rng.integers(0, len(X), 512))
        loss = ((net(Xt[i])[:, 0] - Yt[i]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    torch.save({"net": net.state_dict(), "m": m, "s": s}, Path(proto["_out"]) / "models" / f"velocity_s{seed}.pt")
    return net, m, s


def velocity_model(out: Path, seed: int):
    import torch
    from torch import nn
    d = torch.load(out / "models" / f"velocity_s{seed}.pt", weights_only=False)
    net = nn.Sequential(nn.Linear(A + 17, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
    net.load_state_dict(d["net"])

    def model(o, a):
        with torch.no_grad():
            return net(torch.as_tensor((np.c_[o, a] - d["m"]) / d["s"], dtype=torch.float32))[:, 0].numpy()
    return model


def task_filter(world: str, seed: int, proto: dict, out: Path) -> dict:
    """rev/fric: per regime, exploration with random blends of the two libraries (regime known: labelled data, as the
    libraries), then the ridge models; vel: nothing to fit (exact filter) beyond the velocity model."""
    cfg = cfg_of(proto, world)
    libs = libs_of(out, seed)
    proto["_out"] = str(out)
    fit_velocity(cfg, libs, seed, proto)
    rec = {"world": world, "seed": seed}
    if world != "vel":
        rng = np.random.default_rng(seed + 11)
        n = proto["explore_episodes"]
        X, Y = [], []
        for r in (0, 1):
            batch = WorldBatch(cfg, n)
            batch.reset(rng.integers(0, 2**31 - 1, n), np.full(n, r))
            xs, ys, c = [], [], rng.random(n)
            for t in range(cfg.horizon):
                if t % 50 == 0:
                    c = rng.random(n)
                mu = lib_actions(libs, batch.obs)
                a = np.clip(c[:, None] * mu[:, 0] + (1 - c[:, None]) * mu[:, 1] + rng.normal(0, 0.3, (n, A)), -1, 1)
                o = batch.obs.copy()
                batch.step(a, rng.normal(0, 1, n), None, fixed=True)
                xs.append(DynFilter.features(o, a)); ys.append(batch.obs[:, QV])
            X.append(np.concatenate(xs)); Y.append(np.concatenate(ys))
        f = DynFilter.fit(X, Y, cfg.T_arr)
        write_atomic(out / "models" / f"filter_s{seed}.json", f.to_dict())
        rec["noise_sd"] = np.sqrt(f.s2).mean(1).round(4).tolist()
    write_atomic(out / "done" / f"filter_s{seed}.json", rec)
    return rec


def task_learner(world: str, agent: str, seed: int, proto: dict, out: Path) -> dict:
    import torch
    from protorl.actors import extract_medoids
    torch.set_num_threads(1)
    cfg = cfg_of(proto, world)
    steps = proto["learner_steps"]
    td = proto["td3"]
    t0 = time.time()
    if agent in ("mlp_belief", "single_library"):
        from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy, VecTD3Config, train_td3_vec
        filt = load_filter(cfg, out, seed)
        tc = VecTD3Config(**{**td, "total_steps": steps, "horizon": cfg.horizon,
                             "refresh_steps": tuple(int(steps * f) for f in (0.25, 0.5, 0.75)) if agent == "single_library" else ()})
        if agent == "single_library":
            def make(O):
                m, s = O.mean(0), O.std(0) + 1e-6
                return ProjectedCasePolicy(O[extract_medoids((O - m) / s, 2 * proto["cases_per_regime"], seed=seed)], 1.0,
                                           tau=proto["tau"], mean=m, std=s, A=A, latent=proto["latent"], hidden=proto["proj_hidden"])
        else:
            make = lambda O: MLPPolicy(O.shape[1], A, 1.0, mean=O.mean(0), std=O.std(0) + 1e-6)
        actor, info = train_td3_vec(*env_callables(cfg, tc.n_env, "belief", filt), make, A, 1.0, tc, seed)

        def pol(o, b):
            with torch.no_grad():
                return actor(torch.as_tensor(np.c_[o, b[:, :1]], dtype=torch.float32)).numpy()
        tape = make_world_tape(cfg, proto["tapes"]["test"]["n"], proto["tapes"]["test"]["seed"])
        ret = world_rollout(cfg, tape, pol, filt=filt)
    else:
        shared = dict(total_steps=steps, n_env=td["n_env"], horizon=cfg.horizon, warmup=td["warmup"], lr_actor=td["lr_actor"],
                      lr_critic=td["lr_critic"], gamma=td["gamma"], polyak=td["polyak"], expl_noise=td["expl_noise"],
                      policy_noise=td["policy_noise"], noise_clip=td["noise_clip"], policy_delay=td["policy_delay"],
                      hidden=td["hidden"])
        if proto.get("smoke"):
            shared.update(seq_len=16, burn_in=8, batch_seqs=4, rnn_hidden=16)
        if agent == "rnn_td3":
            from protorl.agents.rtd3 import RecTD3Config, train_rtd3
            actor, info = train_rtd3(*env_callables(cfg, td["n_env"], "raw"), A, 1.0, RecTD3Config(**shared), seed)
        else:
            from protorl.agents.varibad_td3 import VariBADConfig, train_varibad_td3
            actor, info = train_varibad_td3(*env_callables(cfg, td["n_env"], "raw"), A, 1.0,
                                            VariBADConfig(**shared, window=16), seed, n_obs=17)
        ret = recurrent_rollout(cfg, make_world_tape(cfg, proto["tapes"]["test"]["n"], proto["tapes"]["test"]["seed"]), actor)
    torch.save(actor, out / "models" / f"{agent}_s{seed}.pt")
    np.save(out / "episodes" / f"s{seed}_{agent}.npy", ret)
    row = {"world": world, "seed": seed, "agent": agent, "return": float(ret.mean()), "secs": time.time() - t0, **describe()}
    write_atomic(out / "done" / f"learner_{agent}_s{seed}.json", row)
    return row


def recurrent_rollout(cfg: WorldCfg, tape, actor) -> np.ndarray:
    import torch
    batch = WorldBatch(cfg, tape.n)
    obs = batch.reset(tape.reset_seeds, tape.z[0])
    ret, last = np.zeros(tape.n), np.zeros((tape.n, 2))
    a_prev, h = torch.zeros(tape.n, A), None
    for t in range(cfg.horizon):
        batch.z = tape.z[t].copy()
        with torch.no_grad():
            a, h = actor.step(torch.as_tensor(np.c_[obs, last], dtype=torch.float32), a_prev, h)
        a = np.clip(a.numpy().astype(float), -1, 1)
        r, v, y = batch.step(a, tape.eps[t], None, fixed=True)
        last = np.c_[v, y]
        ret += r
        obs, a_prev = batch.obs, torch.as_tensor(a, dtype=torch.float32)
    return ret


def siw_policy(cfg: WorldCfg, libs, filt, vmodel, kappa: float, n_grid: int):
    from protorl.actors.rules import siw_vector
    k = np.ones(2)

    def pol(o, b):
        mu = lib_actions(libs, o)
        N = len(o)

        def means(acts):                                       # (N, C, A) -> (N, C, 2), noise 1 (vel: sigma)
            C = acts.shape[1]
            oo, aa = np.repeat(o, C, 0), acts.reshape(N * C, A)
            if cfg.kind == "vel":
                return filt.means(vmodel(oo, aa)).reshape(N, C, 2)
            p = filt.predict(oo, aa)                               # (N*C, 2, out)
            s = np.sqrt(filt.s2.mean(0))
            d = np.sqrt((((p[:, 0] - p[:, 1]) / s) ** 2).sum(-1)).reshape(N, C)
            return np.stack([np.zeros_like(d), d], -1)
        return siw_vector(mu, b, k, means, cfg.sigma if cfg.kind == "vel" else 1.0, kappa, n_grid=n_grid)
    return pol


def task_rules(world: str, seed: int, proto: dict, out: Path) -> list[dict]:
    import torch
    torch.set_num_threads(1)
    cfg = cfg_of(proto, world)
    libs = libs_of(out, seed)
    filt = load_filter(cfg, out, seed)
    vmodel = velocity_model(out, seed)
    tp = proto["tapes"]
    dev = make_world_tape(cfg, tp["dev"]["n"], tp["dev"]["seed"] + seed)
    test = make_world_tape(cfg, tp["test"]["n"], tp["test"]["seed"])
    grid = proto["kappa_grid"]
    dev_ret = [world_rollout(cfg, dev, siw_policy(cfg, libs, filt, vmodel, kap, proto["siw_grid"]), filt=filt).mean() for kap in grid]
    kappa = float(grid[int(np.argmax(dev_ret))])
    pols = {"siw": siw_policy(cfg, libs, filt, vmodel, kappa, proto["siw_grid"]),
            "map": lambda o, b: lib_actions(libs, o)[np.arange(len(o)), np.argmax(b, 1)],
            "avg": lambda o, b: np.einsum("nr,nra->na", b, lib_actions(libs, o))}
    rows = []
    for agent, pol in pols.items():
        ret = world_rollout(cfg, test, pol, filt=filt)
        np.save(out / "episodes" / f"s{seed}_{agent}.npy", ret)
        rows.append({"world": world, "seed": seed, "agent": agent, "return": float(ret.mean()), "kappa": kappa})
    ret = world_rollout(cfg, test, lambda o, b, z: lib_actions(libs, o)[np.arange(len(o)), z], oracle=True)
    rows.append({"world": world, "seed": seed, "agent": "oracle", "return": float(ret.mean())})
    write_atomic(out / "done" / f"rules_s{seed}.json", rows)
    return rows


def task_grade(world: str, out: Path) -> None:
    from scipy import stats
    rows = [r for f in sorted(out.glob("done/rules_s*.json")) for r in json.loads(f.read_text())]
    rows += [json.loads(f.read_text()) for f in sorted(out.glob("done/learner_*.json"))]
    df = pd.DataFrame(rows)
    pv = df.pivot_table(index="seed", columns="agent", values="return")

    def ci(x):
        x = np.asarray(x, float)
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean(), x.mean() - h, x.mean() + h
    fmt = lambda t: f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"
    learners = [c for c in ("mlp_belief", "single_library", "rnn_td3", "varibad_td3") if c in pv]
    d = {c: ci((pv["siw"] - pv[c]).dropna()) for c in ["map", "avg"] + learners if c in pv}
    orc = pv["oracle"].mean()
    checks = []
    if world == "rev":
        checks.append({"id": "S3-rev-1: averaging trapped (< 25% of the oracle) and SIW beats it",
                       "pass": bool(pv["avg"].mean() < 0.25 * orc and d["avg"][1] > 0),
                       "detail": f"averaging {pv['avg'].mean():.0f}, oracle {orc:.0f}; SIW minus averaging {fmt(d['avg'])}"})
        checks.append({"id": "S3-rev-2: SIW reaches 80% of the oracle", "pass": bool(pv["siw"].mean() >= 0.8 * orc),
                       "detail": f"SIW {pv['siw'].mean():.0f}, oracle {orc:.0f}"})
    elif world == "fric":
        checks.append({"id": "S3-fric: SIW not worse than averaging by 3% of the oracle",
                       "pass": bool(d["avg"][1] > -0.03 * orc), "detail": f"SIW minus averaging {fmt(d['avg'])}; 3% of oracle {0.03 * orc:.0f}"})
    else:
        best = max(learners, key=lambda c: pv[c].mean()) if learners else None
        checks.append({"id": "S3-vel: SIW not beaten by the best learner",
                       "pass": bool(best is not None and d[best][2] >= 0),
                       "detail": f"{best} {pv[best].mean():.0f}; SIW minus it {fmt(d[best])}" if best else "no learner"})
    ck = pd.DataFrame(checks)
    ck.to_csv(out / "predictions_check.csv", index=False)
    lines = [f"# S3, world {world} (seeds 110-119)", "",
             f"**Pre-registered:** {int(ck['pass'].sum())}/{len(ck)} checks hold.", "", "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in ck.iterrows()]
    lines += ["", "```", pv.round(0).to_string(), "", pv.mean().round(0).to_string(), "```", ""]
    lines += [f"- SIW minus {c}: {fmt(t)}" for c, t in d.items()]
    (out / "GRADE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", choices=("rev", "fric", "vel"), required=True)
    ap.add_argument("--part", choices=("library", "filter", "learner", "rules", "grade"), required=True)
    ap.add_argument("--regime", type=int)
    ap.add_argument("--agent", choices=("mlp_belief", "single_library", "rnn_td3", "varibad_td3"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    proto = load(a.smoke)
    proto["smoke"] = a.smoke
    out = out_dir(a.world, a.smoke)
    if not (out / "manifest.json").exists():
        write_atomic(out / "manifest.json", run_manifest(protocol="configs/s3/s3_protocol.yaml", world=a.world,
                                                         code_version=ROOT.name, smoke=a.smoke, **describe()))
    if a.part == "library":
        r = task_library(a.world, a.regime, a.seed, proto, out)
    elif a.part == "filter":
        r = task_filter(a.world, a.seed, proto, out)
    elif a.part == "learner":
        r = task_learner(a.world, a.agent, a.seed, proto, out)
    elif a.part == "rules":
        r = task_rules(a.world, a.seed, proto, out)
    else:
        task_grade(a.world, out)
        return
    print(json.dumps(r, default=float)[:1500], flush=True)


if __name__ == "__main__":
    main()
