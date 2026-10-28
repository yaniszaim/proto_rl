#!/usr/bin/env python
"""X3: HalfCheetah with a hidden, switching target direction -- per-regime case libraries + SIW at MuJoCo scale.
Protocol: configs/x3_protocol.yaml.

The direction (forward / backward) switches by a Markov chain; the tracker is the exact filter on a noisy direction
signal (src/protorl/benchmarks/cheetah_switch.py). Every learner is TD3 (src/protorl/agents/td3_vec.py).
  case libraries     one library of K real cases per direction (similarity in a learned projection), trained with the
                     direction known (gate: within the tolerance of a direction-known network); combined under the
                     hidden direction through the exact belief by
                       siw     argmax over blends c of -||mu0 - mu1||^2 (b0 k (1-c)^2 + b1 k c^2) + lambda I(z; y'),
                               with I from a learned next-velocity model in the Gaussian-mixture formula and the
                               dimensionless lambda = kappa Kbar ||mu0 - mu1||^2, kappa chosen on development episodes
                       avg, map; oracle uses the true direction
  mlp_belief         a network on (observation, belief), trained end-to-end under the hidden direction
  single_library     ProtoSAC-style: one library of 2K projected cases on (observation, belief), trained end-to-end
  history            a network on (observation, last W velocities and direction signals), no tracker, end-to-end
Scored on a shared tape: undiscounted return per 1000-step episode and the gap to the oracle.

Usage:  python scripts/run_x3_cheetah.py [--workers 5] [--smoke]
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

from protorl.benchmarks.cheetah_switch import CheetahBatch, CheetahSwitch, cheetah_rollout, make_cheetah_tape
from protorl.utils import protocol_path, results_root, run_manifest, save_json

A = 6


# ------------------------------------------------------------------ environments as TD3 callables
def env_callables(cfg: CheetahSwitch, n: int, mode: str, W: int = 8):
    """mode: 'regime0' / 'regime1' (direction known and fixed), 'belief' (obs + P(forward)), 'history' (obs + the last
    W (velocity, signal) pairs), 'raw' (obs + the previous step's velocity and signal: what the tracker sees, for
    agents that keep their own memory), 'label' (obs + the TRUE direction as P(forward) in {0, 1}: privileged
    training input for a network later deployed with the belief, plan A6(ii))."""
    batch = CheetahBatch(cfg, n)

    def reset(n_, rng):
        z0 = np.full(n, int(mode[-1])) if mode.startswith("regime") else rng.integers(0, 2, n)
        batch.reset(rng.integers(0, 2**31 - 1, n), z0)
        return {"t": 0, "hist": np.zeros((n, W, 2))}

    def observe(s):
        if mode.startswith("regime"):
            return batch.obs.copy()
        if mode == "belief":
            return np.c_[batch.obs, batch.b[:, :1]]
        if mode == "raw":
            return np.c_[batch.obs, s["hist"][:, -1]]
        if mode == "label":
            return np.c_[batch.obs, (batch.z == 0).astype(float)]
        return np.c_[batch.obs, s["hist"].reshape(n, -1)]

    def step(s, a, rng):
        eps = rng.normal(0, 1, n)
        fixed = mode.startswith("regime")
        z_before = batch.z.copy()
        r, v = batch.step(a, eps, rng.random(n), fixed=fixed)
        h = np.roll(s["hist"], -1, axis=1)
        h[:, -1] = np.c_[v, np.where(z_before == 0, 1.0, -1.0) * v + cfg.sigma * eps]   # the signal the tracker saw
        return {"t": s["t"] + 1, "hist": h}, -r
    return reset, observe, step


def as_policy(actor, extra=None):
    import torch

    def pol(o, b):
        x = o if extra is None else np.c_[o, extra(o, b)]
        with torch.no_grad():
            return actor(torch.as_tensor(x, dtype=torch.float32)).numpy()
    return pol


# ------------------------------------------------------------------ tasks
def task_library(regime: int, seed: int, proto: dict, out: str) -> dict:
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy, VecTD3Config, train_td3_vec
    torch.set_num_threads(1)
    cfg = CheetahSwitch(**proto["world"])
    td3 = VecTD3Config(**proto["td3"])
    K = proto["cases_per_regime"]

    def make_cases(O):
        m, s = O.mean(0), O.std(0) + 1e-6
        return ProjectedCasePolicy(O[extract_medoids((O - m) / s, K, seed=seed)], 1.0, tau=proto["tau"], mean=m, std=s,
                                   A=A, latent=proto["latent"], hidden=proto["proj_hidden"])

    def make_mlp(O):
        return MLPPolicy(17, A, 1.0, mean=O.mean(0), std=O.std(0) + 1e-6)

    tape = make_cheetah_tape(cfg, proto["eval"]["gate_n"], seed=proto["eval"]["gate_seed"], regime=regime)
    row = {"regime": regime, "seed": seed}
    for kind, make, c in (("cases", make_cases, td3), ("mlp", make_mlp, replace(td3, refresh_steps=()))):
        actor, info = train_td3_vec(*env_callables(cfg, td3.n_env, f"regime{regime}"), make, A, 1.0, c, seed)
        pol = as_policy(actor)
        row[f"{kind}_return"] = float(cheetah_rollout(cfg, tape, lambda o, b, z: pol(o, b), oracle=True).mean())
        row[f"{kind}_secs"] = info["secs"]
        if kind == "cases":
            torch.save(actor, Path(out) / "models" / f"lib_r{regime}_s{seed}.pt")
        else:                                                       # the gate network, kept for plan A6(iii)
            torch.save(actor, Path(out) / "models" / f"net_r{regime}_s{seed}.pt")
    (Path(out) / "done").mkdir(exist_ok=True)
    (Path(out) / "done" / f"lib_r{regime}_s{seed}.json").write_text(json.dumps(row))       # resumable library runs
    return row


def load_libraries(seed: int, out: str):
    import torch
    return [torch.load(Path(out) / "models" / f"lib_r{r}_s{seed}.pt", weights_only=False) for r in (0, 1)]


def fit_velocity_model(cfg, libs, seed: int, proto: dict):
    """Next forward velocity from (observation, torques), fitted on rollouts of random blends of the two gaits."""
    import torch
    from torch import nn
    rng = np.random.default_rng(seed + 7)
    n, steps = proto["velocity_model"]["episodes"], cfg.horizon
    batch = CheetahBatch(cfg, n)
    batch.reset(rng.integers(0, 2**31 - 1, n), np.zeros(n, dtype=int))
    X, Y = [], []
    c = rng.random(n)
    for t in range(steps):
        if t % 50 == 0:
            c = rng.random(n)
        with torch.no_grad():
            o = torch.as_tensor(batch.obs, dtype=torch.float32)
            a = (c[:, None] * libs[0](o).numpy() + (1 - c[:, None]) * libs[1](o).numpy())
        a = np.clip(a + rng.normal(0, 0.1, a.shape), -1, 1)
        obs = batch.obs.copy()
        _, v = batch.step(a, rng.normal(0, 1, n), None, fixed=True)
        X.append(np.c_[obs, a]); Y.append(v)
    X, Y = np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32)
    m, s = X.mean(0), X.std(0) + 1e-6
    idx = rng.permutation(len(X))
    tr, te = idx[: int(0.9 * len(X))], idx[int(0.9 * len(X)):]
    net = nn.Sequential(nn.Linear(X.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    Xt, Yt = torch.as_tensor((X - m) / s), torch.as_tensor(Y)
    for it in range(proto["velocity_model"]["iterations"]):
        b = torch.as_tensor(rng.choice(tr, 512))
        loss = ((net(Xt[b])[:, 0] - Yt[b]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = net(Xt[te])[:, 0].numpy()
    r2 = 1 - ((pred - Y[te]) ** 2).mean() / Y[te].var()

    def model(o, a):
        with torch.no_grad():
            return net(torch.as_tensor((np.c_[o, a] - m) / s, dtype=torch.float32))[:, 0].numpy()
    return model, float(r2)


def siw_policy(libs, vmodel, cfg, kappa: float, k=(1.0, 1.0), n_grid: int = 21, info_env=None, blend: bool = True):
    """info_env: the signal model behind the information term (default: the true one; E3 passes a fitted one).
    blend=False: choose among whole library actions only (c in {0, 1}), for libraries whose actions do not blend."""
    import torch
    from protorl.actors.rules import mutual_information
    info_env, k = info_env or cfg.info_equivalent(), np.asarray(k, dtype=float)
    grid = np.linspace(0, 1, n_grid) if blend else np.array([0.0, 1.0])

    def pol(o, b):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            m0, m1 = libs[0](t).numpy(), libs[1](t).numpy()
        bk = b * k
        c_stk = bk[:, 0] / bk.sum(1)
        cs = np.c_[np.tile(grid, (len(o), 1)), c_stk] if blend else np.tile(grid, (len(o), 1))      # (N, C)
        d2 = ((m0 - m1) ** 2).sum(1)                                          # ||mu0 - mu1||^2
        regret = d2[:, None] * (bk[:, :1] * (1 - cs) ** 2 + bk[:, 1:] * cs ** 2)
        a = cs[..., None] * m0[:, None] + (1 - cs[..., None]) * m1[:, None]  # (N, C, A)
        N, C = cs.shape
        v = vmodel(np.repeat(o, C, 0), a.reshape(N * C, A)).reshape(N, C)
        info = mutual_information(info_env, v, b)
        lam = kappa * bk.sum(1) * d2
        c = cs[np.arange(N), np.argmax(-regret + lam[:, None] * info, axis=1)]
        return c[:, None] * m0 + (1 - c[:, None]) * m1
    return pol


def task_rules(seed: int, proto: dict, out: str) -> list[dict]:
    import torch
    torch.set_num_threads(1)
    cfg = CheetahSwitch(**proto["world"])
    libs = load_libraries(seed, out)
    vmodel, r2 = fit_velocity_model(cfg, libs, seed, proto)

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return libs[0](t).numpy(), libs[1](t).numpy()

    def avg(o, b):
        m0, m1 = mus(o)
        return b[:, :1] * m0 + b[:, 1:] * m1

    def mp(o, b):
        m0, m1 = mus(o)
        return np.where((b[:, 0] >= 0.5)[:, None], m0, m1)

    # kappa: chosen on development episodes (a separate tape), smallest gap to the oracle; ties -> the smaller kappa
    dev = make_cheetah_tape(cfg, proto["eval"]["dev_n"], seed=proto["eval"]["dev_seed"] + seed)
    oracle_pol = lambda o, b, z: np.where((z == 0)[:, None], *mus(o))
    o_dev = cheetah_rollout(cfg, dev, oracle_pol, oracle=True).mean()
    kap_rows = []
    for kap in proto["kappa_grid"]:
        r = cheetah_rollout(cfg, dev, siw_policy(libs, vmodel, cfg, kap)).mean()
        kap_rows.append({"kappa": kap, "gap": (o_dev - r) / abs(o_dev)})
    kd = pd.DataFrame(kap_rows)
    kappa = float(kd.sort_values(["gap", "kappa"]).iloc[0].kappa)
    tape = make_cheetah_tape(cfg, proto["eval"]["n"], seed=proto["eval"]["seed"])
    pols = {"siw": siw_policy(libs, vmodel, cfg, kappa), "avg": avg, "map": mp,
            "none": lambda o, b: np.zeros((len(o), A))}
    rets = {name: cheetah_rollout(cfg, tape, p) for name, p in pols.items()}
    rets["oracle"] = cheetah_rollout(cfg, tape, oracle_pol, oracle=True)
    for name, r in rets.items():
        np.save(Path(out) / "episodes" / f"s{seed}_{name}.npy", r)
    rows = [{"seed": seed, "agent": n_, "return": float(r.mean())} for n_, r in rets.items()]
    rows.append({"seed": seed, "agent": "_meta", "return": np.nan, "velocity_r2": r2, "kappa": kappa,
                 "kappa_dev": kd.to_json(orient="records")})
    return rows


def task_end_to_end(agent: str, seed: int, proto: dict, out: str) -> dict:
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy, VecTD3Config, train_td3_vec
    torch.set_num_threads(1)
    cfg = CheetahSwitch(**proto["world"])
    steps = proto["td3_end_to_end_steps"]
    td3 = VecTD3Config(**{**proto["td3"], "total_steps": steps,
                          "refresh_steps": tuple(int(steps * f) for f in (0.25, 0.5, 0.75))})
    W = proto["history_window"]
    mode = "history" if agent == "history" else "belief"
    if agent == "single_library":
        def make(O):
            m, s = O.mean(0), O.std(0) + 1e-6
            return ProjectedCasePolicy(O[extract_medoids((O - m) / s, 2 * proto["cases_per_regime"], seed=seed)], 1.0,
                                       tau=proto["tau"], mean=m, std=s, A=A, latent=proto["latent"], hidden=proto["proj_hidden"])
    else:
        make = lambda O: MLPPolicy(O.shape[1], A, 1.0, mean=O.mean(0), std=O.std(0) + 1e-6)
        td3 = replace(td3, refresh_steps=())
    actor, info = train_td3_vec(*env_callables(cfg, td3.n_env, mode, W), make, A, 1.0, td3, seed)
    tape = make_cheetah_tape(cfg, proto["eval"]["n"], seed=proto["eval"]["seed"])
    if mode == "belief":
        ret = cheetah_rollout(cfg, tape, as_policy(actor, extra=lambda o, b: b[:, :1]))
    else:
        ret = history_rollout(cfg, tape, actor, W)
    np.save(Path(out) / "episodes" / f"s{seed}_{agent}.npy", ret)
    return {"seed": seed, "agent": agent, "return": float(ret.mean()), "secs": info["secs"]}


def history_rollout(cfg, tape, actor, W):
    import torch
    batch = CheetahBatch(cfg, tape.n)
    batch.reset(tape.reset_seeds, tape.z[0])
    hist, ret = np.zeros((tape.n, W, 2)), np.zeros(tape.n)
    for t in range(cfg.horizon):
        batch.z = tape.z[t].copy()
        with torch.no_grad():
            a = actor(torch.as_tensor(np.c_[batch.obs, hist.reshape(tape.n, -1)], dtype=torch.float32)).numpy()
        r, v = batch.step(np.clip(a, -1, 1), tape.eps[t], None, fixed=True)
        ret += r
        hist = np.roll(hist, -1, axis=1)
        hist[:, -1] = np.c_[v, np.where(tape.z[t] == 0, 1.0, -1.0) * v + cfg.sigma * tape.eps[t]]
    return ret


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--parts", choices=["all", "libraries"], default="all",
                    help="libraries: only the per-direction libraries and their learning check (used by A5)")
    args = ap.parse_args()
    proto = yaml.safe_load(protocol_path("x3_protocol.yaml").read_text())
    out = results_root() / ("x3_smoke" if args.smoke else "x3")
    if args.smoke:
        proto["td3"].update(total_steps=3_000, warmup=1_000, n_env=4, refresh_steps=[2_000], eval_every=10**9)
        proto["td3_end_to_end_steps"] = 3_000
        proto["seeds"] = proto["seeds"][:1]
        proto["eval"].update(n=2, gate_n=2, dev_n=2)
        proto["world"]["horizon"] = 100
        proto["velocity_model"].update(episodes=2, iterations=50)
        proto["kappa_grid"] = proto["kappa_grid"][:2]
    for d in ("models", "episodes", "done"):
        (out / d).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.parts == "libraries":
        libraries_only(proto, out, args, t0)
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        libs = [pool.submit(task_library, r, s, proto, str(out)) for s in proto["seeds"] for r in (0, 1)]
        e2e = [pool.submit(task_end_to_end, a, s, proto, str(out)) for a in proto["end_to_end"] for s in proto["seeds"]]
        lib_rows = []
        for f in as_completed(libs):
            r = f.result()
            lib_rows.append(r)
            print(f"[{time.time() - t0:5.0f}s] library regime {r['regime']} seed {r['seed']}: cases {r['cases_return']:.0f}  "
                  f"network {r['mlp_return']:.0f}", flush=True)
        rules = [pool.submit(task_rules, s, proto, str(out)) for s in proto["seeds"]]
        rows = [r for f in rules for r in f.result()]
        for f in as_completed(e2e):
            r = f.result()
            rows.append(r)
            print(f"[{time.time() - t0:5.0f}s] {r['agent']} seed {r['seed']}: return {r['return']:.0f}", flush=True)
    lib = pd.DataFrame(lib_rows)
    lib.to_csv(out / "libraries.csv", index=False)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    save_json(run_manifest(experiment="X3", smoke=args.smoke, protocol=proto, wall_seconds=time.time() - t0), out / "manifest.json")
    write_summary(out, proto, lib, runs, args.smoke)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


def libraries_only(proto, out, args, t0) -> None:
    """Train (or reuse finished) per-direction libraries and grade the learning check; resumable per library."""
    done = {p.stem: json.loads(p.read_text()) for p in (out / "done").glob("lib_r*_s*.json")}
    todo = [(r, s) for s in proto["seeds"] for r in (0, 1) if f"lib_r{r}_s{s}" not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(task_library, r, s, proto, str(out)): (r, s) for r, s in todo}
        for f in as_completed(futs):
            row = f.result()
            done[f"lib_r{row['regime']}_s{row['seed']}"] = row
            print(f"[{time.time() - t0:5.0f}s] library regime {row['regime']} seed {row['seed']}: "
                  f"cases {row['cases_return']:.0f}  network {row['mlp_return']:.0f}", flush=True)
    lib = pd.DataFrame(list(done.values())).sort_values(["seed", "regime"])
    lib.to_csv(out / "libraries.csv", index=False)
    tol = proto["criteria"]["gate_tolerance"]
    gate = bool(all(g.cases_return.mean() >= g.mlp_return.mean() - tol * abs(g.mlp_return.mean())
                    for _, g in lib.groupby("regime")))
    lines = ["# X3 libraries (per-direction case libraries and the learning check)", "",
             f"Seeds {proto['seeds']}. Learning check (direction known), case library vs network, mean over seeds: "
             + ", ".join(f"regime {g}: {x.cases_return.mean():.0f} vs {x.mlp_return.mean():.0f}" for g, x in lib.groupby("regime")),
             "", f"**Gate (case libraries within {tol:.0%} of networks, both directions): {'PASS' if gate else 'FAIL'}**"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="X3 libraries", smoke=args.smoke, protocol=proto, gate=gate,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


def write_summary(out, proto, lib, runs, smoke):
    r = runs[runs.agent != "_meta"]
    piv = r.groupby("agent")["return"].mean()
    o = piv["oracle"]
    lines = ["# X3: HalfCheetah with a hidden, switching direction", "",
             "Mean undiscounted return per 1000-step episode over seeds (higher is better), and the gap to the oracle.", "",
             "| Agent | Return | Gap to oracle |", "|---|---|---|"]
    for a in [a for a in ["oracle", "siw", "map", "avg", "mlp_belief", "single_library", "history", "none"] if a in piv.index]:
        lines.append(f"| {a} | {piv[a]:.0f} | {(o - piv[a]) / abs(o):+.1%} |")
    meta = runs[runs.agent == "_meta"]
    lines += ["", f"Velocity model R^2 (held out): {meta.velocity_r2.round(3).tolist()}; kappa chosen on development "
              f"episodes: {meta.kappa.tolist()}.",
              "Learning check (direction known): case library vs network return: "
              + ", ".join(f"regime {g}: {x.cases_return.mean():.0f} vs {x.mlp_return.mean():.0f}" for g, x in lib.groupby("regime"))]
    if not smoke:
        grade(out, proto, lib, runs, lines)
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def grade(out, proto, lib, runs, lines):
    from scipy import stats
    seeds, crit = proto["seeds"], proto["criteria"]
    rows = []
    gate = bool(all((g.cases_return.mean() >= g.mlp_return.mean() - crit["gate_tolerance"] * abs(g.mlp_return.mean()))
                    for _, g in lib.groupby("regime")))
    rows.append({"id": "gate_case_libraries_learn", "pass": gate,
                 "detail": "direction-known case library within the tolerance of a direction-known network, both directions"})

    def paired(a, b):
        d = np.array([np.load(out / "episodes" / f"s{s}_{a}.npy").mean() - np.load(out / "episodes" / f"s{s}_{b}.npy").mean()
                      for s in seeds])
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        return d.mean(), d.mean() - h, d.mean() + h

    for b in ("single_library", "avg"):
        e, lo, hi = paired("siw", b)
        rows.append({"id": f"siw_beats_{b}", "pass": bool(lo > 0), "detail": f"return difference {e:+.0f} [{lo:+.0f}, {hi:+.0f}]"})
    piv = runs[runs.agent != "_meta"].groupby("agent")["return"].mean()
    gap = (piv["oracle"] - piv["siw"]) / abs(piv["oracle"])
    rows.append({"id": "siw_gap_to_oracle", "pass": bool(gap <= crit["max_gap_to_oracle"]),
                 "detail": f"{gap:+.1%} (allowed up to {crit['max_gap_to_oracle']:.0%})"})
    rows.append({"id": "avg_below_half_of_siw", "pass": bool(piv["avg"] < crit["avg_fraction_of_siw"] * piv["siw"]),
                 "detail": f"averaging {piv['avg']:.0f} vs SIW {piv['siw']:.0f} (no control {piv['none']:.0f})"})
    for b in ("mlp_belief", "history", "map"):
        e, lo, hi = paired("siw", b)
        rows.append({"id": f"exploratory_siw_vs_{b}", "pass": None, "detail": f"{e:+.0f} [{lo:+.0f}, {hi:+.0f}]"})
    checks = pd.DataFrame(rows)
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines += ["", "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'' if c['pass'] is None else ('✓' if c['pass'] else '✗')} | {c['detail']} |"
              for _, c in checks.iterrows()]


if __name__ == "__main__":
    main()
