#!/usr/bin/env python
"""X1: Pendulum with a hidden, switching actuator -- a nonlinear benchmark for per-regime case libraries + SIW.
Protocol: configs/x1_protocol.yaml.

Worlds (src/protorl/benchmarks/pendulum_switch.py): P-E, actuator gains (1, -1), a mirror world; P-U, gains (1, -0.5),
unequal stakes. Every learner is TD3 (src/protorl/agents/td3_vec.py) with the same budget per policy.
  case libraries     one library of K real cases per regime (similarity in a learned projection, as ProtoHedge),
                     trained with that regime known (gate: within 10% of a
                     regime-known network), then combined under the hidden regime through the exact belief by
                     siw (stakes k_i ~ g_i^2, information term of the LQ-equivalent world, kappa = 12 kappa_crit),
                     avg, map; oracle uses the true regime
  mlp_belief         a network on (observation, belief), trained end-to-end under the hidden regime
  single_library     ProtoSAC-style: one library of 2K cases on (observation, belief), same projected similarity,
                     trained end-to-end
  history            a network on the last W observations and torques, no tracker, trained end-to-end
Scored on a shared tape (N episodes, horizon 200): discounted cost, and the gap to the oracle.

Usage:  python scripts/run_x1_pendulum.py [--workers 2] [--smoke]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml

from protorl.benchmarks.pendulum_switch import (A_MAX, PendulumSwitch, make_pendulum_tape, pendulum_filter_update,
                                                pendulum_rollout)
from protorl.utils import run_manifest, save_json

OBS_MEAN, OBS_STD = np.array([0.0, 0.0, 0.0]), np.array([0.7, 0.7, 4.0])


def as_policy(actor, with_belief: bool = False):
    """A NumPy policy (obs, b) -> torque from a torch actor on the observation (and the belief P(regime 0))."""
    import torch

    def pol(o, b):
        x = np.c_[o, b[:, :1]] if with_belief else o
        with torch.no_grad():
            return actor(torch.as_tensor(x, dtype=torch.float32))[:, 0].numpy()
    return pol


# ------------------------------------------------------------------ environments as TD3 callables
def fixed_regime_env(env: PendulumSwitch, regime: int):
    def reset(n, rng):
        return {"th": rng.uniform(-np.pi, np.pi, n), "thdot": rng.uniform(-1, 1, n)}

    def observe(s):
        return env.observe(s["th"], s["thdot"])

    def step(s, a, rng):
        th, thdot, c = env.step(s["th"], s["thdot"], a[:, 0], np.full(len(a), regime), rng.normal(0, 1, len(a)))
        return {"th": th, "thdot": thdot}, c
    return reset, observe, step


def hidden_regime_env(env: PendulumSwitch, kind: str, W: int = 8):
    """kind: 'belief' -> (obs, P(regime 0)); 'history' -> last W (obs, torque) frames, no tracker."""
    def reset(n, rng):
        s = {"th": rng.uniform(-np.pi, np.pi, n), "thdot": rng.uniform(-1, 1, n), "z": rng.integers(0, env.R, n),
             "b": np.full((n, env.R), 1.0 / env.R)}
        if kind == "history":
            s["frames"] = np.zeros((n, W, 4))
            s["frames"][:, -1, :3] = env.observe(s["th"], s["thdot"])
        return s

    def observe(s):
        if kind == "belief":
            return np.c_[env.observe(s["th"], s["thdot"]), s["b"][:, :1]]
        return s["frames"].reshape(len(s["th"]), -1)

    def step(s, a, rng):
        u = a[:, 0]
        th, thdot, c = env.step(s["th"], s["thdot"], u, s["z"], rng.normal(0, 1, len(u)))
        b = pendulum_filter_update(env, s["b"], s["th"], s["thdot"], u, thdot)
        z = np.where(rng.random(len(u)) < env.stay, s["z"], 1 - s["z"])
        out = {"th": th, "thdot": thdot, "z": z, "b": b}
        if kind == "history":
            f = np.roll(s["frames"], -1, axis=1)
            f[:, -2, 3] = u                                      # the torque that led to the newest observation
            f[:, -1] = np.r_["1", env.observe(th, thdot), np.zeros((len(u), 1))]
            out["frames"] = f
        return out, c
    return reset, observe, step


# ------------------------------------------------------------------ tasks
def task_library(gain: float, seed: int, proto: dict, out: str) -> dict:
    """A regime-known case library (and, for the gate, a regime-known network) for one actuator gain."""
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy, VecTD3Config, train_td3_vec
    torch.set_num_threads(1)
    env = PendulumSwitch(name="lib", gains=(gain, gain))
    cfg = VecTD3Config(**proto["td3"])
    K = proto["cases_per_regime"]

    def make_cases(O):
        z = (O - OBS_MEAN) / OBS_STD
        return ProjectedCasePolicy(O[extract_medoids(z, K, seed=seed)], A_MAX, tau=proto["tau"], mean=OBS_MEAN, std=OBS_STD)

    row = {"gain": gain, "seed": seed}
    tape = make_pendulum_tape(env, proto["eval"]["gate_n"], seed=proto["eval"]["gate_seed"], regime=0)
    for kind, make in (("cases", make_cases), ("mlp", lambda O: MLPPolicy(3, 1, A_MAX, mean=OBS_MEAN, std=OBS_STD))):
        actor, info = train_td3_vec(*fixed_regime_env(env, 0), make, 1, A_MAX, cfg if kind == "cases" else
                                    replace(cfg, refresh_steps=()), seed)
        row[f"{kind}_cost"] = float(pendulum_rollout(env, tape, as_policy(actor)).mean())
        row[f"{kind}_secs"] = info["secs"]
        if kind == "cases":
            torch.save(actor.state_dict(), Path(out) / "models" / f"lib_g{gain:+g}_s{seed}.pt")
            np.save(Path(out) / "models" / f"lib_g{gain:+g}_s{seed}_cases.npy", actor.cases.numpy())
    return row


def load_library(gain: float, seed: int, proto: dict, out: str):
    import torch
    from protorl.agents.td3_vec import ProjectedCasePolicy
    cases = np.load(Path(out) / "models" / f"lib_g{gain:+g}_s{seed}_cases.npy")
    pol = ProjectedCasePolicy(cases, A_MAX, tau=proto["tau"], mean=OBS_MEAN, std=OBS_STD)
    pol.load_state_dict(torch.load(Path(out) / "models" / f"lib_g{gain:+g}_s{seed}.pt"))
    return pol


def task_rules(world: dict, seed: int, proto: dict, out: str) -> list[dict]:
    """Per-regime libraries combined under the hidden regime: siw, avg, map, oracle."""
    import torch
    from protorl.actors.rules import siw_weights
    from run_b1_learned_libraries import kappa_crit
    torch.set_num_threads(1)
    env = PendulumSwitch(name=world["name"], gains=tuple(world["gains"]), stay=world["stay"], sigma=world["sigma"])
    libs = [load_library(g, seed, proto, out) for g in env.gains]
    info_env = env.lq_equivalent()
    k = 0.1 * np.asarray(env.g_eff) ** 2 + 0.001          # stakes: next-step cost curvature in the torque (LQ: h g^2 + rho)
    kappa = proto["nu"] * kappa_crit(info_env)
    tape = make_pendulum_tape(env, proto["eval"]["n"], seed=proto["eval"]["seed"])

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return np.stack([lib(t)[:, 0].numpy() for lib in libs], 1)

    def siw(o, b):
        m = mus(o)
        c = siw_weights(m, b, k, info_env, kappa=kappa)
        return c * m[:, 0] + (1 - c) * m[:, 1]

    rules = {"siw": siw, "avg": lambda o, b: (b * mus(o)).sum(1),
             "map": lambda o, b: mus(o)[np.arange(len(o)), b.argmax(1)],
             "none": lambda o, b: np.zeros(len(o))}
    costs = {r: pendulum_rollout(env, tape, f) for r, f in rules.items()}
    costs["oracle"] = pendulum_rollout(env, tape, lambda o, b, z: mus(o)[np.arange(len(o)), z], oracle=True)
    for r, c in costs.items():
        np.save(Path(out) / "episodes" / f"{env.name}_s{seed}_{r}.npy", c)
    return [{"world": env.name, "seed": seed, "agent": r, "cost": float(c.mean())} for r, c in costs.items()]


def task_end_to_end(world: dict, agent: str, seed: int, proto: dict, out: str) -> dict:
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.td3_vec import MLPPolicy, ProjectedCasePolicy, VecTD3Config, train_td3_vec
    torch.set_num_threads(1)
    env = PendulumSwitch(name=world["name"], gains=tuple(world["gains"]), stay=world["stay"], sigma=world["sigma"])
    e2e = proto["td3_end_to_end_steps"]
    cfg = VecTD3Config(**{**proto["td3"], "total_steps": e2e,
                          "refresh_steps": tuple(int(e2e * f) for f in (0.25, 0.5, 0.75))})
    W = proto["history_window"]
    kind = "history" if agent == "history" else "belief"
    if agent == "mlp_belief":
        make = lambda O: MLPPolicy(4, 1, A_MAX, mean=np.r_[OBS_MEAN, 0.5], std=np.r_[OBS_STD, 0.5])
        cfg = replace(cfg, refresh_steps=())
    elif agent == "single_library":
        mean, std = np.r_[OBS_MEAN, 0.5], np.r_[OBS_STD, 0.5]
        make = lambda O: ProjectedCasePolicy(O[extract_medoids((O - mean) / std, 2 * proto["cases_per_regime"], seed=seed)],
                                             A_MAX, tau=proto["tau"], mean=mean, std=std)
    else:
        d = 4 * W
        make = lambda O: MLPPolicy(d, 1, A_MAX, mean=np.tile(np.r_[OBS_MEAN, 0.0], W), std=np.tile(np.r_[OBS_STD, 1.0], W))
        cfg = replace(cfg, refresh_steps=())
    actor, info = train_td3_vec(*hidden_regime_env(env, kind, W), make, 1, A_MAX, cfg, seed)
    tape = make_pendulum_tape(env, proto["eval"]["n"], seed=proto["eval"]["seed"])
    if kind == "belief":
        cost = pendulum_rollout(env, tape, as_policy(actor, with_belief=True))
    else:
        cost = history_rollout(env, tape, actor, W)
    np.save(Path(out) / "episodes" / f"{env.name}_s{seed}_{agent}.npy", cost)
    return {"world": env.name, "seed": seed, "agent": agent, "cost": float(cost.mean()), "secs": info["secs"]}


def history_rollout(env, tape, actor, W):
    import torch
    th, thdot = tape.th0.copy(), tape.thdot0.copy()
    frames = np.zeros((tape.n, W, 4))
    frames[:, -1, :3] = env.observe(th, thdot)
    cost, disc = np.zeros(tape.n), 1.0
    for t in range(env.horizon):
        with torch.no_grad():
            u = actor(torch.as_tensor(frames.reshape(tape.n, -1), dtype=torch.float32))[:, 0].numpy()
        th, thdot, c = env.step(th, thdot, u, tape.z[t], tape.eps[t])
        cost += disc * c
        disc *= env.gamma
        frames = np.roll(frames, -1, axis=1)
        frames[:, -2, 3] = u
        frames[:, -1] = np.c_[env.observe(th, thdot), np.zeros(tape.n)]
    return cost


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    proto = yaml.safe_load((ROOT / "configs" / "x1_protocol.yaml").read_text())
    out = ROOT / "results" / ("x1_smoke" if args.smoke else "x1")
    if args.smoke:
        proto["td3"].update(total_steps=4_000, warmup=1_000, eval_every=10**9, refresh_steps=[2_000])
        proto["td3_end_to_end_steps"] = 4_000
        proto["seeds"] = proto["seeds"][:1]
        proto["eval"].update(n=50, gate_n=50)
    for d in ("models", "episodes"):
        (out / d).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gains = sorted({g for w in proto["worlds"] for g in w["gains"]})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        libs = [pool.submit(task_library, g, s, proto, str(out)) for g in gains for s in proto["seeds"]]
        e2e = [pool.submit(task_end_to_end, w, a, s, proto, str(out)) for w in proto["worlds"]
               for a in proto["end_to_end"] for s in proto["seeds"]]
        lib_rows = []
        for f in as_completed(libs):
            r = f.result()
            lib_rows.append(r)
            print(f"[{time.time() - t0:5.0f}s] library gain {r['gain']:+g} seed {r['seed']}: cases {r['cases_cost']:.1f}  "
                  f"network {r['mlp_cost']:.1f}", flush=True)
        rules = [pool.submit(task_rules, w, s, proto, str(out)) for w in proto["worlds"] for s in proto["seeds"]]
        rows = [r for f in rules for r in f.result()]
        for f in as_completed(e2e):
            r = f.result()
            rows.append(r)
            print(f"[{time.time() - t0:5.0f}s] {r['world']} {r['agent']} seed {r['seed']}: cost {r['cost']:.1f}", flush=True)
    lib = pd.DataFrame(lib_rows)
    lib.to_csv(out / "libraries.csv", index=False)
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    save_json(run_manifest(experiment="X1", smoke=args.smoke, protocol=proto, wall_seconds=time.time() - t0), out / "manifest.json")
    write_summary(out, proto, lib, runs, args.smoke)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


def write_summary(out, proto, lib, runs, smoke):
    piv = runs.pivot_table(index="agent", columns="world", values="cost", aggfunc="mean")
    gap = (piv - piv.loc["oracle"]) / piv.loc["oracle"]
    lines = ["# X1: Pendulum with a hidden, switching actuator", "",
             "Mean discounted cost over seeds (lower is better) and the gap to the regime-known oracle.", "",
             "| Agent | " + " | ".join(f"{w} cost | {w} gap" for w in piv.columns) + " |", "|---|" + "---|---|" * len(piv.columns)]
    order = ["oracle", "siw", "map", "avg", "mlp_belief", "single_library", "history", "none"]
    for a in [a for a in order if a in piv.index]:
        lines.append(f"| {a} | " + " | ".join(f"{piv.loc[a, w]:.1f} | {gap.loc[a, w]:+.1%}" for w in piv.columns) + " |")
    g = lib.assign(gap=(lib.cases_cost - lib.mlp_cost) / lib.mlp_cost)
    lines += ["", "Learning check (regime known): case library vs network, mean over seeds: "
              + ", ".join(f"gain {k:+g}: {v:+.1%}" for k, v in g.groupby("gain").gap.mean().items())]
    if not smoke:
        lines += ["", "Pre-registered checks: see predictions_check.csv"]
        grade(out, proto, lib, runs, lines)
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def grade(out, proto, lib, runs, lines):
    seeds = proto["seeds"]
    crit = proto["criteria"]
    rows = []
    g = (lib.cases_cost - lib.mlp_cost) / lib.mlp_cost
    gate = bool((lib.assign(g=g).groupby("gain").g.mean() <= crit["gate_tolerance"]).all())
    rows.append({"id": "gate_case_libraries_learn", "pass": gate,
                 "detail": "regime-known case library within the tolerance of a regime-known network for every gain"})

    from scipy import stats

    def paired(world, a, b):
        """Mean over seeds of the relative cost difference (a - b) / b on the shared tape, with a 95% t-interval."""
        d = np.array([(np.load(out / "episodes" / f"{world}_s{s}_{a}.npy").mean()
                       - np.load(out / "episodes" / f"{world}_s{s}_{b}.npy").mean())
                      / np.load(out / "episodes" / f"{world}_s{s}_{b}.npy").mean() for s in seeds])
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        return d.mean(), d.mean() - h, d.mean() + h

    piv = runs.pivot_table(index=["world", "agent"], values="cost", aggfunc="mean").cost
    for w in [x["name"] for x in proto["worlds"]]:
        rows.append({"id": f"{w}_avg_trapped", "pass": bool(piv[(w, "avg")] >= crit["trap_fraction"] * piv[(w, "none")]),
                     "detail": f"averaging {piv[(w, 'avg')]:.1f} vs no control {piv[(w, 'none')]:.1f}"})
        for b in ("single_library", "avg"):
            e, lo, hi = paired(w, "siw", b)
            rows.append({"id": f"{w}_siw_beats_{b}", "pass": bool(hi < 0),
                         "detail": f"SIW minus {b}: {e:+.1%} [{lo:+.1%}, {hi:+.1%}] of {b}'s cost"})
        e, lo, hi = paired(w, "siw", "oracle")
        rows.append({"id": f"{w}_siw_gap_to_oracle", "pass": bool(e <= crit["max_gap_to_oracle"]),
                     "detail": f"{e:+.1%} [{lo:+.1%}, {hi:+.1%}] (allowed up to {crit['max_gap_to_oracle']:+.0%})"})
        for b in ("mlp_belief", "history", "map"):                                    # exploratory
            e, lo, hi = paired(w, "siw", b)
            rows.append({"id": f"exploratory_{w}_siw_vs_{b}", "pass": None, "detail": f"{e:+.1%} [{lo:+.1%}, {hi:+.1%}]"})
    e, lo, hi = paired("P-U", "siw", "map")
    rows.append({"id": "P-U_siw_beats_map", "pass": bool(hi < 0),
                 "detail": f"SIW minus MAP {e:+.1%} [{lo:+.1%}, {hi:+.1%}] (unequal stakes)"})
    checks = pd.DataFrame(rows)
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines += ["", "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'' if c['pass'] is None else ('✓' if c['pass'] else '✗')} | {c['detail']} |"
              for _, c in checks.iterrows()]


if __name__ == "__main__":
    main()
