#!/usr/bin/env python
"""X1b: where do SIW's stakes and information terms matter on Pendulum? A tracker-noise sweep with X1's libraries.
Protocol: docs/decision_log.md (X1b pre-registration).

X1's per-regime case libraries (seeds 0-4, frozen) are combined under the hidden regime by SIW, MAP, averaging and
stakes weighting without the information term, while the tracker reads the angular velocity with extra measurement
noise sigma_obs (the dynamics are unchanged). More noise means slower identification, the condition under which the
theory says MAP's stakes blindness (P1) and the information term (P6) should matter. Scored on X1's tape.

Usage:  python scripts/run_x1b_noise_sweep.py [--workers 2]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from protorl.benchmarks.pendulum_switch import PendulumSwitch, make_pendulum_tape, pendulum_rollout
from protorl.utils import run_manifest, save_json

SIGMA_OBS = [0.0, 0.25, 0.5, 1.0]
RULES = ["siw", "map", "avg", "stakes", "oracle"]


def load_library(gain: float, seed: int, tau: float, x1: Path):
    """X1's saved library (saved when case actions were stored as a vector; reshaped to the current (K, 1) layout)."""
    import torch
    from protorl.agents.td3_vec import ProjectedCasePolicy
    from run_x1_pendulum import OBS_MEAN, OBS_STD
    from protorl.benchmarks.pendulum_switch import A_MAX
    cases = np.load(x1 / "models" / f"lib_g{gain:+g}_s{seed}_cases.npy")
    pol = ProjectedCasePolicy(cases, A_MAX, tau=tau, mean=OBS_MEAN, std=OBS_STD)
    sd = torch.load(x1 / "models" / f"lib_g{gain:+g}_s{seed}.pt")
    sd["theta"] = sd["theta"].reshape(-1, 1)
    pol.load_state_dict(sd)
    return pol


def task(world: dict, sigma_obs: float, seed: int, proto: dict) -> list[dict]:
    import torch
    from protorl.actors.rules import siw_weights
    from run_b1_learned_libraries import kappa_crit
    torch.set_num_threads(1)
    env = PendulumSwitch(name=world["name"], gains=tuple(world["gains"]), stay=world["stay"], sigma=world["sigma"],
                         sigma_obs=sigma_obs)
    libs = [load_library(g, seed, proto["tau"], ROOT / "results" / "x1") for g in env.gains]
    info_env = env.lq_equivalent()
    k = 0.1 * np.asarray(env.g_eff) ** 2 + 0.001
    kappa = proto["nu"] * kappa_crit(info_env)
    tape = make_pendulum_tape(env, proto["eval"]["n"], seed=proto["eval"]["seed"])

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return np.stack([lib(t)[:, 0].numpy() for lib in libs], 1)

    def blend(c, m):
        return c * m[:, 0] + (1 - c) * m[:, 1]

    def siw(o, b):
        m = mus(o)
        return blend(siw_weights(m, b, k, info_env, kappa=kappa), m)

    def stakes(o, b):
        m = mus(o)
        bk = b * k
        return blend(bk[:, 0] / bk.sum(1), m)

    pols = {"siw": siw, "map": lambda o, b: mus(o)[np.arange(len(o)), b.argmax(1)],
            "avg": lambda o, b: (b * mus(o)).sum(1), "stakes": stakes}
    rows = [{"world": env.name, "sigma_obs": sigma_obs, "seed": seed, "rule": r,
             "cost": float(pendulum_rollout(env, tape, p).mean())} for r, p in pols.items()]
    oracle = pendulum_rollout(env, tape, lambda o, b, z: mus(o)[np.arange(len(o)), z], oracle=True)
    rows.append({"world": env.name, "sigma_obs": sigma_obs, "seed": seed, "rule": "oracle", "cost": float(oracle.mean())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    proto = yaml.safe_load((ROOT / "configs" / "x1_protocol.yaml").read_text())
    out = ROOT / "results" / "x1b"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(task, w, so, s, proto) for w in proto["worlds"] for so in SIGMA_OBS for s in proto["seeds"]]
        rows = [r for f in futs for r in f.result()]
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    piv = runs.pivot_table(index=["world", "sigma_obs", "seed"], columns="rule", values="cost")
    rel = lambda a, b: (piv[a] - piv[b]) / piv[b]

    def ci(x):
        x = np.asarray(x)
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean(), x.mean() - h, x.mean() + h

    tab = []
    for (w, so), g in piv.groupby(level=["world", "sigma_obs"]):
        r = {"world": w, "sigma_obs": so}
        for a in ("map", "avg", "stakes"):
            r[f"siw_vs_{a}"] = ci(((g["siw"] - g[a]) / g[a]).values)
        r["siw_gap_oracle"] = ci(((g["siw"] - g["oracle"]) / g["oracle"]).values)
        r["map_gap_oracle"] = ci(((g["map"] - g["oracle"]) / g["oracle"]).values)
        tab.append(r)
    tab = pd.DataFrame(tab)
    fmt = lambda t: f"{t[0]:+.1%} [{t[1]:+.1%}, {t[2]:+.1%}]"
    pu, pe = tab[tab.world == "P-U"].set_index("sigma_obs"), tab[tab.world == "P-E"].set_index("sigma_obs")
    checks = [
        {"id": "P-U_siw_beats_map_when_noisy", "pass": bool(pu.loc[1.0, "siw_vs_map"][2] < 0),
         "detail": f"SIW minus MAP at sigma_obs 1.0: {fmt(pu.loc[1.0, 'siw_vs_map'])}"},
        {"id": "P-U_advantage_grows_with_noise", "pass": bool(pu.loc[1.0, "siw_vs_map"][0] < pu.loc[0.0, "siw_vs_map"][0]),
         "detail": f"SIW minus MAP: sigma_obs 0 {fmt(pu.loc[0.0, 'siw_vs_map'])} -> 1.0 {fmt(pu.loc[1.0, 'siw_vs_map'])}"},
        {"id": "P-E_siw_close_to_map", "pass": bool(all(abs(pe.loc[so, "siw_vs_map"][0]) <= 0.02 for so in SIGMA_OBS)),
         "detail": "; ".join(f"{so:g}: {fmt(pe.loc[so, 'siw_vs_map'])}" for so in SIGMA_OBS)},
        {"id": "P-E_stakes_worse_than_siw_when_noisy", "pass": bool(all(pe.loc[so, "siw_vs_stakes"][2] < 0 for so in (0.5, 1.0))),
         "detail": "; ".join(f"{so:g}: {fmt(pe.loc[so, 'siw_vs_stakes'])}" for so in (0.5, 1.0))},
    ]
    checks = pd.DataFrame(checks)
    checks.to_csv(out / "predictions_check.csv", index=False)
    save_json(run_manifest(experiment="X1b", sigma_obs=SIGMA_OBS, wall_seconds=time.time() - t0), out / "manifest.json")
    lines = ["# X1b: tracker-noise sweep on Pendulum (X1's libraries, frozen)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "Relative cost differences (mean over 5 seeds, 95% t-interval); negative = SIW cheaper.", "",
              "| World | sigma_obs | SIW vs MAP | SIW vs stakes | SIW vs averaging | SIW gap to oracle | MAP gap to oracle |",
              "|---|---|---|---|---|---|---|"]
    for _, r in tab.iterrows():
        lines.append(f"| {r.world} | {r.sigma_obs:g} | {fmt(r.siw_vs_map)} | {fmt(r.siw_vs_stakes)} | {fmt(r.siw_vs_avg)} | "
                     f"{fmt(r.siw_gap_oracle)} | {fmt(r.map_gap_oracle)} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
