#!/usr/bin/env python
"""A2 development (seed 0): SIW with an information term over a horizon of H steps. Protocol: docs/decision_log.md
(Ant-world sweep outcome; this step's entry).

The one-step information term is myopic for the Ant: from a standstill one step of any gait barely changes the velocity,
so SIW never commits and stays in the four-way turn-off at sigma 5. Here the information is that of the signal
accumulated while the candidate blend is held for H steps (run_a2_ant.siw_policy_horizon: means u_i . v_bar(c), noise
sigma / sqrt(H), with a model of the mean velocity over the next H steps). For each world (sigma in {1, 5} x stakes in
{equal, -x costly}) and each H in {1, 5, 10, 20}, kappa is chosen on development episodes; then (H, kappa) are chosen
jointly on development episodes ('siw_auto'). Scored on the 20-episode test tape with the seed-0 libraries, next to
MAP, cost-sensitive MAP, the stakes blend, averaging and the oracle.

Usage:  python scripts/explore_a2_horizon.py [--workers 3]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml

from protorl.utils import run_manifest, save_json

HS = [1, 5, 10, 20]
KAPPAS = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
WORLDS = {"s1_equal": (1.0, [1.0, 1.0, 1.0, 1.0]), "s1_costly": (1.0, [1.0, 8.0, 1.0, 1.0]),
          "s5_equal": (5.0, [1.0, 1.0, 1.0, 1.0]), "s5_costly": (5.0, [1.0, 8.0, 1.0, 1.0])}
LIBDIR = ROOT / "results" / "a2_dev"


def task(world: str, proto: dict, out: str) -> list[dict]:
    import torch
    from protorl.benchmarks.ant_dir import ant_rollout, make_ant_tape
    from run_a2_ant import (fit_horizon_velocity_model, fixed_rules, library_actions, load_libraries,
                            siw_policy_horizon, world as make_world)
    torch.set_num_threads(1)
    p = copy.deepcopy(proto)
    sigma, ww = WORLDS[world]
    p["world"].update(sigma=sigma, wrong_way=ww)
    cfg = make_world(p)
    sym = make_world(p, wrong_way=(1.0,) * cfg.R)
    libs = load_libraries(p, 0, str(LIBDIR))
    oracle_pol = lambda o, b, z: library_actions(libs, o)[np.arange(len(o)), z]
    dev = make_ant_tape(cfg, p["eval"]["dev_n"], seed=p["eval"]["dev_seed"])
    tape = make_ant_tape(cfg, p["eval"]["n"], seed=p["eval"]["seed"])
    o_dev = ant_rollout(sym, dev, oracle_pol, oracle=True).mean()
    rows, best = [], None
    for H in HS:
        vm, r2 = fit_horizon_velocity_model(cfg, libs, 0, p, H)
        gaps = [(o_dev - ant_rollout(sym, dev, siw_policy_horizon(libs, vm, sym, kap, H, n_grid=p["siw_grid"])).mean()) / abs(o_dev)
                for kap in KAPPAS]
        kap = KAPPAS[int(np.argmin(gaps))]
        ret = ant_rollout(cfg, tape, siw_policy_horizon(libs, vm, cfg, kap, H, n_grid=p["siw_grid"])).mean()
        rows.append({"world": world, "agent": f"siw_H{H}", "H": H, "kappa": kap, "dev_gap": float(min(gaps)),
                     "velocity_r2": r2, "return": float(ret)})
        if best is None or min(gaps) < best[0]:
            best = (min(gaps), H, ret, kap)
    rows.append({"world": world, "agent": "siw_auto", "H": best[1], "kappa": best[3], "dev_gap": float(best[0]), "return": float(best[2])})
    for name, pol in fixed_rules(libs, cfg).items():
        if name != "none":
            rows.append({"world": world, "agent": name, "return": float(ant_rollout(cfg, tape, pol).mean())})
    rows.append({"world": world, "agent": "oracle", "return": float(ant_rollout(cfg, tape, oracle_pol, oracle=True).mean())})
    (Path(out) / f"{world}.json").write_text(json.dumps(rows))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    proto = yaml.safe_load(open(ROOT / "configs" / "a2_ant_protocol.yaml"))
    out = ROOT / "results" / "a2_horizon_explore"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    todo = [w for w in WORLDS if not (out / f"{w}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed({pool.submit(task, w, proto, str(out)): w for w in todo}):
            print(f"[{time.time() - t0:5.0f}s] {f.result()[0]['world']} done", flush=True)
    df = pd.DataFrame([r for w in WORLDS for r in json.loads((out / f"{w}.json").read_text())])
    df.to_csv(out / "results.csv", index=False)
    piv = df.pivot_table(index="world", columns="agent", values="return").reindex(list(WORLDS))
    sel = df[df.agent.str.startswith("siw")][["world", "agent", "H", "kappa", "dev_gap"]]
    lines = ["# A2 development: SIW with information over a horizon of H steps (Ant, seed-0 libraries, 20 test episodes)", "",
             "```", piv.round(0).to_string(), "```", "", "Chosen kappa and development gap per H", "", "```",
             sel.round(3).to_string(index=False), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="A2 horizon information", hs=HS, kappas=KAPPAS, worlds=WORLDS,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
