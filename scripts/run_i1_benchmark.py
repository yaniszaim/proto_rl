#!/usr/bin/env python
"""Experiment I1: build the benchmark cells, calibrate them, and compute their answer keys.

For every factorial cell (AS/AO/XS/XO x E/U, see configs/i1_cells.yaml):
  1. Calibration (fast proxies). For each sigma on a grid: the regime-known oracle cost
     (clipped Riccati) and the cost and switch-detection delay of MAP routing over ideal
     libraries (a close, cheap proxy for the Bayes-optimal agent). Choose the sigma whose proxy
     gap lies in [10%, 60%] of the oracle cost and whose detection delay lies in [3, 15] steps,
     closest to the centre of that box; otherwise flag the cell as a boundary case.
  2. Answer keys at the frozen sigma, all on one shared scenario tape per cell:
       - no control (a = 0)
       - regime-known oracle (clipped Riccati), validated by the constrained DP
       - Bayes-optimal agent: belief DP (base grid), greedy policy scored by Monte Carlo
       - accuracy check: Bayes on a refined grid (every grid dimension finer)
Development cells (dev_*) skip calibration and keep the proposal's parameters.

Outputs: results/i1/{answer_key.csv, calibration.csv, SUMMARY.md, manifest.json} and
configs/i1_cells_frozen.yaml (the frozen cell definitions used by every later experiment).

Usage:  python scripts/run_i1_benchmark.py [--quick] [--workers 8] [--cells AO-E XO-U ...]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml

from protorl.actors import FrozenLibraryPolicy
from protorl.envs import load_cells
from protorl.eval import make_tape, paired, rollout
from protorl.references import solve_belief_dp, solve_mode_dp, solve_regime_known
from protorl.utils import run_manifest, save_json

SIGMA_GRID = [0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
GAP_BOX, DELAY_BOX = (0.10, 0.60), (3.0, 15.0)
CALIB_TAPE_SEED, EVAL_TAPE_SEED = 10_000, 10_001

FULL = dict(n_calib=2000, n_eval=4000, mode=dict(nx=401, na=201, ne=16),
            base=dict(nx=201, n_belief=51, na=41, ne=12), fine=dict(nx=301, n_belief=81, na=61, ne=16))
QUICK = dict(n_calib=300, n_eval=400, mode=dict(nx=121, na=41, ne=8),
             base=dict(nx=61, n_belief=21, na=21, ne=8), fine=dict(nx=81, n_belief=31, na=25, ne=10))


def labels(name: str) -> dict:
    if name.startswith("dev_"):
        return {"identification": "dev", "direction": "dev", "stakes": "dev"}
    ident = {"A": "action-dependent", "X": "exogenous"}[name[0]]
    direction = {"S": "same", "O": "opposite"}[name[1]]
    stakes = {"E": "equal", "U": "unequal"}[name[3]]
    return {"identification": ident, "direction": direction, "stakes": stakes}


def calibrate(env, cfg) -> tuple[float, str, list[dict]]:
    rows = []
    for sigma in SIGMA_GRID:
        e = env.replace(sigma=sigma)
        sol = solve_regime_known(e)
        tape = make_tape(e, cfg["n_calib"], seed=CALIB_TAPE_SEED)
        orc = rollout(e, tape, sol.policy(), oracle=True, track_delays=False)
        mp = rollout(e, tape, FrozenLibraryPolicy(sol, "map"))
        gap = (mp.mean - orc.mean) / orc.mean
        rows.append({"cell": env.name, "sigma": sigma, "oracle_mean": orc.mean, "map_mean": mp.mean,
                     "gap_proxy": gap, "delay_proxy": mp.mean_delay, "miss_rate_proxy": mp.miss_rate})
    df = pd.DataFrame(rows)
    inside = df[(df.gap_proxy.between(*GAP_BOX)) & (df.delay_proxy.between(*DELAY_BOX))]
    centre_gap, centre_delay = np.mean(GAP_BOX), np.mean(DELAY_BOX)
    score = lambda d: ((d.gap_proxy - centre_gap) / 0.15) ** 2 + ((d.delay_proxy - centre_delay) / 6.0) ** 2
    if len(inside):
        best, flag = inside.loc[score(inside).idxmin()], "calibrated"
    else:
        gap_out = np.maximum(0, GAP_BOX[0] - df.gap_proxy) + np.maximum(0, df.gap_proxy - GAP_BOX[1])
        delay_out = (np.maximum(0, DELAY_BOX[0] - df.delay_proxy) + np.maximum(0, df.delay_proxy - DELAY_BOX[1])) / 10
        best, flag = df.loc[(gap_out / 0.1 + delay_out).idxmin()], "boundary"
    for r in rows:
        r["selected"] = bool(r["sigma"] == best.sigma)
    return float(best.sigma), flag, rows


def answer_key(env, cfg) -> dict:
    t0 = time.time()
    tape = make_tape(env, cfg["n_eval"], seed=EVAL_TAPE_SEED)
    out = {"cell": env.name, "description": env.description, **labels(env.name),
           "g0": env.g[0], "g1": env.g[1], "d0": env.d[0], "d1": env.d[1], "h0": env.h[0], "h1": env.h[1],
           "sigma": env.sigma, "k0": env.stakes[0], "k1": env.stakes[1], "eval_tape_seed": EVAL_TAPE_SEED,
           "n_eval": cfg["n_eval"]}

    none = rollout(env, tape, FrozenLibraryPolicy(solve_regime_known(env), "none"), track_delays=False)
    out.update(no_control_mean=none.mean, no_control_se=none.se)

    ric = solve_regime_known(env)
    orc = rollout(env, tape, ric.policy(), oracle=True, track_delays=False)
    mdp = solve_mode_dp(env, xmax=5.0, **cfg["mode"])
    orc_dp = rollout(env, tape, mdp.policy(), oracle=True, track_delays=False)
    diff, diff_se = paired(orc.costs, orc_dp.costs)
    out.update(oracle_mean=orc.mean, oracle_se=orc.se, oracle_saturation=orc.saturation,
               oracle_dp_mean=orc_dp.mean, oracle_riccati_minus_dp=diff, oracle_riccati_minus_dp_se=diff_se)

    base = solve_belief_dp(env, xmax=5.0, **cfg["base"])
    bay = rollout(env, tape, base.policy())
    out.update(bayes_mean=bay.mean, bayes_se=bay.se, bayes_grid_value=base.grid_value(),
               bayes_detection_delay=bay.mean_delay, bayes_miss_rate=bay.miss_rate,
               bayes_belief_entropy=bay.belief_entropy, bayes_dp_secs=base.secs)

    fine = solve_belief_dp(env, xmax=5.0, **cfg["fine"])
    bay_f = rollout(env, tape, fine.policy(), track_delays=False)
    cd, cd_se = paired(bay_f.costs, bay.costs)
    out.update(bayes_fine_mean=bay_f.mean, bayes_fine_grid_value=fine.grid_value(),
               conv_grid_rel_diff=abs(fine.grid_value() - base.grid_value()) / fine.grid_value(),
               conv_mc_fine_minus_base=cd, conv_mc_fine_minus_base_se=cd_se, bayes_fine_dp_secs=fine.secs)

    out["gap_bayes_vs_oracle"] = (bay.mean - orc.mean) / orc.mean
    out["value_of_belief"] = (none.mean - bay.mean) / none.mean
    out["secs"] = time.time() - t0
    return out


def run_cell(env, cfg) -> tuple[dict, list[dict]]:
    calib_rows, flag = [], "fixed (development cell)"
    if not env.name.startswith("dev_"):
        sigma, flag, calib_rows = calibrate(env, cfg)
        env = env.replace(sigma=sigma)
    row = answer_key(env, cfg)
    row["calibration"] = flag
    return row, calib_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny grids and tapes (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "i1"))
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = load_cells(ROOT / "configs" / "i1_cells.yaml")
    if args.cells:
        cells = {k: v for k, v in cells.items() if k in args.cells}

    t0 = time.time()
    rows, calib = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_cell, env, cfg): name for name, env in cells.items()}
        for fut in as_completed(futures):
            row, crow = fut.result()
            rows.append(row)
            calib.extend(crow)
            print(f"[{time.time() - t0:7.1f}s] {row['cell']:9s} sigma={row['sigma']:.3f} ({row['calibration']}) "
                  f"oracle={row['oracle_mean']:.3f} bayes={row['bayes_mean']:.3f} "
                  f"gap={row['gap_bayes_vs_oracle']:.1%} delay={row['bayes_detection_delay']:.1f} "
                  f"grid-conv={row['conv_grid_rel_diff']:.2%}", flush=True)

    order = list(cells)
    df = pd.DataFrame(rows).set_index("cell").loc[order].reset_index()
    df.to_csv(out_dir / "answer_key.csv", index=False)
    if calib:
        pd.DataFrame(calib).to_csv(out_dir / "calibration.csv", index=False)

    frozen = {"note": "Frozen by scripts/run_i1_benchmark.py. Do not edit after method comparisons start.",
              "defaults": yaml.safe_load((ROOT / "configs" / "i1_cells.yaml").read_text())["defaults"],
              "cells": {}}
    for name, env in cells.items():
        r = df[df.cell == name].iloc[0]
        frozen["cells"][name] = {"g": list(env.g), "d": list(env.d), "h": [float(r.h0), float(r.h1)],
                                 "sigma": float(r.sigma), "description": env.description,
                                 "calibration": r.calibration}
    if not args.quick:
        (ROOT / "configs" / "i1_cells_frozen.yaml").write_text(yaml.safe_dump(frozen, sort_keys=False))

    save_json(run_manifest(experiment="I1", quick=args.quick, config=cfg, sigma_grid=SIGMA_GRID,
                           gap_box=GAP_BOX, delay_box=DELAY_BOX, calib_tape_seed=CALIB_TAPE_SEED,
                           eval_tape_seed=EVAL_TAPE_SEED, wall_seconds=time.time() - t0),
              out_dir / "manifest.json")
    write_summary(df, out_dir / "SUMMARY.md", quick=args.quick)
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")


def write_summary(df: pd.DataFrame, path: Path, quick: bool) -> None:
    lines = ["# I1 answer key" + (" (QUICK smoke run — not a result)" if quick else ""), "",
             "Discounted cost on the shared evaluation tape (lower is better), mean ± s.e.",
             "", "| Cell | Regime revealed | Directions | Stakes | σ | Calibration | No control | Oracle (regime known) | Bayes (regime hidden) | Bayes vs oracle | Detection delay | Grid check |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(
            f"| {r.cell} | {r.identification} | {r.direction} | {r.stakes} | {r.sigma:.3f} | {r.calibration} | "
            f"{r.no_control_mean:.3f} | {r.oracle_mean:.3f} ± {r.oracle_se:.3f} | {r.bayes_mean:.3f} ± {r.bayes_se:.3f} | "
            f"{r.gap_bayes_vs_oracle:+.1%} | {r.bayes_detection_delay:.1f} | {r.conv_grid_rel_diff:.2%} |")
    lines += ["", "Checks:",
              "- Oracle validation: clipped Riccati minus constrained DP (paired, same tape): "
              + ", ".join(f"{r.cell} {r.oracle_riccati_minus_dp:+.4f}±{r.oracle_riccati_minus_dp_se:.4f}" for _, r in df.iterrows()),
              "- Bayes accuracy: refined-grid minus base-grid cost (paired): "
              + ", ".join(f"{r.cell} {r.conv_mc_fine_minus_base:+.4f}±{r.conv_mc_fine_minus_base_se:.4f}" for _, r in df.iterrows())]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
