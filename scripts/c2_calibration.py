#!/usr/bin/env python
"""C2 design calibration (fit only, no returns): how cautious must the data-collecting policy be for BIC to merge
AO-E's decision-relevant regimes?

In AO-E the regimes have opposite gains (+-0.35): acting reveals them and they call for opposite actions. Data collected
with small actions (uniform on [-c, c]) show the gain difference only weakly. For each action scale c and calibration
data seed, this fits one- and two-regime switching regressions (per-regime noise, C1's data budget and EM settings) and
records the BIC difference and the fitted gains. Policy returns are never computed here, so the scale cannot be tuned
toward the return criterion that C2 tests.

Usage:  python scripts/c2_calibration.py [--workers 2]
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

import numpy as np
import pandas as pd
import yaml

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape
from protorl.filters.switching_regression import SwitchingRegression
from protorl.utils import run_manifest, save_json

SCALES = [0.02, 0.03, 0.05, 0.08, 0.10, 0.12, 0.14, 0.16, 0.2, 1.0]
CAL_SEEDS = [101, 102, 103, 104, 105, 106]                       # calibration only; C2's data seeds are different


def behavior_data(env, n_ep: int, seed: int, scale: float):
    """Trajectories of a data-collecting policy with uniform actions on [-scale * a_max, scale * a_max]."""
    tape = make_tape(env, n_ep, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x, X, A, Xn = tape.x0.copy(), [], [], []
    for t in range(env.horizon):
        a = scale * rng.uniform(-env.a_max, env.a_max, n_ep)
        xn, _ = env.step(x, a, tape.z[t], tape.eps[t])
        X.append(x); A.append(a); Xn.append(xn); x = xn
    return np.array(X).T, np.array(A).T, np.array(Xn).T


def task(env_dict: dict, scale: float, seed: int, data: dict) -> dict:
    env = SwitchingLQ.from_dict(env_dict)
    X, A, Xn = behavior_data(env, data["fit_episodes"], seed, scale)
    Xv, Av, Xnv = behavior_data(env, data["val_episodes"], seed + 1000, scale)
    one, _ = SwitchingRegression.fit_em(X, A, Xn, R=1)
    two, _ = SwitchingRegression.fit_em(X, A, Xn, R=2, n_init=data["em_starts"], seed=data["em_seed"],
                                        X_val=Xv, A_val=Av, Xn_val=Xnv, shared_sigma=False)
    n = X.size
    g = np.sort(two.g)
    return {"scale": scale, "seed": seed, "bic_1": one.bic(n), "bic_2": two.bic(n), "bic_2_minus_1": two.bic(n) - one.bic(n),
            "fit_picks": 1 if one.bic(n) <= two.bic(n) else 2, "g_low": g[0], "g_high": g[1], "g_one": float(one.g[0]),
            "sigma": str(np.round(two.sigma, 3).tolist())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = ROOT / "results" / "c2_calibration"
    out.mkdir(parents=True, exist_ok=True)
    data = yaml.safe_load((ROOT / "configs" / "c1_protocol.yaml").read_text())["data"]
    env = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")["AO-E"]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(task, *zip(*[(env.to_dict(), c, s, data) for c in SCALES for s in CAL_SEEDS])))
    df = pd.DataFrame(rows)
    df.to_csv(out / "bic_by_scale.csv", index=False)
    df["signs_recovered"] = (df.g_low < -0.2) & (df.g_high > 0.2)          # the two-regime fit finds opposite gains
    summ = df.groupby("scale").agg(fit_picks_one=("fit_picks", lambda v: int((v == 1).sum())),
                                   signs_recovered=("signs_recovered", "sum"), bic_2_minus_1=("bic_2_minus_1", "mean"),
                                   g_low=("g_low", "mean"), g_high=("g_high", "mean"))
    summ.to_csv(out / "summary.csv")
    print(summ.round(3).to_string())
    save_json(run_manifest(experiment="c2_calibration", world="AO-E", scales=SCALES, seeds=CAL_SEEDS, data=data,
                           wall_seconds=time.time() - t0), out / "manifest.json")


if __name__ == "__main__":
    main()
