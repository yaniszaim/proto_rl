#!/usr/bin/env python
"""X3b: does SIW's stakes term matter at MuJoCo scale? A stakes-asymmetry sweep on HalfCheetah with X3's libraries.
Protocol: docs/decision_log.md (X3b pre-registration).

Moving against the backward regime's direction costs lambda times more (CheetahSwitch.wrong_way = (1, lambda)), for
lambda in LAMBDAS. The regime-known best policies are unchanged (they always move the right way), so X3's per-direction
libraries, its velocity model recipe and its kappa per seed are reused without retraining. Under uncertainty a wrong
guess now costs lambda times more in one regime: SIW's stakes (k = (1, lambda), the regret scale of a wrong guess, P10)
should lean toward the costly regime, while MAP ignores the asymmetry (P1). Scored on X3's test tape.

Usage:  python scripts/run_x3b_stakes_sweep.py [--workers 4]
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

from protorl.benchmarks.cheetah_switch import CheetahSwitch, cheetah_rollout, make_cheetah_tape
from protorl.utils import run_manifest, save_json

LAMBDAS = [1.0, 2.0, 4.0, 8.0]


def task(lam: float, seed: int, kappa: float, proto: dict) -> list[dict]:
    import torch
    from run_x3_cheetah import fit_velocity_model, load_libraries, siw_policy
    torch.set_num_threads(1)
    x3 = ROOT / "results" / "x3"
    cfg = CheetahSwitch(**{**proto["world"], "wrong_way": (1.0, lam)})
    libs = load_libraries(seed, str(x3))
    vmodel, r2 = fit_velocity_model(cfg, libs, seed, proto)

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return libs[0](t).numpy(), libs[1](t).numpy()

    tape = make_cheetah_tape(cfg, proto["eval"]["n"], seed=proto["eval"]["seed"])
    pols = {"siw": siw_policy(libs, vmodel, cfg, kappa, k=(1.0, lam)),
            "siw_equal_stakes": siw_policy(libs, vmodel, cfg, kappa, k=(1.0, 1.0)),
            "map": lambda o, b: np.where((b[:, 0] >= 0.5)[:, None], *mus(o)),
            "avg": lambda o, b: b[:, :1] * mus(o)[0] + b[:, 1:] * mus(o)[1]}
    rows = [{"lambda": lam, "seed": seed, "agent": n, "return": float(cheetah_rollout(cfg, tape, p).mean())}
            for n, p in pols.items()]
    oracle = cheetah_rollout(cfg, tape, lambda o, b, z: np.where((z == 0)[:, None], *mus(o)), oracle=True)
    rows.append({"lambda": lam, "seed": seed, "agent": "oracle", "return": float(oracle.mean())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    proto = yaml.safe_load((ROOT / "configs" / "x3_protocol.yaml").read_text())
    x3runs = pd.read_csv(ROOT / "results" / "x3" / "runs.csv")
    kappas = x3runs[x3runs.agent == "_meta"].set_index("seed").kappa.to_dict()
    out = ROOT / "results" / "x3b"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(task, lam, s, float(kappas[s]), proto) for lam in LAMBDAS for s in proto["seeds"]]
        rows = [r for f in futs for r in f.result()]
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    piv = runs.pivot_table(index=["lambda", "seed"], columns="agent", values="return")

    def ci(x):
        x = np.asarray(x)
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean(), x.mean() - h, x.mean() + h

    tab = []
    for lam, g in piv.groupby(level="lambda"):
        tab.append({"lambda": lam, **{f"siw_minus_{a}": ci(g["siw"] - g[a]) for a in ("map", "avg", "siw_equal_stakes")},
                    "oracle": g["oracle"].mean(), "siw": g["siw"].mean(), "map": g["map"].mean()})
    tab = pd.DataFrame(tab).set_index("lambda")
    fmt = lambda t: f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"
    checks = pd.DataFrame([
        {"id": "siw_beats_map_at_lambda_8", "pass": bool(tab.loc[8.0, "siw_minus_map"][1] > 0),
         "detail": f"SIW minus MAP at lambda 8: {fmt(tab.loc[8.0, 'siw_minus_map'])}"},
        {"id": "advantage_grows_with_lambda", "pass": bool(tab.loc[8.0, "siw_minus_map"][0] > tab.loc[1.0, "siw_minus_map"][0]),
         "detail": " -> ".join(f"{lam:g}: {tab.loc[lam, 'siw_minus_map'][0]:+.0f}" for lam in LAMBDAS)},
        {"id": "stakes_term_is_the_cause", "pass": bool(tab.loc[8.0, "siw_minus_siw_equal_stakes"][1] > 0),
         "detail": f"SIW minus SIW with equal stakes at lambda 8: {fmt(tab.loc[8.0, 'siw_minus_siw_equal_stakes'])}"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    save_json(run_manifest(experiment="X3b", lambdas=LAMBDAS, kappas=kappas, wall_seconds=time.time() - t0), out / "manifest.json")
    lines = ["# X3b: stakes-asymmetry sweep on HalfCheetah (X3's libraries)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "Return differences per 1000-step episode (mean over seeds, 95% t-interval); positive = SIW better.", "",
              "| lambda | Oracle | SIW | MAP | SIW minus MAP | SIW minus averaging | SIW minus SIW with equal stakes |",
              "|---|---|---|---|---|---|---|"]
    for lam, r in tab.iterrows():
        lines.append(f"| {lam:g} | {r.oracle:.0f} | {r.siw:.0f} | {r['map']:.0f} | {fmt(r.siw_minus_map)} | {fmt(r.siw_minus_avg)} | "
                     f"{fmt(r.siw_minus_siw_equal_stakes)} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
