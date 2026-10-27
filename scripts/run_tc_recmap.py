#!/usr/bin/env python
"""TC2 (plan item B2): where does SIW's advantage come from? A map of the excess cost (REC) of SIW, MAP, averaging and
stakes weighting over identification speed x stakes ratio, against the exact Bayes agent.
Protocol: docs/decision_log.md (TC2 pre-registration).

Worlds are the action-revealed, opposite-action world AO with
  - noise sigma in {0.125, 0.25, 0.5, 0.75}: larger noise means slower identification (AO's own value is 0.25);
  - stakes ratio h_1 / h_0 in {1, 2, 5.22, 10} (AO-E has 1, AO-U 5.22).
Ideal libraries (the regime-known controllers), exact tracker, SIW with kappa = 12 kappa_crit (the frozen B1b rule).
Writes results/tc2_recmap/ with a heatmap.

Usage:  python scripts/run_tc_recmap.py [--workers 3]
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy import stats

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.utils import run_manifest, save_json

N, SEED, NU = 4000, 10_001, 12.0
SIGMAS = [0.125, 0.25, 0.5, 0.75]
STAKES = [1.0, 2.0, 5.224489795918367, 10.0]
BASE = dict(nx=201, n_belief=51, na=41, ne=12)
RULES = ["siw", "map", "avg", "stakes"]


def world(sigma: float, h1: float) -> SwitchingLQ:
    base = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")["AO-U"]
    return base.replace(name=f"AO-s{sigma:g}-h{h1:.3g}", sigma=sigma, h=(1.0, h1))


def task(sigma: float, h1: float) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_belief_dp, solve_regime_known
    from run_b1_learned_libraries import kappa_crit
    env = world(sigma, h1)
    sol, tape, filt = solve_regime_known(env), make_tape(env, N, seed=SEED), ExactFilter(env)
    bayes = rollout(env, tape, solve_belief_dp(env, xmax=5.0, **BASE).policy(), track_delays=False).costs
    rows = []
    for rule in RULES:
        pol = FrozenLibraryPolicy(sol, rule, kappa=NU * kappa_crit(env) if rule == "siw" else None)
        res = rollout(env, tape, pol, filt=filt, track_delays=True)
        d = res.delays
        rows.append({"sigma": sigma, "stakes_ratio": h1, "rule": rule, "rec": float((res.costs - bayes).mean() / bayes.mean()),
                     "detection_delay": float(np.mean(d)) if len(d) else float("nan")})
    return rows


def heatmap(df: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surface, ink, ink2 = "#fcfcfb", "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), facecolor=surface)
    panels = [("siw", "SIW"), ("map", "MAP"), ("avg", "Averaging")]
    vmax = 100 * df[df.rule.isin(["siw", "map"])].rec.max()
    for ax, (rule, title) in zip(axes, panels):
        m = df[df.rule == rule].pivot(index="sigma", columns="stakes_ratio", values="rec").sort_index(ascending=False) * 100
        im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=vmax if rule != "avg" else None, aspect="auto")
        ax.set_xticks(range(len(m.columns)), [f"{c:.3g}" for c in m.columns], fontsize=8, color=ink2)
        ax.set_yticks(range(len(m.index)), [f"{s:g}" for s in m.index], fontsize=8, color=ink2)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                ax.text(j, i, f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if (rule == "avg" or v > 0.6 * vmax) else ink)
        ax.set_title(f"{title}: % above Bayes", fontsize=9.5, color=ink, loc="left")
        ax.set_xlabel("stakes ratio h1/h0", fontsize=8.5, color=ink2)
        if rule == "siw":
            ax.set_ylabel("noise sigma (slower identification up)", fontsize=8.5, color=ink2)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor=surface)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    out = ROOT / "results" / "tc2_recmap"
    (out / "done").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    grid = [(s, h) for s in SIGMAS for h in STAKES]
    key = lambda s, h: out / "done" / f"s{s:g}_h{h:.3g}.json"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(task, s, h): (s, h) for s, h in grid if not key(s, h).exists()}
        for f in as_completed(futs):
            key(*futs[f]).write_text(json.dumps(f.result()))
            print(f"[{time.time() - t0:5.0f}s] sigma {futs[f][0]:g}, stakes {futs[f][1]:.3g} done", flush=True)
    df = pd.DataFrame([r for s, h in grid for r in json.loads(key(s, h).read_text())])
    df.to_csv(out / "results.csv", index=False)
    heatmap(df, out / "rec_map.png")
    piv = {r: df[df.rule == r].pivot(index="sigma", columns="stakes_ratio", values="rec") for r in RULES}
    siw, mp = piv["siw"], piv["map"]
    rows_up = sum(stats.spearmanr(STAKES, mp.loc[s, STAKES]).statistic >= 0.8 for s in SIGMAS)
    rho_sigma = stats.spearmanr(SIGMAS, mp.loc[SIGMAS, 10.0]).statistic
    gap = mp - siw
    corner, easy = gap.loc[0.75, 10.0], gap.loc[0.125, 1.0]
    checks = pd.DataFrame([
        {"id": "siw_within_5pct_everywhere", "pass": bool((siw.values <= 0.05).all()),
         "detail": f"SIW REC max {siw.values.max():+.1%} over the 16 worlds (needs <= +5%)"},
        {"id": "map_loss_grows_with_stakes", "pass": bool(rows_up >= 3),
         "detail": f"MAP's REC rises with the stakes ratio (Spearman >= 0.8) at {rows_up} of 4 noise levels (needs >= 3)"},
        {"id": "map_loss_grows_with_slower_identification", "pass": bool(rho_sigma >= 0.8),
         "detail": f"at stakes ratio 10, Spearman(sigma, MAP REC) = {rho_sigma:.2f} (needs >= 0.8)"},
        {"id": "siw_advantage_largest_when_slow_and_unequal", "pass": bool(corner - easy >= 0.05),
         "detail": f"MAP minus SIW: {corner * 100:+.1f} points at (sigma 0.75, ratio 10) vs {easy * 100:+.1f} at (0.125, 1) (needs a difference >= 5 points)"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines = ["# TC2: excess cost over identification speed x stakes ratio (ideal libraries, exact Bayes)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    for r in RULES:
        lines += ["", f"REC of {r} (rows: noise sigma; columns: stakes ratio)", "", "```", (piv[r] * 100).round(1).to_string(), "```"]
    lines += ["", "![REC map](rec_map.png)"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="TC2", sigmas=SIGMAS, stakes=STAKES, n=N, seed=SEED, wall_seconds=time.time() - t0),
              out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
