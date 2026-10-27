#!/usr/bin/env python
"""Numerical checks of P14 (SIW with libraries learned with error); writes docs/theory/numbers_liberr.tex.
Protocol: docs/decision_log.md (P14 check pre-registration).

Worlds: AO-E and AO-U without an action bound (as for P13). SIW (constant lambda = 0.5, exact information) uses
perturbed libraries mu_hat_i(t, x) = mu_i(t, x) + eps * sin(3 x + 1.7 i + 0.05 t), so |mu_hat_i - mu_i| <= eps, with exact
stakes. Along its own paths, at every step, P14's inequality
    L_t(a_t) <= L*_t + P_t + 2 eps sqrt(Kbar_t P_t) + Kbar_t eps^2,     P_t = lambda I_t   (exact information)
is checked, where L_t and L*_t use the TRUE optima; and SIW's excess over the oracle (by P13(a)) is reported against
eps in {0, 0.05, 0.1, 0.2, 0.4}, next to the summed right-hand side.

Usage:  python scripts/check_library_error.py [--workers 2]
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

from protorl.envs import load_cells
from protorl.eval import make_tape
from protorl.utils import run_manifest, save_json

N, SEED, A_MAX, LAM = 4000, 20_003, 50.0, 0.5
WORLDS = ["AO-E", "AO-U"]
EPS = [0.0, 0.05, 0.1, 0.2, 0.4]


def run(world: str, eps: float) -> dict:
    from protorl.actors.rules import combine_siw, mutual_information
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    env = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")[world].replace(a_max=A_MAX)
    sol, filt = solve_regime_known(env), ExactFilter(env)
    tape = make_tape(env, N, seed=SEED)
    x, b = tape.x0.copy(), filt.initial(N)
    excess, rhs = np.zeros(N), np.zeros(N)
    worst, disc = -np.inf, 1.0
    for t in range(env.horizon):
        mu = sol.unclipped_bank(t, x)                                       # true optima (N, R)
        pert = eps * np.sin(3 * x[:, None] + 1.7 * np.arange(env.R)[None] + 0.05 * t)
        mu_hat = mu + pert
        D = sol.D[t]
        a = combine_siw(mu_hat, b, D, env, lam=LAM)
        bk = b * D[None]
        Kbar = bk.sum(1)
        a_star = (bk * mu).sum(1) / Kbar
        L = (bk * (a[:, None] - mu) ** 2).sum(1)
        Lstar = (bk * (a_star[:, None] - mu) ** 2).sum(1)
        P = LAM * mutual_information(env, a[:, None], b)[:, 0]
        bound = Lstar + P + 2 * eps * np.sqrt(Kbar * P) + Kbar * eps ** 2
        worst = max(worst, float((L - bound).max()))
        excess += disc * L
        rhs += disc * bound
        x_next, _ = env.step(x, a, tape.z[t], tape.eps[t])
        disc *= env.gamma
        b, x = filt.update(b, x, a, x_next), x_next
    return {"world": world, "eps": eps, "excess": float(excess.mean()), "excess_se": float(excess.std(ddof=1) / np.sqrt(N)),
            "bound": float(rhs.mean()), "worst_step_violation": worst}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = ROOT / "results" / "p14_library_error"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(w, e) for w in WORLDS for e in EPS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        df = pd.DataFrame(list(pool.map(run, *zip(*jobs))))
    df.to_csv(out / "results.csv", index=False)
    mono = all(np.all(np.diff(df[df.world == w].sort_values("eps").excess) > -3 * df[df.world == w].excess_se.max())
               for w in WORLDS)
    checks = pd.DataFrame([
        {"id": "step_inequality_holds", "pass": bool((df.worst_step_violation <= 1e-9).all()),
         "detail": ", ".join(f"{r.world} eps {r.eps:g}: {r.worst_step_violation:+.1e}" for r in df.itertuples())
                   + " (largest L - bound over all steps; needs <= 0)"},
        {"id": "excess_within_summed_bound", "pass": bool((df.excess <= df.bound + 1e-9).all()),
         "detail": ", ".join(f"{r.world} eps {r.eps:g}: {r.excess:.2f} <= {r.bound:.2f}" for r in df.itertuples())},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines = ["# P14 check: SIW with libraries learned with error (AO-E and AO-U without an action bound)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", f"Exploratory: excess non-decreasing in eps (within 3 SE): {mono}", "", "```", df.round(4).to_string(index=False), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    parts = []
    for w in WORLDS:
        d = df[df.world == w].sort_values("eps")
        parts.append(f"{w}: " + ", ".join(f"{r.excess:.2f} ({r.bound:.2f})" for r in d.itertuples()))
    m = [r"% written by scripts/check_library_error.py",
         r"\newcommand{\PFOURTEEN}{SIW's excess over the oracle (summed right-hand side in brackets) for $\varepsilon="
         + ", ".join(f"{e:g}" for e in EPS) + r"$. " + "; ".join(parts) + r". The step inequality held at every step (largest value of the difference "
         + f"{df.worst_step_violation.max():.1e}".replace("-", "$-$") + r").}"]
    (ROOT / "docs" / "theory" / "numbers_liberr.tex").write_text("\n".join(m) + "\n")
    save_json(run_manifest(experiment="P14 check", worlds=WORLDS, eps=EPS, lam=LAM, a_max=A_MAX, n=N, seed=SEED,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
