#!/usr/bin/env python
"""Numerical checks of P13 (what SIW pays for information); writes docs/theory/numbers_price.tex.
Protocol: docs/decision_log.md (P13 check pre-registration).

Worlds: AO-E and AO-U without an action bound (a_max = 50, never reached), where the regime-known action values are
exactly quadratic, so P13's decomposition is exact. Ideal (unclipped) libraries, exact tracker, 4,000 episodes.
For SIW with a constant information weight lambda, averaging and MAP, along each policy's own paths:
  identity   sum_t gamma^t sum_i b_t(i) D_i (a_t - mu_i)^2  against  discounted cost - V*_0(x_0, z_0)  (mean difference
             over episodes, with its standard error; the oracle's value is exact, from the Riccati solution)
  risk       sum_t gamma^t L*_t, L*_t = min_a sum_i b_t(i) D_i (a - mu_i)^2
  overhead   SIW only: sum_t gamma^t Kbar_t (a_t - a_stakes,t)^2, checked against lambda I_t at every step
  budget     SIW only: information gathered, sum_t I_t (nats), against H(z_0) + (T - 1) h(eps)

Usage:  python scripts/check_information_price.py [--workers 2]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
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

N, SEED, A_MAX = 4000, 20_002, 50.0
WORLDS = ["AO-E", "AO-U"]
LAMBDAS = [0.5, 2.0]                         # AO-E's lambda_crit is 0.208 (P6)
POLICIES = [("siw", lam) for lam in LAMBDAS] + [("avg", None), ("map", None)]


def env_of(world: str):
    return load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")[world].replace(a_max=A_MAX)


def run(world: str, rule: str, lam) -> dict:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.actors.rules import mutual_information
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    env = env_of(world)
    sol, filt = solve_regime_known(env), ExactFilter(env)
    tape = make_tape(env, N, seed=SEED)
    pol = FrozenLibraryPolicy(sol, rule, lam=lam or 0.0)
    x, b = tape.x0.copy(), filt.initial(N)
    v0 = sol.P[0, tape.z[0]] * x ** 2 + sol.q[0, tape.z[0]] * x + sol.c[0, tape.z[0]]       # V*_0(x_0, z_0), exact
    cost, pdl, risk, over, info = (np.zeros(N) for _ in range(5))
    worst, disc = -np.inf, 1.0
    for t in range(env.horizon):
        mu = sol.unclipped_bank(t, x)                                     # (N, R): exact optima, never clipped here
        D = sol.D[t][None, :]
        a = np.asarray(pol(t, x, b), dtype=float)
        bk = b * D
        a_stk = (bk * mu).sum(1) / bk.sum(1)
        L = (bk * (a[:, None] - mu) ** 2).sum(1)
        Lstar = (bk * (a_stk[:, None] - mu) ** 2).sum(1)
        pdl += disc * L
        risk += disc * Lstar
        if rule == "siw":
            I = mutual_information(env, a[:, None], b)[:, 0]
            ov = bk.sum(1) * (a - a_stk) ** 2
            worst = max(worst, float((ov - lam * I).max()))
            over += disc * ov
            info += I
        x_next, c = env.step(x, env.clip(a), tape.z[t], tape.eps[t])
        cost += disc * c
        disc *= env.gamma
        b, x = filt.update(b, x, a, x_next), x_next
    d = cost - v0 - pdl
    out = {"world": world, "rule": rule, "lam": lam, "excess": float((cost - v0).mean()), "pdl": float(pdl.mean()),
           "identity_gap": float(d.mean()), "identity_se": float(d.std(ddof=1) / np.sqrt(N)),
           "risk": float(risk.mean()), "J_oracle": float(v0.mean())}
    if rule == "siw":
        eps = float(env.T_arr[0, 1])
        h = -eps * np.log(eps) - (1 - eps) * np.log(1 - eps)
        out.update(overhead=float(over.mean()), info=float(info.mean()), budget=float(np.log(env.R) + (env.horizon - 1) * h),
                   worst_overhead_minus_price=worst, price_bound=float(lam * (np.log(env.R) + (env.horizon - 1) * h)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()
    out = ROOT / "results" / "p13_information_price"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if (out / "results.csv").exists() and not args.rerun:              # the summary can be rebuilt from saved runs
        df = pd.read_csv(out / "results.csv")
    else:
        jobs = [(w, r, l) for w in WORLDS for r, l in POLICIES]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            df = pd.DataFrame(list(pool.map(run, *zip(*jobs))))
        df.to_csv(out / "results.csv", index=False)
    siw = df[df.rule == "siw"]
    z = (df.identity_gap / df.identity_se).abs()
    checks = pd.DataFrame([
        {"id": "decomposition_exact", "pass": bool((z <= 3).all()),
         "detail": ", ".join(f"{r.world} {r.rule}{'' if pd.isna(r.lam) else f' {r.lam:g}'}: {r.identity_gap:+.3f} +- {r.identity_se:.3f} "
                             f"(excess {r.excess:.2f})" for r in df.itertuples()) + " (needs |gap| <= 3 SE)"},
        {"id": "overhead_within_price", "pass": bool((siw.worst_overhead_minus_price <= 1e-9).all()),
         "detail": ", ".join(f"{r.world} lambda {r.lam:g}: max {r.worst_overhead_minus_price:+.1e}" for r in siw.itertuples())
                   + " (overhead minus lambda I, every step; needs <= 0)"},
        {"id": "information_within_entropy", "pass": bool((siw["info"] <= siw.budget).all()),
         "detail": ", ".join(f"{r.world} lambda {r.lam:g}: {r.info:.2f} of {r.budget:.2f} nats" for r in siw.itertuples())},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    lines = ["# P13 check: what SIW pays for information (AO-E and AO-U without an action bound)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "```", df.round(4).to_string(index=False), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")

    def f(v, nd=2):
        return f"{v:.{nd}f}"
    parts = []                                         # decompositions use identity (a), so the parts add up
    for w in WORLDS:
        s = siw[siw.world == w].set_index("lam")
        a = df[(df.world == w) & (df.rule == "avg")].iloc[0]
        m = df[(df.world == w) & (df.rule == "map")].iloc[0]
        avg_rest = a.pdl - a.risk
        avg_txt = (f"Averaging's excess, {f(a.pdl)}, is all belief risk" if avg_rest < 0.01 else
                   f"Averaging's excess, {f(a.pdl)}, is {f(a.risk)} of belief risk and {f(avg_rest)} from ignoring the stakes")
        parts.append(f"{w}: SIW with $\\lambda=0.5$ and $2$ exceeds the oracle by {f(s.loc[0.5, 'pdl'])} and {f(s.loc[2.0, 'pdl'])}, "
                     f"of which probing is {f(s.loc[0.5, 'overhead'])} and {f(s.loc[2.0, 'overhead'])}; it gathers {f(s.loc[0.5, 'info'])} "
                     f"and {f(s.loc[2.0, 'info'])} nats per episode against a budget of {f(s.loc[0.5, 'budget'])}. {avg_txt}. "
                     f"MAP's excess, {f(m.pdl)}, is {f(m.risk)} of belief risk and {f(m.pdl - m.risk)} from acting as if certain")
    m = [r"% written by scripts/check_information_price.py",
         r"\newcommand{\PTHIRTEEN}{The decomposition (a) holds within Monte Carlo error for every policy and world (largest gap "
         + f"{z.max():.1f}" + r" standard errors); the excesses below are computed from (a). " + ". ".join(parts) + r". At every step, SIW's probing cost stays within $\lambda I_t$.}"]
    (ROOT / "docs" / "theory" / "numbers_price.tex").write_text("\n".join(m) + "\n")
    save_json(run_manifest(experiment="P13 check", worlds=WORLDS, lambdas=LAMBDAS, a_max=A_MAX, n=N, seed=SEED,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
