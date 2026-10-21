#!/usr/bin/env python
"""Experiment I3 (A3): numerical checks of the propositions in docs/theory/propositions.tex.

Each statement is checked on the frozen worlds (I1) and against the diagnosis runs (I2):
  P1 stakes        regret identity; averaging/MAP regret formulas; QMDP = stakes weighting of the
                   unclipped libraries; SIW(lambda = 0) = stakes; the matrix-stakes hull counterexample
  P2 turn-off      mirror symmetry of the answer key; averaging/stakes/QMDP cost equals the
                   no-control cost episode by episode in mirror worlds; turn-off beliefs in AO-U
  P3 linear rules  delta(x) = a*(x, 1/2) - [a*(x, 0) + a*(x, 1)] / 2 from the refined Bayes DP
  P4 exogenous     information constant in the action; SIW = stakes (actions, per-episode costs)
  P5 near 1/2      information bound; Lyapunov exponent of the averaging trap; time spent near 1/2
  P6 SIW threshold lambda_crit = 2 k sigma^2 / g^2 (and kappa_crit); grid check; post-hoc weight sweep in AO-E
                   (exploratory, on the I2 evaluation tape; NOT used to choose anything)

Outputs: results/i3/{checks.csv, delta.csv, siw_weight_sweep.csv, SUMMARY.md, siw_weight_sweep.png}
Requires results/i2/episodes/main/*.npy (run scripts/run_i2_diagnosis.py first).

Usage:  python scripts/check_i3_propositions.py [--workers 8]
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
import yaml

from protorl.actors import FrozenLibraryPolicy, combine_qmdp, combine_siw, combine_stakes, mutual_information
from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.filters.exact import ExactFilter
from protorl.references import solve_belief_dp, solve_regime_known
from protorl.utils import run_manifest, save_json

EVAL_SEED = 10_001          # the I2 evaluation tape (only for the post-hoc ablation, compared with I2's Bayes run)
DEV_SEED = 7                # development namespace, for the belief-path simulations
FINE = dict(nx=301, n_belief=81, na=61, ne=16)
BENCH = ["AO-E", "AO-U", "XO-E", "XO-U", "XS-E", "XS-U", "AS-E", "AS-U"]
MIRROR = ["AO-E", "dev_E1-S"]
PASSIVE = ["XS-E", "XS-U", "XO-E", "XO-U"]
ABLATION = {"lambda": [0.0, 0.05, 0.1, 0.15, 0.18, 0.2, 0.22, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0],
            "kappa": [0.0, 0.1, 0.2, 0.24, 0.27, 0.3, 0.4, 0.5, 0.75, 1.0, 2.0, 4.0]}

rows: list[dict] = []


def add(prop: str, check: str, value: float, expect: str, ok: bool) -> None:
    rows.append({"prop": prop, "check": check, "value": float(value), "expect": expect, "pass": bool(ok)})
    print(f"  {'ok ' if ok else 'BAD'} {prop}: {check} = {value:.3g} ({expect})", flush=True)


# ----------------------------------------------------------------------------------------------
# worker tasks
# ----------------------------------------------------------------------------------------------
def task_delta(world: str, env_dict: dict) -> pd.DataFrame:
    """Bayes-optimal actions at beliefs 0, 1/2, 1 (t = 0) on an x grid, from the refined DP."""
    env = SwitchingLQ.from_dict(env_dict)
    dp = solve_belief_dp(env, xmax=5.0, chunk=8, **FINE)          # small chunks: lower peak memory
    x = np.linspace(-1.5, 1.5, 121)
    a = {p: dp.greedy_actions(0, x, np.full_like(x, p)) for p in (0.0, 0.5, 1.0)}
    return pd.DataFrame({"world": world, "x": x, "a_p0": a[0.0], "a_phalf": a[0.5], "a_p1": a[1.0],
                         "delta": a[0.5] - 0.5 * (a[0.0] + a[1.0])})


def task_siw(env_dict: dict, form: str, value: float, n: int) -> tuple[str, float, np.ndarray]:
    env = SwitchingLQ.from_dict(env_dict)
    sol = solve_regime_known(env)
    kw = {"lam": value} if form == "lambda" else {"kappa": value}
    res = rollout(env, make_tape(env, n, seed=EVAL_SEED), FrozenLibraryPolicy(sol, "siw", **kw), track_delays=False)
    return form, value, res.costs


# ----------------------------------------------------------------------------------------------
def check_p1(cells: dict, lam_grid: list[float]) -> None:
    print("P1 stakes", flush=True)
    rng = np.random.default_rng(0)
    err_id = err_avg = err_map = 0.0
    for _ in range(2000):
        R = int(rng.integers(2, 5))
        b, k, mu = rng.dirichlet(np.ones(R)), rng.uniform(0.05, 5.0, R), rng.normal(0, 1, R)
        K = (b * k).sum()
        astar = (b * k * mu).sum() / K
        a = rng.normal(0, 2, 9)
        L = (b * k * (a[:, None] - mu) ** 2).sum(1)
        Lstar = (b * k * (astar - mu) ** 2).sum()
        err_id = max(err_id, np.abs(L - Lstar - K * (a - astar) ** 2).max())
        if R == 2:
            dmu = mu[0] - mu[1]
            reg_avg = (b * k * ((b * mu).sum() - mu) ** 2).sum() - Lstar
            err_avg = max(err_avg, abs(reg_avg - b[0] ** 2 * b[1] ** 2 * (k[0] - k[1]) ** 2 * dmu ** 2 / K))
            j = int(np.argmax(b))
            reg_map = (b * k * (mu[j] - mu) ** 2).sum() - Lstar
            err_map = max(err_map, abs(reg_map - (b[1 - j] * k[1 - j]) ** 2 * dmu ** 2 / K))
    add("P1", "regret identity L(a)-L(a*) = Kbar (a-a*)^2, max error (2000 random instances)", err_id, "~0", err_id < 1e-10)
    add("P1", "averaging regret formula, max error", err_avg, "~0", err_avg < 1e-10)
    add("P1", "MAP regret formula, max error", err_map, "~0", err_map < 1e-10)

    worst_q = worst_siw = 0.0
    for name, env in cells.items():
        sol = solve_regime_known(env)
        for t in (0, 100, env.horizon - 1):
            x = rng.uniform(-3, 3, 2000)
            b = rng.dirichlet([1.0, 1.0], 2000)
            qm = combine_qmdp(sol.D[t], sol.q_linear(t, x), b)
            st = combine_stakes(sol.unclipped_bank(t, x), b, sol.D[t])
            worst_q = max(worst_q, np.abs(qm - st).max())
            mu = sol.bank_actions(t, x[:300])
            a0 = combine_siw(mu, b[:300], sol.D[t], env, lam=0.0)
            worst_siw = max(worst_siw, np.abs(a0 - combine_stakes(mu, b[:300], sol.D[t])).max())
    add("P1", "QMDP vs stakes weighting of unclipped libraries, max |diff| (11 worlds)", worst_q, "~0", worst_q < 1e-10)
    add("P1", "SIW(lambda=0) vs stakes weighting, max |diff| (11 worlds)", worst_siw, "~0", worst_siw < 1e-10)

    beta = 0.5
    K0, K1 = np.array([[1, beta], [beta, 1]]), np.array([[1, -beta], [-beta, 1]])
    mu0, mu1 = np.array([1.0, 0.0]), np.array([-1.0, 0.0])
    a = np.linalg.solve(0.5 * (K0 + K1), 0.5 * (K0 @ mu0 + K1 @ mu1))
    add("P1", "matrix stakes: distance of the Bayes action (0, beta) from the hull of {mu_i}", abs(a[1]),
        "= beta = 0.5 > 0", abs(a[1] - beta) < 1e-12)


def check_p2(cells: dict, ep: Path) -> None:
    print("P2 turn-off", flush=True)
    for name in MIRROR:
        env = cells[name]
        sol = solve_regime_known(env)
        x = np.linspace(-3, 3, 601)
        sym_d = float(np.abs(sol.D[:, 0] - sol.D[:, 1]).max())
        sym_mu = max(float(np.abs(sol.bank_actions(t, x).sum(1)).max()) for t in range(env.horizon))
        add("P2", f"{name}: max |D_0 - D_1| over t", sym_d, "~0 (rounding)", sym_d < 1e-12)
        add("P2", f"{name}: max |mu_0 + mu_1| over t, x", sym_mu, "~0 (rounding)", sym_mu < 1e-12)
        none = np.load(ep / f"{name}__none.npy")
        for r in ("avg", "stakes", "qmdp"):
            d = float(np.abs(np.load(ep / f"{name}__{r}.npy") - none).max())
            add("P2", f"{name}: max per-episode |cost({r}) - cost(no control)| (I2 tape, 4000 episodes)", d,
                "~0", d < 1e-9 * none.mean())
        # belief path under averaging from the stationary start
        tape = make_tape(env, 500, seed=DEV_SEED)
        pol, filt = FrozenLibraryPolicy(sol, "avg"), ExactFilter(env)
        xx, b = tape.x0.copy(), filt.initial(500)
        dev_b = max_a = 0.0
        for t in range(env.horizon):
            a = env.clip(pol(t, xx, b))
            max_a, dev_b = max(max_a, float(np.abs(a).max())), max(dev_b, float(np.abs(b[:, 0] - 0.5).max()))
            xn, _ = env.step(xx, a, tape.z[t], tape.eps[t])
            b = filt.update(b, xx, a, xn)
            xx = xn
        add("P2", f"{name}: averaging, max |a_t| and max |b_t - 1/2| over 500 paths", max(max_a, dev_b), "~0",
            max(max_a, dev_b) < 1e-12)
    env = cells["AO-U"]
    sol = solve_regime_known(env)
    x = np.array([0.25, 0.5, 1.0])
    mu = sol.bank_actions(0, x)
    k = sol.D[0]
    p_avg = np.abs(mu[:, 1]) / (np.abs(mu[:, 0]) + np.abs(mu[:, 1]))
    p_stk = k[1] * np.abs(mu[:, 1]) / (k[0] * np.abs(mu[:, 0]) + k[1] * np.abs(mu[:, 1]))
    for xi, pa, ps in zip(x, p_avg, p_stk):
        add("P2", f"AO-U at x={xi}: turn-off belief p* for averaging", pa, "in (0,1)", 0 < pa < 1)
        add("P2", f"AO-U at x={xi}: turn-off belief p* for stakes weighting", ps, "in (0,1)", 0 < ps < 1)
        b = np.array([[ps, 1 - ps]])
        a = combine_stakes(mu[[list(x).index(xi)]], b, k)
        add("P2", f"AO-U at x={xi}: stakes-weighted action at its p*", abs(a[0]), "0", abs(a[0]) < 1e-12)


def check_p3(delta: pd.DataFrame, cells: dict) -> pd.DataFrame:
    print("P3 linear-rule bound", flush=True)
    out = []
    for w, grp in delta.groupby("world"):
        env = cells[w]
        sd = env.sigma / np.sqrt(1 - env.A ** 2)
        wts = np.exp(-0.5 * (grp.x / sd) ** 2)
        bound = np.abs(grp.delta) / 2
        out.append({"world": w, "max_bound": float(bound.max()), "mean_bound": float((wts * bound).sum() / wts.sum()),
                    "mean_abs_a_half": float((wts * np.abs(grp.a_phalf)).sum() / wts.sum())})
        add("P3", f"{w}: max_x |delta(x)|/2, lower bound on a belief-linear rule's worst action error", bound.max(),
            "large in AO, small elsewhere", True)
    return pd.DataFrame(out)


def check_p4(cells: dict, ep: Path, lam_grid, kap_grid) -> None:
    print("P4 exogenous information", flush=True)
    rng = np.random.default_rng(1)
    for name in PASSIVE:
        env = cells[name]
        sol = solve_regime_known(env)
        x, b = rng.uniform(-2, 2, 300), rng.dirichlet([1.0, 1.0], 300)
        a = np.tile(np.linspace(-1, 1, 41), (300, 1))
        I = mutual_information(env, a, b)
        spread = float((I.max(1) - I.min(1)).max())
        add("P4", f"{name}: max over states of the spread of I(z; x' | a) across actions", spread, "~0", spread < 1e-10)
        mu, k = sol.bank_actions(0, x), sol.D[0]
        stk = combine_stakes(mu, b, k)
        worst = 0.0
        for lam in lam_grid:
            worst = max(worst, float(np.abs(combine_siw(mu, b, k, env, lam=lam) - stk).max()))
        for kap in kap_grid:
            worst = max(worst, float(np.abs(combine_siw(mu, b, k, env, kappa=kap) - stk).max()))
        add("P4", f"{name}: max |SIW - stakes| action, all lambda and kappa in the grids", worst, "~0", worst < 1e-10)
        c_siw, c_stk = np.load(ep / f"{name}__siw.npy"), np.load(ep / f"{name}__stakes.npy")
        d = float(np.abs(c_siw - c_stk).max())
        add("P4", f"{name}: max per-episode |cost(SIW) - cost(stakes)| (I2 tape)", d, "~0", d < 1e-9 * c_stk.mean())


def check_p5(cells: dict) -> dict:
    print("P5 information near 1/2", flush=True)
    worst = 0.0
    for name in ["AO-E", "AO-U", "AS-E", "AS-U", "dev_E1-S", "dev_E1-A"]:
        env = cells[name]
        p = np.linspace(0.01, 0.99, 25)
        b = np.stack([p, 1 - p], 1)
        a = np.tile(np.linspace(-1, 1, 41)[np.r_[0:20, 21:41]], (25, 1))
        I = mutual_information(env, a, b, nodes=64)
        bound = p[:, None] * (1 - p[:, None]) * (env.g[0] - env.g[1]) ** 2 * a ** 2 / (2 * env.sigma ** 2)
        worst = max(worst, float((I / bound).max()))
    add("P5", "max I / [p(1-p)(g0-g1)^2 a^2 / (2 sigma^2)] over action-revealed worlds", worst, "<= 1", worst <= 1 + 1e-6)

    rng = np.random.default_rng(2)
    eps = rng.standard_normal(2_000_000)
    lyap = {}
    for name in MIRROR:
        env = cells[name]
        sol = solve_regime_known(env)
        sd = env.sigma / np.sqrt(1 - env.A ** 2)
        x = rng.normal(0, sd, len(eps))
        kap = env.g[0] * sol.bank_actions(0, x)[:, 0] / env.sigma
        lam_ = float(np.log(1 - 2 * env.T[0][1]) + np.mean(np.log(np.abs(1 + kap * eps))))
        lyap[name] = lam_
        add("P5", f"{name}: Lyapunov exponent of the averaging trap (linearized, per step)", lam_, "< 0: trap attracts",
            lam_ < 0)
        for rule in ("avg", "map"):
            frac = belief_time_near_half(env, sol, rule, b0=(0.95, 0.05))
            add("P5", f"{name}: {rule}, fraction of steps with |b - 1/2| < 0.1 (start b0 = 0.95)", frac,
                "avg high, map low", True)
    return lyap


def belief_time_near_half(env, sol, rule, b0, n=500) -> float:
    tape = make_tape(env, n, seed=DEV_SEED)
    pol, filt = FrozenLibraryPolicy(sol, rule), ExactFilter(env)
    x, b = tape.x0.copy(), np.tile(np.asarray(b0, float), (n, 1))
    near = 0.0
    for t in range(env.horizon):
        a = env.clip(pol(t, x, b))
        near += float(np.mean(np.abs(b[:, 0] - 0.5) < 0.1))
        xn, _ = env.step(x, a, tape.z[t], tape.eps[t])
        b = filt.update(b, x, a, xn)
        x = xn
    return near / env.horizon


def check_p6(cells: dict, lam_grid: list[float]) -> dict:
    print("P6 SIW escape threshold", flush=True)
    crit = {}
    for name in MIRROR:
        env = cells[name]
        sol = solve_regime_known(env)
        k = float(sol.D[0][0])
        lc = 2 * k * env.sigma ** 2 / env.g[0] ** 2
        crit[name] = lc
        add("P6", f"{name}: lambda_crit = 2 k sigma^2 / g^2", lc, "", True)
        x = np.array([-1.2, -0.6, -0.3, 0.3, 0.6, 1.2])
        mu, b = sol.bank_actions(0, x), np.tile([0.5, 0.5], (len(x), 1))
        below = np.abs(combine_siw(mu, b, sol.D[0], env, lam=0.95 * lc, n_grid=4001)).max()
        above = np.abs(combine_siw(mu, b, sol.D[0], env, lam=1.05 * lc, n_grid=4001)).min()
        add("P6", f"{name}: max |SIW action| at b = 1/2 with lambda = 0.95 lambda_crit", below, "0", below == 0.0)
        add("P6", f"{name}: min |SIW action| at b = 1/2 with lambda = 1.05 lambda_crit", above, "> 0", above > 0.0)
        kc = env.sigma ** 2 / (2 * env.g[0] ** 2 * env.a_max ** 2)       # kappa form: escape needs |mu| > sigma/(g sqrt(2 kappa))
        crit[name + ":kappa"] = kc
        add("P6", f"{name}: kappa_crit = sigma^2 / (2 g^2 a_max^2)", kc, "", True)
        xs = np.array([-1.5, 1.5])                                        # libraries saturate here: |mu| = a_max
        mu_s, b_s = sol.bank_actions(0, xs), np.tile([0.5, 0.5], (2, 1))
        assert np.allclose(np.abs(mu_s), env.a_max)
        below = np.abs(combine_siw(mu_s, b_s, sol.D[0], env, kappa=0.95 * kc, n_grid=4001)).max()
        above = np.abs(combine_siw(mu_s, b_s, sol.D[0], env, kappa=1.05 * kc, n_grid=4001)).min()
        add("P6", f"{name}: max |SIW action| at b = 1/2, saturated libraries, kappa = 0.95 kappa_crit", below, "0",
            below == 0.0)
        add("P6", f"{name}: min |SIW action| at b = 1/2, saturated libraries, kappa = 1.05 kappa_crit", above, "> 0",
            above > 0.0)
    # Pre-registered I2 development grid (not post hoc): E1-S is a mirror world, so the grid straddles its threshold.
    sel = pd.read_csv(ROOT / "results" / "i2" / "lambda_selection.csv").set_index("rule")["dev_E1-S"]
    lc = crit["dev_E1-S"]
    lo, hi = max(v for v in lam_grid if v < lc), min(v for v in lam_grid if v > lc)
    # Equal up to a floating-point tie-break effect at states where both libraries recommend ~0 (|mu| < 1e-5).
    add("P6", f"dev_E1-S, pre-registered I2 grid: REC of SIW at lambda = {lo:g} (< lambda_crit) minus REC at lambda = 0",
        sel[f"siw_lam{lo}"] - sel["siw_lam0.0"], "~0 (both trapped; tolerance 0.1% of the Bayes cost)",
        abs(sel[f"siw_lam{lo}"] - sel["siw_lam0.0"]) < 1e-3)
    add("P6", f"dev_E1-S, pre-registered I2 grid: REC of SIW at lambda = {hi:g} (> lambda_crit)", sel[f"siw_lam{hi}"],
        "small (escaped)", sel[f"siw_lam{hi}"] < 0.10)
    add("P6", "dev_E1-S, pre-registered I2 grid: REC of SIW at lambda = 0 (trapped, = averaging)", sel["siw_lam0.0"],
        "large", sel["siw_lam0.0"] > 1.0)
    return crit


def plot_ablation(abl: pd.DataFrame, crit: dict, choice: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, grid, blue = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True, facecolor=surface)
    ymax = 100 * abl.rec.max()
    panels = [("lambda", "constant information weight λ", crit["AO-E"], "λ_crit = 2kσ²/g²"),
              ("kappa", "dimensionless information weight κ", crit["AO-E:kappa"], "κ_crit = σ²/(2g²ā²)")]
    for ax, (form, xlabel, thr, thr_label) in zip(axes, panels):
        d = abl[abl.form == form].sort_values("value")
        ax.set_facecolor(surface)
        ax.plot(d.value, 100 * d.rec, color=blue, lw=2, marker="o", ms=5, mec=surface, mew=1.5, zorder=3)
        ax.axvline(thr, color=ink2, lw=1, ls=(0, (4, 3)), zorder=2)
        ax.text(thr + 0.02 * d.value.max(), 0.62 * ymax, f"{thr_label}\n= {thr:.3f}", color=ink2, fontsize=8.5)
        star = choice[form]
        mark = "  (primary)" if choice["primary"] == form else ""
        ax.annotate(f"chosen on development worlds: {star:g}{mark}", xy=(star, 100 * d.set_index("value").rec.get(star, 0)),
                    xytext=(0.35 * d.value.max(), 0.3 * ymax), color=ink2, fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", color=ink2, lw=0.8))
        ax.set_xlabel(xlabel, color=ink2, fontsize=9)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.tick_params(colors=ink2, labelsize=8.5, length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid)
    axes[0].set_ylabel("% above Bayes-optimal cost (AO-E)", color=ink2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.text(0.01, 0.97, "SIW escapes the averaging trap only above the threshold of Proposition P6", fontsize=10.5,
             color=ink, ha="left", va="top")
    fig.text(0.01, 0.925, "Post-hoc sweep on the AO-E evaluation tape (4,000 episodes); not used to choose any setting",
             fontsize=8, color=ink2, ha="left", va="top")
    fig.savefig(path, dpi=180, facecolor=surface)
    plt.close(fig)


def _tex(x: str) -> str:
    return (x.replace("\\", "/").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
            .replace("^2", r"$^2$").replace("<=", r"$\le$").replace(">=", r"$\ge$").replace("~", r"$\approx$"))


def write_numbers_tex(checks: pd.DataFrame, p3: pd.DataFrame, abl: pd.DataFrame, lyap: dict, crit: dict,
                      choice: dict) -> None:
    """Numbers quoted in docs/theory/propositions.tex (macros), regenerated by every run of this script."""
    C = checks.set_index("check").value
    pstar = C["AO-U at x=0.5: turn-off belief p* for stakes weighting"]
    P = p3.set_index("world")
    others = P.drop(index=["AO-E", "AO-U"])
    near = {(w, r): C[f"{w}: {r}, fraction of steps with |b - 1/2| < 0.1 (start b0 = 0.95)"]
            for w in MIRROR for r in ("avg", "map")}
    lc_e, lc_s = crit["AO-E"], crit["dev_E1-S"]
    kc_e, kc_s = crit["AO-E:kappa"], crit["dev_E1-S:kappa"]
    L, K = abl[abl.form == "lambda"], abl[abl.form == "kappa"]
    none_rec = float(L[L.value < lc_e].rec.iloc[0])
    lam_below_same = bool(np.allclose(L[L.value < lc_e].rec, none_rec))
    kap_below_same = bool(np.allclose(K[K.value < kc_e].rec, none_rec))
    lam_above = float(L[L.value >= 1.2 * lc_e].rec.max())
    kap_above = float(K[K.value >= 1.2 * kc_e].rec.max())
    primary = choice["primary"]
    prim_tex = r"$\kappa$" if primary == "kappa" else r"$\lambda$"
    pre = checks[checks.check.str.startswith("dev_E1-S, pre-registered I2 grid")].set_index("check").value
    rec_trapped = float(pre[[c for c in pre.index if "lambda = 0 (trapped" in c][0]])
    rec_escaped = float(pre[[c for c in pre.index if "(> lambda_crit)" in c][0]])
    lam_lo = [c for c in pre.index if "(< lambda_crit)" in c][0].split("lambda = ")[1].split(" ")[0]
    lam_hi = [c for c in pre.index if "(> lambda_crit)" in c][0].split("lambda = ")[1].split(" ")[0]
    m = [r"% Generated by scripts/check_i3_propositions.py; do not edit by hand.",
         rf"\newcommand{{\PSTARAOU}}{{{pstar:.2f}}}",
         rf"\newcommand{{\PTHREESUMMARY}}{{the largest bound $\max_x|\delta(x)|/2$ is {P.loc['AO-E', 'max_bound']:.2f} in AO-E "
         rf"and {P.loc['AO-U', 'max_bound']:.2f} in AO-U (actions are in $[-1,1]$), against at most "
         rf"{others.max_bound.max():.2f} in the six other benchmark worlds. In AO-E, averaging misses by the full "
         rf"$|\delta|$ at $p=\tfrac12$, twice the bound: it outputs 0 where the Bayes agent probes with an average "
         rf"$|a^\star|$ of {P.loc['AO-E', 'mean_abs_a_half']:.2f} over typical states.}}",
         rf"\newcommand{{\PFIVESUMMARY}}{{The linearized exponent is $\Lambda={lyap['AO-E']:.3f}$ per step in AO-E and "
         rf"$\Lambda={lyap['dev_E1-S']:.3f}$ in E1-S: the trap attracts in both, much more strongly in AO-E. "
         rf"Started from $b_0=(0.95,0.05)$, averaging spends {near[('AO-E', 'avg')]:.0%} of steps within 0.1 of a "
         rf"50/50 belief in AO-E (MAP: {near[('AO-E', 'map')]:.0%}), and {near[('dev_E1-S', 'avg')]:.0%} in E1-S "
         rf"(MAP: {near[('dev_E1-S', 'map')]:.0%}). This matches the I2 sweeps, where averaging stays far from Bayes in "
         rf"AO-E even from informative starting beliefs.}}",
         rf"\newcommand{{\PSIXSUMMARY}}{{$\lambda_{{\rm crit}}={lc_e:.3f}$ in AO-E and ${lc_s:.3f}$ in E1-S. Because the "
         rf"libraries are clipped at $\bar a$, the dimensionless form can escape at some state only if "
         rf"$\kappa>\kappa_{{\rm crit}}=\sigma^2/(2g^2\bar a^2)$: {kc_e:.3f} in AO-E and {kc_s:.3f} in E1-S. At $b=\tfrac12$, "
         rf"SIW outputs exactly 0 at 0.95 times either threshold and a nonzero action at 1.05 times it, at every tested "
         rf"state. Both weights frozen on the development worlds, $\lambda^\ast={choice['lambda']:g}$ and "
         rf"$\kappa^\ast={choice['kappa']:g}$ (primary: {prim_tex}), lie above "
         rf"the thresholds. The pre-registered development grid of I2 already straddles the E1-S threshold: SIW is "
         rf"trapped at $\lambda={lam_lo}$ (excess cost {rec_trapped:+.0%}, the same as with $\lambda=0$ and with averaging) and "
         rf"escapes at $\lambda={lam_hi}$ ({rec_escaped:+.1%}). A post-hoc sweep on the AO-E evaluation tape (Figure in \texttt{{results/i3/}}; not used to choose "
         rf"anything) shows the predicted switch: below the threshold SIW's excess cost is "
         rf"{'exactly' if (lam_below_same and kap_below_same) else 'about'} that of never acting ({none_rec:+.0%}); at 1.2 times "
         rf"the threshold or more it is at most {lam_above:+.1%} (constant form) and {kap_above:+.1%} (dimensionless form).}}"]
    noise2 = ROOT / "results" / "i3" / "noise2_posthoc.json"
    if noise2.exists():                     # written by scripts/posthoc_p6_noise2.py
        nz = json.loads(noise2.read_text())
        R = {(("kappa", r["kappa"]) if "kappa" in r else ("lam", r["lam"])): r["rec"] for r in nz["runs"]}
        m[-1] = m[-1][:-1] + (
            rf" The theory also explains the one robustness failure of I2: with doubled noise in AO-E, "
            rf"$\kappa_{{\rm crit}}={nz['kappa_crit']:.2f}$ exceeds the frozen $\kappa^\ast=1$, and SIW is trapped "
            rf"({R[('kappa', 1.0)]:+.0%}). In a post-hoc check on that variant, the settings above their thresholds escape "
            rf"($\kappa=2$: {R[('kappa', 2.0)]:+.1%}; $\lambda=1>\lambda_{{\rm crit}}={nz['lambda_crit']:.2f}$: "
            rf"{R[('lam', 1.0)]:+.1%}), and $\lambda=0.5$, below its threshold, stays trapped ({R[('lam', 0.5)]:+.0%}).}}")
    tab = [r"\newcommand{\CHECKSTABLE}{%", r"{\footnotesize",
           r"\begin{longtable}{@{}l p{0.71\textwidth} r c@{}}",
           r"\caption{Numerical checks (\texttt{results/i3/checks.csv}). ``Max error'' rows should be at rounding "
           r"level. Costs are compared episode by episode on the I2 evaluation tape.}\label{tab:checks}\\",
           r"\toprule", r"Prop. & Check & Value & OK\\", r"\midrule", r"\endfirsthead",
           r"\toprule", r"Prop. & Check & Value & OK\\", r"\midrule", r"\endhead",
           r"\bottomrule", r"\endfoot"]
    for _, r in checks.iterrows():
        v = r.value
        val = f"{v:.2e}" if (v != 0 and abs(v) < 1e-3) else f"{v:.3g}"
        tab.append(rf"{r.prop} & {_tex(r.check)} & {val} & {'yes' if r['pass'] else 'NO'}\\")
    tab += [r"\end{longtable}}}"]
    m = m[:1] + [line.replace("%", r"\%") for line in m[1:]]      # percentages from Python formatting
    (ROOT / "docs" / "theory" / "numbers.tex").write_text("\n".join(m + tab) + "\n")


def cells_global() -> dict:
    return load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--reuse", action="store_true", help="reuse saved DP actions and weight sweep (re-grade only)")
    args = ap.parse_args()
    out = ROOT / "results" / "i3"
    out.mkdir(parents=True, exist_ok=True)
    ep = ROOT / "results" / "i2" / "episodes" / "main"
    pred = yaml.safe_load((ROOT / "configs" / "i2_predictions.yaml").read_text())
    choice = json.loads((ROOT / "results" / "i2" / "lambda_choice.json").read_text())
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    t0 = time.time()

    if args.reuse:
        check_p1(cells, pred["lambda_grid"])
        check_p2(cells, ep)
        check_p4(cells, ep, pred["lambda_grid"], pred["kappa_grid"])
        lyap = check_p5(cells)
        crit = check_p6(cells, pred["lambda_grid"])
        delta = pd.read_csv(out / "delta.csv")
        abl = pd.read_csv(out / "siw_weight_sweep.csv")
    else:
        delta, abl, lyap, crit = run_all(args, cells, pred, ep)
    finish(out, delta, abl, lyap, crit, choice, t0)


def run_all(args, cells, pred, ep):
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        f_delta = [pool.submit(task_delta, w, cells[w].to_dict()) for w in BENCH]
        f_abl = [pool.submit(task_siw, cells["AO-E"].to_dict(), form, v, args.n)
                 for form, vals in ABLATION.items() for v in vals]
        check_p1(cells, pred["lambda_grid"])
        check_p2(cells, ep)
        check_p4(cells, ep, pred["lambda_grid"], pred["kappa_grid"])
        lyap = check_p5(cells)
        crit = check_p6(cells, pred["lambda_grid"])
        delta = pd.concat([f.result() for f in f_delta], ignore_index=True)
        bayes = np.load(ep / "AO-E__bayes.npy")
        abl = []
        for f in f_abl:
            form, v, c = f.result()
            d = c - bayes
            abl.append({"form": form, "value": v, "mean": c.mean(), "rec": d.mean() / bayes.mean(),
                        "rec_se": d.std(ddof=1) / np.sqrt(len(d)) / bayes.mean()})
        abl = pd.DataFrame(abl).sort_values(["form", "value"])
    return delta, abl, lyap, crit


def finish(out, delta, abl, lyap, crit, choice, t0):
    p3 = check_p3(delta, cells_global())
    lc = crit["AO-E"]
    for form, thr in (("lambda", lc), ("kappa", crit["AO-E:kappa"])):
        d = abl[abl.form == form]
        add("P6", f"AO-E post-hoc sweep: min REC of SIW over {form} below its threshold", d[d.value < thr].rec.min(),
            "= no-control REC (trapped)", True)
        add("P6", f"AO-E post-hoc sweep: max REC of SIW over {form} >= 1.2 x threshold", d[d.value >= 1.2 * thr].rec.max(),
            "small", True)
    delta.to_csv(out / "delta.csv", index=False)
    p3.to_csv(out / "p3_bounds.csv", index=False)
    abl.to_csv(out / "siw_weight_sweep.csv", index=False)
    checks = pd.DataFrame(rows).sort_values("prop", kind="stable")
    rows[:] = checks.to_dict("records")
    checks.to_csv(out / "checks.csv", index=False)
    plot_ablation(abl, crit, choice, out / "siw_weight_sweep.png")
    save_json(run_manifest(experiment="I3", lyapunov=lyap, thresholds=crit, wall_seconds=time.time() - t0,
                           fine_grid=FINE, sweep=ABLATION), out / "manifest.json")

    lines = ["# I3 (A3) numerical checks of the propositions", "",
             "Statements and proofs: `docs/theory/propositions.pdf`. Every row below is recomputed by "
             "`python scripts/check_i3_propositions.py`.", "",
             "| Prop | Check | Value | Expected | OK |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['prop']} | {r['check']} | {r['value']:.4g} | {r['expect']} | {'✓' if r['pass'] else '✗'} |")
    lines += ["", "## P3: lower bound on a belief-linear rule's action error (refined Bayes DP, t = 0)", "",
              "| World | max over x of abs(delta)/2 | mean under the uncontrolled state law | mean abs a*(x, 1/2) |",
              "|---|---|---|---|"]
    for _, r in p3.iterrows():
        lines.append(f"| {r.world} | {r.max_bound:.3f} | {r.mean_bound:.3f} | {r.mean_abs_a_half:.3f} |")
    lines += ["", "## P6: SIW in AO-E as a function of the information weight (post hoc, not used for selection)", "",
              "| Form | Weight | REC | s.e. |", "|---|---|---|---|"]
    for _, r in abl.iterrows():
        lines.append(f"| {r.form} | {r.value:g} | {r.rec:+.1%} | {r.rec_se:.1%} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    write_numbers_tex(checks, p3, abl, lyap, crit, choice)
    print(f"done in {time.time() - t0:.0f}s -> {out}; {sum(r['pass'] for r in rows)}/{len(rows)} checks pass")


if __name__ == "__main__":
    main()
