#!/usr/bin/env python
"""X4 calibration (before any learning run): do market regimes have out-of-sample decision value for allocation, and
how do the combination rules compare when the regime-known allocations are known in closed form?

Data: the Fama-French daily market excess return (public; scripts/fetch_french_factors.py). A two-state Gaussian HMM
is fitted on 1927-1990 only; its causal belief, propagated one day ahead, sets the next day's allocation to the market
(the rest in T-bills). Regime-known allocations are mean-variance optimal, a_i = clip(mu_i / (gamma s_i), 0, A_MAX),
with s_i = sigma_i^2 + mu_i^2 and gamma set so that the one-regime allocation on 1927-1990 equals 1.
Rules: averaging, MAP, SIW's curvature stakes (k_i = gamma s_i, P1) and regret stakes (P10; for this utility the
belief-weighted regret minimiser is the Bayes one-day allocation, clipped to the libraries' range), against holding the
market and the one-regime allocation. Actions do not move prices, so SIW's information term is constant (P4).

Scored on the validation period 1991-2007 only; 2008 onward is kept untouched for the test of the learning experiment.
Usage:  python -I scripts/x4_allocation_calibration.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from protorl.filters.hmm import GaussianHMM
from protorl.utils import run_manifest, save_json

FIT = ("1927-01-01", "1990-12-31")
VAL = ("1991-01-01", "2007-12-31")
A_MAX = 1.5
COST = 0.0005            # per unit of allocation traded
BLOCK, N_BOOT = 63, 2000


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data_public" / "french" / "ff_daily.csv", parse_dates=["date"]).set_index("date")
    return df[df.index >= pd.Timestamp(FIT[0])]


def rules(p_calm: np.ndarray, hmm: GaussianHMM, gamma: float) -> dict[str, np.ndarray]:
    mu, s = hmm.mean, hmm.var + hmm.mean ** 2
    a_star = np.clip(mu / (gamma * s), 0.0, A_MAX)                       # (calm, volatile)
    b = np.c_[p_calm, 1 - p_calm]
    k = gamma * s
    bayes = (b @ mu) / (gamma * (b @ s))
    out = {"avg": b @ a_star,
           "map": np.where(p_calm >= 0.5, a_star[0], a_star[1]),
           "stakes_curvature": (b * k) @ a_star / (b @ k),
           "stakes_regret": np.clip(bayes, a_star.min(), a_star.max()),
           "hold_market": np.ones_like(p_calm)}
    return out, a_star


def hold_every(a: np.ndarray, k: int) -> np.ndarray:
    """Rebalance only every k days (the allocation set on a rebalancing day is held until the next one)."""
    return a[(np.arange(len(a)) // k) * k]


def score(a: np.ndarray, r: np.ndarray, gamma: float, cost: float = COST) -> dict:
    turn = np.abs(np.diff(np.r_[a[0], a]))
    x = a * r - cost * turn                                              # daily excess return of the portfolio
    wealth = np.cumsum(np.log1p(x))
    dd = (wealth - np.maximum.accumulate(wealth)).min()
    q = np.quantile(x, 0.05)
    return {"ce_annual": 252 * (x.mean() - 0.5 * gamma * (x ** 2).mean()), "mean_annual": 252 * x.mean(),
            "vol_annual": np.sqrt(252) * x.std(), "sharpe": np.sqrt(252) * x.mean() / x.std(),
            "cvar5_daily": x[x <= q].mean(), "max_drawdown": np.expm1(dd), "turnover_annual": 252 * turn.mean(),
            "mean_allocation": a.mean()}


def block_bootstrap_ce(xa: np.ndarray, xb: np.ndarray, gamma: float, seed: int = 0) -> tuple[float, float, float]:
    """Paired circular block bootstrap of the annual certainty-equivalent difference (a minus b)."""
    rng = np.random.default_rng(seed)
    n = len(xa)
    u = lambda x: 252 * (x.mean(-1) - 0.5 * gamma * (x ** 2).mean(-1))
    starts = rng.integers(0, n, (N_BOOT, int(np.ceil(n / BLOCK))))
    idx = ((starts[:, :, None] + np.arange(BLOCK)) % n).reshape(N_BOOT, -1)[:, :n]
    d = u(xa[idx]) - u(xb[idx])
    return float(u(xa) - u(xb)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))


def main() -> None:
    t0 = time.time()
    df = load()
    y = df.mkt_rf.values
    fit = (df.index >= pd.Timestamp(FIT[0])) & (df.index <= pd.Timestamp(FIT[1]))
    hmm = GaussianHMM.fit(y[fit], R=2, n_init=4, seed=0, max_iter=300)
    filt = hmm.filter(y)                                                 # P(z_t | returns up to t)
    pred = np.r_[[hmm.pi], (filt @ hmm.A)[:-1]]                          # belief for day t from returns up to t-1
    gamma = y[fit].mean() / y[fit].var()
    acts, a_star = rules(pred[:, 0], hmm, gamma)
    acts["one_regime"] = np.full(len(y), np.clip(y[fit].mean() / (gamma * (y[fit] ** 2).mean()), 0, A_MAX))
    out = ROOT / "results" / "x4_calibration"
    out.mkdir(parents=True, exist_ok=True)
    periods = {"validation 1991-2007": VAL, "1991-1999": ("1991-01-01", "1999-12-31"), "2000-2007": ("2000-01-01", "2007-12-31")}
    rows = []
    for pname, (lo, hi) in periods.items():
        m = (df.index >= pd.Timestamp(lo)) & (df.index <= pd.Timestamp(hi))
        for name, a in acts.items():
            rows.append({"period": pname, "rule": name, **score(a[m], y[m], gamma)})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "scores.csv", index=False)
    mval = (df.index >= pd.Timestamp(VAL[0])) & (df.index <= pd.Timestamp(VAL[1]))
    xs = {n: a[mval] * y[mval] - COST * np.abs(np.diff(np.r_[a[mval][0], a[mval]])) for n, a in acts.items()}
    boots = {f"{a} minus {b}": block_bootstrap_ce(xs[a], xs[b], gamma)
             for a, b in [("stakes_regret", "avg"), ("stakes_regret", "map"), ("stakes_curvature", "avg"),
                          ("stakes_regret", "one_regime"), ("avg", "one_regime"), ("stakes_regret", "stakes_curvature")]}
    unc = float(((pred[mval, 0] > 0.1) & (pred[mval, 0] < 0.9)).mean())
    # variants fixed before looking at them; all are reported
    variants = {"baseline (daily, gamma, 5 bp)": (1, 1.0, COST), "weekly rebalancing": (5, 1.0, COST),
                "twice as risk averse": (1, 2.0, COST), "1 bp trading cost": (1, 1.0, 0.0001)}
    vrows = []
    for vname, (k, gmul, cost) in variants.items():
        g = gamma * gmul
        va, _ = rules(pred[:, 0], hmm, g)
        va["one_regime"] = np.full(len(y), np.clip(y[fit].mean() / (g * (y[fit] ** 2).mean()), 0, A_MAX))
        sc = {n: score(hold_every(a, k)[mval], y[mval], g, cost)["ce_annual"] for n, a in va.items()}
        vrows.append({"variant": vname, **sc})
    vt = pd.DataFrame(vrows)
    vt.to_csv(out / "variants.csv", index=False)
    lines = ["# X4 calibration: market regimes and allocation (validation period only)", "",
             f"HMM fitted on {FIT[0][:4]}-{FIT[1][:4]} daily excess returns: calm mean {hmm.mean[0] * 252:+.1%}/yr, vol "
             f"{np.sqrt(hmm.var[0] * 252):.1%}/yr; volatile mean {hmm.mean[1] * 252:+.1%}/yr, vol {np.sqrt(hmm.var[1] * 252):.1%}/yr; "
             f"stay probabilities {hmm.A[0, 0]:.4f}, {hmm.A[1, 1]:.4f}. Risk aversion gamma = {gamma:.2f} (one-regime "
             f"allocation 1). Regime-known allocations: calm {a_star[0]:.2f}, volatile {a_star[1]:.2f} (cap {A_MAX}). "
             f"Belief uncertain (0.1 < P(calm) < 0.9) on {unc:.0%} of validation days. Trading cost {COST * 1e4:.0f} bp per unit.", ""]
    for pname in periods:
        lines += [f"## {pname}", "", "| Rule | CE (annual) | Mean | Vol | Sharpe | CVaR5 (daily) | Max drawdown | Turnover/yr | Mean allocation |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in tab[tab.period == pname].iterrows():
            lines.append(f"| {r.rule} | {r.ce_annual:+.2%} | {r.mean_annual:+.2%} | {r.vol_annual:.2%} | {r.sharpe:.2f} | "
                         f"{r.cvar5_daily:+.2%} | {r.max_drawdown:+.1%} | {r.turnover_annual:.1f} | {r.mean_allocation:.2f} |")
        lines.append("")
    lines += ["## Certainty-equivalent differences, validation 1991-2007 (paired circular block bootstrap, 63-day blocks)", "",
              "| Comparison | CE difference (annual) | 95% interval |", "|---|---|---|"]
    lines += [f"| {k} | {v[0]:+.2%} | [{v[1]:+.2%}, {v[2]:+.2%}] |" for k, v in boots.items()]
    lines += ["", "## Variants fixed in advance (annual certainty equivalent, validation 1991-2007)", "",
              "| Variant | " + " | ".join(c for c in vt.columns if c != "variant") + " |", "|---|" + "---|" * (len(vt.columns) - 1)]
    lines += ["| " + r.variant + " | " + " | ".join(f"{r[c]:+.2%}" for c in vt.columns if c != "variant") + " |"
              for _, r in vt.iterrows()]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="X4 calibration", fit=FIT, val=VAL, a_max=A_MAX, cost=COST, gamma=gamma,
                           hmm={"mean": hmm.mean.tolist(), "var": hmm.var.tolist(), "A": hmm.A.tolist()},
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
