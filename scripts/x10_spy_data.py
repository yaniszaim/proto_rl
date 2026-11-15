#!/usr/bin/env python
"""X10: inspection of the corrected SPY panel (schema v3) before any X10 learning run, and the check that the panel
feeds ProtoHedge's gym with R3's accounting.

The panel is the researcher's corrected contract panel (deephedging moveable prototypes copy/Data/CORRECTED_PANEL),
built from licensed WRDS data (OptionMetrics, CRSP). This script reads it and writes AGGREGATES ONLY
(results/x10/SPY_DATA.md); no per-episode number leaves the machine's git-ignored data folders.

Checks (each printed with PASS/FAIL):
  1. integrity: shapes, finite values, 21 strictly increasing trading dates per episode, calendar gaps;
  2. the contract: strike/S0 (at the money), days to expiry at the start and at the end of the episode;
  3. the liability: premium = the option's first quoted price; terminal value >= intrinsic value; payoff range;
  4. hedge gains: g_t - (S_{t+1} - S_t) is the dividend (zero except on ex-days, about four a year);
  5. deltas in [0, 1]; the panel's delta against Black-Scholes delta from the panel's implied vol;
  6. implied vol range; realised vs implied volatility;
  7. R3's analytic delta hedge recomputed per split matches R3's committed aggregates (results/r3/runs.csv);
  8. ProtoHedge's gym accounting (gains = payoff + sum_t a_t hedges_t - sum_t |a_t| cost_t, hedges_t = the gain of
     one unit held from t to the end) equals R3's net gain minus R3's terminal liquidation cost, path by path.

  python scripts/x10_spy_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_r3_hedging as R3                                   # R3's loader, splits and accounting (unchanged)

OUT = ROOT / "results" / "x10"
TICKER = "SPY"


def gym_gains(h: np.ndarray, d: dict, idx: np.ndarray) -> np.ndarray:
    """ProtoHedge's gym accounting for positions h (after trading at each step): actions a_t = h_t - h_{t-1};
    hedges_t = sum_{u >= t} g_u (one unit held from t to the end); gains = payoff + sum a_t hedges_t - sum |a_t| c_t."""
    g = d["g"][idx]
    hedges = np.cumsum(g[:, ::-1], axis=1)[:, ::-1]
    a = np.diff(h, axis=1, prepend=0.0)
    return d["payoff"][idx] + (a * hedges).sum(1) - (np.abs(a) * d["cost"][idx]).sum(1)


def main() -> None:
    z = np.load(R3.PANEL / "episodes" / f"{TICKER}_contract_episodes_v3.npz", allow_pickle=False)
    d = R3.load(TICKER)
    sp = R3.split_indices(d)
    n = len(d["payoff"])
    rep, ok = [], {}

    def check(name: str, passed: bool, detail: str) -> None:
        ok[name] = bool(passed)
        rep.append(f"| {name} | {'PASS' if passed else 'FAIL'} | {detail} |")

    # 1. integrity
    arrays = {k: z[k] for k in ("spot", "spot_adjusted", "hedge_gain", "option_price", "option_delta", "option_vega",
                                "ivol", "option_spread", "strike", "premium", "terminal_liability")}
    shapes_ok = (z["spot"].shape == (n, 21) and z["dates"].shape == (n, 21)
                 and all(z[k].shape == (n, 20) for k in ("hedge_gain", "option_price", "option_delta", "ivol")))
    finite = {k: int((~np.isfinite(v.astype(np.float64))).sum()) for k, v in arrays.items()}
    check("1a shapes", shapes_ok, f"{n} episodes, 20 steps (21 dates)")
    check("1b finite", sum(finite.values()) == 0, "non-finite values: " + ", ".join(f"{k} {v}" for k, v in finite.items() if v) if sum(finite.values()) else "none")
    dts = z["dates"].astype(np.int64)
    inc = bool((np.diff(dts, axis=1) > 0).all())
    gaps = np.diff(dts, axis=1)
    check("1c dates", inc, f"strictly increasing in every episode; calendar gap between steps: median {np.median(gaps):.0f} d, "
          f"max {gaps.max()} d, gaps > 4 d: {int((gaps > 4).sum())} of {gaps.size}")
    starts = pd.to_datetime(dts[:, 0], unit="D")
    ends = pd.to_datetime(dts[:, -1], unit="D")
    spacing = np.diff(np.sort(dts[:, 0]))
    per_year = pd.Series(starts.year).value_counts().sort_index()
    rep_sched = (f"first start {starts.min().date()}, last end {ends.max().date()}; start spacing median "
                 f"{np.median(spacing):.0f} calendar days (consecutive episodes overlap); per year "
                 f"{per_year.min()}-{per_year.max()} episodes")

    # 2. the contract
    S = z["spot"].astype(np.float64)
    K = d["K"]                                                          # strike / S0 (R3's normalisation)
    dte0 = z["expiry_date"].astype(np.int64) - dts[:, 0]
    dteT = z["expiry_date"].astype(np.int64) - dts[:, -1]
    check("2a at the money", bool(np.abs(np.median(K) - 1) < 0.02 and np.quantile(np.abs(K - 1), 0.99) < 0.06),
          f"strike/S0 median {np.median(K):.4f}, 1st-99th pct {np.quantile(K, .01):.4f}-{np.quantile(K, .99):.4f}")
    check("2b expiry after the episode", bool((dteT >= 0).all()),
          f"days to expiry at start median {np.median(dte0):.0f} (range {dte0.min()}-{dte0.max()}); at the end median "
          f"{np.median(dteT):.0f} (range {dteT.min()}-{dteT.max()})")

    # 3. the liability
    prem = z["premium"].astype(np.float64)
    p0 = z["option_price"][:, 0].astype(np.float64)
    term = z["terminal_liability"].astype(np.float64)
    strike_abs = z["strike"].astype(np.float64)                         # in spot units (R3: K = strike / S0)
    intr = np.maximum(S[:, -1] - strike_abs, 0.0)
    check("3a premium = first price", bool(np.allclose(prem, p0, rtol=1e-5, atol=1e-6)),
          f"max |premium - option price at t0| = {np.abs(prem - p0).max():.2e}; premium/S0 median {np.median(prem / S[:, 0]):.4f}")
    tv = term - intr
    check("3b terminal value >= intrinsic", bool((tv >= -1e-3 * S[:, 0]).all()),
          f"time value at the end / S0: median {np.median(tv / S[:, 0]):.4f}, min {np.min(tv / S[:, 0]):.4f}; "
          f"episodes ending at expiry: {int((dteT == 0).sum())}")
    pay = d["payoff"]
    check("3c payoff range", bool(np.abs(pay).max() < 0.5),
          f"(premium - terminal)/S0: mean {pay.mean():+.5f}, 1st pct {np.quantile(pay, .01):+.4f}, 99th {np.quantile(pay, .99):+.4f}")

    # 4. hedge gains
    resid = (z["hedge_gain"].astype(np.float64) - np.diff(S, axis=1)) / S[:, :-1]
    big = np.abs(resid) > 1e-4
    days = pd.to_datetime(dts[:, 1:][big], unit="D")
    divdays = len(np.unique(dts[:, 1:][big]))
    yrs = (ends.max() - starts.min()).days / 365.25
    check("4 gains = price change + dividend", bool(np.median(np.abs(resid)) < 1e-6 and (resid[big] > 0).mean() > 0.95
                                                    and 3 <= divdays / yrs <= 5),
          f"|g - dS|/S median {np.median(np.abs(resid)):.1e}; {divdays} distinct ex-days with a residual > 1 bp "
          f"({divdays / yrs:.1f} a year), {100 * (resid[big] > 0).mean():.0f}% positive, median {np.median(resid[big]) * 1e4:.1f} bp")

    # 5. deltas
    dl = z["option_delta"].astype(np.float64)
    iv = z["ivol"].astype(np.float64)
    tau = (z["expiry_date"].astype(np.int64)[:, None] - dts[:, :20]) / 365.0
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S[:, :20] / strike_abs[:, None]) + 0.5 * iv ** 2 * tau) / (iv * np.sqrt(tau))
    bsd = norm.cdf(d1)
    m = np.isfinite(bsd)
    check("5a delta in [0, 1]", bool((dl >= 0).all() and (dl <= 1).all()),
          f"min {dl.min():.3f}, max {dl.max():.3f}; at the start median {np.median(dl[:, 0]):.3f}")
    check("5b delta = BS delta from the panel's ivol", bool(np.corrcoef(dl[m], bsd[m])[0, 1] > 0.98),
          f"correlation {np.corrcoef(dl[m], bsd[m])[0, 1]:.4f}, median |diff| {np.median(np.abs(dl[m] - bsd[m])):.4f} "
          f"(BS with zero rates and dividends)")

    # 6. implied vs realised vol
    lr = np.diff(np.log(S), axis=1)
    rv = lr.std(axis=1, ddof=1) * np.sqrt(252)
    check("6 implied vol", bool(0.03 < np.median(iv) < 0.6 and iv.min() > 0),
          f"ivol median {np.median(iv):.3f} (1st-99th pct {np.quantile(iv, .01):.3f}-{np.quantile(iv, .99):.3f}); realised vol "
          f"over the episode median {np.median(rv):.3f}; implied - realised median {np.median(iv[:, 0] - rv):+.3f}")

    # 7. R3's delta hedge, recomputed, against R3's committed aggregates
    r3 = pd.read_csv(ROOT / "results" / "r3" / "runs.csv")
    r3d = r3[(r3.family == "delta") & (r3.ticker == TICKER)].iloc[0]
    h_delta = np.clip(d["delta"], -R3.BOUND, R3.BOUND)
    rows7, diffs = [], []
    for s in ("analysis", "calibration", "test"):
        x = R3.net_gain(h_delta[sp[s]], d, sp[s])
        for stat, f in (("cvar05", lambda v: R3.cvar(v, .05)), ("cvar50", lambda v: R3.cvar(v, .5)), ("mean", np.mean)):
            mine, theirs = f(x), float(r3d[f"{s}_{stat}"])
            diffs.append(abs(mine - theirs))
            rows7.append(f"{s} {stat} {mine:+.6f} (R3 {theirs:+.6f})")
    check("7 R3's delta hedge reproduced", bool(max(diffs) < 1e-9), "; ".join(rows7))

    # 8. ProtoHedge's gym accounting vs R3's (no terminal liquidation in the gym)
    idx = np.arange(n)
    for name, h in (("delta", h_delta), ("unhedged", np.zeros_like(h_delta)), ("random", np.random.default_rng(0).normal(0.5, 0.3, h_delta.shape))):
        a = gym_gains(h, d, idx)
        b = R3.net_gain(h, d, idx) + np.abs(h[:, -1]) * d["tcost"][idx]
        diffs.append(np.abs(a - b).max())
    term_cost = np.abs(h_delta[:, -1]) * d["tcost"]
    check("8 gym accounting = R3's", bool(max(diffs[-3:]) < 1e-12),
          f"max |gym - (R3 + terminal cost)| over delta, unhedged and random positions: {max(diffs[-3:]):.1e}; R3's terminal "
          f"liquidation cost for the delta hedge: mean {term_cost.mean() * 1e4:.2f} bp of S0")

    # splits and P&L summary
    rows = ["| Split | Episodes | Start | End | Unhedged CVaR50 / CVaR5 | Delta hedge CVaR50 / CVaR5 (gym accounting) |",
            "|---|---|---|---|---|---|"]
    for s, ix in sp.items():
        u = gym_gains(np.zeros((len(ix), 20)), d, ix)
        dd = gym_gains(h_delta[ix], d, ix)
        rows.append(f"| {s} | {len(ix)} | {starts[ix].min().date()} | {ends[ix].max().date()} | {R3.cvar(u, .5):+.5f} / "
                    f"{R3.cvar(u, .05):+.5f} | {R3.cvar(dd, .5):+.5f} / {R3.cvar(dd, .05):+.5f} |")
    dropped = n - sum(len(v) for v in sp.values())

    OUT.mkdir(parents=True, exist_ok=True)
    text = ["# X10: the corrected SPY panel, inspected before any learning run", "",
            f"Source: CORRECTED_PANEL/episodes/{TICKER}_contract_episodes_v3.npz (licensed WRDS data, not in the repository); "
            "aggregates only. Units: prices normalised by each episode's first spot (S0 = 1).", "",
            f"Schedule: {rep_sched}. R3's splits (train: episodes ending before 2016; val 2016-2018; analysis 2019-2021; "
            f"calibration 2022-2024; test from 2025), {dropped} episodes straddling a boundary dropped.", "",
            "| Check | Result | Detail |", "|---|---|---|"] + rep + ["", *rows, ""]
    (OUT / "SPY_DATA.md").write_text("\n".join(text) + "\n")
    (OUT / "spy_data_checks.json").write_text(json.dumps(ok, indent=1))
    print("\n".join(text))
    print("ALL PASS" if all(ok.values()) else "SOME CHECKS FAILED: " + ", ".join(k for k, v in ok.items() if not v))


if __name__ == "__main__":
    main()
