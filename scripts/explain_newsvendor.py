#!/usr/bin/env python
"""Explanation card for one decision of the regime-aware case-based newsvendor (R5c, uncensored, critical ratio 0.7)
on one Rossmann store. The order is today's tracked level times one real past day's deviation: the critical-ratio
quantile of the belief-weighted mixture of the regimes' case libraries. The model is R5c's, fitted to this store
alone (the benchmark fits all stores in one batch, so the EM starting points differ).

Usage:  python scripts/explain_newsvendor.py --store 262 [--date 2014-12-15 | --auto]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.stats import norm

import r5_newsvendor_benchmark as R

ALPHA, K, CR = 0.3, 4, 0.7
OUT = ROOT / "results" / "explain"


def store_series(store: int):
    z = np.load(R.DATA / "rossmann_customers.npz", allow_pickle=True)
    i = list(z["stores"]).index(store)
    m = (z["open"][i] == 1) & np.isfinite(z["customers"][i]) & (z["customers"][i] > 0)
    dates = pd.to_datetime(z["dates"])[m]
    return z["customers"][i][m].astype(float), dates


def replay(d: np.ndarray, wd: np.ndarray):
    """R5c's uncensored loop for one series; yields the decision internals of every day after the burn-in."""
    sc = d[:R.BURN].mean()
    x = d / sc
    y = np.log1p(x)
    off = np.zeros(7)
    for k in range(7):
        if (wd[:R.BURN] == k).sum() >= 2:
            off[k] = y[:R.BURN][wd[:R.BURN] == k].mean() - y[:R.BURN].mean()
    lvl = (y[:R.BURN] - off[wd[:R.BURN]])[:7].mean()
    dev = np.full(len(y), np.nan)
    for t in range(R.BURN):
        dev[t] = y[t] - off[wd[t]] - lvl
        lvl += ALPHA * dev[t]
    for t0 in range(R.BURN, len(y), R.REFIT):
        mu, var, A, gam = R.fit_ghmm_batch(dev[None, :t0], np.ones((1, t0), bool), K, R.N_STARTS, R.SEED)
        mu, sd, A, lab = mu[0], np.sqrt(var[0]), A[0], gam[0].argmax(1)
        b = np.full(K, 1.0 / K)
        for t in range(t0):
            if t:
                b = b @ A
            lk = norm.logpdf(dev[t], mu, sd)
            b = b * np.exp(lk - lk.max()); b /= b.sum()
        for t in range(t0, min(t0 + R.REFIT, len(y))):
            bp = b @ A
            base = lvl + off[wd[t]]
            libs = [np.flatnonzero(lab == k) for k in range(K)]
            idx = np.concatenate([v for v in libs if len(v)])
            w = np.concatenate([np.full(len(v), bp[k] / len(v)) for k, v in enumerate(libs) if len(v)])
            o = np.argsort(dev[idx])
            cw = np.cumsum(w[o]) / w.sum()
            j = idx[o][min(np.searchsorted(cw, CR - 1e-12), len(idx) - 1)]
            per_regime = [float(np.quantile(dev[v], CR, method="inverted_cdf")) if len(v) else np.nan for v in libs]
            yield {"t": t, "sc": sc, "base": base, "lvl": lvl, "off": off[wd[t]], "bp": bp, "mu": mu, "libs": libs,
                   "case": j, "dq": dev[j], "order": max(0.0, float(np.expm1(base + dev[j]))) * sc,
                   "per_regime": [max(0.0, float(np.expm1(base + q))) * sc for q in per_regime], "demand": x[t] * sc}
            dev[t] = y[t] - base
            lk = norm.logpdf(dev[t], mu, sd)
            b = bp * np.exp(lk - lk.max()); b /= b.sum()
            lvl += ALPHA * dev[t]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=int, default=262)
    ap.add_argument("--date", default=None)
    ap.add_argument("--auto", action="store_true", help="first day from 2014-12-01 whose belief is split (max < 0.7)")
    args = ap.parse_args()
    d, dates = store_series(args.store)
    wd = dates.dayofweek.values
    pick = None
    for r in replay(d, wd):
        day = dates[r["t"]]
        if args.date and day == pd.Timestamp(args.date):
            pick = r
        elif args.auto and day >= pd.Timestamp("2014-12-01") and r["bp"].max() < 0.7:
            pick = r
        if pick is not None:
            break
    if pick is None:
        sys.exit("no such day")
    r = pick
    cust = lambda v: max(0.0, float(np.expm1(r["base"] + v))) * r["sc"]
    f0 = cust(0.0)
    names = [f"regime {k + 1} (typically {cust(m) - f0:+.0f})" for k, m in enumerate(r["mu"])]
    lines = [f"# Store {args.store}, {dates[r['t']]:%a %d %b %Y}: order {r['order']:.0f} customers' worth "
             f"(critical ratio {CR}); realized demand {r['demand']:.0f}", "",
             f"- Forecast before deviations (tracked level and the {dates[r['t']]:%A} effect): {f0:.0f}.",
             "- Belief over the regimes of the deviation, and each regime's library of real past days:"]
    for k in range(K):
        lines.append(f"  - {names[k]}: belief {r['bp'][k]:.2f}; {len(r['libs'][k])} past days; "
                     f"order if certain {r['per_regime'][k]:.0f}")
    j = r["case"]
    k_case = next(k for k in range(K) if j in set(r["libs"][k]))
    lines += [f"- Order {r['order']:.0f} = the forecast shifted by the deviation of {dates[j]:%a %d %b %Y} "
              f"({cust(r['dq']) - f0:+.0f}, a day of {names[k_case]}): the {CR:.0%} quantile of the belief-weighted "
              f"libraries."]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"rossmann_{args.store}_{dates[r['t']]:%Y%m%d}.md"
    f.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
