#!/usr/bin/env python
"""R5c: the level-tracking variant of our regime-aware case-based newsvendor.

The level of log demand is tracked continuously (exponentially weighted, weekday-adjusted); a hidden regime governs the
one-step deviation from that level (e.g. calm, surge, drop). An HMM on past deviations, refitted every 28 days, gives
the belief; each state's case library holds its past deviations; the order is the critical-ratio quantile of the
belief-weighted mixture of deviations added to the current level (SIW's stakes action). Under censoring the HMM is fitted
on uncensored days, the filter uses the censored likelihood, libraries are Kaplan-Meier estimates, and a censored day
updates the level with the deviation's conditional mean given the stockout.
Protocol: docs/decision_log.md (R5c development and pre-registration).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from scipy.stats import norm

import r5_newsvendor_benchmark as R
from r5b_censored import km_quantile


def run_level(series: list[dict], crs, alpha: float, K: int, censored: bool = False) -> list[dict]:
    S = len(series)
    out = [{cr: np.full(len(s["x"]), np.nan) for cr in crs} for s in series]
    Ln = np.array([len(s["x"]) for s in series])
    T = Ln.max()
    # running state per series: observed log-demand, censor flags, deviations, level, weekday offsets
    st = []
    for s in series:
        y = np.log1p(s["x"])
        st.append({"y": y.copy(), "cf": np.zeros(len(y), bool), "dev": np.full(len(y), np.nan), "lvl": None,
                   "off": np.zeros(7)})
    for i, s in enumerate(series):                       # burn-in: weekday offsets and level from the first BURN days
        y, w = st[i]["y"][:R.BURN], s["wday"][:R.BURN]
        off = np.zeros(7)
        for k in range(7):
            if (w == k).sum() >= 2:
                off[k] = y[w == k].mean() - y.mean()
        st[i]["off"] = off
        lvl = (y - off[w])[:7].mean()
        for t in range(R.BURN):
            yd = y[t] - off[w[t]]
            st[i]["dev"][t] = yd - lvl
            lvl = lvl + alpha * (yd - lvl)
        st[i]["lvl"] = lvl
    for t0 in range(R.BURN, T, R.REFIT):
        live = np.where(Ln > t0)[0]
        if not len(live):
            break
        D = np.stack([st[i]["dev"][:t0] for i in live])
        M = np.stack([~st[i]["cf"][:t0] for i in live]) & np.isfinite(D)
        mu, var, A, gam = R.fit_ghmm_batch(np.nan_to_num(D), M, K, R.N_STARTS, R.SEED)
        lab = gam.argmax(2)
        sd = np.sqrt(var)
        for j, i in enumerate(live):
            s, z = series[i], st[i]
            w = s["wday"]
            bj = np.full(K, 1.0 / K)
            for t in range(t0):                                  # filtered belief through t0 - 1
                if t:
                    bj = bj @ A[j]
                lk = norm.logsf(D[j, t], mu[j], sd[j]) if z["cf"][t] else norm.logpdf(D[j, t], mu[j], sd[j])
                bj = bj * np.exp(lk - lk.max()); bj /= bj.sum()
            libs = [(D[j][lab[j] == k], z["cf"][:t0][lab[j] == k]) for k in range(K)]
            for t in range(t0, min(t0 + R.REFIT, Ln[i])):
                bp = bj @ A[j]
                vals = np.concatenate([v for v, _ in libs if len(v)])
                cfs = np.concatenate([c for v, c in libs if len(v)]).astype(int)
                wts = np.concatenate([np.full(len(v), bp[k] / len(v)) for k, (v, _) in enumerate(libs) if len(v)])
                base = z["lvl"] + z["off"][w[t]]
                for cr in crs:
                    if censored:
                        dq = km_quantile(vals, cfs, cr, wts / wts.sum())
                        dq = dq if np.isfinite(dq) else vals.max() + 0.1
                    else:
                        o = np.argsort(vals)
                        cw = np.cumsum(wts[o]) / wts.sum()
                        dq = vals[o][min(np.searchsorted(cw, cr - 1e-12), len(vals) - 1)]
                    out[i][cr][t] = max(0.0, float(np.expm1(base + dq)))
                # observe day t
                x = s["x"][t]
                if censored:
                    q = out[i][crs[0]][t]
                    so = x >= q
                    yobs = np.log1p(min(x, q))
                else:
                    so, yobs = False, np.log1p(x)
                dev = yobs - base
                lk = norm.logsf(dev, mu[j], sd[j]) if so else norm.logpdf(dev, mu[j], sd[j])
                bj = bp * np.exp(lk - lk.max()); bj /= bj.sum()
                if so:                                              # level update with E[dev | dev >= observed]
                    zt = (dev - mu[j]) / sd[j]
                    cm = mu[j] + sd[j] * norm.pdf(zt) / np.maximum(norm.sf(zt), 1e-12)
                    dev_used = float((bj * np.maximum(cm, dev)).sum())
                else:
                    dev_used = dev
                z["dev"][t], z["cf"][t] = dev, so
                z["lvl"] = z["lvl"] + alpha * dev_used
    return out
