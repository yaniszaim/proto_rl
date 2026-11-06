#!/usr/bin/env python
"""R5b: the censored-demand variant of the R5 newsvendor benchmark (sales are capped by the order; lost demand is
unobserved). Methods: KM-SAA (Huh, Levi, Rusmevichientong & Orlin 2011: Kaplan-Meier product-limit estimate of the
demand distribution from censored sales, ordering its critical-ratio quantile, and ordering above the largest
observation when the estimate does not reach the ratio); Chen, Lyu, Yuan & Zhou (2025) Algorithm 2 (SAA-based
elimination with adaptive restarts, experimental constant kappa = 1, delta = 0.1); exponential smoothing with the usual
stockout correction; ours with the censored likelihood (HMM fitted on uncensored days, filter with the censored
likelihood, per-state Kaplan-Meier case libraries). Protocol: docs/decision_log.md (R5 pre-registration and the R5b
implementation note).

Usage:  python scripts/r5b_censored.py --datasets covid
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.stats import norm

import r5_newsvendor_benchmark as R

OUT = ROOT / "results" / "r5b"
CRS = (0.7,)


def km_quantile_slow(y: np.ndarray, c: np.ndarray, cr: float, w: np.ndarray | None = None) -> float:
    """Reference implementation (loop), kept for the equivalence check."""
    if len(y) == 0:
        return np.nan
    w = np.ones(len(y)) if w is None else w
    o = np.lexsort((c, y))
    y, c, w = y[o], c[o], w[o]
    at_risk = np.cumsum(w[::-1])[::-1]
    surv = 1.0
    for i in range(len(y)):
        if not c[i]:
            surv *= 1 - w[i] / at_risk[i]
            if 1 - surv >= cr - 1e-12:
                return y[i]
    return np.nan


def km_quantile(y: np.ndarray, c: np.ndarray, cr: float, w: np.ndarray | None = None) -> float:
    """Kaplan-Meier CR-quantile from observations y with censoring flags c (1 = demand >= y), optional weights;
    uncensored observations come before censored ones at ties (vectorised; identical to km_quantile_slow)."""
    if len(y) == 0:
        return np.nan
    y = np.asarray(y, float); c = np.asarray(c).astype(bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    o = np.lexsort((c, y))
    y, c, w = y[o], c[o], w[o]
    at_risk = np.cumsum(w[::-1])[::-1]
    S = np.cumprod(np.where(c, 1.0, 1 - w / at_risk))
    hit = np.flatnonzero(~c & (1 - S >= cr - 1e-12))
    return y[hit[0]] if len(hit) else np.nan


def run_km(x: np.ndarray, cr: float) -> np.ndarray:
    q = np.full(len(x), np.nan)
    ys, cs = [], []
    for t in range(1, len(x)):
        v = km_quantile(np.array(ys), np.array(cs), cr) if ys else np.nan
        if not np.isfinite(v):
            v = (max(ys) if ys else x[0]) * 1.1      # explore above the largest observation
        q[t] = v
        ys.append(min(x[t], q[t]))
        cs.append(int(x[t] >= q[t]))
    q[0] = x[0]
    return q


def run_chen_censored(x: np.ndarray, cr: float, T: int, xbar: float, kappa: float = 1.0) -> np.ndarray:
    """Chen et al. (2025) Algorithm 2 on a 200-point grid of [0, xbar]: order the largest active candidate; estimate
    g(x) = (h + b) P(D <= x) - b with indicators from uncensored days (0 for all active x on a censored day); eliminate x
    when g(x) exceeds kappa (h + b) sqrt(ln(2T^2/delta)/n); restart when the active set empties or the sup-distance test
    (restricted to y <= the order) fires."""
    b = R.H_COST * cr / (1 - cr)
    hb = R.H_COST + b
    grid = np.linspace(0, xbar, 200)
    lg = np.log(2 * T * T / R.DELTA)
    q = np.full(len(x), np.nan)
    active = np.ones(len(grid), bool)
    ind_sum = np.zeros(len(grid))
    n, l = 0, 0
    sales, cens = [], []
    for t in range(len(x)):
        q[t] = grid[active].max() if active.any() else xbar
        d = x[t]
        y, c = min(d, q[t]), d >= q[t]
        sales.append(y)
        cens.append(c)
        n += 1
        if not c:
            ind_sum += (y <= grid)
        g = hb * ind_sum / n - b
        active &= g <= kappa * hb * np.sqrt(lg / n)
        # detection on the uncensored part, epoch [l, t-1] vs recent [s, t], restricted to y <= order
        fired = False
        if t - l >= 2:
            ys = np.array(sales[l:t]); cs = np.array(cens[l:t])
            for back in R.NSAA_BACKS:
                s = t - back + 1
                if s <= l:
                    break
                yr = np.array(sales[s - l + l:t + 1]) if False else np.array(sales[s:t + 1])
                pts = np.sort(np.concatenate([ys[~cs], yr]))
                pts = pts[pts <= q[t]]
                if not len(pts):
                    continue
                g1 = np.searchsorted(np.sort(ys[~cs]), pts, side="right") / max(len(ys), 1)
                g2 = np.searchsorted(np.sort(yr), pts, side="right") / len(yr)
                thr = kappa * (np.sqrt(lg / (t - l)) + np.sqrt(lg / (t - s + 1)))
                if np.max(np.abs(g1 - g2)) > thr:
                    fired = True
                    break
        if fired or not active.any():
            active[:] = True
            ind_sum[:] = 0
            n, l = 0, t + 1
    return q


def run_es_cens(x: np.ndarray, cr: float) -> np.ndarray:
    q = np.full(len(x), np.nan)
    level, ratios = x[0], []
    for t in range(1, len(x)):
        r = np.sort(ratios) if ratios else np.array([1.0])
        q[t] = level * r[R.k_index(len(r), cr)]
        y = min(x[t], q[t])
        obs = max(y, level) if x[t] >= q[t] else y
        ratios.append(obs / max(level, 1e-9))
        level = level + R.ES_ALPHA * (obs - level)
    q[0] = x[0]
    return q


def run_ours_cens(series: list[dict], cr: float) -> list[np.ndarray]:
    """Regime-aware case-based newsvendor under censoring: the HMM is refitted on uncensored observed days (censored
    days are treated as missing in the fit); the daily filter uses the censored likelihood; each state's library is a
    Kaplan-Meier estimate over its past days (censored flags kept)."""
    S = len(series)
    out = [np.full(len(s["x"]), np.nan) for s in series]
    obs = [np.full(len(s["x"]), np.nan) for s in series]           # observed sales
    cflag = [np.zeros(len(s["x"]), bool) for s in series]
    for i, s in enumerate(series):                                 # the burn-in is observed uncensored
        obs[i][:R.BURN] = s["x"][:R.BURN]
    Ln = np.array([len(s["x"]) for s in series])
    T = Ln.max()
    for t0 in range(R.BURN, T, R.REFIT):
        live = np.where(Ln > t0)[0]
        if not len(live):
            break
        Y = np.zeros((len(live), t0)); M = np.zeros((len(live), t0), bool); off = np.zeros((len(live), 7))
        for j, i in enumerate(live):
            yy = np.log1p(obs[i][:t0]); ww = series[i]["wday"][:t0]; ok = ~cflag[i][:t0]
            for k in range(7):
                sel = ok & (ww == k)
                if sel.sum() >= 2:
                    off[j, k] = yy[sel].mean() - yy[ok].mean()
            Y[j] = yy - off[j, ww]
            M[j] = ok
        mu, var, A, gam = R.fit_ghmm_batch(Y, M, R.K_STATES, R.N_STARTS, R.SEED)
        lab = gam.argmax(2)
        sd = np.sqrt(var)
        for j, i in enumerate(live):
            x, ww = series[i]["x"], series[i]["wday"]
            # filtered belief through t0 - 1 with the censored likelihood
            bj = np.full(R.K_STATES, 1.0 / R.K_STATES)
            for t in range(t0):
                if t:
                    bj = bj @ A[j]
                if cflag[i][t]:
                    lk = norm.logsf(Y[j, t], mu[j], sd[j])
                else:
                    lk = norm.logpdf(Y[j, t], mu[j], sd[j])
                bj = bj * np.exp(lk - lk.max()); bj /= bj.sum()
            cases = [(Y[j][lab[j] == k], cflag[i][:t0][lab[j] == k]) for k in range(R.K_STATES)]
            for t in range(t0, min(t0 + R.REFIT, Ln[i])):
                bp = bj @ A[j]
                vals = np.concatenate([cv for cv, _ in cases if len(cv)])
                cfs = np.concatenate([cf for cv, cf in cases if len(cv)])
                wts = np.concatenate([np.full(len(cv), bp[k] / len(cv)) for k, (cv, _) in enumerate(cases) if len(cv)])
                yq = km_quantile(vals, cfs.astype(int), cr, wts / wts.sum())
                if not np.isfinite(yq):
                    yq = vals.max() + 0.1
                out[i][t] = np.expm1(yq + off[j, ww[t]])
                d = x[t]
                obs[i][t] = min(d, out[i][t]); cflag[i][t] = d >= out[i][t]
                yt = np.log1p(obs[i][t]) - off[j, ww[t]]
                lk = norm.logsf(yt, mu[j], sd[j]) if cflag[i][t] else norm.logpdf(yt, mu[j], sd[j])
                bj = bp * np.exp(lk - lk.max()); bj /= bj.sum()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["covid", "ili", "rossmann", "m5"])
    args = ap.parse_args()
    out_dir = OUT / args.datasets[0] if len(args.datasets) == 1 else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261106)
    rows = []
    for ds in args.datasets:
        t0 = time.time()
        raw = R.load(ds)
        series = []
        for s in raw:
            sc = s["d"][:R.BURN].mean()
            series.append({**s, "x": s["d"] / (sc if sc > 0 else 1.0)})
        for cr in CRS:
            costs = {}
            daily = {}
            for name in ("km", "chen", "es_cens"):
                tot, first = [], None
                for s in series:
                    x, T = s["x"], len(s["x"])
                    q = {"km": lambda: run_km(x, cr), "es_cens": lambda: run_es_cens(x, cr),
                         "chen": lambda: run_chen_censored(x, cr, T, xbar=3 * x[:R.BURN].max())}[name]()
                    c = R.cost(q[R.BURN:], x[R.BURN:], cr)
                    tot.append(c.sum()); first = c if first is None else first
                costs[name], daily[name] = np.array(tot), first
                print(f"[{time.time() - t0:6.0f}s] {ds} CR {cr}: {name} {np.sum(tot):.1f}", flush=True)
            qo = run_ours_cens(series, cr)
            co = [R.cost(q[R.BURN:], s["x"][R.BURN:], cr) for q, s in zip(qo, series)]
            costs["ours"], daily["ours"] = np.array([c.sum() for c in co]), co[0]
            print(f"[{time.time() - t0:6.0f}s] {ds} CR {cr}: ours {costs['ours'].sum():.1f}", flush=True)
            for base in ("km", "chen", "es_cens"):
                o, b = costs["ours"], costs[base]
                est = 1 - o.sum() / b.sum()
                if len(series) > 1:
                    idx = rng.integers(0, len(series), (2000, len(series)))
                    bs = 1 - o[idx].sum(1) / b[idx].sum(1)
                else:
                    a1, a2 = daily["ours"], daily[base]
                    n = len(a1); nb = int(np.ceil(n / 28))
                    st = rng.integers(0, n - 28 + 1, (2000, nb))
                    ii = (st[:, :, None] + np.arange(28)[None, None]).reshape(2000, -1)[:, :n]
                    bs = 1 - a1[ii].sum(1) / a2[ii].sum(1)
                rows.append({"dataset": ds, "critical_ratio": cr, "baseline": base, "cost_reduction": est,
                             "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)),
                             "series_better": int((o < b).sum()), "n_series": len(series),
                             "ours_total": float(o.sum()), "baseline_total": float(b.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "comparisons.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
