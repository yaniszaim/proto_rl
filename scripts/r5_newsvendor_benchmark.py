#!/usr/bin/env python
"""R5: the non-stationary newsvendor benchmark from the literature, on its public datasets.

Online daily newsvendor (overage h = 1, underage b = h CR/(1 - CR)); each day's order uses past demand only; costs are
counted after a 60-day burn-in and demand is scaled per series by its burn-in mean. Published methods, implemented as
specified (hyperparameters fixed in advance): SAA; the moving window of Keskin, Min & Song (2023); the shrinking time
window of An et al. (2025); NSAA, the detection-and-restart SAA of Chen, Lyu, Yuan & Zhou (2025). Each also runs on
weekday-adjusted demand. References: exponential smoothing. Ours: a 4-state Gaussian HMM on log(1 + demand) with a
weekday profile, refitted every 28 days on past data, whose case libraries (past days per state) give the order as the
critical-ratio quantile of the belief-weighted mixture (SIW's stakes action; demand is uncensored here).
Protocol: docs/decision_log.md (2026-11-06, R5 pre-registration).

Usage:  python scripts/r5_newsvendor_benchmark.py [--datasets covid ili rossmann m5]
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

DATA = ROOT / "data_public" / "newsvendor"
OUT = ROOT / "results" / "r5"
BURN, CRS, H_COST = 60, (0.5, 0.7, 0.9), 1.0
K_STATES, REFIT, N_STARTS, SEED = 4, 28, 5, 0
DELTA, ES_ALPHA = 0.1, 0.1
NSAA_KAPPA = 1.0   # Chen et al.'s experimental constant (kappa = 1, following Keskin et al.); the proof uses 2
PUBLISHED = ("saa", "mw", "sw", "nsaa")


# ----------------------------------------------------------------------------------------------- data
def load(name: str) -> list[dict]:
    if name == "covid":
        d = pd.read_csv(DATA / "owid_testing_usa.csv", parse_dates=["Date"]).set_index("Date")
        s = d["Daily change in cumulative total per thousand"].loc["2020-03-08":"2022-06-18"].astype(float)
        s = s[s > 0]
        return [{"id": "US_tests", "d": s.values, "wday": s.index.dayofweek.values}]
    if name == "ili":
        f = DATA / "nyc_ed_ili.csv"
        if not f.exists():
            return []
        s = pd.read_csv(f, parse_dates=["date"]).set_index("date")["ili"].astype(float)
        return [{"id": "NYC_ILI_ED", "d": s.values, "wday": s.index.dayofweek.values}]
    if name == "rossmann":
        z = np.load(DATA / "rossmann_customers.npz", allow_pickle=True)
        dates = pd.to_datetime(z["dates"])
        out = []
        for i, st in enumerate(z["stores"]):
            m = (z["open"][i] == 1) & np.isfinite(z["customers"][i]) & (z["customers"][i] > 0)
            if m.sum() > BURN + 100:
                out.append({"id": f"store_{st}", "d": z["customers"][i][m], "wday": dates[m].dayofweek.values})
        return out
    if name == "m5":
        import r4_inventory_calibration as C
        cal = pd.read_csv(C.M5 / "calendar.csv", usecols=["date"], parse_dates=["date"])
        n_end = int((cal.date <= "2016-05-22").sum())
        sales = pd.read_csv(C.M5 / "sales_train_evaluation.csv", usecols=["item_id", "store_id"] + [f"d_{i}" for i in range(1, n_end + 1)])
        key = (sales.item_id + "_" + sales.store_id).values
        X = sales[[f"d_{i}" for i in range(1, n_end + 1)]].values.astype(float)
        n_tr = int((cal.date <= "2013-12-31").sum())
        last = X[:, n_tr - 730:n_tr]
        m = last.mean(1)

        def maxrun(row):
            best = cur = 0
            for v in row:
                cur = cur + 1 if v == 0 else 0
                best = max(best, cur)
            return best
        rng = np.random.default_rng(1)
        out = []
        for g, (lo, hi) in (("mid", (3, 30)), ("low", (0.5, 3))):
            ok = np.where((m >= lo) & (m < hi))[0]
            ok = ok[[maxrun(last[i]) <= 14 for i in ok]]
            used = set(C.load(g)["ids"])
            rest = np.array([i for i in ok if key[i] not in used])
            pick = np.sort(rng.choice(rest, 300, replace=False))
            wd = cal.date.dt.dayofweek.values[:n_end]
            for i in pick:
                first = int(np.argmax(X[i] > 0))                       # start at the item's first sale
                out.append({"id": f"{key[i]}", "d": X[i, first:], "wday": wd[first:], "group": g})
        return out
    raise ValueError(name)


# ----------------------------------------------------------------------------------------------- helpers
def cost(q, d, cr):
    b = H_COST * cr / (1 - cr)
    return H_COST * np.maximum(q - d, 0) + b * np.maximum(d - q, 0)


def k_index(n: int, cr: float) -> int:
    """0-based index of the SAA order statistic (smallest x with empirical CDF >= cr)."""
    return max(0, int(np.ceil(cr * n)) - 1)


def weekday_factors(d: np.ndarray, wd: np.ndarray, t: int) -> np.ndarray:
    """Multiplicative weekday profile from days before t (1 where a weekday has no history)."""
    past, w = d[:t], wd[:t]
    mu = past.mean() if t else 1.0
    f = np.ones(7)
    for k in range(7):
        sel = past[w == k]
        if len(sel) >= 2 and mu > 0:
            f[k] = max(sel.mean() / mu, 1e-3)
    return f


# ----------------------------------------------------------------------------------------------- published methods
def run_saa(x: np.ndarray, crs) -> dict:
    srt, out = [], {cr: np.full(len(x), np.nan) for cr in crs}
    for t in range(len(x)):
        if t:
            for cr in crs:
                out[cr][t] = srt[k_index(len(srt), cr)]
        bisect.insort(srt, x[t])
    return out


def run_window(x: np.ndarray, crs, w: int) -> dict:
    out = {cr: np.full(len(x), np.nan) for cr in crs}
    for t in range(1, len(x)):
        win = np.sort(x[max(0, t - w):t])
        for cr in crs:
            out[cr][t] = win[k_index(len(win), cr)]
    return out


def run_sw(x: np.ndarray, crs, T: int) -> dict:
    """Shrinking time window (An et al. 2025): candidate variation values v_j = (1 + 1/log T)^(j-1) / log T with
    windows n_j = ceil(T^((1 - v_j)/2)); move to the next (smaller-window) candidate when the cumulative gap between the
    current and the next window's mean estimates exceeds T^((3 + v_j)/4) times the burn-in scale. SAA replaces the
    arbitrary orders of the first T^(3/4) periods (in the method's favour)."""
    L = np.log(T)
    vs = []
    v = 1.0 / L
    while v < 1.0:
        vs.append(v)
        v *= (1 + 1.0 / L)
    ns = [max(2, int(np.ceil(T ** ((1 - v) / 2)))) for v in vs]
    j, gap, srt = 0, 0.0, []
    start = int(T ** 0.75)
    out = {cr: np.full(len(x), np.nan) for cr in crs}
    for t in range(1, len(x)):
        bisect.insort(srt, x[t - 1])
        if t < start:
            for cr in crs:
                out[cr][t] = srt[k_index(len(srt), cr)]
            continue
        if j + 1 < len(ns):
            gap += abs(x[max(0, t - ns[j]):t].mean() - x[max(0, t - ns[j + 1]):t].mean())
            if gap > T ** ((3 + vs[j]) / 4):
                j, gap = j + 1, 0.0
        win = np.sort(x[max(0, t - ns[j]):t])
        for cr in crs:
            out[cr][t] = win[k_index(len(win), cr)]
    return out


NSAA_BACKS = (7, 10, 14, 20, 28, 40, 56, 80, 112, 160, 224, 320, 448, 640)


def run_nsaa(x: np.ndarray, crs, T: int, kappa: float = None) -> tuple[dict, list]:
    """NSAA (Chen, Lyu, Yuan & Zhou 2025, Algorithm 1): SAA over the current epoch; restart when, for some recent start
    s, sup_y |G_epoch(y) - G_[s,t](y)| > kappa [sqrt(ln(2T^2/delta)/(t - l)) + sqrt(ln(2T^2/delta)/(t - s + 1))],
    with the experimental kappa = 1 (the theoretical threshold uses 2 and never fires at these horizons)."""
    lg = np.log(2 * T * T / DELTA)
    out = {cr: np.full(len(x), np.nan) for cr in crs}
    l, srt, restarts = 0, [], []
    for t in range(len(x)):
        if t > l:
            for cr in crs:
                out[cr][t] = srt[k_index(len(srt), cr)]
        elif t:
            for cr in crs:                                              # first period of an epoch: last epoch's order
                out[cr][t] = out[cr][t - 1] if np.isfinite(out[cr][t - 1]) else x[t - 1]
        # observe x[t]; test for a change using the epoch [l, t-1] against recent windows [s, t]
        n_ep = t - l
        if n_ep >= 2:
            ep = np.asarray(srt)
            fired = False
            for back in NSAA_BACKS:
                s = t - back + 1
                if s <= l:
                    break
                rec = np.sort(x[s:t + 1])
                pts = np.concatenate([ep, rec])
                g1 = np.searchsorted(ep, pts, side="right") / len(ep)
                g2 = np.searchsorted(rec, pts, side="right") / len(rec)
                thr = (NSAA_KAPPA if kappa is None else kappa) * (np.sqrt(lg / n_ep) + np.sqrt(lg / (t - s + 1)))
                if np.max(np.abs(g1 - g2)) > thr:
                    fired = True
                    break
            if fired:
                l, srt = t + 1, []
                restarts.append(t)
                continue
        bisect.insort(srt, x[t])
    return out, restarts


def run_es(x: np.ndarray, crs, alpha: float = ES_ALPHA) -> dict:
    out = {cr: np.full(len(x), np.nan) for cr in crs}
    level, ratios = x[0], []
    for t in range(1, len(x)):
        if ratios:
            r = np.sort(ratios)
            for cr in crs:
                out[cr][t] = level * r[k_index(len(r), cr)]
        else:
            for cr in crs:
                out[cr][t] = level
        ratios.append(x[t] / max(level, 1e-9))
        level = level + alpha * (x[t] - level)
    return out


def adjusted(fn, x: np.ndarray, wd: np.ndarray, crs, **kw) -> dict:
    """Run a univariate method on weekday-adjusted demand (online factors, refreshed every 7 days)."""
    T = len(x)
    f = np.ones((T, 7))
    cur = np.ones(7)
    for t in range(T):
        if t >= 14 and t % 7 == 0:
            cur = weekday_factors(x, wd, t)
        f[t] = cur
    xa = x / f[np.arange(T), wd]
    res = fn(xa, crs, **kw) if kw else fn(xa, crs)
    res = res[0] if isinstance(res, tuple) else res
    return {cr: res[cr] * f[np.arange(T), wd] for cr in crs}


# ----------------------------------------------------------------------------------------------- ours
def fit_ghmm_batch(Y: np.ndarray, M: np.ndarray, K: int, starts: int, seed: int, iters: int = 150):
    """Gaussian HMM by EM for B sequences at once (Y: (B, T) with mask M of valid steps). Best of `starts` per sequence;
    states sorted by mean. Returns means (B, K), variances (B, K), transition (B, K, K), smoothed posteriors (B, T, K)."""
    B, T = Y.shape
    rng = np.random.default_rng(seed)
    Yr = np.repeat(Y, starts, 0)
    Mr = np.repeat(M, starts, 0)
    BB = B * starts
    y0 = np.where(Mr, Yr, np.nan)
    qs = np.sort(rng.uniform(0.1, 0.9, (BB, K)), 1)
    mu = np.stack([np.nanquantile(y0[i], qs[i]) for i in range(BB)])
    var = np.repeat(np.nanvar(y0, 1, keepdims=True), K, 1) * rng.uniform(0.3, 1.5, (BB, K)) + 1e-4
    A = (np.full((BB, K, K), 0.05 / (K - 1)) + np.eye(K)[None] * (0.95 - 0.05 / (K - 1)) if K > 1
         else np.ones((BB, 1, 1)))                     # K = 1: one regime (the no-regime ablation)
    pi = np.full((BB, K), 1.0 / K)
    Yz = np.where(Mr, Yr, 0.0)
    prev = np.full(BB, -np.inf)
    for it in range(iters):
        le = -0.5 * (Yz[:, :, None] - mu[:, None, :]) ** 2 / var[:, None, :] - 0.5 * np.log(2 * np.pi * var[:, None, :])
        le = np.where(Mr[:, :, None], le, 0.0)
        m = le.max(2, keepdims=True)
        e = np.exp(le - m)
        alpha = np.empty((BB, T, K))
        c = np.empty((BB, T))
        a = pi * e[:, 0]
        for t in range(T):
            if t:
                a = np.einsum("bk,bkj->bj", alpha[:, t - 1], A) * e[:, t]
            c[:, t] = a.sum(1)
            alpha[:, t] = a / c[:, t:t + 1]
        beta = np.ones((BB, T, K))
        for t in range(T - 2, -1, -1):
            beta[:, t] = np.einsum("bkj,bj->bk", A, e[:, t + 1] * beta[:, t + 1]) / c[:, t + 1:t + 2]
        gam = alpha * beta
        gam /= gam.sum(2, keepdims=True)
        # expected transition counts sum_t xi_t without materialising xi (B, T-1, K, K): A * (alpha^T @ w)
        wnext = e[:, 1:] * beta[:, 1:] / c[:, 1:, None]
        xis = A * np.matmul(alpha[:, :-1].transpose(0, 2, 1), wnext)
        ll = ((np.log(c) + m[..., 0]) * Mr).sum(1)
        gw = gam * Mr[:, :, None]
        pi = gam[:, 0]
        A = xis + 1e-6
        A /= A.sum(2, keepdims=True)
        w = gw.sum(1) + 1e-9
        mu = (gw * Yz[:, :, None]).sum(1) / w
        var = np.maximum((gw * (Yz[:, :, None] - mu[:, None, :]) ** 2).sum(1) / w, 1e-4)
        if np.all(ll - prev < 1e-6 * np.abs(ll)):
            break
        prev = ll
    best = ll.reshape(B, starts).argmax(1) + np.arange(B) * starts
    mu, var, A, gam = mu[best], var[best], A[best], gam[best]
    order = np.argsort(mu, 1)
    mu = np.take_along_axis(mu, order, 1)
    var = np.take_along_axis(var, order, 1)
    A = np.stack([A[b][np.ix_(order[b], order[b])] for b in range(B)])
    gam = np.stack([gam[b][:, order[b]] for b in range(B)])
    return mu, var, A, gam


def run_ours(series: list[dict], crs) -> list[dict]:
    """Online regime-aware case-based newsvendor for many series at once (refits share one batched EM)."""
    S = len(series)
    T = max(len(s["x"]) for s in series)
    X = np.full((S, T), np.nan)
    W = np.zeros((S, T), int)
    for i, s in enumerate(series):
        X[i, :len(s["x"])] = s["x"]
        W[i, :len(s["x"])] = s["wday"]
    Ln = np.array([len(s["x"]) for s in series])
    out = [{cr: np.full(Ln[i], np.nan) for cr in crs} for i in range(S)]
    Y = np.log1p(np.where(np.isfinite(X), X, 0.0))
    for t0 in range(BURN, T, REFIT):
        live = np.where(Ln > t0)[0]
        if not len(live):
            break
        # weekday offsets in log space from days before t0, then fit on deseasonalised past data
        off = np.zeros((len(live), 7))
        for j, i in enumerate(live):
            yy, ww = Y[i, :t0], W[i, :t0]
            for k in range(7):
                if (ww == k).sum() >= 2:
                    off[j, k] = yy[ww == k].mean() - yy.mean()
        Yd = Y[live, :t0] - off[np.arange(len(live))[:, None], W[live, :t0]]
        Mk = np.ones_like(Yd, bool)
        mu, var, A, gam = fit_ghmm_batch(Yd, Mk, K_STATES, N_STARTS, SEED)
        lab = gam.argmax(2)                                             # smoothed states of past days (all before t0)
        # filtered belief at t0 - 1
        le = -0.5 * (Yd[:, :, None] - mu[:, None]) ** 2 / var[:, None] - 0.5 * np.log(2 * np.pi * var[:, None])
        b = np.full((len(live), K_STATES), 1.0 / K_STATES)
        for t in range(t0):
            if t:
                b = np.einsum("bk,bkj->bj", b, A)
            b = b * np.exp(le[:, t] - le[:, t].max(1, keepdims=True))
            b /= b.sum(1, keepdims=True)
        t1 = min(t0 + REFIT, T)
        for j, i in enumerate(live):
            cases = [Yd[j][lab[j] == k] for k in range(K_STATES)]
            bj = b[j].copy()
            for t in range(t0, min(t1, Ln[i])):
                bp = bj @ A[j]
                # weighted empirical mixture of the libraries (deseasonalised log space), then back to demand units
                vals = np.concatenate([cs for cs in cases if len(cs)])
                wts = np.concatenate([np.full(len(cs), bp[k] / len(cs)) for k, cs in enumerate(cases) if len(cs)])
                o = np.argsort(vals)
                cw = np.cumsum(wts[o]) / wts.sum()
                for cr in crs:
                    yq = vals[o][min(np.searchsorted(cw, cr - 1e-12), len(vals) - 1)]
                    out[i][cr][t] = np.expm1(yq + off[j, W[i, t]])
                # observe day t (uncensored) and update the belief
                yt = Y[i, t] - off[j, W[i, t]]
                lk = -0.5 * (yt - mu[j]) ** 2 / var[j] - 0.5 * np.log(2 * np.pi * var[j])
                bj = bp * np.exp(lk - lk.max())
                bj /= bj.sum()
    return out


# ----------------------------------------------------------------------------------------------- main
def evaluate(dataset: str) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    raw = load(dataset)
    if not raw:
        print(f"{dataset}: no data, skipped", flush=True)
        return pd.DataFrame(), {}
    series = []
    for s in raw:
        scale = s["d"][:BURN].mean()
        scale = scale if scale > 0 else 1.0
        series.append({**s, "x": s["d"] / scale})
    costs = {}                                          # (method, cr) -> per-series total cost after burn-in
    hindsight_choice = {}
    daily = {}                                          # (method, cr) -> per-day cost of the first series (for 1-series data)
    restarts = []
    for name in PUBLISHED + ("es",):
        for adj in (False, True):
            m = f"{name}{'_adj' if adj else ''}"
            if name == "es" and adj:
                continue
            tot = {cr: [] for cr in CRS}
            first_daily = {}
            for s in series:
                x, wd, T = s["x"], s["wday"], len(s["x"])
                fn = {"saa": run_saa, "mw": run_window, "sw": run_sw, "nsaa": run_nsaa, "es": run_es}[name]
                kw = {"mw": {"w": int(np.ceil(np.sqrt(T)))}, "sw": {"T": T}, "nsaa": {"T": T}}.get(name, {})
                if adj:
                    q = adjusted(fn, x, wd, CRS, **kw)
                else:
                    res = fn(x, CRS, **kw) if kw else fn(x, CRS)
                    if name == "nsaa":
                        res, rs = res
                        restarts.append(len(rs))
                    q = res
                for cr in CRS:
                    tot[cr].append(cost(q[cr][BURN:], x[BURN:], cr).sum())
                    first_daily.setdefault(cr, cost(q[cr][BURN:], x[BURN:], cr))
            for cr in CRS:
                costs[(m, cr)] = np.array(tot[cr])
                daily[(m, cr)] = first_daily[cr]
        print(f"[{time.time() - t0:6.0f}s] {dataset}: {name} done", flush=True)
    # exploratory: published methods with their best setting chosen on the evaluation data (in their favour)
    tuned = {"mw": [("w", w) for w in (7, 14, 28, 56, 112)], "nsaa": [("kappa", k) for k in (0.25, 0.5, 1.0)],
             "es": [("alpha", a) for a in (0.05, 0.1, 0.2, 0.3)]}
    for name, grid in tuned.items():
        fn = {"mw": run_window, "nsaa": run_nsaa, "es": run_es}[name]
        for adj in ((False, True) if name != "es" else (False,)):
            best = None
            for key, val in grid:
                tot = {cr: [] for cr in CRS}
                fd = {}
                for s in series:
                    x, wd, T = s["x"], s["wday"], len(s["x"])
                    kw = {key: val, **({"T": T} if name == "nsaa" else {})}
                    q = adjusted(fn, x, wd, CRS, **kw) if adj else fn(x, CRS, **kw)
                    q = q[0] if isinstance(q, tuple) else q
                    for cr in CRS:
                        tot[cr].append(cost(q[cr][BURN:], x[BURN:], cr).sum())
                        fd.setdefault(cr, cost(q[cr][BURN:], x[BURN:], cr))
                for cr in CRS:
                    v = np.array(tot[cr])
                    m = f"{name}{'_adj' if adj else ''}_hindsight"
                    if (m, cr) not in costs or v.sum() < costs[(m, cr)].sum():
                        costs[(m, cr)] = v
                        daily[(m, cr)] = fd[cr]
                        hindsight_choice[(m, cr)] = val
        print(f"[{time.time() - t0:6.0f}s] {dataset}: hindsight-tuned {name} done", flush=True)
    q_ours = run_ours(series, CRS)
    for cr in CRS:
        costs[("ours", cr)] = np.array([cost(q_ours[i][cr][BURN:], s["x"][BURN:], cr).sum() for i, s in enumerate(series)])
        daily[("ours", cr)] = cost(q_ours[0][cr][BURN:], series[0]["x"][BURN:], cr)
    print(f"[{time.time() - t0:6.0f}s] {dataset}: ours done ({len(series)} series)", flush=True)
    rows = []
    for (m, cr), v in costs.items():
        rows.append({"dataset": dataset, "method": m, "critical_ratio": cr, "total_cost": float(v.sum()),
                     "n_series": len(v)})
    info = {"n_series": len(series), "mean_length": float(np.mean([len(s["x"]) for s in series])),
            "nsaa_restarts_mean": float(np.mean(restarts)) if restarts else 0.0,
            "hindsight_choice": {f"{m}@{cr}": v for (m, cr), v in hindsight_choice.items()}}
    return pd.DataFrame(rows), {"costs": costs, "info": info, "series": series, "daily": daily}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["covid", "ili", "rossmann", "m5"])
    args = ap.parse_args()
    global OUT
    if len(args.datasets) == 1:
        OUT = OUT / args.datasets[0]
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261106)
    all_rows, comp_rows, infos = [], [], {}
    for ds in args.datasets:
        df, res = evaluate(ds)
        if df.empty:
            continue
        all_rows.append(df)
        infos[ds] = res["info"]
        costs, series = res["costs"], res["series"]
        for cr in CRS:
            pub = {m: costs[(m, cr)] for m in [f"{p}{a}" for p in PUBLISHED for a in ("", "_adj")]}
            best = min(pub, key=lambda m: pub[m].sum())
            ours = costs[("ours", cr)]
            hs = {m: costs[(m, cr)] for m in ("mw_hindsight", "mw_adj_hindsight", "nsaa_hindsight", "nsaa_adj_hindsight", "es_hindsight")}
            best_h = min(hs, key=lambda m: hs[m].sum())
            for base in (best, "nsaa", "nsaa_adj", "saa_adj", "mw_adj", "es", best_h):
                bc = costs[(base, cr)]
                est = 1 - ours.sum() / bc.sum()
                if len(series) > 1:
                    idx = rng.integers(0, len(series), (2000, len(series)))
                    bs = 1 - ours[idx].sum(1) / bc[idx].sum(1)
                else:                                               # one series: moving blocks of 28 days over time
                    co, cb = res["daily"][("ours", cr)], res["daily"][(base, cr)]
                    n = len(co)
                    nb = int(np.ceil(n / 28))
                    starts = rng.integers(0, n - 28 + 1, (2000, nb))
                    ii = (starts[:, :, None] + np.arange(28)[None, None]).reshape(2000, -1)[:, :n]
                    bs = 1 - co[ii].sum(1) / cb[ii].sum(1)
                rows = {"dataset": ds, "critical_ratio": cr, "baseline": base, "baseline_is_best_published": base == best,
                        "cost_reduction": est, "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)),
                        "series_better": int((ours < bc).sum()), "n_series": len(series)}
                comp_rows.append(rows)
        print(f"{ds}: done", flush=True)
    res = pd.concat(all_rows)
    res.to_csv(OUT / "totals.csv", index=False)
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    (OUT / "info.json").write_text(json.dumps(infos, indent=2))
    write_summary(res, comp, infos)
    print((OUT / "SUMMARY.md").read_text())


def recompute(base: str, s: dict, cr: float) -> np.ndarray:
    name, adj = base.replace("_adj", ""), base.endswith("_adj")
    fn = {"saa": run_saa, "mw": run_window, "sw": run_sw, "nsaa": run_nsaa, "es": run_es}[name]
    T = len(s["x"])
    kw = {"mw": {"w": int(np.ceil(np.sqrt(T)))}, "sw": {"T": T}, "nsaa": {"T": T}}.get(name, {})
    if adj:
        return adjusted(fn, s["x"], s["wday"], [cr], **kw)[cr]
    res = fn(s["x"], [cr], **kw) if kw else fn(s["x"], [cr])
    return (res[0] if isinstance(res, tuple) else res)[cr]


def write_summary(res: pd.DataFrame, comp: pd.DataFrame, infos: dict) -> None:
    f = lambda v: f"{v:+.1%}"
    lines = ["# R5: non-stationary newsvendor benchmark (public datasets, published methods)", "",
             "Cost reduction of ours (regime-aware case-based) relative to each method; positive = ours cheaper. "
             "The best published method is the cheapest of SAA, moving window (Keskin et al. 2023), shrinking window "
             "(An et al. 2025) and NSAA (Chen et al. 2025), each raw or weekday-adjusted, chosen on the evaluation data "
             "itself (in its favour).", "",
             "| Dataset | CR | Baseline | Cost reduction | 95% interval | Series better |", "|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        tag = " (best published)" if r.baseline_is_best_published else ""
        lines.append(f"| {r.dataset} | {r.critical_ratio} | {r.baseline}{tag} | {f(r.cost_reduction)} | "
                     f"[{f(r.lo)}, {f(r.hi)}] | {r.series_better}/{r.n_series} |")
    piv = res.pivot_table(index=["dataset", "method"], columns="critical_ratio", values="total_cost")
    lines += ["", "Total cost after burn-in (scaled demand):", "", "```", piv.round(1).to_string(), "```", "",
              f"Datasets: {json.dumps(infos)}"]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
