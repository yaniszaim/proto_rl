#!/usr/bin/env python
"""R4c: the inventory learning comparison on the untouched M5 test period (2015-01-01 .. 2016-05-22).

Regime-aware, case-based newsvendor decisions (siw_cases: a Poisson-HMM regime filter with censored likelihood and,
per regime and weekday, a library of real fit-period days whose demand distribution sets the stock) against the
regime-blind methods a retailer would use: a gradient-boosted quantile forecaster with and without the belief, an
adaptive empirical quantile, exponential smoothing; plus averaging and MAP over the same case libraries.
Protocol: docs/decision_log.md (2026-11-06, R4c pre-registration).

Usage:  python scripts/r4c_inventory_test.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import r4_inventory_calibration as C

FIT = ("2013-01-01", "2014-12-31")
TEST = ("2015-01-01", "2016-05-22")
KAPPA = {("low", 0.5): 0.0, ("low", 0.8): 0.1, ("mid", 0.5): 0.0, ("mid", 0.8): 0.25}
P_COSTS = {0.5: 1.0, 0.8: 4.0}
MIN_CASES = 5
OUT = ROOT / "results" / "r4c"


def load_full() -> dict:
    """The R4 (mid) and R4b (low) series, now with the test period."""
    cal = pd.read_csv(C.M5 / "calendar.csv", usecols=["date", "wday"], parse_dates=["date"])
    n_end = int((cal.date <= TEST[1]).sum())
    sales = pd.read_csv(C.M5 / "sales_train_evaluation.csv", usecols=["item_id", "store_id"] + [f"d_{i}" for i in range(1, n_end + 1)])
    key = (sales.item_id + "_" + sales.store_id).values
    rows, groups = [], []
    for g in ("mid", "low"):
        ids = C.load(g)["ids"]
        pos = {k: i for i, k in enumerate(key)}
        rows += [pos[i] for i in ids]
        groups += [g] * len(ids)
    D = sales[[f"d_{i}" for i in range(1, n_end + 1)]].values[rows].astype(np.int64)
    dates = cal.date.values[:n_end]
    return {"D": D, "group": np.array(groups), "wday": cal.wday.values[:n_end] - 1, "dates": dates,
            "fit": np.where((dates >= np.datetime64(FIT[0])) & (dates <= np.datetime64(FIT[1])))[0],
            "test": np.where((dates >= np.datetime64(TEST[0])) & (dates <= np.datetime64(TEST[1])))[0]}


def smoothed(D, prof, wday, hmm) -> np.ndarray:
    S, T = D.shape
    le = C.log_pois(D[:, :, None], hmm["lam"][:, None, :] * prof[:, wday][:, :, None])
    e = np.exp(le - le.max(2, keepdims=True))
    alpha = np.empty((S, T, 3)); c = np.empty((S, T))
    a = hmm["pi"] * e[:, 0]
    for t in range(T):
        if t:
            a = np.einsum("sr,srk->sk", alpha[:, t - 1], hmm["A"]) * e[:, t]
        c[:, t] = a.sum(1); alpha[:, t] = a / c[:, t:t + 1]
    beta = np.ones((S, T, 3))
    for t in range(T - 2, -1, -1):
        beta[:, t] = np.einsum("srk,sk->sr", hmm["A"], e[:, t + 1] * beta[:, t + 1]) / c[:, t + 1:t + 2]
    g = alpha * beta
    return g / g.sum(2, keepdims=True), alpha


def case_pmfs(D, prof, wday, hmm, regimes, qmax) -> tuple[np.ndarray, np.ndarray]:
    """pmf[s, i, w, k]: demand distribution of library (regime i, weekday w) over real fit-period days;
    Poisson(lambda_i s_w) where a library has fewer than MIN_CASES days. Also the case counts."""
    S = D.shape[0]
    pmf = np.zeros((S, 3, 7, qmax + 1))
    n = np.zeros((S, 3, 7), int)
    k = np.arange(qmax + 1)
    for s in range(S):
        for i in range(3):
            for w in range(7):
                sel = D[s][(regimes[s] == i) & (wday == w)]
                n[s, i, w] = len(sel)
                if len(sel) >= MIN_CASES:
                    h = np.bincount(np.minimum(sel, qmax), minlength=qmax + 1).astype(float)
                    pmf[s, i, w] = h / h.sum()
                else:
                    pmf[s, i, w] = np.exp(C.log_pois(k, hmm["lam"][s, i] * prof[s, w]))
                    pmf[s, i, w] /= pmf[s, i, w].sum()
    return pmf, n


def nv_cost(pmf: np.ndarray, p_cost: float) -> np.ndarray:
    """Expected newsvendor cost of every stock q for distributions pmf (..., K)."""
    K = pmf.shape[-1]
    k = np.arange(K)
    cdf_below = np.concatenate([np.zeros(pmf.shape[:-1] + (1,)), np.cumsum(pmf, -1)[..., :-1]], -1)
    jp_below = np.concatenate([np.zeros(pmf.shape[:-1] + (1,)), np.cumsum(k * pmf, -1)[..., :-1]], -1)
    over = k * cdf_below - jp_below
    mean = (k * pmf).sum(-1, keepdims=True)
    return C.H_COST * over + p_cost * (mean - k + over)


def quantile_from_pmf(pmf: np.ndarray, cr: float) -> np.ndarray:
    return (np.cumsum(pmf, -1) < cr - 1e-12).sum(-1)


def gbm_features(hist: np.ndarray, so_hist: np.ndarray, t: int, wd: int, scale: np.ndarray, belief=None) -> np.ndarray:
    """hist: (S, T) observed sales so far; features for predicting day t."""
    S = hist.shape[0]
    X = [np.eye(7)[np.full(S, wd)], hist[:, t - 7:t][:, ::-1] / scale[:, None], (hist[:, t - 28:t].mean(1) / scale)[:, None],
         so_hist[:, t - 7:t].mean(1)[:, None]]
    if belief is not None:
        X.append(belief)
    return np.concatenate(X, 1)


def main() -> None:
    global FIT, TEST, OUT
    if "--rehearsal" in sys.argv:                 # validation data only: fit 2012-13, score 2014 (no test day is read)
        FIT, TEST, OUT = ("2012-01-01", "2013-12-31"), ("2014-01-01", "2014-12-31"), ROOT / "results" / "r4c_rehearsal"
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = load_full()
    D, wday, fit, test, group = d["D"], d["wday"], d["fit"], d["test"], d["group"]
    S = len(D)
    Df = D[:, fit]
    prof = np.stack([np.array([Df[s][wday[fit] == w].mean() for w in range(7)]) for s in range(S)])
    prof = np.maximum(prof, 1e-3)
    prof = prof / prof.mean(1, keepdims=True)
    hmm = C.fit_hmm(Df, prof, wday[fit])
    gam, alpha_fit = smoothed(Df, prof, wday[fit], hmm)
    regimes = gam.argmax(2)
    qmax = int(np.ceil(max(D[:, fit].max(), (hmm["lam"][:, -1] * prof.max(1)).max() * 3) + 15))
    pmf_cases, n_cases = case_pmfs(Df, prof, wday[fit], hmm, regimes, qmax)
    scale = np.maximum(Df.mean(1), 0.1)
    print(f"[{time.time() - t0:5.0f}s] {S} series; HMMs and case libraries built; libraries with < {MIN_CASES} days: "
          f"{(n_cases < MIN_CASES).mean():.1%}; median days per library {int(np.median(n_cases))}", flush=True)

    # gradient-boosted quantile forecasters on fit-period history (uncensored), pooled over series
    rows_X, rows_Xb, rows_y = [], [], []
    so0 = np.zeros_like(Df, dtype=float)
    for t in range(28, Df.shape[1]):
        rows_X.append(gbm_features(Df.astype(float), so0, t, wday[fit][t], scale))
        rows_Xb.append(gbm_features(Df.astype(float), so0, t, wday[fit][t], scale, belief=alpha_fit[:, t - 1]))
        rows_y.append(Df[:, t] / scale)
    X, Xb, y = np.concatenate(rows_X), np.concatenate(rows_Xb), np.concatenate(rows_y)
    gbm = {(cr, b): HistGradientBoostingRegressor(loss="quantile", quantile=cr, random_state=0).fit(Xb if b else X, y)
           for cr in P_COSTS for b in (False, True)}
    # amendment (2026-11-06, before the test run): gbm_cens sees censored inputs in training. The fit-period history is
    # replayed under the blind weekday quantile at the same critical ratio, so lags are sales (capped by that stock) and
    # stockout flags are informative; the target is the day's demand.
    for cr in P_COSTS:
        bq = np.stack([np.array([np.quantile(Df[s][wday[fit] == w], cr, method="inverted_cdf") for w in range(7)])
                       for s in range(S)]).astype(int)
        q_fit = bq[:, wday[fit]]
        sales_fit = np.minimum(Df, q_fit).astype(float)
        so_fit = (Df >= q_fit).astype(float)
        Xc = np.concatenate([gbm_features(sales_fit, so_fit, t, wday[fit][t], scale) for t in range(28, Df.shape[1])])
        gbm[(cr, "cens")] = HistGradientBoostingRegressor(loss="quantile", quantile=cr, random_state=0).fit(Xc, y)
    print(f"[{time.time() - t0:5.0f}s] gradient-boosted quantile models trained on {len(y):,} rows", flush=True)

    b_start = alpha_fit[:, -1]                               # filtered belief at the end of the fit period (uncensored)
    T = len(test)
    hist_days = np.r_[fit[-28:], test]                      # 28 days of history, then the test period
    results = {}
    for cr, p_cost in P_COSTS.items():
        C.set_costs(p_cost)
        kappa = np.array([KAPPA[(g, cr)] for g in group])
        es_a = C.es_alpha(D[:, fit[:365]], wday[fit[:365]], prof, np.maximum((D[:, fit[:28]] / prof[:, wday[fit[:28]]]).mean(1), 1e-3))
        for pol in ("siw_cases", "siw_poisson", "avg_cases", "map_cases", "adaptive_quantile", "gbm", "gbm_belief", "gbm_cens", "es_cens"):
            b = b_start.copy()
            obs = np.zeros((S, 28 + T))
            obs[:, :28] = D[:, fit[-28:]]
            so = np.zeros((S, 28 + T))
            level = np.maximum((D[:, fit[-28:]] / prof[:, wday[fit[-28:]]]).mean(1), 1e-3)
            cost, qs = np.zeros((S, T)), np.zeros((S, T), int)
            for j in range(T):
                t = 28 + j
                day = test[j]
                w = wday[day]
                bp = np.einsum("sr,srk->sk", b, hmm["A"])
                mu = hmm["lam"] * prof[:, w][:, None]
                if pol in ("siw_cases", "avg_cases", "map_cases"):
                    lib = pmf_cases[:, :, w]                                      # (S, 3, K)
                    if pol == "siw_cases":
                        mix = np.einsum("sr,srk->sk", bp, lib)
                        ec = nv_cost(mix, p_cost)
                        q = ec.argmin(1)
                        if (kappa > 0).any():
                            pmf_p, sf_p, _ = C.grids(mu, qmax)
                            I = C.info_censored(bp, pmf_p, sf_p)
                            q = np.where(kappa > 0, (ec - kappa[:, None] * ec.min(1, keepdims=True) * I).argmin(1), q)
                    else:
                        qi = quantile_from_pmf(lib, cr)                           # (S, 3)
                        q = np.rint((bp * qi).sum(1)).astype(int) if pol == "avg_cases" else qi[np.arange(S), bp.argmax(1)]
                elif pol == "siw_poisson":
                    pmf_p, sf_p, ec = C.grids(mu, qmax)
                    ecm = np.einsum("sr,srq->sq", bp, ec)
                    q = ecm.argmin(1)
                    if (kappa > 0).any():
                        I = C.info_censored(bp, pmf_p, sf_p)
                        q = np.where(kappa > 0, (ecm - kappa[:, None] * ecm.min(1, keepdims=True) * I).argmin(1), q)
                elif pol == "adaptive_quantile":
                    hist_same = [obs[s, [u for u in range(max(0, t - 56), t) if wday[hist_days[u]] == w]] for s in range(S)]
                    q = np.array([int(np.quantile(h, cr, method="inverted_cdf")) if len(h) else 0 for h in hist_same])
                elif pol in ("gbm", "gbm_belief"):
                    Xt = gbm_features(obs, so, t, w, scale, belief=(b if pol == "gbm_belief" else None))
                    q = np.maximum(np.rint(gbm[(cr, pol == "gbm_belief")].predict(Xt) * scale), 0).astype(int)
                elif pol == "gbm_cens":
                    q = np.maximum(np.rint(gbm[(cr, "cens")].predict(gbm_features(obs, so, t, w, scale)) * scale), 0).astype(int)
                elif pol == "es_cens":
                    q = C.quantile_pois(level * prof[:, w], qmax)
                dem = D[:, day]
                sales = np.minimum(dem, q)
                stock_out = dem >= q
                cost[:, j] = C.H_COST * np.maximum(q - dem, 0) + p_cost * np.maximum(dem - q, 0)
                qs[:, j] = q
                obs[:, t], so[:, t] = sales, stock_out
                k = np.arange(qmax + 1)
                pmf = np.exp(C.log_pois(k, mu[..., None]))
                cdf_below = np.concatenate([np.zeros((S, 3, 1)), np.cumsum(pmf, -1)[..., :-1]], -1)
                like = np.where(stock_out[:, None], 1.0 - cdf_below[np.arange(S), :, np.minimum(q, qmax)],
                                pmf[np.arange(S), :, np.minimum(sales, qmax)])
                post = bp * np.maximum(like, 1e-300)
                b = post / post.sum(1, keepdims=True)
                if pol == "es_cens":
                    o = np.where(stock_out, np.maximum(sales, level * prof[:, w]), sales)
                    level = level + es_a * (o / prof[:, w] - level)
            results[(cr, pol)] = {"cost": cost.sum(1), "zero": (qs == 0).mean(), "stockout": None}
            print(f"[{time.time() - t0:5.0f}s] CR {cr} {pol}: test cost {cost.sum():,.0f}; zero-stock days {(qs == 0).mean():.2%}", flush=True)

    # comparisons: pooled over both ratios (per-series total cost), bootstrap over series
    pols = ["siw_cases", "siw_poisson", "avg_cases", "map_cases", "adaptive_quantile", "gbm", "gbm_belief", "gbm_cens", "es_cens"]
    tot = {p: sum(results[(cr, p)]["cost"] for cr in P_COSTS) for p in pols}
    rng = np.random.default_rng(C.BOOT_SEED)
    bi = rng.integers(0, S, (C.N_BOOT, S))
    rows = []
    for base in ["gbm", "gbm_cens", "adaptive_quantile", "gbm_belief", "map_cases", "avg_cases", "siw_poisson", "es_cens"]:
        for scope, mask in (("all", np.ones(S, bool)), ("mid", group == "mid"), ("low", group == "low")):
            for crs in (("both", list(P_COSTS)), ("0.5", [0.5]), ("0.8", [0.8])):
                c = sum(results[(cr, "siw_cases")]["cost"] for cr in crs[1])[mask]
                bb = sum(results[(cr, base)]["cost"] for cr in crs[1])[mask]
                idx = bi[:, :mask.sum()] % mask.sum()
                bs = 1 - c[idx].sum(1) / bb[idx].sum(1)
                rows.append({"baseline": base, "series": scope, "critical_ratio": crs[0], "cost_reduction": 1 - c.sum() / bb.sum(),
                             "lo": np.quantile(bs, 0.025), "hi": np.quantile(bs, 0.975), "series_better": int((c < bb).sum()),
                             "n": int(mask.sum())})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    pd.DataFrame([{"critical_ratio": cr, "policy": p, "test_cost": results[(cr, p)]["cost"].sum(),
                   "zero_stock_days": results[(cr, p)]["zero"]} for cr in P_COSTS for p in pols]).to_csv(OUT / "totals.csv", index=False)
    prim = comp[(comp.baseline == "gbm") & (comp.series == "all") & (comp.critical_ratio == "both")].iloc[0]
    passed = bool(prim.cost_reduction > 0 and prim.lo > 0)
    f = lambda v: f"{v:+.1%}"
    lines = [f"# R4c: inventory on M5, scored {TEST[0]} .. {TEST[1]} (fit {FIT[0]} .. {FIT[1]}), 400 series", "",
             f"**Primary (pre-registered):** case-library SIW vs gradient-boosted quantile forecasting, pooled over series and both "
             f"cost ratios: **{f(prim.cost_reduction)} [{f(prim.lo)}, {f(prim.hi)}]**, {prim.series_better}/{prim.n} series "
             f"better -> **{'met' if passed else 'not met'}**.", "",
             "| SIW (case libraries) vs | Series | Critical ratio | Cost reduction | 95% interval | Series better |", "|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.baseline} | {r.series} | {r.critical_ratio} | {f(r.cost_reduction)} | [{f(r.lo)}, {f(r.hi)}] | {r.series_better}/{r.n} |")
    lines += ["", "| Policy | Test cost, ratio 0.5 | Test cost, ratio 0.8 | Zero-stock days (0.5 / 0.8) |", "|---|---|---|---|"]
    for p in pols:
        lines.append(f"| {p} | {results[(0.5, p)]['cost'].sum():,.0f} | {results[(0.8, p)]['cost'].sum():,.0f} | "
                     f"{results[(0.5, p)]['zero']:.1%} / {results[(0.8, p)]['zero']:.1%} |")
    lines += ["", f"Case libraries: median {int(np.median(n_cases))} real days per (regime, weekday) library; "
              f"{(n_cases < MIN_CASES).mean():.1%} of libraries fall back to the Poisson model (< {MIN_CASES} days)."]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    from protorl.utils import run_manifest, save_json
    save_json(run_manifest(experiment="r4c_inventory_test", n_series=S, fit=FIT, test=TEST, kappa={f"{k[0]}_{k[1]}": v for k, v in KAPPA.items()},
                           primary=prim.to_dict(), passed=passed, wall_seconds=time.time() - t0), OUT / "manifest.json")
    print("\n".join(lines[:4]))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
