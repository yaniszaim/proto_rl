#!/usr/bin/env python
"""R5d: the censored non-stationary newsvendor with equal information. Every method observes the 60-day burn-in
uncensored and only sales afterwards. R5b/R5c's censored baselines were censored from day 1 while ours saw the burn-in;
this corrects that asymmetry. Two baselines are added: a Kaplan-Meier estimate over Keskin et al.'s moving window, and
the adaptive subgradient method of Huh & Rusmevichientong (2009), with its step size tuned in hindsight. Per-series
costs are saved, so every comparison has a bootstrap interval. Protocol: docs/decision_log.md (R5d).

Usage:  python scripts/r5d_censored_equal.py --dataset m5 [--workers 4]
        python scripts/r5d_censored_equal.py --grade
        python scripts/r5d_censored_equal.py --smoke                     # synthetic demand only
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import r5_newsvendor_benchmark as R
import r5b_censored as B
import r5c_confirm as C5
import r5c_level_regimes as L

OUT = ROOT / "results" / "r5d"
CR = 0.7
ALPHA, K = 0.3, 4                                 # R5c, frozen
GAMMAS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
WINDOWS = (7, 14, 28, 56, 112)                    # hindsight window lengths for the KM window
DATASETS = ("owid_countries", "rossmann", "m5")


# ----------------------------------------------------------------------------------------------- baselines
def wfac(obs: np.ndarray, wd: np.ndarray, t: int) -> np.ndarray:
    """R.weekday_factors for G sales histories at once: obs (G, T) -> (G, 7)."""
    past, w = obs[:, :t], wd[:t]
    mu = past.mean(1)
    f = np.ones((len(obs), 7))
    for k in range(7):
        sel = w == k
        if sel.sum() >= 2:
            f[:, k] = np.where(mu > 0, np.maximum(past[:, sel].mean(1) / np.where(mu > 0, mu, 1.0), 1e-3), 1.0)
    return f


def km_policy(x: np.ndarray, wd: np.ndarray, cr: float, window: int | None = None, adj: str | None = None) -> np.ndarray:
    """KM-SAA (Huh et al. 2011) over all past days, or over the last `window` days (Keskin et al.'s moving window);
    orders 10% above the largest observation when the estimate does not reach the ratio. adj: None (raw), "fixed"
    (weekday factors from the uncensored burn-in) or "online" (factors re-estimated from observed sales every 7 days).
    Stockouts are tested in adjusted units, so exact ties do not depend on rounding."""
    if adj == "fixed":
        fw = R.weekday_factors(x, wd, R.BURN)[wd]
        return km_policy(x / fw, wd, cr, window) * fw
    T = len(x)
    q = np.full(T, np.nan)
    obs, cf = x.copy(), np.zeros(T, bool)
    f = R.weekday_factors(x, wd, R.BURN) if adj else np.ones(7)
    for t in range(R.BURN, T):
        if adj and t % 7 == 0:
            f = R.weekday_factors(obs, wd, t)
        lo = 0 if window is None else max(0, t - window)
        y = obs[lo:t] / f[wd[lo:t]] if adj else obs[lo:t]
        v = B.km_quantile(y, cf[lo:t], cr)
        if not np.isfinite(v):
            v = y.max() * 1.1
        q[t] = v * f[wd[t]] if adj else v
        obs[t], cf[t] = min(x[t], q[t]), (x[t] / f[wd[t]] if adj else x[t]) >= v
    return q


def chen_policy(x: np.ndarray, cr: float, xbar: float, kappa: float = 1.0) -> np.ndarray:
    """Chen et al. (2025) Algorithm 2 as in r5b_censored.run_chen_censored, with the burn-in observed uncensored."""
    T = len(x)
    b = R.H_COST * cr / (1 - cr)
    hb = R.H_COST + b
    grid = np.linspace(0, xbar, 200)
    lg = np.log(2 * T * T / R.DELTA)
    q = np.full(T, np.nan)
    active = np.ones(len(grid), bool)
    ind_sum = np.zeros(len(grid))
    n, l = 0, 0
    sales, cens = [], []
    for t in range(T):
        q[t] = grid[active].max() if active.any() else xbar
        d = x[t]
        y, c = (d, False) if t < R.BURN else (min(d, q[t]), d >= q[t])
        sales.append(y)
        cens.append(c)
        n += 1
        if not c:
            ind_sum += (y <= grid)
        g = hb * ind_sum / n - b
        active &= g <= kappa * hb * np.sqrt(lg / n)
        fired = False
        if t - l >= 2:
            ys = np.array(sales[l:t]); cs = np.array(cens[l:t])
            unc = np.sort(ys[~cs])
            for back in R.NSAA_BACKS:
                s = t - back + 1
                if s <= l:
                    break
                yr = np.array(sales[s:t + 1])
                pts = np.sort(np.concatenate([ys[~cs], yr]))
                pts = pts[pts <= q[t]]
                if not len(pts):
                    continue
                g1 = np.searchsorted(unc, pts, side="right") / max(len(ys), 1)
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


def es_policy(x: np.ndarray, cr: float) -> np.ndarray:
    """Exponential smoothing with the usual stockout correction (r5b_censored.run_es_cens), burn-in uncensored."""
    T = len(x)
    q = np.full(T, np.nan)
    level, ratios = x[0], []
    for t in range(1, T):
        r = np.sort(ratios) if ratios else np.array([1.0])
        q[t] = level * r[R.k_index(len(r), cr)]
        if t < R.BURN:
            obs = x[t]
        else:
            y = min(x[t], q[t])
            obs = max(y, level) if x[t] >= q[t] else y
        ratios.append(obs / max(level, 1e-9))
        level = level + R.ES_ALPHA * (obs - level)
    return q


def aim_policy(x: np.ndarray, wd: np.ndarray, cr: float, decay: bool, adj: str | None = None) -> np.ndarray:
    """Huh & Rusmevichientong (2009): projected subgradient steps on the order level using only the stockout indicator
    (gradient h without a stockout, -b with one, divided by max(h, b)); step gamma / sqrt(n) (decay) or gamma
    (constant, for drifting demand); warm start at the burn-in critical-ratio quantile; adj as in km_policy (the level
    is in weekday-adjusted units). Rows: GAMMAS."""
    b = R.H_COST * cr / (1 - cr)
    m = max(R.H_COST, b)
    T, G = len(x), len(GAMMAS)
    g = np.asarray(GAMMAS, float)
    f = np.repeat(R.weekday_factors(x, wd, R.BURN)[None], G, 0) if adj else np.ones((G, 7))
    obs = np.repeat(x[None], G, 0)
    y = np.full(G, np.sort(x[:R.BURN] / f[0, wd[:R.BURN]])[R.k_index(R.BURN, cr)])
    Q = np.full((G, T), np.nan)
    for t in range(R.BURN, T):
        if adj == "online" and t % 7 == 0:
            f = wfac(obs, wd, t)
        q = y * f[:, wd[t]]
        Q[:, t] = q
        so = x[t] / f[:, wd[t]] >= y
        obs[:, t] = np.minimum(x[t], q)
        y = np.maximum(0.0, y - (g / np.sqrt(t - R.BURN + 1) if decay else g) * np.where(so, -b, R.H_COST) / m)
    return Q


def baselines_one(s: dict) -> dict:
    x, wd, T = s["x"], s["wday"], len(s["x"])
    fw = R.weekday_factors(x, wd, R.BURN)[wd]     # fixed weekday profile from the uncensored burn-in (Chen's variant)
    W = int(np.ceil(np.sqrt(T)))
    c = lambda q: float(R.cost(q[R.BURN:], x[R.BURN:], CR).sum())
    res = {}
    for tag, adj in (("", None), ("_adj", "fixed"), ("_onl", "online")):
        res["km_saa" + tag] = c(km_policy(x, wd, CR, adj=adj))
        res["km_mw" + tag] = c(km_policy(x, wd, CR, W, adj=adj))
        for w in WINDOWS:
            res[f"km_w{w}{tag}"] = c(km_policy(x, wd, CR, w, adj=adj))
        for decay in (True, False):
            Q = aim_policy(x, wd, CR, decay, adj=adj)
            for gi, g in enumerate(GAMMAS):
                res[f"aim_{'dec' if decay else 'const'}{tag}_{g}"] = c(Q[gi])
    res["chen"] = c(chen_policy(x, CR, xbar=3 * x[:R.BURN].max()))
    res["chen_adj"] = c(chen_policy(x / fw, CR, xbar=3 * (x / fw)[:R.BURN].max()) * fw)
    res["es_cens"] = c(es_policy(x, CR))
    return res


def ours(series: list[dict]) -> np.ndarray:
    q = L.run_level(series, (CR,), ALPHA, K, censored=True)
    return np.array([R.cost(qi[CR][R.BURN:], s["x"][R.BURN:], CR).sum() for qi, s in zip(q, series)])


# ----------------------------------------------------------------------------------------------- run and grade
def scaled(raw: list[dict]) -> list[dict]:
    out = []
    for s in raw:
        sc = s["d"][:R.BURN].mean()
        out.append({**s, "x": s["d"] / (sc if sc > 0 else 1.0)})
    return out


def run_dataset(name: str, workers: int) -> None:
    t0 = time.time()
    series = scaled(C5.load(name))
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"{name}: {len(series)} series", flush=True)
    ours_f = out / "ours.csv"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fut = pool.map(baselines_one, series, chunksize=4)
        if not ours_f.exists():                   # the candidate is deterministic; computed once
            pd.DataFrame({"id": [s["id"] for s in series], "r5c_cens": ours(series)}).to_csv(ours_f, index=False)
            print(f"[{time.time() - t0:6.0f}s] ours done", flush=True)
        base = list(fut)
    o = pd.read_csv(ours_f)
    assert list(o.id) == [s["id"] for s in series]
    df = pd.DataFrame(base)
    df.insert(0, "r5c_cens", o.r5c_cens.values)
    df.insert(0, "id", o.id.values)
    df.to_csv(out / "costs.csv", index=False)
    print(f"[{time.time() - t0:6.0f}s] {name} done", flush=True)


def grade() -> None:
    rows = []
    for name in DATASETS:
        f = OUT / name / "costs.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        n = len(df)
        rng = np.random.default_rng([20261107, DATASETS.index(name)])
        idx = rng.integers(0, n, (2000, n))
        o = df["r5c_cens"].values
        cols = [c for c in df.columns if c not in ("id", "r5c_cens")]
        tot = df[cols].sum()
        aim = [c for c in cols if c.startswith("aim_")]
        named = {"KM-SAA (Huh et al. 2011)": ["km_saa", "km_saa_adj", "km_saa_onl"],
                 "KM moving window (Keskin et al. + KM)": ["km_mw", "km_mw_adj", "km_mw_onl"],
                 "KM window, length tuned in hindsight": [c for c in cols if c.startswith(("km_mw", "km_w"))],
                 "Chen et al. (2025) Alg. 2": ["chen", "chen_adj"], "ES, stockout-corrected": ["es_cens"],
                 "AIM (Huh & Rusmevichientong 2009), step tuned in hindsight": aim, "best published, chosen in hindsight": cols}
        for label, cand in named.items():
            best = tot[cand].idxmin()
            b = df[best].values
            bs = 1 - o[idx].sum(1) / b[idx].sum(1)
            rows.append({"dataset": name, "baseline": label, "variant": best, "cost_reduction": 1 - o.sum() / b.sum(),
                         "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)),
                         "series_better": int((o < b).sum()), "n": n})
        old = pd.read_csv(ROOT / "results" / "r5c" / name / "totals.csv")
        old = old[(old.method == "r5c_cens") & (old.critical_ratio == CR)].total_cost
        if len(old):
            rows.append({"dataset": name, "baseline": "(check) R5c total, this run vs R5c's run", "variant": "",
                         "cost_reduction": 1 - o.sum() / float(old.iloc[0]), "lo": np.nan, "hi": np.nan, "series_better": 0, "n": n})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    pct = lambda v: f"{v:+.1%}" if np.isfinite(v) else ""
    lines = ["# R5d: censored newsvendor with equal information (critical ratio 0.7)", "",
             "Cost reduction of R5c-censored relative to each baseline (positive = ours cheaper); every method sees the "
             "60-day burn-in uncensored; 95% interval: bootstrap over series.", "",
             "| Dataset | Baseline | Variant | Cost reduction | 95% interval | Series better |", "|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        ci = f"[{pct(r.lo)}, {pct(r.hi)}]" if np.isfinite(r.lo) else ""
        lines.append(f"| {r.dataset} | {r.baseline} | {r.variant} | {pct(r.cost_reduction)} | {ci} | {r.series_better}/{r.n} |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def synthetic(n: int = 6, T: int = 420, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        lv = np.array([4.0, 10.0]) * rng.uniform(0.5, 2.0)
        prof = np.array([0.8, 0.8, 0.9, 1.0, 1.2, 1.4, 0.9])
        r, d = 0, np.zeros(T)
        for t in range(T):
            r = r if rng.random() > 0.03 else 1 - r
            d[t] = rng.poisson(lv[r] * prof[t % 7])
        out.append({"id": f"syn{i}", "d": d, "wday": np.arange(T) % 7})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        t0 = time.time()
        series = scaled(synthetic())
        o = ours(series)
        base = pd.DataFrame([baselines_one(s) for s in series])
        tot = base.sum()
        print(f"[{time.time() - t0:5.0f}s] synthetic totals: ours {o.sum():.1f}; "
              + "; ".join(f"{k} {tot[k]:.1f}" for k in ("km_saa", "km_saa_onl", "km_mw_adj", "km_mw_onl", "chen", "chen_adj", "es_cens"))
              + f"; best AIM {tot[[c for c in tot.index if c.startswith('aim_')]].min():.1f}")
        return
    if args.grade:
        grade()
        return
    run_dataset(args.dataset, args.workers)


if __name__ == "__main__":
    main()
