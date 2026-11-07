#!/usr/bin/env python
"""R6b: the frozen R5c forecaster (tracked level of log demand, 4 deviation regimes, Kaplan-Meier case libraries per
regime, filter with the censored likelihood) inside R6's lost-sales benchmark with lead times (Zipkin's myopic rule,
600 M5 series, 365-day burn-in, refits every 91 days, censored after the burn-in). Protocol: docs/decision_log.md (R6b).

Usage:  python scripts/r6b_r5c_forecaster.py --settings 2,9 [4,9 ...]     # one CSV per setting in results/r6/r6b_runs/
        python scripts/r6b_r5c_forecaster.py --grade
        python scripts/r6b_r5c_forecaster.py --smoke                      # synthetic demand only
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtr

import r5_newsvendor_benchmark as R5
import r6_lost_sales as R6

ALPHA, K, STARTS = 0.3, 4, 5                      # R5c, frozen
TAIL = 0.1                                        # R5c: KM mass beyond the largest library value sits 0.1 above it
OUT = ROOT / "results" / "r6"
RUNS = OUT / "r6b_runs"
LOG2PI = 0.5 * np.log(2 * np.pi)


def logpdf(x, mu, sd):
    return -0.5 * ((x - mu) / sd) ** 2 - np.log(sd) - LOG2PI


def logsf(x, mu, sd):
    return log_ndtr(-(x - mu) / sd)


def km_masses(v: np.ndarray, c: np.ndarray):
    """Kaplan-Meier point masses over library values v with censor flags c; None for an empty library."""
    if len(v) == 0:
        return None
    o = np.lexsort((c, v))                        # uncensored before censored at ties
    v, c = v[o], c[o].astype(bool)
    at = np.arange(len(v), 0, -1, dtype=float)
    S = np.cumprod(np.where(c, 1.0, 1 - 1.0 / at))
    prev = np.concatenate([[1.0], S[:-1]])
    m = np.where(c, 0.0, prev - S)
    if S[-1] > 1e-12:                             # largest value censored: the rest of the mass sits above it
        v, m = np.append(v, v[-1] + TAIL), np.append(m, S[-1])
    keep = m > 0
    return v[keep], m[keep] / m[keep].sum()


def run(series: list[dict], L: int, p: float) -> list[dict]:
    S = len(series)
    BURN, REFIT = R6.BURN, R6.REFIT
    cr = p / (p + R6.H)
    st = []
    for s in series:
        d = s["d"].astype(float)
        sc = d[:BURN].mean()
        sc = sc if sc > 0 else 1.0
        y = np.log1p(d / sc)
        w = s["wday"]
        off = np.zeros(7)
        for k in range(7):
            if (w[:BURN] == k).sum() >= 2:
                off[k] = y[:BURN][w[:BURN] == k].mean() - y[:BURN].mean()
        lvl = (y[:BURN] - off[w[:BURN]])[:7].mean()
        dev = np.full(len(d), np.nan)
        for t in range(BURN):
            yd = y[t] - off[w[t]]
            dev[t] = yd - lvl
            lvl += ALPHA * (yd - lvl)
        mu = d[:BURN].mean()
        st.append({"d": d, "w": w, "sc": sc, "off": off, "lvl": lvl, "dev": dev, "cf": np.zeros(len(d), bool),
                   "onhand": float(np.round(mu * (L + 1))), "pipe": [float(np.round(mu))] * L, "cost": 0.0, "lost": 0.0,
                   "zero": 0, "mu": mu})
    Ln = np.array([len(z["d"]) for z in st])
    for t0 in range(BURN, Ln.max(), REFIT):
        live = [i for i in range(S) if Ln[i] > t0]
        if not live:
            break
        Dv = np.stack([st[i]["dev"][:t0] for i in live])
        CF = np.stack([st[i]["cf"][:t0] for i in live])
        mu_, var_, A_, gam = R5.fit_ghmm_batch(Dv, ~CF, K, STARTS, R5.SEED)     # fitted on uncensored days
        sd_ = np.sqrt(var_)
        lab = gam.argmax(2)
        b = np.full((len(live), K), 1.0 / K)       # filtered belief through t0 - 1, censored likelihood on stockouts
        for t in range(t0):
            if t:
                b = np.einsum("sk,skj->sj", b, A_)
            x_ = Dv[:, t:t + 1]
            lk = np.where(CF[:, t:t + 1], logsf(x_, mu_, sd_), logpdf(x_, mu_, sd_))
            b = b * np.exp(lk - lk.max(1, keepdims=True)); b /= b.sum(1, keepdims=True)
        for j, i in enumerate(live):
            z = st[i]
            libs = [km_masses(Dv[j][lab[j] == r], CF[j][lab[j] == r]) for r in range(K)]
            A, mu_j, sd_j = A_[j], mu_[j], sd_[j]
            Apow = [np.linalg.matrix_power(A, k + 1) for k in range(L + 1)]
            bj = b[j].copy()
            for t in range(t0, min(t0 + REFIT, Ln[i])):
                z["onhand"] += z["pipe"].pop(0)
                pmfs = []
                for k in range(L + 1):              # day t + k: regimes propagated k + 1 steps, level held constant
                    pi_k = bj @ Apow[k]
                    base = z["lvl"] + z["off"][z["w"][min(t + k, Ln[i] - 1)]]
                    pmf = np.zeros(R6.KMAX)
                    for r in range(K):
                        if libs[r] is None:
                            continue
                        vals, mass = libs[r]
                        units = np.clip(np.round(np.expm1(base + vals) * z["sc"]), 0, R6.KMAX - 1).astype(int)
                        pmf += pi_k[r] * np.bincount(units, weights=mass, minlength=R6.KMAX)
                    pmfs.append(pmf / pmf.sum())
                q = R6.myopic_order(z["onhand"], z["pipe"], pmfs, cr)
                z["pipe"].append(float(q))
                dem = z["d"][t]
                s_ = min(z["onhand"], dem)
                so = dem > s_
                z["lost"] += dem - s_; z["zero"] += z["onhand"] == 0
                z["onhand"] -= s_
                z["cost"] += R6.H * z["onhand"] + p * (dem - s_)
                # observe the day's sales: belief and level updates as in R5c (conditional mean on a stockout)
                dev_obs = np.log1p(s_ / z["sc"]) - (z["lvl"] + z["off"][z["w"][t]])
                bp = bj @ A
                lk = logsf(dev_obs, mu_j, sd_j) if so else logpdf(dev_obs, mu_j, sd_j)
                bj = bp * np.exp(lk - lk.max()); bj /= bj.sum()
                if so:
                    zt = (dev_obs - mu_j) / sd_j
                    cm = mu_j + sd_j * np.exp(-0.5 * zt ** 2 - LOG2PI) / np.maximum(ndtr(-zt), 1e-12)
                    dev_used = float((bj * np.maximum(cm, dev_obs)).sum())
                else:
                    dev_used = dev_obs
                z["dev"][t], z["cf"][t] = dev_obs, so
                z["lvl"] += ALPHA * dev_used
    return [{"cost": z["cost"] / max(z["mu"], 1e-6), "zero_days": z["zero"] / max(1, len(z["d"]) - BURN),
             "fill": float(1 - z["lost"] / max(z["d"][BURN:].sum(), 1))} for z in st]


def synthetic(n: int = 8, T: int = 365 + 546, seed: int = 0) -> list[dict]:
    """Regime-switching Poisson demand with a weekday profile and a slow trend (smoke test only)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        prof = np.array([0.8, 0.8, 0.9, 1.0, 1.2, 1.4, 0.9])
        lv = np.array([3.0, 8.0]) * rng.uniform(0.5, 2.0)
        r, d = 0, np.zeros(T)
        trend = np.exp(np.linspace(0, rng.normal(0, 0.4), T))
        for t in range(T):
            r = r if rng.random() > 0.03 else 1 - r
            d[t] = rng.poisson(lv[r] * prof[t % 7] * trend[t])
        out.append({"id": f"syn{i}", "d": d, "wday": np.arange(T) % 7, "group": "syn"})
    return out


def grade() -> None:
    base = pd.read_csv(OUT / "runs.csv")
    hd = pd.read_csv(OUT / "hdpo_runs.csv")
    ours = pd.concat([pd.read_csv(f) for f in sorted(RUNS.glob("L*_p*.csv"))])
    df = pd.concat([base, hd, ours])
    piv = df.pivot_table(index=["L", "p", "id"], columns="method", values="cost")
    rows = []
    for (L, p), g in piv.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        if "r6b" not in g or g["r6b"].isna().any():
            continue
        ids = g.index.values; n = len(ids)
        rng = np.random.default_rng([20261107, int(L), int(p)])     # per-setting seed: intervals do not depend on
        idx = rng.integers(0, n, (2000, n))                          # which other settings have finished
        best = min(("mw", "saa", "es"), key=lambda m: g[m].sum())
        for b_ in ("mw", "es", "saa", "ours", "hdpo", "base_stock", "capped_base_stock"):
            o, b = g["r6b"].values, g[b_].values
            bs = 1 - o[idx].sum(1) / b[idx].sum(1)
            rows.append({"L": L, "p": p, "baseline": b_, "best_forecaster": b_ == best,
                         "cost_reduction": 1 - o.sum() / b.sum(), "lo": float(np.quantile(bs, 0.025)),
                         "hi": float(np.quantile(bs, 0.975)), "series_better": int((o < b).sum()), "n": n})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "r6b_comparisons.csv", index=False)
    f = lambda v: f"{v:+.1%}"
    lines = ["# R6b: the frozen R5c forecaster in the lost-sales benchmark with lead times (600 M5 series)", "",
             "Cost reduction of R6b relative to each baseline (positive = R6b cheaper); 95% interval: bootstrap over "
             "series. `ours` = R6's Poisson-HMM forecaster.", "",
             "| L | p | Baseline | Cost reduction | 95% interval | Series better |", "|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        tag = " (best forecaster)" if r.best_forecaster else ""
        lines.append(f"| {r.L} | {r.p} | {r.baseline}{tag} | {f(r.cost_reduction)} | [{f(r.lo)}, {f(r.hi)}] | {r.series_better}/{r.n} |")
    prim = comp[(comp.L == 2) & (comp.p == 9) & (comp.baseline == "mw")]
    if len(prim):
        r = prim.iloc[0]
        lines += ["", f"**Primary (L = 2, p = 9, vs KM moving window):** {f(r.cost_reduction)} [{f(r.lo)}, {f(r.hi)}]. "
                  f"R6b-P (lower bound above -2%): {'met' if r.lo > -0.02 else 'not met'}."]
    m = df[df.method.isin(["r6b", "mw", "es", "ours", "hdpo"])]
    m = m[m.set_index(["L", "p"]).index.isin(ours.set_index(["L", "p"]).index.unique())]
    tab = m.groupby("method")[["cost", "fill", "zero_days"]].mean()
    lines += ["", "Means over series and the settings run:", "", "```", tab.round(3).to_string(), "```"]
    (OUT / "R6B_SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["2,9"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grade", action="store_true")
    args = ap.parse_args()
    if args.grade:
        grade(); return
    t0 = time.time()
    if args.smoke:
        series = synthetic()
        res = run(series, 2, 9)
        mw = [R6.run_policy(s["d"], s["wday"], 2, 9, R6.baseline_forecaster("mw", s["d"], s["wday"], 2)) for s in series]
        print(f"[{time.time() - t0:5.0f}s] synthetic, L=2 p=9:")
        print(pd.DataFrame({"r6b": pd.DataFrame(res).mean(), "mw": pd.DataFrame(mw).mean()}).round(3).to_string())
        return
    RUNS.mkdir(parents=True, exist_ok=True)
    series = [s for s in R5.load("m5") if len(s["d"]) >= R6.BURN + 365]
    for spec in args.settings:
        L, p = map(int, spec.split(","))
        f = RUNS / f"L{L}_p{p}.csv"
        if f.exists():
            continue
        res = run(series, L, p)
        pd.DataFrame([{"id": s["id"], "group": s.get("group", ""), "method": "r6b", "L": L, "p": p, **r}
                      for r, s in zip(res, series)]).to_csv(f, index=False)
        print(f"[{time.time() - t0:6.0f}s] R6b L={L} p={p} done", flush=True)


if __name__ == "__main__":
    main()
