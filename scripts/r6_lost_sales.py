#!/usr/bin/env python
"""R6: lost-sales inventory with lead times (Zipkin's canonical model) on 600 M5 series, with censored lost sales.

Every forecasting method feeds the same published decision rule, Zipkin's myopic policy: order q so that the expected
cost in the period the order arrives is minimal, i.e. q = the critical-ratio quantile of D_{t+L} - I (floored at 0),
where I is the on-hand stock just before the arrival, projected with the method's predictive pmfs for days t..t+L-1.
Forecasts: ours (3-state Poisson HMM with weekday profile, censored likelihood, belief propagated over the lead time),
mw (Keskin et al. moving window, Kaplan-Meier corrected), saa, es. Classical static heuristics: base-stock and capped
base-stock (Xin 2021) optimised once by simulation on the burn-in year. Protocol: docs/decision_log.md (R6).

Usage:  python scripts/r6_lost_sales.py [--workers 6] [--smoke]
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
from scipy.special import gammaln

OUT = ROOT / "results" / "r6"
BURN, REFIT, H = 365, 91, 1.0
LEADS, PENALTIES = (1, 2, 4), (4, 9, 19)
KMAX = 400                                         # demand support 0..KMAX-1 for pmfs


# ----------------------------------------------------------------------------------------------- core pieces
def onhand_step(dist: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Apply one period of lost-sales demand (pmf f) to an on-hand distribution."""
    n = len(dist)
    f = f[:n] if len(f) >= n else np.pad(f, (0, n - len(f)))
    g = np.convolve(dist[::-1], f)                 # new[j] = sum_i dist[i] f[i - j] = g[n - 1 - j]
    new = np.zeros(n)
    new[1:] = g[n - 2::-1][:n - 1] if n > 1 else 0.0
    cdf = np.cumsum(f)
    ge = np.concatenate([[1.0], 1.0 - cdf[:n - 1]])  # P(D >= i)
    new[0] = float((dist * ge).sum())
    return new


def myopic_order(onhand: float, pipe: list, pmfs: list, cr: float) -> int:
    """pmfs[k]: predictive pmf of day t + k, k = 0..L. Returns the critical-ratio quantile of D_{t+L} - I (>= 0)."""
    n = int(onhand + sum(pipe)) + 1
    dist = np.zeros(n)
    dist[int(onhand)] = 1.0
    for k in range(len(pipe) + 1):
        dist = onhand_step(dist, pmfs[k])
        if k < len(pipe) and pipe[k] > 0:
            dist = np.concatenate([np.zeros(int(pipe[k])), dist])
    fL = pmfs[-1]
    z = np.convolve(fL, dist[::-1])                # pmf of Z = D - I on support -(len(dist)-1) .. len(fL)-1
    off = len(dist) - 1
    c = np.cumsum(z)
    k = int(np.searchsorted(c, cr - 1e-12))
    return max(0, k - off)


def pois_pmf(mu: float) -> np.ndarray:
    k = np.arange(KMAX)
    p = np.exp(k * np.log(max(mu, 1e-9)) - mu - gammaln(k + 1))
    return p / p.sum()


def km_pmf_loop(y: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Reference implementation (loop)."""
    if len(y) == 0:
        return pois_pmf(1.0)
    o = np.lexsort((c, y))
    y, c = y[o].astype(int), c[o].astype(bool)
    at = np.arange(len(y), 0, -1, dtype=float)
    S = np.cumprod(np.where(c, 1.0, 1 - 1.0 / at))
    pmf = np.zeros(KMAX)
    prev = 1.0
    for yi, si, ci in zip(y, S, c):
        if not ci:
            pmf[min(yi, KMAX - 1)] += prev - si
        prev = si
    pmf[min(int(y.max()), KMAX - 1)] += prev
    return pmf / pmf.sum()


def km_pmf(y: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Kaplan-Meier pmf on integers from sales y with stockout flags c (remaining mass on the largest value)."""
    if len(y) == 0:
        return pois_pmf(1.0)
    o = np.lexsort((c, y))
    y, c = np.asarray(y)[o].astype(int), np.asarray(c)[o].astype(bool)
    at = np.arange(len(y), 0, -1, dtype=float)
    S = np.cumprod(np.where(c, 1.0, 1 - 1.0 / at))
    prev = np.concatenate([[1.0], S[:-1]])
    mass = np.where(c, 0.0, prev - S)
    pmf = np.bincount(np.minimum(y, KMAX - 1), weights=mass, minlength=KMAX)[:KMAX]
    pmf[min(int(y.max()), KMAX - 1)] += S[-1]
    return pmf / pmf.sum()


# ----------------------------------------------------------------------------------------------- simulation
def run_policy(d: np.ndarray, wday: np.ndarray, L: int, p: float, forecaster, refit_hook=None) -> dict:
    """Simulate from day BURN with on-hand starting at the burn-in mean x (L + 1); forecaster(t, obs, flags) -> list of
    L + 1 pmfs for days t..t+L. Days before BURN are observed uncensored."""
    T = len(d)
    cr = p / (p + H)
    onhand = float(np.round(d[:BURN].mean() * (L + 1)))
    pipe = [float(np.round(d[:BURN].mean()))] * (L - 1)
    obs = d.astype(float).copy()
    flag = np.zeros(T, bool)
    cost = np.zeros(T)
    lost = np.zeros(T)
    zero_days = 0
    arrivals = [float(np.round(d[:BURN].mean()))] if L >= 1 else []
    pipe_full = [float(np.round(d[:BURN].mean()))] * L        # orders arriving at t, t+1, ..., t+L-1
    for t in range(BURN, T):
        onhand += pipe_full.pop(0)
        pmfs = forecaster(t, obs, flag)
        q = myopic_order(onhand, pipe_full, pmfs, cr)
        pipe_full.append(float(q))
        dem = d[t]
        s = min(onhand, dem)
        obs[t], flag[t] = s, dem >= onhand and dem > s
        lost[t] = dem - s
        zero_days += onhand == 0
        onhand -= s
        cost[t] = H * onhand + p * lost[t]
    mu = max(d[:BURN].mean(), 1e-6)
    return {"cost": float(cost[BURN:].sum() / mu), "zero_days": zero_days / max(1, T - BURN),
            "fill": float(1 - lost[BURN:].sum() / max(d[BURN:].sum(), 1))}


def weekday_factors(x: np.ndarray, w: np.ndarray, t: int) -> np.ndarray:
    past, ww = x[:t], w[:t]
    mu = past.mean() if t else 1.0
    f = np.ones(7)
    for k in range(7):
        sel = past[ww == k]
        if len(sel) >= 2 and mu > 0:
            f[k] = max(sel.mean() / mu, 0.05)
    return f


def baseline_forecaster(kind: str, d: np.ndarray, wday: np.ndarray, L: int):
    T = len(d)
    W = int(np.ceil(np.sqrt(T)))
    state = {"f": weekday_factors(d.astype(float), wday, BURN), "level": d[:BURN].mean() / 1.0, "last_t": -1, "base": None}

    def fc(t, obs, flag):
        if t % REFIT == BURN % REFIT and t != state["last_t"]:
            state["f"] = weekday_factors(obs, wday, t)
        f = state["f"]
        if kind == "es":
            if t - 1 >= BURN and t - 1 != state["last_t"]:
                y = obs[t - 1] / f[wday[t - 1]]
                if flag[t - 1]:
                    y = max(y, state["level"])
                state["level"] += 0.1 * (y - state["level"])
            state["last_t"] = t - 1
            return [pois_pmf(state["level"] * f[wday[t + k]]) if t + k < T else pois_pmf(state["level"]) for k in range(L + 1)]
        lo = 0 if kind == "saa" else max(0, t - W)
        y = obs[lo:t] / f[wday[lo:t]]
        base = km_pmf(np.round(y).astype(int), flag[lo:t])
        out = []
        for k in range(L + 1):
            fk = f[wday[min(t + k, T - 1)]]
            vals = np.arange(KMAX) * fk
            pmf = np.zeros(KMAX)
            np.add.at(pmf, np.minimum(np.round(vals).astype(int), KMAX - 1), base)
            out.append(pmf)
        return out
    return fc


def baselines_one(args) -> dict:
    d, wday, sid = args
    res = {}
    for L in LEADS:
        for p in PENALTIES:
            for kind in ("mw", "saa", "es"):
                r = run_policy(d, wday, L, p, baseline_forecaster(kind, d, wday, L))
                res[(kind, L, p)] = r
            res[("base_stock", L, p)], res[("capped_base_stock", L, p)] = static_heuristics(d, wday, L, p)
    return {"id": sid, "res": res}


def static_heuristics(d: np.ndarray, wday: np.ndarray, L: int, p: float):
    """Base-stock and capped base-stock optimised on the burn-in year's empirical demand (vectorised over the grid),
    then simulated on the evaluation period with censored observation (they do not learn)."""
    rng = np.random.default_rng(0)
    sample = rng.choice(d[:BURN], 4000)
    mu = d[:BURN].mean()
    Smax = int(np.ceil(np.quantile(d[:BURN], 0.995) * (L + 1))) + 3
    Ss = np.arange(0, Smax + 1)
    rs = np.unique(np.round(np.linspace(max(1, mu * 0.5), max(2, np.quantile(d[:BURN], 0.995) * 1.5), 12)))

    def sim(S_arr, r_arr, dem):
        n = len(S_arr)
        onhand = np.zeros(n); pipe = np.zeros((n, L)); cost = np.zeros(n)
        for t in range(len(dem)):
            onhand += pipe[:, 0]; pipe = np.roll(pipe, -1, 1); pipe[:, -1] = 0
            ip = onhand + pipe.sum(1)
            q = np.minimum(np.maximum(S_arr - ip, 0), r_arr)
            pipe[:, -1] = q
            s = np.minimum(onhand, dem[t]); lostv = dem[t] - s; onhand -= s
            cost += H * onhand + p * lostv
        return cost
    c_bs = sim(Ss.astype(float), np.full(len(Ss), np.inf), sample)
    S_best = Ss[int(np.argmin(c_bs))]
    SS, RR = np.meshgrid(Ss, rs, indexing="ij")
    c_cbs = sim(SS.ravel().astype(float), RR.ravel().astype(float), sample)
    j = int(np.argmin(c_cbs)); S_c, r_c = SS.ravel()[j], RR.ravel()[j]
    out = []
    for S_, r_ in ((S_best, np.inf), (S_c, r_c)):
        dem = d[BURN:]
        onhand = float(np.round(mu * (L + 1))); pipe = [float(np.round(mu))] * L
        cost = lost = 0.0; zero = 0
        for t in range(len(dem)):
            onhand += pipe.pop(0)
            q = min(max(S_ - onhand - sum(pipe), 0.0), r_)
            pipe.append(q)
            s = min(onhand, dem[t]); lost += dem[t] - s; zero += onhand == 0; onhand -= s
            cost += H * onhand + p * (dem[t] - s)
        out.append({"cost": float(cost / max(mu, 1e-6)), "zero_days": zero / len(dem), "fill": float(1 - lost / max(dem.sum(), 1))})
    return out


# ----------------------------------------------------------------------------------------------- ours (batched refits)
def run_ours(series: list[dict], L: int, p: float) -> list[dict]:
    import r4_inventory_calibration as C
    S = len(series)
    cr = p / (p + H)
    st = []
    for s in series:
        d = s["d"].astype(float)
        mu = d[:BURN].mean()
        st.append({"d": d, "w": s["wday"], "obs": d.copy(), "flag": np.zeros(len(d), bool), "onhand": float(np.round(mu * (L + 1))),
                   "pipe": [float(np.round(mu))] * L, "cost": 0.0, "lost": 0.0, "zero": 0, "mu": mu})
    Ln = np.array([len(s["d"]) for s in series])
    for t0 in range(BURN, Ln.max(), REFIT):
        live = [i for i in range(S) if Ln[i] > t0]
        if not live:
            break
        # weekday profile and HMM on the observed past (censored days masked out of the fit by imputing their state's
        # mean is avoided: we fit on all days but treat censored sales as missing via a large-variance surrogate)
        Dm = np.stack([np.where(st[i]["flag"][:t0], np.nan, st[i]["obs"][:t0]) for i in live])
        prof = np.ones((len(live), 7))
        for j, i in enumerate(live):
            ww = st[i]["w"][:t0]; x = Dm[j]
            for k in range(7):
                sel = (ww == k) & np.isfinite(x)
                if sel.sum() >= 2:
                    prof[j, k] = max(np.nanmean(x[sel]), 1e-3)
            prof[j] /= prof[j].mean()
        Dfit = np.where(np.isfinite(Dm), Dm, 0).astype(int)
        hmm = fit_hmm_masked(Dfit, np.isfinite(Dm), prof, np.stack([st[i]["w"][:t0] for i in live]))
        for j, i in enumerate(live):
            z = st[i]
            lam, A = hmm["lam"][j], hmm["A"][j]
            # filtered belief through t0 - 1 (censored likelihood on stockout days)
            b = hmm["pi"][j].copy()
            for t in range(t0):
                if t:
                    b = b @ A
                mu_t = lam * prof[j, z["w"][t]]
                if z["flag"][t]:
                    like = poisson_sf_ge(int(z["obs"][t]), mu_t)
                else:
                    like = np.exp(z["obs"][t] * np.log(mu_t) - mu_t - gammaln(z["obs"][t] + 1))
                b = b * np.maximum(like, 1e-300); b /= b.sum()
            for t in range(t0, min(t0 + REFIT, Ln[i])):
                z["onhand"] += z["pipe"].pop(0)
                pmfs = []
                bk = b.copy()
                for k in range(L + 1):
                    bk = bk @ A
                    w_ = z["w"][min(t + k, Ln[i] - 1)]
                    pmfs.append(sum(bk[r] * pois_pmf(lam[r] * prof[j, w_]) for r in range(len(lam))))
                q = myopic_order(z["onhand"], z["pipe"], pmfs, cr)
                z["pipe"].append(float(q))
                dem = z["d"][t]
                s_ = min(z["onhand"], dem)
                z["obs"][t], z["flag"][t] = s_, dem > s_
                z["lost"] += dem - s_; z["zero"] += z["onhand"] == 0
                z["onhand"] -= s_
                z["cost"] += H * z["onhand"] + p * (dem - s_)
                # belief update with the day's observation
                b = b @ A
                mu_t = lam * prof[j, z["w"][t]]
                like = poisson_sf_ge(int(s_), mu_t) if z["flag"][t] else np.exp(s_ * np.log(mu_t) - mu_t - gammaln(s_ + 1))
                b = b * np.maximum(like, 1e-300); b /= b.sum()
    return [{"cost": z["cost"] / max(z["mu"], 1e-6), "zero_days": z["zero"] / max(1, len(z["d"]) - BURN),
             "fill": float(1 - z["lost"] / max(z["d"][BURN:].sum(), 1))} for z in st]


def poisson_sf_ge(k: int, mu: np.ndarray) -> np.ndarray:
    from scipy.stats import poisson
    return poisson.sf(k - 1, mu)


def fit_hmm_masked(D: np.ndarray, M: np.ndarray, prof: np.ndarray, W: np.ndarray, R: int = 3, starts: int = 3,
                   iters: int = 100, seed: int = 0) -> dict:
    """Batched EM for a Poisson HMM with weekday profile; masked (censored) days carry no emission."""
    S, T = D.shape
    rng = np.random.default_rng(seed)
    B = S * starts
    Dk = np.repeat(D, starts, 0).astype(float); Mk = np.repeat(M, starts, 0)
    sw = np.repeat(np.take_along_axis(prof, W, 1), starts, 0)
    base = (Dk * Mk).sum(1, keepdims=True) / np.maximum((sw * Mk).sum(1, keepdims=True), 1e-9)
    lam = base * np.sort(rng.uniform(0.4, 1.8, (B, R)), 1) + 1e-3
    A = np.full((B, R, R), 0.05 / (R - 1)) + np.eye(R)[None] * (0.95 - 0.05 / (R - 1))
    pi = np.full((B, R), 1.0 / R)
    prev = np.full(B, -np.inf)
    lg = gammaln(Dk + 1)
    for it in range(iters):
        mu = lam[:, None, :] * sw[:, :, None]
        le = Dk[:, :, None] * np.log(mu) - mu - lg[:, :, None]
        le = np.where(Mk[:, :, None], le, 0.0)
        m = le.max(2, keepdims=True); e = np.exp(le - m)
        alpha = np.empty((B, T, R)); c = np.empty((B, T))
        a = pi * e[:, 0]
        for t in range(T):
            if t:
                a = np.einsum("br,brs->bs", alpha[:, t - 1], A) * e[:, t]
            c[:, t] = a.sum(1); alpha[:, t] = a / c[:, t:t + 1]
        beta = np.ones((B, T, R))
        for t in range(T - 2, -1, -1):
            beta[:, t] = np.einsum("brs,bs->br", A, e[:, t + 1] * beta[:, t + 1]) / c[:, t + 1:t + 2]
        gam = alpha * beta; gam /= gam.sum(2, keepdims=True)
        xi = alpha[:, :-1, :, None] * A[:, None] * (e[:, 1:] * beta[:, 1:])[:, :, None, :] / c[:, 1:, None, None]
        ll = (np.log(c) + m[..., 0]).sum(1)
        pi = gam[:, 0]
        A = xi.sum(1) + 1e-6; A /= A.sum(2, keepdims=True)
        gm = gam * Mk[:, :, None]
        lam = np.maximum((gm * Dk[:, :, None]).sum(1) / np.maximum((gm * sw[:, :, None]).sum(1), 1e-9), 1e-3)
        if np.all(ll - prev < 1e-7 * np.abs(ll)):
            break
        prev = ll
    best = ll.reshape(S, starts).argmax(1) + np.arange(S) * starts
    lam, A, pi = lam[best], A[best], pi[best]
    o = np.argsort(lam, 1)
    return {"lam": np.take_along_axis(lam, o, 1), "A": np.stack([A[s][np.ix_(o[s], o[s])] for s in range(S)]),
            "pi": np.take_along_axis(pi, o, 1)}


# ----------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    import r5_newsvendor_benchmark as R5
    series = [s for s in R5.load("m5") if len(s["d"]) >= BURN + 365]
    if args.smoke:
        series = series[:4]
        global LEADS, PENALTIES
        LEADS, PENALTIES = (2,), (9,)
    print(f"{len(series)} series", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        base = list(pool.map(baselines_one, [(s["d"].astype(float), s["wday"], s["id"]) for s in series], chunksize=2))
    print(f"[{time.time() - t0:6.0f}s] baselines done", flush=True)
    rows = []
    for b, s in zip(base, series):
        for (m, L, p), r in b["res"].items():
            rows.append({"id": s["id"], "group": s.get("group", ""), "method": m, "L": L, "p": p, **r})
    for L in LEADS:
        for p in PENALTIES:
            ours = run_ours(series, L, p)
            for o, s in zip(ours, series):
                rows.append({"id": s["id"], "group": s.get("group", ""), "method": "ours", "L": L, "p": p, **o})
            print(f"[{time.time() - t0:6.0f}s] ours L={L} p={p} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("runs_smoke.csv" if args.smoke else "runs.csv"), index=False)
    if args.smoke:
        print(df.pivot_table(index="method", values=["cost", "zero_days", "fill"], aggfunc="mean").to_string())
        return
    grade(df)


def grade(df: pd.DataFrame) -> None:
    rng = np.random.default_rng(20261106)
    ids = df.id.unique(); n = len(ids)
    idx = rng.integers(0, n, (2000, n))
    piv = df.pivot_table(index=["L", "p", "id"], columns="method", values="cost")
    rows = []
    for (L, p), g in piv.groupby(level=[0, 1]):
        g = g.droplevel([0, 1]).loc[ids]
        best = min(("mw", "saa", "es"), key=lambda m: g[m].sum())
        for base in (best, "mw", "es", "base_stock", "capped_base_stock"):
            o, b = g["ours"].values, g[base].values
            bs = 1 - o[idx].sum(1) / b[idx].sum(1)
            rows.append({"L": L, "p": p, "baseline": base, "best_forecaster": base == best, "cost_reduction": 1 - o.sum() / b.sum(),
                         "lo": float(np.quantile(bs, 0.025)), "hi": float(np.quantile(bs, 0.975)), "series_better": int((o < b).sum()), "n": n})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    f = lambda v: f"{v:+.1%}"
    lines = ["# R6: lost-sales inventory with lead times on 600 M5 series (censored lost sales, Zipkin's myopic rule)", "",
             "| L | p | Baseline | Cost reduction of ours | 95% interval | Series better |", "|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        tag = " (best forecaster)" if r.best_forecaster else ""
        lines.append(f"| {r.L} | {r.p} | {r.baseline}{tag} | {f(r.cost_reduction)} | [{f(r.lo)}, {f(r.hi)}] | {r.series_better}/{r.n} |")
    tab = df.groupby(["method"])[["cost", "fill", "zero_days"]].mean()
    lines += ["", "Means over series and settings:", "", "```", tab.round(3).to_string(), "```"]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
