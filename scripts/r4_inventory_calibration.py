#!/usr/bin/env python
"""R4 calibration: inventory with hidden demand regimes and censored demand, on public M5 (Walmart) daily sales.

A perishable daily newsvendor (overage h = 1, underage p = 4, critical ratio 0.8) chooses each day's stock with
information up to the previous day, then observes only its sales min(D, q) and whether it stocked out. Real daily
sales of 200 item-store series are the demand (trace-driven simulation). Train 2011-01-29 .. 2013-12-31 (regime models
fitted on the last two training years), validation 2014; the test period (from 2015) is not read.

Policies: blind (weekday quantile), es / es_cens (exponential smoothing, without / with stockout unconstraining),
and, with a censored Bayes filter over a 3-state Poisson HMM with a weekday profile: avg, map, stakes (one-step
Bayes = SIW's regret-form stakes action), siw (stakes minus kappa * cbar * the exact mutual information between the
regime and the censored observation), full_info (stakes with uncensored demand observed).
Protocol: docs/decision_log.md (2026-11-06, R4 calibration plan).

Usage:  python scripts/r4_inventory_calibration.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.special import gammaln

M5 = ROOT / "data_public" / "m5"
OUT = ROOT / "results" / "r4_calibration"
TRAIN_END, VAL_END = "2013-12-31", "2014-12-31"
N_SERIES, SEED, R, N_INIT = 200, 0, 3, 10
H_COST, P_COST = 1.0, 4.0
CR = P_COST / (P_COST + H_COST)
ALPHAS = [0.05, 0.1, 0.2, 0.3]
KAPPAS = [0.25, 0.5, 1.0, 2.0, 4.0]
N_BOOT, BOOT_SEED = 2000, 20261106


# ----------------------------------------------------------------------------------------------- data
def load(group: str = "mid") -> dict:
    cal = pd.read_csv(M5 / "calendar.csv", usecols=["date", "wday"], parse_dates=["date"])
    n_tr = int((cal.date <= TRAIN_END).sum())
    n_va = int((cal.date <= VAL_END).sum()) - n_tr
    cols = [f"d_{i}" for i in range(1, n_tr + n_va + 1)]          # nothing after the validation year is read
    s = pd.read_csv(M5 / "sales_train_evaluation.csv", usecols=["item_id", "store_id"] + cols)
    X = s[cols].values.astype(np.int64)
    last = X[:, n_tr - 730:n_tr]
    m = last.mean(1)

    def maxrun(row):
        best = cur = 0
        for v in row:
            cur = cur + 1 if v == 0 else 0
            best = max(best, cur)
        return best
    lo, hi = {"mid": (3, 30), "low": (0.5, 3)}[group]
    ok = np.where((m >= lo) & (m < hi))[0]
    ok = ok[[maxrun(last[i]) <= 14 for i in ok]]
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(ok, N_SERIES, replace=False))
    wday = cal.wday.values[:n_tr + n_va] - 1                      # 0..6
    return {"D": X[pick], "ids": (s.item_id.values[pick] + "_" + s.store_id.values[pick]), "wday": wday,
            "n_tr": n_tr, "n_va": n_va, "n_eligible": len(ok)}


# ----------------------------------------------------------------------------------------------- Poisson HMM
def log_pois(k, mu):
    return k * np.log(mu) - mu - gammaln(k + 1)


def fit_hmm(D: np.ndarray, prof: np.ndarray, wday: np.ndarray) -> dict:
    """3-state Poisson HMM with a fixed weekday profile, fitted by EM for every series at once (best of N_INIT)."""
    S, T = D.shape
    rng = np.random.default_rng(SEED)
    B = S * N_INIT
    Dk = np.repeat(D, N_INIT, 0).astype(float)
    sw = np.repeat(prof, N_INIT, 0)[:, wday]                     # (B, T)
    base = Dk.mean(1, keepdims=True) / sw.mean(1, keepdims=True)
    lam = base * np.sort(rng.uniform(0.4, 1.8, (B, R)), 1)
    A = np.full((B, R, R), 0.05 / (R - 1)) + np.eye(R)[None] * (0.95 - 0.05 / (R - 1))
    pi = np.full((B, R), 1.0 / R)
    prev = np.full(B, -np.inf)
    for it in range(300):
        le = log_pois(Dk[:, :, None], lam[:, None, :] * sw[:, :, None])           # (B, T, R)
        m = le.max(2, keepdims=True)
        e = np.exp(le - m)
        alpha = np.empty((B, T, R))
        c = np.empty((B, T))
        a = pi * e[:, 0]
        for t in range(T):
            if t:
                a = np.einsum("br,brs->bs", alpha[:, t - 1], A) * e[:, t]
            c[:, t] = a.sum(1)
            alpha[:, t] = a / c[:, t:t + 1]
        beta = np.ones((B, T, R))
        for t in range(T - 2, -1, -1):
            beta[:, t] = np.einsum("brs,bs->br", A, e[:, t + 1] * beta[:, t + 1]) / c[:, t + 1:t + 2]
        gam = alpha * beta
        gam /= gam.sum(2, keepdims=True)
        xi = alpha[:, :-1, :, None] * A[:, None] * (e[:, 1:] * beta[:, 1:])[:, :, None, :] / c[:, 1:, None, None]
        ll = (np.log(c) + m[..., 0]).sum(1)
        pi = gam[:, 0]
        A = xi.sum(1) / xi.sum((1, 3))[..., None]
        lam = np.maximum((gam * Dk[:, :, None]).sum(1) / (gam * sw[:, :, None]).sum(1), 1e-3)
        if np.all(ll - prev < 1e-7 * np.abs(ll)):
            break
        prev = ll
    best = ll.reshape(S, N_INIT).argmax(1) + np.arange(S) * N_INIT
    lam, A, pi = lam[best], A[best], pi[best]
    order = np.argsort(lam, 1)
    lam = np.take_along_axis(lam, order, 1)
    A = np.stack([A[s][np.ix_(order[s], order[s])] for s in range(S)])
    pi = np.take_along_axis(pi, order, 1)
    return {"lam": lam, "A": A, "pi": pi, "loglik": ll[best], "iterations": it + 1}


# ----------------------------------------------------------------------------------------------- newsvendor pieces
def grids(mu: np.ndarray, qmax: int):
    """For Poisson means mu (..., R): pmf over 0..qmax, P(D >= q), expected cost of every stock q in 0..qmax."""
    k = np.arange(qmax + 1)
    lp = log_pois(k, mu[..., None])
    pmf = np.exp(lp)
    cdf = np.cumsum(pmf, -1)
    sf_q = 1.0 - np.concatenate([np.zeros(mu.shape + (1,)), cdf[..., :-1]], -1)    # P(D >= q)
    # E[(q - D)^+] = sum_{j<q} (q - j) pmf(j)
    cum_p = np.concatenate([np.zeros(mu.shape + (1,)), cdf[..., :-1]], -1)
    cum_jp = np.concatenate([np.zeros(mu.shape + (1,)), np.cumsum(k * pmf, -1)[..., :-1]], -1)
    over = k * cum_p - cum_jp
    under = mu[..., None] - k + over
    return pmf, np.clip(sf_q, 0.0, 1.0), H_COST * over + P_COST * under


def info_censored(b: np.ndarray, pmf: np.ndarray, sf: np.ndarray) -> np.ndarray:
    """Mutual information between the regime (belief b, (S, R)) and the censored observation, for every stock q.

    For stock q the observation is the sales count k < q, or a stockout with mass P(D >= q); both entropies are prefix
    sums over k plus the stockout term, so every q is evaluated at once."""
    xlogx = lambda x: x * np.log(np.clip(x, 1e-300, None))
    zero = np.zeros(pmf.shape[:-1] + (1,))
    h_reg = np.concatenate([zero, np.cumsum(-xlogx(pmf), -1)[..., :-1]], -1) - xlogx(sf)       # (S, R, Q)
    mix = np.einsum("sr,srk->sk", b, pmf)
    msf = np.einsum("sr,srk->sk", b, sf)
    h_mix = np.concatenate([np.zeros((mix.shape[0], 1)), np.cumsum(-xlogx(mix), -1)[:, :-1]], -1) - xlogx(msf)
    return np.maximum(h_mix - np.einsum("sr,srq->sq", b, h_reg), 0.0)


def quantile_pois(mu: np.ndarray, qmax: int) -> np.ndarray:
    k = np.arange(qmax + 1)
    cdf = np.cumsum(np.exp(log_pois(k, mu[..., None])), -1)
    return np.minimum((cdf < CR).sum(-1), qmax)


# ----------------------------------------------------------------------------------------------- simulation
def simulate(policy: str, D: np.ndarray, wday: np.ndarray, hmm: dict, prof: np.ndarray, b0: np.ndarray,
             es_init: np.ndarray, alpha: np.ndarray, kappa: float = 0.0, blind_q: np.ndarray | None = None) -> dict:
    S, T = D.shape
    lam, A = hmm["lam"], hmm["A"]
    qmax = int(np.ceil((lam[:, -1] * prof.max(1)).max() * 3 + 15))
    b = b0.copy()
    level = es_init.copy()
    cost = np.zeros((S, T))
    qs = np.zeros((S, T), int)
    stock_out = np.zeros((S, T), bool)
    for t in range(T):
        w = wday[t]
        sw = prof[:, w]
        if policy == "blind":
            q = blind_q[:, w]
        elif policy in ("es", "es_cens"):
            q = quantile_pois(level * sw, qmax)
        else:
            bp = np.einsum("sr,srk->sk", b, A)                                     # predicted belief
            mu = lam * sw[:, None]
            pmf, sf, ec = grids(mu, qmax)
            exp_cost = np.einsum("sr,srq->sq", bp, ec)
            if policy == "avg":
                q = np.rint((bp * quantile_pois(mu, qmax)).sum(1)).astype(int)
            elif policy == "map":
                q = quantile_pois(mu, qmax)[np.arange(S), bp.argmax(1)]
            elif policy in ("stakes", "full_info"):
                q = exp_cost.argmin(1)
            elif policy == "siw":
                I = info_censored(bp, pmf, sf)
                cbar = exp_cost.min(1, keepdims=True)
                q = (exp_cost - kappa * cbar * I).argmin(1)
            else:
                raise ValueError(policy)
        d = D[:, t]
        sales = np.minimum(d, q)
        so = d >= q
        cost[:, t] = H_COST * np.maximum(q - d, 0) + P_COST * np.maximum(d - q, 0)
        qs[:, t], stock_out[:, t] = q, so
        if policy in ("avg", "map", "stakes", "siw", "full_info"):
            mu = lam * sw[:, None]
            if policy == "full_info":
                like = np.exp(log_pois(d[:, None], mu))
            else:
                k = np.arange(qmax + 1)
                lp = log_pois(k, mu[..., None])
                pmf = np.exp(lp)
                cdf_below = np.concatenate([np.zeros((S, R, 1)), np.cumsum(pmf, -1)[..., :-1]], -1)
                like = np.where(so[:, None], 1.0 - cdf_below[np.arange(S), :, np.minimum(q, qmax)],
                                pmf[np.arange(S), :, np.minimum(sales, qmax)])
            bp = np.einsum("sr,srk->sk", b, A)
            post = bp * np.maximum(like, 1e-300)
            b = post / post.sum(1, keepdims=True)
        elif policy in ("es", "es_cens"):
            obs = sales.astype(float)
            if policy == "es_cens":
                obs = np.where(so, np.maximum(obs, level * sw), obs)
            level = level + alpha * (obs / sw - level)
    return {"cost": cost, "q": qs, "stockout": stock_out}


def es_alpha(D: np.ndarray, wday: np.ndarray, prof: np.ndarray, init: np.ndarray) -> np.ndarray:
    """Per-series smoothing constant chosen on uncensored training sales (sales used as demand)."""
    S, T = D.shape
    qmax = int(D.max() * 2 + 20)
    best_cost, best = np.full(S, np.inf), np.zeros(S)
    for a in ALPHAS:
        level, c = init.copy(), np.zeros(S)
        for t in range(T):
            sw = prof[:, wday[t]]
            q = quantile_pois(level * sw, qmax)
            d = D[:, t]
            c += H_COST * np.maximum(q - d, 0) + P_COST * np.maximum(d - q, 0)
            level = level + a * (d / sw - level)
        better = c < best_cost
        best_cost[better], best[better] = c[better], a
    return best


# ----------------------------------------------------------------------------------------------- main
def set_costs(p_cost: float) -> None:
    global P_COST, CR
    P_COST = float(p_cost)
    CR = P_COST / (P_COST + H_COST)


def r4b() -> None:
    """R4b: information-term dose-response over volume group x critical ratio (decision log 2026-11-06)."""
    out = ROOT / "results" / "r4b"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kappas = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    rng = np.random.default_rng(BOOT_SEED)
    rows, trap_rows = [], []
    for group in ("low", "mid"):
        data = load(group)
        D, wday, n_tr, n_va = data["D"], data["wday"], data["n_tr"], data["n_va"]
        fit_sl, sim_sl, val_sl = slice(n_tr - 730, n_tr), slice(n_tr - 365, n_tr), slice(n_tr, n_tr + n_va)
        Dtr = D[:, fit_sl]
        prof = np.stack([np.array([Dtr[s][wday[fit_sl] == w].mean() for w in range(7)]) for s in range(len(D))])
        prof = np.maximum(prof, 1e-3)
        prof = prof / prof.mean(1, keepdims=True)
        hmm = fit_hmm(Dtr, prof, wday[fit_sl])
        print(f"[{time.time() - t0:5.0f}s] {group}: {data['n_eligible']} eligible; median lambda "
              f"{np.round(np.median(hmm['lam'], 0), 2)}; median stay {np.round(np.median(np.diagonal(hmm['A'], axis1=1, axis2=2), 0), 3)}", flush=True)

        def belief_at(day_end):
            b = hmm["pi"].copy()
            for t in range(n_tr - 730, day_end):
                if t > n_tr - 730:
                    b = np.einsum("sr,srk->sk", b, hmm["A"])
                b = b * np.exp(log_pois(D[:, t, None], hmm["lam"] * prof[:, wday[t], None]))
                b /= b.sum(1, keepdims=True)
            return b

        def es_level(day_end):
            return np.maximum((D[:, day_end - 28:day_end] / prof[:, wday[day_end - 28:day_end]]).mean(1), 1e-3)

        b_sel, lvl_sel, b_val, lvl_val = belief_at(sim_sl.start), es_level(sim_sl.start), belief_at(n_tr), es_level(n_tr)
        for p_cost in (1.0, 1.857, 4.0):
            set_costs(p_cost)
            alpha = es_alpha(D[:, n_tr - 730:n_tr - 365], wday[n_tr - 730:n_tr - 365], prof, es_level(n_tr - 730 + 28))
            sel = {k: simulate("siw" if k > 0 else "stakes", D[:, sim_sl], wday[sim_sl], hmm, prof, b_sel, lvl_sel, alpha,
                               kappa=k)["cost"].sum() for k in kappas}
            kappa = min(kappas, key=lambda k: (sel[k], k))
            blind_q = np.stack([np.array([np.quantile(Dtr[s][wday[fit_sl] == w], CR, method="inverted_cdf") for w in range(7)])
                                for s in range(len(D))]).astype(int)
            res = {}
            for pol in ("blind", "es_cens", "avg", "map", "stakes", "siw"):
                res[pol] = simulate(pol if not (pol == "siw" and kappa == 0) else "stakes", D[:, val_sl], wday[val_sl], hmm,
                                    prof, b_val, lvl_val, alpha, kappa=kappa, blind_q=blind_q)
            cost = {k: v["cost"].sum(1) for k, v in res.items()}
            bi = rng.integers(0, len(D), (N_BOOT, len(D)))
            for cand, base in (("siw", "stakes"), ("stakes", "avg"), ("stakes", "map"), ("siw", "es_cens"), ("siw", "blind")):
                c, bb = cost[cand], cost[base]
                bs = 1 - c[bi].sum(1) / bb[bi].sum(1)
                rows.append({"group": group, "critical_ratio": round(CR, 3), "kappa": kappa, "candidate": cand, "baseline": base,
                             "cost_reduction": 1 - c.sum() / bb.sum(), "lo": np.quantile(bs, 0.025), "hi": np.quantile(bs, 0.975),
                             "series_better": int((c < bb).sum())})
            for pol, r in res.items():
                trap_rows.append({"group": group, "critical_ratio": round(CR, 3), "policy": pol, "cost": r["cost"].sum(),
                                  "zero_stock_days": float((r["q"] == 0).mean()), "stockout_rate": float(r["stockout"].mean()),
                                  "mean_stock": float(r["q"].mean())})
            print(f"[{time.time() - t0:5.0f}s] {group} CR {CR:.2f}: kappa {kappa}; siw vs stakes "
                  f"{rows[-5]['cost_reduction']:+.2%} [{rows[-5]['lo']:+.2%}, {rows[-5]['hi']:+.2%}]", flush=True)
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "comparisons.csv", index=False)
    pd.DataFrame(trap_rows).to_csv(out / "policies.csv", index=False)
    g = lambda grp, cr: comp[(comp.group == grp) & (comp.critical_ratio == cr) & (comp.candidate == "siw") & (comp.baseline == "stakes")].iloc[0]
    q1 = g("low", 0.5)
    checks = [("Q1_info_gain_low_volume_cr050", bool(q1.cost_reduction > 0 and q1.lo > 0),
               f"{q1.cost_reduction:+.2%} [{q1.lo:+.2%}, {q1.hi:+.2%}], kappa {q1.kappa}"),
              ("Q2_low_gain_cr050_ge_cr080", bool(g("low", 0.5).cost_reduction >= g("low", 0.8).cost_reduction),
               f"{g('low', 0.5).cost_reduction:+.2%} vs {g('low', 0.8).cost_reduction:+.2%}"),
              ("Q3_low_ge_mid_each_ratio", bool(all(g("low", cr).cost_reduction >= g("mid", cr).cost_reduction for cr in (0.5, 0.65, 0.8))),
               ", ".join(f"CR {cr}: {g('low', cr).cost_reduction:+.2%} vs {g('mid', cr).cost_reduction:+.2%}" for cr in (0.5, 0.65, 0.8)))]
    pd.DataFrame([{"id": i, "pass": p, "detail": d} for i, p, d in checks]).to_csv(out / "predictions_check.csv", index=False)
    f = lambda v: f"{v:+.2%}"
    lines = ["# R4b: does SIW's information term pay on real demand? (M5, validation 2014)", "",
             f"**Pre-registered:** {sum(p for _, p, _ in checks)}/3 checks hold.", "", "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {i} | {'✓' if p else '✗'} | {d} |" for i, p, d in checks]
    lines += ["", "| Group | Critical ratio | kappa | Candidate | Baseline | Cost reduction | 95% interval | Series better |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.group} | {r.critical_ratio} | {r.kappa} | {r.candidate} | {r.baseline} | {f(r.cost_reduction)} | "
                     f"[{f(r.lo)}, {f(r.hi)}] | {r.series_better}/200 |")
    pol = pd.DataFrame(trap_rows)
    lines += ["", "Days with no stock (the trap), by policy:", "", "```",
              pol.pivot_table(index=["group", "critical_ratio"], columns="policy", values="zero_stock_days").round(4).to_string(), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))
    print(f"done in {time.time() - t0:.0f}s")


def main() -> None:
    if "--r4b" in sys.argv:
        r4b()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load()
    D, wday, n_tr, n_va = data["D"], data["wday"], data["n_tr"], data["n_va"]
    fit_sl = slice(n_tr - 730, n_tr)                     # last two training years
    sim_sl = slice(n_tr - 365, n_tr)                     # in-sample selection period (last training year)
    val_sl = slice(n_tr, n_tr + n_va)
    Dtr = D[:, fit_sl]
    prof = np.stack([np.array([Dtr[s][wday[fit_sl] == w].mean() for w in range(7)]) for s in range(len(D))])
    prof = prof / prof.mean(1, keepdims=True)
    hmm = fit_hmm(Dtr, prof, wday[fit_sl])
    print(f"[{time.time() - t0:5.0f}s] HMMs fitted ({data['n_eligible']} eligible series, {len(D)} drawn); "
          f"median lambda by state {np.round(np.median(hmm['lam'], 0), 2)}; median stay "
          f"{np.round(np.median(np.diagonal(hmm['A'], axis1=1, axis2=2), 0), 3)}", flush=True)

    def belief_at(day_end: int) -> np.ndarray:           # filtered belief from uncensored data up to day_end (excl.)
        seg = D[:, n_tr - 730:day_end]
        sw = prof[:, wday[n_tr - 730:day_end]]
        b = hmm["pi"].copy()
        for t in range(seg.shape[1]):
            if t:
                b = np.einsum("sr,srk->sk", b, hmm["A"])
            b = b * np.exp(log_pois(seg[:, t, None], hmm["lam"] * sw[:, t, None]))
            b /= b.sum(1, keepdims=True)
        return b

    def es_level(day_end: int) -> np.ndarray:
        seg = D[:, day_end - 28:day_end]
        return (seg / prof[:, wday[day_end - 28:day_end]]).mean(1)

    alpha = es_alpha(D[:, n_tr - 730:n_tr - 365], wday[n_tr - 730:n_tr - 365], prof, es_level(n_tr - 730 + 28))
    blind_q = np.stack([np.array([np.quantile(Dtr[s][wday[fit_sl] == w], CR, method="inverted_cdf") for w in range(7)])
                        for s in range(len(D))]).astype(int)

    # selection on the last training year (in-sample, censored simulation)
    b_sel, lvl_sel = belief_at(sim_sl.start), es_level(sim_sl.start)
    sel = {}
    for pol in ("es", "es_cens"):
        sel[pol] = simulate(pol, D[:, sim_sl], wday[sim_sl], hmm, prof, b_sel, lvl_sel, alpha)["cost"].sum()
    for k in KAPPAS:
        sel[f"siw_{k}"] = simulate("siw", D[:, sim_sl], wday[sim_sl], hmm, prof, b_sel, lvl_sel, alpha, kappa=k)["cost"].sum()
    es_best = min(("es", "es_cens"), key=lambda p: sel[p])
    kappa = min(KAPPAS, key=lambda k: sel[f"siw_{k}"])
    print(f"[{time.time() - t0:5.0f}s] training-year selection: {es_best} (es {sel['es']:.0f}, es_cens {sel['es_cens']:.0f}); "
          f"kappa {kappa} ({', '.join(f'{k}: {sel[f"siw_{k}"]:.0f}' for k in KAPPAS)})", flush=True)

    # validation
    b_val, lvl_val = belief_at(n_tr), es_level(n_tr)
    res = {}
    for pol in ("blind", "es", "es_cens", "avg", "map", "stakes", "siw", "full_info"):
        res[pol] = simulate(pol, D[:, val_sl], wday[val_sl], hmm, prof, b_val, lvl_val, alpha,
                            kappa=kappa, blind_q=blind_q)
        print(f"[{time.time() - t0:5.0f}s] {pol}: validation cost {res[pol]['cost'].sum():,.0f}", flush=True)
    cost = {p: r["cost"].sum(1) for p, r in res.items()}                       # per series

    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, len(D), (N_BOOT, len(D)))
    vol = Dtr.mean(1)
    terc = np.digitize(vol, np.quantile(vol, [1 / 3, 2 / 3]))

    def comp(cand, base, mask=None):
        m = np.ones(len(D), bool) if mask is None else mask
        c, b = cost[cand][m], cost[base][m]
        est = 1 - c.sum() / b.sum()
        bi = boot_idx[:, :m.sum()] % m.sum()
        bs = 1 - c[bi].sum(1) / b[bi].sum(1)
        return est, *np.quantile(bs, [0.025, 0.975]), int((c < b).sum()), int(m.sum())

    pairs = [("siw", es_best), ("siw", "stakes"), ("stakes", es_best), ("stakes", "avg"), ("stakes", "map"),
             ("siw", "avg"), ("siw", "map"), ("es_cens", "es"), (es_best, "blind"), ("full_info", "siw")]
    rows = []
    for cand, base in pairs:
        for name, mask in (("all", None), ("low volume", terc == 0), ("mid volume", terc == 1), ("high volume", terc == 2)):
            est, lo, hi, nb, n = comp(cand, base, mask)
            rows.append({"candidate": cand, "baseline": base, "subset": name, "cost_reduction": est, "lo": lo, "hi": hi,
                         "series_better": nb, "series": n})
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(OUT / "comparisons.csv", index=False)
    tot = pd.DataFrame({"policy": list(cost), "validation_cost": [c.sum() for c in cost.values()],
                        "stockout_rate": [res[p]["stockout"].mean() for p in cost],
                        "mean_stock": [res[p]["q"].mean() for p in cost],
                        "zero_stock_days": [(res[p]["q"] == 0).mean() for p in cost]})
    tot.to_csv(OUT / "totals.csv", index=False)
    prim = comp_df[(comp_df.candidate == "siw") & (comp_df.baseline == es_best) & (comp_df.subset == "all")].iloc[0]
    material = bool(prim.cost_reduction >= 0.05 and prim.lo > 0)
    stays = np.diagonal(hmm["A"], axis1=1, axis2=2)
    from protorl.utils import run_manifest, save_json
    save_json(run_manifest(experiment="r4_inventory_calibration", n_series=len(D), eligible=data["n_eligible"],
                           costs=dict(h=H_COST, p=P_COST), es_best=es_best, kappa=kappa, selection=sel,
                           alpha_counts={str(a): int((alpha == a).sum()) for a in ALPHAS},
                           median_lambda=np.median(hmm["lam"], 0).tolist(), median_stay=np.median(stays, 0).tolist(),
                           primary=prim.to_dict(), material=material, wall_seconds=time.time() - t0), OUT / "manifest.json")
    f = lambda v: f"{v:+.1%}"
    lines = ["# R4 calibration: inventory with censored demand on M5 sales (200 series; train 2011-13, validation 2014)", "",
             f"**Primary quantity** V_inv (validation cost reduction of SIW over the better adaptive forecaster, {es_best}): "
             f"**{f(prim.cost_reduction)} [{f(prim.lo)}, {f(prim.hi)}]**, {prim.series_better}/{prim.series} series better -> "
             f"**{'material' if material else 'small'}** (rule: material if >= +5% and the interval excludes 0).", "",
             f"Chosen on the last training year: forecaster {es_best}; information weight kappa = {kappa}.", "",
             "| Candidate | Baseline | Subset | Cost reduction | 95% interval | Series better |", "|---|---|---|---|---|---|"]
    for _, r in comp_df.iterrows():
        lines.append(f"| {r.candidate} | {r.baseline} | {r.subset} | {f(r.cost_reduction)} | [{f(r.lo)}, {f(r.hi)}] | "
                     f"{r.series_better}/{r.series} |")
    lines += ["", "| Policy | Validation cost | Stockout rate | Mean stock | Days with no stock (trap) |", "|---|---|---|---|---|"]
    for _, r in tot.iterrows():
        lines.append(f"| {r.policy} | {r.validation_cost:,.0f} | {r.stockout_rate:.1%} | {r.mean_stock:.1f} | {r.zero_stock_days:.2%} |")
    lines += ["", f"Regime models: median lambda by state {np.round(np.median(hmm['lam'], 0), 2).tolist()}, median daily "
              f"stay probability {np.round(np.median(stays, 0), 3).tolist()}."]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4]))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
