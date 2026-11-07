#!/usr/bin/env python
"""R11: does a turbulence regime change the best hedge when the hedger can buy protection? Calibration on the corrected
option panel (v3: SPY, QQQ, IWM, XLF; 20-day episodes; short listed ATM call; CRSP total-return spot hedges, 2 bp).
The hedger may also buy k wings, listed calls on the same expiry with strike about 5% above the initial spot, bought at
the ask on the first day and sold at the bid (or at intrinsic value on expiry) on the last; the spot position is the
net delta of the liability and the wings. In calm markets the wing's premium is wasted; in turbulent ones, gaps make
delta hedging leak and the wing caps the loss: the regime should change the action, not shade it.

Step 1 (--extract): wing quotes per episode from the OptionMetrics files. Licensed data: the per-episode arrays are
written outside the repository (~/deephedging/.deephedging_real_runs/protorl_r11/); only aggregates are committed.
Step 2 (--calibrate): decision value of the regime for the number of wings, by a rule fixed in advance.
Protocol: docs/decision_log.md (R11).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

DATA = ROOT / "deephedging moveable prototypes copy" / "Data"
PANEL = DATA / "CORRECTED_PANEL"
RAW = Path.home() / "deephedging" / ".deephedging_real_runs" / "protorl_r11"
OUT = ROOT / "results" / "r11"
TICKERS = ("SPY", "QQQ", "IWM", "XLF")
WING = 1.05


def extract(ticker: str) -> None:
    """For every v3 episode, the call on the same expiry with the smallest strike >= WING x initial spot that is quoted
    on the episode's first and last dates; daily bid, ask and delta on the 21 episode dates (forward-filled inside)."""
    z = np.load(PANEL / "episodes" / f"{ticker}_contract_episodes_v3.npz", allow_pickle=True)
    dates = pd.to_datetime(z["dates"].ravel(), unit="D").values.reshape(z["dates"].shape)
    expiry = pd.to_datetime(z["expiry_date"], unit="D").values
    adj = z["adjustment_factor"].astype(float)
    s0 = z["spot"][:, 0].astype(float)                       # unadjusted spot at the episode start
    need = set(pd.to_datetime(expiry).strftime("%Y-%m-%d"))
    cols = ["date", "exdate", "cp_flag", "strike_price", "best_bid", "best_offer", "delta"]
    parts = []
    for ch in pd.read_csv(DATA / "NEW DATA" / f"{ticker}_options.csv", usecols=cols, chunksize=2_000_000,
                          dtype={"cp_flag": "category"}):
        ch = ch[(ch.cp_flag == "C") & ch.exdate.isin(need)]
        if len(ch):
            parts.append(ch)
    q = pd.concat(parts)
    q["date"] = pd.to_datetime(q.date); q["exdate"] = pd.to_datetime(q.exdate)
    q["K"] = q.strike_price / 1000.0
    q["spr"] = q.best_offer - q.best_bid                      # duplicates (non-standard contracts on the same terms):
    q = q.sort_values("spr").drop_duplicates(["exdate", "K", "date"])   # keep the tightest quote
    q = q.set_index(["exdate", "K", "date"]).sort_index()
    n = len(s0)
    bid = np.full((n, 21), np.nan); ask = np.full((n, 21), np.nan); dl = np.full((n, 21), np.nan); Kw = np.full(n, np.nan)
    by_exp = {e: g for e, g in q.groupby(level=0)}
    for i in range(n):
        g = by_exp.get(pd.Timestamp(expiry[i]))
        if g is None:
            continue
        g = g.droplevel(0)
        Ks = np.sort(g.index.get_level_values(0).unique().values)
        target = WING * s0[i]                                # spot and strikes share a basis (no adjustments in v3)
        for K in Ks[Ks >= target]:
            gk = g.loc[K]
            d0, d1 = pd.Timestamp(dates[i, 0]), pd.Timestamp(dates[i, -1])
            if d0 in gk.index and d1 in gk.index and gk.loc[d0, "best_offer"] > 0:
                gk = gk.reindex(pd.DatetimeIndex(dates[i])).ffill()
                bid[i], ask[i], dl[i], Kw[i] = gk.best_bid.values, gk.best_offer.values, gk.delta.values, K
                break
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RAW / f"{ticker}_wings.npz", bid=bid, ask=ask, delta=dl, strike=Kw, expiry=z["expiry_date"],
                        adjustment_factor=adj)
    ok = np.isfinite(Kw)
    print(f"{ticker}: {ok.sum()}/{n} episodes with a wing; strike/spot median "
          f"{np.nanmedian(Kw[ok] * adj[ok] / s0[ok]):.3f}; ask/spot median {np.nanmedian(ask[ok, 0] * adj[ok] / s0[ok]):.4f}",
          flush=True)


K_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def wing_data(ticker: str, d: dict) -> dict:
    """Wing quotes in units of the initial spot: cost at the ask on day 0, value at the bid on the last day (intrinsic
    value when the episode ends on the expiry date), and the wing's delta on the 20 decision days."""
    import pandas as pd
    z = np.load(PANEL / "episodes" / f"{ticker}_contract_episodes_v3.npz", allow_pickle=True)
    w = np.load(RAW / f"{ticker}_wings.npz")
    s0 = z["spot"][:, 0].astype(float)
    sT = z["spot"][:, -1].astype(float)
    end = pd.to_datetime(z["dates"][:, -1], unit="D"); exp = pd.to_datetime(z["expiry_date"], unit="D")
    at_exp = np.asarray((exp - end).days <= 0)
    val_T = np.where(at_exp, np.maximum(sT - w["strike"], 0.0), w["bid"][:, -1])
    return {"ok": np.isfinite(w["strike"]) & np.isfinite(val_T) & np.isfinite(w["ask"][:, 0])
                  & np.isfinite(w["delta"][:, :20]).all(1),
            "cost": w["ask"][:, 0] / s0, "value": val_T / s0, "delta": np.nan_to_num(w["delta"][:, :20])}


def net_with_wings(d: dict, W: dict, k: np.ndarray, idx: np.ndarray, B: float) -> np.ndarray:
    """R3's accounting (net_gain) with k wings per episode and the spot position at the net delta."""
    import run_r3_hedging as H
    kk = np.asarray(k, float)[:, None] if np.ndim(k) else float(k)
    h = np.clip(d["delta"][idx] - kk * W["delta"][idx], -B, B)
    k1 = np.asarray(k, float) if np.ndim(k) else np.full(len(idx), float(k))
    return H.net_gain(h, d, idx) + k1 * (W["value"][idx] - W["cost"][idx])


def cvar(x: np.ndarray, a: float = 0.05) -> float:
    q = np.sort(x)
    return float(q[: max(1, int(np.ceil(a * len(q))))].mean())


def calibrate() -> None:
    import run_r3_hedging as H
    rows, per = [], {}
    for t in TICKERS:
        d = H.prepare(t)
        W = wing_data(t, d)
        sp = {k: v[W["ok"][v]] for k, v in d["splits"].items()}
        b0, c0 = d["belief"][:, 0], d["c"][:, 0]
        tr = sp["train"]
        score = lambda k, idx: cvar(net_with_wings(d, W, k, idx, H.BOUND))
        k_blind = max(K_GRID, key=lambda k: score(k, tr))
        k_calm = max(K_GRID, key=lambda k: score(k, tr[b0[tr] < 0.5]))
        k_turb = max(K_GRID, key=lambda k: score(k, tr[b0[tr] >= 0.5]))
        pol = {"delta only": np.zeros(len(b0)), "blind": np.full(len(b0), k_blind),
               "regime (MAP at start)": np.where(b0 >= 0.5, k_turb, k_calm),
               "regime (stakes blend)": (1 - c0) * k_calm + c0 * k_turb}
        per[t] = {"d": d, "W": W, "sp": sp, "pol": pol}
        rows.append({"ticker": t, "k_blind": k_blind, "k_calm": k_calm, "k_turb": k_turb,
                     "n_train": len(tr), "n_turbulent_train": int((b0[tr] >= 0.5).sum()),
                     "wing_cost_bp": 1e4 * float(np.median(W["cost"][W["ok"]]))})
    # pooled decision value on the validation and analysis windows (2016-2021): mean over tickers of the CVaR5 gap in
    # basis points of the initial spot, moving-block bootstrap over each ticker's episodes in time order (block 20)
    rng = np.random.default_rng(20261107)
    res = []
    for cand in ("regime (stakes blend)", "regime (MAP at start)"):
        gaps, boots = [], []
        for t in TICKERS:
            P = per[t]
            idx = np.concatenate([P["sp"]["val"], P["sp"]["analysis"]])
            a = net_with_wings(P["d"], P["W"], P["pol"][cand][idx], idx, H.BOUND)
            b = net_with_wings(P["d"], P["W"], P["pol"]["blind"][idx], idx, H.BOUND)
            gaps.append(1e4 * (cvar(a) - cvar(b)))
            n, L = len(idx), 20
            starts = rng.integers(0, max(1, n - L), (2000, int(np.ceil(n / L))))
            sel = (starts[:, :, None] + np.arange(L)).reshape(2000, -1)[:, :n]
            boots.append(np.array([1e4 * (cvar(a[s]) - cvar(b[s])) for s in sel]))
        pooled = np.mean(boots, 0)
        res.append({"candidate": cand, "V_bp": float(np.mean(gaps)), "lo": float(np.quantile(pooled, 0.025)),
                    "hi": float(np.quantile(pooled, 0.975)), "per_ticker_bp": [round(g, 1) for g in gaps]})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "chosen_k.csv", index=False)
    pd.DataFrame(res).to_csv(OUT / "decision_value.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(res).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", nargs="*", default=None)
    ap.add_argument("--calibrate", action="store_true")
    args = ap.parse_args()
    if args.extract is not None:
        for t in (args.extract or TICKERS):
            extract(t)
    if args.calibrate:
        calibrate()


if __name__ == "__main__":
    main()
