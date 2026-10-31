#!/usr/bin/env python
"""R2 calibration: does a hidden price regime, inferred from past prices, raise the out-of-sample profit of a
price-taking battery beyond a strong regime-blind policy that also uses the latest price?

Data: AEMO's public price-and-demand files for South Australia (SA1), half-hourly (5-minute prices averaged within
each half-hour from October 2021). Train FY2020-FY2023 (2019-07-01 .. 2023-06-30), validation FY2024; the test
period (from 2024-07-01) is not read.
Battery: 1 MW / 2 MWh, round-trip efficiency 85%, $10 per MWh discharged, state of charge carried across days.
The power for half-hour t is committed with prices up to t-1 and paid at the realised price p_t.

Policies (all but pf re-solve a 24-hour linear program every half-hour and apply the first step):
  pf          perfect foresight over the whole period (upper bound)
  profile     forecast = training mean price by half-hour of day
  ar          y = asinh(p/50) - m(half-hour); AR(1) on y; E[p] with a lognormal-type variance correction
  regime      3-state Gaussian HMM on y; E[p_{t+h}] = sum_i (b_{t-1} T^{h+1})_i 50 sinh(m + mu_i) exp(var_i / 2)
  regime_map  the most likely regime's forecast, propagated through T (exploratory)
Protocol: docs/decision_log.md (2026-10-30, R2 calibration plan).

Usage:  python scripts/r2_battery_calibration.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from protorl.filters.hmm import GaussianHMM
from protorl.utils import run_manifest, save_json

REGION = "SA1"
TRAIN = ("2019-07-01", "2023-07-01")          # half-hours ending in (start, end]
VAL = ("2023-07-01", "2024-07-01")
SCALE = 50.0
P_MW, E_MWH, ETA_RT, COST = 1.0, 2.0, 0.85, 10.0
ETA = np.sqrt(ETA_RT)
DT, H = 0.5, 48
R, N_INIT, SEED = 3, 10, 0
BLOCK_DAYS, N_BOOT, BOOT_SEED = 7, 2000, 20261030
POLICIES = ("profile", "ar", "regime", "regime_map")


# ----------------------------------------------------------------------------------------------- data
def load_halfhours(region: str = REGION) -> pd.Series:
    files = sorted((ROOT / "data_public" / "aemo").glob(f"PRICE_AND_DEMAND_*_{region}.csv"))
    df = pd.concat([pd.read_csv(f, usecols=["SETTLEMENTDATE", "RRP"]) for f in files])
    t = pd.to_datetime(df.SETTLEMENTDATE)
    s = pd.Series(df.RRP.values, index=t).sort_index()
    s = s[~s.index.duplicated()]
    hh = s.groupby(s.index.ceil("30min")).mean()                 # AEMO stamps mark interval ends
    if pd.Timestamp(hh.index.max()) > pd.Timestamp(VAL[1]):
        raise SystemExit("test-period data present in the loaded files; R2 calibration must not read them")
    full = pd.date_range(hh.index.min(), hh.index.max(), freq="30min")
    if len(full) != len(hh):
        raise SystemExit(f"{len(full) - len(hh)} missing half-hours")
    return hh


def split(s: pd.Series, period) -> pd.Series:
    return s[(s.index > pd.Timestamp(period[0])) & (s.index <= pd.Timestamp(period[1]))]


def slot(index: pd.DatetimeIndex) -> np.ndarray:
    """Half-hour of day of the interval (0..47), from the interval-end stamp."""
    start = index - pd.Timedelta("30min")
    return (start.hour * 2 + start.minute // 30).values


# ----------------------------------------------------------------------------------------------- optimisation
def _mpc_matrices(h: int):
    """Inequalities for x = [c (h), d (h)] in [0, P]: 0 <= s0 + cumsum(DT (eta c - d / eta)) <= E."""
    L = np.tril(np.ones((h, h)))
    G = np.hstack([DT * ETA * L, -DT / ETA * L])
    return np.vstack([G, -G])


A_MPC = _mpc_matrices(H)


def mpc_action(forecast: np.ndarray, soc: float) -> tuple[float, float]:
    h = len(forecast)
    A = A_MPC if h == H else _mpc_matrices(h)
    b = np.r_[np.full(h, E_MWH - soc), np.full(h, soc)]
    # maximise sum p (d - c) DT - COST DT d  ->  minimise its negative
    obj = np.r_[forecast * DT, -(forecast - COST) * DT]
    res = linprog(obj, A_ub=A, b_ub=b, bounds=[(0, P_MW)] * (2 * h), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(res.x[0]), float(res.x[h])


def perfect_foresight(p: np.ndarray, soc0: float) -> tuple[np.ndarray, np.ndarray]:
    """Charge and discharge (MW) maximising realised profit with the prices known in advance."""
    n = len(p)
    # variables: c (n), d (n), s (n): s_k = s_{k-1} + DT (eta c_k - d_k / eta), s_{-1} = soc0
    I = sparse.identity(n, format="csr")
    Dm = sparse.diags([np.ones(n), -np.ones(n - 1)], [0, -1], format="csr")
    A_eq = sparse.hstack([-DT * ETA * I, DT / ETA * I, Dm], format="csr")
    b_eq = np.zeros(n)
    b_eq[0] = soc0
    obj = np.r_[p * DT, -(p - COST) * DT, np.zeros(n)]
    bounds = [(0, P_MW)] * (2 * n) + [(0, E_MWH)] * n
    res = linprog(obj, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return res.x[:n], res.x[n:2 * n]


def run_policy(p: np.ndarray, forecasts, soc0: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Receding-horizon dispatch; forecasts(t) -> prices for half-hours t..t+H-1 using information up to t-1."""
    n = len(p)
    c, d = np.zeros(n), np.zeros(n)
    soc = soc0
    for t in range(n):
        c[t], d[t] = mpc_action(forecasts(t), soc)
        soc = min(max(soc + DT * (ETA * c[t] - d[t] / ETA), 0.0), E_MWH)
    return c, d


def profit(p, c, d) -> np.ndarray:
    return p * (d - c) * DT - COST * d * DT


# ----------------------------------------------------------------------------------------------- forecasts
class Forecasters:
    """Price forecasts for the validation half-hours from models fitted on training data only."""

    def __init__(self, train: pd.Series, val: pd.Series, hmm: GaussianHMM, prev_last: float):
        self.val = val
        st_tr, st_va = slot(train.index), slot(val.index)
        ytr_raw = np.arcsinh(train.values / SCALE)
        self.m = pd.Series(ytr_raw).groupby(st_tr).mean().reindex(range(48)).values      # m(half-hour)
        self.prof = pd.Series(train.values).groupby(st_tr).mean().reindex(range(48)).values
        ytr = ytr_raw - self.m[st_tr]
        self.rho = float(np.dot(ytr[1:], ytr[:-1]) / np.dot(ytr[:-1], ytr[:-1]))
        self.s2 = float(np.var(ytr[1:] - self.rho * ytr[:-1]))
        self.hmm = hmm
        yva = np.arcsinh(val.values / SCALE) - self.m[st_va]
        # information up to t-1: the observation before validation's first half-hour is training's last one
        self.y_prev = np.r_[prev_last, yva[:-1]]
        alpha = hmm.filter(np.r_[ytr, yva])
        self.b_prev = alpha[len(ytr) - 1:len(ytr) - 1 + len(yva)]          # filtered belief at t-1
        self.slots = np.r_[st_va, (st_va[-1] + 1 + np.arange(H)) % 48]       # slots beyond the end wrap
        Tp = [np.linalg.matrix_power(hmm.A, k + 1) for k in range(H)]
        self.Tpow = np.stack(Tp)                                             # (H, R, R)
        self.reg_level = SCALE * np.sinh(self.m[:, None] + hmm.mean[None]) * np.exp(hmm.var[None] / 2)   # (48, R)
        k = np.arange(1, H + 1)
        self.ar_decay = self.rho ** k
        self.ar_var = self.s2 * (1 - self.rho ** (2 * k)) / (1 - self.rho ** 2)

    def _slots(self, t):
        return self.slots[t:t + H]

    def profile(self, t):
        return self.prof[self._slots(t)]

    def ar(self, t):
        sl = self._slots(t)
        return SCALE * np.sinh(self.m[sl] + self.ar_decay * self.y_prev[t]) * np.exp(self.ar_var / 2)

    def regime(self, t, b=None):
        b = self.b_prev[t] if b is None else b
        pi_h = np.einsum("r,hrs->hs", b, self.Tpow)                          # (H, R)
        return (pi_h * self.reg_level[self._slots(t)]).sum(1)

    def regime_map(self, t):
        return self.regime(t, np.eye(self.hmm.A.shape[0])[np.argmax(self.b_prev[t])])


# ----------------------------------------------------------------------------------------------- main
def smoothed(hmm: GaussianHMM, y: np.ndarray) -> np.ndarray:
    alpha, c, B = hmm._forward(y)
    beta = np.empty_like(alpha)
    beta[-1] = 1.0
    for t in range(len(y) - 2, -1, -1):
        beta[t] = (hmm.A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    g = alpha * beta
    return g / g.sum(1, keepdims=True)


def block_boot(daily: pd.DataFrame, cand: str, base: str, rng_u: np.ndarray) -> tuple[float, float, float]:
    n = len(daily)
    x, y = daily[cand].values, daily[base].values
    est = (x.sum() - y.sum()) / abs(y.sum())
    boots = []
    for u in rng_u:
        starts = np.floor(u * n).astype(int)
        idx = ((starts[:, None] + np.arange(BLOCK_DAYS)[None]).ravel() % n)[:n]
        boots.append((x[idx].sum() - y[idx].sum()) / abs(y[idx].sum()))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(est), float(lo), float(hi)


def main() -> None:
    argparse.ArgumentParser().parse_args()
    out = ROOT / "results" / "r2_calibration"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s = load_halfhours()
    train, val = split(s, TRAIN), split(s, VAL)
    print(f"train {len(train)} half-hours ({train.index.min()} .. {train.index.max()}), val {len(val)}", flush=True)

    st_tr = slot(train.index)
    m_tr = pd.Series(np.arcsinh(train.values / SCALE)).groupby(st_tr).mean().reindex(range(48)).values
    ytr = np.arcsinh(train.values / SCALE) - m_tr[st_tr]
    hmm = GaussianHMM.fit(ytr, R=R, n_init=N_INIT, seed=SEED)
    print(f"[{time.time() - t0:5.0f}s] HMM means {np.round(hmm.mean, 3)} sds {np.round(np.sqrt(hmm.var), 3)} "
          f"stay {np.round(np.diag(hmm.A), 4)}", flush=True)
    F = Forecasters(train, val, hmm, prev_last=float(ytr[-1]))

    p = val.values
    disp = {"pf": perfect_foresight(p, 1.0)}
    for name in POLICIES:
        disp[name] = run_policy(p, getattr(F, name))
        print(f"[{time.time() - t0:5.0f}s] {name}: profit ${profit(p, *disp[name]).sum():,.0f}", flush=True)
    prof = {k: profit(p, *v) for k, v in disp.items()}
    day = (val.index - pd.Timedelta("30min")).normalize()
    daily = pd.DataFrame({k: pd.Series(v, index=day).groupby(level=0).sum() for k, v in prof.items()})

    # comparisons (relative profit change, paired moving-block bootstrap over days)
    rng = np.random.default_rng(BOOT_SEED)
    U = rng.random((N_BOOT, int(np.ceil(len(daily) / BLOCK_DAYS))))
    comps = [("regime", "ar"), ("regime", "profile"), ("ar", "profile"), ("regime_map", "ar"), ("regime", "regime_map")]
    rows = []
    for cand, base in comps:
        est, lo, hi = block_boot(daily, cand, base, U)
        rows.append({"candidate": cand, "baseline": base, "relative_change": est, "lo": lo, "hi": hi,
                     "days_better": int((daily[cand] > daily[base]).sum()), "days": len(daily)})
    comp = pd.DataFrame(rows)
    totals = pd.DataFrame({"policy": list(prof), "profit": [v.sum() for v in prof.values()],
                           "share_of_pf": [v.sum() / prof["pf"].sum() for v in prof.values()],
                           "mwh_discharged": [disp[k][1].sum() * DT for k in prof]})
    monthly = daily.groupby(daily.index.to_period("M")).sum()

    # identifiability and whether regime-specific policies differ (training data)
    yva = np.arcsinh(val.values / SCALE) - m_tr[slot(val.index)]
    filt = hmm.filter(np.r_[ytr, yva])[len(ytr):]
    smo = smoothed(hmm, np.r_[ytr, yva])
    agree = float((filt.argmax(1) == smo[len(ytr):].argmax(1)).mean())
    g_tr = smo[:len(ytr)].argmax(1)
    pf_tr = []
    for fy_start in pd.date_range(TRAIN[0], periods=4, freq="12MS"):
        seg = split(train, (fy_start, fy_start + pd.DateOffset(years=1)))
        c, d = perfect_foresight(seg.values, 1.0)
        pf_tr.append(pd.Series(d - c, index=seg.index))
    pf_net = pd.concat(pf_tr).reindex(train.index).values
    hour = st_tr // 2
    by_regime = pd.DataFrame({"hour": hour, "regime": g_tr, "net": pf_net, "price": train.values})
    profile_by_regime = by_regime.pivot_table(index="hour", columns="regime", values="net", aggfunc="mean")
    price_by_regime = by_regime.pivot_table(index="hour", columns="regime", values="price", aggfunc="mean")
    regime_rows = [{"state": i, "mean_y": float(hmm.mean[i]), "sd_y": float(np.sqrt(hmm.var[i])),
                    "stay": float(hmm.A[i, i]), "expected_hours": float(DT / (1 - hmm.A[i, i])),
                    "share_train": float((g_tr == i).mean()), "share_val_filtered": float((filt.argmax(1) == i).mean()),
                    "mean_price_train": float(train.values[g_tr == i].mean()) if (g_tr == i).any() else np.nan,
                    "neg_share_train": float((train.values[g_tr == i] < 0).mean()) if (g_tr == i).any() else np.nan,
                    "above300_share_train": float((train.values[g_tr == i] > 300).mean()) if (g_tr == i).any() else np.nan}
                   for i in range(R)]

    comp.to_csv(out / "comparisons.csv", index=False)
    totals.to_csv(out / "totals.csv", index=False)
    monthly.to_csv(out / "monthly_profit.csv")
    pd.DataFrame(regime_rows).to_csv(out / "regimes.csv", index=False)
    profile_by_regime.to_csv(out / "pf_net_by_hour_and_regime.csv")
    price_by_regime.to_csv(out / "price_by_hour_and_regime.csv")
    prim = comp.iloc[0]
    material = bool(prim.relative_change >= 0.05 and prim.lo > 0)
    save_json(run_manifest(experiment="r2_battery_calibration", region=REGION, train=TRAIN, val=VAL, scale=SCALE,
                           battery=dict(p_mw=P_MW, e_mwh=E_MWH, eta_rt=ETA_RT, cost=COST), horizon=H, R=R,
                           hmm=dict(mean=hmm.mean.tolist(), var=hmm.var.tolist(), A=hmm.A.tolist()),
                           ar=dict(rho=F.rho, s2=F.s2), primary=prim.to_dict(), material=material,
                           filtered_smoothed_agreement_val=agree, wall_seconds=time.time() - t0), out / "manifest.json")
    write_summary(out, comp, totals, pd.DataFrame(regime_rows), profile_by_regime, agree, F, material)
    print(f"V_R = {prim.relative_change:+.2%} [{prim.lo:+.2%}, {prim.hi:+.2%}] -> "
          f"{'MATERIAL' if material else 'SMALL'}; done in {time.time() - t0:.0f}s")


def write_summary(out, comp, totals, regimes, prof, agree, F, material) -> None:
    f = lambda v: f"{v:+.1%}"
    prim = comp.iloc[0]
    lines = ["# R2 calibration: hidden price regimes and battery arbitrage (SA1; train FY2020-23, validation FY2024)", "",
             f"**Primary quantity** V_R (validation profit of the regime-forecast policy over the AR-persistence policy): "
             f"**{f(prim.relative_change)} [{f(prim.lo)}, {f(prim.hi)}]** -> **{'material' if material else 'small'}** "
             "(rule: material if V_R >= +5% and the interval excludes 0).", "",
             "| Candidate | Baseline | Profit change | 95% interval | Days better |", "|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.candidate} | {r.baseline} | {f(r.relative_change)} | [{f(r.lo)}, {f(r.hi)}] | {r.days_better}/{r.days} |")
    lines += ["", "Validation totals (1 MW / 2 MWh battery):", "", "| Policy | Profit | Share of perfect foresight | MWh discharged |",
              "|---|---|---|---|"]
    for _, r in totals.iterrows():
        lines.append(f"| {r.policy} | ${r.profit:,.0f} | {r.share_of_pf:.1%} | {r.mwh_discharged:,.0f} |")
    lines += ["", f"AR(1) on deseasonalised asinh price: rho = {F.rho:.3f}. Regimes (3-state HMM, training; smoothed "
              f"most likely state; filtered vs smoothed agreement on validation {agree:.1%}):", "",
              "| State | Mean y | Sd y | Expected duration (h) | Share train | Share val (filtered) | Mean price | Share < 0 | Share > $300 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in regimes.iterrows():
        lines.append(f"| {int(r.state)} | {r.mean_y:+.2f} | {r.sd_y:.2f} | {r.expected_hours:.1f} | {r.share_train:.1%} | "
                     f"{r.share_val_filtered:.1%} | ${r.mean_price_train:,.0f} | {r.neg_share_train:.1%} | {r.above300_share_train:.1%} |")
    lines += ["", "Perfect-foresight net discharge (MW, + = discharge) by hour of day and smoothed regime (training):", "",
              "| Hour | " + " | ".join(f"state {c}" for c in prof.columns) + " |", "|---" * (len(prof.columns) + 1) + "|"]
    for hr, r in prof.iterrows():
        lines.append(f"| {hr:02d} | " + " | ".join(f"{v:+.2f}" for v in r.values) + " |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
