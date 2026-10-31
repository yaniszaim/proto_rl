#!/usr/bin/env python
"""R1 calibration on the option panel: do smile-dynamics regimes (how implied volatility moves with the spot) give
the minimum-variance spot hedge of a real option an out-of-sample decision value?  Train and validation only.

Episodes, accounting and scoring are D3's (scripts/d3_option_calibration.py): the study's ten underlyings, a short
at-the-money call (European or Asian) hedged daily with the spot for 20 trading days, each episode following one
listed call whose OptionMetrics delta delta, vega nu and time to expiry tau drive the hedge; phi = nu / (S sqrt(tau)).

Hedges (spot only):
  delta        h = delta
  mv           h = delta + phi (a + b delta + c delta^2), (a, b, c) by least squares on training terminal offsets
  hw           the same form, (a, b, c) by Hull & White's daily regression of (df - delta dS) on phi dS (1, delta,
               delta^2) over the distinct (listed call, day) pairs of training episodes (both sides divided by S)
  mv_lin       D3's minimum-variance linear hedge in (delta, delta * time left, 1) (reference)
  *_M_rule     regime versions: h = delta + phi sum_i w_i (a_i + b_i delta + c_i delta^2), fitted by the same
               estimator with the rule's weights w (rule: map, avg, stakes = b_i k_i / sum_j b_j k_j)
Regime models M (per underlying, fitted on 2005-2018 days, causal filtered beliefs):
  V  A5/D3's 2-state Gaussian HMM on CRSP daily log returns; k_i = the HMM variance
  S  a 2-state Markov switching regression of the daily implied-volatility change of near-the-money listed calls on
     the scaled spot return, y_t = g_z r_t / sqrt(tau_t) + d_z + sigma_z eps; k_i = belief-weighted mean of r_t^2
Protocol: docs/decision_log.md (2026-10-30, R1 calibration plan). Nothing after 2021-12-31 is read into any fit,
filter or score.

Data: licensed (WRDS); read locally from outside the repository; only aggregates are written.
Usage:  python scripts/r1_smile_calibration.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from protorl.filters.hmm import GaussianHMM
from protorl.filters.switching_regression import SwitchingRegression
from protorl.utils import run_manifest, save_json
from d3_option_calibration import cvar, market, offsets
from run_i5_regime_reanalysis import BLOCK, TICKERS, TRAIN_END, TRAIN_START, block_indices, load_returns

LIABILITIES = ["european_call", "asian_call"]
VAL_END = "2021-12-31"
RULES = ("map", "avg", "stakes")
MODELS = ("S", "V")
N_BOOT, BOOT_SEED = 2000, 20261031
NEAR_MONEY = (0.3, 0.7)
SIGMA_FLOOR = 0.1          # regime noise floor, as a fraction of the training series' std (amendment, 2026-10-30)
# (candidate, baseline); the first is the primary quantity
COMPARISONS = [("mv_S_stakes", "mv_blind"), ("mv_S_avg", "mv_blind"), ("mv_S_map", "mv_blind"),
               ("mv_S_stakes", "mv_S_avg"), ("mv_V_stakes", "mv_blind"), ("mv_V_avg", "mv_blind"),
               ("mv_V_map", "mv_blind"), ("mv_V_stakes", "mv_V_avg"), ("hw_S_stakes", "hw_blind"),
               ("hw_V_stakes", "hw_blind"), ("mv_blind", "delta"), ("hw_blind", "delta"), ("mv_blind", "hw_blind"),
               ("mv_blind", "mv_lin"), ("mv_lin", "delta"), ("delta", "unhedged")]
METRICS = {"cvar05": lambda x: cvar(x, 0.05), "cvar50": lambda x: cvar(x, 0.5), "std": lambda x: -x.std(-1)}


# ----------------------------------------------------------------------------------------------- panel arrays
def contract_arrays(panel: Path, tk: str) -> tuple[pd.DataFrame, dict]:
    cp = pd.read_csv(panel / "contract_paths" / f"{tk}_contract_paths.csv", parse_dates=["date"])
    n_ep = int(cp.episode_index.max()) + 1
    arr = {}
    for col in ("call_delta", "call_vega", "spot", "ttm_days", "call_price", "ivol"):
        a = np.full((n_ep, 21), np.nan)
        a[cp.episode_index.values, cp.step.values] = cp[col].values
        arr[col] = a
    d = np.full((n_ep, 21), np.datetime64("NaT"), dtype="datetime64[ns]")
    d[cp.episode_index.values, cp.step.values] = cp.date.values
    arr["date"] = d
    tau = arr["ttm_days"] / 365.0
    arr["phi"] = arr["call_vega"] / (arr["spot"] * np.sqrt(tau))
    return cp, arr


def smile_series(cp: pd.DataFrame) -> pd.DataFrame:
    """Daily observations for regime model S: mean implied-vol change of near-the-money listed calls, scaled return."""
    d = cp.drop_duplicates(["optionid", "date"]).sort_values(["optionid", "date"])
    days = np.sort(d.date.unique())
    pos = pd.Series(np.arange(len(days)), index=days)
    prev = d.groupby("optionid").shift(1)
    ok = prev.date.notna()
    ok &= (pos.reindex(d.date.values).values - pos.reindex(prev.date.fillna(d.date).values).values) == 1
    ok &= prev.call_delta.between(*NEAR_MONEY)
    q = pd.DataFrame({"date": d.date[ok].values, "dvol": (d.ivol - prev.ivol)[ok].values,
                      "r": np.log(d.spot / prev.spot)[ok].values, "tau": (prev.ttm_days / 365.0)[ok].values})
    g = q.groupby("date").agg(y=("dvol", "mean"), r=("r", "mean"), tau=("tau", "mean"))
    g["x"] = g.r / np.sqrt(g.tau)
    return g[np.isfinite(g.y) & np.isfinite(g.x)]


def beliefs_at(dates: np.ndarray, series: pd.Series, prior: float | None = None) -> np.ndarray:
    """Belief at each decision date: the filter's value on the last observation day <= that date (`prior` before
    the first observation)."""
    i = series.index.searchsorted(dates.ravel(), side="right") - 1
    if (i < 0).any() and prior is None:
        raise ValueError("a decision date precedes the first observation")
    return np.where(i < 0, prior if prior is not None else np.nan, series.values[np.maximum(i, 0)]).reshape(dates.shape)


# ----------------------------------------------------------------------------------------------- estimators
def hw_features(phi, delta, w):
    """phi * w_i * (1, delta, delta^2) for every regime i: shape (..., 3R)."""
    base = np.stack([np.ones_like(delta), delta, delta ** 2], -1) * phi[..., None]
    return np.concatenate([base * w[..., i:i + 1] for i in range(w.shape[-1])], -1)


def fit_terminal(m: dict, F: np.ndarray) -> np.ndarray:
    """(a, b, c) per regime minimising the variance of payoff + sum_t (delta_t + F_t . coef) dS_t."""
    X = (F * m["dS"][..., None]).sum(1)
    y = -(m["payoff"] + (m["delta"] * m["dS"]).sum(1))
    return np.linalg.lstsq(np.c_[X, np.ones(len(X))], y, rcond=None)[0][:-1]


def fit_daily(pairs: pd.DataFrame, wcols: list[str]) -> np.ndarray:
    """Hull & White: (df - delta dS)/S on phi (dS/S) w_i (1, delta, delta^2), least squares without intercept."""
    w = pairs[wcols].values
    F = hw_features(pairs.phi.values, pairs.delta.values, w) * (pairs.dS / pairs.S).values[:, None]
    y = ((pairs.df - pairs.delta * pairs.dS) / pairs.S).values
    return np.linalg.lstsq(F, y, rcond=None)[0]


def daily_pairs(cp: pd.DataFrame, train_eps: np.ndarray) -> pd.DataFrame:
    """Distinct (listed call, day) pairs of training episodes: state at t-1, changes to t."""
    c = cp[cp.episode_index.isin(train_eps)].drop_duplicates(["optionid", "date"]).sort_values(["optionid", "date"])
    p = c.groupby("optionid").shift(1)
    ok = p.date.notna()
    tau = p.ttm_days / 365.0
    out = pd.DataFrame({"date": p.date[ok].values, "S": p.spot[ok].values, "dS": (c.spot - p.spot)[ok].values,
                        "df": (c.call_price - p.call_price)[ok].values, "delta": p.call_delta[ok].values,
                        "phi": (p.call_vega / (p.spot * np.sqrt(tau)))[ok].values})
    return out[np.isfinite(out[["dS", "df", "delta", "phi"]]).all(1)]


def rule_weights(P: np.ndarray, k: np.ndarray, hi: int) -> dict:
    """Weights on the high-noise regime `hi` (P = belief in it) for each rule, as (..., 2) arrays [low, high]."""
    lo = 1 - hi
    ks = P * k[hi] / ((1 - P) * k[lo] + P * k[hi])
    out = {}
    for rule, wh in (("map", (P > 0.5).astype(float)), ("avg", P), ("stakes", ks)):
        out[rule] = np.stack([1 - wh, wh], -1)
    return out


# ----------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crsp-dir", default=str(Path.home() / "deephedging/Data/NEW DATA"))
    ap.add_argument("--panel-dir", default=str(Path.home() / "deephedging/Data/NEW_PANEL_DECISION_V2"))
    args = ap.parse_args()
    out = ROOT / "results" / "r1_calibration"
    out.mkdir(parents=True, exist_ok=True)
    panel, t0 = Path(args.panel_dir), time.time()
    val_end = np.datetime64(VAL_END)
    model_rows, fit_rows, val_rows, check_rows = [], [], [], []
    store = {}                                   # (liability, ticker, hedge) -> validation offsets (memory only)
    starts = {}                                  # (ticker, model) -> high-noise regime at each validation start
    for tk in TICKERS:
        cp, A = contract_arrays(panel, tk)
        sp = np.load(panel / "episodes" / f"{tk}_chronological_splits.npz")
        splits = {s: np.asarray(sp[s]) for s in ("train", "val")}
        assert np.nanmax(A["date"][np.r_[splits["train"], splits["val"]]]) <= val_end, tk

        # regime model V (A5/D3)
        r = load_returns(Path(args.crsp_dir), tk)
        r = r[(r.index >= pd.Timestamp(TRAIN_START)) & (r.index <= pd.Timestamp(VAL_END))]
        hmm = GaussianHMM.fit(r[r.index <= pd.Timestamp(TRAIN_END)].values, R=2, n_init=10, seed=0)
        pV = pd.Series(hmm.filter(r.values)[:, 1], index=r.index)
        kV, hiV = np.asarray(hmm.var, float), 1           # D3: state 1 is the volatile one
        assert kV[1] > kV[0], tk

        # regime model S (smile dynamics)
        g = smile_series(cp[cp.date <= pd.Timestamp(VAL_END)])
        gt = g[g.index <= pd.Timestamp(TRAIN_END)]
        Z = lambda s: np.zeros((1, len(s)))
        sr, _ = SwitchingRegression.fit_em(Z(gt), gt.x.values[None], gt.y.values[None], R=2, n_init=10, seed=0,
                                           shared_sigma=False, fix_A=0.0, sigma_floor=SIGMA_FLOOR * float(gt.y.std()))
        alpha = sr._forward(Z(g), g.x.values[None], g.y.values[None])[0][0]          # (H, 2), causal
        hiS = int(np.argmax(sr.sigma))
        pS = pd.Series(alpha[:, hiS], index=g.index)
        trS = g.index <= pd.Timestamp(TRAIN_END)
        kS = np.array([np.average(g.r.values[trS] ** 2, weights=alpha[trS, i]) for i in range(2)])
        model_rows.append({"ticker": tk, "V_calm_vol": float(np.sqrt(252 * kV[0])), "V_volatile_vol": float(np.sqrt(252 * kV[1])),
                           "V_stakes_ratio": float(kV[1] / kV[0]),
                           "S_slope_low": float(sr.g[1 - hiS]), "S_slope_high": float(sr.g[hiS]),
                           "S_noise_low": float(sr.sigma[1 - hiS]), "S_noise_high": float(sr.sigma[hiS]),
                           "S_stay_low": float(sr.T[1 - hiS, 1 - hiS]), "S_stay_high": float(sr.T[hiS, hiS]),
                           "S_stakes_ratio": float(kS[hiS] / kS[1 - hiS]), "S_obs_days_train": int(trS.sum()),
                           "S_obs_days_val": int((~trS).sum()),
                           "S_train_days_high": float((alpha[trS, hiS] > 0.5).mean()),
                           "S_val_days_high": float((alpha[~trS, hiS] > 0.5).mean()),
                           "corr_S_V_beliefs_val": float(np.corrcoef(pS[~trS].values,
                                                                     pV.reindex(pS[~trS].index).ffill().values)[0, 1])})

        dates = A["date"][:, :20]
        P = {"V": beliefs_at(dates, pV), "S": beliefs_at(dates, pS, float(sr.pi[hiS]))}
        kk = {"V": kV, "S": np.array([kS[1 - hiS], kS[hiS]])}               # [low, high]
        W = {M: rule_weights(P[M], kk[M], 1) for M in MODELS}
        for M in MODELS:
            starts[(tk, M)] = P[M][splits["val"], 0] > 0.5

        # Hull & White daily pairs (training episodes only), with each rule's weights at t-1
        pairs = daily_pairs(cp, splits["train"])
        for M, ser, pr in (("V", pV, None), ("S", pS, float(sr.pi[hiS]))):
            pb = beliefs_at(pairs.date.values, ser, pr)
            for rule, w in rule_weights(pb, kk[M], 1).items():
                pairs[f"{M}_{rule}_0"], pairs[f"{M}_{rule}_1"] = w[:, 0], w[:, 1]
        pairs["one"] = 1.0

        for liab in LIABILITIES:
            mk = {s: market(panel / "episodes" / f"{tk}_training_paths.npy", liab, splits[s]) for s in splits}
            ph = {s: A["phi"][splits[s], :20] for s in splits}
            for s in splits:                                   # the world's delta is the panel's listed-call delta
                assert np.allclose(mk[s]["delta"], A["call_delta"][splits[s], :20], atol=1e-6), (tk, s)
                assert np.isfinite(ph[s]).all(), (tk, s)
            hv, fits = {}, {"ticker": tk, "liability": liab}
            va = mk["val"]
            hv["unhedged"] = offsets(np.zeros_like(va["delta"]), va)
            hv["delta"] = offsets(np.clip(va["delta"], -1, 1), va)
            # D3's linear minimum-variance reference
            tl = lambda m: m["tl"] / m["tl"][:, :1]
            lin = lambda m: np.stack([m["delta"], m["delta"] * tl(m), np.ones_like(m["delta"])], -1)
            X = (lin(mk["train"]) * mk["train"]["dS"][..., None]).sum(1)
            cl = np.linalg.lstsq(np.c_[X, np.ones(len(X))], -mk["train"]["payoff"], rcond=None)[0][:-1]
            hv["mv_lin"] = offsets(np.clip(lin(va) @ cl, -1, 1), va)
            # blind and regime versions of mv and hw
            variants = [("blind", None, None)] + [(f"{M}_{rule}", M, rule) for M in MODELS for rule in RULES]
            for name, M, rule in variants:
                wtr = np.ones(ph["train"].shape + (1,)) if M is None else W[M][rule][splits["train"]]
                wva = np.ones(ph["val"].shape + (1,)) if M is None else W[M][rule][splits["val"]]
                cm = fit_terminal(mk["train"], hw_features(ph["train"], mk["train"]["delta"], wtr))
                hv[f"mv_{name}"] = offsets(np.clip(va["delta"] + hw_features(ph["val"], va["delta"], wva) @ cm, -1, 1), va)
                wcols = ["one"] if M is None else [f"{M}_{rule}_0", f"{M}_{rule}_1"]
                ch = fit_daily(pairs, wcols)
                hv[f"hw_{name}"] = offsets(np.clip(va["delta"] + hw_features(ph["val"], va["delta"], wva) @ ch, -1, 1), va)
                for est, c in (("mv", cm), ("hw", ch)):
                    for i in range(len(c) // 3):
                        a, b, cc = c[3 * i:3 * i + 3]
                        reg = "all" if M is None else ("low", "high")[i]
                        fits[f"{est}_{name}_{reg}_abc"] = f"{a:.4f},{b:.4f},{cc:.4f}"
                        fits[f"{est}_{name}_{reg}_atm"] = float(a + 0.5 * b + 0.25 * cc)   # correction / phi at delta 0.5
            fit_rows.append(fits)
            for name, x in hv.items():
                store[(liab, tk, name)] = x
                row = {"ticker": tk, "liability": liab, "hedge": name, "mean": float(x.mean()), "std": float(x.std()),
                       "cvar50": float(cvar(x, 0.5)), "cvar05": float(cvar(x, 0.05))}
                for M in MODELS:
                    hs = starts[(tk, M)]
                    row[f"cvar05_{M}_low_start"] = float(cvar(x[~hs], 0.05)) if (~hs).any() else np.nan
                    row[f"cvar05_{M}_high_start"] = float(cvar(x[hs], 0.05)) if hs.any() else np.nan
                val_rows.append(row)
        print(f"[{time.time() - t0:5.0f}s] {tk}: S slopes {sr.g[1 - hiS]:+.3f}/{sr.g[hiS]:+.3f} noise "
              f"{sr.sigma[1 - hiS]:.4f}/{sr.sigma[hiS]:.4f}; val CVaR5 (eur) delta {cvar(store[('european_call', tk, 'delta')], .05):+.4f} "
              f"mv {cvar(store[('european_call', tk, 'mv_blind')], .05):+.4f} "
              f"mv_S_stakes {cvar(store[('european_call', tk, 'mv_S_stakes')], .05):+.4f}", flush=True)

    # pooled relative changes, paired circular block bootstrap with block starts shared across underlyings
    rng = np.random.default_rng(BOOT_SEED)
    n_val = {tk: len(store[("european_call", tk, "delta")]) for tk in TICKERS}
    U = rng.random((N_BOOT, int(np.ceil(max(n_val.values()) / BLOCK))))
    idx = {tk: [block_indices(U[b, :int(np.ceil(n / BLOCK))], n) for b in range(N_BOOT)] for tk, n in n_val.items()}
    rel = lambda x, y, f: (f(x) - f(y)) / abs(f(y))
    pooled, per_ticker = [], []
    for liab in LIABILITIES:
        for cand, base in COMPARISONS:
            for metric, f in METRICS.items():
                est = {tk: rel(store[(liab, tk, cand)], store[(liab, tk, base)], f) for tk in TICKERS}
                boots = np.mean([[rel(store[(liab, tk, cand)][i], store[(liab, tk, base)][i], f) for i in idx[tk]]
                                 for tk in TICKERS], axis=0)
                lo, hi = np.quantile(boots, [0.025, 0.975])
                pooled.append({"liability": liab, "candidate": cand, "baseline": base, "metric": metric,
                               "relative_change": float(np.mean(list(est.values()))), "lo": float(lo), "hi": float(hi),
                               "tickers_improved": int(sum(e > 0 for e in est.values()))})
                per_ticker += [{"liability": liab, "candidate": cand, "baseline": base, "metric": metric, "ticker": tk,
                                "relative_change": float(e)} for tk, e in est.items()]
    pooled = pd.DataFrame(pooled)
    for name, df in (("regime_models", model_rows), ("fitted_hedges", fit_rows), ("validation_metrics", val_rows),
                     ("relative_changes_by_ticker", per_ticker)):
        pd.DataFrame(df).to_csv(out / f"{name}.csv", index=False)
    pooled.to_csv(out / "pooled.csv", index=False)
    sel = lambda c, b: pooled[(pooled.liability == "european_call") & (pooled.candidate == c) & (pooled.baseline == b)
                             & (pooled.metric == "cvar05")].iloc[0]
    VS, VV = sel("mv_S_stakes", "mv_blind"), sel("mv_V_stakes", "mv_blind")
    material = {M: bool(v.relative_change >= 0.02 and v.lo > 0) for M, v in (("S", VS), ("V", VV))}
    chosen = max((M for M in material if material[M]), key=lambda M: (VS if M == "S" else VV).relative_change,
                 default=None)
    save_json(run_manifest(experiment="r1_smile_calibration", block=BLOCK, n_boot=N_BOOT, boot_seed=BOOT_SEED,
                           near_money=list(NEAR_MONEY), sigma_floor=SIGMA_FLOOR, V_S=VS.to_dict(), V_V=VV.to_dict(), material=material,
                           chosen=chosen, wall_seconds=time.time() - t0), out / "manifest.json")
    write_summary(out, pooled, pd.DataFrame(model_rows), pd.DataFrame(fit_rows), VS, VV, material, chosen)
    print(f"V_S = {VS.relative_change:+.2%} [{VS.lo:+.2%}, {VS.hi:+.2%}], V_V = {VV.relative_change:+.2%} "
          f"[{VV.lo:+.2%}, {VV.hi:+.2%}] -> chosen: {chosen}; done in {time.time() - t0:.0f}s")


def write_summary(out, pooled, models, fits, VS, VV, material, chosen) -> None:
    f = lambda v: f"{v:+.1%}"
    verdict = {True: "material", False: "small"}
    lines = ["# R1 calibration: smile-dynamics regimes and minimum-variance spot hedges of real options "
             "(train 2005-2018, validation 2019-2021)", "",
             f"**Primary quantity** V_S (European calls; minimum-variance hedge with smile-dynamics regimes and SIW's stakes "
             f"weights vs the regime-blind minimum-variance hedge; validation CVaR5; mean over 10 underlyings): "
             f"**{f(VS.relative_change)} [{f(VS.lo)}, {f(VS.hi)}]**, {VS.tickers_improved}/10 improved -> "
             f"**{verdict[material['S']]}**.", "",
             f"Volatility regimes, same hedge and rule: V_V = {f(VV.relative_change)} [{f(VV.lo)}, {f(VV.hi)}], "
             f"{VV.tickers_improved}/10 -> {verdict[material['V']]}. Rule: material if V >= +2% and the interval excludes 0. "
             f"Selected for the learning comparison: **{chosen or 'none'}**.", "",
             "Relative change of the candidate over its baseline on validation; higher = less risk (std: relative "
             "reduction). Pooled = mean over underlyings; 95% paired circular block bootstrap interval (block 20).", "",
             "| Liability | Candidate | Baseline | CVaR5 | CVaR50 | Std | Improved (CVaR5) |", "|---|---|---|---|---|---|---|"]
    for (liab, cand, base), g in pooled.groupby(["liability", "candidate", "baseline"], sort=False):
        c = {m: g[g.metric == m].iloc[0] for m in METRICS}
        lines.append(f"| {liab} | {cand} | {base} | " + " | ".join(
            f"{f(c[m].relative_change)} [{f(c[m].lo)}, {f(c[m].hi)}]" for m in METRICS) + f" | {c['cvar05'].tickers_improved}/10 |")
    lines += ["", "Regime models (fitted on 2005-2018):", "",
              "| Underlying | S slope low / high | S noise low / high | S stay low / high | S stakes ratio | "
              "S high days train / val | V stakes ratio | corr(S, V beliefs), val |", "|---|---|---|---|---|---|---|---|"]
    for _, r in models.iterrows():
        lines.append(f"| {r.ticker} | {r.S_slope_low:+.3f} / {r.S_slope_high:+.3f} | {r.S_noise_low:.4f} / {r.S_noise_high:.4f} | "
                     f"{r.S_stay_low:.3f} / {r.S_stay_high:.3f} | {r.S_stakes_ratio:.1f} | {r.S_train_days_high:.0%} / "
                     f"{r.S_val_days_high:.0%} | {r.V_stakes_ratio:.1f} | {r.corr_S_V_beliefs_val:+.2f} |")
    e = fits[fits.liability == "european_call"].set_index("ticker")
    lines += ["", "Vega correction per unit phi at delta 0.5, a + b/2 + c/4 (European calls; mv = terminal-variance fit, "
              "hw = Hull & White's daily regression):", "",
              "| Underlying | mv blind | mv S (stakes) low / high | mv V (stakes) calm / volatile | hw blind | hw S (stakes) low / high |",
              "|---|---|---|---|---|---|"]
    for tk, r in e.iterrows():
        lines.append(f"| {tk} | {r.mv_blind_all_atm:+.3f} | {r.mv_S_stakes_low_atm:+.3f} / {r.mv_S_stakes_high_atm:+.3f} | "
                     f"{r.mv_V_stakes_low_atm:+.3f} / {r.mv_V_stakes_high_atm:+.3f} | {r.hw_blind_all_atm:+.3f} | "
                     f"{r.hw_S_stakes_low_atm:+.3f} / {r.hw_S_stakes_high_atm:+.3f} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
