#!/usr/bin/env python
"""D3 calibration on the option panel: does knowing the volatility regime change the best spot hedge of a real
option, and does conditioning on it lower tail risk out of sample?  Train and validation only.

Episodes are the empirical ProtoHedge study's (ten underlyings; a short at-the-money call, European or Asian, hedged
daily for 20 trading days; each episode follows one listed contract, whose delta drives the hedge). Accounting is the
study's own world (prices normalised by the initial spot, inventory P&L, trading costs, position bounds of +-1).
Regimes are A5's: per underlying, a 2-state Gaussian HMM on CRSP daily log returns fitted on 2005-2018, read through
the causal filter (returns up to and including the decision day).

Hedges trade the spot only (the study's trained agents barely use the listed call):
  delta                  h = clip(Delta), the study's spot_delta baseline
  blind                  h = clip(beta Delta) with one beta
  map / avg / stakes     beta_calm and beta_volatile, applied by the most likely regime, blended by the belief, or
                         blended by stakes weights (k_i proportional to the HMM variance)
  mv_blind / mv_map      minimum-variance linear hedge in (Delta, Delta * time left, 1), least squares, without or
                         with regime interactions
Betas are chosen on training episodes by grid search, maximising CVaR50 (the agents' training objective) or CVaR5;
everything is scored on validation episodes. 'ceiling' refits on validation itself (an in-sample upper reference).
Protocol: docs/decision_log.md (2026-10-24, D3 calibration plan).

Data: licensed (WRDS); read locally from outside the repository; only aggregates are written.

Usage:  python scripts/d3_option_calibration.py [--crsp-dir ...] [--panel-dir ...]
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
from protorl.finance import deephedging_module
from protorl.utils import run_manifest, save_json
from run_i5_regime_reanalysis import BLOCK, TICKERS, TRAIN_END, TRAIN_START, block_indices, load_returns

LIABILITIES = ["european_call", "asian_call"]
GRID = np.round(np.arange(0.0, 1.5 + 1e-9, 0.025), 3)
FITS = {"cvar50": 0.5, "cvar05": 0.05}
RULES = ("map", "avg", "stakes")
N_BOOT, BOOT_SEED = 2000, 20261024
WORLD = dict(seed=1234, normalize=True, hedge_mode="step", position_bounds=True,
             trade_bounds={"lbnd_as": -1.0, "ubnd_as": 1.0, "lbnd_av": -1.0, "ubnd_av": 1.0},
             cumulative_bounds={"lbnd_delta_s": -1.0, "ubnd_delta_s": 1.0, "lbnd_delta_v": -1.0, "ubnd_delta_v": 1.0})
# (conditioned hedge, its regime-blind counterpart): the pooled comparisons; the first is the primary quantity
COMPARISONS = [("map_cvar50", "blind_cvar50"), ("avg_cvar50", "blind_cvar50"), ("stakes_cvar50", "blind_cvar50"),
               ("map_cvar05", "blind_cvar05"), ("stakes_cvar05", "blind_cvar05"), ("mv_map", "mv_blind"),
               ("ceiling_map_cvar50", "ceiling_blind_cvar50"), ("blind_cvar50", "delta"), ("delta", "unhedged")]


def cvar(x: np.ndarray, a: float) -> np.ndarray:
    """Mean of the worst ceil(a n) values along the last axis."""
    k = max(1, int(np.ceil(a * x.shape[-1])))
    return np.partition(x, k - 1, axis=-1)[..., :k].mean(-1)


def offsets(h: np.ndarray, m: dict) -> np.ndarray:
    """Liability offsets of spot positions h (..., n, T): the study's inventory accounting, no unwinding cost."""
    trades = np.diff(h, axis=-1, prepend=0.0)
    return m["payoff"] + (h * m["dS"]).sum(-1) - (np.abs(trades) * m["c"]).sum(-1)


def scaled(m: dict, beta) -> np.ndarray:
    return np.clip(beta * m["delta"], -1.0, 1.0)


def fit_blind(m: dict, a: float) -> float:
    val = cvar(offsets(scaled(m, GRID[:, None, None]), m), a)
    return float(GRID[int(np.argmax(val))])


def fit_regime(m: dict, w: np.ndarray, a: float) -> tuple[float, float]:
    """Best (beta_calm, beta_volatile) for beta_t = (1 - w_t) beta_calm + w_t beta_volatile."""
    best, arg = -np.inf, (np.nan, np.nan)
    for bc in GRID:
        beta = (1.0 - w)[None] * bc + w[None] * GRID[:, None, None]
        val = cvar(offsets(scaled(m, beta), m), a)
        j = int(np.argmax(val))
        if val[j] > best:
            best, arg = val[j], (float(bc), float(GRID[j]))
    return arg


def mv_features(m: dict, r: np.ndarray | None = None) -> np.ndarray:
    D, tl = m["delta"], m["tl"] / m["tl"][:, :1]
    phi = np.stack([D, D * tl, np.ones_like(D)], -1)
    if r is not None:
        phi = np.concatenate([phi * (1 - r)[..., None], phi * r[..., None]], -1)
    return phi


def fit_mv(m: dict, phi: np.ndarray) -> np.ndarray:
    """Least-squares hedge: minimises the variance of payoff + sum_t (w . phi_t) dS_t (costs and bounds ignored)."""
    X = (phi * m["dS"][..., None]).sum(1)
    coef = np.linalg.lstsq(np.c_[X, np.ones(len(X))], -m["payoff"], rcond=None)[0]
    return coef[:-1]


def market(dp: Path, liab: str, idx: np.ndarray) -> dict:
    sweep, world_mod = deephedging_module("real_data_sweep_torch"), deephedging_module("world_real_torch")
    w = world_mod.RealWorld_Spot_ATM_Torch(sweep.world_cfg(data_path=dp, indices=idx, liability_type=liab, **WORLD))
    mk, f = w.data.market, w.data.features.per_step
    return {"dS": np.asarray(mk.hedges[:, :, 0], float), "c": np.asarray(mk.cost[:, :, 0], float),
            "payoff": np.asarray(mk.payoff, float), "delta": np.asarray(f["call_delta"], float),
            "tl": np.asarray(f["time_left"], float)}


def metrics(x: np.ndarray) -> dict:
    return {"mean": float(x.mean()), "cvar50": float(cvar(x, 0.5)), "cvar05": float(cvar(x, 0.05))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crsp-dir", default=str(Path.home() / "deephedging/Data/NEW DATA"))
    ap.add_argument("--panel-dir", default=str(Path.home() / "deephedging/Data/NEW_PANEL_DECISION_V2"))
    ap.add_argument("--study-dir", default=str(Path.home() / "deephedging/.deephedging_real_runs/submission_rerun_scientific_v4"))
    args = ap.parse_args()
    out = ROOT / "results" / "d3_option_calibration"
    out.mkdir(parents=True, exist_ok=True)
    panel, t0 = Path(args.panel_dir), time.time()
    regime_rows, fit_rows, val_rows, check_rows = [], [], [], []
    store = {}                                       # (liability, ticker, hedge) -> validation offsets (memory only)
    for tk in TICKERS:
        r = load_returns(Path(args.crsp_dir), tk)
        r = r[r.index >= pd.Timestamp(TRAIN_START)]
        hmm = GaussianHMM.fit(r[r.index <= pd.Timestamp(TRAIN_END)].values, R=2, n_init=10, seed=0)
        p_day = pd.Series(hmm.filter(r.values)[:, 1], index=r.index)
        cp = pd.read_csv(panel / "contract_paths" / f"{tk}_contract_paths.csv", usecols=["episode_index", "step", "date"],
                         parse_dates=["date"])
        dp = panel / "episodes" / f"{tk}_training_paths.npy"
        n_ep = np.load(dp, mmap_mode="r").shape[0]
        P = np.full((n_ep, 21), np.nan)
        P[cp.episode_index.values, cp.step.values] = p_day.values[p_day.index.searchsorted(cp.date.values, side="right") - 1]
        assert np.isfinite(P).all(), tk
        P = P[:, :20]                                # beliefs at the 20 decision steps
        k = hmm.var
        W = {"map": (P > 0.5).astype(float), "avg": P, "stakes": P * k[1] / ((1 - P) * k[0] + P * k[1])}
        sp = np.load(panel / "episodes" / f"{tk}_chronological_splits.npz")
        splits = {s: np.asarray(sp[s]) for s in ("train", "val")}
        regime_rows.append({"ticker": tk, "calm_vol_annual": float(np.sqrt(252 * k[0])),
                            "volatile_vol_annual": float(np.sqrt(252 * k[1])), "stakes_ratio": float(k[1] / k[0]),
                            "train_steps_volatile": float(W["map"][splits["train"]].mean()),
                            "val_steps_volatile": float(W["map"][splits["val"]].mean())})
        for liab in LIABILITIES:
            mk = {s: market(dp, liab, splits[s]) for s in splits}
            w = {rule: {s: W[rule][splits[s]] for s in splits} for rule in RULES}
            hv, fits = {}, {"ticker": tk, "liability": liab}
            hv["unhedged"] = offsets(np.zeros_like(mk["val"]["delta"]), mk["val"])
            hv["delta"] = offsets(scaled(mk["val"], 1.0), mk["val"])
            for fit, a in FITS.items():
                b = fit_blind(mk["train"], a)
                fits[f"blind_{fit}"] = b
                hv[f"blind_{fit}"] = offsets(scaled(mk["val"], b), mk["val"])
                for rule in RULES:
                    bc, bv = fit_regime(mk["train"], w[rule]["train"], a)
                    fits[f"{rule}_{fit}_calm"], fits[f"{rule}_{fit}_volatile"] = bc, bv
                    beta = (1 - w[rule]["val"]) * bc + w[rule]["val"] * bv
                    hv[f"{rule}_{fit}"] = offsets(scaled(mk["val"], beta), mk["val"])
            for name, rr in (("mv_blind", None), ("mv_map", "map")):
                ph_tr = mv_features(mk["train"], None if rr is None else w[rr]["train"])
                ph_va = mv_features(mk["val"], None if rr is None else w[rr]["val"])
                coef = fit_mv(mk["train"], ph_tr)
                fits.update({f"{name}_w{i}": float(c) for i, c in enumerate(coef)})
                hv[name] = offsets(np.clip(ph_va @ coef, -1.0, 1.0), mk["val"])
            b = fit_blind(mk["val"], 0.5)                                    # in-sample ceiling on validation
            bc, bv = fit_regime(mk["val"], w["map"]["val"], 0.5)
            fits.update({"ceiling_blind_cvar50": b, "ceiling_map_cvar50_calm": bc, "ceiling_map_cvar50_volatile": bv})
            hv["ceiling_blind_cvar50"] = offsets(scaled(mk["val"], b), mk["val"])
            hv["ceiling_map_cvar50"] = offsets(scaled(mk["val"], (1 - w["map"]["val"]) * bc + w["map"]["val"] * bv), mk["val"])
            fit_rows.append(fits)
            start_vol = w["map"]["val"][:, 0] > 0.5
            for name, x in hv.items():
                store[(liab, tk, name)] = x
                val_rows.append({"ticker": tk, "liability": liab, "hedge": name, **metrics(x),
                                 "cvar05_calm_start": float(cvar(x[~start_vol], 0.05)),
                                 "cvar05_volatile_start": float(cvar(x[start_vol], 0.05)) if start_vol.any() else np.nan})
            sm = pd.read_csv(Path(args.study_dir) / liab / f"{tk}_full_grid_800_epochs" / "sweep_metrics.csv")
            ref = sm[(sm.model == "spot_delta") & (sm.split == "val") & (sm.seed == 1234)].iloc[0]
            check_rows.append({"ticker": tk, "liability": liab, "delta_mean": float(hv["delta"].mean()),
                               "study_mean": float(ref.liability_offset_mean), "delta_cvar05": float(cvar(hv["delta"], 0.05)),
                               "study_cvar05": float(ref.liability_offset_cvar05)})
            print(f"[{time.time() - t0:5.0f}s] {tk} {liab}: blind beta {fits['blind_cvar50']:.3f}; MAP betas "
                  f"{fits['map_cvar50_calm']:.3f}/{fits['map_cvar50_volatile']:.3f}; val CVaR5 delta {cvar(hv['delta'], 0.05):+.4f} "
                  f"blind {cvar(hv['blind_cvar50'], 0.05):+.4f} map {cvar(hv['map_cvar50'], 0.05):+.4f}", flush=True)

    # pooled relative changes with a paired circular block bootstrap (block starts shared across underlyings)
    rng = np.random.default_rng(BOOT_SEED)
    n_val = {tk: len(store[("european_call", tk, "delta")]) for tk in TICKERS}
    U = rng.random((N_BOOT, int(np.ceil(max(n_val.values()) / BLOCK))))
    idx = {tk: [block_indices(U[b, :int(np.ceil(n / BLOCK))], n) for b in range(N_BOOT)] for tk, n in n_val.items()}
    rel = lambda x, y, a: (cvar(x, a) - cvar(y, a)) / abs(cvar(y, a))
    pooled, per_ticker = [], []
    for liab in LIABILITIES:
        for cand, base in COMPARISONS:
            for metric, a in (("cvar05", 0.05), ("cvar50", 0.5)):
                est = {tk: rel(store[(liab, tk, cand)], store[(liab, tk, base)], a) for tk in TICKERS}
                boots = np.mean([[rel(store[(liab, tk, cand)][i], store[(liab, tk, base)][i], a) for i in idx[tk]]
                                 for tk in TICKERS], axis=0)
                lo, hi = np.quantile(boots, [0.025, 0.975])
                v = float(np.mean(list(est.values())))
                pooled.append({"liability": liab, "candidate": cand, "baseline": base, "metric": metric,
                               "relative_change": v, "lo": float(lo), "hi": float(hi),
                               "tickers_improved": int(sum(e > 0 for e in est.values()))})
                per_ticker += [{"liability": liab, "candidate": cand, "baseline": base, "metric": metric, "ticker": tk,
                                "relative_change": float(e)} for tk, e in est.items()]
    pooled = pd.DataFrame(pooled)
    pd.DataFrame(regime_rows).to_csv(out / "regime_models.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(out / "fitted_hedges.csv", index=False)
    pd.DataFrame(val_rows).to_csv(out / "validation_metrics.csv", index=False)
    pd.DataFrame(per_ticker).to_csv(out / "relative_changes_by_ticker.csv", index=False)
    pd.DataFrame(check_rows).to_csv(out / "accounting_check.csv", index=False)
    pooled.to_csv(out / "pooled.csv", index=False)
    prim = pooled[(pooled.liability == "european_call") & (pooled.candidate == "map_cvar50") & (pooled.metric == "cvar05")].iloc[0]
    material = bool(prim.relative_change >= 0.02 and prim.lo > 0)
    save_json(run_manifest(experiment="d3_option_calibration", grid=[float(GRID[0]), float(GRID[-1]), 0.025], block=BLOCK,
                           n_boot=N_BOOT, boot_seed=BOOT_SEED, world=WORLD, primary=prim.to_dict(), material=material,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    write_summary(out, pooled, pd.DataFrame(fit_rows), pd.DataFrame(regime_rows), pd.DataFrame(check_rows), prim, material)
    print(f"primary V = {prim.relative_change:+.2%} [{prim.lo:+.2%}, {prim.hi:+.2%}] -> "
          f"{'MATERIAL' if material else 'SMALL'} decision value; done in {time.time() - t0:.0f}s")


def write_summary(out, pooled, fits, regimes, checks, prim, material) -> None:
    f = lambda v: f"{v:+.1%}"
    lines = ["# D3 calibration: volatility regimes and spot hedges of real options (train and validation only)", "",
             f"**Primary quantity** (European calls, CVaR50-fitted, MAP-conditioned vs blind scaled delta, validation CVaR5, "
             f"mean over 10 underlyings): **V = {f(prim.relative_change)} [{f(prim.lo)}, {f(prim.hi)}]**, "
             f"{prim.tickers_improved}/10 underlyings improved -> **{'material' if material else 'small'} decision value** "
             "(rule: material if V >= +2% and the interval excludes 0).", "",
             "Relative change of the candidate over its baseline on validation (2019-2021); higher = less risk. "
             "Pooled = mean over underlyings; 95% paired circular block bootstrap interval (block 20).", "",
             "| Liability | Candidate | Baseline | CVaR5 change | CVaR50 change | Underlyings improved (CVaR5) |",
             "|---|---|---|---|---|---|"]
    for (liab, cand, base), g in pooled.groupby(["liability", "candidate", "baseline"], sort=False):
        c5, c50 = g[g.metric == "cvar05"].iloc[0], g[g.metric == "cvar50"].iloc[0]
        lines.append(f"| {liab} | {cand} | {base} | {f(c5.relative_change)} [{f(c5.lo)}, {f(c5.hi)}] | "
                     f"{f(c50.relative_change)} [{f(c50.lo)}, {f(c50.hi)}] | {c5.tickers_improved}/10 |")
    lines += ["", "Fitted hedge ratios (CVaR50 fit on 2005-2018 episodes): blind beta; MAP betas calm / volatile.", "",
              "| Underlying | Liability | Blind | Calm | Volatile | Stakes ratio k_vol/k_calm |", "|---|---|---|---|---|---|"]
    kr = regimes.set_index("ticker").stakes_ratio
    for _, r in fits.iterrows():
        lines.append(f"| {r.ticker} | {r.liability} | {r.blind_cvar50:.3f} | {r.map_cvar50_calm:.3f} | "
                     f"{r.map_cvar50_volatile:.3f} | {kr[r.ticker]:.1f} |")
    worst = (checks.delta_mean - checks.study_mean).abs().max()
    lines += ["", f"Accounting check: the delta hedge reproduces the study's validation mean offset to within {worst:.1e} "
              "on every underlying and liability (accounting_check.csv)."]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
