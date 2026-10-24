#!/usr/bin/env python
"""Experiment I5 (A5): does ProtoHedge's advantage over Deep Hedging depend on the market regime?

Protocol pre-registered in docs/decision_log.md (2026-10-21, I5) before any regime-conditional
number was computed:
  * per underlying, a 2-state Gaussian HMM on daily log returns (split-adjusted CRSP prices),
    fitted on 2005-2018 only (the study's training period); "volatile" = higher-variance state;
  * each test episode (2022-2024) is labelled by the causal filtered probability of the volatile
    state on its start date (volatile if > 0.5);
  * outcome: the study's paired per-episode liability offsets (higher is better), candidate minus
    Deep Hedging, metric per seed then averaged: mean difference and CVaR5 difference per regime,
    and the volatile-minus-calm contrast;
  * paired circular block bootstrap in time order (block 20, 2000 replicates), per underlying and
    pooled (average over underlyings, same block draws).

Data policy: the inputs are licensed (WRDS CRSP/OptionMetrics) or derived from them. They are read
from their original location outside the repository; only aggregate statistics are written.

Usage:  python scripts/run_i5_regime_reanalysis.py [--runs-dir ...] [--crsp-dir ...]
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

from protorl.filters.hmm import GaussianHMM
from protorl.utils import run_manifest, save_json

TICKERS = ["AAPL", "IWM", "NVDA", "QQQ", "SPY", "TLT", "XLE", "XLF", "XLK", "XLV"]
LIABILITIES = ["european_call", "asian_call"]
SELECTIONS = {"best_screened_proto_mean": "selected by validation mean",
              "best_screened_proto_cvar05": "selected by validation CVaR5"}
TRAIN_START, TRAIN_END = "2005-01-01", "2018-12-31"
BLOCK, N_BOOT, SEED = 20, 2000, 20261021


def cvar05(v: np.ndarray) -> float:
    k = max(1, int(np.ceil(0.05 * len(v))))
    return float(np.sort(v)[:k].mean())


def regime_metrics(cand: np.ndarray, bench: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """[mean diff calm, mean diff volatile, CVaR5 diff calm, CVaR5 diff volatile]; per seed, then averaged."""
    out = np.zeros(4)
    for s in range(cand.shape[0]):
        for j, m in enumerate((~vol, vol)):
            c, b = cand[s, m], bench[s, m]
            out[j] += c.mean() - b.mean()
            out[2 + j] += cvar05(c) - cvar05(b)
    return out / cand.shape[0]


def block_indices(u: np.ndarray, n: int) -> np.ndarray:
    """Circular block bootstrap indices from uniform block starts u (shared across underlyings)."""
    starts = np.floor(u * n).astype(int)
    idx = (starts[:, None] + np.arange(BLOCK)[None]).ravel() % n
    return idx[:n]


def load_returns(crsp_dir: Path, ticker: str) -> pd.Series:
    """Daily split-adjusted log price returns. Legacy CRSP files carry FACPR (blank = no event,
    positive at splits: P_t (1 + FACPR_t) / P_{t-1}); CIZ files carry a multiplicative DlyFacPrc
    (1 = no event). A negative CRSP price is a bid/ask midpoint, so absolute values are used."""
    d = pd.read_csv(crsp_dir / f"{ticker}_crsp.csv")
    if "DlyCalDt" in d:
        d = d.rename(columns={"DlyCalDt": "date", "DlyPrc": "PRC"})
        factor = d["DlyFacPrc"].fillna(1.0)
    else:
        factor = 1.0 + d["FACPR"].fillna(0.0)
    d = d.assign(date=pd.to_datetime(d["date"]), factor=factor).dropna(subset=["PRC"]).sort_values("date")
    d = d.drop_duplicates("date", keep="last")
    d = d[d.date <= pd.Timestamp("2024-12-31")]
    p = d.PRC.abs().values
    r = np.log(p[1:] * d.factor.values[1:] / p[:-1])
    return pd.Series(r, index=d.date.values[1:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(Path.home() / "deephedging/.deephedging_real_runs/submission_rerun_scientific_v4"))
    ap.add_argument("--crsp-dir", default=str(Path.home() / "deephedging/Data/NEW DATA"))
    ap.add_argument("--out", default=str(ROOT / "results" / "i5"), help="output folder (e.g. for a rerun on rescored outcomes)")
    args = ap.parse_args()
    runs, crsp = Path(args.runs_dir), Path(args.crsp_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    labels, regimes = [], {}
    for tk in TICKERS:
        r = load_returns(crsp, tk)
        r = r[r.index >= pd.Timestamp(TRAIN_START)]
        train = r[r.index <= pd.Timestamp(TRAIN_END)]
        hmm = GaussianHMM.fit(train.values, R=2, n_init=10, seed=0)
        p_vol = pd.Series(hmm.filter(r.values)[:, 1], index=r.index)
        regimes[tk] = p_vol
        labels.append({"ticker": tk, "train_days": len(train), "calm_vol_annual": float(np.sqrt(252 * hmm.var[0])),
                       "volatile_vol_annual": float(np.sqrt(252 * hmm.var[1])), "stay_calm": float(hmm.A[0, 0]),
                       "stay_volatile": float(hmm.A[1, 1]),
                       "train_share_volatile": float((hmm.filter(train.values)[:, 1] > 0.5).mean())})
        print(f"{tk}: calm {labels[-1]['calm_vol_annual']:.1%}/yr, volatile {labels[-1]['volatile_vol_annual']:.1%}/yr", flush=True)

    U = rng.random((N_BOOT, 1000))                  # block-start uniforms shared by every underlying
    rows, boot_store = [], {}
    for liab in LIABILITIES:
        for tk in TICKERS:
            d = runs / liab / f"{tk}_full_grid_800_epochs"
            meta = pd.read_csv(d / "fixed_episode_metadata.csv", usecols=["split", "split_episode_index", "start_date"],
                               parse_dates=["start_date"])
            test = meta[meta.split == "test"].sort_values("split_episode_index")
            p = regimes[tk]
            pos = p.index.searchsorted(test.start_date.values, side="right") - 1   # last trading day <= start date
            vol = p.values[pos] > 0.5
            z = np.load(d / "paired_test_liability_offsets.npz")
            for sel in SELECTIONS:
                cand, bench = z[f"{sel}__candidate__by_seed"], z[f"{sel}__benchmark__by_seed"]
                n = cand.shape[1]
                assert n == len(test), (tk, liab, n, len(test))
                est = regime_metrics(cand, bench, vol)
                boots = np.empty((N_BOOT, 4))
                nb = int(np.ceil(n / BLOCK))
                for b in range(N_BOOT):
                    idx = block_indices(U[b, :nb], n)
                    boots[b] = regime_metrics(cand[:, idx], bench[:, idx], vol[idx])
                boot_store[(liab, tk, sel)] = boots
                for k, metric in enumerate(["mean_difference", "cvar05_difference"]):
                    e = est[2 * k: 2 * k + 2]
                    bb = boots[:, 2 * k: 2 * k + 2]
                    con = bb[:, 1] - bb[:, 0]
                    rows.append({"liability": liab, "ticker": tk, "selection": sel, "metric": metric,
                                 "n_test": n, "n_volatile": int(vol.sum()), "calm": e[0], "volatile": e[1],
                                 "calm_lo": np.quantile(bb[:, 0], 0.025), "calm_hi": np.quantile(bb[:, 0], 0.975),
                                 "volatile_lo": np.quantile(bb[:, 1], 0.025), "volatile_hi": np.quantile(bb[:, 1], 0.975),
                                 "contrast": e[1] - e[0], "contrast_lo": np.quantile(con, 0.025),
                                 "contrast_hi": np.quantile(con, 0.975)})
            print(f"  {liab} {tk}: {vol.sum()}/{len(vol)} test episodes volatile", flush=True)
    res = pd.DataFrame(rows)

    pooled = []
    for liab in LIABILITIES:
        for sel in SELECTIONS:
            B = np.mean([boot_store[(liab, tk, sel)] for tk in TICKERS], axis=0)
            sub = res[(res.liability == liab) & (res.selection == sel)]
            for k, metric in enumerate(["mean_difference", "cvar05_difference"]):
                s = sub[sub.metric == metric]
                con = B[:, 2 * k + 1] - B[:, 2 * k]
                lo, hi = np.quantile(con, [0.025, 0.975])
                pooled.append({"liability": liab, "selection": sel, "metric": metric, "calm": s.calm.mean(),
                               "volatile": s.volatile.mean(), "calm_lo": np.quantile(B[:, 2 * k], 0.025),
                               "calm_hi": np.quantile(B[:, 2 * k], 0.975),
                               "volatile_lo": np.quantile(B[:, 2 * k + 1], 0.025),
                               "volatile_hi": np.quantile(B[:, 2 * k + 1], 0.975),
                               "contrast": s.volatile.mean() - s.calm.mean(), "contrast_lo": lo, "contrast_hi": hi,
                               "clear_dependence": bool(lo > 0 or hi < 0),
                               "tickers_volatile_better": int((s.contrast > 0).sum())})
    pooled = pd.DataFrame(pooled)
    pd.DataFrame(labels).to_csv(out / "regime_models.csv", index=False)
    res.to_csv(out / "regime_conditional.csv", index=False)
    pooled.to_csv(out / "pooled.csv", index=False)
    plot(res, pooled, out / "regime_advantage.png")
    save_json(run_manifest(experiment="I5", runs_dir=str(runs.name), block=BLOCK, n_boot=N_BOOT, seed=SEED,
                           train=[TRAIN_START, TRAIN_END], wall_seconds=time.time() - t0), out / "manifest.json")
    write_summary(out, pd.DataFrame(labels), res, pooled)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


def plot(res: pd.DataFrame, pooled: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    calm_c, vol_c = "#2a78d6", "#eb6834"
    sel, metric = "best_screened_proto_mean", "cvar05_difference"
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.0), sharex=True, facecolor=surface)
    for ax, liab in zip(axes, LIABILITIES):
        s = res[(res.liability == liab) & (res.selection == sel) & (res.metric == metric)].set_index("ticker")
        pl = pooled[(pooled.liability == liab) & (pooled.selection == sel) & (pooled.metric == metric)].iloc[0]
        names = TICKERS + ["Pooled"]
        y = np.arange(len(names))[::-1].astype(float)
        for off, reg, col in ((0.14, "calm", calm_c), (-0.14, "volatile", vol_c)):
            est = [s.loc[t, reg] for t in TICKERS] + [pl[reg]]
            lo = [s.loc[t, f"{reg}_lo"] for t in TICKERS] + [pl[f"{reg}_lo"]]
            hi = [s.loc[t, f"{reg}_hi"] for t in TICKERS] + [pl[f"{reg}_hi"]]
            ax.hlines(y + off, lo, hi, color=col, lw=1.5)
            ax.plot(est, y + off, "o", color=col, ms=5.5, mec=surface, mew=1.2, label=reg)
        ax.axvline(0, color=ink2, lw=0.8)
        ax.axhline(0.5, color=grid, lw=0.8)
        ax.set_yticks(y, names, fontsize=8.5, color=ink2)
        ax.set_facecolor(surface)
        ax.set_title("European call" if liab == "european_call" else "Asian call", loc="left", fontsize=9.5, color=ink)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.tick_params(colors=ink2, labelsize=8.5, length=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.supxlabel("CVaR5 of the liability offset, ProtoHedge minus Deep Hedging (higher = ProtoHedge better)",
                  fontsize=8.5, color=ink2)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(handles, ["calm at episode start", "volatile at episode start"], loc="upper right",
               bbox_to_anchor=(0.99, 0.905), ncol=2, frameon=False, fontsize=8.5, labelcolor=ink2)
    fig.text(0.01, 0.97, "ProtoHedge's tail-risk advantage over Deep Hedging, by market regime (test years 2022–2024)",
             fontsize=10.5, color=ink, ha="left", va="top")
    fig.text(0.01, 0.925, "Regimes from a 2-state HMM fitted on 2005–2018 returns, filtered causally; 95% block-bootstrap "
             "intervals. Model selected by validation mean.", fontsize=8, color=ink2, ha="left", va="top")
    fig.savefig(path, dpi=180, facecolor=surface)
    plt.close(fig)


def write_summary(out: Path, labels: pd.DataFrame, res: pd.DataFrame, pooled: pd.DataFrame) -> None:
    lines = ["# I5 (A5) real-data regime reanalysis", "",
             "Protocol pre-registered in `docs/decision_log.md` (2026-10-21). Inputs are licensed and stay outside the "
             "repository; this folder holds aggregates only.", "",
             "## Regime models (2-state HMM, 2005–2018 daily log returns)", "",
             "| Underlying | Calm vol (annual) | Volatile vol (annual) | P(stay calm) | P(stay volatile) | Share volatile (train) |",
             "|---|---|---|---|---|---|"]
    for _, r in labels.iterrows():
        lines.append(f"| {r.ticker} | {r.calm_vol_annual:.1%} | {r.volatile_vol_annual:.1%} | {r.stay_calm:.3f} | "
                     f"{r.stay_volatile:.3f} | {r.train_share_volatile:.0%} |")
    lines += ["", "## Pooled over the 10 underlyings (average of per-underlying statistics; 95% block-bootstrap intervals)", "",
              "| Liability | Model selection | Metric | Calm | Volatile | Volatile − calm | Clear dependence? | Underlyings with volatile > calm |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in pooled.iterrows():
        lines.append(f"| {r.liability} | {SELECTIONS[r.selection]} | {r.metric} | {r.calm:+.4f} [{r.calm_lo:+.4f}, {r.calm_hi:+.4f}] | "
                     f"{r.volatile:+.4f} [{r.volatile_lo:+.4f}, {r.volatile_hi:+.4f}] | {r.contrast:+.4f} "
                     f"[{r.contrast_lo:+.4f}, {r.contrast_hi:+.4f}] | {'yes' if r.clear_dependence else 'no'} | "
                     f"{r.tickers_volatile_better}/10 |")
    lines += ["", "Positive differences mean ProtoHedge is better (higher offset, or a less negative tail).", "",
              "## Per underlying: CVaR5 difference, model selected by validation mean", "",
              "| Liability | Underlying | Volatile episodes | Calm | Volatile | Volatile − calm |", "|---|---|---|---|---|---|"]
    s = res[(res.selection == "best_screened_proto_mean") & (res.metric == "cvar05_difference")]
    for _, r in s.iterrows():
        lines.append(f"| {r.liability} | {r.ticker} | {r.n_volatile}/{r.n_test} | {r.calm:+.4f} | {r.volatile:+.4f} | "
                     f"{r.contrast:+.4f} [{r.contrast_lo:+.4f}, {r.contrast_hi:+.4f}] |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
