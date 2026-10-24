#!/usr/bin/env python
"""D3 calibration on real data: does knowing the stock-bond correlation regime improve a cross-hedge?

A short at-the-money 20-trading-day call on SPY is hedged with TLT (the hedger trades TLT only; prices normalised to 1
at each episode start; trade-to-terminal P&L; 2 bp costs), on episodes starting every trading day. The minimum-variance
cross-hedge holds h_t = Delta_BS(S_t) * rho_t * sigma_S / sigma_T units of TLT, with causal trailing 63-day volatilities;
the strategies differ only in the correlation rho_t they use:
  regime-blind      the 2005-2018 correlation (constant)
  volatility HMM    2-state Gaussian HMM on daily return pairs fitted on 2005-2018 (it splits by volatility)
  correlation HMM   2-state HMM whose states differ only in the correlation, fitted on 2005-2018
  trailing          the trailing 63-day realised correlation (model-free, adaptive)
  look-ahead        the episode's own realised correlation (not implementable; upper reference)
  no hedge
Beliefs are causal (the HMM's prediction from returns up to the previous day).
Data: CRSP daily prices (licensed; read locally from outside the repository); only aggregates are written.

Usage:  python scripts/d3_calibration.py [--crsp-dir ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.stats import norm

from protorl.filters.hmm import MultiGaussianHMM
from protorl.utils import run_manifest, save_json
from run_i5_regime_reanalysis import load_returns

H, COST, WIN = 20, 0.0002, 63
PERIODS = {"train 2005-2018": ("2005", "2018"), "validation 2019-2021": ("2019", "2021"), "test 2022-2024": ("2022", "2024")}


def cvar(x, a):
    k = max(1, int(np.ceil(a * len(x))))
    return float(np.sort(x)[:k].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crsp-dir", default=str(Path.home() / "deephedging/Data/NEW DATA"))
    args = ap.parse_args()
    out = ROOT / "results" / "d3_calibration"
    out.mkdir(parents=True, exist_ok=True)
    D = Path(args.crsp_dir)
    df = pd.concat([load_returns(D, "SPY").rename("spy"), load_returns(D, "TLT").rename("tlt")], axis=1).dropna()
    r = df.values
    train = df.loc["2005":"2018"].values
    vol_hmm = MultiGaussianHMM.fit(train, R=2, n_init=10, seed=0)
    cor_hmm = MultiGaussianHMM.fit(train, R=2, n_init=10, seed=0, correlation_only=True)
    rho_blind = float(np.corrcoef(train.T)[0, 1])
    b_vol, b_cor = vol_hmm.predict(r), cor_hmm.predict(r)                # causal beliefs before each day
    rho_vol = b_vol @ vol_hmm.corr()
    rho_cor = b_cor @ cor_hmm.corr()
    s = pd.DataFrame(r, index=df.index, columns=["spy", "tlt"])
    rho_trail = s.spy.rolling(WIN).corr(s.tlt).shift(1).values          # up to the previous day
    vol_s = s.spy.rolling(WIN).std().shift(1).values
    vol_t = s.tlt.rolling(WIN).std().shift(1).values
    S = np.exp(np.cumsum(r[:, 0])); T = np.exp(np.cumsum(r[:, 1]))     # price index levels (day close after return)
    dates = df.index
    rows = []
    for name, (a, b) in PERIODS.items():
        starts = np.where((dates >= pd.Timestamp(a)) & (dates <= pd.Timestamp(f"{b}-12-31")))[0]
        starts = starts[(starts >= WIN + 1) & (starts + H < len(dates))]
        res = {k: [] for k in ("regime-blind", "volatility HMM", "correlation HMM", "trailing", "look-ahead", "no hedge")}
        for i in starts:
            sp, tp = S[i:i + H + 1] / S[i], T[i:i + H + 1] / T[i]     # normalised paths, day 0 = episode start
            payoff = -max(sp[-1] - 1.0, 0.0)
            j = np.arange(i, i + H)                                     # decision days (beliefs use returns before day j+1)
            sig_ann = vol_s[j] * np.sqrt(252)
            tau = (H - np.arange(H)) / 252
            d1 = (np.log(sp[:-1]) + 0.5 * sig_ann ** 2 * tau) / (sig_ann * np.sqrt(tau))
            delta = norm.cdf(d1)
            ratio = delta * (vol_s[j] / vol_t[j]) * (sp[:-1] / tp[:-1])
            ep_rho = np.corrcoef(r[i + 1:i + H + 1].T)[0, 1]
            for k, rho in (("regime-blind", rho_blind), ("volatility HMM", rho_vol[j + 1]), ("correlation HMM", rho_cor[j + 1]),
                           ("trailing", rho_trail[j + 1]), ("look-ahead", ep_rho), ("no hedge", 0.0)):
                # The short call loses about Delta * dS; the minimum-variance TLT position replicating +Delta * dS is
                # h = Delta * rho * (sigma_S / sigma_T) * (S / T): short TLT when stocks and bonds move oppositely.
                pos = ratio * rho
                trades = np.diff(np.r_[0.0, pos])
                pnl = (pos * np.diff(tp)).sum()
                cost = (np.abs(trades) * COST * tp[:-1]).sum()
                res[k].append(payoff + pnl - cost)
        for k, v in res.items():
            v = np.asarray(v)
            rows.append({"period": name, "strategy": k, "episodes": len(v), "mean": v.mean(), "cvar50": cvar(v, 0.5),
                         "cvar05": cvar(v, 0.05)})
    df_out = pd.DataFrame(rows)
    df_out.to_csv(out / "calibration.csv", index=False)
    yearly = pd.DataFrame({"rho_trailing": pd.Series(rho_trail, index=dates).groupby(dates.year).mean(),
                           "belief_corr_hmm_high": pd.Series(b_cor[:, 1], index=dates).groupby(dates.year).mean(),
                           "belief_vol_hmm_calm": pd.Series(b_vol[:, 1], index=dates).groupby(dates.year).mean()})
    yearly.to_csv(out / "yearly_signals.csv")
    save_json(run_manifest(experiment="d3_calibration", rho_blind=rho_blind, vol_hmm_corr=vol_hmm.corr().tolist(),
                           vol_hmm_vols=np.sqrt(252 * np.stack([np.diag(c) for c in vol_hmm.cov])).tolist(),
                           cor_hmm_corr=cor_hmm.corr().tolist(), cor_hmm_stay=np.diag(cor_hmm.A).tolist()), out / "manifest.json")
    for name in PERIODS:
        d = df_out[df_out.period == name].set_index("strategy")
        base = d.loc["regime-blind"]
        print(f"\n{name} ({int(base.episodes)} episodes)")
        for k, v in d.iterrows():
            print(f"  {k:16s} CVaR5 {v.cvar05:+.4f} ({(v.cvar05 - base.cvar05) / abs(base.cvar05):+6.1%} vs blind)  "
                  f"CVaR50 {v.cvar50:+.4f} ({(v.cvar50 - base.cvar50) / abs(base.cvar50):+6.1%})  mean {v['mean']:+.4f}")


if __name__ == "__main__":
    main()
