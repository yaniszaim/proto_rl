"""X10: ProtoHedge's world interface on the researcher's corrected SPY panel (schema v3), for the original TensorFlow
code (protohedge-main, unchanged).

Each episode is 20 trading days with a short listed at-the-money call (about 30 days to expiry at the start), hedged
in SPY only, as ProtoHedge's Black-Scholes world hedges with the spot only. Accounting is R3's (the panel's own world),
expressed in ProtoHedge's gym form:
  - prices are normalised by the episode's first spot (S0 = 1);
  - payoff = (premium - terminal value of the listed call) / S0: the call is sold at its first quoted price and its
    value at the end of the episode is paid (mark to market, or intrinsic value at expiry);
  - hedges_t = sum_{u >= t} g_u / S0: the CRSP total-return gain of one share held from step t to the end of the episode
    (g_u = S_u * RET_{u+1}: price change plus dividends);
  - cost_t = 2 bp of the spot per share traded (ProtoHedge's own cost_s = 0.0002).
The gym's gains, payoff + sum_t a_t hedges_t - sum_t |a_t| cost_t, then equal R3's net gain without its terminal
liquidation cost (checked path by path in scripts/x10_spy_data.py, to 1e-16). Features follow ProtoHedge's
Black-Scholes world: price (the normalised spot), time_left (in years of 252 trading days), plus spot, ivol and the
listed call's price, delta and vega (not used by the default agents).

The panel is licensed (WRDS: OptionMetrics, CRSP). Nothing built here is written to the repository.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PANEL = ROOT / "deephedging moveable prototypes copy" / "Data" / "CORRECTED_PANEL"
COST_S = 0.0002
DT = 1.0 / 252.0
BOUND = 5.0
SPLITS = {"train": (None, "2016-01-01"), "val": ("2016-01-01", "2019-01-01"), "test": ("2019-01-01", None)}


def load_panel(ticker: str = "SPY") -> dict:
    """The contract episodes, normalised as R3's loader does (scripts/run_r3_hedging.py, load)."""
    f = PANEL / "episodes" / f"{ticker}_contract_episodes_v3.npz"
    z = np.load(f, allow_pickle=False)
    if str(np.asarray(z["hedge_return_source"]).item()) != "crsp_total_return":
        raise ValueError(f"{ticker}: hedge gains are not CRSP total returns")
    S = z["spot"].astype(np.float64)
    scale = np.maximum(np.abs(S[:, :1]), 1e-8)
    return {"S": S / scale, "g": z["hedge_gain"].astype(np.float64) / scale,
            "payoff": (z["premium"].astype(np.float64) - z["terminal_liability"].astype(np.float64)) / scale[:, 0],
            "ivol": z["ivol"].astype(np.float64), "call_price": z["option_price"].astype(np.float64) / scale,
            "call_delta": z["option_delta"].astype(np.float64),
            "call_vega": z["option_vega"].astype(np.float64) / scale,
            "dates": z["dates"].astype(np.int64), "md5": hashlib.md5(f.read_bytes()).hexdigest()}


def split_index(dates: np.ndarray, split: str) -> np.ndarray:
    """Episodes wholly inside the split's dates (start on or after its first day, end before its last): episodes that
    straddle a boundary are dropped, so no training or validation episode overlaps the test window."""
    lo, hi = SPLITS[split]
    d0 = pd.to_datetime(dates[:, 0], unit="D")
    d1 = pd.to_datetime(dates[:, -1], unit="D")
    ok = np.ones(len(dates), bool)
    if lo is not None:
        ok &= d0 >= pd.Timestamp(lo)
    if hi is not None:
        ok &= d1 < pd.Timestamp(hi)
    return np.where(ok)[0]


class SPYWorld:
    """The attributes of protohedge-main's SimpleWorld_Spot_ATM that its gym, trainer, agents and the authors' prototype
    extraction read, built from one split of the panel (one hedging instrument: the spot)."""

    def __init__(self, split: str, ticker: str = "SPY", panel: dict | None = None):
        from deephedging.base import DIM_DUMMY, dh_dtype, pdct, tf_dict
        import tensorflow as tf
        p = load_panel(ticker) if panel is None else panel
        idx = split_index(p["dates"], split)
        self.split, self.ticker, self.index = split, ticker, idx
        self.tf_dtype, self.np_dtype = dh_dtype, dh_dtype.as_numpy_dtype()
        nSamples, nSteps = len(idx), 20
        dt = lambda x: np.asarray(x, dtype=self.np_dtype)
        S = p["S"][idx]
        g = p["g"][idx]
        hedges = np.cumsum(g[:, ::-1], axis=1)[:, ::-1][:, :, None]
        cost = (COST_S * np.abs(S[:, :nSteps]))[:, :, None]
        ubnd = np.full((nSamples, nSteps, 1), BOUND)
        lbnd = np.full((nSamples, nSteps, 1), -BOUND)
        time_left = np.linspace(float(nSteps), 1.0, nSteps)[None, :].repeat(nSamples, 0) * DT
        payoff = p["payoff"][idx]
        self.data = pdct()
        self.data.market = pdct(hedges=dt(hedges), cost=dt(cost), ubnd_a=dt(ubnd), lbnd_a=dt(lbnd), payoff=dt(payoff))
        self.data.features = pdct(
            per_step=pdct(cost=dt(cost), price=dt(S[:, :nSteps]), ubnd_a=dt(ubnd), lbnd_a=dt(lbnd),
                          time_left=dt(time_left), sqrt_time_left=dt(np.sqrt(time_left)), spot=dt(S[:, :nSteps]),
                          ivol=dt(p["ivol"][idx]), call_price=dt(p["call_price"][idx]),
                          call_delta=dt(p["call_delta"][idx]), call_vega=dt(p["call_vega"][idx])),
            per_path=pdct())
        self.data.features.per_path[DIM_DUMMY] = dt(payoff * 0.0)[:, None]
        for k, v in list(self.data.market.items()) + list(self.data.features.per_step.items()):
            assert np.isfinite(v).all(), (split, k)
        self.tf_data = tf_dict(features=self.data.features, market=self.data.market, dtype=self.tf_dtype)
        self.details = pdct(spot_all=dt(S), dates=p["dates"][idx])
        self.sample_weights = np.full((nSamples, 1), 1.0 / nSamples, dtype=self.np_dtype)
        self.tf_sample_weights = tf.constant(self.sample_weights, dtype=self.tf_dtype)
        self.sample_weights = self.sample_weights.reshape((nSamples,))
        self.tf_y = tf.zeros((nSamples,), dtype=self.tf_dtype)
        self.nSteps, self.nSamples, self.nInst, self.dt = nSteps, nSamples, 1, DT
        self.timeline = np.cumsum(np.linspace(0.0, nSteps, nSteps + 1, endpoint=True, dtype=np.float32)) * DT
        self.inst_names = ["spot"]
        self.unique_id = hashlib.md5(f"SPYWorld|{ticker}|{split}|{p['md5']}|{COST_S}|{DT}|{BOUND}".encode()).hexdigest()

    def clone(self, *a, **k):
        raise NotImplementedError("SPYWorld has fixed splits; build each split explicitly")
