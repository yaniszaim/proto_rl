"""The empirical ProtoHedge study's real option panel, with A5's volatility regimes attached (stage D3).

Each episode follows one listed call for 20 trading days (21 observations: spot, call price, call delta, call vega,
implied vol). The liability is a short at-the-money call struck at the initial spot; the hedger may trade the spot and
the listed call. Accounting is the study's world (`RealWorld_Spot_ATM_Torch`) with the study's settings.

Regimes are A5's: per underlying, a 2-state Gaussian HMM on CRSP daily log returns, fitted on 2005-2018 only, read
through the causal filter. The belief at a decision step is P(volatile | returns up to and including that day).

All inputs are licensed (WRDS) or derived from licensed data. They are read from outside the repository, and nothing
derived from them may be committed except aggregate statistics.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..filters.hmm import GaussianHMM
from .deephedging_bridge import deephedging_module

TICKERS = ["AAPL", "IWM", "NVDA", "QQQ", "SPY", "TLT", "XLE", "XLF", "XLK", "XLV"]
TRAIN_START, TRAIN_END = "2005-01-01", "2018-12-31"
PANEL_DIR = Path.home() / "deephedging/Data/NEW_PANEL_DECISION_V2"
CRSP_DIR = Path.home() / "deephedging/Data/NEW DATA"
STUDY_DIR = Path.home() / "deephedging/.deephedging_real_runs/submission_rerun_scientific_v4"
LOCAL_RUNS = Path.home() / "deephedging/.deephedging_real_runs"          # per-episode outputs stay here, never in git
# The study's training worlds are built through its runner's merged default config, which sets dt = 0.02; its saved
# models were then scored in worlds built directly from the class default dt = 1/252. dt only scales the time-left
# feature, so the scored models saw time left 5 times smaller than in training (decision log, 2026-10-24). D3 uses the
# training value everywhere.
STUDY_DT = 0.02
WORLD_KWARGS = dict(seed=1234, normalize=True, hedge_mode="step", position_bounds=True,
                    trade_bounds={"lbnd_as": -1.0, "ubnd_as": 1.0, "lbnd_av": -1.0, "ubnd_av": 1.0},
                    cumulative_bounds={"lbnd_delta_s": -1.0, "ubnd_delta_s": 1.0, "lbnd_delta_v": -1.0, "ubnd_delta_v": 1.0})


def load_returns(crsp_dir: Path, ticker: str) -> pd.Series:
    """A5's daily split-adjusted CRSP log returns (see scripts/run_i5_regime_reanalysis.py)."""
    scripts = Path(__file__).resolve().parents[3] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from run_i5_regime_reanalysis import load_returns as _load
    return _load(Path(crsp_dir), ticker)


def regime_model(ticker: str, crsp_dir: Path = CRSP_DIR) -> tuple[GaussianHMM, pd.Series]:
    """A5's HMM for one underlying, and the causal daily belief P(volatile | returns up to that day)."""
    r = load_returns(crsp_dir, ticker)
    r = r[r.index >= pd.Timestamp(TRAIN_START)]
    hmm = GaussianHMM.fit(r[r.index <= pd.Timestamp(TRAIN_END)].values, R=2, n_init=10, seed=0)
    return hmm, pd.Series(hmm.filter(r.values)[:, 1], index=r.index)


def episode_beliefs(ticker: str, p_day: pd.Series, panel_dir: Path = PANEL_DIR) -> np.ndarray:
    """Belief at each decision step of every episode, shape (n_episodes, 20)."""
    cp = pd.read_csv(panel_dir / "contract_paths" / f"{ticker}_contract_paths.csv", usecols=["episode_index", "step", "date"],
                     parse_dates=["date"])
    n_ep = np.load(episode_path(ticker, panel_dir), mmap_mode="r").shape[0]
    P = np.full((n_ep, 21), np.nan)
    P[cp.episode_index.values, cp.step.values] = p_day.values[p_day.index.searchsorted(cp.date.values, side="right") - 1]
    if not np.isfinite(P).all():
        raise ValueError(f"{ticker}: an episode date has no belief")
    return P[:, :20]


def episode_path(ticker: str, panel_dir: Path = PANEL_DIR) -> Path:
    return panel_dir / "episodes" / f"{ticker}_training_paths.npy"


def splits(ticker: str, panel_dir: Path = PANEL_DIR) -> dict[str, np.ndarray]:
    """The study's fixed chronological split (train to 2018, validation 2019-2021, test 2022-2024)."""
    z = np.load(panel_dir / "episodes" / f"{ticker}_chronological_splits.npz")
    return {s: np.asarray(z[s]) for s in ("train", "val", "test")}


def make_world(ticker: str, idx: np.ndarray, liability: str = "european_call", belief: np.ndarray | None = None,
               panel_dir: Path = PANEL_DIR, dt: float = STUDY_DT):
    """The study's real-data world on episodes `idx` (its training dt by default); with `belief` (n_episodes, 20), a
    per-step feature 'belief'."""
    sweep, world_mod = deephedging_module("real_data_sweep_torch"), deephedging_module("world_real_torch")
    cfg = sweep.world_cfg(data_path=episode_path(ticker, panel_dir), indices=idx, liability_type=liability, **WORLD_KWARGS)
    w = world_mod.RealWorld_Spot_ATM_Torch({**cfg, "dt": dt})
    if belief is not None:
        w.data.features.per_step["belief"] = np.asarray(belief[idx], dtype=np.float32)
    return w
