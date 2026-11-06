#!/usr/bin/env python
"""R3: real-data hedging on the researcher's corrected panel (schema v3): fix the hedgers, then compare
regime-aware ProtoHedge with the strongest hedgers.  Protocol: docs/decision_log.md (2026-11-06, R3 pre-registration).

Accounting reproduces the corrected world (deephedging moveable prototypes copy/world_real_torch.py and gym_torch.py):
prices normalised by the initial spot; the liability is the fixed listed call, so the claim balance is premium minus
the terminal option value; the position held after trading at step t earns the CRSP total-return gain
S_t * RET_{t+1}; every trade costs 2 bp of the spot, and the final position is liquidated at the same rate.
    net = premium - terminal_value + sum_t h_t g_t - sum_t c_t |h_t - h_{t-1}| - c_T |h_{T-1}|

Hedgers (spot only): analytic delta, mv (least-squares minimum variance in (delta, delta*tau, 1)) and mv_regime;
learned dh / dh_belief (3 x 20 softplus network), proto / proto_belief (static ProtoHedge, 100 cases) and
proto_regime (one 100-case library per volatility regime, combined by SIW's stakes weights). Training recipes:
study (raw gains), dn (drift-neutral gains), res (dn + position = mv + learned correction, L2 penalty).

Data policy: inputs are licensed (WRDS). Per-episode outputs and models stay outside the repository
(~/deephedging/.deephedging_real_runs/protorl_r3); results/r3/ receives aggregates only.

Usage:  python scripts/run_r3_hedging.py [--workers 5] [--smoke] [--grade]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PANEL = ROOT / "deephedging moveable prototypes copy" / "Data" / "CORRECTED_PANEL"
RUN_DIR = Path.home() / "deephedging" / ".deephedging_real_runs" / "protorl_r3"
OUT = ROOT / "results" / "r3"
TICKERS = ["SPY", "QQQ", "IWM", "XLF"]
SEEDS = [1234, 2025, 31415, 27182]
SPLIT_STARTS = {"val": "2016-01-01", "analysis": "2019-01-01", "calibration": "2022-01-01", "test": "2025-01-01"}
SPLITS = ["train", "val", "analysis", "calibration", "test"]
COST_S, LAMBDA, LR, EPOCHS, BATCH, K, BOUND, RES_PENALTY = 0.0002, 19.0, 1e-3, 110, 64, 100, 5.0, 0.01
FAMILIES = ["dh", "dh_belief", "proto", "proto_belief", "proto_regime"]
RECIPES = ["study", "dn", "res"]
ANALYTIC = ["delta", "mv", "mv_regime"]
N_BOOT, BLOCK, BOOT_SEED = 5000, 20, 20261106


# ----------------------------------------------------------------------------------------------- data
def load(ticker: str) -> dict:
    z = np.load(PANEL / "episodes" / f"{ticker}_contract_episodes_v3.npz")
    if str(np.asarray(z["hedge_return_source"]).item()) != "crsp_total_return":
        raise ValueError(f"{ticker}: hedge gains are not CRSP total returns")
    S = z["spot"].astype(np.float64)
    scale = np.maximum(np.abs(S[:, :1]), 1e-8)
    d = {"S": S / scale, "g": z["hedge_gain"].astype(np.float64) / scale, "delta": z["option_delta"].astype(np.float64),
         "iv": z["ivol"].astype(np.float64), "K": z["strike"].astype(np.float64) / scale[:, 0],
         "payoff": (z["premium"].astype(np.float64) - z["terminal_liability"].astype(np.float64)) / scale[:, 0],
         "dates": z["dates"]}
    d["cost"] = COST_S * np.abs(d["S"][:, :-1])
    d["tcost"] = COST_S * np.abs(d["S"][:, -1])
    d["ret"] = d["g"] / d["S"][:, :-1]
    d["tau"] = np.broadcast_to((20 - np.arange(20)) / 20.0, d["g"].shape).copy()
    return d


def split_indices(d: dict) -> dict:
    d0 = pd.to_datetime(d["dates"][:, 0], unit="D")
    d1 = pd.to_datetime(d["dates"][:, -1], unit="D")
    b = [pd.Timestamp(SPLIT_STARTS[k]) for k in ("val", "analysis", "calibration", "test")]
    cond = {"train": d1 < b[0], "val": (d0 >= b[0]) & (d1 < b[1]), "analysis": (d0 >= b[1]) & (d1 < b[2]),
            "calibration": (d0 >= b[2]) & (d1 < b[3]), "test": d0 >= b[3]}
    return {k: np.where(np.asarray(v))[0] for k, v in cond.items()}


def net_gain(h: np.ndarray, d: dict, idx: np.ndarray, gains: np.ndarray | None = None) -> np.ndarray:
    g = d["g"][idx] if gains is None else gains
    trades = np.diff(h, axis=1, prepend=0.0)
    return d["payoff"][idx] + (h * g).sum(1) - (np.abs(trades) * d["cost"][idx]).sum(1) - np.abs(h[:, -1]) * d["tcost"][idx]


def regime_beliefs(ticker: str, d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Volatility HMM (A5/D3) on CRSP daily total returns before 2016; causal belief at every decision step."""
    from protorl.filters.hmm import GaussianHMM
    cs = pd.read_csv(PANEL / "clean_spot" / f"{ticker}_clean_spot_v3.csv", parse_dates=["date"])
    first = pd.to_datetime(d["dates"][:, 0].min(), unit="D")
    r = cs[(cs.date >= first)].set_index("date").total_return.astype(float)
    r = np.log1p(r)
    fit = r[r.index < pd.Timestamp(SPLIT_STARTS["val"])]
    hmm = GaussianHMM.fit(fit.values, R=2, n_init=10, seed=0)
    p = pd.Series(hmm.filter(r.values)[:, 1], index=r.index)
    when = pd.to_datetime(d["dates"][:, :20].ravel(), unit="D")
    i = p.index.searchsorted(when, side="right") - 1
    if (i < 0).any():
        raise ValueError(f"{ticker}: a decision date precedes the return series")
    return p.values[i].reshape(-1, 20), np.asarray(hmm.var, float)


def mv_features(d: dict, idx: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    D, tau = d["delta"][idx], d["tau"][idx]
    phi = np.stack([D, D * tau, np.ones_like(D)], -1)
    if w is not None:                                         # w: weight on the volatile regime, (n, 20)
        phi = np.concatenate([phi * (1 - w)[..., None], phi * w[..., None]], -1)
    return phi


def fit_mv(d: dict, idx: np.ndarray, phi: np.ndarray) -> np.ndarray:
    X = (phi * d["g"][idx][..., None]).sum(1)
    return np.linalg.lstsq(np.c_[X, np.ones(len(X))], -d["payoff"][idx], rcond=None)[0][:-1]


def stakes_weight(b: np.ndarray, var: np.ndarray) -> np.ndarray:
    return b * var[1] / ((1 - b) * var[0] + b * var[1])


def prepare(ticker: str) -> dict:
    d = load(ticker)
    sp = split_indices(d)
    belief, var = regime_beliefs(ticker, d)
    c = stakes_weight(belief, var)
    tr = sp["train"]
    w_mv = fit_mv(d, tr, mv_features(d, tr))
    w_mvr = fit_mv(d, tr, mv_features(d, tr, c[tr]))
    all_idx = np.arange(len(d["payoff"]))
    d.update(belief=belief, var=var, c=c, splits=sp,
             h_delta=np.clip(d["delta"], -BOUND, BOUND),
             h_mv=np.clip(mv_features(d, all_idx) @ w_mv, -BOUND, BOUND),
             h_mvr=np.clip(mv_features(d, all_idx, c) @ w_mvr, -BOUND, BOUND),
             mu=float(d["ret"][tr].mean()), w_mv=w_mv, w_mvr=w_mvr)
    return d


# ----------------------------------------------------------------------------------------------- learning
def static_features(d: dict, belief: bool) -> np.ndarray:
    cols = [d["delta"], np.log(d["S"][:, :20] / d["K"][:, None]), d["tau"], d["iv"]]
    if belief:
        cols.append(d["belief"])
    return np.stack(cols, -1)                                 # (n, 20, F)


def train_task(family: str, recipe: str, ticker: str, seed: int, epochs: int) -> dict:
    import torch
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances_argmin_min
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = prepare(ticker)
    sp = d["splits"]
    use_belief = family.endswith("_belief")
    Xs = static_features(d, use_belief)                       # (n, 20, F)
    # states visited by the analytic delta hedge on training episodes: (previous position, static features)
    tr = sp["train"]
    prev = np.concatenate([np.zeros((len(tr), 1)), d["h_delta"][tr][:, :-1]], 1)
    states = np.concatenate([prev[..., None], Xs[tr]], -1).reshape(-1, Xs.shape[-1] + 1)
    mean, std = states.mean(0), states.std(0) + 1e-8
    gains_dn = d["S"][:, :20] * (d["ret"] - d["mu"])
    G = d["g"] if recipe == "study" else gains_dn             # training and checkpoint-selection gains
    hmv = d["h_mv"] if recipe == "res" else np.zeros_like(d["h_mv"])

    def medoids(z: np.ndarray, k: int) -> np.ndarray:
        with threadpool_limits(limits=1):
            km = KMeans(n_clusters=k, random_state=int(seed), n_init="auto").fit(z)
            out = [z[km.labels_ == c][pairwise_distances_argmin_min(km.cluster_centers_[c:c + 1], z[km.labels_ == c])[0][0]]
                   for c in range(k) if (km.labels_ == c).any()]
        return np.stack(out)

    class Proto(torch.nn.Module):
        def __init__(self, cases_std: np.ndarray, init_actions: np.ndarray):
            super().__init__()
            self.register_buffer("cases", torch.tensor(cases_std, dtype=torch.float32))
            self.u = torch.nn.Parameter(torch.tensor(init_actions, dtype=torch.float32))
            d2 = ((cases_std[:, None] - cases_std[None]) ** 2).sum(-1)
            self.log_temp = torch.nn.Parameter(torch.tensor(float(np.log(np.median(d2[d2 > 0]))), dtype=torch.float32))

        def forward(self, z):
            d2 = ((z[:, None, :] - self.cases[None]) ** 2).sum(-1)
            w = torch.softmax(-d2 / self.log_temp.exp(), dim=1)
            return (w * self.u).sum(1), w

    class MLP(torch.nn.Module):
        def __init__(self, f: int):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Linear(f, 20), torch.nn.Softplus(), torch.nn.Linear(20, 20),
                                           torch.nn.Softplus(), torch.nn.Linear(20, 20), torch.nn.Softplus(),
                                           torch.nn.Linear(20, 1))
            if recipe == "res":
                torch.nn.init.zeros_(self.net[-1].weight)
                torch.nn.init.zeros_(self.net[-1].bias)

        def forward(self, z):
            return self.net(z)[:, 0], None

    zs = (states - mean) / std
    case_info = {}
    if family.startswith("proto"):
        def library(mask):
            cz = medoids(zs[mask], K)
            act = cz[:, 1] * std[1] + mean[1]                 # the delta hedge's position there (= listed delta)
            return Proto(cz, np.zeros(len(cz)) if recipe == "res" else act), cz
        if family == "proto_regime":
            bmask = (d["belief"][tr].reshape(-1) > 0.5)
            lib_calm, cz0 = library(~bmask)
            lib_vol, cz1 = library(bmask)
            policy = torch.nn.ModuleList([lib_calm, lib_vol])
            case_info = {"calm_cases": cz0 * std + mean, "volatile_cases": cz1 * std + mean}
        else:
            policy, cz = library(np.ones(len(zs), bool))
            case_info = {"cases": cz * std + mean}
    else:
        policy = MLP(states.shape[1])
    y = torch.nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam(list(policy.parameters()) + [y], lr=LR)
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    mean_t, std_t = T(mean), T(std)

    def rollout(idx: np.ndarray, gains: np.ndarray, weights_out: bool = False):
        xs, c, hm = T(Xs[idx]), T(d["c"][idx]), T(hmv[idx])
        h_prev = torch.zeros(len(idx))
        H, Wt = [], []
        for t in range(20):
            z = (torch.cat([h_prev[:, None], xs[:, t]], 1) - mean_t) / std_t
            if family == "proto_regime":
                a0, w0 = policy[0](z)
                a1, w1 = policy[1](z)
                raw = (1 - c[:, t]) * a0 + c[:, t] * a1
                w = torch.cat([(1 - c[:, t])[:, None] * w0, c[:, t][:, None] * w1], 1)
            else:
                raw, w = policy(z)
            h = hm[:, t] + BOUND * torch.tanh(raw / BOUND)
            H.append(h)
            if weights_out and w is not None:
                Wt.append(w)
            h_prev = h
        H = torch.stack(H, 1)
        trades = H - torch.cat([torch.zeros(len(idx), 1), H[:, :-1]], 1)
        net = T(d["payoff"][idx]) + (H * T(gains[idx])).sum(1) - (trades.abs() * T(d["cost"][idx])).sum(1) \
            - H[:, -1].abs() * T(d["tcost"][idx])
        return net, H, (torch.stack(Wt, 1) if Wt else None)

    def objective(net, H, idx):
        u = (1 + LAMBDA) * torch.minimum(net - y, torch.tensor(0.0)) + y
        loss = -u.mean()
        if recipe == "res":
            loss = loss + RES_PENALTY * ((H - T(d["h_mv"][idx])) ** 2).mean()
        return loss

    def val_score() -> float:
        with torch.no_grad():
            net, H, _ = rollout(sp["val"], G)
            u = (1 + LAMBDA) * torch.minimum(net - y, torch.tensor(0.0)) + y
            # the OCE at its best y for this sample = CVaR5 of the validation net gains
            k = max(1, int(np.ceil(0.05 * len(net))))
            return float(torch.sort(net).values[:k].mean())

    t0 = time.time()
    best, best_state, best_epoch = -np.inf, None, -1
    for ep in range(epochs):
        perm = rng.permutation(tr)
        for s in range(0, len(perm), BATCH):
            idx = perm[s:s + BATCH]
            net, H, _ = rollout(idx, G)
            loss = objective(net, H, idx)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + [y], 1.0)
            opt.step()
        v = val_score()
        if v > best:
            best, best_epoch = v, ep
            best_state = {k: t.detach().clone() for k, t in policy.state_dict().items()}
    policy.load_state_dict(best_state)
    rd = RUN_DIR / ticker
    (rd / "episodes").mkdir(parents=True, exist_ok=True)
    (rd / "models").mkdir(parents=True, exist_ok=True)
    row = {"family": family, "recipe": recipe, "ticker": ticker, "seed": seed, "best_epoch": best_epoch,
           "train_secs": time.time() - t0, "val_cvar05_selection_gains": best}
    with torch.no_grad():
        for s in SPLITS:
            net, H, W = rollout(sp[s], d["g"], weights_out=family.startswith("proto"))
            x = net.numpy().astype(float)
            np.save(rd / "episodes" / f"{family}_{recipe}_s{seed}_{s}.npy", x)
            if s in ("analysis", "calibration", "test"):
                Hn = H.numpy()
                row.update({f"{s}_mean": x.mean(), f"{s}_cvar05": cvar(x, 0.05), f"{s}_cvar50": cvar(x, 0.5),
                            f"{s}_std": x.std(), f"{s}_pos_over_delta": float(Hn.mean() / d["delta"][sp[s]].mean()),
                            f"{s}_turnover": float(np.abs(np.diff(Hn, axis=1, prepend=0.0)).sum(1).mean())})
                if W is not None:
                    Wn = W.numpy()
                    row[f"{s}_effective_cases"] = float((1.0 / (Wn ** 2).sum(-1)).mean())
                    if family == "proto_regime":
                        row[f"{s}_weight_volatile_library"] = float(Wn[..., Wn.shape[-1] // 2:].sum(-1).mean())
    torch.save({"state": policy.state_dict(), "mean": mean, "std": std, **case_info}, rd / "models" / f"{family}_{recipe}_s{seed}.pt")
    return row


def cvar(x: np.ndarray, a: float) -> float:
    k = max(1, int(np.ceil(a * len(x))))
    return float(np.sort(x)[:k].mean())


def analytic_task(ticker: str) -> list[dict]:
    d = prepare(ticker)
    rd = RUN_DIR / ticker / "episodes"
    rd.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, h in (("delta", d["h_delta"]), ("mv", d["h_mv"]), ("mv_regime", d["h_mvr"])):
        row = {"family": name, "recipe": "analytic", "ticker": ticker, "seed": 0}
        for s in SPLITS:
            idx = d["splits"][s]
            x = net_gain(h[idx], d, idx)
            np.save(rd / f"{name}_analytic_s0_{s}.npy", x)
            if s in ("analysis", "calibration", "test"):
                row.update({f"{s}_mean": x.mean(), f"{s}_cvar05": cvar(x, 0.05), f"{s}_cvar50": cvar(x, 0.5), f"{s}_std": x.std()})
        rows.append(row)
    unhedged = {s: net_gain(np.zeros((len(d["splits"][s]), 20)), d, d["splits"][s]) for s in SPLITS}
    rows.append({"family": "unhedged", "recipe": "analytic", "ticker": ticker, "seed": 0,
                 **{f"{s}_cvar05": cvar(unhedged[s], 0.05) for s in ("analysis", "calibration", "test")}})
    rows.append({"family": "_info", "recipe": "", "ticker": ticker, "seed": 0, "mu_daily": d["mu"],
                 "var_calm": d["var"][0], "var_volatile": d["var"][1],
                 "n": json.dumps({s: int(len(v)) for s, v in d["splits"].items()}),
                 "mv_coef": json.dumps([float(v) for v in d["w_mv"]]),
                 "train_belief_volatile": float((d["belief"][d["splits"]["train"]] > 0.5).mean())})
    return rows


# ----------------------------------------------------------------------------------------------- gate
def gate() -> dict:
    """Independent check of the accounting against the corrected world's own tensors (run in a subprocess)."""
    import subprocess
    code = r'''
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1])
from world_real_torch import RealWorld_Spot_ATM_Torch
out = {}
for tk in ["SPY", "QQQ", "IWM", "XLF"]:
    w = RealWorld_Spot_ATM_Torch({"data_path": f"{sys.argv[1]}/Data/CORRECTED_PANEL/episodes/{tk}_contract_episodes_v3.npz"})
    m, f = w.data.market, w.data.features.per_step
    h = np.clip(np.asarray(f["call_delta"], float), -5, 5)
    tr = np.diff(h, axis=1, prepend=0.0)
    net = np.asarray(m["payoff"], float).ravel() + (h * np.asarray(m["hedges"], float)[..., 0]).sum(1) \
        - (np.abs(tr) * np.asarray(m["cost"], float)[..., 0]).sum(1) - np.abs(h[:, -1]) * np.asarray(m["terminal_cost"], float).ravel()
    out[tk] = net.tolist()
print(json.dumps(out))
'''
    copy = str(ROOT / "deephedging moveable prototypes copy")
    res = subprocess.run([sys.executable, "-c", code, copy], capture_output=True, text=True, cwd=copy)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-2000:])
    theirs = json.loads(res.stdout.strip().splitlines()[-1])
    report = {}
    for tk in TICKERS:
        d = load(tk)
        idx = np.arange(len(d["payoff"]))
        mine = net_gain(np.clip(d["delta"], -BOUND, BOUND), d, idx)
        report[tk] = float(np.max(np.abs(mine - np.asarray(theirs[tk]))))
    return report


# ----------------------------------------------------------------------------------------------- grading
def load_x(fam: str, rec: str, tk: str, seed: int, split: str) -> np.ndarray:
    return np.load(RUN_DIR / tk / "episodes" / f"{fam}_{rec}_s{seed}_{split}.npy")


def window(fam: str, rec: str, tk: str, seeds, splits) -> np.ndarray:
    return np.stack([np.concatenate([load_x(fam, rec, tk, s, sp) for sp in splits]) for s in seeds])


def pooled_change(cand, base, splits, rng_u):
    """Mean over tickers of the relative change in seed-averaged CVaR5; paired moving-block bootstrap."""
    est, boots = [], []
    for tk in TICKERS:
        A = window(*cand[:2], tk, cand[2], splits)
        B = window(*base[:2], tk, base[2], splits)
        f = lambda X: np.mean([cvar(x, 0.05) for x in X])
        est.append((f(A) - f(B)) / abs(f(B)))
        n = A.shape[1]
        nb = int(np.ceil(n / BLOCK))
        bt = []
        for u in rng_u:
            starts = np.floor(u[:nb] * (n - BLOCK + 1)).astype(int)
            idx = (starts[:, None] + np.arange(BLOCK)[None]).ravel()[:n]
            bt.append((f(A[:, idx]) - f(B[:, idx])) / abs(f(B[:, idx])))
        boots.append(bt)
    b = np.mean(boots, 0)
    return float(np.mean(est)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)), est


def grade(runs: pd.DataFrame) -> None:
    learned = runs[runs.recipe.isin(RECIPES)]
    sel = learned.groupby(["family", "recipe"]).analysis_cvar05.mean().unstack()
    chosen = {}
    order = {r: i for i, r in enumerate(RECIPES)}
    for fam, r in sel.iterrows():
        best = r.max()
        ok = [rec for rec in RECIPES if r[rec] >= best - 0.005 * abs(best)]
        chosen[fam] = min(ok, key=order.get)
    rng = np.random.default_rng(BOOT_SEED)
    U = rng.random((N_BOOT, 64))
    S = lambda f: (f, chosen[f], SEEDS)
    A = lambda f: (f, "analytic", [0])
    comps = {"P1_proto_selected_vs_study": (S("proto"), ("proto", "study", SEEDS)),
             "P2_proto_regime_vs_dh": (S("proto_regime"), S("dh")),
             "P3_proto_regime_vs_mv": (S("proto_regime"), A("mv")),
             "x_proto_regime_vs_proto": (S("proto_regime"), S("proto")),
             "x_proto_regime_vs_delta": (S("proto_regime"), A("delta")),
             "x_proto_vs_mv": (S("proto"), A("mv")),
             "x_dh_vs_mv": (S("dh"), A("mv")),
             "x_dh_selected_vs_study": (S("dh"), ("dh", "study", SEEDS)),
             "x_proto_belief_vs_proto": (S("proto_belief"), S("proto")),
             "x_dh_belief_vs_dh": (S("dh_belief"), S("dh")),
             "x_mv_regime_vs_mv": (A("mv_regime"), A("mv")),
             "x_mv_vs_delta": (A("mv"), A("delta")),
             "x_proto_regime_vs_proto_regime_study": (S("proto_regime"), ("proto_regime", "study", SEEDS))}
    rows = []
    for name, (c, b) in comps.items():
        for wname, splits in (("2022_2025", ["calibration", "test"]), ("2025", ["test"]), ("analysis", ["analysis"])):
            est, lo, hi, per = pooled_change(c, b, splits, U)
            rows.append({"comparison": name, "window": wname, "candidate": f"{c[0]}/{c[1]}", "baseline": f"{b[0]}/{b[1]}",
                         "change": est, "lo": lo, "hi": hi, "tickers_better": int(sum(e > 0 for e in per)),
                         **{f"{tk}": e for tk, e in zip(TICKERS, per)}})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    g = lambda n: comp[(comp.comparison == n) & (comp.window == "2022_2025")].iloc[0]
    checks = [("P1_fix_improves_proto", g("P1_proto_selected_vs_study").lo > 0, g("P1_proto_selected_vs_study")),
              ("P2_proto_regime_noninferior_to_dh", g("P2_proto_regime_vs_dh").lo > -0.05, g("P2_proto_regime_vs_dh")),
              ("P3_proto_regime_noninferior_to_mv", g("P3_proto_regime_vs_mv").lo > -0.05, g("P3_proto_regime_vs_mv"))]
    pd.DataFrame([{"id": i, "pass": bool(p), "detail": f"{r.change:+.1%} [{r.lo:+.1%}, {r.hi:+.1%}], {r.tickers_better}/4"}
                  for i, p, r in checks]).to_csv(OUT / "predictions_check.csv", index=False)
    write_summary(runs, sel, chosen, comp, checks)


def write_summary(runs, sel, chosen, comp, checks) -> None:
    f = lambda v: f"{v:+.1%}"
    lines = ["# R3: real-data hedging on the corrected panel (SPY, QQQ, IWM, XLF)", "",
             f"**Pre-registered:** {sum(bool(p) for _, p, _ in checks)}/3 checks hold (confirmation window 2022 to Aug 2025).", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    for i, p, r in checks:
        lines.append(f"| {i} | {'✓' if p else '✗'} | {f(r.change)} [{f(r.lo)}, {f(r.hi)}], {r.tickers_better}/4 tickers |")
    lines += ["", "Recipe selection on the analysis window (2019-2021), pooled CVaR5 (mean over tickers and seeds; higher = less risk):", "",
              "| Family | study | dn | res | chosen |", "|---|---|---|---|---|"]
    for fam, r in sel.iterrows():
        lines.append(f"| {fam} | {r['study']:+.4f} | {r['dn']:+.4f} | {r['res']:+.4f} | {chosen[fam]} |")
    lines += ["", "Comparisons (relative change in seed-averaged CVaR5, mean over tickers; 95% paired moving-block bootstrap):", "",
              "| Comparison | Window | Change | Interval | Tickers better |", "|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.comparison} | {r.window} | {f(r.change)} | [{f(r.lo)}, {f(r.hi)}] | {r.tickers_better}/4 |")
    tab = runs.groupby(["family", "recipe"])[[c for c in runs.columns if c.endswith(("_cvar05", "_mean"))]].mean()
    lines += ["", "Means over tickers and seeds:", "", "```", tab.round(4).to_string(), "```"]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--grade", action="store_true", help="grade from saved outputs only")
    ap.add_argument("--gate-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.gate_only or not args.grade:
        rep = gate()
        print("accounting gate (max |difference| vs the corrected world):", rep, flush=True)
        if max(rep.values()) > 1e-6:
            raise SystemExit("accounting gate failed")
        (OUT / "gate.json").write_text(json.dumps(rep, indent=2))
        if args.gate_only:
            return
    runs_path = OUT / "runs.csv"
    if not args.grade:
        epochs = 3 if args.smoke else EPOCHS
        fams, recs, tks, seeds = (["proto_regime", "dh"], ["res"], ["SPY"], SEEDS[:1]) if args.smoke else (FAMILIES, RECIPES, TICKERS, SEEDS)
        done = pd.read_csv(runs_path) if runs_path.exists() and not args.smoke else pd.DataFrame()
        have = set(map(tuple, done[["family", "recipe", "ticker", "seed"]].astype(str).values)) if len(done) else set()
        rows = [r for _, r in done.iterrows()] if len(done) else []
        rows = [dict(r) for r in rows]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {}
            for tk in tks:
                if ("delta", "analytic", tk, "0") not in have:
                    futs[pool.submit(analytic_task, tk)] = ("analytic", tk)
                for fam in fams:
                    for rec in recs:
                        for s in seeds:
                            if (fam, rec, tk, str(s)) not in have:
                                futs[pool.submit(train_task, fam, rec, tk, s, epochs)] = (fam, rec, tk, s)
            for fu in as_completed(futs):
                res = fu.result()
                rows += res if isinstance(res, list) else [res]
                if not args.smoke:
                    pd.DataFrame(rows).to_csv(runs_path, index=False)
                tag = futs[fu]
                msg = "" if isinstance(res, list) else f" val CVaR5 {res['val_cvar05_selection_gains']:+.4f}, epoch {res['best_epoch']}, {res['train_secs']:.0f}s"
                print(f"[{time.time() - t0:6.0f}s] {tag} done{msg}", flush=True)
        if args.smoke:                                       # never print scores beyond validation in a smoke run
            keep = ["family", "recipe", "ticker", "seed", "best_epoch", "train_secs", "val_cvar05_selection_gains"]
            print(pd.DataFrame(rows).reindex(columns=keep).to_string())
            return
    runs = pd.read_csv(runs_path)
    runs = runs[runs.family != "_info"]
    grade(runs)
    from protorl.utils import run_manifest, save_json
    save_json(run_manifest(experiment="r3_hedging", tickers=TICKERS, seeds=SEEDS, families=FAMILIES, recipes=RECIPES,
                           epochs=EPOCHS, K=K, lam=LAMBDA, wall_seconds=time.time() - t0), OUT / "manifest.json")
    print((OUT / "SUMMARY.md").read_text())


if __name__ == "__main__":
    main()
