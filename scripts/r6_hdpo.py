#!/usr/bin/env python
"""R6 learned baseline: a neural ordering policy trained by hindsight differentiable policy optimisation (HDPO; Alvo,
Russo & Kanoria 2023, arXiv:2306.11246): the lost-sales dynamics are simulated in PyTorch on historical demand paths and the total
cost is minimised by backpropagation through the simulator. One policy per (lead time, penalty), pooled over the 600
M5 series (units scaled by each series' burn-in mean), trained on the burn-in year, then run online with the R6
protocol (censored observation: the policy sees its own sales and stockout flags, not demand).
Inputs: on-hand and in-transit orders, the last 14 days' sales and stockout flags, weekday. Optional input: the regime
belief from our filter (belief-as-feature control). Protocol: docs/decision_log.md (R6 amendment for the learned
baseline).

Usage:  python scripts/r6_hdpo.py [--epochs 300]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import torch

import r6_lost_sales as R6

HIST = 14
OUT = ROOT / "results" / "r6"


class Policy(torch.nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_in, 64), torch.nn.ELU(), torch.nn.Linear(64, 64), torch.nn.ELU(),
                                       torch.nn.Linear(64, 1))

    def forward(self, x):
        return torch.nn.functional.softplus(self.net(x))[:, 0]


def features(onhand, pipe, sales_hist, so_hist, wd):
    """onhand (B,), pipe (B, L-1), sales_hist/so_hist (B, HIST), wd (B,) -> (B, F); quantities in burn-in-mean units."""
    oh = torch.nn.functional.one_hot(wd, 7).float()
    return torch.cat([onhand[:, None], pipe, sales_hist, so_hist, oh], 1)


def rollout(policy, D, W, L, p, train: bool):
    """D: (B, T) scaled demand; W: (B, T) weekdays. Differentiable lost-sales simulation. Returns mean cost per day."""
    B, T = D.shape
    onhand = torch.full((B,), float(L + 1))
    pipe = [torch.ones(B) for _ in range(L)]
    sales_hist = torch.ones(B, HIST)
    so_hist = torch.zeros(B, HIST)
    total = torch.zeros(B)
    for t in range(T):
        onhand = onhand + pipe.pop(0)
        x = features(onhand, torch.stack(pipe, 1) if L > 1 else torch.zeros(B, 0), sales_hist, so_hist, W[:, t])
        q = policy(x)
        pipe.append(q)
        d = D[:, t]
        s = torch.minimum(onhand, d)
        lost = d - s
        onhand = onhand - s
        total = total + R6.H * onhand + p * lost
        so = (d > s).float()
        sales_hist = torch.cat([sales_hist[:, 1:], s[:, None]], 1)
        so_hist = torch.cat([so_hist[:, 1:], so[:, None]], 1)
    return total / T


def train_policy(series, L, p, epochs, seed=0):
    torch.manual_seed(seed)
    D = torch.tensor(np.stack([s["d"][:R6.BURN] / max(s["d"][:R6.BURN].mean(), 1e-6) for s in series]), dtype=torch.float32)
    W = torch.tensor(np.stack([s["wday"][:R6.BURN] for s in series]), dtype=torch.long)
    pol = Policy(1 + (L - 1) + 2 * HIST + 7)
    opt = torch.optim.Adam(pol.parameters(), lr=3e-3)
    rng = np.random.default_rng(seed)
    best, best_state = np.inf, None
    for ep in range(epochs):
        # random 120-day windows of the burn-in year, all series
        st = int(rng.integers(0, R6.BURN - 120))
        loss = rollout(pol, D[:, st:st + 120], W[:, st:st + 120], L, p, True).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        if ep % 20 == 19 or ep == epochs - 1:
            with torch.no_grad():
                full = rollout(pol, D, W, L, p, False).mean().item()
            if full < best:
                best, best_state = full, {k: v.clone() for k, v in pol.state_dict().items()}
    pol.load_state_dict(best_state)
    return pol, best


def evaluate(pol, series, L, p):
    out = []
    with torch.no_grad():
        for s in series:
            d, w = s["d"].astype(float), s["wday"]
            mu = max(d[:R6.BURN].mean(), 1e-6)
            onhand = float(np.round(mu * (L + 1))); pipe = [float(np.round(mu))] * L
            sales_hist = list(d[R6.BURN - HIST:R6.BURN] / mu); so_hist = [0.0] * HIST
            cost = lost_tot = 0.0; zero = 0
            for t in range(R6.BURN, len(d)):
                onhand += pipe.pop(0)
                x = features(torch.tensor([onhand / mu], dtype=torch.float32),
                             torch.tensor([[v / mu for v in pipe]], dtype=torch.float32) if L > 1 else torch.zeros(1, 0),
                             torch.tensor([sales_hist], dtype=torch.float32), torch.tensor([so_hist], dtype=torch.float32),
                             torch.tensor([int(w[t])]))
                q = float(np.round(pol(x).item() * mu))
                pipe.append(q)
                dem = d[t]; s_ = min(onhand, dem)
                lost_tot += dem - s_; zero += onhand == 0
                onhand -= s_
                cost += R6.H * onhand + p * (dem - s_)
                sales_hist = sales_hist[1:] + [s_ / mu]; so_hist = so_hist[1:] + [float(dem > s_)]
            out.append({"cost": cost / mu, "zero_days": zero / max(1, len(d) - R6.BURN),
                        "fill": float(1 - lost_tot / max(d[R6.BURN:].sum(), 1))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    import r5_newsvendor_benchmark as R5
    series = [s for s in R5.load("m5") if len(s["d"]) >= R6.BURN + 365]
    leads, pens = (R6.LEADS, R6.PENALTIES) if not args.smoke else ((2,), (9,))
    if args.smoke:
        series = series[:8]
    rows = []
    t0 = time.time()
    for L in leads:
        for p in pens:
            pol, tr = train_policy(series, L, p, args.epochs if not args.smoke else 20)
            res = evaluate(pol, series, L, p)
            for r, s in zip(res, series):
                rows.append({"id": s["id"], "group": s.get("group", ""), "method": "hdpo", "L": L, "p": p, **r})
            print(f"[{time.time() - t0:6.0f}s] HDPO L={L} p={p}: training cost/day {tr:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("hdpo_smoke.csv" if args.smoke else "hdpo_runs.csv"), index=False)
    if args.smoke:
        print(df[["cost", "fill", "zero_days"]].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
