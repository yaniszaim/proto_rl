#!/usr/bin/env python
"""S8: are the explanations faithful and stable? (limitation L17; descriptive except S8-1). Protocol: the decision
log's S8 entry (frozen before any S8 run). A study with practitioners is not part of this; it needs ethics approval.

  orders   our newsvendor (R9's v2, unchanged), on the fresh panels at a critical ratio of 0.95. Each order is the
           Kaplan-Meier cr-quantile of a weighted mixture of past deviations (cases); the named cases are the 5 with
           the largest weight at or above the quantile (the tail that sets it). Deletion: drop them and recompute the
           order; against dropping 5 random cases (20 draws). Stability: Jaccard overlap of the named cases on
           consecutive days of a series. The order computation is observed through the quantile function R9 calls
           (a recording wrapper; nothing in R9 changes)
  lgbm     S6's LightGBM (censored pinball, v1) at the same ratio, in the closed loop up to day 400 of each series,
           explained by TreeSHAP (LightGBM's own pred_contrib): the 3 features with the largest |SHAP|; deletion sets
           them to their training mean, against 3 random features; stability on consecutive days
  robots   HalfCheetah, A5's labelled libraries and belief network (seeds 110-114), on states visited by the stakes
           blend in the hard world: the 5 cases with the largest blend-weighted similarity weight against the
           network's 5 inputs with the largest gradient x input; deleting them (weights renormalised; inputs set to
           their mean) against as many random ones; the change in action
  S8-1 (pre-registered): on both fresh panels, the median deletion ratio (named / random) of our orders is at least 5.

Usage:  python scripts/s8_explanations.py --part orders --panel m5_fresh_items
        python scripts/s8_explanations.py --part lgbm --panel m5_fresh_items
        python scripts/s8_explanations.py --part robots
        python scripts/s8_explanations.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

OUT = ROOT / "results" / "s8"
M_CASES, M_FEAT, N_SERIES = 5, 3, 60


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / max(1, len(a | b))


def part_orders(panel: str, smoke: bool) -> dict:
    import r5b_censored as B
    import r9_online_offsets as N
    import s6_ml_baselines as S6
    series = S6.load_panel(panel, smoke)[: 6 if smoke else N_SERIES]
    rec, orig = [], B.km_quantile

    def recording(vals, cfs, cr, w=None):
        dq = orig(vals, cfs, cr, w)
        if w is not None and len(vals) >= 2 * M_CASES:
            rec.append((np.asarray(vals, float).copy(), np.asarray(cfs).copy(), float(cr), np.asarray(w, float).copy(), dq))
        return dq
    B.km_quantile = recording
    try:
        N.run_level(series, 0.3, 4, True, True, cr=0.95, rule="stakes")
    finally:
        B.km_quantile = orig
    rng = np.random.default_rng(0)
    ratios, named_sets = [], []
    for vals, cfs, cr, w, dq in rec:
        if not np.isfinite(dq):
            named_sets.append(None)
            continue
        tail = np.nonzero(vals >= dq)[0]
        named = tail[np.argsort(-w[tail])[:M_CASES]] if len(tail) else np.argsort(-w)[:M_CASES]
        keep = np.setdiff1d(np.arange(len(vals)), named)
        d_named = abs(orig(vals[keep], cfs[keep], cr, w[keep] / w[keep].sum()) - dq)
        d_rand = []
        for _ in range(20):
            r = rng.choice(len(vals), M_CASES, replace=False)
            k2 = np.setdiff1d(np.arange(len(vals)), r)
            d_rand.append(abs(orig(vals[k2], cfs[k2], cr, w[k2] / w[k2].sum()) - dq))
        dr = np.nanmean(d_rand)
        if np.isfinite(d_named) and dr > 0:
            ratios.append(d_named / dr)
        named_sets.append(set(map(int, named)))
    stab = [jaccard(a, b) for a, b in zip(named_sets[:-1], named_sets[1:]) if a is not None and b is not None]
    res = {"panel": panel, "decisions": len(rec), "deletion_ratio_median": float(np.median(ratios)) if ratios else None,
           "deletion_ratio_mean": float(np.mean(ratios)) if ratios else None,
           "stability_jaccard_consecutive": float(np.mean(stab)) if stab else None}
    return res


def part_lgbm(panel: str, smoke: bool) -> dict:
    import s6_ml_baselines as S6
    from protorl.inventory.ml_forecasters import History, LGBMForecaster, lgbm_features
    series = S6.load_panel(panel, smoke)[: 8 if smoke else N_SERIES * 3]
    T0 = 150 if smoke else 400
    series = [s for s in series if len(s["x"]) > T0 + 30]
    model = LGBMForecaster(0.95, num_leaves=31, min_data=20 if smoke else 100, rounds=20 if smoke else 150)
    h = History(series, 60)
    for t in range(60, T0):                                     # the closed loop up to T0 (as S6)
        if (t - 60) % 28 == 0:
            model.fit(h, t)
        live = np.arange(len(series))
        q = np.maximum(model.predict(h, t, live), 0.0)
        for i in live:
            d = series[i]["x"][t]
            h.y[i, t], h.c[i, t] = min(d, q[i]), d >= q[i]
    model.fit(h, T0)
    ii, tt = np.nonzero(np.isfinite(h.y[:, 28:T0])); tt = tt + 28
    mean = np.nanmean(lgbm_features(h, ii, tt), axis=0)
    rng = np.random.default_rng(0)
    ratios, stab = [], []
    for i in range(len(series)):
        prev = None
        for t in range(T0, T0 + 28):
            X = lgbm_features(h, np.array([i]), np.array([t]))
            for s in range(i, i + 1):                         # the next day is filled from the true demand (explanation
                d = series[s]["x"][t]                         # only; no order depends on it)
                h.y[s, t], h.c[s, t] = d, False
            contrib = model.model.predict(X, pred_contrib=True)[0][:-1]
            top = np.argsort(-np.abs(contrib))[:M_FEAT]
            base = model.model.predict(X, raw_score=True)[0]
            Xd = X.copy(); Xd[0, top] = mean[top]
            d_named = abs(model.model.predict(Xd, raw_score=True)[0] - base)
            d_rand = []
            for _ in range(20):
                r = rng.choice(X.shape[1], M_FEAT, replace=False)
                Xr = X.copy(); Xr[0, r] = mean[r]
                d_rand.append(abs(model.model.predict(Xr, raw_score=True)[0] - base))
            if np.mean(d_rand) > 0:
                ratios.append(d_named / np.mean(d_rand))
            if prev is not None:
                stab.append(jaccard(prev, top))
            prev = top
    return {"panel": panel, "decisions": len(ratios), "deletion_ratio_median": float(np.median(ratios)),
            "deletion_ratio_mean": float(np.mean(ratios)), "stability_jaccard_consecutive": float(np.mean(stab))}


def part_robots(smoke: bool) -> dict:
    import torch
    import yaml
    from protorl.benchmarks.cheetah_switch import CheetahBatch, make_cheetah_tape
    from run_x3_cheetah import load_libraries
    from run_x3b_stakes_sweep import cfg_of, regret_stakes
    torch.set_num_threads(1)
    proto = yaml.safe_load((ROOT / "configs/a5/x3_protocol.yaml").read_text())
    cfg = cfg_of(proto, 10.0, (1.0, 8.0))
    if smoke:
        cfg = cfg.replace(horizon=40)
    k = np.asarray(regret_stakes((1.0, 8.0)))
    rng = np.random.default_rng(0)
    out = {"siw_cases": [], "network_inputs": []}
    for seed in ((110,) if smoke else (110, 111, 112, 113, 114)):
        libs = load_libraries(seed, str(ROOT / "results/a5/x3"))
        net = torch.load(ROOT / f"results/a5/x3c/models/mlp_belief_s{seed}.pt", weights_only=False)
        tape = make_cheetah_tape(cfg, 2 if smoke else 20, seed=70000 + seed)
        batch = CheetahBatch(cfg, tape.n)
        obs = batch.reset(tape.reset_seeds, tape.z[0])
        states = []
        for t in range(cfg.horizon):
            batch.z = tape.z[t].copy()
            bk = batch.b * k
            c = (bk / bk.sum(1, keepdims=True))[:, :1]
            with torch.no_grad():
                o = torch.as_tensor(obs, dtype=torch.float32)
                a = (c * libs[0](o).numpy() + (1 - c) * libs[1](o).numpy())
            if t % 10 == 0:
                states.append((obs.copy(), batch.b.copy()))
            batch.step(np.clip(a, -1, 1), tape.eps[t], None, fixed=True)
            obs = batch.obs
        O = np.concatenate([s for s, _ in states]); Bel = np.concatenate([b for _, b in states])
        with torch.no_grad():
            o = torch.as_tensor(O, dtype=torch.float32)
            W = [lib.weights(o).numpy() for lib in libs]                          # (n, K) each
            U = [(lib.a_max * torch.tanh(lib.theta)).numpy() for lib in libs]     # (K, A)
        bk = Bel * k
        c = bk / bk.sum(1, keepdims=True)
        for n in range(len(O)):
            contrib = np.concatenate([c[n, i] * W[i][n] for i in range(2)])       # blend-weighted case weights
            a0 = sum(c[n, i] * W[i][n] @ U[i] for i in range(2))

            def act_without(idx):
                a = 0.0
                for i in range(2):
                    w = W[i][n].copy()
                    K_ = len(w)
                    w[[j - i * K_ for j in idx if i * K_ <= j < (i + 1) * K_]] = 0.0
                    a = a + c[n, i] * (w / max(w.sum(), 1e-12)) @ U[i]
                return a
            named = np.argsort(-contrib)[:M_CASES]
            d_named = np.linalg.norm(act_without(named) - a0)
            d_rand = np.mean([np.linalg.norm(act_without(rng.choice(len(contrib), M_CASES, replace=False)) - a0) for _ in range(20)])
            if d_rand > 0:
                out["siw_cases"].append(d_named / d_rand)
        x = torch.tensor(np.c_[O, Bel[:, :1]], dtype=torch.float32, requires_grad=True)
        y = net(x)
        g = torch.autograd.grad(y.pow(2).sum(), x)[0].numpy()
        xin = x.detach().numpy()
        gxi = np.abs(g * (xin - xin.mean(0)))
        mean = xin.mean(0)
        with torch.no_grad():
            a0 = net(torch.as_tensor(xin, dtype=torch.float32)).numpy()
            for n in range(len(xin)):
                top = np.argsort(-gxi[n])[:M_CASES]
                xd = xin[n].copy(); xd[top] = mean[top]
                d_named = np.linalg.norm(net(torch.as_tensor(xd[None], dtype=torch.float32)).numpy()[0] - a0[n])
                d_rand = []
                for _ in range(20):
                    r = rng.choice(xin.shape[1], M_CASES, replace=False)
                    xr = xin[n].copy(); xr[r] = mean[r]
                    d_rand.append(np.linalg.norm(net(torch.as_tensor(xr[None], dtype=torch.float32)).numpy()[0] - a0[n]))
                if np.mean(d_rand) > 0:
                    out["network_inputs"].append(d_named / np.mean(d_rand))
    return {k_: {"median_ratio": float(np.median(v)), "mean_ratio": float(np.mean(v)), "n": len(v)} for k_, v in out.items()}


def grade() -> None:
    res = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    orders = [v for k_, v in res.items() if k_.startswith("orders_")]
    ok = bool(len(orders) == 2 and all((v.get("deletion_ratio_median") or 0) >= 5 for v in orders))
    lines = ["# S8: faithfulness and stability of the explanations", "",
             f"**Pre-registered:** S8-1 (median deletion ratio of our orders >= 5 on both fresh panels): {'✓' if ok else '✗'}", ""]
    lines += [f"- {k_}: {json.dumps(v)}" for k_, v in res.items()]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("orders", "lgbm", "robots"))
    ap.add_argument("--panel", default="m5_fresh_items")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    global OUT
    if a.smoke:
        OUT = ROOT / "results" / "s8_smoke"
    OUT.mkdir(parents=True, exist_ok=True)
    if a.grade:
        grade()
        return
    if a.part == "orders":
        r, name = part_orders(a.panel, a.smoke), f"orders_{a.panel}"
    elif a.part == "lgbm":
        r, name = part_lgbm(a.panel, a.smoke), f"lgbm_{a.panel}"
    else:
        r, name = part_robots(a.smoke), "robots"
    tmp = OUT / f"{name}.tmp"
    tmp.write_text(json.dumps(r, indent=1, default=float))
    tmp.replace(OUT / f"{name}.json")
    print(json.dumps(r, default=float))


if __name__ == "__main__":
    main()
