#!/usr/bin/env python
"""S5: R12's frozen censored newsvendor on series no experiment has scored. Protocol: the decision log's S5 entry.

R12's five panels had all been used before at a critical ratio of 0.7, and its hypothesis came from R10's Rossmann
trend (limitation L10). S5 reruns R12 unchanged (method, baselines, tuning protocols, checks, grading) on two panels
built from the M5 series no earlier experiment touched:
  m5_fresh_items       item x store series, R5's eligibility (mean of the 730 days before 2014 in [3, 30) 'mid' or
                       [0.5, 3) 'low', longest run of zeros <= 14 days); 300 + 300 sampled with seed 3 from those
                       outside R4's calibration items, R5's 600, and every item x state that R9 sampled
  m5_fresh_item_state  item x state aggregates, R9's eligibility (60-day burn-in mean in [3, 300)); 600 sampled with
                       seed 4 from those outside R9's 600 and containing none of R4's or R5's item x store series
The M5 store x department aggregates (R9) contain every item, so no M5 series is independent of everything seen; the
fresh panels avoid every scored series and every scored aggregate of the same item and state.
Runs reuse r12_high_service.py's functions with its loader and output folder pointed at these panels; nothing in R12's
script is changed.

Usage:  python scripts/s5_fresh_panel.py --build                 (panels and their exclusion record)
        python scripts/s5_fresh_panel.py --check                 (R12's look-ahead and censoring checks, fresh panels)
        python scripts/s5_fresh_panel.py --dataset m5_fresh_items --cr 0.95 --ours --variant k4 --alpha 0.3
        python scripts/s5_fresh_panel.py --dataset m5_fresh_items --cr 0.95 --baselines
        python scripts/s5_fresh_panel.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import r12_high_service as R12

OUT = ROOT / "results" / "s5"
PANELS = ("m5_fresh_items", "m5_fresh_item_state")


@lru_cache(maxsize=1)
def m5_raw():
    import r4_inventory_calibration as Cal
    cal = pd.read_csv(Cal.M5 / "calendar.csv", usecols=["date"], parse_dates=["date"])
    n_end = int((cal.date <= "2016-05-22").sum())
    cols = [f"d_{i}" for i in range(1, n_end + 1)]
    s = pd.read_csv(Cal.M5 / "sales_train_evaluation.csv", usecols=["item_id", "dept_id", "store_id", "state_id"] + cols)
    return cal, n_end, s, s[cols].values.astype(float)


@lru_cache(maxsize=1)
def used_sets() -> dict:
    """Every series an earlier experiment scored or calibrated on (ids as each loader names them)."""
    import r4_inventory_calibration as Cal
    import r5_newsvendor_benchmark as R5
    import r9_online_offsets as N
    r4 = set(Cal.load("mid")["ids"]) | set(Cal.load("low")["ids"])
    r5 = {s["id"] for s in R5.load("m5")}
    r9 = {s["id"] for s in N.load("m5_item_state")}
    return {"r4_item_store": r4, "r5_item_store": r5, "r9_item_state": r9}


def maxrun(row) -> int:
    best = cur = 0
    for v in row:
        cur = cur + 1 if v == 0 else 0
        best = max(best, cur)
    return best


def build(name: str) -> list[dict]:
    cal, n_end, s, X = m5_raw()
    used = used_sets()
    wd = cal.date.dt.dayofweek.values[:n_end]
    if name == "m5_fresh_items":
        key = (s.item_id + "_" + s.store_id).values
        item_state = (s.item_id + "_" + s.state_id).values
        n_tr = int((cal.date <= "2013-12-31").sum())
        last = X[:, n_tr - 730:n_tr]
        m = last.mean(1)
        rng = np.random.default_rng(3)
        out = []
        for g, (lo, hi) in (("mid", (3, 30)), ("low", (0.5, 3))):
            ok = np.where((m >= lo) & (m < hi))[0]
            ok = ok[[maxrun(last[i]) <= 14 for i in ok]]
            rest = np.array([i for i in ok if key[i] not in used["r4_item_store"] | used["r5_item_store"]
                             and item_state[i] not in used["r9_item_state"]])
            pick = np.sort(rng.choice(rest, 300, replace=False))
            for i in pick:
                first = int(np.argmax(X[i] > 0))
                out.append({"id": str(key[i]), "d": X[i, first:], "wday": wd[first:], "group": g})
        return out
    if name == "m5_fresh_item_state":
        g = (s.item_id + "_" + s.state_id).values
        u, inv = np.unique(g, return_inverse=True)
        A = np.zeros((len(u), n_end))
        np.add.at(A, inv, X)
        key = (s.item_id + "_" + s.store_id).values
        touched = {g[i] for i in range(len(g)) if key[i] in used["r4_item_store"] | used["r5_item_store"]}
        first = (A > 0).argmax(1)
        m60 = np.array([A[i, f:f + R12.R.BURN].mean() for i, f in enumerate(first)])
        ok = np.where((m60 >= 3) & (m60 < 300))[0]
        ok = np.array([i for i in ok if u[i] not in used["r9_item_state"] and u[i] not in touched])
        idx = np.sort(np.random.default_rng(4).choice(ok, min(600, len(ok)), replace=False))
        return [{"id": str(u[i]), "d": A[i, first[i]:], "wday": wd[first[i]:]} for i in idx]
    raise ValueError(name)


@lru_cache(maxsize=4)
def _scaled(name: str):
    import r5d_censored_equal as D
    return D.scaled(build(name))


def load(name: str) -> list[dict]:
    return _scaled(name) if name in PANELS else R12.load_original(name)


def point_r12_here() -> None:
    """R12's functions read their loader and output folder from module globals; point them at S5's."""
    if not hasattr(R12, "load_original"):
        R12.load_original = R12.load
    R12.load, R12.OUT, R12.DATASETS = load, OUT, PANELS


def record_panels() -> None:
    used = used_sets()
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"excluded": {k: len(v) for k, v in used.items()}, "panels": {}}
    for name in PANELS:
        ser = build(name)
        lens = [len(x["d"]) for x in ser]
        rec["panels"][name] = {"series": len(ser), "days_min": int(min(lens)), "days_max": int(max(lens)),
                               "ids": [x["id"] for x in ser]}
        overlap = {x["id"] for x in ser} & (used["r4_item_store"] | used["r5_item_store"] | used["r9_item_state"])
        assert not overlap, f"{name}: {len(overlap)} series were used before"
        print(f"{name}: {len(ser)} series, {min(lens)}-{max(lens)} days; overlap with earlier panels: none")
    (OUT / "panels.json").write_text(json.dumps(rec, indent=1))


def check() -> None:
    """R12's checks (no look-ahead; only sales seen; the cost), on 12 random series of each fresh panel at cr 0.95."""
    R, N = R12.R, R12.N
    rng = np.random.default_rng(0)
    ok = True
    for name in PANELS:
        allser = load(name)
        ser = [allser[i] for i in np.sort(rng.choice(len(allser), 12, replace=False))]
        ser = [{**s, "x": s["x"][:400], "d": s["d"][:400], "wday": s["wday"][:400]} for s in ser]
        cr, T_star = 0.95, R.BURN + 150
        pert = [{**s, "x": np.r_[s["x"][:T_star + 1], s["x"][T_star + 1:] * rng.uniform(0.2, 5, len(s["x"]) - T_star - 1)]}
                for s in ser]
        for rule in ("stakes", "avg", "map"):
            a = N.run_level(ser, 0.3, 4, True, True, cr=cr, rule=rule)
            b = N.run_level(pert, 0.3, 4, True, True, cr=cr, rule=rule)
            good = all(np.array_equal(u[:T_star + 1], v[:T_star + 1], equal_nan=True) for u, v in zip(a, b))
            raised = []
            for s, q in zip(ser, a):
                x = s["x"].copy()
                so = (np.arange(len(x)) >= R.BURN) & (x >= q)
                x[so] = x[so] * rng.uniform(1.0, 3.0, so.sum()) + 0.01
                raised.append({**s, "x": x})
            c = N.run_level(raised, 0.3, 4, True, True, cr=cr, rule=rule)
            good2 = all(np.array_equal(u, v, equal_nan=True) for u, v in zip(a, c))
            print(f"[{name}] ours {rule}: no look-ahead {good}; only sales seen {good2}")
            ok &= good and good2
        bad_l, bad_c = [], []
        for s, p in zip(ser[:4], pert[:4]):
            A_, B_ = R12.baseline_orders(s, cr), R12.baseline_orders(p, cr)
            bad_l += [k for k in A_ if not np.array_equal(A_[k][:T_star + 1], B_[k][:T_star + 1], equal_nan=True)]
            for k, q in A_.items():
                x = s["x"].copy()
                so = (np.arange(len(x)) >= R.BURN) & (x >= q)
                if so.any():
                    x[so] = x[so] * rng.uniform(1.0, 3.0, so.sum()) + 0.01
                    if not np.array_equal(q, R12.baseline_orders({**s, "x": x}, cr)[k], equal_nan=True):
                        bad_c.append(k)
        print(f"[{name}] baselines with look-ahead: {sorted(set(bad_l)) or 'none'}; seeing censored demand: {sorted(set(bad_c)) or 'none'}")
        ok &= not bad_l and not bad_c
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")


def predictions() -> None:
    """S5-1 to S5-5 (decision log, S5 pre-registration), from R12's grader's comparisons on the fresh panels."""
    c = pd.read_csv(OUT / "comparisons.csv")
    get = lambda p, cr, tag: c[(c.dataset == p) & (c.cr == cr) & (c.comparison == tag)]
    fmt = lambda r: f"{r.temporal.iloc[0]:+.1%} [{r.temporal_lo.iloc[0]:+.1%}, {r.temporal_hi.iloc[0]:+.1%}]" if len(r) else "missing"
    lo = lambda r: r.temporal_lo.iloc[0] if len(r) else -np.inf
    P1, P2 = PANELS
    rows = [
        {"id": "S5-1 (primary): m5_fresh_items, cr 0.95: ours beats the best baseline",
         "pass": bool(lo(get(P1, 0.95, "ours vs best baseline")) > 0), "detail": fmt(get(P1, 0.95, "ours vs best baseline"))},
        {"id": "S5-2: m5_fresh_item_state, cr 0.95: ours beats the best baseline",
         "pass": bool(lo(get(P2, 0.95, "ours vs best baseline")) > 0), "detail": fmt(get(P2, 0.95, "ours vs best baseline"))},
    ]
    leads = {p: (get(p, 0.95, "ours vs best baseline"), get(p, 0.7, "ours vs best baseline")) for p in PANELS}
    ok3 = all(len(a) and len(b) and a.temporal.iloc[0] > b.temporal.iloc[0] for a, b in leads.values())
    rows.append({"id": "S5-3: on both panels the lead is larger at 0.95 than at 0.7", "pass": bool(ok3),
                 "detail": "; ".join(f"{p}: {fmt(a)} at 0.95, {fmt(b)} at 0.7" for p, (a, b) in leads.items())})
    r4 = get(P1, 0.95, "K=4 vs K=1 (regimes)")
    rows.append({"id": "S5-4 (regimes): m5_fresh_items, cr 0.95: K = 4 beats K = 1", "pass": bool(lo(r4) > 0), "detail": fmt(r4)})
    ok5, det5 = True, []
    for p in PANELS:
        av, mp = get(p, 0.95, "stakes vs averaging"), get(p, 0.95, "stakes vs MAP")
        ok5 &= bool(lo(av) > -0.01 and lo(mp) > 0)
        det5.append(f"{p}: vs averaging {fmt(av)}, vs MAP {fmt(mp)}")
    rows.append({"id": "S5-5 (rule): stakes non-inferior to averaging (> -1%) and beats MAP on both panels", "pass": ok5,
                 "detail": "; ".join(det5)})
    ck = pd.DataFrame(rows)
    ck.to_csv(OUT / "predictions_check.csv", index=False)
    lines = ["# S5: R12 on fresh M5 panels", "", f"**Pre-registered:** {int(ck['pass'].sum())}/{len(ck)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"] + \
            [f"| {r['id']} | {'✓' if r['pass'] else '✗'} | {r['detail']} |" for _, r in ck.iterrows()]
    (OUT / "PREDICTIONS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--predictions", action="store_true")
    ap.add_argument("--dataset", choices=PANELS)
    ap.add_argument("--cr", type=float)
    ap.add_argument("--ours", action="store_true")
    ap.add_argument("--variant", choices=list(R12.VARIANTS), default="k4")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    point_r12_here()
    if a.build:
        record_panels()
    elif a.check:
        check()
    elif a.grade:
        R12.grade()
        predictions()
    elif a.predictions:
        predictions()
    elif a.baselines:
        R12.run_baselines(a.dataset, a.cr, a.workers)
    else:
        R12.run_ours(a.dataset, a.cr, a.variant, a.alpha)


if __name__ == "__main__":
    main()
