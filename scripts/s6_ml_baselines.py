#!/usr/bin/env python
"""S6: machine-learning baselines for the censored newsvendor (inventory/ml_forecasters.py), in R12's closed loop and
graded by R12's temporal protocol. Protocol: the decision log's S6 entry (frozen before any S6 run).

Methods and variants (each variant is a separate closed-loop run; as for every R12 method, the variant is chosen on
the first halves of the scored days and the choice is scored on the second halves):
  lgbm     v0 (15 leaves, 50 per leaf), v1 (31, 100), v2 (63, 200); 150 rounds, learning rate 0.05
  deepar   v0 (LSTM 32), v1 (LSTM 64)
  chronos  v0 (amazon/chronos-t5-small, context 512, 100 samples): zero-shot, no variant to tune
Panels: S5's two fresh M5 panels (the confirmatory test) and R12's five (reported). Critical ratios 0.7, 0.9, 0.95.
Our method's costs come from S5 (fresh panels) and R12 (old panels): the same series, protocol and cost.

Usage:  python scripts/s6_ml_baselines.py --panel m5_fresh_items --cr 0.95 --method lgbm --variant v1
        python scripts/s6_ml_baselines.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import r12_high_service as R12
import s5_fresh_panel as S5

OUT = ROOT / "results" / "s6"
FRESH = S5.PANELS
OLD = ("rossmann", "owid_countries", "m5", "m5_item_state", "m5_store_dept")
CRS = (0.7, 0.9, 0.95)
VARIANTS = {"lgbm": {"v0": {"num_leaves": 15, "min_data": 50}, "v1": {"num_leaves": 31, "min_data": 100},
                     "v2": {"num_leaves": 63, "min_data": 200}},
            "deepar": {"v0": {"hidden": 32}, "v1": {"hidden": 64}},
            "chronos": {"v0": {"context": 512}}}


def load_panel(name: str, smoke: bool = False) -> list[dict]:
    S5.point_r12_here()
    ser = S5.load(name) if name in FRESH else R12.load_original(name)
    if smoke:
        ser = [{**s, "x": s["x"][:200], "d": s["d"][:200], "wday": s["wday"][:200]} for s in ser[:8]]
    return ser


def make(method: str, variant: str, cr: float, smoke: bool):
    from protorl.inventory.ml_forecasters import ChronosForecaster, DeepARForecaster, LGBMForecaster
    v = VARIANTS[method][variant]
    if method == "lgbm":
        return LGBMForecaster(cr, num_leaves=v["num_leaves"], min_data=v["min_data"], rounds=20 if smoke else 150)
    if method == "deepar":
        return DeepARForecaster(cr, hidden=v["hidden"], first_steps=30 if smoke else 1500, refit_steps=10 if smoke else 300)
    return ChronosForecaster(cr, context=v["context"], samples=20 if smoke else 100,
                             model="amazon/chronos-t5-tiny" if smoke else "amazon/chronos-t5-small")


def run(panel: str, cr: float, method: str, variant: str, smoke: bool) -> dict:
    from protorl.inventory.ml_forecasters import simulate
    from protorl.utils.device import describe
    out = OUT if not smoke else ROOT / "results" / "s6_smoke"
    (out / panel).mkdir(parents=True, exist_ok=True)
    f = out / panel / f"{method}_{variant}_cr{cr}.csv"
    t0 = time.time()
    series = load_panel(panel, smoke)
    try:
        model = make(method, variant, cr, smoke)
    except ImportError as e:                                  # Chronos not installable on this machine: say so, go on
        rec = {"panel": panel, "cr": cr, "method": method, "variant": variant, "unavailable": str(e)}
        (out / panel / f"{method}_{variant}_cr{cr}.unavailable.json").write_text(json.dumps(rec))
        pd.DataFrame({"id": [s["id"] for s in series], "h1": np.nan, "h2": np.nan}).to_csv(f, index=False)
        return rec
    q = simulate(series, model)
    h = [R12.halves(qi, s["x"], cr) for qi, s in zip(q, series)]
    tmp = f.with_suffix(".tmp")
    pd.DataFrame({"id": [s["id"] for s in series], "h1": [a for a, _ in h], "h2": [b for _, b in h]}).to_csv(tmp, index=False)
    tmp.replace(f)
    rec = {"panel": panel, "cr": cr, "method": method, "variant": variant, "series": len(series),
           "secs": time.time() - t0, **describe()}
    (out / panel / f"{method}_{variant}_cr{cr}.json").write_text(json.dumps(rec, default=float))
    return rec


# ----------------------------------------------------------------------------------------------- grading
def arms(panel: str, cr: float, base: Path = OUT) -> dict:
    """Each arm: (first-half costs, second-half costs), one column per variant, rows = series."""
    src = S5.OUT if panel in FRESH else ROOT / "results" / "r12"        # fixed paths: R12's OUT may be redirected
    out = {}
    fb = src / panel / f"baselines_cr{cr}.csv"
    if fb.exists():
        b = pd.read_csv(fb).set_index("id")
        out["base"] = (b[[c for c in b if c.endswith("|h1")]].rename(columns=lambda c: c[:-3]),
                       b[[c for c in b if c.endswith("|h2")]].rename(columns=lambda c: c[:-3]))
    fs = [src / panel / f"k4_cr{cr}_a{a}.csv" for a in R12.ALPHAS]
    if all(f.exists() for f in fs):
        d = [pd.read_csv(f).set_index("id") for f in fs]
        out["ours"] = (pd.DataFrame({a: x.h1 for a, x in zip(R12.ALPHAS, d)}), pd.DataFrame({a: x.h2 for a, x in zip(R12.ALPHAS, d)}))
    for m, vs in VARIANTS.items():
        cols = {}
        for v in vs:
            f = base / panel / f"{m}_{v}_cr{cr}.csv"
            if f.exists():
                x = pd.read_csv(f).set_index("id")
                if x.h1.notna().all():
                    cols[f"{m}_{v}"] = x
        if cols:
            out[m] = (pd.DataFrame({k: x.h1 for k, x in cols.items()}), pd.DataFrame({k: x.h2 for k, x in cols.items()}))
    ml = [out[m] for m in VARIANTS if m in out]
    if ml:
        out["ml"] = (pd.concat([a for a, _ in ml], axis=1), pd.concat([b for _, b in ml], axis=1))
        if "base" in out:
            out["all"] = (pd.concat([out["base"][0], out["ml"][0]], axis=1), pd.concat([out["base"][1], out["ml"][1]], axis=1))
    return out


def temporal(a, c, seed) -> dict:
    """R12's temporal protocol: each arm's variant chosen on the first halves, scored on the second halves; bootstrap
    over series (2,000 replicates) of 1 - cost(a) / cost(c)."""
    (A1, A2), (C1, C2) = a, c
    ids = A1.index.intersection(C1.index)
    A1, A2, C1, C2 = A1.loc[ids], A2.loc[ids], C1.loc[ids], C2.loc[ids]
    va, vc = A1.sum().idxmin(), C1.sum().idxmin()
    o, b = A2[va].values, C2[vc].values
    idx = np.random.default_rng(seed).integers(0, len(o), (2000, len(o)))
    bs = 1 - o[idx].sum(1) / b[idx].sum(1)
    return {"gain": 1 - o.sum() / b.sum(), "lo": float(np.quantile(bs, .025)), "hi": float(np.quantile(bs, .975)),
            "choice": f"{va} / {vc}", "n": len(o)}


def grade() -> None:
    rows = []
    for panel in FRESH + OLD:
        for cr in CRS:
            ar = arms(panel, cr)
            seed = [20261124, (FRESH + OLD).index(panel), int(round(cr * 100))]
            for a, c, tag in (("ours", "ml", "ours vs best ML baseline"), ("ours", "all", "ours vs best of all baselines"),
                              ("ours", "lgbm", "ours vs LightGBM"), ("ours", "deepar", "ours vs DeepAR"),
                              ("ours", "chronos", "ours vs Chronos"), ("ml", "base", "best ML vs best classical")):
                if a in ar and c in ar:
                    rows.append({"panel": panel, "cr": cr, "comparison": tag, **temporal(ar[a], ar[c], seed)})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "comparisons.csv", index=False)
    get = lambda p, cr, tag: df[(df.panel == p) & (df.cr == cr) & (df.comparison == tag)]
    checks = []
    for i, p in enumerate(FRESH):
        r = get(p, 0.95, "ours vs best ML baseline")
        checks.append({"id": f"S6-{i + 1}: {p}, cr 0.95: ours beats the best ML baseline",
                       "pass": bool(len(r) and r.lo.iloc[0] > 0),
                       "detail": f"{r.gain.iloc[0]:+.1%} [{r.lo.iloc[0]:+.1%}, {r.hi.iloc[0]:+.1%}] ({r.choice.iloc[0]})" if len(r) else "missing"})
    r = [get(p, 0.95, "ours vs best of all baselines") for p in FRESH]
    checks.append({"id": "S6-3: both fresh panels, cr 0.95: ours beats the best of all baselines (classical and ML)",
                   "pass": bool(all(len(x) and x.lo.iloc[0] > 0 for x in r)),
                   "detail": "; ".join(f"{x.panel.iloc[0]} {x.gain.iloc[0]:+.1%} [{x.lo.iloc[0]:+.1%}, {x.hi.iloc[0]:+.1%}]"
                                       for x in r if len(x))})
    ck = pd.DataFrame(checks)
    ck.to_csv(OUT / "predictions_check.csv", index=False)
    lines = ["# S6: machine-learning baselines in R12's closed loop", "",
             f"**Pre-registered:** {int(ck['pass'].sum())}/{len(ck)} checks hold.", "", "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in ck.iterrows()]
    lines += ["", "| Panel | CR | Comparison | Temporal | 95% interval | Choice |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.panel} | {r.cr} | {r.comparison} | {r.gain:+.1%} | [{r.lo:+.1%}, {r.hi:+.1%}] | {r.choice} |"
              for r in df.itertuples()]
    unav = sorted(p.name for p in OUT.glob("*/*.unavailable.json"))
    if unav:
        lines += ["", f"Unavailable on the cluster (not installable): {unav}"]
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", choices=FRESH + OLD)
    ap.add_argument("--cr", type=float)
    ap.add_argument("--method", choices=tuple(VARIANTS))
    ap.add_argument("--variant", default="v0")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.grade:
        grade()
        return
    print(json.dumps(run(a.panel, a.cr, a.method, a.variant, a.smoke), default=float), flush=True)


if __name__ == "__main__":
    main()
