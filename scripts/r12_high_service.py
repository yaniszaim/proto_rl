#!/usr/bin/env python
"""R12: the censored newsvendor at high service levels on every demand panel, with the regime and rule ablations.

Only sales are observed after the 60-day uncensored burn-in (R5d's equal-information protocol). Critical ratios 0.7,
0.9 and 0.95. Panels: Rossmann (customers, open days), OWID countries (tests per thousand), M5 items (R5c's 600), M5
item x state (R9's 600) and M5 store x department (R9's 70).

  ours      R9's v2 (R5c with online weekday offsets, frozen): K = 4 demand regimes, the stakes rule (the cr-quantile of
            the belief-weighted mixture of the regime case libraries), level speed alpha in {0.1, 0.3, 0.5, 0.7, 0.9}
  K = 1     the same with one regime (no regimes)
  avg, map  K = 4 with the belief-weighted average of per-regime quantiles, or the most likely regime's
  baselines every R5d family (KM-SAA, KM windows, Chen et al. Algorithm 2, ES with the stockout fix, AIM with decaying or
            constant steps; raw, fixed or online weekday factors), at each critical ratio

Each run stores, per series, the cost of the first and second halves of its scored days, so tuning can be graded
without look-ahead. Grading:
  temporal  (primary) every method's variant (ours: alpha) chosen on the first halves of all series, scored on the
            second halves
  R8b       chosen on 30% of the series (whole period), scored on the other 70% (split 0; 20 splits for spread)
  hindsight chosen on everything (reported only)
Protocol: docs/decision_log.md (R12). Checks before any run: --check.

Usage:  python scripts/r12_high_service.py --check
        python scripts/r12_high_service.py --dataset rossmann --cr 0.95 --ours --variant k4 --alpha 0.3
        python scripts/r12_high_service.py --dataset rossmann --cr 0.95 --baselines [--workers 2]
        python scripts/r12_high_service.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import r5_newsvendor_benchmark as R
import r5d_censored_equal as D
import r9_online_offsets as N

OUT = ROOT / "results" / "r12"
DATASETS = ("rossmann", "owid_countries", "m5", "m5_item_state", "m5_store_dept")
CRS = (0.7, 0.9, 0.95)
ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)
VARIANTS = {"k4": (4, "stakes"), "k1": (1, "stakes"), "avg": (4, "avg"), "map": (4, "map")}


def load(name: str) -> list[dict]:
    return D.scaled(N.load(name))                 # N.load falls back to R5c's loader for the three R5c panels


def halves(q: np.ndarray, x: np.ndarray, cr: float) -> tuple[float, float]:
    c = R.cost(q[R.BURN:], x[R.BURN:], cr)
    m = len(c) // 2
    return float(c[:m].sum()), float(c[m:].sum())


def baseline_orders(s: dict, cr: float) -> dict:
    """R10's baselines_one, returning the order paths."""
    x, wd, T = s["x"], s["wday"], len(s["x"])
    fw = R.weekday_factors(x, wd, R.BURN)[wd]
    W = int(np.ceil(np.sqrt(T)))
    res = {}
    for tag, adj in (("", None), ("_adj", "fixed"), ("_onl", "online")):
        res["km_saa" + tag] = D.km_policy(x, wd, cr, adj=adj)
        res["km_mw" + tag] = D.km_policy(x, wd, cr, W, adj=adj)
        for w in D.WINDOWS:
            res[f"km_w{w}{tag}"] = D.km_policy(x, wd, cr, w, adj=adj)
        for decay in (True, False):
            Q = D.aim_policy(x, wd, cr, decay, adj=adj)
            for gi, g in enumerate(D.GAMMAS):
                res[f"aim_{'dec' if decay else 'const'}{tag}_{g}"] = Q[gi]
    res["chen"] = D.chen_policy(x, cr, xbar=3 * x[:R.BURN].max())
    res["chen_adj"] = D.chen_policy(x / fw, cr, xbar=3 * (x / fw)[:R.BURN].max()) * fw
    res["es_cens"] = D.es_policy(x, cr)
    return res


def baselines_one(s: dict, cr: float) -> dict:
    out = {}
    for k, q in baseline_orders(s, cr).items():
        out[k + "|h1"], out[k + "|h2"] = halves(q, s["x"], cr)
    return out


def run_baselines(name: str, cr: float, workers: int) -> None:
    t0 = time.time()
    series = load(name)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        base = list(pool.map(partial(baselines_one, cr=cr), series, chunksize=4))
    df = pd.DataFrame(base)
    df.insert(0, "id", [s["id"] for s in series])
    (OUT / name).mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / name / f"baselines_cr{cr}.csv", index=False)
    print(f"[{time.time() - t0:6.0f}s] {name} cr {cr} baselines done", flush=True)


def run_ours(name: str, cr: float, variant: str, alpha: float) -> None:
    t0 = time.time()
    series = load(name)
    K, rule = VARIANTS[variant]
    ck = OUT / name / "checkpoints" / f"{variant}_cr{cr}_a{alpha}.pkl"
    q = N.run_level(series, alpha, K, True, True, cr=cr, ckpt=ck, rule=rule)
    h = [halves(qi, s["x"], cr) for qi, s in zip(q, series)]
    (OUT / name).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": [s["id"] for s in series], "h1": [a for a, _ in h], "h2": [b for _, b in h]}).to_csv(
        OUT / name / f"{variant}_cr{cr}_a{alpha}.csv", index=False)
    ck.unlink(missing_ok=True)
    print(f"[{time.time() - t0:6.0f}s] {name} cr {cr} {variant} alpha {alpha} done", flush=True)


# ----------------------------------------------------------------------------------------------- checks
def check() -> None:
    """Before any run: (1) the rule option leaves the default unchanged and the rules coincide at K = 1; (2) no
    look-ahead: changing demand after day T* leaves every order up to T* unchanged; (3) only sales are seen: raising
    demand on stockout days leaves every order unchanged. Ours (each rule) and every baseline, on real series."""
    rng = np.random.default_rng(0)
    ok = True
    for name in ("rossmann", "m5_item_state"):
        allser = load(name)
        ser = [allser[i] for i in np.sort(rng.choice(len(allser), 12, replace=False))]
        ser = [{**s, "x": s["x"][:400], "d": s["d"][:400], "wday": s["wday"][:400]} for s in ser]
        cr = 0.95
        T_star = R.BURN + 150
        # (1)
        q_def = N.run_level(ser, 0.3, 4, True, True, cr=cr)
        q_stk = N.run_level(ser, 0.3, 4, True, True, cr=cr, rule="stakes")
        same = all(np.array_equal(a, b, equal_nan=True) for a, b in zip(q_def, q_stk))
        k1 = [N.run_level(ser, 0.3, 1, True, True, cr=cr, rule=r) for r in ("stakes", "avg", "map")]
        k1same = all(np.allclose(a, b, equal_nan=True, rtol=1e-12, atol=1e-12) for a, b in zip(k1[0], k1[1])) and \
            all(np.array_equal(a, b, equal_nan=True) for a, b in zip(k1[0], k1[2]))
        print(f"[{name}] (1) default == stakes: {same}; K=1 stakes == avg == map: {k1same}")
        ok &= same and k1same
        # (2) look-ahead
        pert = [{**s, "x": np.r_[s["x"][:T_star + 1], s["x"][T_star + 1:] * rng.uniform(0.2, 5, len(s["x"]) - T_star - 1)]}
                for s in ser]
        for rule in ("stakes", "avg", "map"):
            a = N.run_level(ser, 0.3, 4, True, True, cr=cr, rule=rule)
            b = N.run_level(pert, 0.3, 4, True, True, cr=cr, rule=rule)
            good = all(np.array_equal(u[:T_star + 1], v[:T_star + 1], equal_nan=True) for u, v in zip(a, b))
            print(f"[{name}] (2) ours {rule}: orders through T* unchanged by future demand: {good}")
            ok &= good
        bad = []
        for s, p in zip(ser[:4], pert[:4]):
            A, Bq = baseline_orders(s, cr), baseline_orders(p, cr)
            bad += [k for k in A if not np.array_equal(A[k][:T_star + 1], Bq[k][:T_star + 1], equal_nan=True)]
        print(f"[{name}] (2) baselines with look-ahead: {sorted(set(bad)) or 'none'}")
        ok &= not bad
        # (3) censoring
        for rule in ("stakes", "avg", "map"):
            a = N.run_level(ser, 0.3, 4, True, True, cr=cr, rule=rule)
            raised = []
            for s, q in zip(ser, a):
                x = s["x"].copy()
                so = (np.arange(len(x)) >= R.BURN) & (x >= q)
                x[so] = x[so] * rng.uniform(1.0, 3.0, so.sum()) + 0.01
                raised.append({**s, "x": x})
            b = N.run_level(raised, 0.3, 4, True, True, cr=cr, rule=rule)
            good = all(np.array_equal(u, v, equal_nan=True) for u, v in zip(a, b))
            n_so = sum(int(((np.arange(len(s["x"])) >= R.BURN) & (s["x"] >= q)).sum()) for s, q in zip(ser, a))
            print(f"[{name}] (3) ours {rule}: orders unchanged when demand on the {n_so} stockout days is raised: {good}")
            ok &= good
        bad = []
        for s in ser[:4]:
            A = baseline_orders(s, cr)
            for k, q in A.items():
                x = s["x"].copy()
                so = (np.arange(len(x)) >= R.BURN) & (x >= q)
                if not so.any():
                    continue
                x[so] = x[so] * rng.uniform(1.0, 3.0, so.sum()) + 0.01
                q2 = baseline_orders({**s, "x": x}, cr)[k]
                if not np.array_equal(q, q2, equal_nan=True):
                    bad.append(k)
        print(f"[{name}] (3) baselines that see censored demand: {sorted(set(bad)) or 'none'}")
        ok &= not bad
    # (4) the cost
    q, d = np.array([1.0, 2.0]), np.array([2.0, 1.0])
    c = R.cost(q, d, 0.95)
    good = np.allclose(c, [19.0, 1.0])
    print(f"(4) cost h(q-d)+ + b(d-q)+ with b = 19 at cr 0.95: {c} -> {good}")
    ok &= good
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")


# ----------------------------------------------------------------------------------------------- grading
def _choose(costs: pd.DataFrame, rows) -> str:
    return costs.loc[rows].sum().idxmin()


def grade() -> None:
    rows, lines = [], ["# R12: censored newsvendor at high service levels (equal information)", ""]
    pct = lambda v: f"{v:+.1%}"
    for name in DATASETS:
        for cr in CRS:
            fb = OUT / name / f"baselines_cr{cr}.csv"
            if not fb.exists():
                continue
            b = pd.read_csv(fb).set_index("id")
            B1 = b[[c for c in b if c.endswith("|h1")]].rename(columns=lambda c: c[:-3])
            B2 = b[[c for c in b if c.endswith("|h2")]].rename(columns=lambda c: c[:-3])
            arms = {}
            for v in VARIANTS:
                fs = [OUT / name / f"{v}_cr{cr}_a{a}.csv" for a in ALPHAS]
                if all(f.exists() for f in fs):
                    d = [pd.read_csv(f).set_index("id").loc[b.index] for f in fs]
                    arms[v] = (pd.DataFrame({a: x.h1 for a, x in zip(ALPHAS, d)}),
                               pd.DataFrame({a: x.h2 for a, x in zip(ALPHAS, d)}))
            arms["base"] = (B1, B2)
            n = len(b)
            seed = [20261110, DATASETS.index(name), int(round(cr * 100))]
            idx = np.random.default_rng(seed).integers(0, n, (2000, n))

            def compare(a: str, c: str, tag: str):
                if a not in arms or c not in arms:
                    return
                (A1, A2), (C1, C2) = arms[a], arms[c]
                allr = np.ones(n, bool)
                # temporal: choose on first halves, score on second halves
                va, vc = A1.sum().idxmin(), C1.sum().idxmin()
                o, bb = A2[va].values, C2[vc].values
                bs = 1 - o[idx].sum(1) / bb[idx].sum(1)
                rec = {"dataset": name, "cr": cr, "comparison": tag, "temporal": 1 - o.sum() / bb.sum(),
                       "temporal_lo": float(np.quantile(bs, .025)), "temporal_hi": float(np.quantile(bs, .975)),
                       "temporal_choice": f"{va} / {vc}", "series_better_temporal": int((o < bb).sum()), "n": n}
                # R8b: choose on 30% of series (whole period), score on the other 70%
                Aw, Cw = A1 + A2, C1 + C2
                spread = []
                for split in range(20):
                    r_ = np.random.default_rng([20261107, split])
                    tune = np.zeros(n, bool); tune[r_.choice(n, int(round(0.3 * n)), replace=False)] = True
                    va_, vc_ = Aw[tune].sum().idxmin(), Cw[tune].sum().idxmin()
                    o_, b_ = Aw.loc[~tune, va_].values, Cw.loc[~tune, vc_].values
                    spread.append(1 - o_.sum() / b_.sum())
                    if split == 0:
                        ii = np.random.default_rng(seed).integers(0, len(o_), (2000, len(o_)))
                        bs_ = 1 - o_[ii].sum(1) / b_[ii].sum(1)
                        rec.update({"r8b": spread[0], "r8b_lo": float(np.quantile(bs_, .025)),
                                    "r8b_hi": float(np.quantile(bs_, .975)), "r8b_choice": f"{va_} / {vc_}"})
                rec.update({"r8b_split_min": min(spread), "r8b_split_max": max(spread)})
                vh, ch = Aw.sum().idxmin(), Cw.sum().idxmin()
                rec.update({"hindsight": 1 - Aw[vh].sum() / Cw[ch].sum(), "hindsight_choice": f"{vh} / {ch}"})
                rows.append(rec)

            compare("k4", "base", "ours vs best baseline")
            compare("k4", "k1", "K=4 vs K=1 (regimes)")
            compare("k4", "avg", "stakes vs averaging")
            compare("k4", "map", "stakes vs MAP")
            compare("avg", "base", "averaging vs best baseline")
    comp = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    lines += ["| Dataset | CR | Comparison | Temporal (primary) | 95% interval | Series better | Choice | R8b (30%) | R8b interval | 20 splits | Hindsight |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.dataset} | {r.cr} | {r.comparison} | {pct(r.temporal)} | [{pct(r.temporal_lo)}, {pct(r.temporal_hi)}] | "
                     f"{r.series_better_temporal}/{r.n} | {r.temporal_choice} | {pct(r.r8b)} | [{pct(r.r8b_lo)}, {pct(r.r8b_hi)}] | "
                     f"{pct(r.r8b_split_min)} to {pct(r.r8b_split_max)} | {pct(r.hindsight)} |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS)
    ap.add_argument("--cr", type=float)
    ap.add_argument("--ours", action="store_true")
    ap.add_argument("--variant", choices=list(VARIANTS), default="k4")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--grade", action="store_true")
    a = ap.parse_args()
    if a.check:
        check()
    elif a.grade:
        grade()
    elif a.baselines:
        run_baselines(a.dataset, a.cr, a.workers)
    else:
        run_ours(a.dataset, a.cr, a.variant, a.alpha)


if __name__ == "__main__":
    main()
