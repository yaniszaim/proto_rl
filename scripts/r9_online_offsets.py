#!/usr/bin/env python
"""R9: R5c with its weekday offsets re-estimated online (every 7 days, from the observed history, as the baselines'
weekday factors are), everything else frozen; confirmed on fresh panels from the M5 hierarchy (store x department, 70
series; item x state, 600 series sampled with a fixed seed among those with a burn-in mean of 3-300 units a day),
against every baseline family of R5d (censored, equal information) and R5f (uncensored), as specified, tuned in
hindsight, and tuned on other series (R8b). Critical ratio 0.7, 60-day burn-in. Protocol: docs/decision_log.md (R9).

Usage:  python scripts/r9_online_offsets.py --dataset m5_store_dept --ours --variant v2 --K 4 --alpha 0.3 --setting cens
        python scripts/r9_online_offsets.py --dataset m5_store_dept --baselines [--workers 4]
        python scripts/r9_online_offsets.py --grade
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtr

import r5_newsvendor_benchmark as R
import r5b_censored as B
import r5c_confirm as C5
import r5d_censored_equal as D
import r5f_uncensored_hindsight as F

OUT = ROOT / "results" / "r9"
CKPT_EVERY = 600                                          # seconds between checkpoints
_LOG2PI = 0.5 * np.log(2 * np.pi)


def _logpdf(x, mu, sd):
    return -0.5 * ((x - mu) / sd) ** 2 - np.log(sd) - _LOG2PI


def _logsf(x, mu, sd):
    return log_ndtr(-(x - mu) / sd)
CR = 0.7
FRESH = ("m5_store_dept", "m5_item_state")


# ----------------------------------------------------------------------------------------------- fresh panels
def load(name: str) -> list[dict]:
    if name not in FRESH:
        return C5.load(name)
    import r4_inventory_calibration as Cal
    cal = pd.read_csv(Cal.M5 / "calendar.csv", usecols=["date"], parse_dates=["date"])
    n_end = int((cal.date <= "2016-05-22").sum())
    cols = [f"d_{i}" for i in range(1, n_end + 1)]
    s = pd.read_csv(Cal.M5 / "sales_train_evaluation.csv", usecols=["item_id", "dept_id", "store_id", "state_id"] + cols)
    keys = ["store_id", "dept_id"] if name == "m5_store_dept" else ["item_id", "state_id"]
    g = s[keys].astype(str).agg("_".join, axis=1).values
    u, inv = np.unique(g, return_inverse=True)
    A = np.zeros((len(u), n_end)); np.add.at(A, inv, s[cols].values.astype(float))
    wd = cal.date.dt.dayofweek.values[:n_end]
    first = (A > 0).argmax(1)
    idx = np.arange(len(u))
    if name == "m5_item_state":
        m60 = np.array([A[i, f:f + R.BURN].mean() for i, f in enumerate(first)])
        ok = np.where((m60 >= 3) & (m60 < 300))[0]
        idx = np.sort(np.random.default_rng(2).choice(ok, 600, replace=False))
    return [{"id": u[i], "d": A[i, first[i]:], "wday": wd[first[i]:]} for i in idx]


# ----------------------------------------------------------------------------------------------- ours
def run_level(series: list[dict], alpha: float, K: int, censored: bool, online: bool, cr: float = CR,
              ckpt: Path | None = None, rule: str = "stakes") -> list[np.ndarray]:
    """r5c_level_regimes.run_level at one critical ratio, with optional online weekday offsets (re-estimated every 7
    days from the observed history: demand, or sales when censored). online=False reproduces R5c exactly.
    With ckpt, the full state is saved at refit points (every 10 minutes at most) and a rerun resumes from it; the
    output is identical to an uninterrupted run (the EM is seeded per refit call).
    rule (R12): "stakes" (default, unchanged) orders the cr-quantile of the belief-weighted mixture of the regime
    libraries; "avg" the belief-weighted average of each library's own cr-quantile; "map" the most likely regime's."""
    assert rule in ("stakes", "avg", "map")
    S = len(series)
    out = [np.full(len(s["x"]), np.nan) for s in series]
    Ln = np.array([len(s["x"]) for s in series])
    st = []
    for s in series:
        y = np.log1p(s["x"])
        w = s["wday"]
        off = np.zeros(7)
        for k in range(7):
            if (w[:R.BURN] == k).sum() >= 2:
                off[k] = y[:R.BURN][w[:R.BURN] == k].mean() - y[:R.BURN].mean()
        lvl = (y[:R.BURN] - off[w[:R.BURN]])[:7].mean()
        dev = np.full(len(y), np.nan)
        for t in range(R.BURN):
            yd = y[t] - off[w[t]]
            dev[t] = yd - lvl
            lvl = lvl + alpha * (yd - lvl)
        yobs = np.full(len(y), np.nan); yobs[:R.BURN] = y[:R.BURN]
        st.append({"cf": np.zeros(len(y), bool), "dev": dev, "lvl": lvl, "off": off, "yobs": yobs})
    start, last = R.BURN, time.time()
    if ckpt is not None and ckpt.exists():
        with open(ckpt, "rb") as f:
            saved = pickle.load(f)
        start, out, st = saved["t0"], saved["out"], saved["st"]
        print(f"resumed from day {start}", flush=True)
    for t0 in range(start, Ln.max(), R.REFIT):
        live = np.where(Ln > t0)[0]
        if not len(live):
            break
        Dv = np.stack([st[i]["dev"][:t0] for i in live])
        M = np.stack([~st[i]["cf"][:t0] for i in live]) & np.isfinite(Dv)
        mu, var, A, gam = R.fit_ghmm_batch(np.nan_to_num(Dv), M, K, R.N_STARTS, R.SEED)
        lab = gam.argmax(2)
        sd = np.sqrt(var)
        CF = np.stack([st[i]["cf"][:t0] for i in live])
        Bf = np.full((len(live), K), 1.0 / K)           # filtered beliefs through t0 - 1, all live series at once
        for t in range(t0):
            if t:
                Bf = np.einsum("sk,skj->sj", Bf, A)
            x_ = Dv[:, t:t + 1]
            lk = np.where(CF[:, t:t + 1], _logsf(x_, mu, sd), _logpdf(x_, mu, sd))
            Bf = Bf * np.exp(lk - lk.max(1, keepdims=True)); Bf /= Bf.sum(1, keepdims=True)
        for j, i in enumerate(live):
            s, z = series[i], st[i]
            w = s["wday"]
            bj = Bf[j].copy()
            libs = [(Dv[j][lab[j] == k], z["cf"][:t0][lab[j] == k]) for k in range(K)]
            for t in range(t0, min(t0 + R.REFIT, Ln[i])):
                if online and t % 7 == 0:
                    yo, wo = z["yobs"][:t], w[:t]
                    for k in range(7):
                        if (wo == k).sum() >= 2:
                            z["off"][k] = yo[wo == k].mean() - yo.mean()
                bp = bj @ A[j]
                vals = np.concatenate([v for v, _ in libs if len(v)])
                cfs = np.concatenate([c for v, c in libs if len(v)]).astype(int)
                wts = np.concatenate([np.full(len(v), bp[k] / len(v)) for k, (v, _) in enumerate(libs) if len(v)])
                base = z["lvl"] + z["off"][w[t]]
                if rule != "stakes":
                    qk, bk = [], []
                    for k, (v, c) in enumerate(libs):
                        if not len(v):
                            continue
                        if censored:
                            d_ = B.km_quantile(v, c.astype(int), cr)
                            d_ = d_ if np.isfinite(d_) else v.max() + 0.1
                        else:
                            vs = np.sort(v)
                            d_ = vs[min(max(0, int(np.ceil(cr * len(vs))) - 1), len(vs) - 1)]
                        qk.append(d_); bk.append(bp[k])
                    qk, bk = np.array(qk), np.array(bk)
                    dq = float(qk @ (bk / bk.sum())) if rule == "avg" else float(qk[np.argmax(bk)])
                elif censored:
                    dq = B.km_quantile(vals, cfs, cr, wts / wts.sum())
                    dq = dq if np.isfinite(dq) else vals.max() + 0.1
                else:
                    o = np.argsort(vals)
                    cw = np.cumsum(wts[o]) / wts.sum()
                    dq = vals[o][min(np.searchsorted(cw, cr - 1e-12), len(vals) - 1)]
                out[i][t] = max(0.0, float(np.expm1(base + dq)))
                x = s["x"][t]
                if censored:
                    q = out[i][t]
                    so = x >= q
                    yo_t = np.log1p(min(x, q))
                else:
                    so, yo_t = False, np.log1p(x)
                z["yobs"][t] = yo_t
                dev = yo_t - base
                lk = _logsf(dev, mu[j], sd[j]) if so else _logpdf(dev, mu[j], sd[j])
                bj = bp * np.exp(lk - lk.max()); bj /= bj.sum()
                if so:
                    zt = (dev - mu[j]) / sd[j]
                    cm = mu[j] + sd[j] * np.exp(-0.5 * zt ** 2 - _LOG2PI) / np.maximum(ndtr(-zt), 1e-12)
                    dev_used = float((bj * np.maximum(cm, dev)).sum())
                else:
                    dev_used = dev
                z["dev"][t], z["cf"][t] = dev, so
                z["lvl"] = z["lvl"] + alpha * dev_used
        if ckpt is not None and time.time() - last > CKPT_EVERY:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump({"t0": t0 + R.REFIT, "out": out, "st": st}, f, protocol=5)
            os.replace(tmp, ckpt)
            last = time.time()
    return out


def run_ours(name: str, variant: str, K: int, alpha: float, setting: str) -> None:
    t0 = time.time()
    series = D.scaled(load(name))
    tag = f"ours_{variant}_K{K}_a{alpha}_{setting}"
    ck = OUT / name / "checkpoints" / f"{tag}.pkl"
    q = run_level(series, alpha, K, setting == "cens", variant == "v2", ckpt=ck)
    c = [R.cost(qi[R.BURN:], s["x"][R.BURN:], CR).sum() for qi, s in zip(q, series)]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": [s["id"] for s in series], "cost": c}).to_csv(out / f"{tag}.csv", index=False)
    ck.unlink(missing_ok=True)
    print(f"[{time.time() - t0:6.0f}s] {name} {variant} K={K} alpha={alpha} {setting} done", flush=True)


# ----------------------------------------------------------------------------------------------- baselines
def baselines_one(s: dict) -> dict:
    x, wd, T = s["x"], s["wday"], len(s["x"])
    res = {}
    specs = {"saa": (R.run_saa, {}), "mw": (R.run_window, {"w": int(np.ceil(np.sqrt(T)))}), "sw": (R.run_sw, {"T": T}),
             "nsaa": (R.run_nsaa, {"T": T})}
    for nm, (fn, kw) in specs.items():                  # the published methods as specified (uncensored)
        for adj in (False, True):
            q = R.adjusted(fn, x, wd, (CR,), **kw) if adj else fn(x, (CR,), **kw)
            q = q[0] if isinstance(q, tuple) else q
            res[f"pub_{nm}{'_adj' if adj else ''}"] = float(R.cost(q[CR][R.BURN:], x[R.BURN:], CR).sum())
    res.update({f"unc_{k}": v for k, v in F.baselines_one(s).items()})      # R5f families (uncensored)
    res.update({f"cens_{k}": v for k, v in D.baselines_one(s).items()})     # R5d families (censored, equal information)
    return res


def run_baselines(name: str, workers: int) -> None:
    t0 = time.time()
    series = D.scaled(load(name))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        base = list(pool.map(baselines_one, series, chunksize=2))
    df = pd.DataFrame(base)
    df.insert(0, "id", [s["id"] for s in series])
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "baselines.csv", index=False)
    print(f"[{time.time() - t0:6.0f}s] {name}: {len(series)} series, baselines done", flush=True)


# ----------------------------------------------------------------------------------------------- grading
PUBLISHED_CENS = ("km_saa", "km_saa_adj", "km_saa_onl", "km_mw", "km_mw_adj", "km_mw_onl", "chen", "chen_adj", "es_cens")


def boot(o, b, seed):
    n = len(o)
    idx = np.random.default_rng(seed).integers(0, n, (2000, n))
    bs = 1 - o[idx].sum(1) / b[idx].sum(1)
    return 1 - o.sum() / b.sum(), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)), int((o < b).sum())


def grade() -> None:
    rows = []
    for name in FRESH:
        d = OUT / name
        if not (d / "baselines.csv").exists():
            continue
        b = pd.read_csv(d / "baselines.csv").set_index("id")
        ours = {f.stem[5:]: pd.read_csv(f).set_index("id").cost.loc[b.index] for f in sorted(d.glob("ours_*.csv"))}
        for si, setting in enumerate(("unc", "cens")):
            main = ours.get(f"v2_K4_a0.3_{setting}")
            if main is None:
                continue
            if setting == "unc":
                pub = [c for c in b.columns if c.startswith("pub_")]
                tuned = [c for c in b.columns if c.startswith("unc_")]
            else:
                pub = [f"cens_{c}" for c in PUBLISHED_CENS]
                tuned = [c for c in b.columns if c.startswith("cens_")]
            seed = [20261107, FRESH.index(name), si]
            comps = {"best published, as specified": b[pub].sum().idxmin(),
                     "best of all, tuned in hindsight": b[tuned].sum().idxmin()}
            for label, col in comps.items():
                r = boot(main.values, b[col].values, seed)
                rows.append({"dataset": name, "setting": setting, "comparison": f"v2 vs {label}", "variant": col,
                             "cost_reduction": r[0], "lo": r[1], "hi": r[2], "series_better": r[3], "n": len(b)})
            for other, label in ((f"v1_K4_a0.3_{setting}", "v2 vs v1 (online offsets)"),
                                 (f"v2_K1_a0.3_{setting}", "v2 K4 vs K1 (regimes)")):
                if other in ours:
                    r = boot(main.values, ours[other].values, seed)
                    rows.append({"dataset": name, "setting": setting, "comparison": label, "variant": other,
                                 "cost_reduction": r[0], "lo": r[1], "hi": r[2], "series_better": r[3], "n": len(b)})
            alphas = [k for k in ours if k.startswith("v2_K4_a") and k.endswith(setting)]
            if len(alphas) >= 3:                                   # R8b protocol: tune on 30% of the series
                O = pd.DataFrame({k: ours[k] for k in alphas})
                n = len(b)
                rng = np.random.default_rng([20261107, 0])
                tune = np.zeros(n, bool); tune[rng.choice(n, int(round(0.3 * n)), replace=False)] = True
                a_star, v_star = O[tune].sum().idxmin(), b.loc[tune, tuned].sum().idxmin()
                r = boot(O.loc[~tune, a_star].values, b.loc[~tune, v_star].values, seed)
                rows.append({"dataset": name, "setting": setting, "comparison": "v2 vs best, both tuned on other series",
                             "variant": f"{a_star} vs {v_star}", "cost_reduction": r[0], "lo": r[1], "hi": r[2],
                             "series_better": r[3], "n": int((~tune).sum())})
    comp = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    pct = lambda v: f"{v:+.1%}"
    lines = ["# R9: R5c with online weekday offsets (v2) on fresh M5 panels (critical ratio 0.7)", "",
             "| Dataset | Setting | Comparison | Variant | Cost reduction | 95% interval | Series better |", "|---|---|---|---|---|---|---|"]
    for _, r in comp.iterrows():
        lines.append(f"| {r.dataset} | {r.setting} | {r.comparison} | {r.variant} | {pct(r.cost_reduction)} | "
                     f"[{pct(r.lo)}, {pct(r.hi)}] | {r.series_better}/{r.n} |")
    (OUT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=FRESH + D.DATASETS)
    ap.add_argument("--ours", action="store_true")
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--variant", choices=("v1", "v2"), default="v2")
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--setting", choices=("unc", "cens"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--check", action="store_true", help="online=False reproduces R5c on synthetic demand")
    args = ap.parse_args()
    if args.check:
        import r5c_level_regimes as L
        series = D.scaled(D.synthetic())
        for cens in (False, True):
            a = L.run_level(series, (CR,), 0.3, 4, censored=cens)
            b = run_level(series, 0.3, 4, cens, online=False)
            print("censored" if cens else "uncensored", "max |diff|:",
                  max(np.nanmax(np.abs(x[CR] - y)) for x, y in zip(a, b)))
        c = run_level(series, 0.3, 4, True, online=True)
        print("online offsets run, total cost:", round(sum(R.cost(q[R.BURN:], s["x"][R.BURN:], CR).sum() for q, s in zip(c, series)), 1))
        return
    if args.grade:
        grade()
        return
    if args.baselines:
        run_baselines(args.dataset, args.workers)
    if args.ours:
        run_ours(args.dataset, args.variant, args.K, args.alpha, args.setting)


if __name__ == "__main__":
    main()
