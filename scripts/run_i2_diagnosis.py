#!/usr/bin/env python
"""Experiment I2 (A2): diagnosis with ideal libraries.

Which combination rule works under which information structure, with no learning noise?
Every regime's library is the regime-known optimal controller (from I1), beliefs come from the
exact tracker, and every rule runs on the same evaluation tape as the Bayes reference.

Phases
  1. Bayes references (refined grid) + oracle + ideal belief-space libraries (G-BEL) for all 11
     worlds; the simple rules (none, avg, stakes, qmdp, map, thompson); and SIW's information
     weight grid on the three development worlds only.
  2. Freeze lambda* and kappa* (smallest worst-case REC on the development worlds), choose the
     primary SIW form, and run SIW on the eight benchmark worlds.
  3. Robustness sweeps on AO-E and XO-U (persistence, noise, starting beliefs).
Then grade the pre-registered predictions in configs/i2_predictions.yaml.

Outputs: results/i2/{rule_rec.csv, lambda_selection.csv, predictions_check.csv, sweeps.csv,
SUMMARY.md, heatmap.png, manifest.json}; per-episode costs in results/i2/episodes/ (git-ignored).

Usage:  python scripts/run_i2_diagnosis.py [--workers 8] [--quick] [--plot-only]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml

from protorl.actors import BeliefSpaceLibrary, FrozenLibraryPolicy
from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.references import solve_belief_dp, solve_regime_known
from protorl.utils import confirmation, development_results, eval_seed, results_root, run_manifest, save_json

EVAL_SEED = eval_seed()                 # 10001; a fresh tape in E2 confirmation runs
FULL = dict(n=4000, fine=dict(nx=301, n_belief=81, na=61, ne=16), base=dict(nx=201, n_belief=51, na=41, ne=12))
QUICK = dict(n=300, fine=dict(nx=61, n_belief=21, na=21, ne=8), base=dict(nx=61, n_belief=21, na=21, ne=8))
BENCH = ["AO-E", "AO-U", "XO-E", "XO-U", "XS-E", "XS-U", "AS-E", "AS-U"]
DEV = ["dev_E1-S", "dev_E1-A", "dev_E1-M"]
SIMPLE = [("none", "none", {}), ("avg", "avg", {}), ("stakes", "stakes", {}), ("qmdp", "qmdp", {}),
          ("map", "map", {}), ("thompson", "thompson", {})]
SWEEP_WORLDS = ["AO-E", "XO-U"]


# ----------------------------------------------------------------------------------------------
# worker tasks (module level so they can be pickled)
# ----------------------------------------------------------------------------------------------
def _save(out_dir: Path, tag: str, world: str, label: str, costs: np.ndarray) -> None:
    d = out_dir / "episodes" / tag
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{world}__{label}.npy", costs.astype(np.float64))


def _record(tag, world, label, res) -> dict:
    return {"tag": tag, "world": world, "rule": label, "mean": res.mean, "se": res.se,
            "detection_delay": res.mean_delay, "miss_rate": res.miss_rate,
            "belief_entropy": res.belief_entropy, "saturation": res.saturation}


def task_bayes(world, env_dict, grid, n, out_dir, tag="main", b0=None, gbel=True):
    env = SwitchingLQ.from_dict(env_dict)
    tape = make_tape(env, n, seed=EVAL_SEED)
    dp = solve_belief_dp(env, xmax=5.0, **grid)
    recs = []
    res = rollout(env, tape, dp.policy(), b0=b0)
    _save(out_dir, tag, world, "bayes", res.costs)
    recs.append(_record(tag, world, "bayes", res))
    sol = solve_regime_known(env)
    res = rollout(env, tape, sol.policy(), oracle=True, track_delays=False, b0=b0)
    _save(out_dir, tag, world, "oracle", res.costs)
    recs.append(_record(tag, world, "oracle", res))
    if gbel:
        for nx_, np_ in [(6, 3), (12, 5)]:
            X, P, tx, tb = BeliefSpaceLibrary.grid(nx_, np_)
            lib = BeliefSpaceLibrary(X, P, dp.greedy_actions(0, X, P), tx, tb, a_max=env.a_max)
            res = rollout(env, tape, lib.policy(), b0=b0)
            label = f"gbel{nx_ * np_}"
            _save(out_dir, tag, world, label, res.costs)
            recs.append(_record(tag, world, label, res))
    return recs


def task_rules(world, env_dict, rules, n, out_dir, tag="main", b0=None):
    env = SwitchingLQ.from_dict(env_dict)
    tape = make_tape(env, n, seed=EVAL_SEED)
    sol = solve_regime_known(env)
    recs = []
    for label, rule, kw in rules:
        res = rollout(env, tape, FrozenLibraryPolicy(sol, rule, **kw), b0=b0)
        _save(out_dir, tag, world, label, res.costs)
        recs.append(_record(tag, world, label, res))
    return recs


# ----------------------------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------------------------
def rec_table(out_dir: Path, tag: str, records: pd.DataFrame) -> pd.DataFrame:
    """REC of every (world, rule) against the Bayes agent, with paired standard errors."""
    rows = []
    for (world,), grp in records[records.tag == tag].groupby(["world"]):
        bayes = np.load(out_dir / "episodes" / tag / f"{world}__bayes.npy")
        jb = bayes.mean()
        for _, r in grp.iterrows():
            c = np.load(out_dir / "episodes" / tag / f"{world}__{r.rule}.npy")
            d = c - bayes
            se = d.std(ddof=1) / np.sqrt(len(d))
            rows.append({**r.to_dict(), "J_bayes": jb, "rec": d.mean() / jb, "rec_se": se / jb,
                         "rec_lo": (d.mean() - 1.96 * se) / jb, "rec_hi": (d.mean() + 1.96 * se) / jb})
    return pd.DataFrame(rows)


def paired_gap(out_dir, tag, world, a, b) -> tuple[float, float]:
    """mean and se of cost(b) - cost(a): positive means a is cheaper."""
    ca = np.load(out_dir / "episodes" / tag / f"{world}__{a}.npy")
    cb = np.load(out_dir / "episodes" / tag / f"{world}__{b}.npy")
    d = cb - ca
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def grade(out_dir: Path, rec: pd.DataFrame, pred: dict) -> pd.DataFrame:
    R = rec.set_index(["world", "rule"])
    rows = []
    for world, wtype in pred["worlds"].items():
        for clause in pred["clauses"][wtype]:
            kind = clause[0]
            if kind in ("rec_le", "rec_ge"):
                rules, t = clause[1], clause[2]
                vals = {r: R.loc[(world, r), "rec"] for r in rules}
                ok = all(v <= t for v in vals.values()) if kind == "rec_le" else all(v >= t for v in vals.values())
                detail = ", ".join(f"{r} {v:+.1%}" for r, v in vals.items())
                text = f"REC {'<=' if kind == 'rec_le' else '>='} {t:.0%} for {', '.join(rules)}"
            elif kind in ("better", "worse"):
                a, b = clause[1], clause[2]
                if kind == "better":
                    m, s = paired_gap(out_dir, "main", world, a, b)   # cost(b) - cost(a)
                    text = f"{a} cheaper than {b}"
                else:
                    m, s = paired_gap(out_dir, "main", world, b, a)   # cost(a) - cost(b)
                    text = f"{a} costlier than {b}"
                ok = m > 2 * s
                detail = f"difference {m:+.4f} ± {s:.4f} (needs > 2 s.e.)"
            elif kind == "worst_of":
                a, rules = clause[1], clause[2]
                means = {r: R.loc[(world, r), "mean"] for r in rules}
                ok = max(means, key=means.get) == a
                detail = ", ".join(f"{r} {v:.3f}" for r, v in means.items())
                text = f"{a} has the largest cost among {', '.join(rules)}"
            else:
                raise ValueError(kind)
            rows.append({"world": world, "type": wtype, "clause": text, "pass": bool(ok), "detail": detail})
    for kind, rule, t in pred["global"]:
        vals = {w: R.loc[(w, rule), "rec"] for w in pred["worlds"]}
        rows.append({"world": "ALL", "type": "global", "clause": f"{rule} REC <= {t:.0%} in every world",
                     "pass": all(v <= t for v in vals.values()),
                     "detail": ", ".join(f"{w} {v:+.1%}" for w, v in vals.items())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# figure (sequential single-hue ramp, binned at the prediction thresholds)
# ----------------------------------------------------------------------------------------------
RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
BINS = [-np.inf, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00, np.inf]
BIN_LABELS = ["< 2%", "2–5%", "5–10%", "10–20%", "20–50%", "50–100%", "≥ 100%"]
RULE_ORDER = [("none", "No control"), ("avg", "Averaging"), ("stakes", "Stakes weighting"), ("qmdp", "QMDP"),
              ("map", "Most likely regime (MAP)"), ("thompson", "Thompson"), ("siw", "SIW (primary)"),
              ("gbel18", "Belief-space library, 18 cases"), ("gbel60", "Belief-space library, 60 cases")]
WORLD_LABELS = {"AO-E": "AO-E", "AO-U": "AO-U", "XO-E": "XO-E", "XO-U": "XO-U",
                "XS-E": "XS-E", "XS-U": "XS-U", "AS-E": "AS-E", "AS-U": "AS-U"}


def plot_heatmap(rec: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    R = rec.set_index(["world", "rule"])["rec"]
    rules = [r for r, _ in RULE_ORDER if any((w, r) in R.index for w in BENCH)]
    labels = [lab for r, lab in RULE_ORDER if r in rules]
    M = np.array([[R.get((w, r), np.nan) for w in BENCH] for r in rules])
    cmap = ListedColormap(RAMP)
    norm = BoundaryNorm([-1e9, 0.02, 0.05, 0.10, 0.20, 0.50, 1.00, 1e9], cmap.N)
    surface, ink, ink2 = "#fcfcfb", "#0b0b0b", "#52514e"
    fig, ax = plt.subplots(figsize=(9.6, 0.52 * len(rules) + 2.2), facecolor=surface)
    ax.set_facecolor(surface)
    ax.pcolormesh(M, cmap=cmap, norm=norm, edgecolors=surface, linewidth=2)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            dark = norm(v) >= 4
            txt = f"{v:+.1%}" if abs(v) < 0.10 else f"{100 * v:+,.0f}%"
            ax.text(j + 0.5, i + 0.5, txt.replace("-", "−"),
                    ha="center", va="center", fontsize=8.5, color="#ffffff" if dark else ink)
    ax.set_xticks(np.arange(len(BENCH)) + 0.5, [WORLD_LABELS[w] for w in BENCH], fontsize=9, color=ink2)
    ax.set_yticks(np.arange(len(rules)) + 0.5, labels, fontsize=9, color=ink2)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(RAMP, BIN_LABELS)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=7, frameon=False,
              fontsize=8, labelcolor=ink2, handlelength=1.2, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.text(0.012, 0.965, "Percent above the Bayes-optimal cost, with ideal libraries and exact beliefs",
             fontsize=11, color=ink, ha="left", va="top")
    fig.text(0.012, 0.925, "A = regime revealed by acting, X = revealed passively;  O = opposite actions, "
             "S = same direction;  E = equal stakes, U = 4× stakes", fontsize=8, color=ink2, ha="left", va="top")
    fig.savefig(path, dpi=180, facecolor=surface)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--analyze-only", action="store_true", help="re-grade saved episodes without re-running")
    ap.add_argument("--out", default=str(results_root() / "i2"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        plot_heatmap(pd.read_csv(out_dir / "rule_rec.csv"), out_dir / "heatmap.png")
        return
    cfg = QUICK if args.quick else FULL
    pred = yaml.safe_load((ROOT / "configs" / "i2_predictions.yaml").read_text())
    if args.analyze_only:
        analyze(out_dir, pd.read_csv(out_dir / "raw_records.csv"), pred,
                json.loads((out_dir / "lambda_choice.json").read_text()))
        return
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    envd = {k: v.to_dict() for k, v in cells.items()}
    n = cfg["n"]
    t0 = time.time()
    records: list[dict] = []

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # ---------------- phase 1 ----------------
        futs = [pool.submit(task_bayes, w, envd[w], cfg["fine"], n, out_dir) for w in BENCH + DEV]
        siw_dev = []
        for w in ([] if confirmation() else DEV):            # E2: the weight chosen in development is frozen
            for lam in pred["lambda_grid"]:
                siw_dev.append(pool.submit(task_rules, w, envd[w], [(f"siw_lam{lam}", "siw", {"lam": lam})], n, out_dir))
            for kap in pred["kappa_grid"]:
                siw_dev.append(pool.submit(task_rules, w, envd[w], [(f"siw_kap{kap}", "siw", {"kappa": kap})], n, out_dir))
        futs += siw_dev
        futs += [pool.submit(task_rules, w, envd[w], SIMPLE, n, out_dir) for w in BENCH + DEV]
        for f in futs:
            records.extend(f.result())
        log("phase 1 done (references, simple rules, SIW grid on development worlds)")

        # ---------------- lambda selection (development worlds only) ----------------
        rec1 = rec_table(out_dir, "main", pd.DataFrame(records))
        if confirmation():
            choice = json.loads((development_results() / "i2" / "lambda_choice.json").read_text())
            primary = choice["primary"]
            save_json(choice, out_dir / "lambda_choice.json")
            log(f"frozen in development: {choice}")
        else:
            dev = rec1[rec1.world.isin(DEV) & rec1.rule.str.startswith("siw_")]
            sel = dev.pivot_table(index="rule", columns="world", values="rec")
            sel["worst"] = sel.max(axis=1)
            sel = sel.reset_index()
            sel["form"] = np.where(sel.rule.str.startswith("siw_lam"), "lambda", "kappa")
            sel["value"] = sel.rule.str.replace("siw_lam", "").str.replace("siw_kap", "").astype(float)
            best_l = sel[sel.form == "lambda"].sort_values(["worst", "value"]).iloc[0]
            best_k = sel[sel.form == "kappa"].sort_values(["worst", "value"]).iloc[0]
            primary = "lambda" if best_l.worst <= best_k.worst else "kappa"
            choice = {"lambda": float(best_l.value), "lambda_worst_dev_rec": float(best_l.worst),
                      "kappa": float(best_k.value), "kappa_worst_dev_rec": float(best_k.worst), "primary": primary}
            sel.to_csv(out_dir / "lambda_selection.csv", index=False)
            save_json(choice, out_dir / "lambda_choice.json")
            log(f"frozen on development worlds: {choice}")

        # ---------------- phase 2: SIW on benchmark worlds ----------------
        siw_rules = [("siw_lambda", "siw", {"lam": choice["lambda"]}), ("siw_kappa", "siw", {"kappa": choice["kappa"]})]
        futs = [pool.submit(task_rules, w, envd[w], [r], n, out_dir) for w in BENCH + DEV for r in siw_rules]
        for f in futs:
            records.extend(f.result())
        log("phase 2 done (SIW on the eight benchmark worlds)")

        # ---------------- phase 3: robustness sweeps ----------------
        prim = siw_rules[0] if primary == "lambda" else siw_rules[1]
        sweep_rules = [("avg", "avg", {}), ("stakes", "stakes", {}), ("map", "map", {}), ("siw", prim[1], prim[2])]
        variants = []
        for w in SWEEP_WORLDS:
            base = cells[w]
            for stay in (0.9, 0.95, 0.98, 0.995):
                T = ((stay, 1 - stay), (1 - stay, stay))
                variants.append((f"persist{stay}", w, base.replace(T=T), None))
            for mult in (0.5, 2.0):
                variants.append((f"noise{mult}", w, base.replace(sigma=base.sigma * mult), None))
            for b0 in ((0.7, 0.3), (0.95, 0.05)):
                variants.append((f"start{b0[0]}", w, base, b0))
        futs = []
        for tag, w, env, b0 in variants:
            futs.append(pool.submit(task_bayes, w, env.to_dict(), cfg["base"], n, out_dir, tag, b0, False))
            futs.append(pool.submit(task_rules, w, env.to_dict(), sweep_rules, n, out_dir, tag, b0))
        for f in futs:
            records.extend(f.result())
        log("phase 3 done (robustness sweeps)")

    recs = pd.DataFrame(records)
    recs.to_csv(out_dir / "raw_records.csv", index=False)
    save_json(run_manifest(experiment="I2", quick=args.quick, config=cfg, eval_seed=EVAL_SEED, choice=choice,
                           wall_seconds=time.time() - t0), out_dir / "manifest.json")
    analyze(out_dir, recs, pred, choice)
    log(f"done -> {out_dir}")


def analyze(out_dir: Path, recs: pd.DataFrame, pred: dict, choice: dict) -> None:
    """REC tables, prediction grading, figure and summary from the saved per-episode costs."""
    primary = choice["primary"]
    ep = out_dir / "episodes" / "main"
    alias = recs[(recs.tag == "main") & (recs.rule == f"siw_{primary}")].copy()
    for w in alias.world:                       # "siw" = the primary form, as in the predictions file
        np.save(ep / f"{w}__siw.npy", np.load(ep / f"{w}__siw_{primary}.npy"))
    alias["rule"] = "siw"
    recs = pd.concat([recs[~((recs.tag == "main") & (recs.rule == "siw"))], alias], ignore_index=True)
    rec = rec_table(out_dir, "main", recs)
    rec.to_csv(out_dir / "rule_rec.csv", index=False)
    sweeps = pd.concat([rec_table(out_dir, tag, recs) for tag in recs.tag.unique() if tag != "main"], ignore_index=True)
    sweeps.to_csv(out_dir / "sweeps.csv", index=False)
    checks = grade(out_dir, rec, pred)
    checks.to_csv(out_dir / "predictions_check.csv", index=False)
    plot_heatmap(rec, out_dir / "heatmap.png")
    write_summary(out_dir, rec, checks, sweeps, choice, pred)


def write_summary(out_dir, rec, checks, sweeps, choice, pred) -> None:
    R = rec.set_index(["world", "rule"])
    worlds_pass = checks[checks.world != "ALL"].groupby("world")["pass"].all()
    n_pass = int(worlds_pass.sum())
    glob = bool(checks[checks.world == "ALL"]["pass"].all())
    lines = ["# I2 (A2) diagnosis with ideal libraries", "",
             f"SIW information weight chosen on development worlds: constant λ = {choice['lambda']} "
             f"(worst development REC {choice['lambda_worst_dev_rec']:+.1%}); dimensionless κ = {choice['kappa']} "
             f"(worst {choice['kappa_worst_dev_rec']:+.1%}). Primary form: **{choice['primary']}**.", "",
             f"**Pre-registered success criterion:** {pred['success']}. "
             f"Result: **{n_pass}/8 worlds pass all clauses; global clause {'holds' if glob else 'fails'}** -> "
             f"**{'SUCCESS' if (n_pass >= 7 and glob) else 'NOT MET'}**.", "",
             "## Percent above the Bayes-optimal cost (REC), mean [95% interval]", "",
             "| Rule | " + " | ".join(BENCH) + " |", "|---|" + "---|" * len(BENCH)]
    for r, lab in RULE_ORDER:
        if not any((w, r) in R.index for w in BENCH):
            continue
        cells_ = []
        for w in BENCH:
            if (w, r) in R.index:
                x = R.loc[(w, r)]
                cells_.append(f"{x.rec:+.1%} [{x.rec_lo:+.1%}, {x.rec_hi:+.1%}]")
            else:
                cells_.append("")
        lines.append(f"| {lab} | " + " | ".join(cells_) + " |")
    lines += ["", "## Prediction checks", "", "| World | Clause | Pass | Detail |", "|---|---|---|---|"]
    for _, c in checks.iterrows():
        lines.append(f"| {c.world} | {c.clause} | {'✓' if c['pass'] else '✗'} | {c.detail} |")
    lines += ["", "## Robustness sweeps (REC vs the base-grid Bayes agent of each variant)", "",
              "| World | Variant | Averaging | Stakes | MAP | SIW |", "|---|---|---|---|---|---|"]
    S = sweeps.set_index(["world", "tag", "rule"])
    for w in SWEEP_WORLDS:
        for tag in sorted(sweeps[sweeps.world == w].tag.unique()):
            vals = [S.loc[(w, tag, r), "rec"] if (w, tag, r) in S.index else np.nan for r in ("avg", "stakes", "map", "siw")]
            lines.append(f"| {w} | {tag} | " + " | ".join(f"{v:+.1%}" for v in vals) + " |")
    lines += ["", "Development worlds (used only to choose SIW's weight):", ""]
    for w in DEV:
        vals = []
        for r in ("avg", "stakes", "qmdp", "map", "thompson", "siw", "gbel18", "gbel60"):
            if (w, r) in R.index:
                vals.append(f"{r} {R.loc[(w, r), 'rec']:+.1%}")
        lines.append(f"- {w}: " + ", ".join(vals))
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
