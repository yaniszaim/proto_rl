#!/usr/bin/env python
"""C2: what counts as a regime -- choosing the number of regimes by fit or by the return of the resulting policy.
Protocol: configs/c2_protocol.yaml.

For each world and data seed: trajectories from the world's data-collecting policy (C1's budget); one- and two-regime
switching regressions fitted by EM with per-regime noise; the agent built from each fitted model (its regime-known
controllers as ideal libraries, the exact filter on the fitted model, SIW with C1b's capped information weight; a
one-regime model acts through its single controller). The fit criterion picks the lower BIC. The return criterion
picks the smallest number of regimes whose validation cost, in the true world, is within the tolerance of the best
candidate's. Both choices are scored on the shared test tape against the true-model Bayes agent.

Usage:  python scripts/run_c2_regime_selection.py [--workers 2] [--smoke]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.references import solve_belief_dp
from protorl.utils import eval_seed, results_root, run_manifest, save_json
from c2_calibration import behavior_data
from run_b1_learned_libraries import kappa_crit

BASE = dict(nx=201, n_belief=51, na=41, ne=12)                    # the Bayes grid of I1/I2


def worlds(proto: dict) -> dict[str, tuple[SwitchingLQ, float]]:
    base = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")[proto["base_world"]]
    out = {}
    for name, spec in proto["worlds"].items():
        ch = {k: tuple(v) if isinstance(v, list) else v for k, v in (spec.get("changes") or {}).items()}
        out[name] = (base.replace(name=f"C2-{name}", **ch), float(spec["data_scale"]))
    return out


def task_bayes(name: str, env_dict: dict, ev: dict, out: str) -> tuple[str, str]:
    env = SwitchingLQ.from_dict(env_dict)
    dp = solve_belief_dp(env, xmax=5.0, **BASE)
    path = Path(out) / "episodes" / f"{name}__bayes.npy"
    np.save(path, rollout(env, make_tape(env, ev["test_n"], seed=ev["test_seed"]), dp.policy(), track_delays=False).costs)
    return name, str(path)


def task(name: str, env_dict: dict, scale: float, seed: int, proto: dict, out: str) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.filters.switching_regression import SwitchingRegression
    from protorl.references import solve_regime_known

    env = SwitchingLQ.from_dict(env_dict)
    data, ag, ev = proto["data"], proto["agent"], proto["evaluation"]
    X, A, Xn = behavior_data(env, data["fit_episodes"], seed, scale)
    Xv, Av, Xnv = behavior_data(env, data["val_episodes"], seed + 1000, scale)
    rows = []
    for R in proto["candidates"]:
        m, _ = SwitchingRegression.fit_em(X, A, Xn, R=R, n_init=data["em_starts"], seed=data["em_seed"],
                                          X_val=Xv, A_val=Av, Xn_val=Xnv, shared_sigma=False)
        model = m.to_env(env)
        kappa = min(ag["nu"] * kappa_crit(model), ag["kappa_max"])
        pol = FrozenLibraryPolicy(solve_regime_known(model), "siw", kappa=kappa)
        res = {}
        for split in ("val", "test"):
            tape = make_tape(env, ev[f"{split}_n"], seed=ev[f"{split}_seed"])
            res[split] = rollout(env, tape, pol, filt=ExactFilter(model), track_delays=False).costs
        np.save(Path(out) / "episodes" / f"{name}__s{seed}__R{R}.npy", res["test"])
        g = np.sort(m.g)
        rows.append({"world": name, "seed": seed, "R": R, "bic": m.bic(X.size), "train_loglik": m.loglik,
                     "val_loglik": m.log_likelihood(Xv, Av, Xnv), "n_params": m.n_params(), "kappa": kappa,
                     "g": str(np.round(g, 3).tolist()), "sigma": str(np.round(np.atleast_1d(m.sigma), 3).tolist()),
                     "val_cost": float(res["val"].mean()), "test_cost": float(res["test"].mean())})
    return rows


def choose(runs: pd.DataFrame, tol: float) -> pd.DataFrame:
    rows = []
    for (w, s), g in runs.groupby(["world", "seed"]):
        g = g.set_index("R")
        fit = int(g.bic.idxmin())
        best = g.val_cost.min()
        ret = int(min(R for R in g.index if g.val_cost[R] <= best * (1 + tol)))
        rows.append({"world": w, "seed": s, "fit_choice": fit, "return_choice": ret,
                     "rec_fit_choice": g.rec[fit], "rec_return_choice": g.rec[ret]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true", help="one seed, tiny tapes and data, separate output folder")
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "c2_protocol.yaml"))
    args = ap.parse_args()
    proto = yaml.safe_load(Path(args.protocol).read_text())
    out = results_root() / ("c2_smoke" if args.smoke else "c2")
    if args.smoke:
        proto["data_seeds"] = proto["data_seeds"][:1]
        proto["data"].update(fit_episodes=10, val_episodes=5, em_starts=2)
        proto["evaluation"].update(val_n=50, test_n=100)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    W, ev, t0 = worlds(proto), proto["evaluation"], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        bayes = {}
        for name, (env, _) in W.items():                          # AO-E's Bayes costs exist from I2 (same tape)
            p = results_root() / "i2" / "episodes" / "main" / f"{proto['base_world']}__bayes.npy"
            same_tape = ev["test_seed"] == eval_seed() and ev["test_n"] == 4000          # I2's tape
            if env == load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")[proto["base_world"]].replace(name=env.name) \
                    and same_tape and p.exists() and not args.smoke:
                bayes[name] = str(p)
        futs = [pool.submit(task_bayes, n, W[n][0].to_dict(), ev, str(out)) for n in W if n not in bayes]
        jobs = [pool.submit(task, n, env.to_dict(), sc, s, proto, str(out)) for n, (env, sc) in W.items()
                for s in proto["data_seeds"]]
        bayes.update(dict(f.result() for f in futs))
        rows = []
        for f in as_completed(jobs):
            r = f.result()
            rows += r
            print(f"[{time.time() - t0:5.0f}s] {r[0]['world']} seed {r[0]['seed']}: " +
                  "; ".join(f"R={x['R']} BIC {x['bic']:.0f} val {x['val_cost']:.3f}" for x in r), flush=True)
    runs = pd.DataFrame(rows)
    J = {n: float(np.load(p).mean()) for n, p in bayes.items()}
    runs["rec"] = [(c - J[w]) / J[w] for w, c in zip(runs.world, runs.test_cost)]
    runs = runs.sort_values(["world", "seed", "R"])
    runs.to_csv(out / "runs.csv", index=False)
    ch = choose(runs, proto["criteria"]["return_tolerance"])
    ch.to_csv(out / "choices.csv", index=False)
    save_json(run_manifest(experiment="C2", smoke=args.smoke, protocol=proto, bayes_cost=J, wall_seconds=time.time() - t0),
              out / "manifest.json")
    write_summary(out, proto, runs, ch)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


def write_summary(out: Path, proto: dict, runs: pd.DataFrame, ch: pd.DataFrame) -> None:
    rel = {n: int(s["relevant_regimes"]) for n, s in proto["worlds"].items()}
    k = proto["criteria"]
    need = k["min_seeds"]
    n_seeds = len(proto["data_seeds"])
    count = lambda w, col, R: int((ch[ch.world == w][col] == R).sum())
    mean = lambda w, col: float(ch[ch.world == w][col].mean())
    checks = []
    w = "nuisance"
    checks.append({"id": "nuisance_return_merges", "pass": count(w, "return_choice", 1) >= need,
                   "detail": f"return picks 1 regime in {count(w, 'return_choice', 1)}/{n_seeds} seeds (fit picks 1 in {count(w, 'fit_choice', 1)})"})
    d = mean(w, "rec_return_choice") - mean(w, "rec_fit_choice")
    checks.append({"id": "nuisance_return_no_worse", "pass": d <= k["nuisance_max_rec_loss"],
                   "detail": f"test REC of the return choice minus the fit choice {d:+.2%} (allowed up to {k['nuisance_max_rec_loss']:+.0%})"})
    w = "hard"
    premise = count(w, "fit_choice", 1) >= need
    checks.append({"id": "hard_premise_fit_merges", "pass": premise,
                   "detail": f"fit picks 1 regime in {count(w, 'fit_choice', 1)}/{n_seeds} seeds (premise; else the hard world is uninformative)"})
    checks.append({"id": "hard_return_keeps", "pass": count(w, "return_choice", 2) >= need,
                   "detail": f"return picks 2 regimes in {count(w, 'return_choice', 2)}/{n_seeds} seeds"})
    d = mean(w, "rec_fit_choice") - mean(w, "rec_return_choice")
    checks.append({"id": "hard_return_better", "pass": d >= k["hard_min_rec_gain"],
                   "detail": f"test REC of the fit choice minus the return choice {d:+.2%} (required at least {k['hard_min_rec_gain']:+.0%})"})
    w = "control"
    both = int(((ch[ch.world == w].fit_choice == 2) & (ch[ch.world == w].return_choice == 2)).sum())
    checks.append({"id": "control_both_keep", "pass": both >= need,
                   "detail": f"both criteria pick 2 regimes in {both}/{n_seeds} seeds"})
    checks = pd.DataFrame(checks)
    checks.to_csv(out / "predictions_check.csv", index=False)
    graded = checks[checks.id != "hard_premise_fit_merges"]
    verdict = "MET" if bool(graded["pass"].all()) else "NOT MET"
    if not premise:
        verdict += " (the hard world is uninformative: its premise failed)"
    lines = ["# C2: what counts as a regime -- choosing the number of regimes by fit (BIC) or by return", "",
             f"**Pre-registered success (plan C2):** choosing by return merges the nuisance regimes with equal or better "
             f"return and a smaller library, and keeps decision-relevant regimes that choosing by fit merges -> **{verdict}**.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "Per world: how often each criterion picks each number of regimes, and the mean test REC (vs the true-model "
              "Bayes agent) of each choice and of each candidate.", "",
              "| World | Decision-relevant regimes | Fit picks 1 / 2 | Return picks 1 / 2 | REC, fit choice | REC, return choice | "
              "REC, 1 regime | REC, 2 regimes |", "|---|---|---|---|---|---|---|---|"]
    for w in proto["worlds"]:
        c, r = ch[ch.world == w], runs[runs.world == w]
        lines.append(f"| {w} | {rel[w]} | {(c.fit_choice == 1).sum()} / {(c.fit_choice == 2).sum()} | "
                     f"{(c.return_choice == 1).sum()} / {(c.return_choice == 2).sum()} | {c.rec_fit_choice.mean():+.2%} | "
                     f"{c.rec_return_choice.mean():+.2%} | {r[r.R == 1].rec.mean():+.2%} | {r[r.R == 2].rec.mean():+.2%} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
