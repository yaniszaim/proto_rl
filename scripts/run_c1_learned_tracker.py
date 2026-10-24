#!/usr/bin/env python
"""Experiment C1 (M4): the regime model learned from data. Protocol: configs/c1_protocol.yaml.

For each key world, the regime model (A, g_z, d_z, sigma, T) is fitted from exploratory trajectories, either with
regime labels (supervised) or without them (EM, five random starts, chosen by held-out likelihood). SIW is then
trained exactly as in B1b, except that the agent uses the fitted world everywhere it used the true one: its tracker,
SIW's information term (kappa = nu x kappa_crit of the fitted world) and the stakes (Riccati curvature of the
fitted world). Scored on the shared tape against the true-model Bayes agent (I2), with the dynamics always true.

Outputs: results/c1/{models.csv, em_starts.csv, runs.csv, summary.csv, predictions_check.csv, SUMMARY.md,
manifest.json}; per-episode costs in results/c1/episodes/ (git-ignored).

Usage:  python scripts/run_c1_learned_tracker.py [--workers 8] [--smoke]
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
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.filters.switching_regression import SwitchingRegression
from protorl.utils import eval_seed, results_root, run_manifest, save_json
from run_b1_learned_libraries import kappa_crit, reference_paths

EVAL_SEED, N_EVAL = eval_seed(), 4000           # 10001; a fresh tape in E2 confirmation runs


def collect(env, n_ep: int, seed: int):
    """Exploratory trajectories (uniform random actions): states, actions, next states, true regimes."""
    tape = make_tape(env, n_ep, seed=seed)
    rng = np.random.default_rng(seed + 1)
    x, X, A, Xn = tape.x0.copy(), [], [], []
    for t in range(env.horizon):
        a = rng.uniform(-env.a_max, env.a_max, n_ep)
        xn, _ = env.step(x, a, tape.z[t], tape.eps[t])
        X.append(x); A.append(a); Xn.append(xn); x = xn
    return np.array(X).T, np.array(A).T, np.array(Xn).T, tape.z.T


def task_learn(key: str, env_dict: dict, model_dict: dict, tracker: str, seed: int, nu: float, cfg_dict: dict,
               bayes_path: str, out: str, tag: str) -> dict:
    import torch

    from protorl.actors import extract_medoids
    from protorl.actors.torch_prototypes import TorchPrototypeActor
    from protorl.agents import TD3Config
    from protorl.agents.td3_belief import train_td3_belief
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known

    torch.set_num_threads(1)
    env, model = SwitchingLQ.from_dict(env_dict), SwitchingLQ.from_dict(model_dict)
    msol = solve_regime_known(model)
    kappa = nu * kappa_crit(model)

    def make_actor(states, regimes):
        mean, std = np.array([states.mean()]), np.array([states.std()])
        protos = []
        for i in range(env.R):
            pool = states[regimes == i]
            if len(pool) < 20 * 8:
                pool = states
            protos.append(np.sort(pool[extract_medoids((pool - mean) / std, 8, seed=seed)]))
        return TorchPrototypeActor(np.stack(protos), tau=0.25, a_max=env.a_max, mean=mean, std=std)

    agent, info = train_td3_belief(env, make_actor, TD3Config(**cfg_dict), seed=seed, rule="siw", stakes="exact",
                                   exact_stakes=msol.D[0], kappa=kappa, log=lambda m: None, model_env=model)
    res = rollout(env, make_tape(env, N_EVAL, seed=EVAL_SEED), agent.policy(), filt=ExactFilter(model))
    bayes = np.load(bayes_path)
    d = res.costs - bayes
    ep = Path(out) / "episodes" / tag
    ep.mkdir(parents=True, exist_ok=True)
    np.save(ep / f"{key}__{tracker}_s{seed}.npy", res.costs)
    return {"tag": tag, "world": key, "tracker": tracker, "seed": seed, "kappa": kappa, "mean": res.mean,
            "bayes": bayes.mean(), "rec": d.mean() / bayes.mean(), "rec_se": d.std(ddof=1) / np.sqrt(len(d)) / bayes.mean(),
            "detection_delay": res.mean_delay, "miss_rate": res.miss_rate, "train_secs": info["secs"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(results_root() / "c1"))
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "c1_protocol.yaml"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    proto = yaml.safe_load(Path(args.protocol).read_text())
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    from protorl.agents import TD3Config
    cfg = replace(TD3Config(), refresh_steps=tuple(proto["recipe"]["refresh_steps"]))
    nu, seeds, worlds = float(proto["recipe"]["nu"]), proto["seeds"], proto["worlds"]
    data, sens = proto["data"], proto["sensitivity"]
    if args.smoke:
        cfg = replace(cfg, total_steps=12_000, warmup=4_000, eval_every=4_000, refresh_steps=(8_000,))
        seeds, worlds = [0], worlds[:2]
        sens = {**sens, "seeds": [0]}
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    # ---------------- fit the regime models ----------------
    models, starts, model_rows = {}, [], []
    for budget, n_fit in (("main", data["fit_episodes"]), ("small", sens["fit_episodes"])):
        for w in (worlds if budget == "main" else sens["worlds"]):
            env = cells[w]
            X, A, Xn, Z = collect(env, n_fit, data["fit_seed"])
            Xv, Av, Xnv, _ = collect(env, data["val_episodes"], data["val_seed"])
            sup = SwitchingRegression.fit_supervised(X, A, Xn, Z)
            em, recs = SwitchingRegression.fit_em(X, A, Xn, n_init=data["em_starts"], seed=data["em_seed"],
                                                  X_val=Xv, A_val=Av, Xn_val=Xnv)
            for r in recs:
                g = np.array(r["g"])
                ok = (min(np.abs(g - env.g_arr).max(), np.abs(g[::-1] - env.g_arr).max()) <= 0.05
                      and abs(r["sigma"] - env.sigma) <= 0.02)
                starts.append({"budget": budget, "world": w, **{k: v for k, v in r.items() if k not in ("g", "d", "T")},
                               "g": json.dumps(np.round(r["g"], 4).tolist()), "recovered": bool(ok)})
            for name, m in (("supervised", sup), ("unsupervised", em)):
                a = m.align_to(env)               # regime order only (a relabelling: no information for the agent), so
                models[(budget, w, name)] = a.to_env(env)   # detection metrics compare beliefs with the right regime
                model_rows.append({"budget": budget, "world": w, "tracker": name, "A": a.A, "g0": a.g[0], "g1": a.g[1],
                                   "d0": a.d[0], "d1": a.d[1], "sigma": a.sigma, "stay0": a.T[0, 0], "stay1": a.T[1, 1],
                                   "true_g": json.dumps(list(env.g)), "true_sigma": env.sigma})
    pd.DataFrame(model_rows).to_csv(out / "models.csv", index=False)
    pd.DataFrame(starts).to_csv(out / "em_starts.csv", index=False)
    log("models fitted")

    # ---------------- train SIW with the learned trackers ----------------
    jobs = [("main", w, tr, s) for w in worlds for tr in ("supervised", "unsupervised") for s in seeds]
    jobs += [("small", w, tr, s) for w in sens["worlds"] for tr in ("supervised", "unsupervised") for s in sens["seeds"]]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(task_learn, w, cells[w].to_dict(), models[(b, w, tr)].to_dict(), tr, s, nu, asdict(cfg),
                            str(reference_paths(w)[0]), str(out), b) for b, w, tr, s in jobs]
        for i, f in enumerate(futs):
            rows.append(f.result())
            if (i + 1) % 8 == 0:
                log(f"{i + 1}/{len(futs)} learning runs done")
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    summ = summarize(runs)
    summ.to_csv(out / "summary.csv", index=False)
    checks = grade(summ, pd.DataFrame(starts), proto) if not args.smoke else pd.DataFrame()
    checks.to_csv(out / "predictions_check.csv", index=False)
    save_json(run_manifest(experiment="C1", smoke=args.smoke, td3=asdict(cfg), nu=nu, data=data, sensitivity=sens,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    write_summary(out, summ, checks, pd.DataFrame(model_rows), pd.DataFrame(starts), proto)
    log(f"done -> {out}")


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (tag, w, tr), g in runs.groupby(["tag", "world", "tracker"]):
        n, m = len(g), g.rec.mean()
        half = stats.t.ppf(0.975, n - 1) * g.rec.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
        rows.append({"budget": tag, "world": w, "tracker": tr, "n_seeds": n, "rec_mean": m, "rec_lo": m - half,
                     "rec_hi": m + half, "detection_delay": g.detection_delay.mean(), "miss_rate": g.miss_rate.mean()})
    return pd.DataFrame(rows)


def b1b_reference() -> pd.DataFrame:
    b = pd.read_csv(results_root() / "b1b" / "summary.csv")
    return b[b.stakes == "exact"].set_index(["world", "rule"])


def grade(summ: pd.DataFrame, starts: pd.DataFrame, proto: dict) -> pd.DataFrame:
    ref = b1b_reference()
    S = summ[summ.budget == "main"].set_index(["world", "tracker"]).rec_mean
    rows = []
    for tracker, need in (("supervised", 0.90), ("unsupervised", 0.80)):
        kept = {}
        for w in proto["graded_worlds"]:
            gain_exact = ref.loc[(w, "avg"), "rec_mean"] - ref.loc[(w, "siw"), "rec_mean"]
            kept[w] = (ref.loc[(w, "avg"), "rec_mean"] - S[(w, tracker)]) / gain_exact
        rows.append({"id": f"{tracker}_keeps_{int(need * 100)}pct", "pass": all(k >= need for k in kept.values()),
                     "detail": ", ".join(f"{w} keeps {k:.1%} of SIW's gain over averaging" for w, k in kept.items())})
    st = starts[starts.budget == "main"]
    rec = st.groupby("world").recovered.sum()
    rows.append({"id": "em_recovers_4_of_5", "pass": bool((rec >= 4).all()),
                 "detail": ", ".join(f"{w} {int(v)}/{proto['data']['em_starts']}" for w, v in rec.items())})
    return pd.DataFrame(rows)


def write_summary(out, summ, checks, models, starts, proto) -> None:
    ref = b1b_reference()
    lines = ["# C1 (M4): SIW with the regime model learned from data", ""]
    if len(checks):
        ok = bool(checks["pass"].all())
        lines += [f"**Pre-registered success (plan C1):** -> **{'MET' if ok else 'NOT MET'}**.", "",
                  "| Check | Pass | Detail |", "|---|---|---|"]
        lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
        lines.append("")
    lines += ["## REC vs the true-model Bayes agent (mean over seeds [95% t-interval])", "",
              "| Data | World | Tracker | REC | Detection delay | Missed switches | SIW, exact tracker (B1b) | Averaging (B1b) |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in summ.sort_values(["budget", "world", "tracker"]).iterrows():
        ci = f" [{r.rec_lo:+.1%}, {r.rec_hi:+.1%}]" if r.n_seeds > 1 else ""
        lines.append(f"| {r.budget} | {r.world} | {r.tracker} | {r.rec_mean:+.1%}{ci} | {r.detection_delay:.1f} | "
                     f"{r.miss_rate:.1%} | {ref.loc[(r.world, 'siw'), 'rec_mean']:+.1%} | {ref.loc[(r.world, 'avg'), 'rec_mean']:+.1%} |")
    lines += ["", "## Fitted models (regimes aligned to the true world for reporting)", "",
              "| Data | World | Tracker | A | g | d | sigma | stay | true g, sigma |", "|---|---|---|---|---|---|---|---|---|"]
    for _, m in models.iterrows():
        lines.append(f"| {m.budget} | {m.world} | {m.tracker} | {m.A:.3f} | ({m.g0:+.3f}, {m.g1:+.3f}) | ({m.d0:+.3f}, {m.d1:+.3f}) | "
                     f"{m.sigma:.3f} | ({m.stay0:.3f}, {m.stay1:.3f}) | {m.true_g}, {m.true_sigma} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
