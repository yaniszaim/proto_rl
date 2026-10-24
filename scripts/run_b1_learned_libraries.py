#!/usr/bin/env python
"""Experiment B1 (M1): SIW with learned libraries, regime hidden. Protocol: configs/b1_protocol.yaml.

Step 0 (development worlds only): choose nu in kappa = nu * kappa_crit(world) with ideal libraries,
         over dev_E1-S/A/M x sigma multipliers {0.5, 1, 2}; smallest worst-case REC.
Step 1: TD3 learns the libraries with the rule inside the learner (siw / avg / map), the regime
         hidden and the exact tracker's belief; 8 cases per regime, temperature 0.25 (from A4).
Every run is scored on the shared tape (seed 10001, N = 4000) against the I2 Bayes run of its
world (paired), and each learned library is also scored alone with the regime known (fidelity).

Outputs: results/b1/{nu_selection.csv, nu_choice.json, runs.csv, summary.csv, predictions_check.csv,
SUMMARY.md, manifest.json}; per-episode costs in results/b1/episodes/ (git-ignored).

Usage:  python scripts/run_b1_learned_libraries.py [--workers 8] [--smoke]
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

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from protorl.actors import FrozenLibraryPolicy
from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.references import solve_belief_dp, solve_regime_known
from protorl.utils import eval_seed, results_root, run_manifest, save_json

EVAL_SEED, N_EVAL = eval_seed(), 4000           # 10001; a fresh tape in E2 confirmation runs
BASE = dict(nx=201, n_belief=51, na=41, ne=12)
I2_EP = results_root() / "i2" / "episodes"


def kappa_crit(env) -> float:
    """P6's threshold in the information weight's units; with per-regime noise, the regime-average noise variance."""
    if env.R != 2:
        return 1.0                                                                       # no second regime to probe
    g0, g1 = env.g
    s2 = float(np.mean(env.sigma_arr ** 2))
    return 2 * s2 / ((g0 - g1) ** 2 * env.a_max ** 2) if g0 != g1 else 1.0   # passive: immaterial (P4)


def world_env(cells: dict, key: str):
    """Benchmark worlds by name; 'AO-E-noise2' is AO-E with doubled noise (the A2 sweep variant)."""
    if key.endswith("-noise2"):
        base = cells[key[: -len("-noise2")]]
        return base.replace(sigma=base.sigma * 2.0)
    return cells[key]


def reference_paths(key: str) -> tuple[Path, Path]:
    if key.endswith("-noise2"):
        w = key[: -len("-noise2")]
        return I2_EP / "noise2.0" / f"{w}__bayes.npy", I2_EP / "noise2.0" / f"{w}__oracle.npy"
    return I2_EP / "main" / f"{key}__bayes.npy", I2_EP / "main" / f"{key}__oracle.npy"


# ---------------------------------------------------------------------------------------------- step 0
def task_dev_bayes(name: str, env_dict: dict, out: str) -> str:
    env = SwitchingLQ.from_dict(env_dict)
    dp = solve_belief_dp(env, xmax=5.0, **BASE)
    res = rollout(env, make_tape(env, N_EVAL, seed=EVAL_SEED), dp.policy(), track_delays=False)
    path = Path(out) / f"{name}__bayes.npy"
    np.save(path, res.costs)
    return str(path)


def task_dev_siw(name: str, env_dict: dict, nu: float) -> tuple[str, float, np.ndarray]:
    env = SwitchingLQ.from_dict(env_dict)
    sol = solve_regime_known(env)
    res = rollout(env, make_tape(env, N_EVAL, seed=EVAL_SEED),
                  FrozenLibraryPolicy(sol, "siw", kappa=nu * kappa_crit(env)), track_delays=False)
    return name, nu, res.costs


# ---------------------------------------------------------------------------------------------- step 1
def task_learn(key: str, env_dict: dict, rule: str, seed: int, stakes: str, kappa: float, cfg_dict: dict,
               bayes_path: str, oracle_path: str, out: str, tag: str) -> dict:
    import torch

    from protorl.actors import extract_medoids
    from protorl.actors.torch_prototypes import TorchPrototypeActor
    from protorl.agents import TD3Config
    from protorl.agents.td3_belief import train_td3_belief

    torch.set_num_threads(1)
    env = SwitchingLQ.from_dict(env_dict)
    sol = solve_regime_known(env)
    cfg = TD3Config(**cfg_dict)

    def make_actor(states, regimes):
        mean, std = np.array([states.mean()]), np.array([states.std()])
        protos = []
        for i in range(env.R):
            pool = states[regimes == i]
            if len(pool) < 20 * 8:                   # the tracker rarely favoured this regime: use every state
                pool = states
            protos.append(np.sort(pool[extract_medoids((pool - mean) / std, 8, seed=seed)]))
        return TorchPrototypeActor(np.stack(protos), tau=0.25, a_max=env.a_max, mean=mean, std=std)

    curve_tape = make_tape(env, 500, seed=11)
    agent, info = train_td3_belief(env, make_actor, cfg, seed=seed, rule=rule, stakes=stakes,
                                   exact_stakes=sol.D[0], kappa=kappa,
                                   eval_fn=lambda a: rollout(env, curve_tape, a.policy(), track_delays=False).mean,
                                   log=lambda m: None)
    tape = make_tape(env, N_EVAL, seed=EVAL_SEED)
    res = rollout(env, tape, agent.policy())
    bayes, oracle = np.load(bayes_path), np.load(oracle_path)
    d = res.costs - bayes
    lib = agent.actor.to_library()

    def library_alone(t, x, b, z):                  # fidelity: each library used alone when its regime is known
        return lib.recommendations(np.asarray(x))[np.arange(len(x)), z]

    fid = rollout(env, tape, library_alone, oracle=True, track_delays=False)
    label = f"{key}__{rule}{'' if stakes == 'exact' else '_' + stakes}_s{seed}"
    ep = Path(out) / "episodes" / tag
    ep.mkdir(parents=True, exist_ok=True)
    np.save(ep / f"{label}.npy", res.costs)
    return {"tag": tag, "world": key, "rule": rule, "stakes": stakes, "seed": seed, "kappa": kappa,
            "mean": res.mean, "bayes": bayes.mean(), "rec": d.mean() / bayes.mean(),
            "rec_se": d.std(ddof=1) / np.sqrt(len(d)) / bayes.mean(), "detection_delay": res.mean_delay,
            "fidelity_rec": (fid.costs - oracle).mean() / oracle.mean(), "train_secs": info["secs"],
            "curve": json.dumps([round(h["eval"], 4) for h in info["history"]]),
            "case_states": json.dumps(lib.states[..., 0].round(4).tolist()),
            "case_actions": json.dumps(lib.actions.round(4).tolist())}


# ---------------------------------------------------------------------------------------------- analysis
def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (world, rule, st), g in runs.groupby(["world", "rule", "stakes"]):
        n, m, sd = len(g), g.rec.mean(), g.rec.std(ddof=1) if len(g) > 1 else np.nan
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
        rows.append({"world": world, "rule": rule, "stakes": st, "n_seeds": n, "rec_mean": m, "rec_lo": m - half,
                     "rec_hi": m + half, "rec_worst": g.rec.max(), "fidelity_mean": g.fidelity_rec.mean(),
                     "detection_delay": g.detection_delay.mean()})
    return pd.DataFrame(rows)


def grade(summ: pd.DataFrame, proto: dict) -> pd.DataFrame:
    S = summ[summ.stakes == "exact"].set_index(["world", "rule"])
    out = []
    key = proto["key_worlds"]
    v = {w: (S.loc[(w, "siw"), "rec_mean"], S.loc[(w, "siw"), "rec_hi"]) for w in key}
    out.append({"id": "siw_near_bayes", "pass": all(m <= 0.10 and hi <= 0.15 for m, hi in v.values()),
                "detail": ", ".join(f"{w} {m:+.1%} (upper {hi:+.1%})" for w, (m, hi) in v.items())})
    v = {w: S.loc[(w, "avg"), "rec_mean"] for w in ["AO-E", "AO-U"]}
    out.append({"id": "avg_fails_opposite", "pass": all(x > 0.30 for x in v.values()),
                "detail": ", ".join(f"{w} {x:+.1%}" for w, x in v.items())})
    v = {w: S.loc[(w, "map"), "rec_mean"] - S.loc[(w, "siw"), "rec_mean"] for w in ["AO-U", "XO-U", "XS-U", "AS-U"]}
    out.append({"id": "map_loses_unequal", "pass": sum(x >= 0.03 for x in v.values()) >= 3,
                "detail": ", ".join(f"{w} MAP-SIW {x:+.1%}" for w, x in v.items())})
    x = S.loc[("AO-E-noise2", "siw"), "rec_mean"]
    out.append({"id": "siw_robust_noise", "pass": x <= 0.10, "detail": f"AO-E noise x2: SIW {x:+.1%}"})
    v = {w: S.loc[(w, "siw"), "rec_mean"] for w in proto["control_worlds"]}
    out.append({"id": "siw_controls", "pass": all(x <= 0.05 for x in v.values()),
                "detail": ", ".join(f"{w} {x:+.1%}" for w, x in v.items())})
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="tiny version of every step, to check the pipeline")
    ap.add_argument("--out", default=None, help="default: results/<protocol name without '_protocol'>")
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "b1_protocol.yaml"))
    args = ap.parse_args()
    proto_path = Path(args.protocol)
    out = Path(args.out) if args.out else results_root() / proto_path.stem.replace("_protocol", "")
    (out / "episodes" / "nu").mkdir(parents=True, exist_ok=True)
    proto = yaml.safe_load(proto_path.read_text())
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    from protorl.agents import TD3Config
    cfg = replace(TD3Config(), refresh_steps=tuple(proto["recipe"].get("refresh_steps", ())))
    sel = proto["nu_selection"]
    nus, dev_worlds, mults = sel["nu_grid"], sel["worlds"], sel["sigma_multipliers"]
    seeds = proto["seeds"]
    if args.smoke:
        cfg = replace(cfg, total_steps=12_000, warmup=4_000, eval_every=4_000,
                      refresh_steps=(8_000,) if cfg.refresh_steps else ())
        nus, dev_worlds, mults = nus[:2], dev_worlds[:1], [1.0, 2.0]
        seeds = {"key": [0], "control": [0], "robustness": [0]}
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:7.1f}s] {msg}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        # ---------------- step 0: nu on development worlds (skipped when the protocol freezes it) ----------------
        variants = {} if "frozen_nu" in proto else {f"{w}@{m}": cells[w].replace(sigma=cells[w].sigma * m) for w in dev_worlds for m in mults}
        bayes_paths = {name: str(I2_EP / "main" / f"{name.split('@')[0]}__bayes.npy")
                       for name in variants if name.endswith("@1.0")}
        futs = {name: pool.submit(task_dev_bayes, name, env.to_dict(), str(out / "episodes" / "nu"))
                for name, env in variants.items() if name not in bayes_paths}
        sims = [pool.submit(task_dev_siw, name, env.to_dict(), nu) for name, env in variants.items() for nu in nus]
        bayes_paths.update({name: f.result() for name, f in futs.items()})
        rows = []
        for f in sims:
            name, nu, c = f.result()
            b = np.load(bayes_paths[name])
            rows.append({"variant": name, "nu": nu, "kappa": nu * kappa_crit(variants[name]),
                         "rec": (c - b).mean() / b.mean()})
        if "frozen_nu" in proto:
            nu_star = float(proto["frozen_nu"])
            worst = pd.Series({nu_star: float("nan")})
            save_json({"nu": nu_star, "frozen": True}, out / "nu_choice.json")
            log(f"step 0 skipped: nu* = {nu_star} frozen by the protocol")
        else:
            nsel = pd.DataFrame(rows)
            worst = nsel.groupby("nu").rec.max()
            best = worst.min()
            nu_star = float(min(n for n, w in worst.items() if w <= best + 0.001))
            nsel.pivot_table(index="nu", columns="variant", values="rec").assign(worst=worst).to_csv(out / "nu_selection.csv")
            save_json({"nu": nu_star, "worst_dev_rec": float(worst[nu_star])}, out / "nu_choice.json")
            log(f"step 0 done: nu* = {nu_star} (worst development REC {worst[nu_star]:+.2%})")

        # ---------------- step 1: learning runs ----------------
        jobs = []
        for w in proto["key_worlds"]:
            for rule in proto["rules"]:
                jobs += [(w, rule, s, "exact", "main") for s in seeds["key"]]
        for w in proto["control_worlds"]:
            for rule in proto["rules"]:
                jobs += [(w, rule, s, "exact", "main") for s in seeds["control"]]
        for w in proto["robustness"]["worlds"]:
            jobs += [(w, "siw", s, "exact", "main") for s in seeds["robustness"]]
        abl = proto["ablation"]
        if isinstance(abl, dict):
            jobs += [(w, "siw", s, "critic", "ablation") for w in proto["key_worlds"] for s in abl["seeds"]
                     if not args.smoke or s == 0]
        jobs.sort(key=lambda j: (j[4] != "main", j[1] != "siw", j[0] not in proto["key_worlds"]))   # main SIW first
        futs = []
        for w, rule, s, st, tag in jobs:
            env = world_env(cells, w)
            bp, op = reference_paths(w)
            futs.append(pool.submit(task_learn, w, env.to_dict(), rule, s, st, nu_star * kappa_crit(env), asdict(cfg),
                                    str(bp), str(op), str(out), tag))
        results = []
        for i, f in enumerate(futs):
            results.append(f.result())
            if (i + 1) % 8 == 0:
                log(f"{i + 1}/{len(futs)} learning runs done")
        log("step 1 done")

    runs = pd.DataFrame(results)
    runs.to_csv(out / "runs.csv", index=False)
    summ = summarize(runs)
    summ.to_csv(out / "summary.csv", index=False)
    checks = grade(summ, proto) if not args.smoke else pd.DataFrame()
    checks.to_csv(out / "predictions_check.csv", index=False)
    save_json(run_manifest(experiment=proto_path.stem, smoke=args.smoke, td3=asdict(cfg), nu=nu_star, eval_seed=EVAL_SEED,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    write_summary(out, summ, checks, nu_star, worst, proto)
    log(f"done -> {out}")


def write_summary(out: Path, summ: pd.DataFrame, checks: pd.DataFrame, nu_star: float, worst: pd.Series, proto) -> None:
    title = proto.get("title", "B1 (M1): SIW with learned libraries, regime hidden")
    if "frozen_nu" in proto:
        nu_line = f"Information weight kappa = nu x kappa_crit with nu* = {nu_star}, frozen from B1 (chosen on development worlds)."
    else:
        nu_line = (f"Information weight kappa = nu x kappa_crit, nu chosen on development worlds: nu* = {nu_star} "
                   f"(worst development REC {worst[nu_star]:+.2%}; by nu: "
                   + ", ".join(f"{n:g}: {w:+.1%}" for n, w in worst.items()) + ").")
    lines = [f"# {title}", "", nu_line, ""]
    if len(checks):
        ok = bool(checks.set_index("id").loc[["siw_near_bayes", "avg_fails_opposite", "map_loses_unequal"], "pass"].all())
        lines += [f"**Success criterion (plan B1):** {proto['success']} -> **{'MET' if ok else 'NOT MET'}**.", "",
                  "| Prediction | Pass | Detail |", "|---|---|---|"]
        for _, c in checks.iterrows():
            lines.append(f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |")
        lines.append("")
    lines += ["## REC vs Bayes (mean over seeds [95% t-interval]; fidelity = each library alone vs the oracle)", "",
              "| World | Rule | Stakes | Seeds | REC | Worst seed | Library fidelity | Detection delay |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in summ.sort_values(["world", "stakes", "rule"]).iterrows():
        ci = f"[{r.rec_lo:+.1%}, {r.rec_hi:+.1%}]" if r.n_seeds > 1 else ""
        lines.append(f"| {r.world} | {r.rule} | {r.stakes} | {r.n_seeds} | {r.rec_mean:+.1%} {ci} | {r.rec_worst:+.1%} | "
                     f"{r.fidelity_mean:+.1%} | {r.detection_delay:.1f} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
