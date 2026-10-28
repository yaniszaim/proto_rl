#!/usr/bin/env python
"""M3 (and M4): per-direction case libraries learned on HalfCheetah WITHOUT direction labels, then combined by the
rules. Protocol: docs/decision_log.md (M3 entries).

X3 trained each direction's library with the direction known and fixed: a privileged label. Here two libraries are
trained together in the switching world with the direction hidden: each step is routed to the library of the
direction the tracker believes more likely (agents/routed.py), with a critic on (observation, belief). Same design
(32 projected cases per library, case refresh at 25/50/75% of training) and the same total budget as X3's two
libraries (600k TD3 steps). The tracker is the exact filter on the direction signal (known observation model, no
labels); a fitted tracker is plan item E3. Because the libraries learn while the direction switches, they also face
reversals (M4).

The learned libraries are then scored exactly as X3b scores X3's libraries: a next-velocity model fitted on blends of
the two gaits, kappa chosen on development episodes for each signal noise, SIW with regret stakes, MAP, cost-sensitive
MAP, averaging and the oracle (true direction), on X3b's 100-episode test tape, in the easy world (sigma 1, equal
stakes) and the hard world (sigma 10, wrong way costs 8x when the direction is backward).

Usage:  python scripts/run_m3_label_free.py --seeds 0 [--train-world easy] [--out results/m3_dev] [--workers 2] [--smoke]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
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

from protorl.utils import protocol_path, run_manifest, save_json

WORLDS = {"easy": {"sigma": 1.0, "wrong_way": (1.0, 1.0)}, "hard": {"sigma": 10.0, "wrong_way": (1.0, 8.0)}}


def task_train(train_world: str, seed: int, proto: dict, out: str) -> dict:
    import torch
    from protorl.actors import extract_medoids
    from protorl.agents.routed import make_routed
    from protorl.agents.td3_vec import VecTD3Config, train_td3_vec
    from run_x3_cheetah import A, env_callables
    from run_x3b_stakes_sweep import cfg_of
    torch.set_num_threads(1)
    w = WORLDS[train_world]
    cfg = cfg_of(proto, w["sigma"], w["wrong_way"])
    steps = proto["td3_end_to_end_steps"]
    td3 = VecTD3Config(**{**proto["td3"], "total_steps": steps,
                          "refresh_steps": tuple(int(steps * f) for f in (0.25, 0.5, 0.75))})
    make = lambda O: make_routed(O, 17, 2, proto["cases_per_regime"], seed, extract_medoids, tau=proto["tau"], A=A,
                                 latent=proto["latent"], hidden=proto["proj_hidden"])
    actor, info = train_td3_vec(*env_callables(cfg, td3.n_env, "belief"), make, A, 1.0, td3, seed)
    for r, lib in enumerate(actor.libs):
        torch.save(lib, Path(out) / "models" / f"lib_r{r}_s{seed}.pt")             # X3's naming: load_libraries works
    row = {"seed": seed, "train_world": train_world, "secs": info["secs"], "updates": info["updates"]}
    (Path(out) / "done" / f"train_s{seed}.json").write_text(json.dumps(row))
    return row


def task_rules(seed: int, proto: dict, out: str) -> list[dict]:
    """X3b's scoring of a pair of libraries: rules in both worlds on X3b's test tape (SIW: one velocity-model fit)."""
    import torch
    from protorl.benchmarks.cheetah_switch import cheetah_rollout, make_cheetah_tape
    from run_x3_cheetah import fit_velocity_model, load_libraries, siw_policy
    from run_x3b_stakes_sweep import DEV_N, cfg_of, regret_stakes, test_tape
    torch.set_num_threads(1)
    libs = load_libraries(seed, out)
    ev = proto["eval"]
    dev = make_cheetah_tape(cfg_of(proto, 1.0, (1, 1)), proto.get("x3b", {}).get("dev_n", DEV_N), seed=ev["dev_seed"] + seed)
    tape = test_tape(proto)
    vmodel, r2 = fit_velocity_model(cfg_of(proto, 1.0, (1, 1)), libs, seed, proto)

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return libs[0](t).numpy(), libs[1](t).numpy()
    oracle_pol = lambda o, b, z: np.where((z == 0)[:, None], *mus(o))
    rows = []
    for name, w in WORLDS.items():
        cfg, sym = cfg_of(proto, w["sigma"], w["wrong_way"]), cfg_of(proto, w["sigma"], (1, 1))
        o_dev = cheetah_rollout(sym, dev, oracle_pol, oracle=True).mean()
        sel = {}                                   # kappa for SIW with and without blends, chosen on development episodes
        for blend in (True, False):
            gaps = [(o_dev - cheetah_rollout(sym, dev, siw_policy(libs, vmodel, sym, kap, blend=blend)).mean()) / abs(o_dev)
                    for kap in proto["kappa_grid"]]
            sel[blend] = (float(proto["kappa_grid"][int(np.argmin(gaps))]), float(np.min(gaps)))
        kappa, kappa_pure = sel[True][0], sel[False][0]
        auto_blend = sel[True][1] <= sel[False][1]                # blends only if they do at least as well on development
        k = np.asarray(regret_stakes(w["wrong_way"]), dtype=float)
        pols = {"siw": siw_policy(libs, vmodel, cfg, kappa, k=k),
                "siw_pure": siw_policy(libs, vmodel, cfg, kappa_pure, k=k, blend=False),
                "map": lambda o, b: np.where((b[:, 0] >= 0.5)[:, None], *mus(o)),
                "map_stakes": lambda o, b: np.where(((b * k)[:, 0] >= (b * k)[:, 1])[:, None], *mus(o)),
                "avg": lambda o, b: b[:, :1] * mus(o)[0] + b[:, 1:] * mus(o)[1]}
        for agent, p in pols.items():
            ret = cheetah_rollout(cfg, tape, p)
            np.save(Path(out) / "episodes" / f"s{seed}_{name}_{agent}.npy", ret)
            rows.append({"seed": seed, "world": name, "agent": agent, "return": float(ret.mean()),
                         "kappa": kappa_pure if agent == "siw_pure" else kappa})
        auto = next(r for r in rows if r["world"] == name and r["agent"] == ("siw" if auto_blend else "siw_pure"))
        rows.append({**auto, "agent": "siw_auto", "blend": bool(auto_blend)})        # the development-chosen variant
        ret = cheetah_rollout(cfg, tape, oracle_pol, oracle=True)
        np.save(Path(out) / "episodes" / f"s{seed}_{name}_oracle.npy", ret)
        rows.append({"seed": seed, "world": name, "agent": "oracle", "return": float(ret.mean()), "kappa": kappa})
    for r in rows:
        r["velocity_r2"] = r2
    (Path(out) / "done" / f"rules_s{seed}.json").write_text(json.dumps(rows))
    return rows


def grade_a5(out: Path) -> None:
    """M3 confirmation: label-free libraries (whole-action SIW) against A5's end-to-end learners (X3c, hard world) and
    A5's labelled SIW (X3b), paired over seeds 110-119. Pre-registered checks: docs/decision_log.md."""
    from scipy import stats
    a5 = ROOT / "results" / "a5"
    m3 = pd.read_csv(out / "runs.csv").pivot_table(index=["world", "seed"], columns="agent", values="return")
    e2e = pd.DataFrame([json.loads(p.read_text()) for p in (a5 / "x3c" / "done").glob("*.json")]).pivot_table(
        index="seed", columns="agent", values="return")
    x3b = pd.read_csv(a5 / "x3b" / "runs.csv")
    lab = {w: x3b[(x3b.sigma == sg) & (x3b["lambda"] == lam) & ((x3b.costly == 1) if lam > 1 else x3b.costly.isna())
                  & (x3b.agent == "siw")].groupby("seed")["return"].mean() for w, sg, lam in (("easy", 1.0, 1.0), ("hard", 10.0, 8.0))}

    def ci(x):
        x = np.asarray(x, dtype=float)
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean(), x.mean() - h, x.mean() + h
    fmt = lambda t: f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"
    hard, easy = m3.loc["hard"], m3.loc["easy"]
    d_net, d_lib = ci(hard["siw_pure"] - e2e["mlp_belief"]), ci(hard["siw_pure"] - e2e["single_library"])
    d_avg, d_map = ci(hard["siw_pure"] - hard["avg"]), ci(hard["siw_pure"] - hard["map"])
    rel = easy["siw_pure"].mean() / lab["easy"].mean() - 1
    checks = pd.DataFrame([
        {"id": "hard_label_free_siw_beats_learners", "pass": bool(d_net[1] > 0 and d_lib[1] > 0),
         "detail": f"minus belief network {fmt(d_net)}, minus single library {fmt(d_lib)}"},
        {"id": "hard_label_free_siw_beats_avg_and_map", "pass": bool(d_avg[1] > 0 and d_map[1] > 0),
         "detail": f"minus averaging {fmt(d_avg)}, minus MAP {fmt(d_map)}"},
        {"id": "easy_label_free_within_10pct_of_labelled", "pass": bool(abs(rel) <= 0.10),
         "detail": f"label-free {easy['siw_pure'].mean():.0f} vs labelled {lab['easy'].mean():.0f} ({rel:+.1%})"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)
    expl = [f"- hard: label-free whole-action SIW {hard['siw_pure'].mean():.0f}, blend SIW {hard['siw'].mean():.0f}, "
            f"labelled SIW {lab['hard'].mean():.0f}; label-free oracle {hard['oracle'].mean():.0f}",
            f"- hard: label-free minus labelled SIW {fmt(ci(hard['siw_pure'] - lab['hard']))}",
            f"- easy: label-free oracle {easy['oracle'].mean():.0f}; blend SIW {easy['siw'].mean():.0f}"]
    lines = ["# M3 confirmation: libraries learned without direction labels (A5 seeds 110-119)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "Exploratory:", ""] + expl + ["", "```", m3.round(0).to_string(), "```"]
    (out / "SUMMARY_A5.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--rules-only", action="store_true", help="score existing libraries (in --out/models) without training")
    ap.add_argument("--grade-a5", action="store_true", help="M3 confirmation: grade against A5's runs on the same seeds")
    ap.add_argument("--train-world", default="easy", choices=list(WORLDS))
    ap.add_argument("--out", default=str(ROOT / "results" / "m3_dev"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    proto = yaml.safe_load(open(protocol_path(ROOT / "configs" / "x3_protocol.yaml")))
    if args.smoke:
        proto["td3"].update(warmup=4_000)
        proto["td3_end_to_end_steps"] = 16_000
        proto["velocity_model"].update(episodes=2, iterations=50)
        proto["kappa_grid"] = proto["kappa_grid"][:2]
        proto.setdefault("x3b", {}).update(dev_n=2, test_tape={"n": 2, "seed": 50101})
    out = Path(args.out)
    for sub in ("models", "episodes", "done"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        todo = [] if args.rules_only else [s for s in args.seeds if not (out / "done" / f"train_s{s}.json").exists()]
        for f in as_completed({pool.submit(task_train, args.train_world, s, proto, str(out)): s for s in todo}):
            print(f"[{time.time() - t0:6.0f}s] trained seed {f.result()['seed']}", flush=True)
        todo = [s for s in args.seeds if not (out / "done" / f"rules_s{s}.json").exists()]
        for f in as_completed({pool.submit(task_rules, s, proto, str(out)): s for s in todo}):
            print(f"[{time.time() - t0:6.0f}s] rules done", flush=True)
    rows = [r for p in sorted((out / "done").glob("rules_*.json")) for r in json.loads(p.read_text())]
    df = pd.DataFrame(rows)
    df.to_csv(out / "runs.csv", index=False)
    lines = [f"# M3: label-free libraries (routed by the belief, trained in the {args.train_world} world)", ""]
    for w in WORLDS:
        piv = df[df.world == w].pivot_table(index="seed", columns="agent", values="return")
        lines += [f"## {w} world (X3b's test tape)", "", "```", piv.round(0).to_string(), "```", ""]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="M3 label-free libraries", train_world=args.train_world, seeds=args.seeds,
                           smoke=args.smoke, wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))
    if args.grade_a5:
        grade_a5(out)


if __name__ == "__main__":
    main()
