#!/usr/bin/env python
"""A1: switching HalfCheetah on the literature's protocol, with meta-RL baselines, on fresh seeds (plan A1).
Protocol: docs/decision_log.md (A1 pre-registration) and A5's frozen protocol (seeds 110-119, tapes); run with
PROTORL_RESULTS=results/a5 and PROTORL_X3_PROTOCOL=configs/a5/x3_protocol.yaml so that A5's libraries and tapes are used.

Worlds (run_baselines_cheetah.WORLDS): 'lit' -- the reward reveals the direction at once (signal noise 0.1), equal
stakes, as in the literature's switching-direction HalfCheetah; 'hard' -- noise 10, the wrong way costs 8x when the
direction is backward (A5's X3c world); optionally 'lit_u' and 'slow'.
Agents:
  rules        over A5's per-direction libraries, scored as X3b scores them: SIW with regret stakes, averaged over 3
               velocity-model refits, kappa chosen per refit on development episodes; MAP, cost-sensitive MAP,
               averaging, oracle (true direction)
  end-to-end   mlp_belief (network on observation + exact belief), single_library (ProtoSAC-style library on
               observation + belief), rnn_td3 (RL^2-style recurrent agent), varibad (VariBAD-style belief agent); the
               last two see only raw signals. All get 600k TD3 steps, trained in the world they are scored in.
               Fairness control (A6(ii)): mlp_label, the belief network trained with the true direction in place of
               the belief (our libraries' label access), deployed with the belief.
In 'hard', A5's own runs are reused: rules from results/a5/x3b and mlp_belief / single_library from results/a5/x3c.
Scored on A5's 100-episode test tape.

Usage:  python scripts/run_a1_literature.py --parts rules e2e grade --worlds lit hard --rnn-variant u1 --varibad-variant w16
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
from scipy import stats

from protorl.utils import protocol_path, results_root, run_manifest, save_json
from run_baselines_cheetah import WORLDS

E2E = ["mlp_belief", "single_library", "rnn_td3", "varibad", "mlp_label", "rnn_td3_3x"]   # last two: fairness controls A6(ii), A6(i)
REFITS = 3


def task_rules(seed: int, world: str, proto: dict, out: str) -> list[dict]:
    """X3b's scoring of A5's libraries in one world (SIW averaged over velocity-model refits)."""
    import torch
    from protorl.benchmarks.cheetah_switch import cheetah_rollout, make_cheetah_tape
    from run_x3_cheetah import fit_velocity_model, load_libraries, siw_policy
    from run_x3b_stakes_sweep import DEV_N, cfg_of, regret_stakes, test_tape
    torch.set_num_threads(1)
    w = WORLDS[world]
    libs = load_libraries(seed, str(results_root() / "x3"))
    cfg, sym = cfg_of(proto, w["sigma"], w["wrong_way"]), cfg_of(proto, w["sigma"], (1, 1))
    ev = proto["eval"]
    dev = make_cheetah_tape(cfg_of(proto, 1.0, (1, 1)), proto.get("x3b", {}).get("dev_n", DEV_N), seed=ev["dev_seed"] + seed)
    tape = test_tape(proto)
    k = np.asarray(regret_stakes(w["wrong_way"]), dtype=float)

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return libs[0](t).numpy(), libs[1](t).numpy()
    oracle_pol = lambda o, b, z: np.where((z == 0)[:, None], *mus(o))
    fixed = {"map": lambda o, b: np.where((b[:, 0] >= 0.5)[:, None], *mus(o)),
             "map_stakes": lambda o, b: np.where(((b * k)[:, 0] >= (b * k)[:, 1])[:, None], *mus(o)),
             "avg": lambda o, b: b[:, :1] * mus(o)[0] + b[:, 1:] * mus(o)[1]}
    rows = [{"seed": seed, "world": world, "agent": a, "refit": -1, "return": float(cheetah_rollout(cfg, tape, p).mean())}
            for a, p in fixed.items()]
    rows.append({"seed": seed, "world": world, "agent": "oracle", "refit": -1,
                 "return": float(cheetah_rollout(cfg, tape, oracle_pol, oracle=True).mean())})
    o_dev = cheetah_rollout(sym, dev, oracle_pol, oracle=True).mean()
    for refit in range(REFITS):
        torch.manual_seed(1000 * seed + refit)
        vmodel, r2 = fit_velocity_model(cfg_of(proto, 1.0, (1, 1)), libs, seed + 100 * refit, proto)
        gaps = [(o_dev - cheetah_rollout(sym, dev, siw_policy(libs, vmodel, sym, kap)).mean()) / abs(o_dev)
                for kap in proto["kappa_grid"]]
        kappa = float(proto["kappa_grid"][int(np.argmin(gaps))])
        ret = cheetah_rollout(cfg, tape, siw_policy(libs, vmodel, cfg, kappa, k=k)).mean()
        rows.append({"seed": seed, "world": world, "agent": "siw", "refit": refit, "return": float(ret), "kappa": kappa,
                     "velocity_r2": r2})
    d = Path(out) / world / "done"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"rules_s{seed}.json").write_text(json.dumps(rows))
    return rows


def task_e2e(agent: str, world: str, seed: int, proto: dict, out: str, variants: dict) -> dict:
    wdir = Path(out) / world
    for sub in ("models", "episodes", "done"):
        (wdir / sub).mkdir(parents=True, exist_ok=True)
    if agent in ("mlp_belief", "single_library"):
        from run_x3c_end_to_end import task
        row = task(agent, seed, proto, str(wdir), world=WORLDS[world])
    elif agent == "rnn_td3_3x":                                       # A6(i): three times the budget, own folder
        from run_baselines_cheetah import task
        bdir = wdir / "budget3x"
        for sub in ("models", "episodes", "done"):
            (bdir / sub).mkdir(parents=True, exist_ok=True)
        row = task("rnn_td3", world, variants["rnn_td3"], seed, proto, str(bdir), 3 * proto["td3_end_to_end_steps"])
    else:
        from run_baselines_cheetah import task
        row = task(agent, world, variants[agent], seed, proto, str(wdir), proto["td3_end_to_end_steps"])
    return {"seed": seed, "world": world, "agent": agent, "return": row["return"]}


def e2e_done(agent: str, world: str, seed: int, out: Path, variants: dict) -> Path:
    if agent in ("mlp_belief", "single_library"):
        return out / world / "done" / f"{agent}_s{seed}.json"
    if agent == "rnn_td3_3x":
        return out / world / "budget3x" / "done" / f"rnn_td3_{world}_{variants['rnn_td3']}_s{seed}.json"
    return out / world / "done" / f"{agent}_{world}_{variants[agent]}_s{seed}.json"


def collect(worlds, proto, out: Path, variants: dict) -> pd.DataFrame:
    rows = []
    for w in worlds:
        if w == "hard":                                                 # A5's own runs in this world
            x3b = pd.read_csv(results_root() / "x3b" / "runs.csv")
            sel = (x3b.sigma == 10.0) & (x3b["lambda"] == 8.0) & (x3b.costly == 1)
            for (seed, agent), r in x3b[sel].groupby(["seed", "agent"])["return"].mean().items():
                if agent in ("siw", "map", "map_stakes", "avg", "oracle"):
                    rows.append({"seed": seed, "world": w, "agent": agent, "return": r})
            for p in (results_root() / "x3c" / "done").glob("*.json"):
                r = json.loads(p.read_text())
                rows.append({"seed": r["seed"], "world": w, "agent": r["agent"], "return": r["return"]})
        else:
            for p in (out / w / "done").glob("rules_s*.json"):
                d = pd.DataFrame(json.loads(p.read_text()))
                for agent, r in d.groupby("agent")["return"].mean().items():
                    rows.append({"seed": int(d.seed.iloc[0]), "world": w, "agent": agent, "return": r})
            for agent in ("mlp_belief", "single_library"):
                for p in (out / w / "done").glob(f"{agent}_s*.json"):
                    r = json.loads(p.read_text())
                    rows.append({"seed": r["seed"], "world": w, "agent": agent, "return": r["return"]})
        for agent in ("rnn_td3", "varibad", "mlp_label"):
            for p in (out / w / "done").glob(f"{agent}_{w}_{variants[agent]}_s*.json"):
                r = json.loads(p.read_text())
                rows.append({"seed": r["seed"], "world": w, "agent": agent, "return": r["return"]})
        for p in (out / w / "budget3x" / "done").glob(f"rnn_td3_{w}_{variants['rnn_td3']}_s*.json"):
            r = json.loads(p.read_text())
            rows.append({"seed": r["seed"], "world": w, "agent": "rnn_td3_3x", "return": r["return"]})
    return pd.DataFrame(rows)


def ci(x):
    x = np.asarray(x, dtype=float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def grade(worlds, proto, out: Path, variants: dict) -> None:
    df = collect(worlds, proto, out, variants)
    df.to_csv(out / "returns.csv", index=False)
    rows, lines = [], ["# A1: switching HalfCheetah, literature protocol and hard world, with meta-RL baselines (A5 seeds)", ""]
    for w in worlds:
        piv = df[df.world == w].pivot_table(index="seed", columns="agent", values="return")
        for b in [a for a in E2E if a in piv]:
            m, lo, hi = ci((piv["siw"] - piv[b]).dropna())
            rows.append({"world": w, "baseline": b, "siw_minus": m, "lo": lo, "hi": hi, "n": int((piv["siw"] - piv[b]).notna().sum())})
        lines += [f"## {w} (signal noise {WORLDS[w]['sigma']:g}, wrong-way {WORLDS[w]['wrong_way']})", "", "```",
                  piv.round(0).to_string(), "", piv.mean().round(0).to_string(), "```", ""]
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "siw_vs_baselines.csv", index=False)
    # pre-registered checks (docs/decision_log.md, A1 pre-registration)
    checks = []
    if "hard" in worlds:
        h = comp[(comp.world == "hard") & comp.baseline.isin(["mlp_belief", "single_library", "rnn_td3", "varibad", "mlp_label"])]
        checks.append({"id": "hard_siw_beats_every_learner", "pass": bool(len(h) == 5 and (h.lo > 0).all()),
                       "detail": ", ".join(f"{r.baseline} {r.siw_minus:+.0f} [{r.lo:+.0f}, {r.hi:+.0f}]" for r in h.itertuples())})
    if "lit" in worlds:
        l = comp[comp.world == "lit"]
        checks.append({"id": "lit_no_learner_beats_siw", "pass": bool(len(l) == 6 and (l.hi >= 0).all()),
                       "detail": ", ".join(f"{r.baseline} {r.siw_minus:+.0f} [{r.lo:+.0f}, {r.hi:+.0f}]" for r in l.itertuples())})
        pl = df[df.world == "lit"].pivot_table(index="seed", columns="agent", values="return").mean()
        gap = (pl["oracle"] - pl["siw"]) / abs(pl["oracle"])
        checks.append({"id": "lit_siw_within_3pct_of_oracle", "pass": bool(gap <= 0.03),
                       "detail": f"oracle {pl['oracle']:.0f}, SIW {pl['siw']:.0f}: gap {gap:+.1%} (needs <= 3%)"})
    checks = pd.DataFrame(checks)
    checks.to_csv(out / "predictions_check.csv", index=False)
    head = [f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "", "| Check | Pass | Detail |", "|---|---|---|"]
    head += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines[2:2] = head + [""]
    lines += ["SIW minus each end-to-end learner (paired over seeds, 95% interval)", "", "```", comp.round(0).to_string(index=False), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["rules", "e2e", "grade"], choices=["rules", "e2e", "grade"])
    ap.add_argument("--worlds", nargs="+", default=["lit", "hard"], choices=list(WORLDS))
    ap.add_argument("--agents", nargs="+", default=E2E, choices=E2E)
    ap.add_argument("--rnn-variant", default="u1")
    ap.add_argument("--budget3x-worlds", nargs="*", default=["lit"], help="worlds that get the 3x-budget recurrent agent")
    ap.add_argument("--varibad-variant", default="w16")
    ap.add_argument("--out", default=str(ROOT / "results" / "a1"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    proto = yaml.safe_load(open(protocol_path(ROOT / "configs" / "x3_protocol.yaml")))
    if args.smoke:
        proto["td3"].update(warmup=4_000)
        proto["td3_end_to_end_steps"] = 16_000
        proto["velocity_model"].update(episodes=2, iterations=50)
        proto["kappa_grid"] = proto["kappa_grid"][:2]
        proto.setdefault("x3b", {}).update(dev_n=2, test_tape={"n": 2, "seed": 50101})
        proto["seeds"] = proto["seeds"][:1]
        global REFITS
        REFITS = 1
    variants = {"rnn_td3": args.rnn_variant, "varibad": args.varibad_variant, "mlp_label": "td3"}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = []
    if "rules" in args.parts:
        jobs += [("rules", s, w) for w in args.worlds if w != "hard" for s in proto["seeds"]
                 if not (out / w / "done" / f"rules_s{s}.json").exists()]
    if "e2e" in args.parts:
        jobs += [("e2e", a, w, s) for w in args.worlds for a in args.agents for s in proto["seeds"]
                 if not (w == "hard" and a in ("mlp_belief", "single_library"))
                 and not (a == "rnn_td3_3x" and w not in args.budget3x_worlds)
                 and not e2e_done(a, w, s, out, variants).exists()]
    print(f"{len(jobs)} tasks to do", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {}
        for j in jobs:
            f = pool.submit(task_rules, j[1], j[2], proto, str(out)) if j[0] == "rules" else \
                pool.submit(task_e2e, j[1], j[2], j[3], proto, str(out), variants)
            futs[f] = j
        for f in as_completed(futs):
            f.result()
            print(f"[{time.time() - t0:6.0f}s] {futs[f]} done", flush=True)
    if "grade" in args.parts:
        grade(args.worlds, proto, out, variants)
    save_json(run_manifest(experiment="A1", worlds=args.worlds, agents=args.agents, variants=variants,
                           wall_seconds=time.time() - t0), out / "manifest.json")


if __name__ == "__main__":
    main()
