#!/usr/bin/env python
"""S2: stronger robot baselines, tuned as much as SIW is. Protocol: configs/s2/s2_protocol.yaml (development); the
decision log's S2 entries (the frozen confirmation).

Learners (all trained in the world they are scored in, with the libraries' total budget unless `--budget 3`):
  mlp_belief_td3, single_library_td3   the exact-belief learners of A5/A2 (td3_vec), retuned
  mlp_belief_sac, single_library_sac   the same actors trained with SAC (agents/sac_vec.py)
  rnn_td3                              recurrent TD3 (RL^2-style, agents/rtd3.py), its own memory, no belief
  varibad_td3                          VariBAD-style belief agent (agents/varibad_td3.py), its own learned belief
on HalfCheetah (hard; lit for the confirmation) and on Ant (hard and easy: the first meta-RL learners on Ant). Each
family has five configurations (c0 = the setting used so far); development seeds 0-2 choose one per robot and family
by mean development return in the hard world. Networks train on the GPU when PROTORL_DEVICE says so.
Outputs: results/s2/<phase>/<robot>/{models,done,episodes}/<agent>_<world>_<config>_b<budget>_s<seed>.

Usage:  python scripts/s2_baselines.py --robot cheetah --agent mlp_belief_sac --world hard --config c1 --seed 0
        python scripts/s2_baselines.py --robot ant --agent rnn_td3 --world hard --config c0 --seed 110 --phase confirm
        python scripts/s2_baselines.py --robot cheetah --select        (development: chosen configuration per family)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import yaml

from protorl.utils import run_manifest
from protorl.utils.device import describe

PROTO = ROOT / "configs" / "s2" / "s2_protocol.yaml"
S1_PROTO = ROOT / "configs" / "s1" / "s1_protocol.yaml"
AGENTS = ("mlp_belief_td3", "single_library_td3", "mlp_belief_sac", "single_library_sac", "rnn_td3", "varibad_td3",
          "varibad_ppo", "varibad_ppo_expert")
TUNED = AGENTS[:6]
FAMILY = {"mlp_belief_td3": "td3", "single_library_td3": "td3", "mlp_belief_sac": "sac", "single_library_sac": "sac",
          "rnn_td3": "rnn_td3", "varibad_td3": "varibad_td3"}
N_OBS, N_ACT = {"cheetah": 17, "ant": 27}, {"cheetah": 6, "ant": 8}


def write_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")         # one temporary file per process
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def load(smoke: bool) -> dict:
    proto = yaml.safe_load(PROTO.read_text())
    for robot, R in proto["robots"].items():
        R["base_proto"] = yaml.safe_load((ROOT / R["base"]).read_text())
        if smoke:
            R["steps"] = 4000
            R["dev_tape"] = {**R["dev_tape"], "n": 2}
            b = R["base_proto"]
            b["td3"] = {**b["td3"], "warmup": 1500, "batch": 32, "hidden": 32, "eval_every": 10**9}
            b["cases_per_regime"] = 4
            R["horizon_override"] = 50
            R["rec_override"] = {"seq_len": 16, "burn_in": 8, "batch_seqs": 4, "rnn_hidden": 16}
    return proto


def world_cfg(robot: str, R: dict, w: dict):
    b = R["base_proto"]
    if robot == "cheetah":
        from run_x3b_stakes_sweep import cfg_of
        cfg = cfg_of(b, w["sigma"], tuple(w["wrong_way"]))
    else:
        from run_a2_ant import world
        cfg = world(b, sigma=w["sigma"], wrong_way=tuple(w["wrong_way"]))
    return cfg.replace(horizon=R["horizon_override"]) if R.get("horizon_override") else cfg


def callables(robot: str, cfg, n: int, mode: str, reward_scale: float):
    if robot == "cheetah":
        from run_x3_cheetah import env_callables
    else:
        from run_a2_ant import env_callables
    reset, observe, step = env_callables(cfg, n, mode)
    if reward_scale == 1.0:
        return reset, observe, step

    def step_scaled(s, a, rng):
        s2, cost = step(s, a, rng)
        return s2, cost * reward_scale
    return reset, observe, step_scaled


def recurrent_rollout_ant(cfg, tape, actor) -> np.ndarray:
    """Return per episode of a recurrent actor that sees (obs, previous velocity (2), previous signal) and its own
    previous action (run_a2_ant's 'raw' training input); the direction follows the tape."""
    import torch
    from protorl.benchmarks.ant_dir import AntBatch
    batch = AntBatch(cfg, tape.n)
    obs = batch.reset(tape.reset_seeds, tape.z[0])
    ret, last = np.zeros(tape.n), np.zeros((tape.n, 3))
    a_prev, h = torch.zeros(tape.n, N_ACT["ant"]), None
    for t in range(cfg.horizon):
        batch.z = tape.z[t].copy()
        with torch.no_grad():
            a, h = actor.step(torch.as_tensor(np.c_[obs, last], dtype=torch.float32), a_prev, h)
        a = np.clip(a.numpy().astype(float), -1.0, 1.0)
        r, v, y = batch.step(a, tape.eps[t], None, fixed=True)
        last = np.c_[v, y]
        ret += r
        obs, a_prev = batch.obs, torch.as_tensor(a, dtype=torch.float32)
    return ret


def evaluate(robot: str, agent: str, cfg, tape, actor) -> np.ndarray:
    import torch
    if agent in ("rnn_td3", "varibad_td3"):
        if robot == "cheetah":
            from run_baselines_cheetah import recurrent_rollout
            return recurrent_rollout(cfg, tape, actor)
        return recurrent_rollout_ant(cfg, tape, actor)
    width = 1 if robot == "cheetah" else cfg.R                  # each robot's belief input, as in A5 and A2

    def pol(o, b):
        with torch.no_grad():
            return actor(torch.as_tensor(np.c_[o, b[:, :width]], dtype=torch.float32)).numpy()
    if robot == "cheetah":
        from protorl.benchmarks.cheetah_switch import cheetah_rollout
        return cheetah_rollout(cfg, tape, pol)
    from protorl.benchmarks.ant_dir import ant_rollout
    return ant_rollout(cfg, tape, pol)


def make_tape(robot: str, cfg, n: int, seed: int):
    if robot == "cheetah":
        from protorl.benchmarks.cheetah_switch import make_cheetah_tape
        return make_cheetah_tape(cfg, n, seed=seed)
    from protorl.benchmarks.ant_dir import make_ant_tape
    return make_ant_tape(cfg, n, seed=seed)


def split(over: dict, cls) -> tuple[dict, dict]:
    """Config overrides that belong to the dataclass, and the rest (reward_scale, target_entropy_per_dim)."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in over.items() if k in names}, {k: v for k, v in over.items() if k not in names}


def task(robot: str, agent: str, wname: str, config: str, seed: int, budget: int, phase: str, proto: dict,
         out: Path, s1: dict) -> dict:
    import torch
    torch.set_num_threads(1)
    from protorl.actors import extract_medoids
    R = proto["robots"][robot]
    b = R["base_proto"]
    cfg = world_cfg(robot, R, R["worlds"][wname])
    steps = R["steps"] * budget
    actual = config
    if config == "selected":                              # the development rule's choice for this robot and family
        actual = json.loads((out.parent.parent / "dev" / robot / "selected.json").read_text())[agent]
    over = proto["configs"][FAMILY[agent]][actual]
    shared = {k: b["td3"][k] for k in ("n_env", "warmup", "lr_actor", "lr_critic", "gamma", "polyak", "hidden")}
    shared.update(total_steps=steps, horizon=cfg.horizon)
    A, nR = N_ACT[robot], (2 if robot == "cheetah" else cfg.R)
    K = nR * b["cases_per_regime"]

    def make_lib(O):
        from protorl.agents.td3_vec import ProjectedCasePolicy
        m, s = O.mean(0), O.std(0) + 1e-6
        return ProjectedCasePolicy(O[extract_medoids((O - m) / s, K, seed=seed)], 1.0, tau=b["tau"], mean=m, std=s,
                                   A=A, latent=b["latent"], hidden=b["proj_hidden"])

    def make_mlp(O):
        from protorl.agents.td3_vec import MLPPolicy
        return MLPPolicy(O.shape[1], A, 1.0, mean=O.mean(0), std=O.std(0) + 1e-6)
    refresh = tuple(int(steps * f) for f in (0.25, 0.5, 0.75))
    t0 = time.time()
    if FAMILY[agent] == "td3":
        from protorl.agents.td3_vec import VecTD3Config, train_td3_vec
        kw, extra = split(over, VecTD3Config)
        tc = VecTD3Config(**{**b["td3"], **kw, "total_steps": steps, "horizon": cfg.horizon,
                             "refresh_steps": refresh if agent.startswith("single") else ()})
        actor, info = train_td3_vec(*callables(robot, cfg, tc.n_env, "belief", extra.get("reward_scale", 1.0)),
                                    make_lib if agent.startswith("single") else make_mlp, A, 1.0, tc, seed)
    elif FAMILY[agent] == "sac":
        from protorl.agents.sac_vec import VecSACConfig, train_sac_vec
        kw, extra = split(over, VecSACConfig)
        if "target_entropy_per_dim" in extra:
            kw["target_entropy"] = extra["target_entropy_per_dim"] * A
        sc = VecSACConfig(**{**shared, "batch": b["td3"]["batch"], **kw,
                             "reward_scale": extra.get("reward_scale", kw.get("reward_scale", 1.0)),
                             "refresh_steps": refresh if agent.startswith("single") else (),
                             "refresh_window": b["td3"].get("refresh_window", 50000), "eval_every": 10**12})
        actor, info = train_sac_vec(*callables(robot, cfg, sc.n_env, "belief", 1.0),
                                    make_lib if agent.startswith("single") else make_mlp, A, 1.0, sc, seed)
    elif agent == "rnn_td3":
        from protorl.agents.rtd3 import RecTD3Config, train_rtd3
        kw, extra = split(over, RecTD3Config)
        kw.update(R.get("rec_override", {}))
        rc = RecTD3Config(**{**shared, **kw, "expl_noise": b["td3"]["expl_noise"], "policy_noise": b["td3"]["policy_noise"],
                             "noise_clip": b["td3"]["noise_clip"], "policy_delay": b["td3"]["policy_delay"], "eval_every": 10**12})
        actor, info = train_rtd3(*callables(robot, cfg, rc.n_env, "raw", extra.get("reward_scale", 1.0)), A, 1.0, rc, seed)
    else:
        from protorl.agents.varibad_td3 import VariBADConfig, train_varibad_td3
        kw, extra = split(over, VariBADConfig)
        kw.update(R.get("rec_override", {}))
        vc = VariBADConfig(**{**shared, **kw, "expl_noise": b["td3"]["expl_noise"], "policy_noise": b["td3"]["policy_noise"],
                              "noise_clip": b["td3"]["noise_clip"], "policy_delay": b["td3"]["policy_delay"], "eval_every": 10**12})
        actor, info = train_varibad_td3(*callables(robot, cfg, vc.n_env, "raw", extra.get("reward_scale", 1.0)), A, 1.0, vc,
                                        seed, n_obs=N_OBS[robot], n_vel=1 if robot == "cheetah" else 2)
    secs = time.time() - t0
    key = f"{agent}_{wname}_{config}_b{budget}_s{seed}"
    torch.save(actor, out / "models" / f"{key}.pt")
    if phase == "dev":
        tape = make_tape(robot, cfg, R["dev_tape"]["n"], R["dev_tape"]["seed"] + seed)
    else:                                                    # S1's test tape: paired with SIW episode by episode
        tt = s1[robot]["tapes"]["test"]
        tape = make_tape(robot, cfg, tt["n"], tt["seed"])
    ret = evaluate(robot, agent, cfg, tape, actor)
    np.save(out / "episodes" / f"{key}.npy", ret)
    row = {"robot": robot, "agent": agent, "world": wname, "config": config, "config_actual": actual, "budget": budget, "seed": seed,
           "phase": phase, "steps": steps, "return": float(ret.mean()), "secs": secs, "updates": info["updates"], **describe()}
    write_atomic(out / "done" / f"{key}.json", row)
    return row


def select(robot: str, out: Path) -> None:
    """Development: the configuration of each family with the highest mean development return over seeds 0-2 in the
    hard world (ties to the lower index)."""
    rows = [json.loads(p.read_text()) for p in sorted(out.glob("done/*.json"))]
    if not rows:
        print("no development runs")
        return
    df = pd.DataFrame(rows)
    df = df[(df.world == "hard") & (df.budget == 1) & df.agent.isin(TUNED)]
    tab = df.pivot_table(index=["agent", "config"], columns="seed", values="return")
    tab["mean"] = tab.mean(1)
    tab["n"] = tab.drop(columns="mean").notna().sum(1)
    chosen = {a: str(g["mean"].idxmax()[1]) for a, g in tab.groupby(level=0)}
    write_atomic(out / "selected.json", chosen)
    lines = [f"# S2 development, {robot}: configuration chosen per learner (hard world, seeds 0-2)", "", "```",
             tab.round(0).to_string(), "```", "", f"Chosen: {chosen}"]
    (out / "SELECTION.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------------------------- VariBAD (PPO)
def task_varibad_ppo(robot: str, agent: str, wname: str, seed: int, phase: str, proto: dict, out: Path, s1: dict) -> dict:
    """VariBAD with the authors' settings (agents/varibad_ppo.py), no tuning. world 'bamdp' (phase 'repro'): its own
    HalfCheetah-Dir benchmark, VariBAD or the expert told the direction; otherwise our switching world, scored on S1's
    test tape with the policy mean, as every learner."""
    import torch
    torch.set_num_threads(1)
    from protorl.agents.varibad_ppo import OFFICIAL, VariBADPPOConfig, train_varibad_ppo
    from protorl.benchmarks.varibad_tasks import CheetahDirBAMDP, SwitchingTaskEnv, bamdp_eval, varibad_rollout
    vp = proto["varibad_ppo"]
    R = proto["robots"][robot]
    expert = agent == "varibad_ppo_expert"
    frames = vp["repro_frames"] if wname == "bamdp" else vp["frames"]
    over = {**OFFICIAL[robot], "num_frames": frames, "task_input": expert}
    if R.get("horizon_override"):                         # smoke runs only
        over.update(num_frames=min(frames, 4 * 16 * 40), num_steps=40, precollect=100, vae_buffer_transitions=2000,
                    subsample_elbos=5, subsample_decodes=5)
    cfg_v = VariBADPPOConfig(**over)
    key = f"{agent}_{wname}_official_b1_s{seed}"
    t0 = time.time()
    if wname == "bamdp":
        horizon = 20 if R.get("horizon_override") else 200
        model, info = train_varibad_ppo(CheetahDirBAMDP(cfg_v.n_env, horizon, 2), cfg_v, seed)
        r1, r2 = bamdp_eval(model, 4 if R.get("horizon_override") else vp["eval_tasks"], seed + 1000, horizon)
        row = {"robot": robot, "agent": agent, "world": wname, "seed": seed, "phase": phase, "rollout1": r1, "rollout2": r2,
               "return": r2, "frames": info["frames"], "secs": time.time() - t0, **describe()}
    else:
        cfg = world_cfg(robot, R, R["worlds"][wname])
        model, info = train_varibad_ppo(SwitchingTaskEnv(robot, cfg, cfg_v.n_env), cfg_v, seed)
        tt = s1[robot]["tapes"]["test"] if phase == "confirm" else {"n": R["dev_tape"]["n"], "seed": R["dev_tape"]["seed"] + seed}
        ret = varibad_rollout(robot, cfg, make_tape(robot, cfg, tt["n"], tt["seed"]), model)
        np.save(out / "episodes" / f"{key}.npy", ret)
        row = {"robot": robot, "agent": agent, "world": wname, "config": "official", "budget": 1, "seed": seed,
               "phase": phase, "return": float(ret.mean()), "frames": info["frames"], "secs": time.time() - t0, **describe()}
    torch.save(model, out / "models" / f"{key}.pt")
    write_atomic(out / "done" / f"{key}.json", row)
    return row


def repro_gate(proto: dict, out: Path) -> dict:
    """VariBAD's reproduction check (pre-registered): its second-rollout return on its own benchmark reaches the
    protocol's share (80%) of the expert's, means over the reproduction seeds."""
    rows = [json.loads(f.read_text()) for f in sorted(out.glob("done/*_bamdp_*.json"))]
    df = pd.DataFrame(rows)
    m = df.groupby("agent")[["rollout1", "rollout2"]].mean()
    ok = bool("varibad_ppo" in m.index and "varibad_ppo_expert" in m.index and
              m.loc["varibad_ppo", "rollout2"] >= proto["varibad_ppo"]["gate"] * m.loc["varibad_ppo_expert", "rollout2"])
    rec = {"pass": ok, "means": m.round(1).to_dict(), "seeds": df.groupby("agent")["seed"].apply(list).to_dict(),
           "rule": f"VariBAD rollout 2 >= {proto['varibad_ppo']['gate']} x expert rollout 2"}
    write_atomic(out / "GATE.json", rec)
    return rec


def grade(robot: str, proto: dict, smoke: bool) -> None:
    """S2's pre-registered checks (decision log, S2 confirmation), paired over seeds 110-119 on S1's test tape, with
    the method of A1/A2 (labelled libraries, exact filter, formula stakes: S1's 'labelled' reference) as SIW:
      S2-1 hard: SIW beats the best tuned learner (VariBAD-PPO included); lower bound of SIW minus it > 0
      S2-2 lit (HalfCheetah) / easy (Ant): no tuned learner beats SIW (every interval of SIW minus a learner reaches 0)
    Reported: tuned against the setting used before (c0 in development), SAC against TD3, 3x budget, VariBAD's gate."""
    base = ROOT / "results" / ("s2_smoke" if smoke else "s2")
    rows = [json.loads(f.read_text()) for f in sorted((base / "confirm" / robot / "done").glob("*.json"))]
    df = pd.DataFrame(rows)
    df["learner"] = df.agent + np.where(df.budget.fillna(1) != 1, "_b" + df.budget.fillna(1).astype(int).astype(str), "")
    s1 = ROOT / "results" / ("s1_smoke" if smoke else "s1") / "confirm" / robot / "done"
    lab = pd.DataFrame([r for f in sorted(s1.glob("labelled_s*.json")) for r in json.loads(f.read_text())])
    from scipy import stats

    def ci(x):
        x = np.asarray(x, float)
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean(), x.mean() - h, x.mean() + h
    fmt = lambda t: f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"
    lines, checks = [f"# S2 confirmation, {robot}: tuned baselines and VariBAD against SIW (seeds 110-119)", ""], []
    for w in proto["confirm_worlds"][robot]:
        pv = df[df.world == w].pivot_table(index="seed", columns="learner", values="return")
        siw = lab[(lab.world == w) & (lab.agent == "siw_labelled")].set_index("seed")["return"] if len(lab) else pd.Series(dtype=float)
        lines += [f"## {w}", "", "```", pv.round(0).to_string(), "", pv.mean().round(0).to_string(), "```", ""]
        if siw.empty or pv.empty:
            lines.append(f"(SIW on this world: {'missing' if siw.empty else 'present'}; learners: {len(pv.columns)})")
            continue
        d = {c: ci((siw - pv[c]).dropna()) for c in pv.columns if (siw - pv[c]).dropna().size >= 2}
        lines += [f"- SIW (labelled, A1/A2's method) {siw.mean():.0f}; minus {c}: {fmt(t)}" for c, t in d.items()] + [""]
        if not d:
            continue
        if w == "hard":
            best = max(d, key=lambda c: pv[c].mean())
            checks.append({"id": "S2-1 hard: SIW beats the best tuned learner", "pass": bool(d[best][1] > 0),
                           "detail": f"{best} {pv[best].mean():.0f}; SIW minus it {fmt(d[best])}"})
        else:
            checks.append({"id": f"S2-2 {w}: no tuned learner beats SIW", "pass": bool(all(t[2] >= 0 for t in d.values())),
                           "detail": "; ".join(f"{c} {fmt(t)}" for c, t in d.items())})
    gate = base / "repro" / "cheetah" / "GATE.json"
    if gate.exists():
        lines.append(f"VariBAD reproduction check: {json.loads(gate.read_text())}")
    ck = pd.DataFrame(checks)
    out = base / "confirm" / robot
    ck.to_csv(out / "predictions_check.csv", index=False)
    head = [f"**Pre-registered:** {int(ck['pass'].sum()) if len(ck) else 0}/{len(ck)} checks hold.", "",
            "| Check | Pass | Detail |", "|---|---|---|"] + [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |"
                                                       for _, c in ck.iterrows()] + [""]
    (out / "GRADE.md").write_text("\n".join(lines[:2] + head + lines[2:]) + "\n")
    print("\n".join(lines[:2] + head))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=("cheetah", "ant"), required=True)
    ap.add_argument("--agent", choices=AGENTS)
    ap.add_argument("--world", default="hard")
    ap.add_argument("--config", default="c0", help="c0-c4, or 'selected' (the development rule's choice)")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--budget", type=int, default=1)
    ap.add_argument("--phase", default="dev", choices=("dev", "confirm", "repro"))
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--repro-gate", action="store_true")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    import s1_no_privilege as S1
    proto = load(args.smoke)
    s1 = S1.load_proto(S1.PROTO_CONFIRM if args.phase == "confirm" else S1.PROTO, args.smoke)
    out = ROOT / "results" / ("s2_smoke" if args.smoke else "s2") / args.phase / args.robot
    for sub in ("models", "done", "episodes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    if args.select:
        select(args.robot, out)
        return
    if args.repro_gate:
        print(json.dumps(repro_gate(proto, out), default=float))
        return
    if args.grade:
        grade(args.robot, proto, args.smoke)
        return
    if not (out / "manifest.json").exists():
        write_atomic(out / "manifest.json", run_manifest(protocol="configs/s2/s2_protocol.yaml", phase=args.phase,
                                                         code_version=ROOT.name, smoke=args.smoke, **describe()))
    if args.agent.startswith("varibad_ppo"):
        row = task_varibad_ppo(args.robot, args.agent, args.world, args.seed, args.phase, proto, out, s1)
    else:
        row = task(args.robot, args.agent, args.world, args.config, args.seed, args.budget, args.phase, proto, out, s1)
    print(json.dumps(row, default=float), flush=True)


if __name__ == "__main__":
    main()
