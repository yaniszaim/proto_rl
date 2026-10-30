#!/usr/bin/env python
"""D1/D2: explanation quality on HalfCheetah, with A5's models (seeds 110-119). Protocol: docs/decision_log.md (D1/D2
entry; descriptive, metric definitions fixed before running).

Both explainable agents act through an exact convex combination of real cases:
  SIW             a = c mu_0(o) + (1 - c) mu_1(o), mu_i(o) = sum_k w_ik(o) u_ik: weights [c w_0, (1 - c) w_1] over the 2K cases
                  of the two direction libraries (A5's case libraries; X3b's scoring: velocity model, kappa on
                  development episodes, regret stakes)
  single library  the ProtoSAC-style library on (observation, belief) trained end-to-end (A5's X3c / X3d models):
                  weights w_k(o, b) over its 64 cases
Per decision, on a 20-episode tape (A5's test tape, first 20 episodes), in the world each agent was built for:
  decomposition error   |a - sum_j omega_j u_j| (faithfulness; 0 up to rounding by construction)
  effective cases       1 / sum_j omega_j^2 (compactness)
  regime coherence      weight on cases of the regime the agent currently believes more likely (SIW: on that
                        regime's library; single library: on cases whose stored belief points to that regime)
  deletion test         return when each decision's top 1 or top 3 cases are removed (weights renormalised)
D2 (switch traces): around each direction switch of the hard-world tape, the belief, SIW's blend weight and the
forward velocity for SIW and MAP over the same libraries, averaged over switches (figure).

Usage:  python scripts/run_d1_interpretability.py [--workers 2]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("PROTORL_X3_PROTOCOL", "configs/a5/x3_protocol.yaml")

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

A5 = ROOT / "results" / "a5"
WORLDS = {"easy": {"sigma": 1.0, "wrong_way": (1.0, 1.0), "single": "x3d"},
          "hard": {"sigma": 10.0, "wrong_way": (1.0, 8.0), "single": "x3c"}}
N_EP, WIN = 20, (-20, 60)


def case_actions(lib):
    import torch
    with torch.no_grad():
        return (lib.a_max * torch.tanh(lib.theta)).numpy()                     # (K, A)


def case_weights(lib, x):
    import torch
    with torch.no_grad():
        return lib.weights(torch.as_tensor(x, dtype=torch.float32)).numpy()    # (N, K)


def siw_blend(libs, vmodel, cfg, kappa, k, o, b):
    """X3's SIW choice, returning the blend weight c on library 0 (run_x3_cheetah.siw_policy's rule)."""
    import torch
    from protorl.actors.rules import mutual_information
    with torch.no_grad():
        t = torch.as_tensor(o, dtype=torch.float32)
        m0, m1 = libs[0](t).numpy(), libs[1](t).numpy()
    bk = b * k
    c_stk = bk[:, 0] / bk.sum(1)
    cs = np.c_[np.tile(np.linspace(0, 1, 21), (len(o), 1)), c_stk]
    d2 = ((m0 - m1) ** 2).sum(1)
    regret = d2[:, None] * (bk[:, :1] * (1 - cs) ** 2 + bk[:, 1:] * cs ** 2)
    a = cs[..., None] * m0[:, None] + (1 - cs[..., None]) * m1[:, None]
    N, C = cs.shape
    v = vmodel(np.repeat(o, C, 0), a.reshape(N * C, -1)).reshape(N, C)
    score = -regret + (kappa * bk.sum(1) * d2)[:, None] * mutual_information(cfg.info_equivalent(), v, b)
    return cs[np.arange(N), np.argmax(score, 1)]


def mixture(omega, U, drop: int = 0):
    """Action of a case mixture (N, J) x (J, A), optionally without each row's top `drop` cases (renormalised)."""
    if drop:
        omega = omega.copy()
        top = np.argsort(-omega, axis=1)[:, :drop]
        np.put_along_axis(omega, top, 0.0, axis=1)
        omega /= np.clip(omega.sum(1, keepdims=True), 1e-12, None)
    return omega @ U


def task(seed: int, proto: dict) -> dict:
    import torch
    from protorl.benchmarks.cheetah_switch import CheetahBatch, cheetah_rollout, make_cheetah_tape
    from run_x3_cheetah import fit_velocity_model, load_libraries, siw_policy
    from run_x3b_stakes_sweep import DEV_N, cfg_of, regret_stakes, test_tape
    torch.set_num_threads(1)
    libs = load_libraries(seed, str(A5 / "x3"))
    U = np.r_[case_actions(libs[0]), case_actions(libs[1])]                  # (2K, A)
    K = len(libs[0].cases)
    ev = proto["eval"]
    dev = make_cheetah_tape(cfg_of(proto, 1.0, (1, 1)), proto.get("x3b", {}).get("dev_n", DEV_N), seed=ev["dev_seed"] + seed)
    full = test_tape(proto)
    tape = type(full)(reset_seeds=full.reset_seeds[:N_EP], z=full.z[:, :N_EP], eps=full.eps[:, :N_EP])
    torch.manual_seed(1000 * seed)
    vmodel, _ = fit_velocity_model(cfg_of(proto, 1.0, (1, 1)), libs, seed, proto)

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return libs[0](t).numpy(), libs[1](t).numpy()
    oracle_pol = lambda o, b, z: np.where((z == 0)[:, None], *mus(o))
    out = {"seed": seed}
    traces = {}
    for wname, w in WORLDS.items():
        cfg, sym = cfg_of(proto, w["sigma"], w["wrong_way"]), cfg_of(proto, w["sigma"], (1, 1))
        o_dev = cheetah_rollout(sym, dev, oracle_pol, oracle=True).mean()
        gaps = [(o_dev - cheetah_rollout(sym, dev, siw_policy(libs, vmodel, sym, kap)).mean()) / abs(o_dev) for kap in proto["kappa_grid"]]
        kappa = float(proto["kappa_grid"][int(np.argmin(gaps))])
        k = np.asarray(regret_stakes(w["wrong_way"]), dtype=float)
        single = torch.load(A5 / w["single"] / "models" / f"single_library_s{seed}.pt", weights_only=False)
        Us = case_actions(single)
        case_regime0 = single.cases[:, -1].numpy() >= 0.5                     # a case's stored belief points to direction 0

        def run(kind: str, drop: int = 0, record: bool = False):
            batch = CheetahBatch(cfg, tape.n)
            obs = batch.reset(tape.reset_seeds, tape.z[0])
            ret, stats_ = np.zeros(tape.n), {"err": [], "eff": [], "coh": []}
            rec = {"b0": [], "c": [], "v": []}
            for t in range(cfg.horizon):
                batch.z = tape.z[t].copy()
                b = batch.b
                if kind == "siw":
                    c = siw_blend(libs, vmodel, cfg, kappa, k, obs, b)
                    om = np.c_[c[:, None] * case_weights(libs[0], obs), (1 - c)[:, None] * case_weights(libs[1], obs)]
                    coh = np.where(b[:, 0] >= 0.5, c, 1 - c)
                    a_direct = c[:, None] * mus(obs)[0] + (1 - c)[:, None] * mus(obs)[1]
                elif kind == "map":
                    c = (b[:, 0] >= 0.5).astype(float)
                    om = np.c_[c[:, None] * case_weights(libs[0], obs), (1 - c)[:, None] * case_weights(libs[1], obs)]
                    coh = np.ones(len(obs))
                    a_direct = c[:, None] * mus(obs)[0] + (1 - c)[:, None] * mus(obs)[1]
                else:                                                          # the single library on (obs, belief)
                    x = np.c_[obs, b[:, :1]]
                    om = case_weights(single, x)
                    believe0 = b[:, 0] >= 0.5
                    coh = np.where(believe0, om[:, case_regime0].sum(1), om[:, ~case_regime0].sum(1))
                    with torch.no_grad():
                        a_direct = single(torch.as_tensor(x, dtype=torch.float32)).numpy()
                    c = np.full(len(obs), np.nan)
                Ux = U if kind != "single" else Us
                a = mixture(om, Ux, drop)
                if not drop:
                    stats_["err"].append(np.abs(a - a_direct).max(1))
                    stats_["eff"].append(1.0 / (om ** 2).sum(1))
                    stats_["coh"].append(coh)
                r, v = batch.step(np.clip(a, -1, 1), tape.eps[t], None, fixed=True)
                ret += r
                obs = batch.obs
                if record:
                    rec["b0"].append(b[:, 0].copy()); rec["c"].append(c.copy()); rec["v"].append(v.copy())
            res = {"return": float(ret.mean())}
            if not drop:
                res.update(err=float(np.max(np.concatenate(stats_["err"]))), eff=float(np.mean(np.concatenate(stats_["eff"]))),
                           coh=float(np.mean(np.concatenate(stats_["coh"]))))
            return res, {key: np.array(val) for key, val in rec.items()} if record else None

        for kind in ("siw", "single"):
            base, rec = run(kind, record=(kind == "siw" and wname == "hard"))
            out[f"{wname}_{kind}"] = base
            for drop in (1, 3):
                out[f"{wname}_{kind}_del{drop}"] = run(kind, drop)[0]["return"]
            if rec is not None:
                traces["siw"] = rec
        if wname == "hard":
            out["hard_map"], traces["map"] = run("map", record=True)
            out["hard_kappa"] = kappa
    # switch-aligned traces (hard world): mean over switches of belief in the new direction, SIW's weight on it, speed
    z = tape.z
    sw = [(t, n) for n in range(tape.n) for t in range(1, cfg.horizon)
          if z[t, n] != z[t - 1, n] and t + WIN[0] >= 0 and t + WIN[1] <= cfg.horizon]
    aligned = {}
    for agent, rec in traces.items():
        rows = []
        for t, n in sw:
            new = z[t, n]
            sl = slice(t + WIN[0], t + WIN[1])
            sign = 1.0 if new == 0 else -1.0
            p_new = rec["b0"][sl, n] if new == 0 else 1 - rec["b0"][sl, n]
            c_new = (rec["c"][sl, n] if new == 0 else 1 - rec["c"][sl, n]) if agent == "siw" else (p_new >= 0.5).astype(float)
            rows.append(np.c_[p_new, c_new, sign * rec["v"][sl, n]])
        aligned[agent] = np.mean(rows, 0).tolist() if rows else []
    out["traces"] = aligned
    out["n_switches"] = len(sw)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(110, 120)))
    args = ap.parse_args()
    proto = yaml.safe_load(open(protocol_path(ROOT / "configs" / "x3_protocol.yaml")))
    outd = ROOT / "results" / "d1_interpretability"
    (outd / "done").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    todo = [s for s in args.seeds if not (outd / "done" / f"s{s}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed({pool.submit(task, s, proto): s for s in todo}):
            r = f.result()
            (outd / "done" / f"s{r['seed']}.json").write_text(json.dumps(r))
            print(f"[{time.time() - t0:5.0f}s] seed {r['seed']} done", flush=True)
    res = [json.loads((outd / "done" / f"s{s}.json").read_text()) for s in args.seeds]
    rows = []
    for r in res:
        for w in WORLDS:
            for kind in ("siw", "single"):
                b = r[f"{w}_{kind}"]
                rows.append({"seed": r["seed"], "world": w, "agent": kind, "return": b["return"], "decomposition_error": b["err"],
                             "effective_cases": b["eff"], "regime_coherence": b["coh"],
                             "return_without_top1": r[f"{w}_{kind}_del1"], "return_without_top3": r[f"{w}_{kind}_del3"]})
    df = pd.DataFrame(rows)
    df.to_csv(outd / "metrics.csv", index=False)
    summ = df.groupby(["world", "agent"]).agg(["mean", "std"]).drop(columns="seed")
    # D2 figure: switch-aligned traces, mean over seeds
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tgrid = np.arange(WIN[0], WIN[1])
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True)
    for agent, col in (("siw", "#1f6f8b"), ("map", "#b5651d")):
        tr = np.array([r["traces"][agent] for r in res if r["traces"].get(agent)])
        if not len(tr):
            continue
        m = tr.mean(0)
        for i, (title, ylab) in enumerate((("Belief in the new direction", "probability"),
                                           ("Weight on the new direction's library", "weight"),
                                           ("Speed in the new direction", "m/s"))):
            ax[i].plot(tgrid, m[:, i], color=col, label=agent.upper())
            ax[i].axvline(0, color="#999", lw=0.8)
            ax[i].set_title(title, fontsize=9)
            ax[i].set_xlabel("steps from the switch", fontsize=8)
            ax[i].set_ylabel(ylab, fontsize=8)
    ax[0].legend(fontsize=8, frameon=False)
    fig.savefig(outd / "switch_traces.png", dpi=160)
    lines = ["# D1/D2: explanation quality on HalfCheetah (A5's models, seeds 110-119, 20 test episodes)", "",
             "Per-decision metrics (mean and spread over seeds)", "", "```", summ.round(3).to_string(), "```", "",
             f"Switches in the hard-world traces: {sum(r['n_switches'] for r in res)}. Figure: switch_traces.png."]
    (outd / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="D1/D2 interpretability", seeds=args.seeds, n_episodes=N_EP, window=WIN,
                           wall_seconds=time.time() - t0), outd / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
