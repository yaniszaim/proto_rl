#!/usr/bin/env python
"""Experiment B3 (M3): are the explanations faithful? Protocol: configs/b3_protocol.yaml.

SIW-trained and averaging-trained libraries (B1b recipe, regime hidden, exact tracker) are trained in the key worlds
and saved, then examined on the shared tape:
  exactness     max |action - sum of case contributions c_i w_ik(x) u_ik| over every decision
  fidelity      each library used alone when its regime is known, REC against the regime-known oracle
  compactness   effective number of cases per decision, N_eff = 1 / sum_{i,k} (c_i w_ik)^2 (inverse Simpson index)
  traces        one AO-E episode around a regime switch: belief, decision weights and the largest case contributions

Outputs: results/b3/{runs.csv, SUMMARY.md, trace_AO-E.png, manifest.json}; models in results/b3/models/ (git-ignored).

Usage:  python scripts/run_b3_explanations.py [--workers 8] [--smoke]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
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

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.utils import eval_seed, results_root, run_manifest, save_json
from run_b1_learned_libraries import kappa_crit, reference_paths

EVAL_SEED, N_EVAL = eval_seed(), 4000           # 10001; a fresh tape in E2 confirmation runs


def task(key: str, env_dict: dict, rule: str, seed: int, nu: float, cfg_dict: dict, out: str) -> dict:
    import torch

    from protorl.actors import extract_medoids
    from protorl.actors.torch_prototypes import TorchPrototypeActor
    from protorl.agents import TD3Config
    from protorl.agents.td3_belief import train_td3_belief
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known

    torch.set_num_threads(1)
    env = SwitchingLQ.from_dict(env_dict)
    sol = solve_regime_known(env)

    def make_actor(states, regimes):
        mean, std = np.array([states.mean()]), np.array([states.std()])
        protos = []
        for i in range(env.R):
            pool = states[regimes == i]
            if len(pool) < 20 * 8:
                pool = states
            protos.append(np.sort(pool[extract_medoids((pool - mean) / std, 8, seed=seed)]))
        return TorchPrototypeActor(np.stack(protos), tau=0.25, a_max=env.a_max, mean=mean, std=std)

    agent, info = train_td3_belief(env, make_actor, TD3Config(**cfg_dict), seed=seed, rule=rule, stakes="exact",
                                   exact_stakes=sol.D[0], kappa=nu * kappa_crit(env), log=lambda m: None)
    mdir = Path(out) / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": agent.actor.state_dict(), "states": agent.actor.states.numpy(), "mean": agent.actor.mean.numpy(),
                "std": agent.actor.std.numpy(), "tau": agent.actor.tau}, mdir / f"{key}__{rule}_s{seed}.pt")

    # exactness and compactness along the agent's own trajectories on the shared tape
    tape = make_tape(env, N_EVAL, seed=EVAL_SEED)
    filt, pol = ExactFilter(env), agent.policy()
    x, b = tape.x0.copy(), filt.initial(N_EVAL)
    max_err, neff, trace = 0.0, [], []
    for t in range(env.horizon):
        with torch.no_grad():
            s = torch.as_tensor(x[:, None], dtype=torch.float32)
            bt = torch.as_tensor(b, dtype=torch.float32)
            mu = agent.actor.recommendations(s)
            c = agent.weights(s, bt, mu)                                  # decision weights actually used
            w = agent.actor.weights(s)                                    # (N, R, K)
            contrib = c[:, :, None] * w * agent.actor.actions[None]       # (N, R, K)
            a = agent.act_torch(s, bt).numpy().astype(float)
        max_err = max(max_err, float(np.abs(a - contrib.sum((1, 2)).numpy()).max()))
        share = (c[:, :, None] * w).reshape(N_EVAL, -1).numpy()
        neff.append(1.0 / (share ** 2).sum(1))
        if key == "AO-E" and rule == "siw" and seed == 0:
            trace.append({"t": t, "b0": b[:, 0].copy(), "c0": c[:, 0].numpy().copy(), "a": a.copy(),
                          "contrib": contrib.reshape(N_EVAL, -1).numpy().copy(), "x": x.copy()})
        a_exec = env.clip(a)
        xn, _ = env.step(x, a_exec, tape.z[t], tape.eps[t])
        b = filt.update(b, x, a_exec, xn)
        x = xn
    neff = np.concatenate(neff)

    lib = agent.actor.to_library()
    oracle = np.load(reference_paths(key)[1])
    fid = rollout(env, tape, lambda t, xx, bb, z: lib.recommendations(np.asarray(xx))[np.arange(len(xx)), z],
                  oracle=True, track_delays=False)
    res = rollout(env, tape, agent.policy(), track_delays=False)
    bayes = np.load(reference_paths(key)[0])
    if trace:
        np.savez_compressed(Path(out) / "trace_AO-E.npz", z=tape.z[:, :200], case_states=agent.actor.states.numpy(),
                            **{k: np.stack([tr[k] for tr in trace]) for k in ("b0", "c0", "a", "contrib", "x")})
    return {"world": key, "rule": rule, "seed": seed, "rec": (res.costs - bayes).mean() / bayes.mean(),
            "fidelity_rec": (fid.costs - oracle).mean() / oracle.mean(), "max_reconstruction_error": max_err,
            "neff_mean": float(neff.mean()), "neff_median": float(np.median(neff)), "share_neff_le_3": float((neff <= 3).mean())}


def plot_trace(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = out / "trace_AO-E.npz"
    if not f.exists():
        return
    d = np.load(f)
    z = d["z"]                                                            # (H, N)
    sw = np.where((z[1:] != z[:-1]).sum(0) == 1)[0]                       # episodes with exactly one switch
    sw = [n for n in sw if 40 <= np.argmax(z[1:, n] != z[:-1, n]) <= 150]
    if not sw:
        return
    n = sw[0]
    ts = np.argmax(z[1:, n] != z[:-1, n]) + 1
    lo, hi = ts - 15, ts + 25
    T = np.arange(lo, hi)
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.6), sharex=True, facecolor=surface)
    for ax in axes:
        ax.set_facecolor(surface)
        ax.axvline(ts, color=ink2, lw=0.8, ls=(0, (4, 3)))
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.tick_params(colors=ink2, labelsize=8.5, length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid)
    axes[0].plot(T, 1 - z[lo:hi, n], color="#52514e", lw=1.2, drawstyle="steps-post", label="true regime is 0")
    axes[0].plot(T, d["b0"][lo:hi, n], color="#2a78d6", lw=2, label="belief in regime 0")
    axes[0].plot(T, d["c0"][lo:hi, n], color="#eb6834", lw=2, label="SIW weight on library 0")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=ink2, loc="center left")
    axes[0].set_ylabel("probability / weight", fontsize=8.5, color=ink2)
    axes[1].plot(T, d["a"][lo:hi, n], color=ink, lw=1.8)
    axes[1].set_ylabel("action", fontsize=8.5, color=ink2)
    contrib = d["contrib"][lo:hi, n]                                      # (len, R*K)
    top = np.argsort(-np.abs(contrib).sum(0))[:4]
    cols = ["#2a78d6", "#1baf7a", "#eb6834", "#eda100"]
    K = contrib.shape[1] // 2
    st = d["case_states"]
    for c_, j in zip(cols, top):
        lab = f"library {j // K}, case at x = {st[j // K, j % K, 0]:+.2f}"
        axes[2].plot(T, contrib[:, j], color=c_, lw=1.8, label=lab)
    axes[2].legend(frameon=False, fontsize=8, labelcolor=ink2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    axes[2].set_ylabel("contribution to the action", fontsize=8.5, color=ink2)
    axes[2].set_xlabel("time step (dashed line: regime switch)", fontsize=8.5, color=ink2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.text(0.01, 0.985, "How SIW explains its actions around a regime switch (AO-E, learned libraries)", fontsize=10.5,
             color=ink, ha="left", va="top")
    fig.text(0.01, 0.955, "Each action is the exact sum of case contributions; the weight moves to the new regime's library "
             "within a few steps", fontsize=8, color=ink2, ha="left", va="top")
    fig.savefig(out / "trace_AO-E.png", dpi=180, facecolor=surface)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(results_root() / "b3"))
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "b3_protocol.yaml"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    proto = yaml.safe_load(Path(args.protocol).read_text())
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    from protorl.agents import TD3Config
    cfg = replace(TD3Config(), refresh_steps=tuple(proto["recipe"]["refresh_steps"]))
    seeds, worlds = proto["seeds"], proto["worlds"]
    if args.smoke:
        cfg = replace(cfg, total_steps=12_000, warmup=4_000, eval_every=4_000, refresh_steps=(8_000,))
        seeds, worlds = [0], ["AO-E"]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(task, w, cells[w].to_dict(), r, s, float(proto["recipe"]["nu"]), asdict(cfg), str(out))
                for w in worlds for r in proto["rules"] for s in seeds]
        rows = [f.result() for f in futs]
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    plot_trace(out)
    S = runs.groupby(["world", "rule"]).mean(numeric_only=True)
    checks = []
    if not args.smoke:
        checks.append({"id": "exact_reconstruction", "pass": bool(runs.max_reconstruction_error.max() < 1e-6),
                       "detail": f"max error {runs.max_reconstruction_error.max():.1e}"})
        fid = {w: S.loc[(w, "siw"), "fidelity_rec"] for w in worlds}
        checks.append({"id": "siw_libraries_faithful", "pass": all(v <= 0.10 for v in fid.values()),
                       "detail": ", ".join(f"{w} {v:+.1%}" for w, v in fid.items())})
        dist = {w: S.loc[(w, "avg"), "fidelity_rec"] - S.loc[(w, "siw"), "fidelity_rec"] for w in ("AO-E", "AO-U")}
        checks.append({"id": "averaging_distorts_libraries", "pass": all(v >= 0.05 for v in dist.values()),
                       "detail": ", ".join(f"{w}: averaging-trained minus SIW-trained fidelity {v:+.1%}" for w, v in dist.items())})
        ne = {w: S.loc[(w, "siw"), "neff_mean"] for w in worlds}
        checks.append({"id": "compact_explanations", "pass": all(v <= 3.0 for v in ne.values()),
                       "detail": ", ".join(f"{w} {v:.2f}" for w, v in ne.items())})
    checks = pd.DataFrame(checks)
    checks.to_csv(out / "predictions_check.csv", index=False)
    save_json(run_manifest(experiment="B3", smoke=args.smoke, td3=asdict(cfg), seeds=seeds, wall_seconds=time.time() - t0),
              out / "manifest.json")
    lines = ["# B3 (M3): faithful explanations", ""]
    if len(checks):
        lines += [f"**Pre-registered success (plan B3):** -> **{'MET' if checks['pass'].all() else 'NOT MET'}**.", "",
                  "| Check | Pass | Detail |", "|---|---|---|"]
        lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
        lines.append("")
    lines += ["| World | Rule | REC vs Bayes | Library fidelity | Mean effective cases | Decisions with <= 3 cases | Max reconstruction error |",
              "|---|---|---|---|---|---|---|"]
    for (w, r), v in S.iterrows():
        lines.append(f"| {w} | {r} | {v.rec:+.1%} | {v.fidelity_rec:+.1%} | {v.neff_mean:.2f} | {v.share_neff_le_3:.0%} | "
                     f"{v.max_reconstruction_error:.1e} |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
