#!/usr/bin/env python
"""E3: HalfCheetah with a direction tracker fitted from data instead of the exact filter (plan E3; C1 did this in LQ).
Protocol: docs/decision_log.md (E3 entries).

For each library seed and world (easy: signal noise 1, equal stakes; hard: noise 10, wrong way costs 8x when the
direction is backward):
  explore   40 episodes in the switching world, acting with random blends of the two direction libraries (weights
            redrawn every 50 steps, small action noise); record velocities v_t and direction signals y_t
  fit       a two-regime switching regression y_t | z_t = i ~ N(g_i v_t + d_i, sigma^2), z Markov, by EM from 5 random
            starts (filters/switching_regression.py), choosing the start by held-out likelihood (last 10 episodes).
            No direction label is used; the fitted regimes are aligned to the true ones only for reporting
  score     with the exact tracker and with the fitted one (which also replaces the signal model in SIW's
            information term): kappa chosen on development episodes, then SIW (regret stakes), MAP, cost-sensitive
            MAP and averaging on X3b's 100-episode test tape. The velocity model is fitted once per seed, as in X3b.
Libraries: X3's (labelled, results/x3) by default; --libraries points elsewhere (e.g. M3's label-free ones).

Usage:  python scripts/run_e3_fitted_tracker.py --seeds 0 1 2 3 4 [--libraries results/x3] [--out results/e3]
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

from protorl.utils import protocol_path, run_manifest, save_json

WORLDS = {"easy": {"sigma": 1.0, "wrong_way": (1.0, 1.0)}, "hard": {"sigma": 10.0, "wrong_way": (1.0, 8.0)}}
FIT = {"episodes": 30, "val_episodes": 10, "n_init": 5, "redraw": 50, "noise": 0.1}


def explore(cfg, libs, seed: int, n: int):
    """Velocities, signals and (for reporting only) true directions from random blends of the libraries."""
    import torch
    from protorl.benchmarks.cheetah_switch import SIGNS, CheetahBatch, make_cheetah_tape
    rng = np.random.default_rng(seed)
    tape = make_cheetah_tape(cfg, n, seed=seed)
    batch = CheetahBatch(cfg, n)
    batch.reset(tape.reset_seeds, tape.z[0])
    V, Y = np.zeros((n, cfg.horizon)), np.zeros((n, cfg.horizon))
    c = rng.random(n)
    for t in range(cfg.horizon):
        if t % FIT["redraw"] == 0:
            c = rng.random(n)
        batch.z = tape.z[t].copy()
        with torch.no_grad():
            o = torch.as_tensor(batch.obs, dtype=torch.float32)
            a = c[:, None] * libs[0](o).numpy() + (1 - c[:, None]) * libs[1](o).numpy()
        a = np.clip(a + rng.normal(0, FIT["noise"], a.shape), -1, 1)
        _, v = batch.step(a, tape.eps[t], None, fixed=True)
        V[:, t], Y[:, t] = v, SIGNS[tape.z[t]] * v + cfg.sigma * tape.eps[t]
    return V, Y, tape.z.T


def task(seed: int, proto: dict, libdir: str, out: str) -> list[dict]:
    import torch
    from protorl.benchmarks.cheetah_switch import cheetah_rollout, make_cheetah_tape
    from protorl.filters.switching_regression import SwitchingRegression
    from run_x3_cheetah import fit_velocity_model, load_libraries, siw_policy
    from run_x3b_stakes_sweep import DEV_N, cfg_of, regret_stakes, test_tape
    torch.set_num_threads(1)
    libs = load_libraries(seed, libdir)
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
        n_fit, n_val = FIT["episodes"], FIT["val_episodes"]
        V, Y, Z = explore(cfg, libs, seed + 31, n_fit + n_val)
        zeros = np.zeros_like(V)
        model, recs = SwitchingRegression.fit_em(zeros[:n_fit], V[:n_fit], Y[:n_fit], R=2, n_init=FIT["n_init"], seed=seed,
                                                 X_val=zeros[n_fit:], A_val=V[n_fit:], Xn_val=Y[n_fit:], fix_A=0.0)
        model = model.align_to(sym.info_equivalent())
        fitted = {"g": model.g, "d": model.d, "sigma": float(model.sigma), "T": model.T}
        info_fit = model.to_env(sym.info_equivalent())
        k = np.asarray(regret_stakes(w["wrong_way"]), dtype=float)
        o_dev = cheetah_rollout(sym, dev, oracle_pol, oracle=True).mean()
        meta = {"seed": seed, "world": name, "velocity_r2": r2, "fit_g": model.g.round(3).tolist(),
                "fit_d": model.d.round(3).tolist(), "fit_sigma": round(float(model.sigma), 3),
                "fit_stay": np.diag(model.T).round(4).tolist()}
        for kind, tr, ienv in (("exact", None, None), ("fitted", fitted, info_fit)):
            gaps = [(o_dev - cheetah_rollout(sym, dev, siw_policy(libs, vmodel, sym, kap, info_env=ienv), tracker=tr).mean()) / abs(o_dev)
                    for kap in proto["kappa_grid"]]
            kappa = float(proto["kappa_grid"][int(np.argmin(gaps))])
            pols = {"siw": siw_policy(libs, vmodel, cfg, kappa, k=k, info_env=ienv),
                    "map": lambda o, b: np.where((b[:, 0] >= 0.5)[:, None], *mus(o)),
                    "map_stakes": lambda o, b: np.where(((b * k)[:, 0] >= (b * k)[:, 1])[:, None], *mus(o)),
                    "avg": lambda o, b: b[:, :1] * mus(o)[0] + b[:, 1:] * mus(o)[1]}
            for agent, p in pols.items():
                ret = cheetah_rollout(cfg, tape, p, tracker=tr)
                np.save(Path(out) / "episodes" / f"s{seed}_{name}_{kind}_{agent}.npy", ret)
                rows.append({**meta, "tracker": kind, "agent": agent, "kappa": kappa, "return": float(ret.mean())})
    (Path(out) / "done" / f"s{seed}.json").write_text(json.dumps(rows))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--libraries", default=str(ROOT / "results" / "x3"))
    ap.add_argument("--out", default=str(ROOT / "results" / "e3"))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    proto = yaml.safe_load(open(protocol_path(ROOT / "configs" / "x3_protocol.yaml")))
    if args.smoke:
        proto["velocity_model"].update(episodes=2, iterations=50)
        proto["kappa_grid"] = proto["kappa_grid"][:2]
        proto.setdefault("x3b", {}).update(dev_n=2, test_tape={"n": 2, "seed": 50101})
        FIT.update(episodes=3, val_episodes=2, n_init=2)
    out = Path(args.out)
    for sub in ("episodes", "done"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    todo = [s for s in args.seeds if not (out / "done" / f"s{s}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed({pool.submit(task, s, proto, args.libraries, str(out)): s for s in todo}):
            print(f"[{time.time() - t0:6.0f}s] seed {f.result()[0]['seed']} done", flush=True)
    df = pd.DataFrame([r for s in args.seeds for r in json.loads((out / "done" / f"s{s}.json").read_text())])
    df.to_csv(out / "runs.csv", index=False)
    piv = df.pivot_table(index=["world", "seed"], columns=["tracker", "agent"], values="return")
    rows = []
    for name in WORLDS:
        p = piv.loc[name]
        g_ex = p[("exact", "siw")] - p[("exact", "avg")]
        g_fit = p[("fitted", "siw")] - p[("fitted", "avg")]
        d = p[("fitted", "siw")] - p[("exact", "siw")]
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
        rows.append({"world": name, "gain_exact": g_ex.mean(), "gain_fitted": g_fit.mean(),
                     "kept": g_fit.mean() / g_ex.mean() if g_ex.mean() != 0 else float("nan"),
                     "siw_fitted_minus_exact": d.mean(), "ci_half": h})
    kept = pd.DataFrame(rows)
    kept.to_csv(out / "gain_kept.csv", index=False)
    fits = df.drop_duplicates(["world", "seed"])[["world", "seed", "fit_g", "fit_d", "fit_sigma", "fit_stay"]]
    lines = ["# E3: fitted direction tracker instead of the exact filter (HalfCheetah)", "",
             f"Libraries: {args.libraries}. SIW's gain over averaging with each tracker, and the share kept:", "", "```",
             kept.round(3).to_string(index=False), "```", "", "Returns by world, seed, tracker and rule", "", "```",
             piv.round(0).to_string(), "```", "", "Fitted signal models (aligned to the true regimes for reporting)", "", "```",
             fits.to_string(index=False), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="E3 fitted tracker", libraries=args.libraries, seeds=args.seeds, fit=FIT,
                           smoke=args.smoke, wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
