#!/usr/bin/env python
"""Exploratory (development seeds 0-2): do HalfCheetah gait libraries blend well? Protocol: docs/decision_log.md (M3
development outcome and this diagnostic's entry).

In M3's development run, SIW over label-free libraries fell below cost-sensitive MAP in the hard world, while with X3's
labelled libraries the stakes blend matched SIW and beat cost-sensitive MAP (X3b). If torque blends of the label-free
gaits run badly, any rule that blends suffers. For both library sets, in the hard world on X3b's test tape:
  stakes      the stakes blend (SIW with kappa = 0)
  siw_pure    SIW restricted to whole library actions: argmax over c in {0, 1} of -regret + lambda I (no blends),
              kappa chosen on development episodes as for SIW
  map_stakes  cost-sensitive MAP (whole library actions, no information term)
plus SIW, re-scored with one velocity-model fit per seed.

Usage:  python scripts/explore_m3_blending.py [--workers 3]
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

LIBS = {"labelled": ROOT / "results" / "x3", "label_free": ROOT / "results" / "m3_dev"}
SEEDS = [0, 1, 2]
HARD = {"sigma": 10.0, "wrong_way": (1.0, 8.0)}


def pure_siw_policy(libs, vmodel, cfg, kappa: float, k):
    """SIW over whole library actions only (c in {0, 1})."""
    import torch
    from protorl.actors.rules import mutual_information
    info_env, k = cfg.info_equivalent(), np.asarray(k, dtype=float)

    def pol(o, b):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            m0, m1 = libs[0](t).numpy(), libs[1](t).numpy()
        bk = b * k
        d2 = ((m0 - m1) ** 2).sum(1)
        cs = np.tile([0.0, 1.0], (len(o), 1))
        regret = d2[:, None] * (bk[:, :1] * (1 - cs) ** 2 + bk[:, 1:] * cs ** 2)
        a = cs[..., None] * m0[:, None] + (1 - cs[..., None]) * m1[:, None]
        N, C = cs.shape
        v = vmodel(np.repeat(o, C, 0), a.reshape(N * C, -1)).reshape(N, C)
        score = -regret + (kappa * bk.sum(1) * d2)[:, None] * mutual_information(info_env, v, b)
        c = cs[np.arange(N), np.argmax(score, 1)]
        return c[:, None] * m0 + (1 - c[:, None]) * m1
    return pol


def task(lib_set: str, seed: int, proto: dict) -> list[dict]:
    import torch
    from protorl.benchmarks.cheetah_switch import cheetah_rollout, make_cheetah_tape
    from run_x3_cheetah import fit_velocity_model, load_libraries, siw_policy
    from run_x3b_stakes_sweep import DEV_N, cfg_of, regret_stakes, test_tape
    torch.set_num_threads(1)
    libs = load_libraries(seed, str(LIBS[lib_set]))
    ev = proto["eval"]
    dev = make_cheetah_tape(cfg_of(proto, 1.0, (1, 1)), proto.get("x3b", {}).get("dev_n", DEV_N), seed=ev["dev_seed"] + seed)
    tape = test_tape(proto)
    vmodel, _ = fit_velocity_model(cfg_of(proto, 1.0, (1, 1)), libs, seed, proto)
    cfg, sym = cfg_of(proto, HARD["sigma"], HARD["wrong_way"]), cfg_of(proto, HARD["sigma"], (1, 1))
    k = np.asarray(regret_stakes(HARD["wrong_way"]), dtype=float)

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return libs[0](t).numpy(), libs[1](t).numpy()
    oracle_pol = lambda o, b, z: np.where((z == 0)[:, None], *mus(o))
    o_dev = cheetah_rollout(sym, dev, oracle_pol, oracle=True).mean()
    rows = []
    for name, make in (("siw", lambda kap, kk: siw_policy(libs, vmodel, sym if kk is None else cfg, kap, k=(1, 1) if kk is None else kk)),
                       ("siw_pure", lambda kap, kk: pure_siw_policy(libs, vmodel, sym if kk is None else cfg, kap, (1, 1) if kk is None else kk))):
        gaps = [(o_dev - cheetah_rollout(sym, dev, make(kap, None)).mean()) / abs(o_dev) for kap in proto["kappa_grid"]]
        kappa = float(proto["kappa_grid"][int(np.argmin(gaps))])
        rows.append({"libraries": lib_set, "seed": seed, "agent": name, "kappa": kappa,
                     "return": float(cheetah_rollout(cfg, tape, make(kappa, k)).mean())})
    stakes = lambda o, b: ((b * k)[:, :1] / (b * k).sum(1, keepdims=True)) * mus(o)[0] + ((b * k)[:, 1:] / (b * k).sum(1, keepdims=True)) * mus(o)[1]
    map_stakes = lambda o, b: np.where(((b * k)[:, 0] >= (b * k)[:, 1])[:, None], *mus(o))
    for name, p in (("stakes", stakes), ("map_stakes", map_stakes)):
        rows.append({"libraries": lib_set, "seed": seed, "agent": name, "return": float(cheetah_rollout(cfg, tape, p).mean())})
    rows.append({"libraries": lib_set, "seed": seed, "agent": "oracle",
                 "return": float(cheetah_rollout(cfg, tape, oracle_pol, oracle=True).mean())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    proto = yaml.safe_load(open(protocol_path(ROOT / "configs" / "x3_protocol.yaml")))
    out = ROOT / "results" / "m3_blending_explore"
    (out / "done").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(ls, s) for ls in LIBS for s in SEEDS if not (out / "done" / f"{ls}_s{s}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed({pool.submit(task, ls, s, proto): (ls, s) for ls, s in jobs}):
            rows = f.result()
            (out / "done" / f"{rows[0]['libraries']}_s{rows[0]['seed']}.json").write_text(json.dumps(rows))
            print(f"[{time.time() - t0:5.0f}s] {rows[0]['libraries']} s{rows[0]['seed']} done", flush=True)
    df = pd.DataFrame([r for ls in LIBS for s in SEEDS for r in json.loads((out / "done" / f"{ls}_s{s}.json").read_text())])
    df.to_csv(out / "results.csv", index=False)
    piv = df.pivot_table(index=["libraries", "seed"], columns="agent", values="return")
    lines = ["# Exploratory: do the gait libraries blend well? (hard world, X3b's test tape)", "", "```",
             piv.round(0).to_string(), "", piv.groupby(level=0).mean().round(0).to_string(), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    save_json(run_manifest(experiment="M3 blending exploration", seeds=SEEDS, wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
