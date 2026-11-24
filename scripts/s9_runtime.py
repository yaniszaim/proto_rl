#!/usr/bin/env python
"""S9: what our rules cost to run, at the scale of the experiments and beyond (limitation L18). Descriptive; no
prediction. Only E1's 224 microseconds per decision (LQ, 4,000 states, one thread) was reported so far.

  robots      wall time per decision (one thread) of SIW and of the fixed rules with the real trained libraries
              (HalfCheetah A5 seed 110; Ant A2 seed 110), for batches of 1 and 100 parallel episodes: HalfCheetah's
              whole-action and blended SIW (21-point grid), Ant's horizon SIW (6-point simplex grid of four regimes,
              84 blends plus the stakes blend). Velocity models are stand-ins of the trained models' exact shapes
              (timing depends on shapes, not weights).
  newsvendor  ours (R9's v2, K = 4, the stakes rule) on real M5 series: time per series and per decision, the
              share spent refitting the regime model, and peak memory, for 100 and 1,000 series; the method is
              per series and independent, so time and memory at 50,000 series follow linearly (also reported).
Results: results/s9/runtime_<part>_<host>.json (+ the GPU benchmark of scripts/gpu_bench.py on each GPU type).

Usage:  python scripts/s9_runtime.py --part robots|newsvendor [--quick]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import resource
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

OUT = ROOT / "results" / "s9"


def per_call(fn, reps: int) -> float:
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps


def robots(quick: bool) -> dict:
    import torch
    from torch import nn
    torch.set_num_threads(1)
    reps = 5 if quick else 50
    res = {}
    # HalfCheetah: A5's libraries for seed 110
    from run_x3_cheetah import load_libraries, siw_policy
    from run_x3b_stakes_sweep import cfg_of
    import yaml
    proto = yaml.safe_load((ROOT / "configs/a5/x3_protocol.yaml").read_text())
    libs = load_libraries(110, str(ROOT / "results/a5/x3"))
    cfg = cfg_of(proto, 10.0, (1.0, 8.0))
    net = nn.Sequential(nn.Linear(23, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

    def vmodel(o, a):
        with torch.no_grad():
            return net(torch.as_tensor(np.c_[o, a], dtype=torch.float32))[:, 0].numpy()
    rng = np.random.default_rng(0)
    for N in (1, 100):
        o, b = rng.normal(0, 1, (N, 17)), rng.dirichlet([1, 1], N)
        for name, pol in (("siw_whole_actions", siw_policy(libs, vmodel, cfg, 2.0, k=(2.0, 9.0), blend=False)),
                          ("siw_blend_21", siw_policy(libs, vmodel, cfg, 2.0, k=(2.0, 9.0), blend=True)),
                          ("map", lambda o, b: np.where((b[:, 0] >= 0.5)[:, None], *[lib(torch.as_tensor(o, dtype=torch.float32)).detach().numpy() for lib in libs]))):
            s = per_call(lambda: pol(o, b), reps)
            res[f"cheetah_{name}_N{N}_ms_per_call"] = round(1e3 * s, 3)
            res[f"cheetah_{name}_N{N}_us_per_decision"] = round(1e6 * s / N, 1)
    # Ant: A2's libraries for seed 110, horizon SIW
    from run_a2_ant import fixed_rules, siw_policy_horizon, world
    aproto = yaml.safe_load((ROOT / "configs/a2/ant_protocol.yaml").read_text())
    alibs = [torch.load(ROOT / f"results/a2_confirm/models/cases_r{r}_s110.pt", weights_only=False) for r in range(4)]
    acfg = world(aproto, sigma=5.0, wrong_way=(1.0, 8.0, 1.0, 1.0))
    anet = nn.Sequential(nn.Linear(31, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))

    def vmh(o, c):
        with torch.no_grad():
            return anet(torch.as_tensor(np.c_[o, c], dtype=torch.float32)).numpy()
    for N in (1, 100):
        o, b = rng.normal(0, 1, (N, 27)), rng.dirichlet(np.ones(4), N)
        for name, pol in (("horizon_siw_grid6", siw_policy_horizon(alibs, vmh, acfg, 2.0, 20, n_grid=6)),
                          ("stakes_blend", fixed_rules(alibs, acfg)["stakes"]), ("map", fixed_rules(alibs, acfg)["map"])):
            s = per_call(lambda: pol(o, b), reps)
            res[f"ant_{name}_N{N}_ms_per_call"] = round(1e3 * s, 3)
            res[f"ant_{name}_N{N}_us_per_decision"] = round(1e6 * s / N, 1)
    return res


def newsvendor(quick: bool) -> dict:
    import r9_online_offsets as N
    import r12_high_service as R12
    series = R12.load("m5_item_state")
    res = {}
    for n in ((20,) if quick else (100, 1000)):
        sub = [series[i % len(series)] for i in range(n)]
        days = sum(len(s["x"]) - R12.R.BURN for s in sub)
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        t0 = time.perf_counter()
        N.run_level(sub, 0.3, 4, True, True, cr=0.95, rule="stakes")
        secs = time.perf_counter() - t0
        rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        unit = 1 if platform.system() == "Darwin" else 1024             # ru_maxrss: bytes on macOS, KiB on Linux
        res[f"n{n}"] = {"series": n, "decisions": int(days), "secs": round(secs, 2),
                        "ms_per_series": round(1e3 * secs / n, 1), "us_per_decision": round(1e6 * secs / days, 1),
                        "peak_rss_mb": round(rss1 * unit / 2**20, 1), "rss_growth_mb": round((rss1 - rss0) * unit / 2**20, 1)}
    big = res[max(res, key=lambda k: res[k]["series"])]
    res["extrapolated_50000_series"] = {"cpu_hours": round(big["ms_per_series"] * 50000 / 3.6e6, 2),
                                        "note": "per-series method; linear in the number of series; parallel over series"}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("robots", "newsvendor"), required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--done", action="store_true", help="also write results/s9/runtime_<part>.done (for the job runner)")
    a = ap.parse_args()
    res = {"host": socket.gethostname(), "machine": platform.machine(), "processor": platform.processor(),
           "threads": 1, **(robots(a.quick) if a.part == "robots" else newsvendor(a.quick))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"runtime_{a.part}_{socket.gethostname().split('.')[0]}{'_quick' if a.quick else ''}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if a.done:
        (OUT / f"runtime_{a.part}.done").write_text("ok\n")


if __name__ == "__main__":
    main()
