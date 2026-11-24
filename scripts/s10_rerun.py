#!/usr/bin/env python
"""S10: does a clean copy of the code reproduce two headline results? (limitation L19). Run on the cluster from the
uploaded snapshot (no git history, a different machine, the cluster's packages), against the results stored on the
laptop. Descriptive; the tolerances are fixed in advance (decision log, S10).

  r12   R12's primary cell, Rossmann at a critical ratio of 0.95: ours (K = 4, the stakes rule, alpha 0.3) and the
        KM-SAA baseline, every series; the costs against results/r12/rossmann. Passes if each panel total is within
        0.1% of the stored one (our EM is fitted in one batch over the series, so floating-point differences between
        CPUs can move single series; the largest per-series difference and the share of identical series are reported)
  a2    A2's hard-world rules for seeds 110 and 111 from the stored libraries (horizon SIW, its kappa and H chosen on
        development episodes, MAP, averaging, oracle), against results/a2_confirm. Physics and network inference run
        on another CPU, so episode returns can drift; reported as the relative difference of each mean return

Usage:  python scripts/s10_rerun.py --check r12|a2
        python scripts/s10_rerun.py --report
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

OUT = ROOT / "results" / "s10"


def check_r12() -> dict:
    import r12_high_service as R12
    import r9_online_offsets as N
    series = R12.load("rossmann")
    cr = 0.95
    q = N.run_level(series, 0.3, 4, True, True, cr=cr, rule="stakes")
    ours = pd.DataFrame({"id": [s["id"] for s in series], "h": [sum(R12.halves(qi, s["x"], cr)) for qi, s in zip(q, series)]})
    old = pd.read_csv(ROOT / "results/r12/rossmann/k4_cr0.95_a0.3.csv")
    m = ours.merge(old.assign(h_old=old.h1 + old.h2)[["id", "h_old"]], on="id")
    rel_ours = (m.h - m.h_old).abs() / m.h_old.abs().clip(lower=1e-9)
    base = [R12.baselines_one(s, cr) for s in series]
    km = pd.DataFrame({"id": [s["id"] for s in series], "h": [b["km_saa|h1"] + b["km_saa|h2"] for b in base]})
    oldb = pd.read_csv(ROOT / "results/r12/rossmann/baselines_cr0.95.csv")
    mb = km.merge(oldb.assign(h_old=oldb["km_saa|h1"] + oldb["km_saa|h2"])[["id", "h_old"]], on="id")
    rel_b = (mb.h - mb.h_old).abs() / mb.h_old.abs().clip(lower=1e-9)
    tot_o = abs(m.h.sum() - m.h_old.sum()) / abs(m.h_old.sum())
    tot_b = abs(mb.h.sum() - mb.h_old.sum()) / abs(mb.h_old.sum())
    return {"check": "r12", "series": len(m), "ours_total_rel_diff": float(tot_o), "km_saa_total_rel_diff": float(tot_b),
            "ours_max_series_rel_diff": float(rel_ours.max()), "ours_series_identical": float((rel_ours < 1e-6).mean()),
            "km_saa_max_series_rel_diff": float(rel_b.max()), "pass": bool(tot_o < 1e-3 and tot_b < 1e-3)}


def check_a2() -> dict:
    import yaml
    import run_a2_ant as A2
    proto = yaml.safe_load((ROOT / "configs/a2/ant_protocol.yaml").read_text())
    out = OUT / "a2_rerun"
    for sub in ("models", "done", "episodes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in (110, 111):
        for r in range(proto["world"]["R"]):                  # the stored libraries, read in place
            src = ROOT / "results/a2_confirm/models" / f"cases_r{r}_s{seed}.pt"
            dst = out / "models" / src.name
            if not dst.exists():
                dst.symlink_to(src)
        new = A2.task_rules_confirm(seed, proto, str(out))
        old = json.loads((ROOT / "results/a2_confirm/done" / f"confirm_rules_s{seed}.json").read_text())
        get = lambda rs, w, a: next((x["return"] for x in rs if x.get("world") == w and x.get("agent") == a), None)
        for w in proto["worlds"]:
            for agent in ("siw", "map", "avg", "oracle"):
                n_, o_ = get(new, w, agent), get(old, w, agent)
                if n_ is not None and o_ is not None:
                    rows.append({"seed": seed, "world": w, "agent": agent, "rerun": n_, "stored": o_,
                                 "rel_diff": abs(n_ - o_) / max(abs(o_), 1e-9)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "a2_rerun.csv", index=False)
    return {"check": "a2", "cells": len(df), "max_rel_diff": float(df.rel_diff.max()), "median_rel_diff": float(df.rel_diff.median())}


def report() -> None:
    res = [json.loads(p.read_text()) for p in sorted(OUT.glob("check_*.json"))]
    lines = ["# S10: a clean copy of the code against the stored results", "",
             f"Machine: {platform.machine()} {platform.processor()}, Python {platform.python_version()}", ""]
    lines += [f"- {json.dumps(r)}" for r in res]
    (OUT / "RERUN.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", choices=("r12", "a2"))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.report:
        report()
        return
    r = check_r12() if a.check == "r12" else check_a2()
    (OUT / f"check_{a.check}.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r))


if __name__ == "__main__":
    main()
