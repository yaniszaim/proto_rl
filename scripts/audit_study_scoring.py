#!/usr/bin/env python
"""Audit of the empirical ProtoHedge study's scoring (a by-product of D3).

The study trains and selects checkpoints in worlds with dt = 0.02 (its runner's merged default config) but scores its
saved models in worlds with dt = 1/252, so at scoring time the time-left feature is 5 times smaller than in training.
This script scores every saved model both ways, reruns the study's validation-only model selection on the consistent
scores, and, with --test (only after D3 is graded), scores the selected models on test, recomputes the paper's pooled
table with the study's own bootstrap, and writes consistent test outcomes for an A5 rerun.
Protocol: docs/decision_log.md (2026-10-24, audit of the empirical study's scoring).

Data policy: inputs are licensed (WRDS). Per-episode outputs stay outside the repository (LOCAL below); the repository
receives aggregates only.

Usage:  python scripts/audit_study_scoring.py            # validation part
        python scripts/audit_study_scoring.py --test     # test part (after D3 is graded)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from protorl.finance import deephedging_module
from protorl.finance import option_panel as op
from protorl.utils import run_manifest, save_json

LIABILITIES = ["european_call", "asian_call"]
SEEDS = [1234, 2345, 3456]
SCORINGS = {"reported": None, "consistent": op.STUDY_DT}          # dt override (None = the class default 1/252)
SELECTIONS = ["best_screened_proto_mean", "best_screened_proto_cvar05"]
MAX_BOUND_OCCUPANCY = 0.5                                           # the study's locked validation screen
PANEL_SEED, BLOCK, N_BOOT = 20260828, 20, 2000                      # the paper's pooled-table bootstrap
LOCAL = op.LOCAL_RUNS / "protorl_study_audit"
OUT = ROOT / "results" / "study_audit"
METRICS = ["liability_offset_mean", "liability_offset_cvar05", "liability_offset_rmse", "liability_offset_downside_deviation",
           "pct_at_any_position_bound", "pct_paths_touch_any_position_bound"]


def study_dir(liab: str, tk: str) -> Path:
    return op.STUDY_DIR / liab / f"{tk}_full_grid_800_epochs"


def score(gym, meta: dict, idx: np.ndarray, dt) -> tuple[np.ndarray, dict]:
    """The study's evaluate_gym, in a world with the given dt."""
    import torch
    sweep, world_mod, base_m = (deephedging_module(n) for n in ("real_data_sweep_torch", "world_real_torch", "base_torch"))
    cfg = sweep.world_cfg(data_path=meta["data_path"], indices=idx, **meta["world_kwargs"])
    if dt is not None:
        cfg["dt"] = dt
    world = world_mod.RealWorld_Spot_ATM_Torch(cfg)
    gym.eval()
    with torch.no_grad():
        res = gym.forward(base_m.torchCast(world.torch_data, device="cpu"), training=False, return_paths=True)
    res = {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in res.items()}
    return res["liability_offset"].numpy().astype(float), sweep.summarize_result(res, market=world.data.market)


def artifacts(liab: str, tk: str, seed: int):
    for art in sorted((study_dir(liab, tk) / "model_artifacts" / f"seed_{seed}" / "risk_cvar").iterdir()):
        yield art, json.loads((art / "artifact_metadata.json").read_text())


def validation_part() -> None:
    ra, sweep = deephedging_module("real_data_analysis_torch"), deephedging_module("real_data_sweep_torch")
    t0, rows, sel_rows = time.time(), [], []
    for liab in LIABILITIES:
        for tk in op.TICKERS:
            d = study_dir(liab, tk)
            val = np.load(d / "fixed_chronological_splits.npz")["val"]
            rec = pd.read_csv(d / "sweep_metrics.csv")
            rec = rec[rec.split == "val"]
            for seed in SEEDS:
                for art, meta in artifacts(liab, tk, seed):
                    gym = ra.load_model_artifact(art)["gym"]
                    r_rec = rec[(rec.model == meta["model_name"]) & (rec.seed == seed)].iloc[0]
                    for scoring, dt in SCORINGS.items():
                        _, m = score(gym, meta, val, dt)
                        rows.append({"liability": liab, "ticker": tk, "seed": seed, "model": meta["model_name"],
                                     "model_family": meta["model_family"], "risk_measure": meta["risk_measure"],
                                     "prototype_source": meta["prototype_source"], "n_prototypes": meta["n_prototypes"],
                                     "weighted_similarity": meta["weighted_similarity"],
                                     "learn_distance_feature_weights": meta["learn_distance_feature_weights"],
                                     "scoring": scoring, "split": "val", **{k: float(m[k]) for k in METRICS},
                                     "recorded_cvar05": float(r_rec.liability_offset_cvar05)})
            print(f"[{time.time() - t0:5.0f}s] {liab} {tk}", flush=True)
    df = pd.DataFrame(rows)
    rep = df[df.scoring == "reported"]
    repro = float((rep.liability_offset_cvar05 - rep.recorded_cvar05).abs().max())
    for liab in LIABILITIES:
        for tk in op.TICKERS:
            chosen = pd.read_csv(study_dir(liab, tk) / "validation_selected_models.csv").set_index("selection").model
            for scoring in SCORINGS:
                sub = df[(df.liability == liab) & (df.ticker == tk) & (df.scoring == scoring) & (df.model_family == "proto")]
                _, sel = sweep.select_proto_configs_from_validation(sub, expected_seeds=len(SEEDS),
                                                                   max_bound_occupancy=MAX_BOUND_OCCUPANCY)
                for _, s in sel.iterrows():
                    sel_rows.append({"liability": liab, "ticker": tk, "scoring": scoring, "selection": s.selection,
                                     "model": s.model, "study_selected": chosen[s.selection],
                                     "val_mean_avg": s.liability_offset_mean_avg, "val_cvar05_avg": s.liability_offset_cvar05_avg})
    sel = pd.DataFrame(sel_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["split"]).to_csv(OUT / "validation_scores.csv", index=False)
    sel.to_csv(OUT / "selections.csv", index=False)
    save_json(run_manifest(experiment="study_audit_validation", scorings={k: v for k, v in SCORINGS.items()},
                           reproduction_max_abs_cvar05_diff=repro, wall_seconds=time.time() - t0), OUT / "manifest_validation.json")
    write_validation_summary(df, sel, repro)
    print(f"done in {time.time() - t0:.0f}s; reported scoring reproduces the recorded validation CVaR5 to {repro:.1e}")


def write_validation_summary(df: pd.DataFrame, sel: pd.DataFrame, repro: float) -> None:
    piv = df.pivot_table(index=["liability", "ticker", "seed", "model", "model_family"], columns="scoring",
                         values="liability_offset_cvar05").reset_index()
    piv["rel"] = (piv.consistent - piv.reported) / piv.reported.abs()
    f = lambda v: f"{v:+.1%}"
    lines = ["# Audit of the empirical study's scoring: validation", "",
             f"Every saved model scored as the study did (dt = 1/252; reproduces the recorded validation CVaR5 to "
             f"{repro:.1e}) and in its training world (dt = 0.02). Relative change = (consistent - reported) / |reported|; "
             "negative = more tail risk than reported.", "",
             "| Liability | Family | Mean relative change of validation CVaR5 | Median | Share of fits worse than reported |",
             "|---|---|---|---|---|"]
    for (liab, fam), g in piv.groupby(["liability", "model_family"]):
        lines.append(f"| {liab} | {fam} | {f(g.rel.mean())} | {f(g.rel.median())} | {(g.rel < 0).mean():.0%} |")
    lines += ["", "Validation-only selection rerun with the study's own function (bound-occupancy screen 0.5):", "",
              "| Liability | Selection | Reported scoring reproduces the study's choice | Choice changes under consistent scoring |",
              "|---|---|---|---|"]
    for (liab, s), g in sel.groupby(["liability", "selection"]):
        r, c = g[g.scoring == "reported"], g[g.scoring == "consistent"]
        lines.append(f"| {liab} | {s} | {(r.model == r.study_selected).sum()}/{len(r)} | "
                     f"{(c.model.values != r.model.values).sum()}/{len(c)} |")
    # validation analogue of the paper's headline: selected ProtoHedge minus Deep Hedging, CVaR5, seed-averaged
    lines += ["", "Validation CVaR5 of the selected ProtoHedge minus Deep Hedging (mean over underlyings of seed-averaged "
              "differences; positive = ProtoHedge has less tail risk). Validation is where the selection happens, so this "
              "is optimistic for both scorings; test follows after D3.", "",
              "| Liability | Selection | Reported scoring, study's choice | Consistent scoring, study's choice | "
              "Consistent scoring, consistent choice |", "|---|---|---|---|---|"]
    v = df.set_index(["liability", "ticker", "scoring", "model", "seed"]).liability_offset_cvar05
    for (liab, s), g in sel.groupby(["liability", "selection"]):
        out = []
        for scoring, which in (("reported", "study_selected"), ("consistent", "study_selected"), ("consistent", "model")):
            diffs = []
            for tk in op.TICKERS:
                m = g[(g.ticker == tk) & (g.scoring == "consistent")][which].iloc[0]
                diffs.append(np.mean([v[(liab, tk, scoring, m, sd)] - v[(liab, tk, scoring, "vanilla", sd)] for sd in SEEDS]))
            out.append(f"{np.mean(diffs):+.4f} ({sum(x > 0 for x in diffs)}/10)")
        lines.append(f"| {liab} | {s} | " + " | ".join(out) + " |")
    (OUT / "SUMMARY_validation.md").write_text("\n".join(lines) + "\n")


def test_part() -> None:
    """Scores the study's and the consistent selections and Deep Hedging on test; the paper's pooled table; A5 inputs."""
    ra, om = deephedging_module("real_data_analysis_torch"), deephedging_module("outcome_metrics")
    sel = pd.read_csv(OUT / "selections.csv")
    t0, store, recon = time.time(), {}, []
    for liab in LIABILITIES:
        for tk in op.TICKERS:
            d = study_dir(liab, tk)
            test = np.load(d / "fixed_chronological_splits.npz")["test"]
            g = sel[(sel.liability == liab) & (sel.ticker == tk) & (sel.scoring == "consistent")]
            need = set(g.model) | set(g.study_selected) | {"vanilla"}
            z = np.load(d / "paired_test_liability_offsets.npz")
            for seed in SEEDS:
                for art, meta in artifacts(liab, tk, seed):
                    if meta["model_name"] not in need:
                        continue
                    gym = ra.load_model_artifact(art)["gym"]
                    for scoring, dt in SCORINGS.items():
                        store[(liab, tk, scoring, meta["model_name"], seed)] = score(gym, meta, test, dt)[0]
            for _, r in g.iterrows():                      # the reported scoring must reproduce the study's test outcomes
                mine = np.stack([store[(liab, tk, "reported", r.study_selected, s)] for s in SEEDS])
                recon.append(float(np.abs(mine - z[f"{r.selection}__candidate__by_seed"]).max()))
            print(f"[{time.time() - t0:5.0f}s] {liab} {tk}", flush=True)
    rows = []
    for liab in LIABILITIES:
        for s_idx, s in enumerate(SELECTIONS):
            for label, scoring, which in (("reported (paper)", "reported", "study_selected"),
                                          ("consistent, study's choice", "consistent", "study_selected"),
                                          ("consistent, consistent choice", "consistent", "model")):
                cand, bench = {}, {}
                for tk in op.TICKERS:
                    m = sel[(sel.liability == liab) & (sel.ticker == tk) & (sel.scoring == "consistent") & (sel.selection == s)][which].iloc[0]
                    cand[tk] = np.stack([store[(liab, tk, scoring, m, sd)] for sd in SEEDS])
                    bench[tk] = np.stack([store[(liab, tk, scoring, "vanilla", sd)] for sd in SEEDS])
                for r in om.paired_panel_seed_circular_block_bootstrap(cand, bench, block_length=BLOCK, n_bootstrap=N_BOOT,
                                                                       random_state=PANEL_SEED):
                    rows.append({"liability": liab, "selection": s, "version": label, **r})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "test_pooled_table.csv", index=False)
    write_a5_inputs(sel, store)
    save_json(run_manifest(experiment="study_audit_test", panel_seed=PANEL_SEED, block=BLOCK, n_boot=N_BOOT,
                           reproduction_max_abs_test_offset_diff=max(recon), wall_seconds=time.time() - t0), OUT / "manifest_test.json")
    write_test_summary(table, max(recon))
    print(f"done in {time.time() - t0:.0f}s; reported scoring reproduces the study's test outcomes to {max(recon):.1e}")


def write_a5_inputs(sel: pd.DataFrame, store: dict) -> None:
    """Mirror of the study's run folder with consistent test outcomes of the consistent selection (A5's input format)."""
    for liab in LIABILITIES:
        for tk in op.TICKERS:
            dst = LOCAL / "a5_inputs_consistent" / liab / f"{tk}_full_grid_800_epochs"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy(study_dir(liab, tk) / "fixed_episode_metadata.csv", dst / "fixed_episode_metadata.csv")
            arrays = {}
            for s in SELECTIONS:
                m = sel[(sel.liability == liab) & (sel.ticker == tk) & (sel.scoring == "consistent") & (sel.selection == s)].model.iloc[0]
                arrays[f"{s}__candidate__by_seed"] = np.stack([store[(liab, tk, "consistent", m, sd)] for sd in SEEDS])
                arrays[f"{s}__benchmark__by_seed"] = np.stack([store[(liab, tk, "consistent", "vanilla", sd)] for sd in SEEDS])
            np.savez_compressed(dst / "paired_test_liability_offsets.npz", **arrays)


def write_test_summary(table: pd.DataFrame, recon: float) -> None:
    lines = ["# Audit of the empirical study's scoring: test (pooled table, ProtoHedge minus Deep Hedging)", "",
             f"The reported scoring reproduces the study's test outcomes to {recon:.1e}. Pooled over ten underlyings with "
             "the study's own bootstrap (block 20, 2000 replicates, seed 20260828); positive = ProtoHedge better.", "",
             "| Liability | Selection | Version | Mean difference | CVaR5 difference |", "|---|---|---|---|---|"]
    for (liab, s, ver), g in table.groupby(["liability", "selection", "version"], sort=False):
        cell = lambda metric: (lambda r: f"{r.estimate:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}]")(g[g.metric == metric].iloc[0])
        lines.append(f"| {liab} | {s} | {ver} | {cell('liability_offset_mean_difference')} | "
                     f"{cell('liability_offset_cvar05_difference')} |")
    (OUT / "SUMMARY_test.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="the test part; run only after D3 is graded")
    test_part() if ap.parse_args().test else validation_part()
