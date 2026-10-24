#!/usr/bin/env python
"""D3: regime-aware ProtoHedge on the real option panel (European calls, ten underlyings, the study's protocol).
Protocol: configs/d3_protocol.yaml and docs/decision_log.md (D3 pre-registration).

Every learned arm goes through the same code and the empirical ProtoHedge study's training protocol: CVaR objective
with risk aversion 1 (CVaR50), Adam with learning rate 1e-3, full batch, 800 epochs, gradient clipping at 1, action and
position penalties 0.001 and 0.002, and the checkpoint chosen by the study's penalised validation loss. One fixed
configuration, no tuning: cases are k-means medoids of the states visited by the analytic delta hedge on training
episodes (the study's 'spot_delta' source), 10 per library, with the study's weighted similarity.
  regime_stakes   one library per volatility regime (cases pooled by the most likely regime, shared scaling);
                  stakes weights c_i proportional to b_i sigma_i^2 from the HMM (SIW reduces to this, Proposition P4)
  regime_avg      the same libraries' architecture with averaging, c = b
  proto_single    single-library ProtoHedge (the study's configuration spot_delta, k = 10, weighted)
  proto_belief    single library with the belief as an extra case coordinate (ProtoSAC-style)
  dh_none         the study's Deep Hedging network
  dh_belief       the same network with the belief as an input
Analytic arms: the delta hedge (the study's spot_delta baseline) and no hedge. Seeds: the study's (1234, 2345, 3456).

Data policy: inputs are licensed (WRDS). Per-episode outputs and trained models are written outside the repository
(~/deephedging/.deephedging_real_runs/protorl_d3); the repository receives aggregates only.

Usage:  python scripts/run_d3_option_panel.py [--workers 5] [--arms ...] [--tickers ...] [--seeds ...] [--smoke]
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

import numpy as np
import pandas as pd
import yaml

from protorl.finance import option_panel as op
from protorl.utils import run_manifest, save_json

ARMS = ["regime_stakes", "regime_avg", "proto_single", "proto_belief", "dh_none", "dh_belief"]
ANALYTIC = ["delta", "unhedged"]
MARKET = ["delta", "price", "time_left"]            # the study's features: holdings (2), prices (2), time left
LIABILITY = "european_call"


def cvar(x: np.ndarray, a: float = 0.05) -> float:
    k = max(1, int(np.ceil(a * len(x))))
    return float(np.partition(x, k - 1)[:k].mean())


def task(arm: str, ticker: str, seed: int, proto: dict, epochs: int, run_dir: str) -> dict:
    import torch
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances_argmin_min
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    from protorl.finance import deephedging_module, deephedging_modules
    from protorl.finance.regime_agents import RegimeProtoHedgeAgent

    torch.set_num_threads(1)
    agents_m, gym_m, obj_m, trainer_m, base_m = deephedging_modules()
    sweep, pe = deephedging_module("real_data_sweep_torch"), deephedging_module("prototype_extraction_torch")
    tr, K = proto["training"], int(proto["cases_per_library"])
    hmm, p_day = op.regime_model(ticker)
    P = op.episode_beliefs(ticker, p_day)
    sp = op.splits(ticker)
    worlds = {s: op.make_world(ticker, sp[s], LIABILITY, belief=P) for s in sp}
    torch.manual_seed(seed)                                               # as the study's builder
    data = {s: base_m.torchCast(w.torch_data) for s, w in worlds.items()}

    # states visited by the analytic delta hedge on training episodes, in (episode, step) order
    _, dres, _ = sweep.evaluate_spot_delta(op.episode_path(ticker), sp["train"], {**op.WORLD_KWARGS, "liability_type": LIABILITY})
    x, _ = pe.extract_agent_feature_matrix(worlds["train"], result=dres, feature_names=MARKET)
    b = P[sp["train"]].reshape(-1).astype(np.float32)

    def medoids(xs: np.ndarray, k: int) -> np.ndarray:                    # the study's KMeans + closest real state
        with threadpool_limits(limits=1):
            km = KMeans(n_clusters=k, random_state=int(seed), n_init="auto")
            lab = km.fit_predict(xs)
            out = []
            for c in range(k):
                pts = xs[lab == c]
                if len(pts):
                    out.append(pts[pairwise_distances_argmin_min(km.cluster_centers_[c:c + 1], pts)[0][0]])
        return np.stack(out).astype(np.float32)

    low, high = data["train"]["market"]["lbnd_a"][0, 0, :].cpu(), data["train"]["market"]["ubnd_a"][0, 0, :].cpu()

    def library(prototypes: np.ndarray, scaler) -> torch.nn.Module:
        w = np.ones(prototypes.shape[1], np.float32)
        w[4] = 5.0                                                        # time left (after holdings and prices): the study's weight
        return agents_m.ProtoHedgeAgent(input_dim=prototypes.shape[1], num_prototypes=len(prototypes), output_dim=2,
                                        prototype_init=torch.tensor(prototypes),
                                        feature_mean=torch.tensor(scaler.mean_, dtype=torch.float32),
                                        feature_std=torch.tensor(scaler.scale_, dtype=torch.float32),
                                        action_low=low, action_high=high, distance_feature_weights_init=w,
                                        learn_distance_feature_weights=False, softclip_mode="legacy_approx")

    payload = {}
    if arm.startswith("regime_"):
        scaler = StandardScaler().fit(x)
        xs = scaler.transform(x)
        cases = [medoids(xs[b <= 0.5], K), medoids(xs[b > 0.5], K)]
        agent = RegimeProtoHedgeAgent([library(c, scaler) for c in cases], arm.split("_", 1)[1], hmm.var)
        feats, payload = MARKET + ["belief"], {"cases_calm": cases[0], "cases_volatile": cases[1], "scaler": scaler}
    elif arm == "proto_single":
        pl = pe.build_payload_from_feature_matrix(x, K, random_state=seed)          # exactly the study's extraction
        agent, feats, payload = library(pl["prototypes"], pl["scaler"]), MARKET, pl
    elif arm == "proto_belief":
        pl = pe.build_payload_from_feature_matrix(np.c_[x, b], K, random_state=seed)
        agent, feats, payload = library(pl["prototypes"], pl["scaler"]), MARKET + ["belief"], pl
    else:
        feats = MARKET + (["belief"] if arm == "dh_belief" else [])
        agent = agents_m.VanillaHedgeAgent(input_dim=len(feats) + 2, output_dim=2, hidden_width=20, hidden_depth=3,
                                           activation="softplus")
    gym = gym_m.DeepHedgingGymTorch(agent=agent, objective=obj_m.HedgingObjective("cvar", 1.0), feature_names=feats,
                                    action_penalty_weight=tr["action_penalty_weight"],
                                    delta_penalty_weight=tr["delta_penalty_weight"], device="cpu")
    trainer = trainer_m.TrainerTorch(gym, lr=tr["lr"], clipvalue=tr["clipvalue"], global_clipnorm=tr["global_clipnorm"],
                                     lr_decay_factor=None, lr_decay_patience=None, lr_min=None, scheduler_monitor="val",
                                     device="cpu")
    t0 = time.time()
    hist = trainer.train(train_data=data["train"], val_data=data["val"], train_weights=np.asarray(worlds["train"].sample_weights),
                         val_weights=np.asarray(worlds["val"].sample_weights), n_epochs=epochs, epoch_refresh=epochs,
                         batch_size=None, selection_metric="val_loss",
                         selection_alpha_action_abs=tr["selection_alpha_action_abs"],
                         selection_alpha_delta_abs=tr["selection_alpha_delta_abs"],
                         selection_alpha_bound_occupancy=tr["selection_alpha_bound_occupancy"],
                         selection_alpha_path_bound_touch=0.0)
    secs = time.time() - t0
    rd = Path(run_dir) / ticker
    (rd / "episodes").mkdir(parents=True, exist_ok=True)
    (rd / "models").mkdir(parents=True, exist_ok=True)
    row = {"arm": arm, "ticker": ticker, "seed": seed, "train_secs": secs, "best_epoch": int(hist.get("best_epoch", -1)),
           "n_params": int(sum(p.numel() for p in agent.parameters()))}
    gym.eval()
    for s in ("train", "val", "test"):
        with torch.no_grad():
            res = gym.forward(data[s], training=False, return_paths=True)
            c = agent.decision_weights(data[s]["features"]["per_step"]["belief"].float())[..., 1] \
                if arm.startswith("regime_") else None
        lo = res["liability_offset"].detach().cpu().numpy().astype(float)
        pos = res["deltas"].detach().cpu().numpy().astype(float)                  # positions held after trading at t
        np.save(rd / "episodes" / f"{arm}_s{seed}_{s}.npy", lo)
        if s == "train":
            continue
        listed = np.asarray(worlds[s].data.features.per_step["call_delta"], float)
        vol = P[sp[s]] > 0.5
        row.update({f"{s}_mean": lo.mean(), f"{s}_cvar50": cvar(lo, 0.5), f"{s}_cvar05": cvar(lo),
                    f"{s}_spot_ratio_calm": float(pos[..., 0][~vol].mean() / listed[~vol].mean()),
                    f"{s}_spot_ratio_volatile": float(pos[..., 0][vol].mean() / listed[vol].mean()) if vol.any() else np.nan,
                    f"{s}_option_abs": float(np.abs(pos[..., 1]).mean()),
                    f"{s}_at_bound": float((np.abs(pos) >= 0.999).any(-1).mean())})
        if c is not None:
            row[f"{s}_weight_volatile"] = float(c.mean())
    torch.save({"state_dict": gym.state_dict(), "features": feats, "payload": payload}, rd / "models" / f"{arm}_s{seed}.pt")
    return row


def analytic(ticker: str, run_dir: str) -> list[dict]:
    """Delta hedge and no hedge on validation and test (per-episode offsets saved locally)."""
    from protorl.finance import deephedging_module
    sweep = deephedging_module("real_data_sweep_torch")
    sp, rd, rows = op.splits(ticker), Path(run_dir) / ticker / "episodes", []
    rd.mkdir(parents=True, exist_ok=True)
    kw = {**op.WORLD_KWARGS, "liability_type": LIABILITY}
    for s in ("train", "val", "test"):
        for name, fn in (("delta", sweep.evaluate_spot_delta), ("unhedged", sweep.evaluate_unhedged)):
            lo = np.asarray(fn(op.episode_path(ticker), sp[s], kw)[1]["liability_offset"], float)
            np.save(rd / f"{name}_s0_{s}.npy", lo)
            if s != "train":
                rows.append({"arm": name, "ticker": ticker, "seed": 0, "split": s, "mean": lo.mean(), "cvar50": cvar(lo, 0.5),
                             "cvar05": cvar(lo)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--tickers", nargs="+", default=op.TICKERS)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="5 epochs, one ticker and seed, separate output folders")
    ap.add_argument("--grade-only", action="store_true")
    ap.add_argument("--tag", default="d3", help="output folder name (results/<tag>, protorl_<tag>)")
    args = ap.parse_args()
    proto = yaml.safe_load((ROOT / "configs" / "d3_protocol.yaml").read_text())
    seeds = args.seeds or proto["seeds"]
    epochs = args.epochs or proto["training"]["epochs"]
    tag = args.tag
    if args.smoke:
        seeds, epochs, tag = seeds[:1], args.epochs or 5, "d3_smoke"
        args.tickers = args.tickers[:1] if args.tickers != op.TICKERS else ["SPY"]
    out = ROOT / "results" / tag
    run_dir = op.LOCAL_RUNS / f"protorl_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if not args.grade_only:
        # resume: keep finished runs (row recorded and model saved), rerun the rest
        prev = pd.read_csv(out / "runs.csv").to_dict("records") if (out / "runs.csv").exists() and not args.smoke else []
        done = {(r["arm"], r["ticker"], int(r["seed"])) for r in prev
                if (run_dir / r["ticker"] / "models" / f"{r['arm']}_s{int(r['seed'])}.pt").exists()}
        rows = [r for r in prev if (r["arm"], r["ticker"], int(r["seed"])) in done]
        jobs = [(a, tk, s) for a in args.arms for tk in args.tickers for s in seeds if (a, tk, s) not in done]
        # proto_single first, so the reproduction gate can be checked early; then the slowest (regime) arms
        jobs.sort(key=lambda j: (j[0] != "proto_single", not j[0].startswith("regime_"), j[0], j[2], j[1]))
        print(f"{len(done)} runs already finished; {len(jobs)} to run", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            an = [pool.submit(analytic, tk, str(run_dir)) for tk in args.tickers]
            futs = [pool.submit(task, a, tk, s, proto, epochs, str(run_dir)) for a, tk, s in jobs]
            for f in as_completed(futs):
                r = f.result()
                rows.append(r)
                print(f"[{time.time() - t0:6.0f}s] {r['arm']:14s} {r['ticker']:5s} seed {r['seed']}: val CVaR5 {r['val_cvar05']:+.4f}"
                      f"  epoch {r['best_epoch']}  ({r['train_secs']:.0f}s)", flush=True)      # test results wait for grading
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
            pd.DataFrame([r for f in an for r in f.result()]).to_csv(out / "analytic.csv", index=False)
    runs = pd.read_csv(out / "runs.csv")
    save_json(run_manifest(experiment="D3", tag=tag, arms=args.arms, tickers=args.tickers, seeds=seeds, epochs=epochs,
                           protocol=proto, run_dir=str(run_dir.name), wall_seconds=time.time() - t0), out / "manifest.json")
    if not args.smoke:
        grade(out, run_dir, runs, proto)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


# ------------------------------------------------------------------------------------------------ grading

def study_offsets(ticker: str, model: str, seeds, split: str) -> np.ndarray:
    """Per-episode offsets of the study's saved models (European calls), scored in their training world."""
    import torch
    from protorl.finance import deephedging_module
    ra, base_m = deephedging_module("real_data_analysis_torch"), deephedging_module("base_torch")
    w = op.make_world(ticker, op.splits(ticker)[split], LIABILITY)
    out = []
    for s in seeds:
        g = ra.load_model_artifact(op.STUDY_DIR / LIABILITY / f"{ticker}_full_grid_800_epochs" / "model_artifacts" / f"seed_{s}"
                                   / "risk_cvar" / model)["gym"]
        g.eval()
        with torch.no_grad():
            out.append(g.forward(base_m.torchCast(w.torch_data), training=False, return_paths=True)["liability_offset"].numpy())
    return np.stack(out).astype(float)


def load_offsets(run_dir: Path, arm: str, ticker: str, seeds, split: str) -> np.ndarray:
    seeds = [0] if arm in ANALYTIC else seeds
    return np.stack([np.load(run_dir / ticker / "episodes" / f"{arm}_s{s}_{split}.npy") for s in seeds])


def pooled_change(run_dir: Path, cand: str, base: str, tickers, seeds, split="test", a=0.05, n_boot=2000, block=20,
                  seed=20261024, mask=None) -> dict:
    """Mean over underlyings of the relative CVaR change (cand - base) / |base|, with the CVaR averaged over seeds
    (the study's seed-averaged convention). 95% paired circular block bootstrap over episodes in time order, block
    starts shared across underlyings (as in A5). `mask(ticker)` restricts to a subset of episodes (e.g. by regime)."""
    rng = np.random.default_rng(seed)
    data = {}
    for tk in tickers:
        A, B = load_offsets(run_dir, cand, tk, seeds, split), load_offsets(run_dir, base, tk, seeds, split)
        if mask is not None:
            m = mask(tk)
            A, B = A[:, m], B[:, m]
        data[tk] = (A, B)
    stat = lambda A, B: (np.mean([cvar(x, a) for x in A]) - np.mean([cvar(x, a) for x in B])) / abs(np.mean([cvar(x, a) for x in B]))
    est = {tk: stat(*data[tk]) for tk in tickers}
    nmax = max(d[0].shape[1] for d in data.values())
    U = rng.random((n_boot, int(np.ceil(nmax / block))))
    boots = np.zeros(n_boot)
    for tk, (A, B) in data.items():
        n = A.shape[1]
        nb = int(np.ceil(n / block))
        for k in range(n_boot):
            idx = ((np.floor(U[k, :nb] * n).astype(int)[:, None] + np.arange(block)[None]).ravel() % n)[:n]
            boots[k] += stat(A[:, idx], B[:, idx]) / len(tickers)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"candidate": cand, "baseline": base, "split": split, "alpha": a, "estimate": float(np.mean(list(est.values()))),
            "lo": float(lo), "hi": float(hi), "improved": int(sum(v > 0 for v in est.values())), "n": len(tickers),
            "by_ticker": json.dumps({k: round(float(v), 4) for k, v in est.items()})}


def grade(out: Path, run_dir: Path, runs: pd.DataFrame, proto: dict) -> None:
    tickers, seeds = sorted(runs.ticker.unique()), sorted(int(s) for s in runs.seed.unique())
    crit = proto["criteria"]
    rows = []
    # gate: the re-implementation reproduces the study's single-library ProtoHedge on validation, with the study's saved
    # models scored in their training world (the study's own scores used a smaller time-left scale; amendment 2026-10-24)
    study = []
    for tk in tickers:
        ref = np.mean([cvar(x) for x in study_offsets(tk, "proto_source_spot_delta_k_10_weighted_1_learnw_0", seeds, "val")])
        mine = runs[(runs.arm == "proto_single") & (runs.ticker == tk)].val_cvar05.mean()
        study.append((mine - ref) / abs(ref))
    g = float(np.mean(study))
    gate = abs(g) <= crit["gate_reproduction_tolerance"]
    rows.append({"id": "gate_reproduces_study_proto", "pass": gate,
                 "detail": f"validation CVaR5 of proto_single vs the study's saved models: mean relative difference {g:+.1%} "
                           f"(allowed within {crit['gate_reproduction_tolerance']:.0%}); by underlying "
                           + ", ".join(f"{tk} {d:+.1%}" for tk, d in zip(tickers, study))})
    comps = []
    for cand, base in [("regime_stakes", "proto_single"), ("regime_stakes", "dh_none"), ("regime_stakes", "dh_belief"),
                       ("regime_stakes", "regime_avg"), ("regime_stakes", "proto_belief"), ("dh_belief", "dh_none"),
                       ("proto_belief", "proto_single"), ("proto_single", "dh_none"), ("regime_stakes", "delta"),
                       ("proto_single", "delta")]:
        for a in (0.05, 0.5):
            comps.append(pooled_change(run_dir, cand, base, tickers, seeds, a=a))
    belief = {tk: op.episode_beliefs(tk, op.regime_model(tk)[1])[op.splits(tk)["test"], 0] > 0.5 for tk in tickers}
    for name, m in (("volatile_start", lambda tk: belief[tk]), ("calm_start", lambda tk: ~belief[tk])):
        r = pooled_change(run_dir, "regime_stakes", "proto_single", tickers, seeds, mask=m)
        r["candidate"] = f"regime_stakes [{name}]"
        comps.append(r)
    comps = pd.DataFrame(comps)
    comps.to_csv(out / "comparisons.csv", index=False)
    get = lambda c, b, a=0.05: comps[(comps.candidate == c) & (comps.baseline == b) & (comps.alpha == a)].iloc[0]
    h1 = get("regime_stakes", "proto_single")
    rows.append({"id": "H1_noninferior_to_proto_single", "pass": bool(h1.lo > -crit["noninferiority_margin"]),
                 "detail": f"test CVaR5 change {h1.estimate:+.1%} [{h1.lo:+.1%}, {h1.hi:+.1%}] "
                           f"(non-inferior if the lower bound exceeds -{crit['noninferiority_margin']:.0%})"})
    for b in ("dh_none", "dh_belief"):
        r = get("regime_stakes", b)
        rows.append({"id": f"H2_at_least_as_good_as_{b}", "pass": bool(r.estimate >= 0),
                     "detail": f"test CVaR5 change {r.estimate:+.1%} [{r.lo:+.1%}, {r.hi:+.1%}] (pass if the estimate is >= 0)"})
    checks = pd.DataFrame(rows)
    checks.to_csv(out / "predictions_check.csv", index=False)
    summ = runs.groupby("arm").mean(numeric_only=True).reindex([a for a in ARMS if a in set(runs.arm)])
    summ.to_csv(out / "summary_by_arm.csv")
    an = pd.read_csv(out / "analytic.csv")
    ok = gate and bool(checks[checks.id.str.startswith("H")]["pass"].all())
    verdict = ("MET" if ok else "NOT MET") if gate else "NOT GRADED (the reproduction gate failed)"
    f = lambda v: f"{v:+.1%}"
    lines = ["# D3: regime-aware ProtoHedge on the real option panel (European calls, 10 underlyings, test 2022-2024)", "",
             f"**Gate (reproduces the study's single-library ProtoHedge):** {'PASS' if gate else 'FAIL'}. "
             f"**Pre-registered success:** non-inferior to single-library ProtoHedge and at least as good as Deep Hedging "
             f"(with and without the belief) in test CVaR5 -> **{verdict}**.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "Pooled relative change, candidate over baseline (mean over underlyings; CVaR averaged over seeds; 95% "
              "paired circular block bootstrap, block 20). Higher = less risk.", "",
              "| Candidate | Baseline | Test CVaR5 | Test CVaR50 | Underlyings improved (CVaR5) |", "|---|---|---|---|---|"]
    for (c, b), g2 in comps.groupby(["candidate", "baseline"], sort=False):
        r5 = g2[g2.alpha == 0.05].iloc[0]
        r50 = g2[g2.alpha == 0.5]
        s50 = f"{f(r50.iloc[0].estimate)} [{f(r50.iloc[0].lo)}, {f(r50.iloc[0].hi)}]" if len(r50) else ""
        lines.append(f"| {c} | {b} | {f(r5.estimate)} [{f(r5.lo)}, {f(r5.hi)}] | {s50} | {r5.improved}/{r5.n} |")
    lines += ["", "Means over underlyings and seeds (liability offset in units of the initial spot; spot ratio = mean spot "
              "position / mean listed-call delta).", "",
              "| Arm | Val CVaR5 | Test mean | Test CVaR50 | Test CVaR5 | Spot ratio calm / volatile (test) | |option| | At bound |",
              "|---|---|---|---|---|---|---|---|"]
    for a, r in summ.iterrows():
        lines.append(f"| {a} | {r.val_cvar05:+.4f} | {r.test_mean:+.4f} | {r.test_cvar50:+.4f} | {r.test_cvar05:+.4f} | "
                     f"{r.test_spot_ratio_calm:.2f} / {r.test_spot_ratio_volatile:.2f} | {r.test_option_abs:.3f} | {r.test_at_bound:.2f} |")
    for a in ANALYTIC:
        t = an[(an.arm == a) & (an.split == "test")].mean(numeric_only=True)
        v = an[(an.arm == a) & (an.split == "val")].mean(numeric_only=True)
        lines.append(f"| {a} (analytic) | {v.cvar05:+.4f} | {t['mean']:+.4f} | {t.cvar50:+.4f} | {t.cvar05:+.4f} | | | |")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
