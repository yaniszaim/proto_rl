#!/usr/bin/env python
"""X3b: does SIW's stakes term matter at MuJoCo scale? A stakes-asymmetry x identification-speed sweep on HalfCheetah
with X3's frozen libraries. Protocol: docs/decision_log.md (X3b pre-registration).

Moving against regime i's direction costs wrong_way[i] times more (CheetahSwitch.wrong_way). One regime gets the factor
lambda in LAMBDAS (both orientations, averaged), at two noise levels of the direction signal: X3's sigma = 1
(identified within a step at running speed) and sigma = 10 (about ten steps). The regime-known best policies do not
change (they move the right way), so X3's per-direction libraries are reused without retraining.

Agents: SIW with regret stakes k_i = 1 + wrong_way[i] (P10: the per-unit-speed regret of running the wrong way instead
of the right way, at equal speeds), SIW with equal stakes (X3's rule), MAP, cost-sensitive MAP (the gait with the
smaller belief-weighted regret), averaging, the stakes blend without information, and the oracle.
SIW's velocity model is refitted REFITS times per seed (new data and initialisation); for each refit kappa is chosen as
in X3 (smallest gap to the oracle on development episodes in the symmetric world, at each noise level), on DEV_N
episodes, and then held fixed across lambda.
Scored on a 100-episode test tape (X3's 20 episodes are too few: one episode's return varies by about +-1500 for the
library agents, and the dynamics are chaotic in the actions). SIW is averaged over refits within a seed; intervals are
t-intervals across seeds.

Usage:  python scripts/run_x3b_stakes_sweep.py [--workers 3] [--smoke]
        python scripts/run_x3b_stakes_sweep.py --dev-check     (seed 0, development tape, one refit)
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

from protorl.benchmarks.cheetah_switch import CheetahSwitch, cheetah_rollout, make_cheetah_tape
from protorl.utils import protocol_path, results_root, run_manifest, save_json

NOISE = [1.0, 10.0]
LAMBDAS = [1.0, 2.0, 4.0, 8.0]
REFITS = 3
TEST_TAPE = {"n": 100, "seed": 40101}
DEV_N = 30                        # development episodes per kappa (X3's development seed per library seed)


def worlds() -> list[tuple[float, float, tuple]]:
    """(sigma, lambda, wrong_way); lambda = 1 is symmetric, otherwise both orientations."""
    out = []
    for sigma in NOISE:
        out.append((sigma, 1.0, (1.0, 1.0)))
        for lam in LAMBDAS[1:]:
            out += [(sigma, lam, (1.0, lam)), (sigma, lam, (lam, 1.0))]
    return out


def regret_stakes(wrong_way) -> tuple:
    return (1.0 + wrong_way[0], 1.0 + wrong_way[1])


def cfg_of(proto: dict, sigma: float, w) -> CheetahSwitch:
    base = {k: v for k, v in proto["world"].items() if k not in ("sigma", "wrong_way")}
    return CheetahSwitch(**base, sigma=sigma, wrong_way=tuple(w))


def test_tape(proto: dict):
    tt = proto.get("x3b", {}).get("test_tape", TEST_TAPE)
    return make_cheetah_tape(cfg_of(proto, 1.0, (1, 1)), tt["n"], seed=tt["seed"])


def task(seed: int, refit: int, proto: dict, tape_kind: str) -> list[dict]:
    """refit = -1: the rules without a velocity model (MAP, cost-sensitive MAP, averaging, stakes blend, oracle);
    refit >= 0: fit the velocity model, choose kappa, then SIW with regret and with equal stakes in every world."""
    import torch
    from run_x3_cheetah import fit_velocity_model, load_libraries, siw_policy
    torch.set_num_threads(1)
    libs = load_libraries(seed, str(results_root() / "x3"))
    ev = proto["eval"]
    dev = make_cheetah_tape(cfg_of(proto, 1.0, (1, 1)), proto.get("x3b", {}).get("dev_n", DEV_N), seed=ev["dev_seed"] + seed)
    tape = dev if tape_kind == "dev" else test_tape(proto)

    def mus(o):
        with torch.no_grad():
            t = torch.as_tensor(o, dtype=torch.float32)
            return libs[0](t).numpy(), libs[1](t).numpy()

    def fixed_rules(k):
        k = np.asarray(k, dtype=float)

        def map_stakes(o, b):
            bk = b * k
            return np.where((bk[:, 0] >= bk[:, 1])[:, None], *mus(o))

        def stakes(o, b):
            bk = b * k
            c = (bk[:, 0] / bk.sum(1))[:, None]
            m0, m1 = mus(o)
            return c * m0 + (1 - c) * m1
        return {"map": lambda o, b: np.where((b[:, 0] >= 0.5)[:, None], *mus(o)), "map_stakes": map_stakes,
                "avg": lambda o, b: b[:, :1] * mus(o)[0] + b[:, 1:] * mus(o)[1], "stakes": stakes}

    oracle_pol = lambda o, b, z: np.where((z == 0)[:, None], *mus(o))
    rows = []
    if refit < 0:
        for sigma, lam, w in worlds():
            cfg = cfg_of(proto, sigma, w)
            meta = {"seed": seed, "sigma": sigma, "lambda": lam, "costly": None if lam == 1 else int(np.argmax(w)),
                    "refit": -1}
            for name, p in fixed_rules(regret_stakes(w)).items():
                rows.append({**meta, "agent": name, "return": float(cheetah_rollout(cfg, tape, p).mean())})
            rows.append({**meta, "agent": "oracle",
                         "return": float(cheetah_rollout(cfg, tape, oracle_pol, oracle=True).mean())})
        return rows
    torch.manual_seed(1000 * seed + refit)
    vmodel, r2 = fit_velocity_model(cfg_of(proto, 1.0, (1, 1)), libs, seed + 100 * refit, proto)
    for sigma in NOISE:
        sym = cfg_of(proto, sigma, (1, 1))
        o_dev = cheetah_rollout(sym, dev, oracle_pol, oracle=True).mean()
        gaps = [(o_dev - cheetah_rollout(sym, dev, siw_policy(libs, vmodel, sym, kap)).mean()) / abs(o_dev)
                for kap in proto["kappa_grid"]]
        kappa = float(proto["kappa_grid"][int(np.argmin(gaps))])           # ties -> the smaller kappa (first)
        for s2, lam, w in worlds():
            if s2 != sigma:
                continue
            cfg = cfg_of(proto, sigma, w)
            meta = {"seed": seed, "sigma": sigma, "lambda": lam, "costly": None if lam == 1 else int(np.argmax(w)),
                    "refit": refit, "kappa": kappa, "velocity_r2": r2}
            for name, k in (("siw", regret_stakes(w)), ("siw_equal_stakes", (1.0, 1.0))):
                if lam == 1 and name == "siw_equal_stakes":
                    continue                                              # identical to siw at lambda = 1
                ret = cheetah_rollout(cfg, tape, siw_policy(libs, vmodel, cfg, kappa, k=k)).mean()
                rows.append({**meta, "agent": name, "return": float(ret)})
            if lam == 1:
                rows.append({**meta, "agent": "siw_equal_stakes", "return": rows[-1]["return"]})
    return rows


def ci(x):
    x = np.asarray(x, dtype=float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


def per_seed(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean return per (sigma, lambda, seed, agent): SIW averaged over refits, then over the two orientations."""
    g = runs.groupby(["sigma", "lambda", "costly", "seed", "agent"], dropna=False)["return"].mean().reset_index()
    return g.groupby(["sigma", "lambda", "seed", "agent"])["return"].mean().unstack("agent")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dev-check", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    proto = yaml.safe_load(protocol_path("x3_protocol.yaml").read_text())
    refits = REFITS
    if args.smoke:
        proto["x3b"] = {"dev_n": 2, "test_tape": {"n": 3, "seed": TEST_TAPE["seed"]}}
        proto["world"]["horizon"] = 60
        proto["velocity_model"].update(episodes=2, iterations=50)
        proto["kappa_grid"] = proto["kappa_grid"][:2]
        proto["seeds"] = proto["seeds"][:2]
        refits = 2
    t0 = time.time()
    if args.dev_check:
        runs = pd.DataFrame(task(0, -1, proto, "dev") + task(0, 0, proto, "dev"))
        piv = per_seed(runs)
        print(piv.round(0).to_string())
        print(runs[runs.refit >= 0].groupby("sigma").kappa.first().to_string())
        print(f"done in {time.time() - t0:.0f}s")
        return
    out = results_root() / ("x3b_smoke" if args.smoke else "x3b")
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        (out / "done").mkdir(exist_ok=True)
        cached = {(s, r): out / "done" / f"s{s}_r{r}.json" for s in proto["seeds"] for r in range(-1, refits)}
        futs = {}
        for (s, r), path in cached.items():
            if not path.exists():
                futs[pool.submit(task, s, r, proto, "test")] = (s, r)
        for f in as_completed(futs):                       # resumable: each finished (seed, refit) task is kept
            cached[futs[f]].write_text(json.dumps(f.result()))
        rows = [r for path in cached.values() for r in json.loads(path.read_text())]
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    piv = per_seed(runs)

    tab = []
    for (sigma, lam), g in piv.groupby(level=["sigma", "lambda"]):
        r = {"sigma": sigma, "lambda": lam, **{a: g[a].mean() for a in g.columns}}
        for a in ("map", "map_stakes", "avg", "stakes", "siw_equal_stakes"):
            r[f"siw_minus_{a}"] = ci(g["siw"] - g[a])
        tab.append(r)
    tab = pd.DataFrame(tab).set_index(["sigma", "lambda"])
    fmt = lambda t: f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]"
    hi = tab.loc[10.0]
    checks = pd.DataFrame([
        {"id": "slow_siw_beats_map_at_lambda_8", "pass": bool(hi.loc[8.0, "siw_minus_map"][1] > 0),
         "detail": f"sigma 10, lambda 8: SIW minus MAP {fmt(hi.loc[8.0, 'siw_minus_map'])}"},
        {"id": "slow_advantage_over_map_grows_with_lambda",
         "pass": bool(hi.loc[8.0, "siw_minus_map"][0] > hi.loc[1.0, "siw_minus_map"][0]),
         "detail": "sigma 10: " + " -> ".join(f"{lam:g}: {hi.loc[lam, 'siw_minus_map'][0]:+.0f}" for lam in LAMBDAS)},
        {"id": "slow_stakes_term_is_the_cause", "pass": bool(hi.loc[8.0, "siw_minus_siw_equal_stakes"][1] > 0),
         "detail": f"sigma 10, lambda 8: SIW minus SIW with equal stakes {fmt(hi.loc[8.0, 'siw_minus_siw_equal_stakes'])}"},
        {"id": "slow_siw_beats_avg_at_lambda_8", "pass": bool(hi.loc[8.0, "siw_minus_avg"][1] > 0),
         "detail": f"sigma 10, lambda 8: SIW minus averaging {fmt(hi.loc[8.0, 'siw_minus_avg'])}"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)

    spread = runs[(runs.agent == "siw") & (runs["lambda"] == 1.0)].groupby(["sigma", "seed"])["return"]
    kap = runs[runs.refit >= 0].groupby(["sigma", "seed", "refit"]).kappa.first().unstack("refit")
    save_json(run_manifest(experiment="X3b", smoke=args.smoke, noise=NOISE, lambdas=LAMBDAS, refits=refits,
                           test_tape=proto.get("x3b", {}).get("test_tape", TEST_TAPE),
                           dev_n=proto.get("x3b", {}).get("dev_n", DEV_N), wall_seconds=time.time() - t0),
              out / "manifest.json")
    lines = ["# X3b: stakes asymmetry x identification speed on HalfCheetah (X3's libraries, frozen)", "",
             f"**Pre-registered (sigma 10):** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", f"Mean return per 1000-step episode over {len(proto['seeds'])} seeds (SIW averaged over {refits} velocity-model refits, "
              "lambda > 1 averaged over which direction is costly) and differences with 95% t-intervals; "
              "positive = SIW better.", "",
              "| sigma | lambda | Oracle | SIW | MAP | Cost-sensitive MAP | Averaging | SIW minus MAP | "
              "SIW minus cost-sensitive MAP | SIW minus averaging | SIW minus stakes blend | SIW minus SIW (equal stakes) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (sigma, lam), r in tab.iterrows():
        lines.append(f"| {sigma:g} | {lam:g} | {r.oracle:.0f} | {r.siw:.0f} | {r['map']:.0f} | {r.map_stakes:.0f} | "
                     f"{r.avg:.0f} | {fmt(r.siw_minus_map)} | {fmt(r.siw_minus_map_stakes)} | {fmt(r.siw_minus_avg)} | "
                     f"{fmt(r.siw_minus_stakes)} | {fmt(r.siw_minus_siw_equal_stakes)} |")
    lines += ["", "SIW's spread over velocity-model refits in the symmetric worlds, per seed (min, mean, max): " +
              "; ".join(f"sigma {sg:g} seed {sd}: {v.min():.0f}, {v.mean():.0f}, {v.max():.0f}" for (sg, sd), v in spread),
              "", "Kappa chosen per refit (rows: sigma, seed):", "", "```", kap.to_string(), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
