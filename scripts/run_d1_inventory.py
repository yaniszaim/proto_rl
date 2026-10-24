#!/usr/bin/env python
"""D1 (M6): a second problem family -- inventory with Markov demand regimes, on ideal libraries.
Protocol: configs/d1_protocol.yaml.

Each regime's library is its regime-known base-stock policy (exact DP). Rules combine the two proposals through the
exact belief (demand is observed whatever the order, so SIW's information term is zero): averaging, MAP, SIW with
curvature stakes (the quadratic form used in the LQ worlds) and SIW with regret stakes (its general form), against the
Bayes DP over (position, belief) and the regime-known oracle, on a shared test tape.

Usage:  python scripts/run_d1_inventory.py [--smoke]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import yaml

from protorl.actors.inventory_rules import InventoryLibraryPolicy
from protorl.envs.inventory import InventorySwitching, inventory_rollout, make_inventory_tape
from protorl.references.inventory_dp import solve_inventory_bayes, solve_inventory_regime_known
from protorl.utils import results_root, run_manifest, save_json

POLICIES = ["bayes", "oracle", "regret", "stakes", "avg", "map"]


def paired(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) / mean(b) with a 95% bootstrap interval over episodes (episodes are independent)."""
    rng = np.random.default_rng(seed)
    d, base = a - b, b.mean()
    boots = np.array([d[idx].mean() for idx in rng.integers(0, len(d), (n_boot, len(d)))]) / base
    return float(d.mean() / base), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--protocol", default=str(ROOT / "configs" / "d1_protocol.yaml"))
    args = ap.parse_args()
    proto = yaml.safe_load(Path(args.protocol).read_text())
    out = results_root() / ("d1_smoke" if args.smoke else "d1")
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    ev = proto["evaluation"]
    n = 200 if args.smoke else ev["test_n"]
    base = InventorySwitching.from_dict({"name": "D1", **proto["base_world"]})
    t0, rows, costs = time.time(), [], {}
    for name, ch in proto["worlds"].items():
        env = base.replace(name=f"D1-{name}", **{k: (tuple(map(tuple, v)) if k == "T" else v) for k, v in ch.items()})
        sol, bay = solve_inventory_regime_known(env), solve_inventory_bayes(env)
        tape = make_inventory_tape(env, n, seed=ev["test_seed"])
        pol = {"bayes": bay.policy(), "regret": InventoryLibraryPolicy(sol, "regret"),
               "stakes": InventoryLibraryPolicy(sol, "stakes"), "avg": InventoryLibraryPolicy(sol, "avg"),
               "map": InventoryLibraryPolicy(sol, "map")}
        c = {k: inventory_rollout(env, tape, p) for k, p in pol.items()}
        c["oracle"] = inventory_rollout(env, tape, lambda t, y, b, z: sol.levels(t, y)[np.arange(len(y)), z], oracle=True)
        costs[name] = c
        for k, v in c.items():
            np.save(out / "episodes" / f"{name}__{k}.npy", v)
            rows.append({"world": name, "policy": k, "cost": v.mean(), "rec": (v.mean() - c["bayes"].mean()) / c["bayes"].mean()})
        k_ratio = InventoryLibraryPolicy(sol, "stakes").stakes(0)
        print(f"[{time.time() - t0:5.0f}s] {name}: " + "  ".join(f"{k} {(c[k].mean() / c['bayes'].mean() - 1):+.1%}" for k in POLICIES)
              + f"   (stakes k_low/k_high = {k_ratio[0] / k_ratio[1]:.2f})", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "summary.csv", index=False)
    checks = []
    if not args.smoke:
        crit = proto["criteria"]
        for name in proto["worlds"]:
            c = costs[name]
            for other in ("avg", "map"):
                e, lo, hi = paired(c["regret"], c[other])
                checks.append({"id": f"{name}_regret_beats_{other}", "pass": bool(hi < 0),
                               "detail": f"cost difference {e:+.2%} [{lo:+.2%}, {hi:+.2%}] of {other}'s cost"})
            rec = c["regret"].mean() / c["bayes"].mean() - 1
            checks.append({"id": f"{name}_regret_within_10_of_bayes", "pass": bool(rec <= crit["max_rec"]),
                           "detail": f"REC {rec:+.2%}"})
        e, lo, hi = paired(costs[crit["scope_world"]]["stakes"], costs[crit["scope_world"]]["avg"])
        checks.append({"id": f"{crit['scope_world']}_curvature_stakes_worse_than_avg", "pass": bool(lo > 0),
                       "detail": f"cost difference {e:+.2%} [{lo:+.2%}, {hi:+.2%}] of averaging's cost (scope prediction)"})
        for name in proto["worlds"]:                                           # exploratory
            if name != crit["scope_world"]:
                e, lo, hi = paired(costs[name]["stakes"], costs[name]["avg"])
                checks.append({"id": f"exploratory_{name}_curvature_stakes_vs_avg", "pass": None,
                               "detail": f"cost difference {e:+.2%} [{lo:+.2%}, {hi:+.2%}]"})
        checks = pd.DataFrame(checks)
        checks.to_csv(out / "predictions_check.csv", index=False)
    save_json(run_manifest(experiment="D1", smoke=args.smoke, protocol=proto, n=n, wall_seconds=time.time() - t0), out / "manifest.json")
    piv = res.pivot(index="world", columns="policy", values="rec")[POLICIES].reindex(list(proto["worlds"]))
    lines = ["# D1: inventory with demand regimes (ideal libraries), REC against the Bayes DP", ""]
    if not args.smoke:
        graded = checks[checks["pass"].notna()]
        main_ok = bool(graded[graded.id.str.contains("regret")]["pass"].all())
        scope_ok = bool(graded[graded.id.str.contains("curvature")]["pass"].all())
        lines += [f"**Pre-registered success (plan D1, SIW's regret form):** beats averaging and MAP and within 10% of Bayes "
                  f"in every world -> **{'MET' if main_ok else 'NOT MET'}**. **Scope prediction** (curvature stakes worse "
                  f"than averaging when shortages cost 9 times holding) -> **{'CONFIRMED' if scope_ok else 'NOT CONFIRMED'}**.", "",
                  "| Check | Pass | Detail |", "|---|---|---|"]
        lines += [f"| {c['id']} | {'' if c['pass'] is None else ('✓' if c['pass'] else '✗')} | {c['detail']} |"
                  for _, c in checks.iterrows()]
        lines += [""]
    lines += ["| World | " + " | ".join(POLICIES) + " |", "|---|" + "---|" * len(POLICIES)]
    lines += [f"| {w} | " + " | ".join(f"{v:+.2%}" for v in r) + " |" for w, r in piv.iterrows()]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
