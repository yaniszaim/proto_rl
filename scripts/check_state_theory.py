#!/usr/bin/env python
"""Numerical checks of P7-P9 (why a hidden regime is not just another state coordinate); writes
docs/theory/numbers_state.tex for the theory note.

  P8  uncertain beliefs are rare: the fraction of steps with P(regime 0) in (delta, 1 - delta), measured under SIW
      with ideal libraries in the eight benchmark worlds, against eps * 2 log((1 - delta) / delta) / m, with m the
      measured drift of the log-odds toward the true regime (nats per step) while the belief is in that band
  P9  a case-based policy over the augmented state (x, belief) whose cases sit at the certain beliefs is a
      belief-continuous blend of two vertex policies: in the mirror world AO-E it never acts (its cost equals no
      control on every episode), in AO-U it is slow; per-regime libraries with SIW escape. The same kernel policy
      given cases at uncertain beliefs labelled with Bayes actions escapes too: the trap is a coverage problem

Usage:  python scripts/check_state_theory.py [--workers 2]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape, rollout
from protorl.utils import run_manifest, save_json
from run_b1_learned_libraries import kappa_crit

N, SEED, NU, DELTA = 2000, 10_001, 12.0, 0.1
BENCH = ["AO-E", "AO-U", "XO-E", "XO-U", "XS-E", "XS-U", "AS-E", "AS-U"]
BASE = dict(nx=201, n_belief=51, na=41, ne=12)


class KernelPolicy:
    """Case-based policy over the augmented state: a = sum_k w_k(x, p) a_k with Gaussian similarity in (x, p),
    p = P(regime 0). The time-varying ideal actions are looked up at the current step."""

    def __init__(self, xs: np.ndarray, ps: np.ndarray, action_fn, hx: float = 0.25, hp: float = 0.15):
        self.xs, self.ps, self.action_fn, self.hx, self.hp = xs, ps, action_fn, hx, hp

    def __call__(self, t, x, b):
        a_k = self.action_fn(t)                                                     # (K,)
        d = ((x[:, None] - self.xs[None]) / self.hx) ** 2 + ((b[:, :1] - self.ps[None]) / self.hp) ** 2
        w = np.exp(-0.5 * (d - d.min(1, keepdims=True)))
        return (w * a_k[None]).sum(1) / w.sum(1)


def belief_record(env: SwitchingLQ, policy, filt) -> tuple[np.ndarray, np.ndarray]:
    """Beliefs P(regime 0) before each step, and each step's log-likelihood ratio signed toward the true regime."""
    tape = make_tape(env, N, seed=SEED)
    x, b = tape.x0.copy(), filt.initial(N)
    P, G = np.empty((env.horizon, N)), np.empty((env.horizon, N))
    for t in range(env.horizon):
        a = env.clip(np.asarray(policy(t, x, b), float))
        xn, _ = env.step(x, a, tape.z[t], tape.eps[t])
        ll = env.log_likelihoods(x, a, xn)
        q = b * np.exp(ll - ll.max(1, keepdims=True))
        q /= q.sum(1, keepdims=True)
        P[t] = b[:, 0]
        G[t] = (ll[:, 0] - ll[:, 1]) * np.where(tape.z[t] == 0, 1.0, -1.0)
        b, x = q @ env.T_arr, xn
    return P, G


def task_p8(world: str, env_dict: dict) -> dict:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    env = SwitchingLQ.from_dict(env_dict)
    pol = FrozenLibraryPolicy(solve_regime_known(env), "siw", kappa=NU * kappa_crit(env))
    P, G = belief_record(env, pol, ExactFilter(env))
    band = (P > DELTA) & (P < 1 - DELTA)
    eps = float(1 - np.diag(env.T_arr).mean())
    drift = float(G[band].mean()) if band.any() else float("nan")      # log-odds drift toward the truth, nats/step
    pred = eps * 2 * np.log((1 - DELTA) / DELTA) / drift if drift > 0 else float("nan")
    return {"world": world, "eps": eps, "frac_uncertain": float(band.mean()), "drift_in_band": drift, "predicted": pred}


def task_p9(world: str, env_dict: dict) -> list[dict]:
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_belief_dp, solve_regime_known
    env = SwitchingLQ.from_dict(env_dict)
    sol, tape = solve_regime_known(env), make_tape(env, N, seed=SEED)
    xs = np.linspace(-3, 3, 25)
    vx = np.tile(xs, 2)
    vp = np.r_[np.ones(25), np.zeros(25)]                                   # cases at the certain beliefs
    vertex_actions = lambda t: np.r_[sol.bank_actions(t, xs)[:, 0], sol.bank_actions(t, xs)[:, 1]]
    dp = solve_belief_dp(env, xmax=5.0, **BASE)
    grid_p = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    gx, gp = np.repeat(xs, len(grid_p)), np.tile(grid_p, len(xs))           # dense coverage, Bayes-labelled
    bayes_actions = lambda t: dp.greedy_actions(t, gx, gp)
    pols = {f"kernel, cases at certain beliefs, width {hp:g}": KernelPolicy(vx, vp, vertex_actions, hp=hp)
            for hp in (0.05, 0.15, 1.0)}
    pols.update({"kernel, cases at all beliefs (Bayes labels)": KernelPolicy(gx, gp, bayes_actions),
            "per-regime libraries + SIW": FrozenLibraryPolicy(sol, "siw", kappa=NU * kappa_crit(env)),
            "averaging": FrozenLibraryPolicy(sol, "avg"), "MAP": FrozenLibraryPolicy(sol, "map"),
            "no control": FrozenLibraryPolicy(sol, "none")})
    costs = {k: rollout(env, tape, p, filt=ExactFilter(env), track_delays=False).costs for k, p in pols.items()}
    bayes = rollout(env, tape, dp.policy(), track_delays=False).costs
    rows = []
    for k, c in costs.items():
        rows.append({"world": world, "policy": k, "rec": float((c - bayes).mean() / bayes.mean()),
                     "equals_no_control_every_episode": bool(np.allclose(c, costs["no control"], rtol=1e-9, atol=1e-9))})
    return rows


def task_jump(env_dict: dict) -> list[dict]:
    """The Bayes action on either side of a 50/50 belief in a mirror world (P8(b): it jumps)."""
    from protorl.references import solve_belief_dp
    env = SwitchingLQ.from_dict(env_dict)
    dp = solve_belief_dp(env, xmax=5.0, nx=301, n_belief=101, na=61, ne=16)          # I1's refined grid
    xs = np.array([0.5, 1.0, 1.5])
    return [{"x": float(x), "p": float(p_), "bayes_action": float(dp.greedy_actions(0, np.array([x]), np.array([p_]))[0])}
            for x in xs for p_ in (0.44, 0.48, 0.52, 0.56)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    out = ROOT / "results" / "state_theory"
    out.mkdir(parents=True, exist_ok=True)
    cells = load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        f8 = [pool.submit(task_p8, w, cells[w].to_dict()) for w in BENCH]
        f9 = [pool.submit(task_p9, w, cells[w].to_dict()) for w in ("AO-E", "AO-U")]
        fj = pool.submit(task_jump, cells["AO-E"].to_dict())
        p8 = pd.DataFrame([f.result() for f in f8])
        p9 = pd.DataFrame([r for f in f9 for r in f.result()])
        jump = pd.DataFrame(fj.result())
    jump.to_csv(out / "p8_bayes_jump.csv", index=False)
    print(jump.round(3).to_string(index=False))
    p8.to_csv(out / "p8_belief_occupancy.csv", index=False)
    p9.to_csv(out / "p9_augmented_state.csv", index=False)
    print(p8.round(4).to_string(index=False))
    print(p9.round(4).to_string(index=False))
    # macros for the theory note
    pct = lambda v: f"{v:+.1%}".replace("%", r"\%")
    m = []
    occ = ", ".join(f"{r.world} {r.frac_uncertain:.0%} ({r.predicted:.0%})" for r in p8.itertuples()).replace("%", r"\%")
    m.append(r"\newcommand{\POCCUPANCY}{Share of steps with $p\in(0.1,0.9)$ under SIW, measured (formula): " + occ + ".}")
    q = p9.set_index(["world", "policy"]).rec
    eq = p9.set_index(["world", "policy"]).equals_no_control_every_episode
    def row(w):
        return (", ".join(f"width {hp:g} {pct(q[(w, f'kernel, cases at certain beliefs, width {hp:g}')])}" for hp in (0.05, 0.15, 1.0))
                + f"; Bayes-labelled cases at all beliefs {pct(q[(w, 'kernel, cases at all beliefs (Bayes labels)')])}"
                + f"; averaging {pct(q[(w, 'averaging')])}; MAP {pct(q[(w, 'MAP')])}; SIW {pct(q[(w, 'per-regime libraries + SIW')])}")
    m.append(r"\newcommand{\PAUGSTATE}{REC against the Bayes agent. AO-E: " + row("AO-E") + r". AO-U: " + row("AO-U")
             + r". In AO-E the widest kernel's cost " + ("equals" if eq[("AO-E", "kernel, cases at certain beliefs, width 1")] else "does not equal")
             + r" the no-control cost on every episode.}")
    jt = jump.pivot(index="x", columns="p", values="bayes_action")
    m.append(r"\newcommand{\PJUMP}{Bayes action in AO-E at $t=0$ (refined grid), for beliefs $p=0.44,0.48,0.52,0.56$: "
             + "; ".join(f"$x={x:g}$: " + ", ".join(f"{v:+.2f}" for v in r) for x, r in jt.iterrows()) + ".}")
    (ROOT / "docs" / "theory" / "numbers_state.tex").write_text("\n".join(m) + "\n")
    save_json(run_manifest(experiment="state_theory", n=N, seed=SEED, nu=NU, delta=DELTA, wall_seconds=time.time() - t0),
              out / "manifest.json")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
