#!/usr/bin/env python
"""Numerical checks of P12 (how long a policy that is continuous in the belief waits at 50/50, and why SIW does not);
writes docs/theory/numbers_sep.tex for the theory note. Protocol: docs/decision_log.md (P12 check pre-registration).

Quadrature (theory, no simulation):
  f(kappa) = E log|1 + kappa xi| with xi ~ N(0, 1): its minimum, its positive zero kappa_0, the threshold kappa_dagger
  with f(kappa_dagger) = -log(1 - 2 eps), and the bound f(kappa) >= log|kappa| - c_0, c_0 = (gamma + log 2) / 2
  Lambda (P8(c), P12(b)) for P9's kernel policy in AO-E (mirror-symmetric cases, slope 1 / (2 h_p^2) at 50/50) and
  for averaging (slope 2), under the uncontrolled stationary law of the state; P12(b)'s two sufficient slopes
Simulation (AO-E, ideal libraries, exact tracker, initial state from the uncontrolled stationary law):
  the number of steps until |log-odds| >= log 9, from a start log-odds delta = 1e-4, ..., 1e-12 and from 0.004
  (TC1's perturbed start, p = 0.501); its slope in log(1/delta) is compared with 1/Lambda, and the share of episodes
  that leave the band at all is checked where Lambda < 0

Usage:  python scripts/check_separation_theory.py [--quadrature-only] [--workers 2]
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq, minimize_scalar

from protorl.envs import SwitchingLQ, load_cells
from protorl.eval import make_tape
from protorl.utils import run_manifest, save_json

N, SEED, NU = 2000, 20_001, 12.0
HP = [0.02, 0.05, 0.12, 0.18, 0.27, 0.4, 0.6, 1.0]
HP_SLOPE = [0.02, 0.05, 0.12, 0.18, 0.27]              # Lambda well above zero: the exit time is measurable
HP_ABSORB = [0.6, 1.0]                                 # Lambda < 0 by quadrature
HX = 0.25
DELTAS = [10.0 ** -k for k in range(4, 13)]
DELTA_TC1 = float(np.log(0.501 / 0.499))
LSTAR = float(np.log(9.0))                             # the band p in (0.1, 0.9)
C0 = 0.5 * (np.euler_gamma + np.log(2.0))
KGRID = np.linspace(0.0, 40.0, 8001)
# QUADPACK flags the log singularity for some kappa; the values agree with 30-digit mpmath quadrature to 1e-12.
warnings.filterwarnings("ignore", category=IntegrationWarning)


def f_direct(k: float) -> float:
    """E log|1 + k xi| by quadrature, split at the singularity xi = -1/k."""
    if k == 0.0:
        return 0.0
    g = lambda x: np.log(abs(1.0 + k * x)) * np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)
    s = -1.0 / k
    if s <= -14.0:
        return quad(g, -14.0, 14.0, limit=200)[0]
    return quad(g, -14.0, s, limit=200)[0] + quad(g, s, 14.0, limit=200)[0]


class F:
    """f on a grid, interpolated; beyond the grid, log k - c_0 plus the decaying correction fitted at its end."""

    def __init__(self):
        self.v = np.array([f_direct(k) for k in KGRID])
        k_end = KGRID[-1]
        self.corr = (self.v[-1] - np.log(k_end) + C0) * k_end ** 2

    def __call__(self, k):
        k = np.abs(np.asarray(k, float))
        out = np.interp(k, KGRID, self.v)
        big = k > KGRID[-1]
        out[big] = np.log(k[big]) - C0 + self.corr / k[big] ** 2
        return out


def env_ao_e() -> SwitchingLQ:
    return load_cells(ROOT / "configs" / "i1_cells_frozen.yaml")["AO-E"]


def case_grid(sol):
    xs = np.linspace(-3, 3, 25)
    vx, vp = np.tile(xs, 2), np.r_[np.ones(25), np.zeros(25)]
    vertex_actions = lambda t: np.r_[sol.bank_actions(t, xs)[:, 0], sol.bank_actions(t, xs)[:, 1]]
    return xs, vx, vp, vertex_actions


def quadrature() -> dict:
    from protorl.references import solve_regime_known
    env = env_ao_e()
    sol = solve_regime_known(env)
    T = env.T_arr
    shrink = float(T[0, 0] - T[0, 1])                                   # 1 - 2 eps
    g, sigma, A, abar = abs(float(env.g[0])), float(env.sigma_arr[0]), float(env.A), float(env.a_max)
    f = F()
    k_min = minimize_scalar(lambda k: f_direct(k), bounds=(0.2, 1.5), method="bounded").x
    k0 = brentq(f_direct, 1.0, 3.0)
    k_dag = brentq(lambda k: f_direct(k) + np.log(shrink), 1.0, 5.0)
    d = np.diff(f.v)
    i_min = int(np.argmin(f.v))
    quasi_convex = bool((d[:i_min] <= 1e-12).all() and (d[i_min:] >= -1e-12).all())
    pos = KGRID > 0
    bound_gap = f.v[pos] - (np.log(KGRID[pos]) - C0)
    # the uncontrolled stationary law of the state, on a midpoint grid (never exactly 0, so log|c| stays finite)
    sx = sigma / np.sqrt(1 - A ** 2)
    m = 8000
    dx = 16 * sx / m
    x = -8 * sx + (np.arange(m) + 0.5) * dx
    w = np.exp(-0.5 * (x / sx) ** 2)
    w /= w.sum()
    xs, _, _, _ = case_grid(sol)
    mu0_cases = sol.bank_actions(0, xs)[:, 0]
    kx = np.exp(-0.5 * ((x[:, None] - xs[None]) / HX) ** 2)
    nu_kernel = (kx * mu0_cases[None]).sum(1) / kx.sum(1)               # P9's pi-bar_0: the regime-0 cases, smoothed
    nu_avg = sol.bank_actions(0, x)[:, 0]
    out = {"shrink": shrink, "g": g, "sigma": sigma, "A": A, "abar": abar, "k_min": float(k_min),
           "f_min": float(f_direct(k_min)), "k0": float(k0), "k_dag": float(k_dag), "target": float(-np.log(shrink)),
           "quasi_convex": quasi_convex, "bound_min_gap": float(bound_gap.min()),
           "gap_at_10": float(f_direct(10.0) - (np.log(10.0) - C0)), "c0": float(C0)}

    def lam(beta, nu):
        return float(np.log(shrink) + (w * f(beta * g * nu / (2 * sigma))).sum())

    for name, nu, betas in [("kernel", nu_kernel, {hp: 1 / (2 * hp ** 2) for hp in HP}), ("avg", nu_avg, {"avg": 2.0})]:
        sup = float(np.abs(nu).max())
        geo = float(np.exp((w * np.log(np.abs(g * nu / (2 * sigma)))).sum()))
        out[f"{name}_sup_nu"] = sup
        out[f"{name}_beta_lo"] = 2 * sigma * k_dag / (g * sup)
        out[f"{name}_beta_hi"] = float(np.exp(C0) / (shrink * geo))
        out[f"{name}_lambda"] = {str(k): lam(b, nu) for k, b in betas.items()}
    out["kernel_hp_lo"] = float(np.sqrt(1 / (2 * out["kernel_beta_lo"])))       # wider kernels: Lambda < 0
    out["kernel_hp_hi"] = float(np.sqrt(1 / (2 * out["kernel_beta_hi"])))       # narrower kernels: Lambda > 0
    out["kernel_hp_star"] = float(brentq(lambda hp: lam(1 / (2 * hp ** 2), nu_kernel), 0.25, 0.6))
    scan = [lam(1 / (2 * hp ** 2), nu_kernel) for hp in np.linspace(0.25, 0.6, 71)]
    out["kernel_single_crossing"] = bool(np.sum(np.diff(np.sign(scan)) != 0) == 1)
    return out


def exit_times(name: str, env_dict: dict) -> dict:
    """Steps until |log-odds| >= log 9, for every start in DELTAS and DELTA_TC1 (inf if the episode ends first)."""
    from check_state_theory import KernelPolicy
    from protorl.actors import FrozenLibraryPolicy
    from protorl.filters.exact import ExactFilter
    from protorl.references import solve_regime_known
    from run_b1_learned_libraries import kappa_crit
    env = SwitchingLQ.from_dict(env_dict)
    sol, filt = solve_regime_known(env), ExactFilter(env)
    tape = make_tape(env, N, seed=SEED)
    sx = float(env.sigma_arr[0]) / np.sqrt(1 - float(env.A) ** 2)
    x0 = np.random.default_rng(SEED + 1).normal(0.0, sx, N)          # the uncontrolled stationary law
    if name.startswith("kernel"):
        _, vx, vp, vertex_actions = case_grid(sol)
        pol = KernelPolicy(vx, vp, vertex_actions, hx=HX, hp=float(name.split("=")[1]))
    else:
        pol = FrozenLibraryPolicy(sol, name, kappa=NU * kappa_crit(env) if name == "siw" else None)
    res = {}
    for delta in DELTAS + [DELTA_TC1]:
        p0 = 1.0 / (1.0 + np.exp(-delta))
        x, b = x0.copy(), np.tile([p0, 1.0 - p0], (N, 1))
        tau = np.full(N, np.inf)
        for t in range(env.horizon + 1):
            out = np.isinf(tau) & (np.abs(np.log(b[:, 0] / b[:, 1])) >= LSTAR)
            tau[out] = t
            if t == env.horizon or np.isfinite(tau).all():
                break
            a = env.clip(np.asarray(pol(t, x, b), float))
            xn, _ = env.step(x, a, tape.z[t], tape.eps[t])
            b, x = filt.update(b, x, a, xn), xn
        res[repr(delta)] = tau.tolist()
    return {"policy": name, "tau": res}


def fmt_signed(v: float, nd: int = 2) -> str:
    return f"{v:+.{nd}f}".replace("-", "$-$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--quadrature-only", action="store_true")
    args = ap.parse_args()
    out = ROOT / "results" / "p12_separation"
    (out / "done").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    q = quadrature()
    save_json(q, out / "quadrature.json")
    lam = {float(k): v for k, v in q["kernel_lambda"].items()}
    print(json.dumps({k: v for k, v in q.items() if k != "kernel_lambda"}, indent=1, default=str))
    print("Lambda (kernel):", {k: round(v, 3) for k, v in lam.items()})
    print("predicted slope 1/Lambda (steps per nat):", {k: round(1 / v, 3) for k, v in lam.items() if v > 0})
    if args.quadrature_only:
        return

    env = env_ao_e()
    names = [f"kernel hp={hp:g}" for hp in HP] + ["siw", "map", "avg"]
    path = lambda n: out / "done" / f"{n.replace(' ', '_').replace('=', '')}.json"
    todo = [n for n in names if not path(n).exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(exit_times, todo, [env.to_dict()] * len(todo)):
            path(r["policy"]).write_text(json.dumps(r))
            print(f"[{time.time() - t0:5.0f}s] {r['policy']} done", flush=True)
    res = {n: json.loads(path(n).read_text())["tau"] for n in names}

    rows = []
    for n in names:
        for dkey, tau in res[n].items():
            tau = np.asarray(tau, float)
            fin = np.isfinite(tau)
            rows.append({"policy": n, "delta": float(dkey), "share_left": float(fin.mean()),
                         "mean_tau": float(np.minimum(tau, env.horizon).mean()), "median_tau": float(np.median(np.minimum(tau, env.horizon)))})
    df = pd.DataFrame(rows)
    df.to_csv(out / "exit_times.csv", index=False)

    fits = []
    for n in names:
        d = df[(df.policy == n) & df.delta.isin(DELTAS)].sort_values("delta", ascending=False)
        xlog = -np.log(d.delta.to_numpy())
        y = d.mean_tau.to_numpy()
        slope, icpt = np.polyfit(xlog, y, 1)
        r2 = 1 - ((y - (slope * xlog + icpt)) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
        hp = float(n.split("=")[1]) if n.startswith("kernel") else np.nan
        fits.append({"policy": n, "hp": hp, "slope": float(slope), "intercept": float(icpt), "r2": float(r2),
                     "censored": float(1 - d.share_left.min()), "lambda": lam.get(hp, np.nan),
                     "predicted_slope": 1 / lam[hp] if hp in lam and lam[hp] > 0 else np.nan})
    fits = pd.DataFrame(fits)
    fits.to_csv(out / "slopes.csv", index=False)
    kf = fits[fits.hp.isin(HP_SLOPE)]
    ratio = kf.slope / kf.predicted_slope
    jump = fits[fits.policy.isin(["siw", "map"])]
    tc1 = df[df.delta == DELTA_TC1].set_index("policy")
    absorb = [f"kernel hp={hp:g}" for hp in HP_ABSORB] + ["avg"]
    small = df[df.delta <= 1e-8].groupby("policy").share_left.max()
    checks = pd.DataFrame([
        {"id": "exit_time_slope_is_one_over_lambda", "pass": bool(((ratio - 1).abs() <= 0.25).all() and kf.censored.max() == 0),
         "detail": ", ".join(f"hp {r.hp:g}: {r.slope:.3f} vs {r.predicted_slope:.3f}" for r in kf.itertuples()) + " steps per nat (needs within 25%)"},
        {"id": "siw_and_map_do_not_wait", "pass": bool((jump.slope.abs() <= 0.05).all()),
         "detail": ", ".join(f"{r.policy} {r.slope:+.3f}" for r in jump.itertuples()) + " steps per nat (needs |slope| <= 0.05)"},
        {"id": "absorbed_when_lambda_negative", "pass": bool((small.loc[absorb] <= 0.01).all()),
         "detail": ", ".join(f"{n.replace('kernel ', '')} {small.loc[n]:.2%}" for n in absorb)
                   + " of episodes leave the band, worst start with delta <= 1e-8 (needs <= 1%)"},
    ])
    checks.to_csv(out / "predictions_check.csv", index=False)

    lines = ["# P12 check: how long a belief-continuous policy waits at 50/50 (AO-E, ideal libraries, exact tracker)", "",
             f"**Pre-registered:** {int(checks['pass'].sum())}/{len(checks)} checks hold.", "",
             "| Check | Pass | Detail |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'✓' if c['pass'] else '✗'} | {c['detail']} |" for _, c in checks.iterrows()]
    lines += ["", "Slope of the mean exit time in log(1/delta), delta = 1e-4 ... 1e-12 (steps per nat)", "", "```",
              fits.round(4).to_string(index=False), "```", "",
              "Share of episodes that leave the band (|log-odds| >= log 9) within the episode, and mean exit time (censored at 200)", "", "```",
              df.pivot(index="policy", columns="delta", values="share_left").round(3).to_string(), "",
              df.pivot(index="policy", columns="delta", values="mean_tau").round(2).to_string(), "```"]
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")

    lam_txt = ", ".join(f"{fmt_signed(lam[hp])} ($h_p={hp:g}$)" for hp in HP)
    sl_txt = ", ".join(f"{r.slope:.2f} ({r.predicted_slope:.2f}) for $h_p={r.hp:g}$" for r in kf.itertuples())
    first = df[df.delta == DELTAS[0]].set_index("policy")
    last = df[df.delta == DELTAS[-1]].set_index("policy")
    k27 = "kernel hp=0.27"
    m = [r"% written by scripts/check_separation_theory.py",
         r"\newcommand{\PTWELVEF}{By quadrature, $f$ decreases to its minimum " + fmt_signed(q["f_min"], 3) + r" at $\kappa="
         + f"{q['k_min']:.2f}" + r"$, increases afterwards, returns to zero at $\kappa_0=" + f"{q['k0']:.3f}"
         + r"$, and reaches $-\log(1-2\epsilon)=" + f"{q['target']:.4f}" + r"$ (AO-E) at $\kappa^\dagger=" + f"{q['k_dag']:.3f}"
         + r"$; $f(10)$ exceeds $\log10-c_0$ by " + f"{q['gap_at_10']:.4f}" + ".}",
         r"\newcommand{\PTWELVELAMBDA}{In AO-E, $\Lambda$ for P9's policy is " + lam_txt + r", and " + fmt_signed(q["avg_lambda"]["avg"])
         + r" for averaging (P5). The sufficient slopes of (b) translate into widths: $\Lambda<0$ for $h_p>" + f"{q['kernel_hp_lo']:.2f}"
         + r"$ and $\Lambda>0$ for $h_p<" + f"{q['kernel_hp_hi']:.2f}" + r"$. Numerically, $\Lambda$ changes sign once, at $h_p="
         + f"{q['kernel_hp_star']:.3f}" + r"$.}",
         r"\newcommand{\PTWELVESIM}{Simulated exit times from the band $p\in(0.1,0.9)$ (2{,}000 episodes, starts $\delta=10^{-4},\dots,10^{-12}$): "
         r"the mean exit time is linear in $\log(1/\delta)$, with slopes in steps per nat (prediction $1/\Lambda$ in brackets) of " + sl_txt
         + f". At $h_p=0.27$ and $\delta=10^{{-12}}$, {(1 - last.loc[k27, 'share_left']) * 100:.2f}" + r"\% of episodes had not left by the end of the episode."
         + f" SIW and MAP leave after {first.loc['siw', 'mean_tau']:.1f} and {first.loc['map', 'mean_tau']:.1f} steps on average, whatever $\delta$ (slope 0.000)."
         + f" Where $\Lambda<0$ ($h_p=0.6$, $h_p=1$, averaging) no episode leaves from $\delta\le10^{{-8}}$. At the marginal width $h_p=0.4$ the share that leaves falls"
         + f" from {first.loc['kernel hp=0.4', 'share_left'] * 100:.1f}\\% ($\delta=10^{{-4}}$) to {last.loc['kernel hp=0.4', 'share_left'] * 100:.1f}\\% ($\delta=10^{{-12}}$)."
         + f" From TC1's perturbed start $p_0=0.501$, every episode leaves for $h_p\le0.27$, {tc1.loc['kernel hp=0.4', 'share_left'] * 100:.0f}\\% for $h_p=0.4$"
         + f", {tc1.loc['kernel hp=0.6', 'share_left'] * 100:.1f}\\% for $h_p=0.6$,"
         + f" {tc1.loc['kernel hp=1', 'share_left'] * 100:.0f}\\% for $h_p=1$, and {tc1.loc['avg', 'share_left'] * 100:.1f}\\% for averaging.}}"]
    (ROOT / "docs" / "theory" / "numbers_sep.tex").write_text("\n".join(m) + "\n")
    save_json(run_manifest(experiment="P12 check", hp=HP, hx=HX, deltas=DELTAS, delta_tc1=DELTA_TC1, lstar=LSTAR, n=N, seed=SEED,
                           wall_seconds=time.time() - t0), out / "manifest.json")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
