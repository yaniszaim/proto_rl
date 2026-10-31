#!/usr/bin/env python
"""Summary figure for the hard HalfCheetah world (X3c, X3e): mean return per episode of SIW, the other combination
rules over the same frozen libraries, and the end-to-end learners however trained.

Reads <root>/x3c/per_seed.csv, <root>/x3e/per_seed.csv and <root>/x3e/zero_shot.csv (root: results, or results/a5 for
the fresh-seed confirmation), and optionally results/m3_confirm/runs.csv (SIW over libraries learned without labels)
and results/a1/returns.csv (meta-RL learners that learn their own belief, and a network trained with the true regime);
writes <root>/x3e/hard_world_summary.png.
Usage:  python scripts/plot_hard_world.py [--root results/a5] [--label-free] [--meta-rl]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    import argparse
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--label-free", action="store_true", help="add SIW over libraries learned without labels (M3)")
    ap.add_argument("--meta-rl", action="store_true", help="add A1's recurrent, VariBAD-style and label-trained learners")
    args = ap.parse_args()
    root = ROOT / args.root
    c = pd.read_csv(root / "x3c" / "per_seed.csv").set_index("seed")
    e = pd.read_csv(root / "x3e" / "per_seed.csv").set_index("seed")
    z = pd.read_csv(root / "x3e" / "zero_shot.csv").pivot_table(index="seed", columns="agent", values="return")
    blue, gray, orange, ink, ink2, grid, surface = "#2a78d6", "#9a9890", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    rows = [  # label, per-seed values, colour
        ("SIW (frozen libraries, stakes changed)", c["siw"], blue),
    ]
    if args.label_free:
        m3 = pd.read_csv(ROOT / "results" / "m3_confirm" / "runs.csv")
        lf = m3[(m3.world == "hard") & (m3.agent == "siw_pure")].set_index("seed")["return"]
        rows.append(("SIW, libraries learned without labels", lf, "#7fb0e8"))
    rows += [
        ("Cost-sensitive MAP (same libraries)", c["map_stakes"], gray),
        ("Averaging (same libraries)", c["avg"], gray),
        ("MAP (same libraries)", c["map"], gray),
        ("Prototype learner, trained in easy world (no retraining)", z["single_library_zero_shot"], orange),
        ("Network learner, trained in easy world (no retraining)", z["mlp_belief_zero_shot"], orange),
        ("Network learner, fine-tuned here (2x budget)", e["mlp_belief"], orange),
        ("Prototype learner, fine-tuned here (2x budget)", e["single_library"], orange),
        ("Network learner, trained here", c["mlp_belief"], orange),
        ("Prototype learner (ProtoSAC-style), trained here", c["single_library"], orange),
    ]
    if args.meta_rl:
        a1 = pd.read_csv(ROOT / "results" / "a1" / "returns.csv")
        a1 = a1[a1.world == "hard"].pivot_table(index="seed", columns="agent", values="return")
        rows += [
            ("Recurrent learner (RL\u00b2-style), learns its own belief", a1["rnn_td3"], orange),
            ("VariBAD-style learner, learns its own belief", a1["varibad"], orange),
            ("Network trained with the true regime", a1["mlp_label"], orange),
        ]
    fig, ax = plt.subplots(figsize=(6.9, 0.17 * len(rows) + 0.25), facecolor=surface)
    ax.set_facecolor(surface)
    y = np.arange(len(rows))[::-1]
    for yi, (label, vals, col) in zip(y, rows):
        m = vals.mean()
        ax.barh(yi, m, height=0.64, color=col, zorder=2)
        ax.text(max(m, 0) + 22, yi, f"{m:,.0f}".replace("-", "\u2212"), va="center", ha="left", fontsize=7.5,
                color=ink)
    oracle = c["oracle"].mean()
    ax.axvline(oracle, color=ink2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(oracle - 20, y[-1] - 0.05, f"oracle (knows the regime): {oracle:,.0f}", fontsize=7, color=ink2,
            va="center", ha="right")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5, color=ink)
    ax.set_xlabel(f"return per 1000-step episode, mean over {len(c)} seeds and 100 test episodes", fontsize=7.5, color=ink2)
    lo = min(0, min(vals.mean() for _, vals, _ in rows))
    ax.set_xlim(lo - 60 if lo < 0 else 0, 2150)
    ax.axvline(0, color=ink2, lw=0.8, zorder=1)
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.6)
    ax.grid(axis="x", color=grid, lw=0.7, zorder=0)
    ax.tick_params(axis="x", colors=ink2, labelsize=7.5, length=0)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    fig.tight_layout()
    path = root / "x3e" / "hard_world_summary.png"
    fig.savefig(path, dpi=220, facecolor=surface)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
