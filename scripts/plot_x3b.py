#!/usr/bin/env python
"""Figure for X3b: SIW's advantage over each rule against the stakes ratio, at fast and slow identification.

Reads results/x3b/runs.csv; writes results/x3b/stakes_sweep.png.
Usage:  python scripts/plot_x3b.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from scipy import stats

from run_x3b_stakes_sweep import LAMBDAS, per_seed

SERIES = [("map", "vs MAP", "#2a78d6", "o"), ("siw_equal_stakes", "vs SIW with equal stakes", "#eb6834", "s"),
          ("avg", "vs averaging", "#1baf7a", "^"), ("map_stakes", "vs cost-sensitive MAP", "#eda100", "D")]


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    piv = per_seed(pd.read_csv(ROOT / "results" / "x3b" / "runs.csv"))
    surface, ink, ink2, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True, facecolor=surface)
    panels = [(1.0, "Fast identification (signal noise σ = 1)"), (10.0, "Slow identification (σ = 10)")]
    dodge = {key: f for (key, *_), f in zip(SERIES, (0.94, 0.98, 1.02, 1.06))}     # multiplicative x-offsets (log axis)
    for ax, (sigma, title) in zip(axes, panels):
        ax.set_facecolor(surface)
        ax.axhline(0, color=ink2, lw=1)
        for key, label, color, marker in SERIES:
            m, h = [], []
            for lam in LAMBDAS:
                d = (piv.loc[(sigma, lam)]["siw"] - piv.loc[(sigma, lam)][key]).values
                m.append(d.mean()); h.append(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
            x = [lam * dodge[key] for lam in LAMBDAS]
            ax.errorbar(x, m, yerr=h, color=color, lw=2, marker=marker, ms=6, mec=surface, mew=1.5, elinewidth=1.2,
                        capsize=0, label=label, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(LAMBDAS, [f"{lam:g}" for lam in LAMBDAS])
        ax.set_xlim(0.8, 10)
        ax.set_title(title, color=ink, fontsize=10, loc="left")
        ax.set_xlabel("stakes ratio λ (running the wrong way costs λ times more in one direction)", color=ink2, fontsize=8.5)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.tick_params(colors=ink2, labelsize=8.5, length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(grid)
    axes[0].set_ylabel("SIW's return minus the rule's\n(per 1000-step episode)", color=ink2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.legend(handles, labels, loc="upper left", ncol=4, frameon=False, fontsize=8.5, labelcolor=ink2,
               bbox_to_anchor=(0.06, 0.865))
    fig.text(0.01, 0.97, "HalfCheetah with a hidden, switching direction: what SIW's stakes and information terms are worth",
             fontsize=10.5, color=ink, ha="left", va="top")
    fig.text(0.01, 0.925, "Frozen per-direction case libraries (X3), 100 test episodes; mean over 5 seeds with 95% t-intervals. "
             "SIW averaged over 3 velocity-model refits;\nλ > 1 averaged over which direction is costly. Above zero: SIW "
             "earns more than the rule.", fontsize=8, color=ink2, ha="left", va="top")
    path = ROOT / "results" / "x3b" / "stakes_sweep.png"
    fig.savefig(path, dpi=180, facecolor=surface)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
