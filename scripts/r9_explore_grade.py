#!/usr/bin/env python
"""R9, exploratory part (labelled so in the pre-registration): v2 (online weekday offsets) on Rossmann and the countries,
the panels that motivated the change, against the per-series baseline costs already computed for them:
  * demand observed: R5f's families tuned in hindsight (windows, smoothing, quantile tracking; the published sqrt(T)
    window is `mwsqrt[_adj]`) and v1 = R5c (R5e's `unc_K4`);
  * only sales observed: R5d's families (equal information; KM-SAA, KM windows, Chen, ES-cens, AIM) and v1 = R5c
    (R5d's `r5c_cens`).
Also the R8b-style comparison (both tuned on 30% of the series) over whichever v2 speeds have run.
Bootstrap over series, seeds as in R9's grade. Writes results/r9/EXPLORATORY.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

import r9_online_offsets as N

PUB_CENS = list(N.PUBLISHED_CENS)


def main() -> None:
    rows = []
    for k, name in enumerate(("rossmann", "owid_countries")):
        d = N.OUT / name
        ours = {f.stem[5:]: pd.read_csv(f).set_index("id").cost for f in sorted(d.glob("ours_v2_*.csv"))}
        if not ours:
            continue
        unc_b = pd.read_csv(ROOT / "results" / "r5f" / name / "baselines.csv").set_index("id")
        cens_b = pd.read_csv(ROOT / "results" / "r5d" / name / "costs.csv").set_index("id")
        v1_unc = pd.read_csv(ROOT / "results" / "r5e" / name / "costs.csv").set_index("id").unc_K4
        v1_cens = cens_b.pop("r5c_cens")
        for si, (setting, b, v1, pub) in enumerate((("unc", unc_b, v1_unc, ["mwsqrt", "mwsqrt_adj"]),
                                                     ("cens", cens_b, v1_cens, PUB_CENS))):
            main_ = ours.get(f"v2_K4_a0.3_{setting}")
            if main_ is None:
                continue
            ids = b.index
            o = main_.loc[ids].values
            seed = [20261107, 10 + k, si]
            comps = {"v1 (R5c, fixed offsets)": v1.loc[ids].values,
                     f"published as specified ({b[pub].sum().idxmin()})": b[b[pub].sum().idxmin()].values,
                     f"best tuned in hindsight ({b.sum().idxmin()})": b[b.sum().idxmin()].values}
            for label, base in comps.items():
                r = N.boot(o, base, seed)
                rows.append({"dataset": name, "setting": setting, "comparison": f"v2 vs {label}", "cost_reduction": r[0],
                             "lo": r[1], "hi": r[2], "series_better": f"{r[3]}/{len(o)}"})
            alphas = [a for a in ours if a.startswith("v2_K4_a") and a.endswith(setting)]
            if len(alphas) >= 2:
                O = pd.DataFrame({a: ours[a].loc[ids] for a in alphas})
                n = len(ids)
                rng = np.random.default_rng([20261107, 0])
                tune = np.zeros(n, bool); tune[rng.choice(n, int(round(0.3 * n)), replace=False)] = True
                a_s, v_s = O[tune].sum().idxmin(), b[tune].sum().idxmin()
                r = N.boot(O.loc[~tune, a_s].values, b.loc[~tune, v_s].values, seed)
                rows.append({"dataset": name, "setting": setting, "comparison": f"v2 ({a_s}) vs best ({v_s}), both tuned on 30%",
                             "cost_reduction": r[0], "lo": r[1], "hi": r[2], "series_better": f"{r[3]}/{int((~tune).sum())}"})
    comp = pd.DataFrame(rows)
    pct = lambda v: f"{v:+.1%}"
    lines = ["# R9 exploratory: v2 (online weekday offsets) on Rossmann and the countries (critical ratio 0.7)", "",
             "Exploratory: these panels motivated the change. Positive = v2 cheaper.", "",
             "| Dataset | Setting | Comparison | Cost reduction | 95% interval | Series better |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.dataset} | {r.setting} | {r.comparison} | {pct(r.cost_reduction)} | [{pct(r.lo)}, {pct(r.hi)}] | {r.series_better} |"
              for r in comp.itertuples()]
    (N.OUT / "EXPLORATORY.md").write_text("\n".join(lines) + "\n")
    comp.to_csv(N.OUT / "exploratory.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
