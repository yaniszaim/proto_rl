#!/usr/bin/env python
"""A5 summary: the HalfCheetah experiments' pre-registered checks on fresh seeds beside their development verdicts.

Reads results/{x3b,x3c,x3d,x3e}/predictions_check.csv (development) and results/a5/... (confirmation, seeds 110-119)
and the library learning check, and writes results/a5/SUMMARY.md.
Usage:  python scripts/run_a5_summary.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

EXPERIMENTS = [("x3b", "Stakes x identification speed (rules, frozen libraries)"),
               ("x3c", "SIW vs end-to-end learners, hard world"),
               ("x3d", "SIW vs end-to-end learners, X3's world"),
               ("x3e", "SIW vs fine-tuned learners, hard world")]


def verdict(path: Path) -> tuple[str, pd.DataFrame | None]:
    if not path.exists():
        return "not run", None
    c = pd.read_csv(path)
    pre = c[c["pass"].notna() & ~c["id"].str.startswith("exploratory")]
    passed = pre["pass"].astype(str).str.lower().isin(["true", "1"]).sum()
    return f"{passed}/{len(pre)} met", pre


def main() -> None:
    out = ROOT / "results" / "a5"
    lines = ["# A5: fresh-seed confirmation of the HalfCheetah results", "",
             "New library and learner seeds (110-119, ten seeds), new gate, development and 100-episode test tapes; every "
             "setting frozen (configs/a5/x3_protocol.yaml). Each experiment graded by its own pre-registered checks.", ""]
    lib = out / "x3" / "SUMMARY.md"
    if lib.exists():
        lines += [l for l in lib.read_text().splitlines() if l.startswith("Seeds") or l.startswith("**Gate")] + [""]
    lines += ["| Experiment | Development (seeds 0-4) | Confirmation (seeds 110-119) |", "|---|---|---|"]
    details = []
    for key, title in EXPERIMENTS:
        dev, _ = verdict(ROOT / "results" / key / "predictions_check.csv")
        conf, pre = verdict(out / key / "predictions_check.csv")
        lines.append(f"| {key.upper()}: {title} | {dev} | {conf} |")
        if pre is not None:
            details += [f"| {key.upper()} | {r['id']} | {'✓' if str(r['pass']).lower() in ('true', '1') else '✗'} | {r['detail']} |"
                        for _, r in pre.iterrows()]
    if details:
        lines += ["", "Confirmation checks:", "", "| Experiment | Check | Pass | Detail |", "|---|---|---|---|"] + details
    out.mkdir(parents=True, exist_ok=True)
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
