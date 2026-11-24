#!/usr/bin/env python
"""Grade every S experiment with whatever finished and write one report: results/S_report/REPORT.md (+ STATUS.md).
Run by cluster/remote/finish.sh after every runner has stopped (or by hand at any time: it only reads results).
Each grader runs in its own process; one that fails is reported, never fatal.

Usage:  python scripts/s_final_report.py [--smoke] [--lists <job list> ...]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def graders(smoke: bool) -> list[tuple[str, list[str]]]:
    f = ["--smoke"] if smoke else []
    g = [("S1 HalfCheetah", ["scripts/s1_no_privilege.py", "--robot", "cheetah", "--part", "grade", "--phase", "confirm", *f]),
         ("S1 Ant", ["scripts/s1_no_privilege.py", "--robot", "ant", "--part", "grade", "--phase", "confirm", *f]),
         ("S2 VariBAD reproduction", ["scripts/s2_baselines.py", "--robot", "cheetah", "--phase", "repro", "--repro-gate", *f]),
         ("S2 HalfCheetah", ["scripts/s2_baselines.py", "--robot", "cheetah", "--grade", "--phase", "confirm", *f]),
         ("S2 Ant", ["scripts/s2_baselines.py", "--robot", "ant", "--grade", "--phase", "confirm", *f])]
    g += [(f"S3 {w}", ["scripts/s3_worlds.py", "--world", w, "--part", "grade", *f]) for w in ("rev", "fric", "vel")]
    if not smoke:
        g += [("S5", ["scripts/s5_fresh_panel.py", "--grade"]), ("S6", ["scripts/s6_ml_baselines.py", "--grade"]),
              ("S7", ["scripts/s7_regimes_on_forecaster.py", "--grade"]), ("S8", ["scripts/s8_explanations.py", "--grade"]),
              ("S10", ["scripts/s10_rerun.py", "--report"])]
    return g


def headline(path: Path) -> list[str]:
    """The pre-registered-check table of a grade file."""
    if not path.exists():
        return [f"(no {path.relative_to(ROOT)})"]
    lines = path.read_text().splitlines()
    keep, on = [], False
    for ln in lines:
        if ln.startswith("**Pre-registered"):
            on = True
        if on:
            if ln.startswith("```") or ln.startswith("## "):
                break
            keep.append(ln)
    return keep or lines[:12]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--lists", nargs="*", default=[])
    a = ap.parse_args()
    sfx = "_smoke" if a.smoke else ""
    out = ROOT / "results" / f"S_report{sfx}"
    out.mkdir(parents=True, exist_ok=True)
    rep = [f"# S1-S10: results of the cluster run ({datetime.now():%Y-%m-%d %H:%M})", "",
           "Each section shows the pre-registered checks; the full tables are in each experiment's folder.", ""]
    for name, cmd in graders(a.smoke):
        r = subprocess.run([PY, *cmd], cwd=ROOT, capture_output=True, text=True)
        (out / f"grade_{name.replace(' ', '_')}.log").write_text(r.stdout + "\n" + r.stderr)
        rep.append(f"## {name}" + ("" if r.returncode == 0 else f"  (grader failed, exit {r.returncode}: see grade log)"))
        rep.append("")
    files = {"S1 HalfCheetah": f"s1{sfx}/confirm/cheetah/GRADE.md", "S1 Ant": f"s1{sfx}/confirm/ant/GRADE.md",
             "S2 HalfCheetah": f"s2{sfx}/confirm/cheetah/GRADE.md", "S2 Ant": f"s2{sfx}/confirm/ant/GRADE.md",
             "S3 rev": f"s3{sfx}/rev/GRADE.md", "S3 fric": f"s3{sfx}/fric/GRADE.md", "S3 vel": f"s3{sfx}/vel/GRADE.md",
             "S5": "s5/PREDICTIONS.md", "S6": "s6/SUMMARY.md", "S7": "s7/SUMMARY.md", "S8": "s8/SUMMARY.md",
             "S10": "s10/RERUN.md"}
    body = []
    for name, rel in files.items():
        if a.smoke and not rel.startswith(("s1", "s2", "s3")):
            continue
        body += [f"### {name}", ""] + headline(ROOT / "results" / rel) + [""]
    gate = ROOT / "results" / f"s2{sfx}" / "repro" / "cheetah" / "GATE.json"
    body += ["### S2 VariBAD reproduction check", "", gate.read_text() if gate.exists() else "(missing)", ""]
    sel = [ROOT / "results" / f"s1{sfx}" / "dev" / r / "selection.json" for r in ("cheetah", "ant")]
    sel += [ROOT / "results" / f"s2{sfx}" / "dev" / r / "selected.json" for r in ("cheetah", "ant")]
    body += ["### Choices made by the pre-registered rules", ""] + \
            [f"- {p.relative_to(ROOT)}: {p.read_text().strip()[:600]}" for p in sel if p.exists()] + [""]
    status = []
    for lst in a.lists:
        r = subprocess.run([PY, "scripts/lanes.py", lst, "--status"], cwd=ROOT, capture_output=True, text=True)
        lines = r.stdout.strip().splitlines()
        status += [f"## {lst}", "", lines[-1] if lines else "(no status)", ""]
        status += [f"- {ln}" for ln in lines if ln.startswith("FAILED")] + [""]
    (out / "STATUS.md").write_text("\n".join(status) + "\n")
    (out / "REPORT.md").write_text("\n".join(rep[:4] + body + ["## Job status", ""] + status) + "\n")
    print((out / "REPORT.md").read_text()[:4000])


if __name__ == "__main__":
    main()
