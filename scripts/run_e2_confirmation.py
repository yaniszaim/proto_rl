#!/usr/bin/env python
"""E2 (L5): confirmation on fresh seeds. Every headline experiment is rerun with its settings frozen, new training and
data seeds, and a new evaluation tape; the published numbers are these, not the development ones.
Protocol: docs/decision_log.md (E2 pre-registration) and configs/e2/.

Runs, in order (later experiments read earlier ones' outputs, as in development): I2, B1b, B2, C1 (AO worlds), C1b
(XO worlds, frozen cap), B3, C2, D1, D2. Each writes to results/e2/<name>; an experiment whose SUMMARY.md exists is
skipped, so the driver can be restarted after an interruption. Each experiment is graded by its own pre-registered
criterion; results/e2/SUMMARY.md collects the verdicts beside the development ones. D3 is not repeated: its real test
period can be used only once.

Usage:  python scripts/run_e2_confirmation.py [--workers 6] [--only i2 b1b ...] [--summary-only]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E2 = ROOT / "results" / "e2"
EVAL_SEED = 20026                                   # the confirmation tape (development: 10001)
PY = sys.executable


def experiments(workers: int) -> list[tuple[str, list[str]]]:
    w = ["--workers", str(workers)]
    return [
        ("i2", ["scripts/run_i2_diagnosis.py", *w]),
        ("b1b", ["scripts/run_b1_learned_libraries.py", "--protocol", "configs/e2/b1b_protocol.yaml", *w]),
        ("b2", ["scripts/run_b2_baselines.py", "--protocol", "configs/e2/b2_protocol.yaml", *w]),
        ("c1", ["scripts/run_c1_learned_tracker.py", "--protocol", "configs/e2/c1_protocol.yaml", *w]),
        ("c1b", ["scripts/run_c1b_kappa_cap.py", "--protocol", "configs/e2/c1b_protocol.yaml", *w]),
        ("b3", ["scripts/run_b3_explanations.py", "--protocol", "configs/e2/b3_protocol.yaml", *w]),
        ("c2", ["scripts/run_c2_regime_selection.py", "--protocol", "configs/e2/c2_protocol.yaml", *w]),
        ("d1", ["scripts/run_d1_inventory.py", "--protocol", "configs/e2/d1_protocol.yaml"]),
        ("d2_corr", ["scripts/run_d2_corr.py", "--seeds", "100", "101", "102", "--world-seeds", "201", "202", "203", *w]),
    ]


def verdict(summary: Path) -> str:
    """The bold verdict(s) on the SUMMARY.md's first lines."""
    if not summary.exists():
        return "not run"
    import re
    text = summary.read_text()
    found = re.findall(r"->\s*\*\*([^*]+)\*\*", text)
    return "; ".join(found) if found else "(see summary)"


def write_summary() -> None:
    names = [n for n, _ in experiments(1)]
    lines = ["# E2: confirmation on fresh seeds and a new evaluation tape", "",
             f"Evaluation tape seed {EVAL_SEED} (development: 10001); new training and data seeds (configs/e2/). Settings "
             "frozen; tuned choices read from the development results. Each experiment graded by its own pre-registered "
             "criterion.", "", "| Experiment | Development verdict | Confirmation verdict |", "|---|---|---|"]
    for n in names:
        lines.append(f"| {n} | {verdict(ROOT / 'results' / n / 'SUMMARY.md')} | {verdict(E2 / n / 'SUMMARY.md')} |")
    (E2 / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    E2.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        write_summary()
        return
    env = {**os.environ, "PROTORL_EVAL_SEED": str(EVAL_SEED), "PROTORL_RESULTS": str(E2)}
    t0 = time.time()
    for name, cmd in experiments(args.workers):
        if args.only and name not in args.only:
            continue
        if (E2 / name / "SUMMARY.md").exists():
            print(f"[{time.time() - t0:6.0f}s] {name}: done earlier, skipped", flush=True)
            continue
        print(f"[{time.time() - t0:6.0f}s] {name}: starting", flush=True)
        log = E2 / f"{name}.log"
        with open(log, "w") as fh:
            rc = subprocess.run([PY, *cmd], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not (E2 / name / "SUMMARY.md").exists():
            print(f"[{time.time() - t0:6.0f}s] {name}: FAILED (exit {rc}); see {log}", flush=True)
            sys.exit(1)
        print(f"[{time.time() - t0:6.0f}s] {name}: {verdict(E2 / name / 'SUMMARY.md')}", flush=True)
        write_summary()
    write_summary()
    print(f"E2 done in {time.time() - t0:.0f}s -> {E2 / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
