#!/usr/bin/env python
"""Run a list of independent single-process jobs on W parallel workers, in list order.

Each line of the jobs file is `<output file> <command ...>` (blank lines and # comments ignored). A job whose output
file exists is skipped, so after a restart the same command picks up where it stopped; the jobs themselves resume from
their own checkpoints (R7, R9, R10). Logs go to results/lanes/logs/<output stem>.log.
Before anything starts, every line is checked (the output file ends in a known suffix, the program exists); a
malformed line stops the launch. A job that cannot be started is reported as FAILED and the worker moves on.

Usage:  python scripts/lanes.py configs/lanes/<name>.txt --workers 8
        python scripts/lanes.py configs/lanes/<name>.txt --status
"""
from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "lanes" / "logs"


def read_jobs(path: Path) -> list[tuple[Path, list[str]]]:
    jobs = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out, *cmd = shlex.split(line)
            jobs.append((ROOT / out, [sys.executable if c == "python" else c for c in cmd]))
    return jobs


def check_jobs(jobs: list[tuple[Path, list[str]]]) -> list[str]:
    """Problems that would stop a job from starting, or stop its output file from being recognised."""
    bad, seen = [], set()
    for out, cmd in jobs:
        rel = out.relative_to(ROOT)
        if out.suffix not in (".json", ".csv", ".md", ".pkl", ".npz", ".txt", ".done"):
            bad.append(f"{rel}: output file has no known suffix (a space in the line?)")
        if not cmd or shutil.which(cmd[0]) is None:
            bad.append(f"{rel}: program not found: {cmd[0] if cmd else '(none)'}")
        if out in seen:
            bad.append(f"{rel}: listed twice")
        seen.add(out)
    return bad


def log_name(out: Path) -> Path:
    return LOGS / f"{out.parent.name}__{out.stem}.log"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", action="store_true", help="validate the job list and exit")
    args = ap.parse_args()
    jobs = read_jobs(args.jobs)
    bad = check_jobs(jobs)
    if bad:
        print("\n".join(bad), flush=True)
        if not (args.status or args.check):
            sys.exit(f"{len(bad)} malformed job line(s) in {args.jobs}; nothing started")
    if args.check:
        print(f"{len(jobs)} jobs, {len(bad)} problem(s)")
        sys.exit(1 if bad else 0)
    if args.status:
        for out, cmd in jobs:
            lg = log_name(out)
            state = "done" if out.exists() else ("started" if lg.exists() else "waiting")
            last = lg.read_text().strip().splitlines()[-1][:90] if lg.exists() and lg.stat().st_size else ""
            print(f"{state:8s} {out.relative_to(ROOT)}  {last}")
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    lock, todo = threading.Lock(), [j for j in jobs if not j[0].exists()]
    failed: list[Path] = []
    stamp = lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def worker() -> None:
        while True:
            with lock:
                if not todo:
                    return
                out, cmd = todo.pop(0)
            print(f"{stamp()} start {out.relative_to(ROOT)}", flush=True)
            t0 = time.time()
            try:
                with open(log_name(out), "a") as f:
                    rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
            except OSError as e:                            # the job could not be started: report it, keep the worker
                rc = f"not started: {e}"
            ok = rc == 0 and out.exists()
            if not ok:
                with lock:
                    failed.append(out)
            print(f"{stamp()} {'done' if ok else f'FAILED (exit {rc})'} {out.relative_to(ROOT)} "
                  f"after {(time.time() - t0) / 3600:.2f} h", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"{stamp()} all jobs finished, {len(failed)} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
