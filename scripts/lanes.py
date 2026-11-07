#!/usr/bin/env python
"""Run a list of independent single-process jobs on W parallel workers, in list order.

Each line of the jobs file is `<output file> <command ...>` (blank lines and # comments ignored). A job whose output
file exists is skipped, so after a restart the same command picks up where it stopped; the jobs themselves resume from
their own checkpoints (R7, R9, R10). Logs go to results/lanes/logs/<output stem>.log.

Usage:  python scripts/lanes.py configs/lanes/<name>.txt --workers 8
        python scripts/lanes.py configs/lanes/<name>.txt --status
"""
from __future__ import annotations

import argparse
import shlex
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


def log_name(out: Path) -> Path:
    return LOGS / f"{out.parent.name}__{out.stem}.log"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    jobs = read_jobs(args.jobs)
    if args.status:
        for out, cmd in jobs:
            lg = log_name(out)
            state = "done" if out.exists() else ("started" if lg.exists() else "waiting")
            last = lg.read_text().strip().splitlines()[-1][:90] if lg.exists() and lg.stat().st_size else ""
            print(f"{state:8s} {out.relative_to(ROOT)}  {last}")
        return
    LOGS.mkdir(parents=True, exist_ok=True)
    lock, todo = threading.Lock(), [j for j in jobs if not j[0].exists()]
    stamp = lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def worker() -> None:
        while True:
            with lock:
                if not todo:
                    return
                out, cmd = todo.pop(0)
            print(f"{stamp()} start {out.relative_to(ROOT)}", flush=True)
            t0 = time.time()
            with open(log_name(out), "a") as f:
                rc = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
            ok = rc == 0 and out.exists()
            print(f"{stamp()} {'done' if ok else f'FAILED (exit {rc})'} {out.relative_to(ROOT)} "
                  f"after {(time.time() - t0) / 3600:.2f} h", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"{stamp()} all jobs finished", flush=True)


if __name__ == "__main__":
    main()
