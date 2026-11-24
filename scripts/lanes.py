#!/usr/bin/env python
"""Run a list of independent single-process jobs on W parallel workers, in list order.

Each line of the jobs file is `<output file> [KEY=VALUE ...] <command ...>` (blank lines and # comments ignored).
KEY=VALUE tokens before the program are set in that job's environment (e.g. PROTORL_DEVICE=cpu for a CPU-only job on
a GPU runner), except two that order the work:
  AFTER=<file>[,<file>...]  start only once every listed file exists (the jobs that make them succeeded)
  DONE=<file>[,<file>...]   start once every listed job has finished, successfully or not (each file exists or has a
                            .failed marker): for selection and grading steps that use whatever finished
A job whose output file exists is skipped, so after a restart the same command picks up where it stopped; the jobs
themselves resume from their own checkpoints. A job that fails is retried (--retries, default once); if it still
fails, <output>.failed is written, and every job waiting for it with AFTER fails at once, on any runner (the runners
share the file system, so dependencies cross runners and nodes). Logs go to results/lanes/logs/<output stem>.log,
each attempt starting with a header line (time, host, GPU, command).
Before anything starts, every line is checked (the output file ends in a known suffix, the program exists); a
malformed line stops the launch.

GPUs (cluster runs): --gpus takes a comma-separated list of GPU UUIDs (or indices) and --per-gpu the number of jobs
sharing each one; worker w is pinned to GPU w mod len(gpus): its jobs get CUDA_VISIBLE_DEVICES=<that GPU> and
PROTORL_DEVICE=cuda, unless the job line sets PROTORL_DEVICE itself (PROTORL_DEVICE=cpu also hides every GPU).
Stopping: creating the file <jobs file>.stop lets running jobs finish and starts no new one (drain); SIGTERM or
SIGINT to the runner stops new jobs and sends SIGTERM to the running ones, which rerun at the next launch.
One list is run by one runner only.

Usage:  python scripts/lanes.py configs/lanes/<name>.txt --workers 8
        python scripts/lanes.py configs/lanes/<name>.txt --gpus GPU-aaaa,GPU-bbbb --per-gpu 4
        python scripts/lanes.py configs/lanes/<name>.txt --status
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "results" / "lanes" / "logs"
ENV_TOKEN = re.compile(r"^[A-Z_][A-Z0-9_]*=")
CONTROL = ("AFTER", "DONE")


def read_jobs(path: Path) -> list[tuple[Path, list[str], dict]]:
    jobs = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out, *rest = shlex.split(line)
            env = {}
            while rest and ENV_TOKEN.match(rest[0]):
                k, v = rest.pop(0).split("=", 1)
                env[k] = v
            jobs.append((ROOT / out, [sys.executable if c == "python" else c for c in rest], env))
    return jobs


def files(extra: dict, key: str) -> list[Path]:
    return [ROOT / p for p in extra.get(key, "").split(",") if p]


def deps_of(extra: dict) -> list[Path]:
    return files(extra, "AFTER") + files(extra, "DONE")


def failed_marker(out: Path) -> Path:
    return out.with_name(out.name + ".failed")


def check_jobs(jobs: list[tuple[Path, list[str], dict]], notes: bool = True) -> list[str]:
    """Problems that would stop a job from starting, or stop its output file from being recognised."""
    bad, seen = [], set()
    outs = {out for out, _, _ in jobs}
    n_ext = 0
    for out, cmd, extra in jobs:
        rel = out.relative_to(ROOT)
        if out.suffix not in (".json", ".csv", ".md", ".pkl", ".npz", ".txt", ".done"):
            bad.append(f"{rel}: output file has no known suffix (a space in the line?)")
        if not cmd or shutil.which(cmd[0]) is None:
            bad.append(f"{rel}: program not found: {cmd[0] if cmd else '(none)'}")
        if out in seen:
            bad.append(f"{rel}: listed twice")
        n_ext += sum(1 for d in deps_of(extra) if not d.exists() and d not in outs)
        seen.add(out)
    if notes and n_ext:
        print(f"note: {n_ext} dependencies are produced outside this list (another runner)")
    return bad


def log_name(out: Path) -> Path:
    return LOGS / f"{out.parent.name}__{out.stem}.log"


def job_env(extra: dict, gpu: str | None, threads: int | None) -> dict:
    """The job's environment. A GPU worker's jobs see only its GPU; a CPU job sees none. A job that asks for CUDA
    without a pinned GPU is refused (unpinned jobs all land on GPU 0)."""
    env = dict(os.environ)
    if threads:
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[v] = str(threads)
    env["PROTORL_DEVICE"] = "cuda" if gpu is not None else env.get("PROTORL_DEVICE", "cpu")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    env.update({k: v for k, v in extra.items() if k not in CONTROL})
    if os.environ.get("PROTORL_REHEARSAL") == "1" and env["PROTORL_DEVICE"].startswith("cuda"):
        env["PROTORL_DEVICE"] = "cpu"                     # a local rehearsal of a GPU runner on a machine without CUDA
    if env["PROTORL_DEVICE"] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    elif gpu is None and "CUDA_VISIBLE_DEVICES" not in extra:
        raise OSError("job asks for a GPU but this runner has none pinned (use --gpus)")
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--workers", type=int, default=8, help="CPU runner: number of workers (ignored with --gpus)")
    ap.add_argument("--gpus", default="", help="comma-separated GPU UUIDs or indices; one GPU per worker")
    ap.add_argument("--per-gpu", type=int, default=1, help="workers sharing each GPU (with --gpus)")
    ap.add_argument("--threads", type=int, default=None, help="OMP/MKL threads per job (default: the job's own)")
    ap.add_argument("--retries", type=int, default=1, help="extra attempts for a failed job")
    ap.add_argument("--max-wait-hours", type=float, default=72.0,
                    help="a job waiting for a file from outside this list fails after this long")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", action="store_true", help="validate the job list and exit")
    args = ap.parse_args()
    jobs = read_jobs(args.jobs)
    bad = check_jobs(jobs, notes=not args.status)
    if bad:
        print("\n".join(bad), flush=True)
        if not (args.status or args.check):
            sys.exit(f"{len(bad)} malformed job line(s) in {args.jobs}; nothing started")
    if args.check:
        print(f"{len(jobs)} jobs, {len(bad)} problem(s)")
        sys.exit(1 if bad else 0)
    if args.status:
        counts = {}
        for out, cmd, extra in jobs:
            lg = log_name(out)
            if out.exists():
                state = "done"
            elif failed_marker(out).exists():
                state = "FAILED"
            elif lg.exists():
                state = "started"
            elif any(not d.exists() for d in deps_of(extra)):
                state = "blocked"
            else:
                state = "waiting"
            counts[state] = counts.get(state, 0) + 1
            last = lg.read_text(errors="replace").strip().splitlines()[-1][:90] if lg.exists() and lg.stat().st_size else ""
            print(f"{state:8s} {out.relative_to(ROOT)}  {last}")
        print(f"{counts.get('done', 0)} of {len(jobs)} done; " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        return
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    slots = [g for g in gpus for _ in range(args.per_gpu)] if gpus else [None] * args.workers
    stop_file = args.jobs.with_name(args.jobs.name + ".stop")
    LOGS.mkdir(parents=True, exist_ok=True)
    lock, todo = threading.Lock(), [(o, c, e, 0) for o, c, e in jobs if not o.exists()]
    failed: list[Path] = []
    running: set[subprocess.Popen] = set()
    in_flight: set[Path] = set()
    outs = {o for o, _, _ in jobs}
    t_start = time.time()
    stopping = threading.Event()
    host = socket.gethostname()
    stamp = lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def on_signal(signum, _frame):
        stopping.set()
        print(f"{stamp()} signal {signum}: no new jobs; stopping {len(running)} running job(s)", flush=True)
        with lock:
            for p in list(running):
                if p.poll() is None:
                    p.terminate()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    def fail(out: Path, why: str) -> None:
        failed.append(out)
        failed_marker(out).write_text(f"{stamp()} {host}: {why}\n")
        print(f"{stamp()} FAILED ({why}) {out.relative_to(ROOT)}", flush=True)

    def take():
        """The first job whose dependencies allow it to start; jobs whose AFTER dependency failed (here or on another
        runner) or can no longer appear fail at once. Returns a job, "wait" or None (nothing left)."""
        with lock:
            k = 0
            while k < len(todo):
                out, cmd, extra, tries = todo[k]
                after, done = files(extra, "AFTER"), files(extra, "DONE")
                pending = {o for o, *_ in todo} | in_flight
                finished = lambda d: d.exists() or failed_marker(d).exists()
                if all(d.exists() for d in after) and all(finished(d) for d in done):
                    in_flight.add(out)
                    return todo.pop(k)
                dead = [d for d in after if failed_marker(d).exists() or (d in outs and not d.exists() and d not in pending)]
                dead += [d for d in done if d in outs and not finished(d) and d not in pending]
                if not dead and time.time() - t_start > args.max_wait_hours * 3600:
                    dead = [d for d in after + done if not finished(d)]
                if dead:
                    todo.pop(k)
                    fail(out, f"dependency {dead[0].relative_to(ROOT)} failed or will not appear")
                    continue
                k += 1
            return "wait" if todo else None

    def worker(gpu: str | None) -> None:
        while not stopping.is_set():
            if stop_file.exists():
                return
            job = take()
            if job is None:
                return
            if job == "wait":
                stopping.wait(20)
                continue
            out, cmd, extra, tries = job
            failed_marker(out).unlink(missing_ok=True)         # a stale marker from an earlier launch
            t0, rc = time.time(), None
            try:
                env = job_env(extra, gpu, args.threads)
                where = f"gpu {env['CUDA_VISIBLE_DEVICES']}" if env["PROTORL_DEVICE"] != "cpu" else "cpu"
                print(f"{stamp()} start {out.relative_to(ROOT)} on {host} ({where}){' retry' if tries else ''}", flush=True)
                with open(log_name(out), "a") as f:
                    f.write(f"### {stamp()} host {host} {where} attempt {tries + 1} :: {shlex.join(cmd)}\n")
                    f.flush()
                    p = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
                    with lock:
                        running.add(p)
                    rc = p.wait()
                    with lock:
                        running.discard(p)
            except OSError as e:                            # the job could not be started: report it, keep the worker
                rc = f"not started: {e}"
            ok = rc == 0 and out.exists()
            with lock:
                in_flight.discard(out)
                if ok:
                    print(f"{stamp()} done {out.relative_to(ROOT)} after {(time.time() - t0) / 3600:.2f} h", flush=True)
                elif stopping.is_set():
                    print(f"{stamp()} stopped {out.relative_to(ROOT)}", flush=True)
                elif tries < args.retries:
                    todo.append((out, cmd, extra, tries + 1))
                    print(f"{stamp()} attempt {tries + 1} failed (exit {rc}) {out.relative_to(ROOT)}; retrying later", flush=True)
                else:
                    fail(out, f"exit {rc} after {tries + 1} attempts")

    threads = [threading.Thread(target=worker, args=(g,)) for g in slots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    left = sum(1 for j in jobs if not j[0].exists())
    why = " (stopped by signal)" if stopping.is_set() else (" (drained: stop file)" if stop_file.exists() else "")
    print(f"{stamp()} runner finished{why}: {len(failed)} failed, {left} of {len(jobs)} not done", flush=True)
    sys.exit(1 if failed or stopping.is_set() else 0)


if __name__ == "__main__":
    main()
