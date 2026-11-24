#!/usr/bin/env python
"""Run a list of independent single-process jobs on W parallel workers, in list order.

Each line of the jobs file is `<output file> [KEY=VALUE ...] <command ...>` (blank lines and # comments ignored).
KEY=VALUE tokens before the program are set in that job's environment (e.g. PROTORL_DEVICE=cpu for a CPU-only job on
a GPU runner), except AFTER=<file>[,<file>...]: the job starts only once those files exist. A job whose dependency
fails in this list fails too; a dependency produced by another runner is waited for (at most --max-wait-hours). A job whose output file exists is skipped, so after a restart the same command picks up where it
stopped; the jobs themselves resume from their own checkpoints (R7, R9, R10). Logs go to
results/lanes/logs/<output stem>.log, each run starting with a header line (time, host, GPU, command).
Before anything starts, every line is checked (the output file ends in a known suffix, the program exists); a
malformed line stops the launch. A job that cannot be started is reported as FAILED and the worker moves on.

GPUs (cluster runs): --gpus takes a comma-separated list of GPU UUIDs (or indices) and --per-gpu the number of jobs
sharing each one; worker w is pinned to GPU w mod len(gpus): its jobs get CUDA_VISIBLE_DEVICES=<that GPU> and
PROTORL_DEVICE=cuda, unless the job line sets PROTORL_DEVICE itself (PROTORL_DEVICE=cpu also hides every GPU).
Stopping: creating the file <jobs file>.stop lets running jobs finish and starts no new one (drain); SIGTERM or
SIGINT to the runner stops new jobs and sends SIGTERM to the running ones, whose outputs then do not exist, so they
rerun (from their checkpoints) at the next launch.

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


def deps_of(extra: dict) -> list[Path]:
    """AFTER=<file>[,<file>...] on a job line: the job starts only once every listed file exists."""
    return [ROOT / p for p in extra.get("AFTER", "").split(",") if p]


def check_jobs(jobs: list[tuple[Path, list[str], dict]]) -> list[str]:
    """Problems that would stop a job from starting, or stop its output file from being recognised."""
    bad, seen = [], set()
    outs = {out for out, _, _ in jobs}
    for out, cmd, extra in jobs:
        rel = out.relative_to(ROOT)
        if out.suffix not in (".json", ".csv", ".md", ".pkl", ".npz", ".txt", ".done"):
            bad.append(f"{rel}: output file has no known suffix (a space in the line?)")
        if not cmd or shutil.which(cmd[0]) is None:
            bad.append(f"{rel}: program not found: {cmd[0] if cmd else '(none)'}")
        if out in seen:
            bad.append(f"{rel}: listed twice")
        for d in deps_of(extra):
            if not d.exists() and d not in outs:
                print(f"note: {rel} waits for {d.relative_to(ROOT)}, produced outside this list (another runner)")
        seen.add(out)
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
    env.update({k: v for k, v in extra.items() if k != "AFTER"})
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
    ap.add_argument("--max-wait-hours", type=float, default=72.0,
                    help="a job waiting for a file from outside this list fails after this long")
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
        n_done = 0
        for out, cmd, extra in jobs:
            lg = log_name(out)
            blocked = any(not d.exists() for d in deps_of(extra))
            state = "done" if out.exists() else ("started" if lg.exists() else ("blocked" if blocked else "waiting"))
            n_done += state == "done"
            last = lg.read_text(errors="replace").strip().splitlines()[-1][:90] if lg.exists() and lg.stat().st_size else ""
            print(f"{state:8s} {out.relative_to(ROOT)}  {last}")
        print(f"{n_done} of {len(jobs)} done")
        return
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    slots = [g for g in gpus for _ in range(args.per_gpu)] if gpus else [None] * args.workers
    stop_file = args.jobs.with_name(args.jobs.name + ".stop")
    LOGS.mkdir(parents=True, exist_ok=True)
    lock, todo = threading.Lock(), [j for j in jobs if not j[0].exists()]
    failed: list[Path] = []
    running: set[subprocess.Popen] = set()
    in_flight: set[Path] = set()                          # outputs of the jobs running now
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

    def take():
        """The first job whose AFTER files all exist; jobs whose dependency failed or can no longer appear are
        reported as failed. Returns a job, "wait" (only blocked jobs left) or None (nothing left)."""
        with lock:
            k = 0
            while k < len(todo):
                out, cmd, extra = todo[k]
                deps = deps_of(extra)
                pending = {o for o, _, _ in todo} | in_flight
                if all(d.exists() for d in deps):
                    in_flight.add(out)
                    return todo.pop(k)
                dead = [d for d in deps if d in outs and (d in failed or (not d.exists() and d not in pending))]
                if not dead and time.time() - t_start > args.max_wait_hours * 3600:
                    dead = [d for d in deps if not d.exists()]          # an outside dependency that never came
                if dead:
                    todo.pop(k)
                    failed.append(out)
                    print(f"{stamp()} FAILED (dependency {dead[0].relative_to(ROOT)} failed or will not appear) "
                          f"{out.relative_to(ROOT)}", flush=True)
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
            out, cmd, extra = job
            t0, where = time.time(), "cpu"
            try:
                env = job_env(extra, gpu, args.threads)
                where = f"gpu {env['CUDA_VISIBLE_DEVICES']}" if env["PROTORL_DEVICE"] != "cpu" else "cpu"
                print(f"{stamp()} start {out.relative_to(ROOT)} on {host} ({where})", flush=True)
                with open(log_name(out), "a") as f:
                    f.write(f"### {stamp()} host {host} {where} :: {shlex.join(cmd)}\n")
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
                if not ok:
                    failed.append(out)
            print(f"{stamp()} {'done' if ok else f'FAILED (exit {rc})'} {out.relative_to(ROOT)} "
                  f"after {(time.time() - t0) / 3600:.2f} h", flush=True)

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
