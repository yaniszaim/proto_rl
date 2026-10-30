#!/usr/bin/env python
"""Experiment queue: runs the plan's jobs one after another on this laptop, for weeks if needed.

Jobs live in configs/queue/jobs.yaml (re-read every minute, so jobs can be appended while the queue runs). Each job
is a command that is itself resumable (finished runs are kept on disk), so stopping costs at most the runs in progress.

  - By default runs only on AC power: after 5 minutes on battery the running job is stopped and put back in the queue;
    it restarts when power returns. `battery on` lets jobs keep running on battery (`battery off` restores the rule). The runner keeps the Mac awake with caffeinate (see scripts/queue_agent.sh for
    running it as a login agent that survives restarts, and for running with the lid closed).
  - A job is done when it exits with code 0 and its marker file exists. Failures are retried up to 3 times.
  - MuJoCo's repeated compiler warnings are filtered out of the job logs.
  - Notifies (macOS notification + results/queue/events.log) when a job finishes or fails.

Usage:  python scripts/experiment_queue.py status          what is done, running and waiting, with an estimate of time left
        python scripts/experiment_queue.py run             run the queue in the foreground (normally started by the login agent)
        python scripts/experiment_queue.py pause | resume  stop starting new jobs (the current one finishes) / start again
        python scripts/experiment_queue.py stop            stop the current job now and pause (it restarts on resume)
        python scripts/experiment_queue.py workers N       parallel workers per job (default 5)
        python scripts/experiment_queue.py retry JOB       re-queue a failed job
        python scripts/experiment_queue.py battery on|off  keep running on battery, or AC only (default)
        python scripts/experiment_queue.py log JOB [N]     last N lines of a job's log
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
JOBS = Path(os.environ.get("PROTORL_QUEUE_JOBS", ROOT / "configs" / "queue" / "jobs.yaml"))
QDIR = Path(os.environ.get("PROTORL_QUEUE_DIR", ROOT / "results" / "queue"))
_t = lambda name, default: int(os.environ.get(f"PROTORL_QUEUE_{name}", default))      # overridable for tests
BATTERY_GRACE, POLL, IDLE_POLL, MAX_ATTEMPTS, COOLDOWN = _t("GRACE", 300), _t("POLL", 30), _t("IDLE", 120), 3, _t("COOLDOWN", 600)
NOISE = ("settotalmass",)


# ------------------------------------------------------------------ small helpers
def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def on_ac() -> bool:
    """True when jobs may run: on AC power, or always once running on battery is allowed (`battery on`)."""
    if os.environ.get("PROTORL_QUEUE_IGNORE_POWER") == "1":     # tests only
        return True
    if settings().get("run_on_battery"):                         # re-read at every check: takes effect within a poll
        return True
    try:
        out = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, timeout=20).stdout
        return "AC Power" in out.splitlines()[0]
    except Exception:
        return True                                     # if pmset fails, do not block the queue


def notify(msg: str) -> None:
    with open(QDIR / "events.log", "a") as f:
        f.write(f"[{now()}] {msg}\n")
    try:
        subprocess.run(["/usr/bin/osascript", "-e", f'display notification {json.dumps(msg)} with title "ProtoRL queue"'],
                       capture_output=True, timeout=20)
    except Exception:
        pass


def load_jobs() -> list[dict]:
    return yaml.safe_load(JOBS.read_text())["jobs"]


def load_state() -> dict:
    p = QDIR / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(state: dict) -> None:
    tmp = QDIR / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(QDIR / "state.json")


def settings() -> dict:
    p = QDIR / "settings.json"
    return {"workers": 5, **(json.loads(p.read_text()) if p.exists() else {})}


def marker_ok(job: dict) -> bool:
    m = job.get("marker")
    return m is None or (ROOT / m).exists()


def job_status(job: dict, state: dict) -> str:
    """done: finished with its marker present (also when the marker was produced before the queue existed)."""
    s = state.get(job["id"], {}).get("status", "pending")
    if s not in ("running", "failed") and job.get("marker") and marker_ok(job):
        return "done"
    if s == "done":
        return "done" if marker_ok(job) else "pending"
    return s


# ------------------------------------------------------------------ the runner
class Runner:
    def __init__(self):
        QDIR.mkdir(parents=True, exist_ok=True)
        (QDIR / "logs").mkdir(exist_ok=True)
        self.proc = None
        self.current = None
        self.battery_since = None

    def next_job(self, jobs, state):
        done = {j["id"] for j in jobs if job_status(j, state) == "done"}
        for j in jobs:
            if not j.get("enabled", True) or j["id"] in done:
                continue
            s = state.get(j["id"], {})
            if s.get("status") == "failed" and s.get("attempts", 0) >= MAX_ATTEMPTS:
                continue
            if s.get("status") == "failed" and time.time() - s.get("ended", 0) < COOLDOWN:
                continue
            if all(d in done for d in j.get("after", [])):
                return j
        return None

    def launch(self, job, state):
        workers = settings()["workers"]
        cmd = [c.replace("{workers}", str(workers)).replace("{python}", sys.executable) for c in job["cmd"]]
        env = {**os.environ, "PYTHONUNBUFFERED": "1", **{k: str(v) for k, v in job.get("env", {}).items()}}
        log = open(QDIR / "logs" / f"{job['id']}.log", "a")
        log.write(f"\n===== [{now()}] start: {shlex.join(cmd)} (env {job.get('env', {})})\n")
        log.flush()
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.PIPE, text=True,
                                     start_new_session=True)
        threading.Thread(target=self._filter, args=(self.proc.stderr, log), daemon=True).start()
        self.current, self.log = job, log
        s = state.setdefault(job["id"], {})
        s.update(status="running", started=time.time(), attempts=s.get("attempts", 0), workers=workers)
        save_state(state)
        notify(f"started {job['id']}: {job.get('title', '')}")

    @staticmethod
    def _filter(stream, log):
        for line in stream:
            if line.strip() and not any(n in line for n in NOISE):
                log.write(line)
                log.flush()

    def kill(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                for _ in range(30):
                    if self.proc.poll() is not None:
                        break
                    time.sleep(1)
                if self.proc.poll() is None:
                    os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def finish(self, state, requeue=False, reason=""):
        job, s = self.current, state[self.current["id"]]
        rc = self.proc.wait()
        s["ended"], s["last_rc"] = time.time(), rc
        if requeue:
            s["status"] = "pending"
            self.log.write(f"===== [{now()}] stopped ({reason}); will restart\n")
        elif rc == 0 and marker_ok(job):
            s["status"] = "done"
            s["hours"] = round((s["ended"] - s["started"]) / 3600, 2)
            notify(f"finished {job['id']} in {s['hours']:.1f} h")
        else:
            s["attempts"] = s.get("attempts", 0) + 1
            s["status"] = "failed"
            notify(f"FAILED {job['id']} (exit {rc}, attempt {s['attempts']}/{MAX_ATTEMPTS}); see results/queue/logs/{job['id']}.log")
        self.log.close()
        save_state(state)
        self.proc = self.current = None

    def run(self):
        lock = open(QDIR / "runner.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("another queue runner is already active; nothing to do")
            return
        lock.write(str(os.getpid()))
        lock.flush()
        signal.signal(signal.SIGTERM, lambda *_: (self.kill(), sys.exit(0)))
        notify("queue runner started")
        idle_noted = False
        while True:
            state = load_state()
            if self.current is not None:                # a job is running: watch it
                time.sleep(POLL)
                state = load_state()
                if (QDIR / "STOP").exists():
                    (QDIR / "STOP").unlink()
                    self.kill()
                    self.finish(state, requeue=True, reason="stop requested")
                    continue
                if not on_ac():
                    self.battery_since = self.battery_since or time.time()
                    if time.time() - self.battery_since > BATTERY_GRACE:
                        self.kill()
                        self.finish(state, requeue=True, reason="on battery for 5 minutes")
                        notify("on battery: queue paused until power returns")
                    continue
                self.battery_since = None
                if self.proc.poll() is not None:
                    self.finish(state)
                continue
            if (QDIR / "PAUSE").exists() or not on_ac():
                time.sleep(IDLE_POLL)
                continue
            try:
                jobs = load_jobs()
            except Exception as e:                      # a half-written jobs file: try again shortly
                print(f"[{now()}] cannot read jobs file: {e}", flush=True)
                time.sleep(IDLE_POLL)
                continue
            job = self.next_job(jobs, state)
            if job is None:
                if not idle_noted:
                    notify("queue idle: no runnable job")
                    idle_noted = True
                time.sleep(IDLE_POLL)
                continue
            idle_noted = False
            self.launch(job, state)


# ------------------------------------------------------------------ commands
def cmd_status():
    jobs, state, st = load_jobs(), load_state(), settings()
    lockf = QDIR / "runner.lock"
    alive = False
    if lockf.exists():
        try:
            with open(lockf) as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
        except BlockingIOError:
            alive = True
    flags = [n for n in ("PAUSE",) if (QDIR / n).exists()]
    print(f"Runner: {'active' if alive else 'NOT running'}   power: {'AC' if on_ac() else 'battery'}   "
          f"workers per job: {st['workers']}" + (f"   flags: {', '.join(flags)}" if flags else ""))
    print(f"{'job':<26}{'status':<10}{'tries':<7}{'hours':<8}{'est. CPU-h':<11}title")
    left = 0.0
    for j in jobs:
        s = state.get(j["id"], {})
        status = job_status(j, state) if j.get("enabled", True) else "disabled"
        hours = s.get("hours", "")
        if status == "running":
            hours = f"{(time.time() - s['started']) / 3600:.1f}"
        if status in ("pending", "running", "failed") and j.get("enabled", True):
            left += j.get("cpu_hours", 0)
        print(f"{j['id']:<26}{status:<10}{s.get('attempts', 0):<7}{str(hours):<8}{j.get('cpu_hours', ''):<11}{j.get('title', '')}")
    eta = left / max(1, st["workers"]) * 1.15
    power = "on AC or battery" if st.get("run_on_battery") else "while on AC power"
    print(f"\nRemaining estimate: about {left:.0f} CPU-hours, roughly {eta:.0f} hours ({eta / 24:.1f} days) at "
          f"{st['workers']} workers, {power}.")
    run = [j for j in jobs if state.get(j["id"], {}).get("status") == "running"]
    if run:
        print(f"\nLast lines of {run[0]['id']}:")
        cmd_log(run[0]["id"], 6)


def cmd_log(job_id: str, n: int = 30):
    p = QDIR / "logs" / f"{job_id}.log"
    if not p.exists():
        print("no log yet")
        return
    lines = [l for l in p.read_text(errors="replace").splitlines() if l.strip()]
    print("\n".join(lines[-n:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "status", "pause", "resume", "stop", "workers", "retry", "log", "battery"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("n", nargs="?", type=int, default=30)
    a = ap.parse_args()
    QDIR.mkdir(parents=True, exist_ok=True)
    if a.command == "run":
        Runner().run()
    elif a.command == "status":
        cmd_status()
    elif a.command == "pause":
        (QDIR / "PAUSE").touch()
        print("paused: the current job finishes, no new job starts (python scripts/experiment_queue.py resume)")
    elif a.command == "resume":
        (QDIR / "PAUSE").unlink(missing_ok=True)
        print("resumed")
    elif a.command == "stop":
        (QDIR / "PAUSE").touch()
        (QDIR / "STOP").touch()
        print("stopping the current job within a minute; it restarts after: python scripts/experiment_queue.py resume")
    elif a.command == "workers":
        n = int(a.arg)
        (QDIR / "settings.json").write_text(json.dumps({**settings(), "workers": n}))
        print(f"workers per job set to {n} (applies from the next job)")
    elif a.command == "battery":
        on = (a.arg or "").lower() in ("on", "yes", "1", "true")
        (QDIR / "settings.json").write_text(json.dumps({**settings(), "run_on_battery": on}))
        print("jobs keep running on battery" if on else "jobs run on AC power only (paused after 5 minutes on battery)")
    elif a.command == "retry":
        state = load_state()
        state.setdefault(a.arg, {}).update(status="pending", attempts=0)
        save_state(state)
        print(f"{a.arg} re-queued")
    elif a.command == "log":
        cmd_log(a.arg, a.n)


if __name__ == "__main__":
    main()
