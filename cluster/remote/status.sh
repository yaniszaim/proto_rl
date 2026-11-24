#!/usr/bin/env bash
# The state of every recorded runner, or of the named ones. Run it yourself anywhere on CBS, from inside a snapshot:
#   bash cluster/remote/status.sh [run name ...]
# For each run: host, PID and whether it is alive (checked on its own node), jobs done out of listed, failures so far,
# and the last lines of its log. A finished runner is not proof of success: each experiment's own summary or grading
# step validates its outputs.
source "$(dirname "$0")/common.sh"
[ -d "$PROTORL_BASE/runs" ] || die "no runs yet"
cd "$PROTORL_BASE/runs"
runs=("$@"); [ ${#runs[@]} -eq 0 ] && runs=($(ls -1 | sort))
for r in "${runs[@]}"; do
  d=$(ls -d "$PROTORL_BASE"/runs/*"$r"* 2>/dev/null | tail -1); [ -n "$d" ] && [ -d "$d" ] || { echo "no run $r"; continue; }
  if ls "$d"/runner-*.txt >/dev/null 2>&1; then              # a run_all.sh group: several runners
    version=$(cat "$d/version.txt")
    echo "=== $(basename "$d")  $( [ -f "$d/FINISHED" ] && echo "FINISHED $(cat "$d/FINISHED")" || echo "in progress")"
    for rec in "$d"/runner-*.txt; do
      read -r node pid kind list < "$rec"
      state=$(grep -q "runner finished" "${rec%.txt}.log" 2>/dev/null && echo "finished" || echo "running")
      prog=$(cd "$PROTORL_BASE/code/$version" && "$PROTORL_VENV/bin/python" scripts/lanes.py "$list" --status 2>/dev/null | tail -1)
      echo "    $(short_name "$node") $kind runner (pid $pid) $state: $prog"
    done
    tail -n 2 "$d/finish.log" 2>/dev/null | sed 's/^/    finish: /'
    continue
  fi
  host=$(cat "$d/hostname.txt" 2>/dev/null || echo "?"); pid=$(cat "$d/worker.pid" 2>/dev/null || echo "?")
  version=$(cat "$d/version.txt"); jobs=$(cat "$d/jobs.txt")
  alive=$(on_node "$host" ps -p "$pid" -o etime= 2>/dev/null || true)
  echo "=== $(basename "$d")  host $(short_name "$host")  pid $pid  $( [ -n "$alive" ] && echo "RUNNING (${alive// /})" || echo "not running")"
  (cd "$PROTORL_BASE/code/$version" && "$PROTORL_VENV/bin/python" scripts/lanes.py "$jobs" --status 2>/dev/null | tail -1 | sed 's/^/    /')
  echo "    failed so far: $(grep -c FAILED "$d/runner.log" || true)"
  tail -n 3 "$d/runner.log" | sed 's/^/    /'
done
