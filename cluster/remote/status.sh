#!/usr/bin/env bash
# The state of every recorded runner, or of the named ones (run on the login node):
#   status.sh [run name ...]
# For each run: host, PID and whether it is alive (checked on its own node), jobs done out of listed, the last lines
# of its log, failures so far, and the GPU memory held by its jobs. A finished runner is not proof of success: the
# outputs are validated by each experiment's own --check/--grade step.
source "$(dirname "$0")/common.sh"
cd "$PROTORL_BASE/runs" 2>/dev/null || die "no runs yet"
runs=("$@"); [ ${#runs[@]} -eq 0 ] && runs=($(ls -1 | sort))
for r in "${runs[@]}"; do
  d="$PROTORL_BASE/runs/$r"; [ -d "$d" ] || d=$(ls -d "$PROTORL_BASE"/runs/*"$r"* 2>/dev/null | tail -1)
  [ -d "$d" ] || { echo "no run $r"; continue; }
  host=$(cat "$d/hostname.txt" 2>/dev/null || echo "?"); pid=$(cat "$d/worker.pid" 2>/dev/null || echo "?")
  version=$(cat "$d/version.txt"); jobs=$(cat "$d/jobs.txt")
  alive=$(ssh "${SSH_NODE_OPTS[@]}" "$(node_fqdn "${host%%.*}")" "ps -p $pid -o etime= 2>/dev/null" || true)
  echo "=== $(basename "$d")  host ${host%%.*}  pid $pid  $( [ -n "$alive" ] && echo "RUNNING (${alive// /})" || echo "not running")"
  (cd "$PROTORL_BASE/code/$version" && "$PROTORL_VENV/bin/python" scripts/lanes.py "$jobs" --status | tail -1)
  echo "    failed so far: $(grep -c FAILED "$d/runner.log" || true)"
  tail -n 3 "$d/runner.log" | sed 's/^/    /'
done
