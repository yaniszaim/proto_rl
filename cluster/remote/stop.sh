#!/usr/bin/env bash
# Stop one recorded runner (run on the login node):
#   stop.sh <run name> drain    finish the running jobs, start no new one (creates <jobs file>.stop)
#   stop.sh <run name> now      SIGTERM to the runner, which passes it to its running jobs (they rerun next launch)
# The PID is checked first, on the runner's own node: it must be alive, belong to $USER and be scripts/lanes.py.
# Nothing else is ever signalled.
source "$(dirname "$0")/common.sh"
r="${1:?usage: stop.sh <run name> drain|now}"; mode="${2:?drain or now}"
d=$(ls -d "$PROTORL_BASE"/runs/*"$r"* 2>/dev/null | tail -1); [ -d "$d" ] || die "no run $r"
host=$(cat "$d/hostname.txt"); pid=$(cat "$d/worker.pid"); version=$(cat "$d/version.txt"); jobs=$(cat "$d/jobs.txt")
case "$mode" in
  drain) touch "$PROTORL_BASE/code/$version/$jobs.stop"; echo "drain requested: $jobs.stop created" ;;
  now) ssh "${SSH_NODE_OPTS[@]}" "$(node_fqdn "${host%%.*}")" bash -s -- "$pid" <<'EOS'
set -euo pipefail
pid="$1"
line=$(ps -p "$pid" -o user=,args= 2>/dev/null) || { echo "pid $pid is not running"; exit 0; }
case "$line" in
  "$USER "*scripts/lanes.py*) kill -TERM "$pid"; echo "SIGTERM sent to runner $pid on $(hostname)" ;;
  *) echo "pid $pid is not our runner ($line); nothing signalled"; exit 1 ;;
esac
sleep 10; pgrep -P "$pid" >/dev/null && echo "children still exiting:" && ps --ppid "$pid" -o pid,etime,args || echo "no children left"
EOS
  ;;
  *) die "mode must be drain or now" ;;
esac
