#!/usr/bin/env bash
# Stop one recorded runner. Run it yourself anywhere on CBS, from inside a snapshot:
#   bash cluster/remote/stop.sh <run name> drain    finish the running jobs, start no new one (creates <jobs file>.stop)
#   bash cluster/remote/stop.sh <run name> now      SIGTERM to the runner, which passes it to its running jobs
#                                                   (they rerun from scratch at the next launch)
# The PID is checked first, on the runner's own node: it must be alive, yours, and scripts/lanes.py. Nothing else is
# ever signalled.
source "$(dirname "$0")/common.sh"
r="${1:?usage: stop.sh <run name> drain|now}"; mode="${2:?drain or now}"
d=$(ls -d "$PROTORL_BASE"/runs/*"$r"* 2>/dev/null | tail -1); [ -n "$d" ] && [ -d "$d" ] || die "no run $r"
if ls "$d"/runner-*.txt >/dev/null 2>&1; then                # a run_all.sh group: every runner in it
  for rec in "$d"/runner-*.txt; do
    read -r node pid kind list < "$rec"
    if [ "$mode" = drain ]; then
      touch "$list.stop"; echo "drain requested for the $kind runner on $node"
    elif [ "$mode" = now ]; then
      on_node "$node" bash -s -- "$pid" <<'EOS'
pid="$1"
line=$(ps -p "$pid" -o user=,args= 2>/dev/null) || { echo "pid $pid is not running"; exit 0; }
case "$line" in
  "$USER "*scripts/lanes.py*) kill -TERM "$pid"; echo "SIGTERM sent to runner $pid on $(hostname)" ;;
  *) echo "pid $pid is not our runner ($line); nothing signalled" ;;
esac
EOS
    else
      die "mode must be drain or now"
    fi
  done
  echo "the finishing step still grades and exports what finished, once every runner has stopped"
  exit 0
fi
host=$(cat "$d/hostname.txt"); pid=$(cat "$d/worker.pid"); version=$(cat "$d/version.txt"); jobs=$(cat "$d/jobs.txt")
case "$mode" in
  drain) touch "$PROTORL_BASE/code/$version/$jobs.stop"; echo "drain requested: $jobs.stop created" ;;
  now) on_node "$host" bash -s -- "$pid" <<'EOS'
set -euo pipefail
pid="$1"
line=$(ps -p "$pid" -o user=,args= 2>/dev/null) || { echo "pid $pid is not running"; exit 0; }
case "$line" in
  "$USER "*scripts/lanes.py*) kill -TERM "$pid"; echo "SIGTERM sent to runner $pid on $(hostname)" ;;
  *) echo "pid $pid is not our runner ($line); nothing signalled"; exit 1 ;;
esac
sleep 10
if pgrep -P "$pid" >/dev/null; then echo "children still exiting:"; ps --ppid "$pid" -o pid,etime,args; else echo "no children left"; fi
EOS
  ;;
  *) die "mode must be drain or now" ;;
esac
