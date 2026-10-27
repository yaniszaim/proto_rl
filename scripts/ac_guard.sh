#!/bin/bash
# Applies the experiment queue's power rule to jobs started outside the queue (development runs launched as
# `python scripts/<name>.py ...`): after 5 minutes on battery they are paused (SIGSTOP, with their worker processes);
# when AC power returns they continue (SIGCONT). Nothing is lost: a paused process resumes where it stopped.
# Queue jobs are not touched (the queue stops and restarts them itself; they run as /opt/anaconda3/bin/python ...).
#
# Usage:  nohup scripts/ac_guard.sh > results/queue/ac_guard.log 2>&1 &
GRACE=${AC_GUARD_GRACE:-300}
POLL=${AC_GUARD_POLL:-30}
since=""
paused=${AC_GUARD_PAUSED:-0}              # 1 when starting after a manual pause

tree() {                                           # the development jobs and their worker processes
  for p in $(pgrep -f "^python scripts/[a-z0-9_]+\.py"); do
    echo "$p"
    pgrep -P "$p"
  done
}

while true; do
  if pmset -g batt | head -1 | grep -q "AC Power"; then
    since=""
    if [ "$paused" = 1 ]; then
      pids=$(tree)
      [ -n "$pids" ] && kill -CONT $pids 2>/dev/null
      echo "[$(date '+%F %T')] AC power: resumed $(echo $pids | wc -w | tr -d ' ') processes"
      paused=0
    fi
  else
    [ -z "$since" ] && since=$(date +%s)
    if [ $(( $(date +%s) - since )) -ge "$GRACE" ]; then
      pids=$(tree)
      if [ -n "$pids" ]; then
        kill -STOP $pids 2>/dev/null
        [ "$paused" = 0 ] && echo "[$(date '+%F %T')] on battery for ${GRACE}s: paused $(echo $pids | wc -w | tr -d ' ') processes"
      fi
      paused=1                                     # re-applied every poll, so jobs started meanwhile are paused too
    fi
  fi
  sleep "$POLL"
done
