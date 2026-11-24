#!/usr/bin/env bash
# The end of a run_all.sh group (started by run_all.sh under nohup; you never need to run it yourself):
#   finish.sh <group dir>
# Waits until every runner of the group has stopped (its log says so; checked every 10 minutes), then grades every
# experiment with whatever finished (scripts/s_final_report.py), and packages results/s1 ... s10 and the report into
# $PROTORL_BASE/exports/<group name>.tar.gz with a SHA256SUMS manifest (no model files). Writes FINISHED in the group
# directory when done.
source "$(dirname "$0")/common.sh"
group="${1:?usage: finish.sh <group dir>}"
name=$(basename "$group")
cd "$PROTORL_BASE/code/$(cat "$group/version.txt")"
while :; do                                   # a runner has stopped when its log says so (no SSH needed)
  alive=0
  for rec in "$group"/runner-*.txt; do
    log="${rec%.txt}.log"
    grep -q "runner finished" "$log" 2>/dev/null || alive=$((alive + 1))
  done
  [ "$alive" -eq 0 ] && break
  echo "$(date '+%F %T') $alive runner(s) still running" >> "$group/finish.log"
  sleep 600
done
echo "$(date '+%F %T') every runner stopped; grading" >> "$group/finish.log"
lists=$(ls "$group"/lists/*.txt)
smoke=(); sfx=""; [ -f "$group/smoke" ] && smoke=(--smoke) && sfx="_smoke"          # a local rehearsal only
OMP_NUM_THREADS=1 "$PROTORL_VENV/bin/python" scripts/s_final_report.py "${smoke[@]}" --lists $lists >> "$group/finish.log" 2>&1 || true
subdirs=()
for d in s1$sfx s2$sfx s3$sfx s5 s6 s7 s8 s9 s10 S_report$sfx; do [ -d "$PROTORL_BASE/results/$d" ] && subdirs+=("$d"); done
bash cluster/remote/export.sh "$name" "${subdirs[@]}" >> "$group/finish.log" 2>&1
cp "$PROTORL_BASE/results/S_report$sfx/REPORT.md" "$group/REPORT.md" 2>/dev/null || true
date '+%F %T' > "$group/FINISHED"
echo "$(date '+%F %T') finished; export: $PROTORL_BASE/exports/$name.tar.gz" >> "$group/finish.log"
