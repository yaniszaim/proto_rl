#!/usr/bin/env bash
# Start the whole S1-S10 run with one command, on the login node, from inside the uploaded snapshot:
#   bash cluster/remote/run_all.sh [--nodes "researchgpu04 researchgpu05"] [--allow-a100] [--per-gpu K] [--dry-run]
# 1. builds the Python environment if it is missing (setup_env.sh);
# 2. finds the free GPUs (no process, < 1 GiB used, < 5% busy) and free cores on each node; by default only the A40
#    nodes researchgpu04/05 (--allow-a100 adds the FREE GPUs of 06/07);
# 3. measures, on one free GPU, how many jobs can share a GPU (scripts/gpu_bench.py; or --per-gpu K);
# 4. splits configs/lanes/S_gpu.txt and S_cpu.txt across the nodes and starts, on each node, one GPU runner (each job
#    pinned to one GPU by UUID) and one CPU runner, under nohup, with one retry per failed job;
# 5. starts finish.sh, which waits for every runner, grades everything and writes the export
#    $PROTORL_BASE/exports/<group>.tar.gz (download it on the Mac with cluster/download.sh <group>).
# The run is recorded in $PROTORL_BASE/runs/<stamp>-S_all/ (lists, runner PIDs, logs, finish.log, FINISHED, REPORT.md).
# Relaunching later (same snapshot) skips every finished job. Nothing goes through the scheduler.
source "$(dirname "$0")/common.sh"
nodes="$GPU_NODES_DEFAULT"; allow_a100=0; per_gpu=""; dry=0; lists=S
while [ $# -gt 0 ]; do
  case "$1" in
    --nodes) nodes="$2"; shift 2 ;; --allow-a100) allow_a100=1; shift ;;
    --per-gpu) per_gpu="$2"; shift 2 ;; --dry-run) dry=1; shift ;;
    --lists) [ "$2" = smoke ] && lists=S_smoke; shift 2 ;;        # smoke: a local rehearsal of the pipeline only
    *) die "unknown option $1" ;;
  esac
done
[ "$allow_a100" = 1 ] && nodes="$nodes researchgpu06 researchgpu07"
version=$(this_version); code="$PROTORL_BASE/code/$version"; cd "$code"
[ -x "$PROTORL_VENV/bin/python" ] || bash cluster/remote/setup_env.sh
gl=configs/lanes/S_gpu.txt; cl=configs/lanes/S_cpu.txt
[ "$lists" = S_smoke ] && gl=configs/lanes/S_gpu_smoke.txt && cl=configs/lanes/S_cpu_smoke.txt
"$PROTORL_VENV/bin/python" scripts/lanes.py "$gl" --check >/dev/null || die "$gl fails --check"
"$PROTORL_VENV/bin/python" scripts/lanes.py "$cl" --check >/dev/null || die "$cl fails --check"

# ---------------------------------------------------------------- what is free on each node
# parallel arrays (no associative arrays: they need bash 4): node, free GPUs, their UUIDs, free cores
NODE=(); NG=(); UU=(); CO=()
for node in $nodes; do
  info=$(on_node "$node" bash -s 2>/dev/null <<'EOS'
cores=$(nproc 2>/dev/null || sysctl -n hw.ncpu); load=$(cut -d" " -f1 /proc/loadavg 2>/dev/null || echo 0)
apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null || true)
free=""
while IFS=, read -r idx uuid used util; do
  uuid=$(echo $uuid); used=$(echo $used); util=$(echo $util)
  n=$(echo "$apps" | grep -c "$uuid" || true)
  if [ "$used" -lt 1024 ] && [ "$util" -lt 5 ] && [ "$n" -eq 0 ]; then free="${free:+$free,}$uuid"; fi
done < <(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
echo "$cores $load ${free:--}"
EOS
) || { echo "$node: unreachable, skipped"; continue; }
  read -r cores load free <<< "$info"
  [ "$free" = "-" ] && free=""
  ncore=$(( cores - ${load%.*} ))
  if [ -n "$free" ]; then ng=$(echo "$free" | tr ',' '\n' | wc -l | tr -d ' '); else ng=0; fi
  echo "$node: $cores cores (about $ncore free), $ng free GPU(s)"
  if [ "$ncore" -gt 4 ]; then NODE+=("$node"); NG+=("$ng"); UU+=("$free"); CO+=("$ncore"); fi
done
[ ${#NODE[@]} -gt 0 ] || die "no node with free cores; nothing started"
GI=(); for i in "${!NODE[@]}"; do [ "${NG[$i]}" -gt 0 ] && GI+=("$i"); done        # indices of nodes with free GPUs
[ ${#GI[@]} -gt 0 ] || die "no free GPU on ${NODE[*]}; nothing started (try again later, or --allow-a100)"

# ---------------------------------------------------------------- how many jobs share a GPU
if [ -z "$per_gpu" ]; then
  first=${NODE[${GI[0]}]}; uuid=${UU[${GI[0]}]%%,*}
  echo "measuring GPU sharing on $first ($uuid), about a minute"
  bench=$(on_node "$first" bash -s -- "$code" "$PROTORL_VENV" "$uuid" <<'EOS' 2>/dev/null
cd "$1" && CUDA_VISIBLE_DEVICES="$3" OMP_NUM_THREADS=1 "$2/bin/python" scripts/gpu_bench.py --quick \
  --out "results/s9/gpu_bench_$(hostname -s).json" | tail -60
EOS
) || true
  per_gpu=$("$PROTORL_VENV/bin/python" - "$bench" <<'EOF'
import json, re, sys
txt = sys.argv[1]
try:
    res = json.loads(txt[txt.index("{"):])
    rates = {int(k): v for k, v in res["shared_td3_updates_per_s"].items()}
    k = 1
    for kk in (2, 4, 8):
        if rates.get(kk, 0) >= 1.25 * rates.get(k, 1e9):
            k = kk
    print(min(max(k, 2), 6))
except Exception:
    print(3)
EOF
)
fi
echo "jobs per GPU: $per_gpu"

# ---------------------------------------------------------------- split the lists, start the runners
group="$PROTORL_BASE/runs/$(date +%Y%m%d-%H%M%S)-S_all"
mkdir -p "$group/lists"; chmod 700 "$group"; echo "$version" > "$group/version.txt"
[ "$lists" = S_smoke ] && touch "$group/smoke"
split() {  # split <list> <prefix> <weight> ...: job lines dealt in turn to the parts, in proportion to the weights
  local list="$1" prefix="$2"; shift 2
  awk -v w="$*" -v p="$prefix" 'BEGIN { n = split(w, W, " "); m = 0
      for (j = 1; j <= n; j++) for (k = 0; k < W[j]; k++) C[m++] = j - 1; i = 0 }
    /^#/ || /^$/ { next } { print > (p "." C[i % m] ".txt"); i++ }' "$list"
}
# GPU jobs in proportion to each node's free GPUs (a 7-GPU node gets 7 of every 8 jobs); CPU jobs evenly
split "$gl" "$group/lists/S_gpu" $(for i in "${GI[@]}"; do printf '%s ' "${NG[$i]}"; done)
split "$cl" "$group/lists/S_cpu" $(for i in "${!NODE[@]}"; do printf '1 '; done)
echo "plan: GPU runners on $(for i in "${GI[@]}"; do printf '%s ' "${NODE[$i]}"; done)($per_gpu jobs per GPU), CPU runners on ${NODE[*]}; group $group"
[ "$dry" = 1 ] && { echo "dry run: nothing started"; exit 0; }
start_runner() {  # start_runner <node> <list> <kind> <lanes args...>
  local node="$1" list="$2" kind="$3"; shift 3
  local pid
  local log="$group/runner-$(short_name "$node")-$kind.log"
  pid=$(on_node "$node" bash -s -- "$code" "$PROTORL_VENV" "$PROTORL_BASE" "$list" "$log" "$kind" "$@" <<'EOS'
code="$1"; venv="$2"; base="$3"; list="$4"; log="$5"; kind="$6"; shift 6
cd "$code"
nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HOME="$base/hf_cache" HF_HUB_OFFLINE=1 USE_TF=0 \
  "$venv/bin/python" -u scripts/lanes.py "$list" --threads 1 --retries 1 --max-wait-hours 240 "$@" \
  > "$log" 2>&1 < /dev/null &
echo $!
EOS
)
  echo "$node $pid $kind $list" > "$group/runner-$(short_name "$node")-$kind.txt"
  echo "  $node: $kind runner pid $pid"
}
p=0
for i in "${GI[@]}"; do
  start_runner "${NODE[$i]}" "$group/lists/S_gpu.$p.txt" gpu --gpus "${UU[$i]}" --per-gpu "$per_gpu"
  p=$((p + 1))
done
for i in "${!NODE[@]}"; do
  slots=$(( ${NG[$i]} * per_gpu ))
  w=$(( ${CO[$i]} - slots - 2 )); [ "$w" -gt 24 ] && w=24; [ "$w" -lt 4 ] && w=4
  start_runner "${NODE[$i]}" "$group/lists/S_cpu.$i.txt" cpu --workers "$w"
done
on_node "${NODE[0]}" bash -s -- "$code" "$group" <<'EOS'
cd "$1" || exit 1
# only the nohup command goes to the background, with its own redirections: nothing keeps this SSH session open
nohup bash cluster/remote/finish.sh "$2" > "$2/finish.out" 2>&1 < /dev/null &
EOS
cat <<EOF

Started. Nothing else is needed until it finishes (about 1-3 days, depending on what else runs on the nodes).
  Progress (optional):  bash cluster/remote/status.sh
  Finished when:        $group/FINISHED exists (the report is $group/REPORT.md)
  Then, on the Mac:     cluster/download.sh $(basename "$group")
EOF
