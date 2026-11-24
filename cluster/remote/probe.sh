#!/usr/bin/env bash
# What is free right now on the GPU nodes. Run it yourself on the login node (or any node), from inside a snapshot:
#   bash cluster/remote/probe.sh [node ...]        default: researchgpu04 researchgpu05; "all" for every GPU node
# A snapshot, not a reservation: launch.sh checks again just before it starts anything.
# Per node: cores, load, memory, driver; per GPU: index, state, model, memory used/total, utilisation, UUID, and each
# compute process on it with its owner. FREE means < 1 GiB used, < 5% utilisation and no compute process.
source "$(dirname "$0")/common.sh"
nodes=("$@")
[ ${#nodes[@]} -eq 0 ] && read -r -a nodes <<< "$GPU_NODES_DEFAULT"
[ "${nodes[0]}" = "all" ] && read -r -a nodes <<< "$ALL_GPU_NODES"
for node in "${nodes[@]}"; do
  echo "================ $node ================"
  on_node "$node" bash -s <<'EOS' || echo "  (unreachable)"
set -u
echo "host $(hostname)  cores $(nproc)  load $(cut -d" " -f1-3 /proc/loadavg)  mem $(free -g | awk "/Mem:/{print \$3\"G used of \"\$2\"G\"}")"
echo "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)  $(nvidia-smi | grep -o "CUDA Version: [0-9.]*")"
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits |
while IFS=, read -r idx uuid name used total util; do
  uuid=$(echo $uuid); used=$(echo $used); util=$(echo $util); n_apps=$(echo "$apps" | grep -c "$uuid" || true)
  state=BUSY; [ "$used" -lt 1024 ] && [ "$util" -lt 5 ] && [ "$n_apps" -eq 0 ] && state=FREE
  printf "  gpu %s %-5s %-28s %6s/%6s MiB  util %3s%%  %s\n" "$idx" "$state" "$(echo $name)" "$used" "$(echo $total)" "$util" "$uuid"
  echo "$apps" | grep "$uuid" | while IFS=, read -r _ pid mem; do
    pid=$(echo $pid); echo "        pid $pid  $(echo $mem) MiB  $(ps -o user=,etime=,args= -p "$pid" 2>/dev/null | cut -c1-110)"
  done
done
EOS
done
echo "================ scheduler ================"
(qconf -srqs queueThrottle 2>/dev/null | grep -v "^ *$" | head -20) || echo "  (qconf not available)"
(qstat -u "$USER" 2>/dev/null | head -20) || true
