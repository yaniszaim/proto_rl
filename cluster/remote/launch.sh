#!/usr/bin/env bash
# Start one job runner (scripts/lanes.py) directly on a GPU node, pinned to chosen GPUs (run on the login node):
#   launch.sh <version> <node> <jobs file> <gpu indices, e.g. 0,1,2,3> <jobs per GPU> <name> [--cpu-only N]
# Just before starting, every chosen GPU is checked again: no compute process, < 1 GiB used, < 5% utilisation;
# otherwise nothing starts. Jobs see one GPU each, by UUID (CUDA_VISIBLE_DEVICES), never the default device.
# --cpu-only N starts a CPU runner with N workers instead (no GPU is touched; pass "-" as the GPU list).
# The run is recorded in $PROTORL_BASE/runs/<stamp>-<name>/: worker.pid, hostname.txt, gpu_uuids.txt, version.txt,
# command.txt and runner.log. nohup survives a dropped SSH session, not a node failure; restarting the same command
# skips finished jobs. Do not also submit the same jobs through the scheduler.
source "$(dirname "$0")/common.sh"
[ $# -ge 6 ] || die "usage: launch.sh <version> <node> <jobs file> <gpu indices|-> <jobs per GPU> <name> [--cpu-only N]"
version="$1"; node="$2"; jobs="$3"; gpus="$4"; per_gpu="$5"; name="$6"; cpu_only="${8:-0}"
[ "${7:-}" = "--cpu-only" ] || cpu_only=0
code="$PROTORL_BASE/code/$version"
[ -d "$code" ] || die "no code version $version"
[ -f "$code/$jobs" ] || die "no jobs file $jobs in version $version"
[ -x "$PROTORL_VENV/bin/python" ] || die "no environment at $PROTORL_VENV (run setup_env.sh)"
stamp=$(date +%Y%m%d-%H%M%S)
run="$PROTORL_BASE/runs/$stamp-$name"
mkdir -p "$run"; chmod 700 "$run"
ssh "${SSH_NODE_OPTS[@]}" "$(node_fqdn "$node")" bash -s -- "$code" "$PROTORL_VENV" "$jobs" "$gpus" "$per_gpu" "$run" "$version" "$cpu_only" <<'EOS'
set -euo pipefail
code="$1"; venv="$2"; jobs="$3"; gpus="$4"; per_gpu="$5"; run="$6"; version="$7"; cpu_only="$8"
cd "$code"
"$venv/bin/python" scripts/lanes.py "$jobs" --check >/dev/null || { echo "job list fails --check; nothing started"; exit 1; }
uuids=""
if [ "$cpu_only" = "0" ]; then
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null || true)
  for i in ${gpus//,/ }; do
    read -r uuid used util < <(nvidia-smi -i "$i" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    n_apps=$(echo "$apps" | grep -c "$uuid" || true)
    if [ "$n_apps" -ne 0 ] || [ "$used" -ge 1024 ] || [ "$util" -ge 5 ]; then
      echo "GPU $i on $(hostname) is in use ($n_apps process(es), $used MiB, $util%); nothing started"; exit 1
    fi
    uuids="${uuids:+$uuids,}$uuid"
  done
  gpu_args=(--gpus "$uuids" --per-gpu "$per_gpu")
else
  gpu_args=(--workers "$cpu_only")
fi
hostname > "$run/hostname.txt"; echo "$uuids" > "$run/gpu_uuids.txt"; echo "$version" > "$run/version.txt"
echo "$jobs" > "$run/jobs.txt"
cmd=("$venv/bin/python" -u scripts/lanes.py "$jobs" "${gpu_args[@]}" --threads 1)
printf '%q ' "${cmd[@]}" > "$run/command.txt"; echo >> "$run/command.txt"
nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "${cmd[@]}" > "$run/runner.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$run/worker.pid"
sleep 5
if ps -p "$pid" > /dev/null; then
  echo "started runner pid $pid on $(hostname) in $run"
  echo "GPUs: ${uuids:-none (CPU runner)}"
  tail -n 5 "$run/runner.log"
else
  echo "runner exited at once; its log:"; cat "$run/runner.log"; exit 1
fi
EOS
