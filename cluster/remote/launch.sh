#!/usr/bin/env bash
# Start one job runner (scripts/lanes.py) on THIS GPU node. Run it yourself, logged into the GPU node, from inside a
# code snapshot:
#   bash cluster/remote/launch.sh <jobs file> <gpu indices, e.g. 0,1,2,3> <jobs per GPU> <name>
#   bash cluster/remote/launch.sh <jobs file> --cpu <workers> <name>        (CPU runner: no GPU is touched)
# Just before starting, every chosen GPU is checked again (no compute process, < 1 GiB used, < 5% utilisation);
# otherwise nothing starts. Each job sees only its own GPU, by UUID (CUDA_VISIBLE_DEVICES), never the default device.
# The run is recorded in $PROTORL_BASE/runs/<stamp>-<name>/: worker.pid, hostname.txt, gpu_uuids.txt, version.txt,
# jobs.txt, command.txt and runner.log. nohup survives a dropped SSH session, not a node failure; launching the same
# list again skips finished jobs. Do not also submit the same jobs through the scheduler.
source "$(dirname "$0")/common.sh"
[ $# -eq 4 ] || die "usage: launch.sh <jobs file> <gpu indices> <jobs per GPU> <name>  |  launch.sh <jobs file> --cpu <workers> <name>"
jobs="$1"; name="$4"
version=$(this_version)
code="$PROTORL_BASE/code/$version"
cd "$code"
[ -f "$jobs" ] || die "no jobs file $jobs in $code"
[ -x "$PROTORL_VENV/bin/python" ] || die "no environment at $PROTORL_VENV (run cluster/remote/setup_env.sh)"
"$PROTORL_VENV/bin/python" scripts/lanes.py "$jobs" --check >/dev/null || die "the job list fails --check; nothing started"
uuids=""
if [ "$2" = "--cpu" ]; then
  runner_args=(--workers "$3")
else
  command -v nvidia-smi >/dev/null || die "no nvidia-smi here: run this on a GPU node"
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null || true)
  for i in ${2//,/ }; do
    read -r uuid used util < <(nvidia-smi -i "$i" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
    n_apps=$(echo "$apps" | grep -c "$uuid" || true)
    if [ "$n_apps" -ne 0 ] || [ "$used" -ge 1024 ] || [ "$util" -ge 5 ]; then
      die "GPU $i on $(hostname) is in use ($n_apps process(es), $used MiB, $util%); nothing started"
    fi
    uuids="${uuids:+$uuids,}$uuid"
  done
  runner_args=(--gpus "$uuids" --per-gpu "$3")
fi
run="$PROTORL_BASE/runs/$(date +%Y%m%d-%H%M%S)-$name"
mkdir -p "$run"; chmod 700 "$run"
hostname > "$run/hostname.txt"; echo "$uuids" > "$run/gpu_uuids.txt"; echo "$version" > "$run/version.txt"
echo "$jobs" > "$run/jobs.txt"
cmd=("$PROTORL_VENV/bin/python" -u scripts/lanes.py "$jobs" "${runner_args[@]}" --threads 1)
printf '%q ' "${cmd[@]}" > "$run/command.txt"; echo >> "$run/command.txt"
nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "${cmd[@]}" > "$run/runner.log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$run/worker.pid"
sleep 5
if ps -p "$pid" > /dev/null; then
  echo "runner pid $pid on $(hostname), recorded in $run"
  echo "GPUs: ${uuids:-none (CPU runner)}"
  tail -n 5 "$run/runner.log"
else
  echo "the runner exited at once; its log:"; cat "$run/runner.log"; exit 1
fi
