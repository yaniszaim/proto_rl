#!/usr/bin/env bash
# Check the environment on a GPU node, on one GPU chosen by UUID (run on the login node):
#   verify_env.sh <version> <node> <gpu index>
# Imports everything, runs the CPU checks (tests/test_device.py, MuJoCo), then a short training on the GPU, and prints
# the time per TD3 update on the CPU and the GPU (scripts/gpu_bench.py), which sets how many jobs share a GPU.
source "$(dirname "$0")/common.sh"
version="${1:?usage: verify_env.sh <version> <node> <gpu index>}"; node="${2:?node}"; gpu="${3:?gpu index}"
code="$PROTORL_BASE/code/$version"
ssh "${SSH_NODE_OPTS[@]}" "$(node_fqdn "$node")" bash -s -- "$code" "$PROTORL_VENV" "$gpu" <<'EOS'
set -euo pipefail
code="$1"; venv="$2"; gpu="$3"; cd "$code"
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$apps" -eq 0 ] || { echo "GPU $gpu on $(hostname) has $apps compute process(es); choose another"; exit 1; }
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
echo "host $(hostname), GPU $gpu = $uuid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="$uuid" "$venv/bin/python" -c "import torch; print('cuda available', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
"$venv/bin/python" -m pytest -q tests/test_device.py
CUDA_VISIBLE_DEVICES="$uuid" "$venv/bin/python" scripts/gpu_bench.py --quick
EOS
