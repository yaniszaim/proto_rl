#!/usr/bin/env bash
# Check the environment on THIS GPU node, on one free GPU. Run it yourself, logged into the GPU node, from inside a
# code snapshot:
#   bash cluster/remote/verify_env.sh <gpu index>
# Imports everything, runs the device tests, then times network updates on the CPU and on that GPU, alone and with
# 2, 4 and 8 copies sharing it (scripts/gpu_bench.py). The result says how many jobs per GPU are worth running; it is
# saved to results/s9/gpu_bench_<host>_gpu<index>.json, so S9 records it too.
source "$(dirname "$0")/common.sh"
gpu="${1:?usage: verify_env.sh <gpu index>}"
cd "$PROTORL_BASE/code/$(this_version)"
command -v nvidia-smi >/dev/null || die "no nvidia-smi here: run this on a GPU node"
apps=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$apps" -eq 0 ] || die "GPU $gpu on $(hostname) has $apps compute process(es); choose another"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
echo "host $(hostname), GPU $gpu = $uuid"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="$uuid" "$PROTORL_VENV/bin/python" -c "import torch; print('cuda available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
CUDA_VISIBLE_DEVICES="$uuid" "$PROTORL_VENV/bin/python" -m pytest -q tests/test_device.py tests/test_sac_vec.py tests/test_switching_linear.py
CUDA_VISIBLE_DEVICES="$uuid" "$PROTORL_VENV/bin/python" scripts/gpu_bench.py --out "results/s9/gpu_bench_$(hostname -s)_gpu$gpu.json"
