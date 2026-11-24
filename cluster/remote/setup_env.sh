#!/usr/bin/env bash
# Build the Python environment on CBS. Run it yourself on the login node (it needs internet, not a GPU), from inside a
# code snapshot:
#   bash cluster/remote/setup_env.sh [--cuda cu126|cu128|cu130] [--torch 2.10.0]
# A uv virtual environment at $PROTORL_VENV with Python 3.12 (the system Python is 3.7), torch from the PyTorch CUDA
# index, and the laptop's pinned versions (cluster/requirements-cluster.txt). uv's cache and its Python builds go under
# $PROTORL_BASE, not the home directory. Never reuse another person's environment.
# Choosing --cuda: cu126 runs on any driver >= 525 (CUDA 12 minor-version compatibility); cu128 needs >= 570 and
# cu130 >= 580 (probe.sh prints each node's driver). Then check it on a GPU node with verify_env.sh.
source "$(dirname "$0")/common.sh"
cuda=cu126; torch_v=2.10.0
while [ $# -gt 0 ]; do
  case "$1" in --cuda) cuda="$2"; shift 2 ;; --torch) torch_v="$2"; shift 2 ;; *) die "unknown option $1" ;; esac
done
code="$PROTORL_BASE/code/$(this_version)"
[ -f "$HOME/.local/bin/env" ] && source "$HOME/.local/bin/env"
command -v uv >/dev/null || die "uv is not installed. Install it with:
    curl -LsSf https://astral.sh/uv/install.sh | sh && source \$HOME/.local/bin/env
then run this again."
export UV_CACHE_DIR="$PROTORL_BASE/.uv-cache" UV_PYTHON_INSTALL_DIR="$PROTORL_BASE/.uv-python"
mkdir -p "$PROTORL_BASE/venv"
[ -x "$PROTORL_VENV/bin/python" ] || uv venv --python 3.12 "$PROTORL_VENV"
echo "torch $torch_v from https://download.pytorch.org/whl/$cuda"
uv pip install --python "$PROTORL_VENV/bin/python" "torch==$torch_v" --index-url "https://download.pytorch.org/whl/$cuda"
uv pip install --python "$PROTORL_VENV/bin/python" -r "$code/cluster/requirements-cluster.txt"
# S6's pretrained forecaster, optional: if it cannot be installed, S6 records it as unavailable and runs the rest
if uv pip install --python "$PROTORL_VENV/bin/python" chronos-forecasting; then
  mkdir -p "$PROTORL_BASE/hf_cache"
  HF_HOME="$PROTORL_BASE/hf_cache" "$PROTORL_VENV/bin/python" -c "from huggingface_hub import snapshot_download; \
snapshot_download('amazon/chronos-t5-small')" || echo "Chronos weights not downloaded: S6 will record Chronos as unavailable"
else
  echo "chronos-forecasting not installable: S6 will record Chronos as unavailable"
fi
"$PROTORL_VENV/bin/python" - <<'EOF'
import sys, importlib
print("python", sys.version.split()[0])
for m in ("numpy", "scipy", "pandas", "torch", "gymnasium", "mujoco", "sklearn", "lightgbm", "xgboost", "chronos"):
    try:
        print(f"  {m:10s} {importlib.import_module(m).__version__}")
    except Exception as e:
        print(f"  {m:10s} MISSING ({type(e).__name__}: {e})")
EOF
chmod -R go-rwx "$PROTORL_VENV" "$PROTORL_BASE/.uv-cache" "$PROTORL_BASE/.uv-python" "$PROTORL_BASE/hf_cache" 2>/dev/null || true
echo "environment ready at $PROTORL_VENV; next, on a GPU node: bash cluster/remote/verify_env.sh <free gpu index>"
