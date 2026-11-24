#!/usr/bin/env bash
# Build the Python environment on CBS (run on the login node; it needs internet, not a GPU):
#   setup_env.sh <version> [--cuda cu126|cu128|cu130] [--torch 2.10.0]
# A uv virtual environment at $PROTORL_VENV with Python 3.12 (the system Python is 3.7), torch from the PyTorch CUDA
# index, and the laptop's pinned versions (cluster/requirements-cluster.txt). uv's cache and its Python builds go
# under $PROTORL_BASE, not the home directory. Never reuse another person's environment.
# Choosing --cuda: cu126 runs on any driver >= 525 (CUDA 12 minor-version compatibility); cu128 needs >= 570 and
# cu130 >= 580 (probe.sh prints each node's driver). Then verify on a GPU node: `verify_env.sh` (cbs.sh does both).
source "$(dirname "$0")/common.sh"
version="${1:?usage: setup_env.sh <version> [--cuda TAG] [--torch VERSION]}"; shift
cuda=cu126; torch_v=2.10.0
while [ $# -gt 0 ]; do
  case "$1" in --cuda) cuda="$2"; shift 2 ;; --torch) torch_v="$2"; shift 2 ;; *) die "unknown option $1" ;; esac
done
code="$PROTORL_BASE/code/$version"
[ -d "$code" ] || die "no code version $version (upload first)"
[ -f "$HOME/.local/bin/env" ] && source "$HOME/.local/bin/env"
command -v uv >/dev/null || die "uv is not installed. Install it yourself with:
    curl -LsSf https://astral.sh/uv/install.sh | sh && source \$HOME/.local/bin/env
then rerun."
export UV_CACHE_DIR="$PROTORL_BASE/.uv-cache" UV_PYTHON_INSTALL_DIR="$PROTORL_BASE/.uv-python"
mkdir -p "$PROTORL_BASE/venv"
[ -x "$PROTORL_VENV/bin/python" ] || uv venv --python 3.12 "$PROTORL_VENV"
echo "torch $torch_v from https://download.pytorch.org/whl/$cuda"
uv pip install --python "$PROTORL_VENV/bin/python" "torch==$torch_v" --index-url "https://download.pytorch.org/whl/$cuda"
uv pip install --python "$PROTORL_VENV/bin/python" -r "$code/cluster/requirements-cluster.txt"
"$PROTORL_VENV/bin/python" - <<'EOF'
import sys, importlib
print("python", sys.version.split()[0])
for m in ("numpy", "scipy", "pandas", "torch", "gymnasium", "mujoco", "sklearn", "lightgbm", "xgboost", "shap"):
    try:
        print(f"  {m:10s} {importlib.import_module(m).__version__}")
    except Exception as e:
        print(f"  {m:10s} MISSING ({type(e).__name__}: {e})")
EOF
chmod -R go-rwx "$PROTORL_VENV" 2>/dev/null || true
echo "environment ready at $PROTORL_VENV (CUDA is checked on a GPU node by verify_env.sh)"
