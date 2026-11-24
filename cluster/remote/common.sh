# Sourced by the remote helpers. Layout on CBS (the whole tree is private to ymz2108: chmod 700):
#   $PROTORL_BASE/code/<version>/   code snapshots, never edited once uploaded (a change gets a new version)
#        results -> ../../results   every version reads and writes the one shared results tree
#        data_public -> ../../data_public
#   $PROTORL_BASE/results/          inputs uploaded once, and every S experiment's outputs
#   $PROTORL_BASE/venv/protorl/     the Python environment (setup_env.sh)
#   $PROTORL_BASE/runs/<stamp>-<name>/   one launched runner: pid, host, GPU UUIDs, version, command, runner.log
#   $PROTORL_BASE/exports/          tarballs for download, each with a SHA256SUMS manifest
set -euo pipefail
export PROTORL_BASE="${PROTORL_BASE:-/shared/share_mala/ymz2108/ProtoRL}"
export PROTORL_VENV="${PROTORL_VENV:-$PROTORL_BASE/venv/protorl}"
GPU_NODES_DEFAULT="researchgpu04 researchgpu05"            # A40s; 06/07 (A100) only when they are idle
ALL_GPU_NODES="researchgpu02 researchgpu04 researchgpu05 researchgpu06 researchgpu07"
SSH_NODE_OPTS=(-o ConnectTimeout=10 -o BatchMode=yes -o StrictHostKeyChecking=accept-new)

die() { echo "ERROR: $*" >&2; exit 1; }
node_fqdn() { case "$1" in *.*) echo "$1" ;; *) echo "$1.gsb.columbia.edu" ;; esac; }
