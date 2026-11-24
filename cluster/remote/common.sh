# Sourced by the helper scripts, which you run yourself on CBS from inside a code snapshot:
#   cd /shared/share_mala/ymz2108/ProtoRL/code/<version> && bash cluster/remote/<script>.sh ...
# Layout (the whole tree is private to you: go-rwx):
#   code/<version>/      code snapshots, never edited once uploaded (a change gets a new version)
#        results -> ../../results, data_public -> ../../data_public: every snapshot uses the one shared tree
#   results/             the inputs uploaded once, and every S experiment's outputs
#   venv/protorl/        the Python environment (setup_env.sh)
#   runs/<stamp>-<name>/ one launched runner: pid, host, GPU UUIDs, version, command, runner.log
#   exports/             tarballs for download, each with a SHA256SUMS manifest
set -euo pipefail
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [ "$(basename "$(dirname "$_here")")" = "code" ]; then
  export PROTORL_BASE="${PROTORL_BASE:-$(dirname "$(dirname "$_here")")}"
else
  export PROTORL_BASE="${PROTORL_BASE:-/shared/share_mala/ymz2108/ProtoRL}"
fi
export PROTORL_VENV="${PROTORL_VENV:-$PROTORL_BASE/venv/protorl}"
GPU_NODES_DEFAULT="researchgpu04 researchgpu05"            # A40s; 06/07 (A100) only when they are idle
ALL_GPU_NODES="researchgpu02 researchgpu04 researchgpu05 researchgpu06 researchgpu07"
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
# one shared connection per node for 10 minutes: if a node asks for your password, it asks once
SSH_NODE_OPTS=(-o ConnectTimeout=10 -o ControlMaster=auto -o ControlPersist=600 -o "ControlPath=$HOME/.ssh/cm-protorl-%r@%h:%p")

die() { echo "ERROR: $*" >&2; exit 1; }
node_fqdn() { case "$1" in *.*) echo "$1" ;; *) echo "$1.gsb.columbia.edu" ;; esac; }
short_name() { echo "${1%%.*}"; }
# Run a command on a node (stdin passed through): here if it is this machine, otherwise over SSH from here.
on_node() {
  local node="$1"; shift
  if [ "$(short_name "$node")" = "$(short_name "$(hostname)")" ]; then "$@"; else ssh "${SSH_NODE_OPTS[@]}" "$(node_fqdn "$node")" "$@"; fi
}
# The code snapshot these scripts belong to.
this_version() {
  [ "$(basename "$(dirname "$_here")")" = "code" ] || die "run this from a code snapshot under $PROTORL_BASE/code/ (found $_here)"
  basename "$_here"
}
