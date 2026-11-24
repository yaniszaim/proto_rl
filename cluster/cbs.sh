#!/usr/bin/env bash
# ProtoRL on the CBS ResearchGrid, driven from the Mac. Every subcommand goes through the SSH connections you opened
# with cluster/ssh_config, so nothing asks for a password and nothing here stores one.
#
#   cluster/cbs.sh check                          connection open? identity, host, storage
#   cluster/cbs.sh upload [--inputs] [--allow-dirty]
#                                                 code snapshot -> code/<version>/ (immutable); --inputs also sends the
#                                                 existing results listed in cluster/inputs.txt (once)
#   cluster/cbs.sh setup [--cuda cu126]           build the Python environment (login node)
#   cluster/cbs.sh verify <node> <gpu index>      imports, device tests and GPU benchmark on one GPU
#   cluster/cbs.sh probe [node ...|all]           what is free right now (default: researchgpu04 researchgpu05)
#   cluster/cbs.sh launch <node> <jobs file> <gpu indices> <jobs per GPU> <name>
#   cluster/cbs.sh launch-cpu <node> <jobs file> <workers> <name>
#   cluster/cbs.sh status [run ...]
#   cluster/cbs.sh stop <run> drain|now
#   cluster/cbs.sh export <name> <results subdir> [...] [--with-models]
#   cluster/cbs.sh download <name>                fetch, verify SHA256SUMS, merge into results/ (never overwrites)
#   cluster/cbs.sh shell '<command>'              run one command on the login node
#
# The version is <date>-<commit> of the code folders (src scripts configs cluster tests); a dirty tree is refused
# unless --allow-dirty, which adds a time stamp. The last uploaded version is kept in cluster/.current_version and
# used by every later subcommand (override with PROTORL_VERSION=...).
set -euo pipefail
cd "$(dirname "$0")/.."
SSH=(ssh -F cluster/ssh_config)
BASE=/shared/share_mala/ymz2108/ProtoRL
CODE_ITEMS=(src scripts configs cluster tests pyproject.toml README.md)
FORBIDDEN='(^|/)(deephedging|protohedge-main|\.ph_pkg|external)|^results/(x2|x4|x5|x6|x7|x8|x9|x10|r1|r3|r11|d1|d2|d3)([_/]|$)'

die() { echo "ERROR: $*" >&2; exit 1; }
remote() { "${SSH[@]}" cbs "$@"; }
rsync_cbs() { rsync -e "ssh -F cluster/ssh_config" "$@"; }
current_version() { echo "${PROTORL_VERSION:-$(cat cluster/.current_version 2>/dev/null || die "no version uploaded yet")}"; }
need_connection() {
  for h in "$@"; do
    "${SSH[@]}" -O check "$h" 2>/dev/null || die "no open connection to $h. Open it in your own terminal (password once):
    ssh -F cluster/ssh_config -fN $h"
  done
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  check)
    need_connection cbs
    remote "whoami; hostname; echo \$HOME; mkdir -p $BASE && chmod 700 $BASE && ls -ld $BASE; df -h $BASE | tail -1"
    ;;
  upload)
    need_connection cbs cbsfiles
    inputs=0; dirty_ok=0
    for a in "$@"; do case "$a" in --inputs) inputs=1 ;; --allow-dirty) dirty_ok=1 ;; *) die "unknown option $a" ;; esac; done
    sha=$(git rev-parse --short HEAD)
    v="$(date +%Y%m%d)-$sha"
    if [ -n "$(git status --porcelain -- "${CODE_ITEMS[@]}")" ]; then
      [ "$dirty_ok" = 1 ] || die "uncommitted changes in the code folders; commit them or pass --allow-dirty"
      v="$v-dirty$(date +%H%M%S)"
    fi
    echo "uploading code version $v"
    remote "set -e; mkdir -p $BASE/code $BASE/results $BASE/data_public $BASE/runs $BASE/exports $BASE/venv; chmod 700 $BASE"
    rsync_cbs -a --exclude '__pycache__/' --exclude '.DS_Store' --exclude '*.pyc' --exclude '.current_version' \
      --exclude '.downloads/' --exclude '*.stop' "${CODE_ITEMS[@]}" "cbsfiles:$BASE/code/$v/"
    remote "set -e; cd $BASE/code/$v; ln -sfn ../../results results; ln -sfn ../../data_public data_public;
            chmod -R go-rwx $BASE/code/$v; chmod +x cluster/remote/*.sh cluster/cbs.sh"
    echo "$v" > cluster/.current_version
    if [ "$inputs" = 1 ]; then
      grep -v '^\s*#' cluster/inputs.txt | grep -v '^\s*$' | while read -r p; do
        echo "$p" | grep -Eq "$FORBIDDEN" && die "refusing to upload $p (licensed or finance data)"
        [ -e "$p" ] || { echo "  skip $p (not here)"; continue; }
        echo "  input $p ($(du -sh "$p" | cut -f1))"
        rsync_cbs -a --exclude '.DS_Store' --exclude '__pycache__/' "$p/" "cbsfiles:$BASE/$p/"
      done
      remote "chmod -R go-rwx $BASE/results $BASE/data_public"
    fi
    echo "done: $BASE/code/$v"
    ;;
  setup)
    need_connection cbs; v=$(current_version)
    remote "bash $BASE/code/$v/cluster/remote/setup_env.sh $v $*"
    ;;
  verify)
    need_connection cbs; v=$(current_version)
    remote "bash $BASE/code/$v/cluster/remote/verify_env.sh $v ${1:?node} ${2:?gpu index}"
    ;;
  probe)
    need_connection cbs; v=$(current_version)
    remote "bash $BASE/code/$v/cluster/remote/probe.sh $*"
    ;;
  launch)
    need_connection cbs; v=$(current_version)
    [ $# -eq 5 ] || die "usage: cbs.sh launch <node> <jobs file> <gpu indices> <jobs per GPU> <name>"
    remote "bash $BASE/code/$v/cluster/remote/launch.sh $v $1 $2 $3 $4 $5"
    ;;
  launch-cpu)
    need_connection cbs; v=$(current_version)
    [ $# -eq 4 ] || die "usage: cbs.sh launch-cpu <node> <jobs file> <workers> <name>"
    remote "bash $BASE/code/$v/cluster/remote/launch.sh $v $1 $2 - 1 $4 --cpu-only $3"
    ;;
  status)
    need_connection cbs; v=$(current_version)
    remote "bash $BASE/code/$v/cluster/remote/status.sh $*"
    ;;
  stop)
    need_connection cbs; v=$(current_version)
    remote "bash $BASE/code/$v/cluster/remote/stop.sh ${1:?run} ${2:?drain or now}"
    ;;
  export)
    need_connection cbs; v=$(current_version)
    remote "bash $BASE/code/$v/cluster/remote/export.sh $*"
    ;;
  download)
    need_connection cbsfiles
    name="${1:?usage: cbs.sh download <name>}"
    stage="cluster/.downloads"; mkdir -p "$stage"; rm -rf "$stage/$name"
    rsync_cbs -a "cbsfiles:$BASE/exports/$name.tar.gz" "$stage/"
    tar -xzf "$stage/$name.tar.gz" -C "$stage"
    (cd "$stage/$name" && shasum -a 256 -c --quiet SHA256SUMS) || die "checksum mismatch; nothing merged"
    echo "checksums verified ($(wc -l < "$stage/$name/SHA256SUMS") files)"
    clash=$(cd "$stage/$name" && find results -type f | while read -r f; do
      [ -e "$f" ] && ! cmp -s "$f" "$OLDPWD/$f" 2>/dev/null && echo "$f"; done || true)
    rsync -a --ignore-existing "$stage/$name/results/" results/
    echo "merged into results/ (existing files kept)"
    [ -z "$clash" ] || { echo "these differ from the local copy and were NOT overwritten (they stay in $stage/$name):"; echo "$clash"; }
    ;;
  shell)
    need_connection cbs; remote "$@"
    ;;
  *)
    sed -n '2,22p' "$0"
    ;;
esac
