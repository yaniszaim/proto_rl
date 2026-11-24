#!/usr/bin/env bash
# Run on the Mac: send a code snapshot to CBS (and, with --inputs, the existing results the S experiments read).
#   cluster/upload.sh [--inputs] [--allow-dirty]
# One rsync to researchfiles.gsb.columbia.edu, so you type your CBS password once. The snapshot lands in
#   /shared/share_mala/ymz2108/ProtoRL/code/<date>-<commit>/
# and is never edited afterwards: a code change is a new commit and a new snapshot, so running jobs keep their code.
# Inside a snapshot, results/ and data_public/ are links to the one shared tree, so every snapshot reads and writes the
# same results. Everything sent is readable by you only (go-rwx). Licensed and finance data are never sent.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=ymz2108@researchfiles.gsb.columbia.edu
BASE=/shared/share_mala/ymz2108/ProtoRL
CODE_ITEMS=(src scripts configs cluster tests pyproject.toml README.md)
FORBIDDEN='(^|/)(deephedging|protohedge-main|\.ph_pkg|external)|^results/(x2|x4|x5|x6|x7|x8|x9|x10|r1|r3|r11|d1|d2|d3)([_/]|$)'
inputs=0; dirty_ok=0
for a in "$@"; do
  case "$a" in --inputs) inputs=1 ;; --allow-dirty) dirty_ok=1 ;; *) echo "unknown option $a" >&2; exit 1 ;; esac
done
v="$(date +%Y%m%d)-$(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain -- "${CODE_ITEMS[@]}")" ]; then
  [ "$dirty_ok" = 1 ] || { echo "uncommitted changes in the code folders: commit them or pass --allow-dirty" >&2; exit 1; }
  v="$v-dirty$(date +%H%M%S)"
fi
stage=$(mktemp -d); trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/code/$v" "$stage/results" "$stage/data_public" "$stage/runs" "$stage/exports" "$stage/venv"
rsync -a --exclude '__pycache__/' --exclude '.DS_Store' --exclude '*.pyc' --exclude '*.stop' --exclude '.last_upload' --exclude '.downloads/' "${CODE_ITEMS[@]}" "$stage/code/$v/"
ln -s ../../results "$stage/code/$v/results"
ln -s ../../data_public "$stage/code/$v/data_public"
if [ "$inputs" = 1 ]; then
  while read -r p; do
    case "$p" in ''|'#'*) continue ;; esac
    if echo "$p" | grep -Eq "$FORBIDDEN"; then echo "refusing to send $p (licensed or finance data)" >&2; exit 1; fi
    [ -e "$p" ] || { echo "  skip $p (not here)"; continue; }
    mkdir -p "$stage/$(dirname "$p")"
    rsync -a --exclude '.DS_Store' --exclude '__pycache__/' "$p" "$stage/$(dirname "$p")/"
    echo "  input $p ($(du -sh "$p" | cut -f1))"
  done < cluster/inputs.txt
fi
chmod -R go-rwx "$stage"                                  # private on arrival (the Mac's rsync ignores --chmod)
DEST="${PROTORL_UPLOAD_DEST:-$HOST:$BASE}"              # a local folder instead, for a rehearsal
echo "sending code snapshot $v$( [ "$inputs" = 1 ] && echo ' and the inputs' ) to $DEST (password once)"
rsync -a --chmod=go-rwx "$stage/" "$DEST/"
echo "$v" > cluster/.last_upload
echo "done. On CBS:  cd $BASE/code/$v"
