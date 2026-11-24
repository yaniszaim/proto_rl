#!/usr/bin/env bash
# Package results for download. Run it yourself on the login node, from inside a snapshot:
#   bash cluster/remote/export.sh <name> <results subdir> [...] [--with-models]
# Writes $PROTORL_BASE/exports/<name>.tar.gz holding results/<subdir>/... and a SHA256SUMS manifest of relative paths.
# Bulky files (*.pt, *.npy, *.npz, checkpoints/, scratch/, caches) stay on CBS unless --with-models. Then, on the Mac:
# cluster/download.sh <name>.
source "$(dirname "$0")/common.sh"
name="${1:?usage: export.sh <name> <results subdir> [...] [--with-models]}"; shift
models=0; dirs=()
for a in "$@"; do if [ "$a" = "--with-models" ]; then models=1; else dirs+=("$a"); fi; done
[ ${#dirs[@]} -gt 0 ] || die "no results subdirectory given"
mkdir -p "$PROTORL_BASE/exports"
stage=$(mktemp -d "$PROTORL_BASE/exports/.stage-XXXX"); trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/$name"
excl=(--exclude 'checkpoints/' --exclude 'scratch/' --exclude '*cache*/' --exclude '__pycache__/' --exclude '*.tmp')
[ "$models" = 1 ] || excl+=(--exclude '*.pt' --exclude '*.npy' --exclude '*.npz')
for d in "${dirs[@]}"; do
  [ -d "$PROTORL_BASE/results/$d" ] || die "no results/$d"
  mkdir -p "$stage/$name/results/$d"
  rsync -a "${excl[@]}" "$PROTORL_BASE/results/$d/" "$stage/$name/results/$d/"
done
(cd "$stage/$name" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -czf "$PROTORL_BASE/exports/$name.tar.gz" -C "$stage" "$name"
chmod 600 "$PROTORL_BASE/exports/$name.tar.gz"
echo "$PROTORL_BASE/exports/$name.tar.gz ($(du -h "$PROTORL_BASE/exports/$name.tar.gz" | cut -f1), $(wc -l < "$stage/$name/SHA256SUMS") files)"
echo "on the Mac: cluster/download.sh $name"
