#!/usr/bin/env bash
# Run on the Mac: bring home an export made on CBS by cluster/remote/export.sh.
#   cluster/download.sh <name>
# Copies /shared/share_mala/ymz2108/ProtoRL/exports/<name>.tar.gz (password once), checks every file against its
# SHA256SUMS, and merges results/ into the repository without overwriting anything already here; files that differ
# from the local copy are listed and left in cluster/.downloads/<name>/.
set -euo pipefail
cd "$(dirname "$0")/.."
HOST=ymz2108@researchfiles.gsb.columbia.edu
BASE=/shared/share_mala/ymz2108/ProtoRL
name="${1:?usage: cluster/download.sh <name>}"
stage=cluster/.downloads
mkdir -p "$stage"; rm -rf "${stage:?}/$name"
SRC="${PROTORL_DOWNLOAD_SRC:-$HOST:$BASE/exports}"       # a local folder instead, for a rehearsal
if [[ "$SRC" == *:* ]]; then scp "$SRC/$name.tar.gz" "$stage/"; else cp "$SRC/$name.tar.gz" "$stage/"; fi
tar -xzf "$stage/$name.tar.gz" -C "$stage"
(cd "$stage/$name" && shasum -a 256 -c --quiet SHA256SUMS) || { echo "checksum mismatch: nothing merged" >&2; exit 1; }
echo "checksums verified ($(wc -l < "$stage/$name/SHA256SUMS" | tr -d ' ') files)"
clash=""
while IFS= read -r f; do
  if [ -e "$f" ] && ! cmp -s "$f" "$stage/$name/$f"; then clash="$clash$f"$'\n'; fi
done < <(cd "$stage/$name" && find results -type f)
rsync -a --ignore-existing "$stage/$name/results/" results/
echo "merged into results/ (existing files kept)"
[ -z "$clash" ] || { echo "these differ from the local copy and were NOT overwritten (see $stage/$name):"; printf "%s" "$clash"; }
