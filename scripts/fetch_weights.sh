#!/usr/bin/env bash
# Resumable, verified download of a pinned HF model into the standard HF cache layout.
# For slow/flaky links where huggingface_hub restarts files from zero on a reset.
#
#   scripts/fetch_weights.sh <repo> <revision>
#
# Each LFS file is fetched with `curl -C -` (byte-level resume) in a retry loop,
# checked against the SHA-256 published by the Hub at that revision, then placed
# at blobs/<sha256> with a snapshots/<revision>/<file> symlink -- exactly where
# transformers' from_pretrained(repo, revision=...) looks.
set -euo pipefail

repo=$1
rev=$2
cache=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
dir="$cache/models--${repo//\//--}"
mkdir -p "$dir/blobs" "$dir/snapshots/$rev" "$dir/refs"

# small/non-LFS files (config, tokenizer, index) via huggingface_hub
HF_HUB_DISABLE_XET=1 uv run python - "$repo" "$rev" <<'EOF'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], ignore_patterns=["*.safetensors", "*.bin"])
EOF

# LFS file list: path, sha256, size
files=$(curl -sf --retry 5 "https://huggingface.co/api/models/$repo/tree/$rev" |
  python3 -c 'import json,sys
for f in json.load(sys.stdin):
    if f.get("lfs") and f["path"].endswith(".safetensors"):
        print(f["path"], f["lfs"]["oid"], f["lfs"]["size"])')
[[ -n $files ]] || { echo "no LFS files listed for $repo@$rev" >&2; exit 1; }

while read -r path oid size; do
  blob="$dir/blobs/$oid"
  # Never trust an existing blob: check size and hash, quarantine on mismatch.
  if [[ -f $blob ]]; then
    have=$(stat -f%z "$blob" 2>/dev/null || stat -c%s "$blob")
    if [[ $have != "$size" || $(shasum -a 256 "$blob" | cut -d' ' -f1) != "$oid" ]]; then
      echo "$(date +%T) $path: existing blob fails size/SHA-256 check; quarantining and re-fetching" >&2
      mv "$blob" "$blob.bad.$(date +%s)"
    fi
  fi
  if [[ ! -f $blob ]]; then
    part="$blob.curlpart"
    until [[ -f $part && $(stat -f%z "$part" 2>/dev/null || stat -c%s "$part") -ge $size ]]; do
      curl -L -sS -C - --retry 10 --retry-all-errors --retry-delay 5 \
        --speed-limit 1024 --speed-time 120 \
        -o "$part" "https://huggingface.co/$repo/resolve/$rev/$path" || {
        echo "$(date +%T) $path: interrupted at $(stat -f%z "$part" 2>/dev/null || echo 0)/$size, retrying" >&2
        sleep 10
      }
    done
    got=$(shasum -a 256 "$part" | cut -d' ' -f1)
    if [[ $got != "$oid" ]]; then
      echo "$path: SHA-256 mismatch ($got != $oid); deleting partial" >&2
      rm -f "$part"
      exit 1
    fi
    mv "$part" "$blob"
  fi
  ln -sfn "../../blobs/$oid" "$dir/snapshots/$rev/$path"
  echo "$(date +%T) $path OK (sha256 verified)"
done <<<"$files"
echo DONE
