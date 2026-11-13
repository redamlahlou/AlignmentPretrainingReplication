#!/usr/bin/env bash
# Mac side of scripts/pod/pod_job.sh: copy results off the pod, verify sha256 of every file,
# and only then release the pod's autostop by writing /workspace/FETCHED.
#
#   scripts/pod/fetch_results.sh <user@host> <port>
#
# Copies (relative to the repo on both sides):
#   results/raw/        append-only: existing local files are never overwritten (_parts excluded)
#   results/hard_checks/
#   /workspace/logs/ -> results/pod_logs/
# Safe to run while a job is still going: it copies interim results but releases nothing.
# Exit 0 = everything verified (and autostop released if the job had ended).
set -euo pipefail
host=$1
port=$2
WS=${WORKSPACE:-/workspace}
REPO=${REPO:-$WS/AlignmentPretraining}
SSH=${SSH:-ssh}
cd "${LOCAL_REPO:-$(dirname "$0")/../..}"

rsh="$SSH -p $port -o BatchMode=yes -o ConnectTimeout=20"
remote() { $rsh "$host" "$@"; }

# Read the job state BEFORE copying, so FETCHED can only name a job whose outputs were complete.
done_id=$(remote "cat $WS/JOB_DONE 2>/dev/null || true" | tr -d '[:space:]')
if [ -n "$done_id" ] && ! [[ "$done_id" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "unexpected JOB_DONE content; refusing" >&2
  exit 2
fi

mkdir -p results/raw results/hard_checks results/pod_logs
rsync -a --ignore-existing --exclude _parts/ --exclude '.*' -e "$rsh" "$host:$REPO/results/raw/" results/raw/
rsync -a --exclude '.*' -e "$rsh" "$host:$REPO/results/hard_checks/" results/hard_checks/
rsync -a -e "$rsh" "$host:$WS/logs/" results/pod_logs/

# Verify: every remote file exists locally with the same sha256.
manifest=$(remote "cd $REPO && find results/raw results/hard_checks -type f ! -path '*/_parts/*' ! -name '.*' -exec sha256sum {} + ;
                   cd $WS && find logs -type f -exec sha256sum {} +")
bad=0
n=0
while read -r sum path; do
  [ -z "$path" ] && continue
  local_path=$path
  [[ $path == logs/* ]] && local_path=results/pod_logs/${path#logs/}
  n=$((n + 1))
  if [ ! -f "$local_path" ]; then
    echo "MISSING locally: $local_path" >&2; bad=1; continue
  fi
  if [ "$(shasum -a 256 "$local_path" | cut -d' ' -f1)" != "$sum" ]; then
    echo "CHECKSUM MISMATCH: $local_path" >&2; bad=1
  fi
done <<<"$manifest"
if [ "$bad" -ne 0 ]; then
  echo "verification FAILED; autostop NOT released" >&2
  exit 1
fi
echo "verified $n files (sha256 match)"

incomplete=$(remote "cd $REPO/results/raw/_parts 2>/dev/null && for d in */; do [ -e ../\${d%/}.parquet ] || echo \${d%/}; done" || true)
[ -n "$incomplete" ] && echo "WARNING: unfinished runs (parts only, left on the pod): $incomplete"

if [ -z "$done_id" ]; then
  echo "job still running: interim copy only, autostop not released"
  exit 0
fi
remote "echo $done_id > $WS/FETCHED"
echo "autostop released for $done_id (the pod stops within ~30 s)"
