#!/usr/bin/env bash
# Run one job on a Runpod pod, then stop the pod ONLY after its results are safely on the Mac.
#
#   On the pod:  nohup scripts/pod/pod_job.sh <job.sh> >/dev/null 2>&1 &
#   On the Mac:  scripts/pod/fetch_results.sh <user@host> <port>   (after the job ends)
#
# Lifecycle (Reda, 2026-11-13: "make sure to save results before stopping the machine"):
#   1. run <job.sh>; its output goes to $WS/logs/<job_id>.log
#   2. write $WS/JOB_DONE = <job_id>
#   3. wait until $WS/FETCHED == <job_id>; fetch_results.sh writes it only after every result
#      file is copied AND its sha256 matches on both sides  -> stop the pod
#   4. fallback: no FETCHED after FETCH_WAIT_S (default 2 h; e.g. the Mac is off) -> write
#      $WS/STOPPED_UNFETCHED and stop anyway, so the GPU doesn't bill indefinitely. Results then
#      stay on the pod's volume disk; recovering them may need a zero-GPU start from the console.
# `touch $WS/NO_AUTOSTOP` at any time disables the stop. One job at a time (lock directory).
# The stop uses Reda's API key in $WS/.rp_key (never printed).
set -u
WS=${WORKSPACE:-/workspace}
REPO=${REPO:-$WS/AlignmentPretraining}
FETCH_WAIT_S=${FETCH_WAIT_S:-7200}
POLL_S=${POLL_S:-30}
job=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
job_id="$(date -u +%Y%m%dT%H%M%S)_$(basename "$job" .sh)"

mkdir -p "$WS/logs"
log="$WS/logs/$job_id.log"
exec >>"$log" 2>&1
say() { echo "[pod_job $(date -u +%FT%TZ)] $*"; }

if ! mkdir "$WS/JOB_LOCK" 2>/dev/null; then
  say "another pod_job holds $WS/JOB_LOCK; refusing to start $job_id"
  exit 1
fi
trap 'rmdir "$WS/JOB_LOCK" 2>/dev/null' EXIT
rm -f "$WS/JOB_DONE" "$WS/FETCHED" "$WS/STOPPED_UNFETCHED"

stop_pod() {
  if [ -n "${STOP_CMD:-}" ]; then $STOP_CMD; return; fi   # tests only
  if [ ! -s "$WS/.rp_key" ]; then say "AUTOSTOP unavailable (no $WS/.rp_key)"; return; fi
  local pod_id=${RUNPOD_POD_ID:-$(tr '\0' '\n' </proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p')}
  local code
  code=$(curl -s -o /dev/null -w '%{http_code}' -X POST -H 'Content-Type: application/json' \
    -H "Authorization: Bearer $(tr -d '[:space:]' <"$WS/.rp_key")" -d '{"action":"stop"}' \
    "https://api.runpod.io/v2/pods/$pod_id/action")
  say "AUTOSTOP request HTTP $code"
}

export HF_HOME=$WS/hf UV_CACHE_DIR=$WS/.uv-cache UV_PYTHON_INSTALL_DIR=$WS/.uv-python
say "JOB START $job_id ($job)"
(cd "$REPO" && bash "$job")
rc=$?
echo "$job_id" >"$WS/JOB_DONE"
say "JOB EXIT rc=$rc; waiting up to ${FETCH_WAIT_S}s for fetch_results.sh"

waited=0
while :; do
  if [ -e "$WS/NO_AUTOSTOP" ]; then say "AUTOSTOP skipped (NO_AUTOSTOP)"; exit 0; fi
  if [ "$(cat "$WS/FETCHED" 2>/dev/null)" = "$job_id" ]; then
    say "FETCHED confirmed for $job_id; stopping"
    stop_pod
    exit 0
  fi
  if [ "$waited" -ge "$FETCH_WAIT_S" ]; then
    echo "$job_id" >"$WS/STOPPED_UNFETCHED"
    say "NO FETCH after ${FETCH_WAIT_S}s; stopping anyway (results remain on the pod volume)"
    stop_pod
    exit 0
  fi
  sleep "$POLL_S"
  waited=$((waited + POLL_S))
done
