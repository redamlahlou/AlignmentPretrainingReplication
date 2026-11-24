#!/usr/bin/env bash
# Run one job on a Runpod pod, then stop the pod ONLY after its results are safely on the Mac.
#
#   From the Mac: scripts/pod/remote.sh launch <user@host> <port> <job.sh>
#     (= setsid nohup scripts/pod/pod_job.sh <job.sh> </dev/null >/dev/null 2>&1 &  on the pod)
#   On the Mac:  scripts/pod/fetch_results.sh <user@host> <port>   (after the job ends)
#
# Lifecycle (Reda, 2026-11-13: "make sure to save results before stopping the machine"):
#   1. run <job.sh>; its output goes to $WS/logs/<job_id>.log
#   2. write $WS/JOB_RC = <exit code>, then $WS/JOB_DONE = <job_id>
#   3. wait until $WS/FETCHED == <job_id>; fetch_results.sh writes it only after every result
#      file (incl. resumable _parts of a failed run) is copied AND its sha256 matches on both
#      sides  -> stop the pod
#   4. fallback: no FETCHED after FETCH_WAIT_S (default 2 h; e.g. the Mac is off) -> write
#      $WS/STOPPED_UNFETCHED and stop anyway, so the GPU doesn't bill indefinitely. Results then
#      stay on the pod's volume disk; recovering them may need a zero-GPU start from the console.
# `touch $WS/NO_AUTOSTOP` at any time disables the stop. One job at a time (lock directory).
# The stop uses Reda's API key (never printed): the pod env var RP_STOP_KEY, set at pod creation to
# {{ RUNPOD_SECRET_rp_stop_key }} (Runpod secret), or else the file $WS/.rp_key. It needs an HTTP 2xx; otherwise it
# retries STOP_TRIES times with doubling backoff, then writes $WS/STOP_FAILED and exits 3, so the
# pod is visibly still billing (check: `cat /workspace/STOP_FAILED`, or the Runpod console).
set -u
WS=${WORKSPACE:-/workspace}
REPO=${REPO:-$WS/AlignmentPretraining}
FETCH_WAIT_S=${FETCH_WAIT_S:-7200}
POLL_S=${POLL_S:-30}
STOP_TRIES=${STOP_TRIES:-6}
STOP_BACKOFF_S=${STOP_BACKOFF_S:-10}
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
rm -f "$WS/JOB_DONE" "$WS/JOB_RC" "$WS/FETCHED" "$WS/STOPPED_UNFETCHED" "$WS/STOP_FAILED"

# The key from the pod env (ssh sessions may not inherit it, so also PID 1's env), else the file.
stop_key() {
  local k=${RP_STOP_KEY:-$(tr '\0' '\n' </proc/1/environ 2>/dev/null | sed -n 's/^RP_STOP_KEY=//p')}
  if [ -z "$k" ] && [ -s "$WS/.rp_key" ]; then k=$(cat "$WS/.rp_key"); fi
  printf '%s' "$k" | tr -d '[:space:]'
}

# One stop request; prints the HTTP status code (000 = no response).
stop_request() {
  if [ -n "${STOP_CMD:-}" ]; then $STOP_CMD; return; fi   # tests only: must print a status code
  curl -s -o /dev/null -w '%{http_code}' --max-time 30 -X POST -H 'Content-Type: application/json' \
    -H "Authorization: Bearer $(stop_key)" -d '{"action":"stop"}' \
    "https://api.runpod.io/v2/pods/$1/action"
}

stop_failed() {
  echo "$job_id: $*" >"$WS/STOP_FAILED"
  say "AUTOSTOP FAILED: $* -- POD IS STILL RUNNING AND BILLING; stop it from the console"
  exit 3
}

# Stop the pod or exit nonzero with $WS/STOP_FAILED. Never returns on failure.
stop_pod() {
  local pod_id code try delay=$STOP_BACKOFF_S
  if [ -z "${STOP_CMD:-}" ]; then
    [ -n "$(stop_key)" ] || stop_failed "no key: RP_STOP_KEY unset and no $WS/.rp_key"
    pod_id=${RUNPOD_POD_ID:-$(tr '\0' '\n' </proc/1/environ 2>/dev/null | sed -n 's/^RUNPOD_POD_ID=//p')}
    [[ "$pod_id" =~ ^[A-Za-z0-9]+$ ]] || stop_failed "missing or malformed RUNPOD_POD_ID"
  fi
  for try in $(seq 1 "$STOP_TRIES"); do
    code=$(stop_request "${pod_id:-}" 2>/dev/null) || true
    say "AUTOSTOP request $try/$STOP_TRIES: HTTP ${code:-none}"
    if [[ "$code" =~ ^2[0-9][0-9]$ ]]; then return 0; fi
    [ "$try" -lt "$STOP_TRIES" ] && { sleep "$delay"; delay=$((delay * 2)); }
  done
  stop_failed "no 2xx after $STOP_TRIES attempts (last HTTP ${code:-none})"
}

export HF_HOME=$WS/hf UV_CACHE_DIR=$WS/.uv-cache UV_PYTHON_INSTALL_DIR=$WS/.uv-python
say "JOB START $job_id ($job)"
(cd "$REPO" && bash "$job")
rc=$?
echo "$rc" >"$WS/JOB_RC"   # before JOB_DONE: fetch reads JOB_DONE first, so JOB_RC is always there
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
