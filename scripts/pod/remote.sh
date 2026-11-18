#!/usr/bin/env bash
# Local helpers for talking to the pod. Two rules learned the hard way (2026-11-18):
#   - Never wait on a process name (`pgrep -f x` over ssh matches its own command line, which
#     contains x, so the loop never ends). Wait on a sentinel FILE the remote script writes.
#   - A background job started over ssh must have stdin from /dev/null and its own session
#     (setsid); otherwise ssh hangs until the job ends and the job shares the session's fate.
#
# Usage:
#   scripts/pod/remote.sh launch <host> <port> <job.sh>        # job path relative to the repo on the pod
#   scripts/pod/remote.sh wait   <host> <port> <file> [timeout_s]  # exits 0 when <file> exists on the pod
# Exit codes for wait: 0 = file present, 124 = timeout.
set -euo pipefail
SSH=${SSH:-ssh}
WS=${WORKSPACE:-/workspace}
REPO=${REPO:-$WS/AlignmentPretraining}
POLL_S=${POLL_S:-60}

cmd=${1:?launch|wait}; host=${2:?host}; port=${3:?port}
remote() { "$SSH" -n -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$port" "$host" "$1"; }

case $cmd in
  launch)
    job=${4:?job script}
    remote "cd $REPO || exit 1
      test -f '$job' || { echo 'no such job: $job' >&2; exit 1; }
      test -e $WS/JOB_LOCK && { echo 'JOB_LOCK held: another job is running' >&2; exit 1; }
      setsid nohup scripts/pod/pod_job.sh '$job' </dev/null >/dev/null 2>&1 &
      sleep 5
      test -e $WS/JOB_LOCK && echo LAUNCHED || { echo 'job did not take JOB_LOCK; see $WS/logs' >&2; exit 1; }"
    ;;
  wait)
    f=${4:?file}; timeout_s=${5:-86400}; t0=$SECONDS
    until remote "test -e '$f'" 2>/dev/null; do
      (( SECONDS - t0 >= timeout_s )) && { echo "timeout waiting for $f" >&2; exit 124; }
      sleep "$POLL_S"
    done
    echo "present: $f"
    ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
