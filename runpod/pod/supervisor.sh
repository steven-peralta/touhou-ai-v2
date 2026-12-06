#!/usr/bin/env bash
# Runs on the pod, started by entry.sh: bootstraps, then runs the job named in $VOL/state/job with
# a background sync to the volume, restarting it (from the newest checkpoint) when it crashes.
# When the job finishes, or keeps failing, the pod stops itself unless AUTO_STOP=0.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"

# one supervisor per container
exec 9>/tmp/touhou-supervisor.lock
flock -n 9 || { log "supervisor already running"; exit 0; }

job=$(cat "$STATE/job" 2>/dev/null || true)
[ -n "$job" ] || { log "no job in $STATE/job"; exit 0; }
rm -f "$STATE/failed" "$STATE/finished" "$STATE/stop-requested"
echo "$job" > "$STATE/running"

if ! bash "$HERE/bootstrap.sh"; then
    log "bootstrap failed"; echo bootstrap > "$STATE/failed"; rm -f "$STATE/running"; exit 1
fi
load_settings

# children must not inherit the lock (fd 9): a leftover sleep, Xvfb or ffmpeg would keep it held
( while sleep "${SYNC_INTERVAL:-300}"; do sync_up; done ) 9>&- &
sync_pid=$!
trap 'kill $sync_pid 2>/dev/null; sync_up; rm -f "$STATE/running"' EXIT

attempt=0
while :; do
    attempt=$((attempt + 1))
    logfile=$LOCAL/logs/$job-$(date -u +%Y%m%d-%H%M%S).log
    ln -sfn "$logfile" "$LOCAL/logs/current"
    log "job $job, attempt $attempt, log $logfile"
    started=$(date +%s)
    bash "$HERE/pipeline.sh" "$job" > >(tee -a "$logfile") 2>&1 9>&-
    rc=$?
    sync_up
    if [ -f "$STATE/stop-requested" ]; then
        log "stop requested"; rm -f "$STATE/stop-requested"; exit 0
    fi
    if [ $rc -eq 0 ]; then
        log "job $job finished"; date -u > "$STATE/finished"; break
    fi
    # exit code 2 is a setup problem (missing data or key); retrying will not help
    if [ $rc -eq 2 ] || [ $attempt -ge "${MAX_ATTEMPTS:-5}" ]; then
        log "job $job failed (exit $rc), giving up"; echo "$job exit $rc" > "$STATE/failed"; break
    fi
    # a crash after a long healthy run starts the count again
    [ $(( $(date +%s) - started )) -gt 3600 ] && attempt=0
    log "job $job failed (exit $rc), retrying in 60 s"
    sleep 60
done

if [ "${AUTO_STOP:-1}" = 1 ]; then
    kill $sync_pid 2>/dev/null; sync_up
    stop_self
fi
