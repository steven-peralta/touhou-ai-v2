#!/usr/bin/env bash
# Runs on the pod: at container start (from the pod's start command, see rp.py) and on `rp.py start`.
# Starts the supervisor in the background unless one is already running or no job is set.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/common.sh"

if [ ! -f "$STATE/job" ]; then
    log "no job set; start one with: rp.py start <job>"; exit 0
fi
if [ -f "$STATE/finished" ]; then
    log "job $(cat "$STATE/job") finished at $(cat "$STATE/finished"); start another with: rp.py start <job>"; exit 0
fi
if [ -f "$STATE/paused" ]; then
    log "job paused (rp.py stop-job); start it with: rp.py start"; exit 0
fi
if ! flock -n /tmp/touhou-supervisor.lock true; then
    log "supervisor already running"; exit 0
fi
log "starting supervisor for job $(cat "$STATE/job")"
nohup setsid bash "$HERE/supervisor.sh" >> "$LOCAL/logs/supervisor.log" 2>&1 < /dev/null &
