# Shared paths and helpers for the scripts that run on the pod. Sourced, not executed.
#
# The global volume is mounted at /workspace and keeps everything that has to outlive the pod:
#   $VOL/code.tar.gz            snapshot of the repo, uploaded by `rp.py push`
#   $VOL/data/game/*.DAT        game data (1.02h)
#   $VOL/data/replays/th06/     original-game replays
#   $VOL/data/demos/replays/    demos converted from the replays
#   $RUN/train/                 checkpoints/, best/, pretrained/, reports/ (synced from $LOCAL/train)
#   $RUN/logs/                  job logs (synced from $LOCAL/logs)
#   $RUN/state/                 job, overrides.env, n_envs, done/failed markers
# $RUN is $VOL, or $VOL/runs/<name> on a pod started with rp.py --name <name>.
# The global volume is object storage (no atomic rename, no permission bits, slow small writes), so
# the code runs from local disk and training writes to local disk; sync_up copies results over.

# Runpod puts secrets and pod info into the container's environment (PID 1), but sessions over SSH
# (rp.py start) do not inherit it. Take what the jobs need from there when it is missing.
if [ -r /proc/1/environ ]; then
    while IFS= read -r -d '' kv; do
        case "$kv" in
            WANDB_API_KEY=*|WANDB_ENTITY=*|STREAM_KEY=*|RUNPOD_API_KEY=*|RUNPOD_POD_ID=*|TOUHOU_RUN=*)
                name=${kv%%=*}
                [ -n "${!name:-}" ] || export "$kv" ;;
        esac
    done < /proc/1/environ
fi

VOL=${TOUHOU_VOL:-/workspace/touhou-ai}
CODE=${TOUHOU_CODE:-/opt/touhou-ai}
VENV=${TOUHOU_VENV:-/opt/venv}
LOCAL=${TOUHOU_LOCAL:-/root/touhou}
# A second pod on the same volume (rp.py --name <run>) keeps its own job state, checkpoints, logs and
# code under runs/<run>/ and shares only data/. The default pod uses the volume's top level.
RUN=$VOL${TOUHOU_RUN:+/runs/$TOUHOU_RUN}
STATE=$RUN/state

mkdir -p "$VOL/data" "$RUN"/{train,logs,state} "$LOCAL"/{train,logs} 2>/dev/null || true

log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" >&2; }

# vCPUs this container may use: the cgroup quota if there is one, else what the kernel reports.
# Pods often see all of the host's cores in nproc while being limited by the quota.
vcpus() {
    local quota period
    if [ -r /sys/fs/cgroup/cpu.max ]; then
        read -r quota period < /sys/fs/cgroup/cpu.max
        if [ "$quota" != "max" ] && [ -n "$period" ]; then
            echo $(( (quota + period - 1) / period ))
            return
        fi
    fi
    nproc
}

# Training settings: the committed defaults, then the per-volume overrides from `rp.py start --set`.
load_settings() {
    # shellcheck disable=SC1091
    source "$CODE/runpod/train.env"
    if [ -f "$STATE/overrides.env" ]; then
        # shellcheck disable=SC1091
        source "$STATE/overrides.env"
    fi
}

# Copy new or changed files under $1 to $2 (sequential whole-file writes; the volume cannot rename).
copy_tree() {
    local src=$1 dst=$2 out
    [ -d "$src" ] || return 0
    mkdir -p "$dst"
    out=$(rsync -rW --inplace --size-only --no-perms --no-owner --no-group --omit-dir-times "$src"/ "$dst"/ 2>&1) || true
    # the volume has no permission bits or settable times; rsync complains about each file and then
    # sums up with "some files/attrs were not transferred". Only report when something else went wrong.
    out=$(grep -v -E '^$|failed to set (times|permissions)' <<<"$out" || true)
    if [ -n "$(grep -v 'some files/attrs were not transferred' <<<"$out" || true)" ]; then
        log "copying $src to $dst: $out"
    fi
}

sync_up() {
    local d
    for d in checkpoints best pretrained reports; do
        copy_tree "$LOCAL/train/$d" "$RUN/train/$d"
    done
    # logs grow, so --size-only would skip them; they are small, copy whole
    mkdir -p "$RUN/logs"
    cp -f "$LOCAL"/logs/*.log "$RUN/logs/" 2>/dev/null || true
}

# (both: find fails while a directory does not exist yet, which must not trip set -e in the callers)
# The checkpoint with the most steps, on local disk or on the volume (touhou-ai_<steps>_steps.zip).
latest_checkpoint() {
    find "$LOCAL/train/checkpoints" "$RUN/train/checkpoints" -name 'touhou-ai_*_steps.zip' 2>/dev/null \
        | awk -F'touhou-ai_|_steps.zip' '{print $(NF-1), $0}' | sort -n | tail -1 | cut -d' ' -f2- || true
}

latest_pretrained() {
    find "$LOCAL/train/pretrained" "$RUN/train/pretrained" -name 'pretrain-*.zip' 2>/dev/null \
        | awk -F/ '{print $NF, $0}' | sort | tail -1 | cut -d' ' -f2- || true
}

# Stop this pod through Runpod's API (pods get a pod-scoped RUNPOD_API_KEY and RUNPOD_POD_ID).
stop_self() {
    if [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ]; then
        log "stopping pod $RUNPOD_POD_ID"
        curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
            -d '{"action":"stop"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" >/dev/null \
            || runpodctl stop pod "$RUNPOD_POD_ID" || log "could not stop the pod"
    fi
}
