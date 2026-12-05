#!/usr/bin/env bash
# Runs on the pod: one job, or the whole pipeline. Every step skips itself when its output already
# exists, so the same command resumes after a pod restart.
#
#   pipeline.sh pipeline   check (once) -> demos -> pretrain -> train
#   pipeline.sh check      replay sync check (src/replay_check.py)
#   pipeline.sh demos      convert the replays into demos
#   pipeline.sh pretrain   behaviour-clone the demos (skipped if a pretrained model exists)
#   pipeline.sh train      PPO from the newest checkpoint, else from the newest pretrained model
#   pipeline.sh bench      short PPO run without wandb, to measure steps/s (BENCH_DEVICE, BENCH_UPDATES)
set -euo pipefail
source "$(dirname "$0")/common.sh"
load_settings
cd "$CODE"
PY="$VENV/bin/python"
export PYTHONUNBUFFERED=1
JOBS=$(vcpus)

# The game data and the replays are read from local disk: every env loads stage files from the game
# directory, and reads from the volume are slow (the replay check took 3 minutes from local disk and
# had not finished after 25 from the volume).
GAME=$LOCAL/data/game
REPLAYS=$LOCAL/data/replays/th06

need_game() {
    if ! ls "$VOL"/data/game/*CM.DAT >/dev/null 2>&1; then
        log "no game data in $VOL/data/game; upload it with: rp.py push --data"
        exit 2
    fi
    copy_tree "$VOL/data/game" "$GAME"
}

# 0 if there are replays (copied to local disk)
have_replays() {
    ls "$VOL"/data/replays/th06/*.rpy >/dev/null 2>&1 || return 1
    copy_tree "$VOL/data/replays/th06" "$REPLAYS"
}

n_envs() {
    # fixed for the whole run once chosen: n_envs x n_steps is the PPO batch
    if [ -f "$STATE/n_envs" ]; then cat "$STATE/n_envs"; return; fi
    local n=$N_ENVS
    if [ "$n" = auto ]; then
        n=$(( $(vcpus) - 2 )); [ "$n" -gt 32 ] && n=32; [ "$n" -lt 4 ] && n=4
    fi
    echo "$n" > "$STATE/n_envs"
    echo "$n"
}

step_check() {
    need_game
    if ! have_replays; then
        log "check: no replays in $VOL/data/replays/th06, skipping"; return 0
    fi
    log "check: replay_check.py -j $JOBS"
    set +e
    "$PY" src/replay_check.py -j "$JOBS" --replays "$REPLAYS" --game-res-path "$GAME" \
        --json "$LOCAL/logs/replay_check.json" 2>&1 | tee "$LOCAL/logs/replay_check.txt" | tail -5
    set -e
    cp -f "$LOCAL/logs/replay_check.json" "$LOCAL/logs/replay_check.txt" "$STATE/" 2>/dev/null || true
    # the Mac reference is 255/258 and exits non-zero for the 3 known desyncs; report, don't fail
    log "check: $(grep -E 'stages in sync' "$LOCAL/logs/replay_check.txt" | tail -1)"
    touch "$STATE/check.done"
}

demo_count() { { find "$1" -maxdepth 1 -name '*.npz' 2>/dev/null || true; } | wc -l; }

# DEMOS names the demo set: data/demos/$DEMOS on the volume, converted with DEMO_ARGS.
step_demos() {
    need_game
    local vol_demos=$VOL/data/demos/$DEMOS local_demos=$LOCAL/demos/$DEMOS
    if [ -f "$vol_demos/.complete" ] || { [ "$DEMOS" = replays ] && [ "$(demo_count "$vol_demos")" -ge "$EXPECTED_DEMO_EPISODES" ]; }; then
        log "demos: $(demo_count "$vol_demos") episodes in $vol_demos, skipping"; return 0
    fi
    if ! have_replays; then
        log "demos: no replays in $VOL/data/replays/th06 and no demos; upload them with: rp.py push --data"; exit 2
    fi
    if [ -f "$local_demos/.converted" ]; then
        log "demos: $(demo_count "$local_demos") episodes already converted on local disk"
    else
        log "demos: replay_demos.py $DEMO_ARGS -j $JOBS"
        rm -rf "$local_demos"; mkdir -p "$local_demos"
        # replay_demos.py exits non-zero when a replay fails; the episodes of the others are still good
        set +e
        # shellcheck disable=SC2086
        "$PY" src/replay_demos.py --replays "$REPLAYS" --game-res-path "$GAME" \
            --out "$local_demos" -j "$JOBS" $DEMO_ARGS > "$LOCAL/logs/replay_demos-$DEMOS.txt" 2>&1
        set -e
        tail -1 "$LOCAL/logs/replay_demos-$DEMOS.txt"
        grep ERROR "$LOCAL/logs/replay_demos-$DEMOS.txt" | cut -c1-200 | while read -r line; do log "demos: $line"; done || true
        cp -f "$LOCAL/logs/replay_demos-$DEMOS.txt" "$STATE/" 2>/dev/null || true
        if [ "$(demo_count "$local_demos")" -eq 0 ]; then
            log "demos: no episodes converted"; exit 1
        fi
        touch "$local_demos/.converted"
    fi
    log "demos: $(demo_count "$local_demos") episodes, $(du -sh "$local_demos" | cut -f1), copying to the volume"
    copy_tree "$local_demos" "$vol_demos"
    touch "$vol_demos/.complete"
}

# pretraining and PPO read the demos from local disk
local_demos() {
    local vol_demos=$VOL/data/demos/$DEMOS local_demos=$LOCAL/demos/$DEMOS
    if [ "$(demo_count "$local_demos")" -lt "$(demo_count "$vol_demos")" ]; then
        log "copying demos from the volume to local disk"
        mkdir -p "$local_demos"; cp -f "$vol_demos"/*.npz "$local_demos/"
    fi
    echo "$local_demos"
}

step_pretrain() {
    need_game
    if [ -n "$(latest_pretrained)" ]; then
        log "pretrain: $(latest_pretrained) exists, skipping"; return 0
    fi
    step_demos
    local demos; demos=$(local_demos)
    log "pretrain: $PRETRAIN_ARGS on $(demo_count "$demos") demo episodes, device $DEVICE"
    # shellcheck disable=SC2086
    "$PY" src/main.py --pretrain-only --pretrain-demos "$demos" $PRETRAIN_ARGS --device "$DEVICE" \
        --game-res-path "$GAME" -o "$LOCAL/train/"
    sync_up
}

step_train() {
    need_game
    if [ -z "${WANDB_API_KEY:-}" ]; then
        log "train: WANDB_API_KEY is not set (Runpod secret wandb_api_key); see runpod/README.md"; exit 2
    fi
    local load n
    load=$(latest_checkpoint)
    if [ -z "$load" ] && [ -n "${INIT_MODEL:-}" ]; then
        # a run without a checkpoint of its own starts from a model of another run
        load=$VOL/$INIT_MODEL
        [ -f "$load" ] || { log "train: INIT_MODEL $load does not exist"; exit 2; }
    fi
    if [ -z "$load" ]; then
        load=$(latest_pretrained)
        if [ -z "$load" ] && [ "${PRETRAIN:-1}" = 1 ]; then
            step_pretrain; load=$(latest_pretrained)
        fi
    fi
    n=$(n_envs)
    # the imitation term of src/imitation.py reads the demo set $DEMOS (made from the replays if missing)
    local imitation_args=""
    if [ "${IMITATION:-0}" = 1 ]; then
        step_demos
        imitation_args="--imitation-demos $(local_demos) $IMITATION_ARGS"
    fi
    # Twitch: the eval env draws into a virtual display (Xvfb, --headless) and runs at 60 fps
    local stream_args=""
    case "${STREAM_KEY:-}" in ''|'{{'*) ;; *) [ "${STREAM:-1}" = 1 ] && stream_args="--stream --headless" ;; esac
    # resumed runs are new wandb runs; the group keeps the pieces of one run (pod name) together
    export WANDB_RUN_GROUP=${TOUHOU_RUN:-main} WANDB_TAGS=${TOUHOU_RUN:-main}
    # free text for the wandb run's notes (what the run is for); the code adds its own description
    if [ -n "${RUN_NOTES:-}" ]; then export WANDB_NOTES=$RUN_NOTES; fi
    log "train: --n-envs $n --device $DEVICE --load ${load:-<new model>} ${EVAL_ARGS:-} ${LR_ARGS:-} ${REWARD_ARGS:-} ${stream_args} ${imitation_args}"
    # shellcheck disable=SC2086
    "$PY" src/main.py --train ${load:+--load "$load"} --device "$DEVICE" --n-envs "$n" $TRAIN_ARGS ${EVAL_ARGS:-} \
        ${LR_ARGS:-} ${REWARD_ARGS:-} $stream_args $imitation_args --game-res-path "$GAME" -o "$LOCAL/train/"
    sync_up
    touch "$STATE/train.done"
}

step_bench() {
    need_game
    local n updates=${BENCH_UPDATES:-3} load
    n=$(n_envs); load=$(latest_checkpoint); [ -z "$load" ] && load=$(latest_pretrained)
    # BENCH_STREAM=1 includes the stream's cost, recording to a file: a benchmark never goes live
    local stream_args=""
    if [ "${BENCH_STREAM:-0}" = 1 ]; then
        stream_args="--stream --headless"
        mkdir -p "$LOCAL/bench"
        export STREAM_KEY="file:$LOCAL/bench/stream.flv"
    fi
    log "bench: $updates updates, --n-envs $n --device ${BENCH_DEVICE:-$DEVICE} $stream_args"
    # shellcheck disable=SC2086
    WANDB_MODE=offline "$PY" src/main.py --train ${load:+--load "$load"} --device "${BENCH_DEVICE:-$DEVICE}" --n-envs "$n" \
        $TRAIN_ARGS --n-eval-envs 1 $stream_args --eval-freq 1000000000 --total-steps $(( n * 2048 * updates )) \
        --game-res-path "$GAME" -o "$LOCAL/bench/" 2>&1 | grep -E --line-buffered 'fps|total_timesteps|time_elapsed|Error|error' || true
}

case "${1:-pipeline}" in
    pipeline)
        [ -f "$STATE/check.done" ] || step_check
        if [ "${PRETRAIN:-1}" = 1 ] && [ -z "${INIT_MODEL:-}" ] && [ -z "$(latest_checkpoint)" ]; then step_pretrain; fi
        step_train ;;
    check) step_check ;;
    demos) step_demos ;;
    pretrain) step_pretrain ;;
    train) step_train ;;
    bench) step_bench ;;
    *) echo "unknown job $1"; exit 2 ;;
esac
