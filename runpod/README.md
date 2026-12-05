# Training on Runpod

`rp.py` starts, watches and stops the training on [Runpod](https://runpod.io). It needs only Python 3
(standard library) and `ssh`/`rsync`, so it runs from the Mac or any Linux box.

## How it is laid out

- **One global volume, `touhou-ai`.** A Runpod *global volume* mounts in any data center, so the pod is
  placed wherever a suitable GPU is free and a new pod picks up where the last one stopped. The first
  100 GB are free; requests cost a little. It holds:

  | path on the volume (`/workspace/touhou-ai/`) | what |
  |---|---|
  | `code.tar.gz` | the repo as of the last `rp.py push` (git HEAD plus changes to tracked files) |
  | `data/game/` | the 1.02h `.DAT` files |
  | `data/replays/th06/` | original replays (for the replay check and demo conversion) |
  | `data/demos/replays/` | demos (`*.npz`) |
  | `train/` | `checkpoints/`, `best/`, `pretrained/`, `reports/` |
  | `logs/` | job logs |
  | `state/` | the job, `overrides.env`, `n_envs`, finished/failed markers, replay check result |

- **No custom image.** Pods run `runpod/base` (Ubuntu 24.04). At container start the code is unpacked from
  the volume to `/opt/touhou-ai`; `runpod/pod/bootstrap.sh` installs the packages, builds
  `libth06headless.so` and the venv (about 3 minutes), then `runpod/pod/supervisor.sh` runs the job.
  The homelab registry and GitLab are LAN-only, so the code is pushed from wherever `rp.py` runs.
- **Training writes to local disk** and copies `train/` and the logs to the volume every 5 minutes
  (`SYNC_INTERVAL`) and when the job ends. The global volume is object storage: no atomic rename, no
  permission bits, slow small writes.
- **Crashes and restarts resume.** The supervisor restarts a crashed job from the newest checkpoint
  (`touhou-ai_<steps>_steps.zip`, every 100k steps), and a pod restart starts the job again. When the job
  finishes, or fails 5 times in a row, the pod stops itself (`AUTO_STOP=1`).
- **Secrets** are Runpod secrets, never files: `touhou_ai_wandb_key` (→ `WANDB_API_KEY`) and
  `touhou_ai_twitch_stream_key` (→ `STREAM_KEY`; with it the eval env is streamed to Twitch).

## Once

```bash
runpodctl doctor                    # or put RUNPOD_API_KEY in the environment
python runpod/rp.py setup           # global volume, wandb secret, Twitch secret (optional), your SSH key
```

## Running

```bash
python runpod/rp.py gpus            # what `up` would try, cheapest first
python runpod/rp.py launch          # up + push --data + start pipeline
python runpod/rp.py status          # pod, job state, newest checkpoint, GPU, log tail
python runpod/rp.py logs -f         # follow the job log (logs supervisor / logs entry for the others)
python runpod/rp.py ssh             # shell on the pod (or: rp.py ssh <command>)
python runpod/rp.py restart         # stop the job, push the code, start again from the newest checkpoint
python runpod/rp.py pull            # download best/ and pretrained/ into train/runpod/
python runpod/rp.py down            # stop the job cleanly and delete the pod; the volume stays
```

`up` tries the GPU types in `GPUS` (rp.py) cheapest first on Runpod's secure cloud, needing at least
16 vCPUs and 60 GB of RAM per GPU and at most $1.20/h (`--min-vcpu`, `--min-ram`, `--max-price`,
`--gpu`, `--datacenter`). Community-cloud hosts accept a global volume when the pod is created but
cannot mount it, so `--cloud COMMUNITY` only works without one; `up` terminates a pod whose container
cannot start and moves on.

Jobs (`rp.py start <job>`), each skipping what is already done:

| job | does |
|---|---|
| `pipeline` | `check` once, `pretrain` if there is no checkpoint, then `train` |
| `check` | `src/replay_check.py` (needs `data/replays/th06`); the result is in `state/replay_check.txt` |
| `demos` | `src/replay_demos.py`, unless the volume already has the 43 demo episodes |
| `pretrain` | behaviour cloning on the demos, unless a pretrained model exists |
| `train` | PPO from the newest checkpoint, else from the newest pretrained model |
| `bench` | 3 PPO updates without wandb, to measure steps/s (on the pod: `BENCH_DEVICE=cpu`, `BENCH_UPDATES=2`, `BENCH_STREAM=1` to include the stream, recorded to a file instead of going live) |

The settings are in `runpod/train.env` (the PPO flags of the stopped Mac run, `N_ENVS`, `DEVICE`,
`STREAM`, ...). Override one on the volume without a commit: `rp.py start --set DEVICE=cpu`.
`N_ENVS=auto` picks vCPUs - 2 (at most 32) once and keeps it in `state/n_envs`, because
`n_envs x n_steps` is the batch of one update; delete that file to choose again.

A run that continues from a checkpoint or a pretrained model prints no progress table (SB3 keeps the
loaded model's `verbose=0`), so a quiet job log is normal: watch wandb, or the newest checkpoint in
`rp.py status`. Measured on a secure RTX 3090 pod (32 vCPUs, 30 envs, CUDA, streaming on): about
630 steps/s; pretraining one epoch takes 21 minutes.

### More than one run

`rp.py --name <run> ...` works on a second pod with its own checkpoints, logs and settings under
`runs/<run>/` on the volume; the game data, replays and demo sets in `data/` are shared. Its wandb
runs are grouped and tagged with the name. The settings that make a run differ:

| setting | does |
|---|---|
| `DEMOS`, `DEMO_ARGS` | the demo set (`data/demos/$DEMOS`) and how to make it from the replays, e.g. `DEMOS=reimu-a` with `DEMO_ARGS=--shots ReimuA` |
| `INIT_MODEL` | a run without a checkpoint starts from this model (a path under the volume root) instead of pretraining |
| `IMITATION=1`, `IMITATION_ARGS` | PPO keeps imitating the demo set: every minibatch adds `coef x NLL` of the human actions to the PPO loss, the weight falling linearly to zero (`src/imitation.py`). wandb gets `imitation/coef`, `imitation/nll` and, on held-out demo windows, `imitation/val_nll`, `val_acc_direction`, `val_acc_focus` |
| `RUN_NOTES` | free text for the notes of the wandb run; a run with the imitation term adds its own description |

The run of 2026-12-05 that continues the Reimu A pretrained model with the imitation term:

```bash
python runpod/rp.py --name reimu-a-imitation up
python runpod/rp.py --name reimu-a-imitation push
python runpod/rp.py --name reimu-a-imitation start train --set DEMOS=reimu-a --set "DEMO_ARGS=--shots ReimuA" \
    --set STREAM=0 --set N_ENVS=30 --set IMITATION=1 \
    --set INIT_MODEL=runs/reimu-a/train/pretrained/pretrain-2026-12-05_07-10-56.zip
```

The imitation term holds its demos in memory (12 KB a step, so `--imitation-max-steps 3000000` is
37 GB and takes about 9 minutes to load at every start) and adds about 20 s to an update.

Uploading data: `rp.py push --data` sends `res/game` and `res/replays/th06`; `--demos` sends
`demos/replays` (929 MB, or let the `demos` job regenerate them from the replays).
