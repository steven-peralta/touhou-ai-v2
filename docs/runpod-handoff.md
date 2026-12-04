# Handoff: run the PPO training on RunPod

Written 2026-12-04 for the agent taking over the RunPod infrastructure. The code side is finished and on
the branch `decomp-engine-gym`; what is left is getting it to build and run on a Linux pod and starting the
training run there. Nothing in this document has been run on Linux. Treat every Linux step as untested
until you have done it.

## Goal

Start one PPO training run on a RunPod pod, from a behaviour-cloned checkpoint, logging to the owner's
wandb project `touhou-ai-v2`. It replaces a run that was started on the owner's MacBook and stopped at
4.6M steps (wandb run `8ma5tzri`), because the observation changed and because the Mac is too slow
(about 370 steps/s, three days for 100M steps).

Done means:

1. The engine library builds on the pod (or in the Docker image) and `src/replay_check.py` reports the
   same result as on the Mac (see "Acceptance check").
2. A PPO run with the settings under "Launch" is running, visible in wandb, and survives the SSH
   session ending.
3. Checkpoints land on a persistent volume, so a pod restart loses at most 100k steps.

## What the project is

An RL agent for Touhou 6 (EoSD), Lunatic difficulty. The game engine is `lib/th06`, a C++ engine built
from the EoSD decompilation, compiled to a shared library (`libth06headless.so`) and driven from Python
through ctypes (`src/th06_engine.py`). The gym is `src/touhou_gym.py`. Training is RecurrentPPO
(sb3-contrib) via `src/main.py`. `README.md` documents all of it; read "Setup", "Headless EoSD engine",
"Docker" and "Observation" before starting.

The engine keeps its state in globals: one engine per process. Training already uses one subprocess per
env. The envs are CPU-only and need no display and no GPU.

## What is not in git and has to be put on the pod

`res/`, `demos/` and `train/` are gitignored. They are on the owner's Mac under the repo root, and the
owner has to upload them (ask the owner how they want to transfer; do not put any of it in the image
or in a public bucket, the game data is copyrighted).

| What | Path on the Mac | Size | Needed for |
|---|---|---|---|
| Game data, patched to 1.02h | `res/game/紅魔郷{CM,ED,IN,MD,ST,TL}.DAT` | the six `.DAT` files (the folder is 321 MB with music, which is not needed) | everything |
| Replays | `res/replays/th06/*.rpy` | 2.6 MB | acceptance check, regenerating demos |
| Demos (already converted) | `demos/replays/*.npz` | 929 MB, 43 episodes, 290,433 steps | pretraining; can be regenerated on the pod instead |

The engine accepts the `.DAT` files with or without the `紅魔郷` prefix (`CM.DAT`, ...), which is the
easier form to move through tools that mangle non-ASCII names. It must be the 1.02h data: 1.00 data
loads but desyncs replays, and the gym prints a warning.

Only checkpoints and demos made after the observation change on this branch are usable. The loader
rejects demos whose shapes do not match, and an old checkpoint fails to load into the new policy.
On the Mac the old demo set was moved to `demos/replays_prev`; do not upload that one.

There is no pretrained checkpoint for the new observation: the checkpoints in `train/pretrained/` on
the Mac are from before the change. Pretraining is part of the pod work (command below). One epoch
took 23 minutes on the Mac's GPU.

## Building on Linux

Two routes. Pick whichever you can get working; the first is the shorter path to a running pod.

**A. Build on the pod** (any Ubuntu 22.04/24.04 image with CUDA and Python 3.12):

```bash
apt-get install -y build-essential libsdl2-dev libsdl2-image-dev libsdl2-ttf-dev
# premake5 binary: https://github.com/premake/premake-core/releases (v5.0.0-beta7 is what the Dockerfile uses)
cd lib/th06 && premake5 --no-asoundlib gmake && make -C build config=release th06headless -j"$(nproc)"
# -> lib/th06/libth06headless.so, which src/th06_engine.py loads from that path
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

PyTouhou (`lib/touhou`, Cython and Rust) does not need building. Only its pure-Python replay parser is
used, straight from the source tree.

**B. The Docker image.** `Dockerfile` has a `th06-builder` stage for the library, written without Docker
available, so it has never been built. `.github/workflows/docker.yml` builds and pushes
`k9rosie/touhou-ai` on pushes to `main` on GitHub, but `origin` is now a self-hosted GitLab
(`ssh.gitlab.k9ros.ie`), and there is no `.gitlab-ci.yml`. Whether a GitHub mirror still exists is an
open question for the owner. The image still builds PyTouhou in its first stage, which is slow
(Rust nightly) and no longer needed for training; dropping that stage is a reasonable simplification
but changes what `src/touhou_gym_pytouhou.py` can do in the image, so check with the owner first.

Things that may need fixing on Linux, in rough order of likelihood:

- The premake download URL or archive layout in the Dockerfile.
- Compiler differences: the Mac build uses Apple clang; Linux will use gcc. The code is the upstream
  portable branch, which upstream builds on Linux, plus `src/headless/` and small `#ifdef TH06_HEADLESS`
  hooks.
- Missing runtime libraries in the final image (`libsdl2-2.0-0`, `libsdl2-image-2.0-0`,
  `libsdl2-ttf-2.0-0` are listed; check `ldd lib/th06/libth06headless.so`).
- `premake5.lua` writes `src/autogenerated/Embeds.hpp`; the folder is created by the script (added on
  this branch, verified from a fresh checkout on macOS only).

## Acceptance check

This is the test that the Linux build is the same game:

```bash
python src/replay_check.py -j "$(nproc)"      # needs res/game and res/replays/th06
```

On the Mac it prints `255/258 stages in sync (game data version 0x102)` and exits non-zero because of
the three stages that are out of sync there too (in replays 63012 and 80096). The same 255 on Linux means the build is good. Fewer means the build plays
differently, and the place to look is floating point: `lib/th06/src/ZunMath.hpp` computes sin, cos, tan
and atan2 in double precision and rounds once to float, and the build uses `-ffp-contract=off`. glibc's
libm and Apple's can differ in the last bit of a double, which could flip a rounding. If that happens,
report it to the owner with the list of failing replays rather than working around it; demos and
checkpoints stay valid either way, only the "exact replay playback" guarantee is affected.

If you regenerate the demos on the pod (`python src/replay_demos.py --out demos/replays -j N`), the
expected summary is `Saved 43 episodes, 290433 agent steps`.

## Launch

Pretraining:

```bash
python src/main.py --pretrain-only --pretrain-demos demos/replays --pretrain-epochs 1 \
  --pretrain-batch-size 1024 --device cuda -o train/
# -> train/pretrained/pretrain-<time>.zip ; the demos take 3.3 GB of RAM once loaded
```

One epoch is deliberate: validation loss rose after the first epoch on the earlier runs. For
reference, the previous checkpoint (old observation) reached 81% direction and 87% focus agreement on
held-out replay steps.

PPO, the settings of the stopped run, which the owner chose:

```bash
WANDB_API_KEY=... python src/main.py --train --load train/pretrained/<checkpoint>.zip \
  --device <cuda or cpu, measure> --n-envs <cores> \
  --n-steps 2048 --batch-size 256 --n-epochs 4 --learning-rate 5e-5 --ent-coef 0.002 \
  --n-eval-envs 1 --n-eval-episodes 5 --eval-freq 500000 \
  --train-stages 1,2,3,4,5 --eval-stages 6 --total-steps 100000000 \
  --game-res-path res/game -o train/
```

- **Do not pass `--headless`** and leave `DISPLAY` unset. Despite the name, that flag starts Xvfb, which
  makes the eval env open a game window and run at 60 fps. It exists for Twitch streaming.
- **wandb key:** the owner has it. Set it as a RunPod secret or pod environment variable. Never write
  it to a file in the repo, the image, or a command that ends up in a log. The entity defaults to the
  owner's account (`WANDB_ENTITY` overrides it).
- **`--n-envs` changes the batch:** each update uses `n_envs x 2048` steps. The Mac run used 18. More
  envs means fewer, larger updates per million steps, which is a training change, not only a speed
  change. Up to roughly 32 is unlikely to matter; if you go far beyond that, tell the owner.
- **Resuming** after a pod restart: the same command with `--load` pointing at the newest file in
  `train/checkpoints/<run>/` (written every 100k steps). The step counter continues from the
  checkpoint.
- Run it under `tmux`/`nohup` or as the container's command so it outlives the SSH session, and keep
  `train/` on the network volume.

## Sizing the pod

Measured on the Mac (M5 Max, 18 envs, everything on CPU):

- One headless env alone runs about 7,800 agent steps/s.
- Collecting a rollout with 18 envs ran at about 4,000 steps/s, so the rollout is limited by policy
  inference and inter-process traffic, not by the game.
- Over the whole run the rate was 370 steps/s. Most of the wall-clock time was the PPO update
  (4 epochs of recurrent sequences over 36,864 steps) on CPU.

So the update is what a GPU should speed up, and cores set the number of envs. A pod with one mid-range
GPU and 16 to 32 vCPUs is the sensible starting point. On the Mac, inference for the rollout was much
faster on CPU than on the integrated GPU (0.6 ms against 9.7 ms per 18-env step); with CUDA that may or
may not hold. Measure a few rollouts with `--device cuda` before committing to a long run, and report
steps/s to the owner.

Memory: an observation is about 49 KB per env step, so the rollout buffer is roughly
`n_envs x 2048 x 49 KB` (1.8 GB at 18 envs, 3.2 GB at 32), plus the env processes.

## Things the owner has not decided

Raise these with the owner; do not decide them yourself.

- **The stage-6 evaluation is noisy.** With `--eval-lives` at its default (mortal) the eval episode
  ends at the first hit, 6 to 12 seconds in, and the mean of 5 episodes showed no trend over the
  first 4M steps (the evaluation at 4.5M, the last one, was the first clearly higher one).
  `train/best/` is therefore picked largely by chance. More eval episodes, or `--eval-lives 0`
  (whole stage, count the hits), would fix it at the cost of longer evals.
- **Bombs.** In the stopped run the agent went from 3.3 bombs per episode to 0.2. The new observation
  adds the deathbomb window, which may change this; watch `rollout/ep_bombs_mean`.
- Whether the GitHub mirror and Docker Hub image are still wanted.

## Reference: the stopped Mac run

For comparison once the new run has some steps (invincible training envs, average hits per stage at
the start and after 4.3M steps; old observation):

| Stage | Hits at start | Hits at 4.3M | Score at start | Score at 4.3M |
|---|---|---|---|---|
| 1 | 23.7 | 4.4 | 1.8M | 4.3M |
| 2 | 33.0 | 6.7 | 5.6M | 9.6M |
| 3 | 47.2 | 10.2 | 8.2M | 20.1M |
| 4 | 63.3 | 24.2 | 9.0M | 19.0M |
| 5 | 38.0 | 21.5 | 1.5M | 6.3M |

Mean episode return went from about -64 to +52; the human replays average +104 on the same reward.
`approx_kl` settled near 0.019 and explained variance near 0.64.

## What to report back

- Whether the replay check matched (the exact line it printed).
- The pod type, `--n-envs`, device, and measured steps/s.
- The wandb run URL and where the checkpoints are stored.
- Anything in the Dockerfile or build you had to change, as a merge request against this branch or `main`.
