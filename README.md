# touhou-ai-v2

## Setup
get the game files (EoSD patched to 1.02h; the official patches are on [ZUN's page](https://www16.big.or.jp/~zun/html/th06.html)) and put them in res/game. The engine needs the six `.DAT` archives, either under their original names (`紅魔郷CM.DAT`, ...) or without the prefix (`CM.DAT`, ...). It does not need the exe.

create the python venv:
```bash
virtualenv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

build the engine (`lib/th06`, see below). On macOS:
```bash
brew install premake sdl2 sdl2_image sdl2_ttf
cd lib/th06 && premake5 gmake && make -C build config=release th06headless
```
On Debian/Ubuntu, install `build-essential libsdl2-dev libsdl2-image-dev libsdl2-ttf-dev` and a [premake5 binary](https://premake.github.io/download), then run `premake5 --no-asoundlib gmake` and the same `make`.

The gym (`src/touhou_gym.py`) runs on this engine. The previous PyTouhou-based gym is kept as `src/touhou_gym_pytouhou.py`, and PyTouhou itself (`lib/touhou`) only needs building if you use that file; `src/replay_check.py` uses just its pure-Python replay parser.

## Headless EoSD engine (lib/th06)

`lib/th06` is the [portable branch](https://github.com/GensokyoClub/th06/tree/portable) of the EoSD 1.02h decompilation (GPL-3.0, upstream commit in `lib/th06/UPSTREAM`), plus a shared library (`libth06headless`, built with `TH06_HEADLESS`) that the gym and the replay checker drive frame by frame. It runs the game's own draw and calc chains, by default with a graphics backend that draws nothing. It takes input from the caller, starts the requested game or replay directly instead of the title menu, and records each stage's end state. Changes to the port:

- sin, cos, tan and atan2 are computed in double precision and rounded once to f32, which matches the original's x87 results. Both builds use `-ffp-contract=off`, so no fused multiply-adds.
- No font is required (without `msgothic.ttc` or `NotoSansJP-Regular.ttf` in the game directory, text is not drawn), the config file is never written back (parallel runs share the game directory), and 1.00 data (`ver0100.dat`) is accepted. `th06_data_version()` reports which version was loaded, and the gym warns when it is not 1.02h.
- Files are opened relative to the game directory passed to `th06_init`, so the host process's working directory is left alone.
- Live play: `th06_start_game` starts one stage like the game's stage practice, with the caller's seed; `th06_step` takes the keys for the frame; `th06_get_bullets/lasers/enemies/items` and `th06_get_state` export what the gym observes. `th06_init(dir, 1)` opens the real game window instead, and then `th06_read_input` reads the keyboard and `th06_read_frame` returns the drawn frame.
- `th06_set_file_override(name, data, size)` makes the game load the caller's bytes in place of a game file (by entry name, such as `ecldata1.ecl`) from the next time it loads it; generated stages use it. `th06_read_game_file` copies a file out of the archives.
- The game records a replay of every live game, as the original does. Its input buffer is fixed at 53998 changes and unchecked in the original, so the library stops recording (not the game) before it overflows.

Build (macOS: `brew install premake sdl2 sdl2_image sdl2_ttf`):
```bash
cd lib/th06 && premake5 gmake && make -C build config=release th06headless   # libth06headless.dylib / .so
```
The game itself builds with `make -C build config=release th06`. It needs the Japanese-named data files and a `msgothic.ttc` font in the game directory.

### Playing the game

```bash
python src/play.py [--fullscreen]
```
This launches the full game (title menu, sound, score file) from `res/game`, building `lib/th06/th06` first if needed. The game needs a Japanese font for its text, so if the game directory has neither `msgothic.ttc` nor `NotoSansJP-Regular.ttf`, the script links a system font there as `msgothic.ttc`. It also sets the windowed flag in the game's config file. The game writes its config, `score.dat`, `log.txt` and saved replays into the game directory, as the original does.

### Replay sync check

```bash
python src/replay_check.py -j 10 [--json out.json] [replay ids...]
```
This plays every replay in `res/replays/th06` through the engine. The game's replay playback reloads each stage's recorded start state, so each stage is checked on its own. For every stage it compares the frame the stage ended on, the score, and the next stage's recorded lives, bombs, power, rank and point items. It exits non-zero if any stage is out of sync, a replay fails or times out, or no replays are found. `src/th06_engine.py` is the ctypes binding. The engine keeps its state in globals, so each replay runs in its own process.

## Cleaning
```bash
make -C lib/th06/build clean
# PyTouhou, if you built it:
python lib/touhou/setup.py clean
cd lib/touhou && cargo clean
```

### Example training flags

```
--train --device cuda --n-steps 2048 --batch-size 256 --n-epochs 4 --learning-rate 1e-4 --ent-coef 0 --action-repeat 2 --n-eval-envs 1 --n-eval-episodes 5 --eval-freq 500000 --train-stages 1,2,3,4,5 --eval-stages 6 --total-steps 200000000 --game-res-path /workspace/game -o /workspace/checkpoint
```

### Recording demonstrations

```
python src/main.py --record --stage 1 --record-episodes 5 --record-dir demos/
```

Controls are limited to the agent's action space: arrow keys to move, Z to shoot, SHIFT to focus, X to bomb. Dialogue and the stage results are skipped for you. ESC (or closing the window) stops recording and saves the episode in progress. Each episode is saved as a compressed `.npz` with `obs/<key>`, `actions`, `rewards`, `terminated` and `stage`. Pass `--mortal` (or `--lives N`) to end an episode on the first (or N-th) hit. Your keys are sampled once per agent step (`--action-repeat` game frames).

### Training from demonstrations

```
python src/main.py --train --pretrain-demos demos/ --pretrain-epochs 10 <usual training flags>
```

Before PPO starts, the policy is behavior-cloned on every `.npz` in the directory (the last 10% of each episode is held out for validation) and the value head is fit to the demos' discounted returns. The cloned model is saved to `<output>/pretrained/<run>.zip` so it can be evaluated on its own with `--load`. `--action-repeat` must match the value the demos were recorded with, and demos recorded before an observation-space change are rejected.

### Demonstrations from replays

```
python src/replay_demos.py --out demos/replays [--difficulties Lunatic] [--shots all] [--stages 1,2,3,4,5]
```
This plays the original-game replays in `res/replays/th06` through the engine and saves each stage as a demo episode in the same `.npz` format as `--record`, so `--pretrain-demos demos/replays` takes them as they are. A stage is only saved if it ended exactly as the replay recorded (the check `src/replay_check.py` does), which guarantees the saved actions belong to the saved situations. The observation is the gym's, taken every `--action-repeat` frames, and the action is the keys the player held on the first frame of each step. The stretch before the first enemy and dialogue are left out, as in the gym. Episodes count as invincible (lives fraction 1.0, every death costs `--hit-penalty`), and the rewards use the gym's reward with the flags given here.

The defaults convert Lunatic replays of all four shot types and leave out stage 6, the held-out eval stage. The gym itself plays Reimu A, so the other shot types add data at the price of a different movement speed and shot. Once loaded for pretraining, demos are held without the padding of their entity tables (`EntityTable` in `src/pretrain.py`), about 7 KB per step: the 290k-step Lunatic set takes 2 GB.

### Pretraining on its own

```
python src/main.py --pretrain-only --pretrain-demos demos/replays --pretrain-epochs 3 --pretrain-batch-size 1024 --device mps -o train/
```
Behavior-clones the demos into a new model (or the one given with `--load`) and saves it to `<output>/pretrained/pretrain-<time>.zip`, without starting PPO or wandb. Continue from it with `--train --load <zip>`, or look at it with `--reward-report` or `--record-video`. One epoch visits every 32-step window of the demos, so each step is seen 32 times per epoch; on the first run validation loss rose after the first epoch. A progress line is printed every minute.

## Web player

`web/` is a page that runs the game and a trained policy in the browser: the engine (`lib/th06`) compiled to WebAssembly and drawn with WebGL, the policy exported to ONNX and run with onnxruntime-web. Nothing runs on a server; the page needs the game's data files and the exported models served beside it.

It plays one stage per episode as the gym does (Lunatic, Reimu A, stage practice start, the empty start and dialogue skipped) for the chosen stage (1-6, or the Extra stage at its own difficulty with full power), shot, seed and lives. "Shot" picks the character: Reimu A is what the models are trained with (the gym's default, `TouhouGym(shottype=...)`); with Reimu B or Marisa A/B the policy drives a character with another speed and shot, which it only knows from the replays it was pretrained on, if any. Beside the game it shows what the policy does: the 3x3 pad and the Z/⇧/X buttons are shaded by how likely the policy holds each key and outlined for the keys actually held, the curve is the value estimate, and "Policy" is the time one inference takes. "Actions" picks the most likely action of each branch (what the eval does) or samples them; "Play" hands the keys to you (arrows, Z, Shift, X) while the policy keeps watching; "Sound" plays the game's sound effects at 1× (no music: the game's MIDI and WAV music are not ported). Generated stages (stage 0) are not offered yet, since the generator is Python.

Build and run it locally (needs the [Emscripten SDK](https://emscripten.org/docs/getting_started/downloads.html) and Node):
```bash
source <emsdk>/emsdk_env.sh
make -C lib/th06/web -j8                 # web/engine/th06.js + th06.wasm
cd web && npm ci && npm run vendor       # web/vendor: onnxruntime-web, and Noto Sans JP for the game's text
mkdir -p game && cp ../res/game/*.DAT game/      # under the names CM.DAT ... TL.DAT
python ../src/export_onnx.py <checkpoint>.zip models/<name>.onnx --name "<shown in the page>"
python -m http.server 8000               # http://localhost:8000
```
`src/export_onnx.py` (needs `onnx` and `onnxruntime`, both in `requirements.txt`) writes the model, a `.json` describing it and `models/index.json`, the list the page offers; it runs the exported graph against the checkpoint on random observations and fails if they differ. Pass `--action-repeat` if the checkpoint was not trained with 2.

How the pieces are kept honest:

- The WebAssembly build uses the same sources and float flags as the native library (`lib/th06/web/Makefile`), and plays the same game: `web/test/parity.mjs` replays a trace recorded natively and compares the score and the player's position after every agent step.
- The policy's input is computed in the library (`th06_obs` in `lib/th06/src/headless/th06_obs.cpp`), not by the gym's Python. `src/web_check.py` plays stages with a checkpoint on the native engine and compares `th06_obs` with `TouhouGym._get_obs` at every step, so run it after changing the observation in either place:
```bash
python src/web_check.py --load <checkpoint>.zip --stages 1,6 --steps 1500 --trace web/test/trace.json
cd web && node test/parity.mjs test/trace.json models/<name>.onnx     # the same game, observations and logits in WebAssembly
```
  On 2026-12-19 both passed for stages 1 and 6 (1,500 steps each): the observations were equal to within 7e-7, the WebAssembly game identical, the logits within 3e-5. On 2026-12-20, with the 2× Extra-stage checkpoint: the Extra stage and stage 6 (4,500 steps each, past the Extra midboss's spell cards and stage 6's 48-laser lattices), observations within 1.3e-6, the WebAssembly game identical, logits within 2e-4.
- The episode logic (`web/js/env.js`: the skipped start, dialogue, the lives budget) is a port of `TouhouGym`'s; the same test covers it, since the trace's episodes must end where the gym's did.

`web/Dockerfile` builds the page as a static site (nginx) without the game data or models; they are mounted at `/srv/game` and `/srv/models`. GitLab CI builds it when the player's sources change and pushes `registry.k9ros.ie/steven/touhou-ai-v2/web` from `main`; steven/infra `k8s/apps/touhou` serves it at `https://touhou.k9ros.ie` (LAN/VPN only) with the data from Garage.

### GitHub Pages

`.github/workflows/pages.yml` publishes the same site to GitHub Pages (on pushes to `main` that touch the player, or by hand), without game data or models: the page reads `config.json` beside it for where they are, and the workflow writes that file from two repository variables.

- **Repository settings:** Settings > Pages > Source = GitHub Actions. Settings > Secrets and variables > Actions > Variables: `WEB_GAME_URL` (the directory with `CM.DAT ED.DAT IN.DAT MD.DAT ST.DAT TL.DAT`) and `WEB_MODELS_URL` (the directory with `index.json` and the `.onnx`/`.json` files `src/export_onnx.py` writes), both `https://` addresses.
- **The bucket** (any S3-compatible store or static host): those two directories readable by anyone, and CORS allowing `GET` from the site's origin (`https://<user>.github.io`, or the custom domain). For an S3 bucket the CORS configuration is:
```json
[{"AllowedOrigins": ["https://<user>.github.io"], "AllowedMethods": ["GET", "HEAD"], "AllowedHeaders": ["*"], "ExposeHeaders": ["Content-Length"], "MaxAgeSeconds": 86400}]
```
  `Content-Length` is exposed for the loading bar; without it the page still loads. Fill it with `aws s3 sync <dir> s3://<bucket>/game/` (and `models/`), or the store's own tool.
- **What may go in a public bucket:** the six `.DAT` files of the original game are ZUN's (images, but also the stage scripts, sounds, music and text), so a public site needs data files you may publish. The engine reads the game's own formats: the files keep their names and the entries the game looks up.
- The engine is GPL-3.0 (`lib/th06/LICENSE`): a public site built from it needs its source public too, which a public repository is.

`web/config.json` in the repository points at the page's own `game/` and `models/`, which is what the cluster's image and a local `http.server` use.

Changes to the engine for the browser, all under `__EMSCRIPTEN__`: sound effects are mixed from `th06_step` instead of a thread (`th06_set_sound`), the drawn frame is not read back, and SDL only takes keys aimed at the canvas. One change applies to every build: when the game's text is drawn with a font whose line is higher than 1 em (the Noto Sans JP fallback, not MS Gothic), the font is set smaller so the line fits the text strip instead of losing its lower half.

## Runpod

`runpod/rp.py` starts, watches and stops training on Runpod pods (any data center, one global volume for data and checkpoints, resume after restarts). See [runpod/README.md](runpod/README.md).

## Docker

The image is built by GitHub Actions on every push to `main` and pushed to `k9rosie/touhou-ai:latest` and `k9rosie/touhou-ai:<commit>`. It has CUDA support and expects a single volume mounted at `/workspace`:

```
/workspace/game    the 1.02h game data (CM.DAT, ED.DAT, IN.DAT, MD.DAT, ST.DAT, TL.DAT, with or without the 紅魔郷 prefix)
/workspace/demos   recorded demonstrations (optional)
/workspace/train   checkpoints, best models and logs (written by the container)
```

Example on a machine with an NVIDIA GPU:

```
docker run --gpus all -v /path/to/workspace:/workspace -e WANDB_API_KEY=... k9rosie/touhou-ai:latest \
  --train --device cuda --n-envs 14 --train-stages 1,2,3,4,5 --eval-stages 6 \
  --pretrain-demos /workspace/demos --ent-coef 0.002 --learning-rate 5e-5 --total-steps 100000000
```

Training needs no display: the training envs never draw, and the eval env only opens a game window when `DISPLAY` is set. `--headless` starts a virtual display (Xvfb), which makes the eval env draw and run at 60 fps; it is only needed for `--stream`.

`--game-res-path` and `-o` default to the paths above inside the container.

### Streaming to Twitch

Add `--stream` to a training command and set `STREAM_KEY` to your Twitch stream key. The eval env is rendered to the stream with a metrics panel beside it (training hits per stage, eval survival, entropy and so on); between evals the panel shows how many steps remain until the next one. Streaming needs a display, so pass `--headless` in Docker:

```
docker run --gpus all -v /path/to/workspace:/workspace -e WANDB_API_KEY=... -e STREAM_KEY=... k9rosie/touhou-ai:latest \
  --train --headless --stream --device cuda ...
```

### Observation

Per entity slot the env reports (see `_get_obs` in `src/touhou_gym.py`):

- **Bullets (17, all 640 slots):** present, position relative to the player at screen and near scale, velocity, hitbox, and a launching flag (visible but not yet lethal). The last seven say what the bullet's script will do to its velocity, since the policy pools bullets as a set and cannot follow one over time: the acceleration this frame (2), whether a direction change is scheduled, the time until it (`frames / 120`), the velocity after it (2; a change aimed at the player uses the player's current position), and whether the bullet bounces off the field edges.
- **Lasers (11, up to 64):** the same position features for the closest point of the beam, plus direction, half width, started/starting flags and the start progress (`frame / start_duration`, 1.0 once the beam is live).
- **Enemies (5, the nearest 64):** present, relative position, hitbox half sizes.
- **Items (4, the nearest 64):** present, relative position, item type. A cleared boss phase or a bomb can put hundreds of items on screen.
- **Player (9):** the hitbox extents, the remaining lives as a fraction of the episode's budget (1.0 when invincible), the bomb stock (`bombs / 8`), the invulnerability left (`invulnerable_time / 360`: a respawn's 240 frames read 0.667, the longest bombs' 360 read 1.0), the shot power (`power / 128`) and the deathbomb window (`frames_left / 8` from the moment a bullet hits until the death is committed, 0 otherwise; a bomb inside it cancels the death).
- **Boss (6):** present, relative position, the health bar (life of the current phase), whether a spell card is active, and the time left in the phase (`frames / 3600`, 1.0 without a timer).

The stage number is not observed, so a held-out stage gives the network no input it has not seen in training. Changing any of these invalidates existing checkpoints and recorded demos (`pretrain.py` rejects demos whose shapes do not match).

### Episodes

An episode is one stage of the original game on Lunatic with Reimu A, started like the game's stage practice (power 0 on stage 1, 64 on stage 2, 128 from stage 3; 3 bombs; rank starts at 16 and moves as in the game). `reset(seed=...)` seeds the stage's random generator, so a seed and a sequence of actions always give the same episode. The empty stretch before the first enemy is skipped, and so are dialogue and the stage results (played through with the skip key held; those frames are not agent frames). The episode ends when the stage is cleared (`cleared` = 1) or on the hit that exhausts the lives budget.

### Generated stages (stage 0)

Stage 0 is a stage the agent has never seen: `src/stage_gen.py` writes a new one for every episode, and the engine plays it in place of a host stage's script. The host stage (1-6, drawn at random; `--generated-hosts` limits the choice) supplies the background, the starting power and the pool of characters to fight: its fairy kinds, and as midboss and boss one of its bosses (stage 1 Rumia; 2 Daiyousei, Cirno; 3 Meiling; 4 Koakuma, Patchouli; 5 Sakuya; 6 Sakuya, Remilia). What they do is new:

- fairy waves: a kind from the pool, a formation (lines, mirrored pairs, side entries), a flight path (stop and leave, arcs, straight crossings, wandering) and a pattern;
- an optional midboss and a boss with 3-5 phases (up to 9 at a higher difficulty, see below), non-spells alternating with spell cards (named `Random Sign "..."`), each with a life bar, a timer and one or two layered patterns, as in the game.

Patterns come from eleven families built on the game's own bullet instructions (spirals, aimed fans, rings, delayed-turn rings, rain with gravity, bouncers, curving flowers, wobbling streams, random-speed clouds, sprays that re-aim at the player, laser fences) with random parameters, so the bullets move like the game's and the observation describes them the same way. None reuses an original pattern: every volley's shape (bullet type, counts, speeds, spread, effect flags) is checked against the 563 shapes in the game's seven stage scripts and nudged when it matches; over 300 generated stages (7,498 volley shapes) none matches. A stage lasts 3-5 minutes when nobody shoots (every boss phase then times out) and 2-3 minutes for a player who keeps shooting.

Above difficulty 1 (see below) a stage also draws from seven heavy families, the kinds of pattern the last stages lean on and stages 1-5 hardly show: comets (an aimed large, fast bullet with sprays fanning out behind it), pinwheels (turning arms of small fans with large bullets on a second wheel), dense aimed rings, lances (large bullets that speed up along their heading to 5-9 px a frame), mine fields (sprays that stop, then drift, until the field is full of slow bullets), scatter (the short bursts a stream of small fairies fires in passing) and laser lattices (10-36 fixed lasers at once, as spokes from the boss, as lanes from above the field or along the sides of a polygon around the boss, with large slow bullets drifting through; every lattice leaves a free gap of 28 px or more on the rows a player uses, measured over 150 of them). They are families with random parameters like the others, and the same check keeps their volleys from matching an original one, so stage 6 stays a stage the agent has not played; but they are modelled on what stage 6 does, so a policy trained on them has seen its kinds of pattern, which stages 1-5 alone do not show.

```
python src/main.py --reward-report --load <ckpt>.zip --eval-stages 0 --n-eval-episodes 30 --n-eval-envs 30 --mortal --eval-seed 1
python src/main.py --train ... --train-stages 1,2,3,4,5 --eval-stages 0 --eval-seed 1     # periodic evals on generated stages
python src/stage_gen.py --seed 1742692732 --watch    # play a stage yourself (the stage_seed of an episode)
python src/stage_gen.py --seed 1742692732            # what is in it (waves, bosses, patterns)
python src/stage_gen.py --check 20                   # self-test: 20 stages, played without and with shooting
python src/stage_gen.py --profile 32                 # the bullets of the real stages against generated ones at difficulty 1-4
python src/main.py --train ... --train-stages 0,1,2,3,4,5 --lives 1 --generated-difficulty 1:3   # one-life training, generated stages of mixed difficulty
```

Metrics for generated stages are logged as stage 0 (`..._stage0`), and every episode's info carries `stage_seed` and `host_stage`; the reward report's JSON lists them per episode. `--eval-seed N` reseeds the eval envs (env i: N + i) before every eval, so each eval plays the same generated stages with the same game seeds and evals at different checkpoints compare like for like; without it every eval plays new ones. The seed fixes the stage completely: `stage_gen.generate_stage(seed)` always gives the same stage.

Difficulty, measured on 24 generated stages against the six real ones by a player who never moves (invincible): 4.0-8.6 hits per minute (real stages 7.5-8.9) with 43-97 bullets on screen on average (real 52-150). Generated stages are on average somewhat easier to stand still in than the real ones.

`--generated-difficulty D` (env `GENERATED_DIFFICULTY`, default 1.0; `stage_gen.py --difficulty D`) makes them harder: above 1 every volley has more bullets, patterns rest less between cycles, bullets are faster, boss phases have more life and time, and the fairy part is longer with its waves closer together (`difficulty_scales` in `src/stage_gen.py`). Above 1 a stage also changes in kind: patterns come from the heavy families with a chance that reaches 60% at difficulty 3, the boss has more phases (3 more at difficulty 3, 4 at most, sharing the fight's life and time, so the fight is no longer but has more patterns), streams of small fairies are longer, a boss may dash about while it fires, and from difficulty 3 two stages in five have only a short fairy part before the boss, as stage 6 does. At 1.0 a seed gives exactly the stage it gave before the setting existed; at another difficulty the same seed gives a different stage. `LOW:HIGH` draws a difficulty from that range for every episode (the episode's is in `info['stage_difficulty']`), so one run can train on easy and hard stages at once.

What the bullets are like (`stage_gen.py --profile 32`: an invincible player who keeps shooting; the share of the bullets on screen that are fast or large, and the share of frames with ten or more lasers up):

| | fast (4.5 px a frame or more) | large (half-width 8 px or more) | frames with a laser lattice | most lasers at once |
|---|---|---|---|---|
| stages 1-5 | 0.7-4.9% | 0-1.5% | 0% | 8 |
| stage 6 | 6.2% | 10.2% | 2.4% | 48 |
| generated, difficulty 1 | 0.2% | 2.1% | 0% | 8 |
| generated, difficulty 2 | 2.8% | 4.9% | 0.8% | 27 |
| generated, difficulty 3 | 4.6% | 8.0% | 2.9% | 34 |
| generated, difficulty 4 | 5.4% | 6.3% | 3.6% | 54 |
| difficulty 3 before the heavy families | 0.4% | 2.4% | 0.2% | 13 |

Measured on 2026-12-08 with a policy trained for 81M steps on stages 1-5 (the eval's deterministic actions, one bomb stock per episode; 32 one-life games and 16 invincible ones per row):

| | one-life clears | length (invincible) | hits + bombs per run | per minute |
|---|---|---|---|---|
| difficulty 2 | 3/32 | 3.2 min | 5.9 | 1.9 |
| difficulty 3 | 2/32 | 4.7 min | 13.0 | 2.7 |
| difficulty 4 | 0/32 | 6.4 min | 24.8 | 3.9 |
| stage 6 | 0/32 | 4.9 min | 10.8 | 2.2 |
| difficulty 3 before the heavy families | 0/32 | 4.6 min | 8.3 | 1.8 |

So for a policy that has not trained on them, stage 6 lies between difficulty 2 and 3, and 4 costs almost twice what stage 6 does. Difficulty 1 is unchanged: about as hard as stage 1 (the same policy cleared 11 of 16 on one life with sampled actions on 2026-12-07, against 13, 9 and 2 of 16 on stages 1, 2 and 3). On one life that policy reaches the end of stages 1 and 2 in most games but only 46%, 41% and 38% of the way through stages 3, 4 and 5 (median), so one-life training on the real stages alone rarely gets to their bosses; on generated stages of difficulty 3 the median one-life game has 1,200 frames of boss fight (140 with the generator as it was before the heavy families).

### Bombs

The action space is `[direction(9), shoot(2), focus(2), bomb(2)]`. Bombs, deaths and respawns are the original game's, except for the bomb refill: a bomb starts on a fresh X press (holding X does not repeat it); a hit opens a deathbomb window of a few frames, and a bomb pressed in it cancels the death; otherwise the death is committed (power items drop, power -16), a life is spent and the player respawns with 240 frames of invulnerability. The game also sets the bomb stock back to 3 at the respawn; the env does not (unless `--bomb-refill`), so an episode has one stock: the 3 bombs it starts with plus any bomb items. A one-life episode, which is what the eval plays, has that budget anyway. With the refill an invincible training env had 3 more bombs after every hit, and the policies trained that way used 7-8 bombs per stage. Reimu A's bomb lasts 300 frames with 360 of invulnerability. The score term pays nothing while a bomb is active and for 75 frames after it ends (its last star items are still flying in), so the star items and kills don't pay back `--bomb-penalty`. Items dropped by enemies the bomb killed can still be picked up later. A hit counts (`hits`, the hit penalty, the lives budget) once the death is committed, so a deathbombed hit costs only the bomb.

### Lives

`--lives N` sets how many hits an episode survives: 0 = invincible (never ends on a hit, as training ran historically), 1 = mortal (the first hit ends it), N = the N-th hit ends it. Score extends and 1up items never add to the budget. `--lives-envs "4:1,10:3"` assigns lives per training env in order (4 mortal envs, then 10 envs with 3 lives); envs not covered use `--lives`. `--mortal-envs N` is shorthand for `"N:1"`. `--eval-lives` (default 1) sets the eval env. Every episode's `info` carries `stage` and `lives`, and training logs each metric per stage (`rollout/ep_hits_mean_stage4`) and per env type (`rollout/ep_hits_mean_invincible|mortal|lives3`), plus `rollout/ep_score_mean_cleared` vs `_died` for envs with lives, `score_per_life` (score / (hits + 1)) and `rollout/ep_reward_score_to_hits`.

### Reward

Per game frame the env rewards score gains and penalizes hits, bombs and incoming bullets (`_frame_reward` in `src/touhou_gym.py`). Where the player stands is not rewarded or penalized: earlier versions charged for standing still and for being near the top, left or right edge, which penalized what good players do (holding a safe spot, going to the top of the screen to collect items). Each term is summed per episode and reported in the step `info` dict as `reward_score`, `reward_hits`, `reward_bomb` and `reward_danger` (their sum is the episode return), next to `hits`, `bombs`, `score`, `cleared`, `frames` and `items` (item pickups, star items included). Training logs them to wandb as `rollout/ep_reward_<term>_mean` and the eval callback as `eval/mean_ep_reward_<term>`. The per-step breakdown is in `info['step_reward']`.

The balance is configurable. The reward formula is the historical one plus the bomb term, but the gym now runs on the original game's logic (`lib/th06`) instead of PyTouhou, so hit timing, bullet patterns, rank and scoring all differ and returns are not comparable with older runs:

| flag | env var | default | purpose |
|---|---|---|---|
| `--hit-penalty` | `HIT_PENALTY` | 2.0 | penalty per hit that leaves lives to spare (every hit in invincible envs) |
| `--fatal-hit-penalty` | `FATAL_HIT_PENALTY` | 5.0 | penalty for the hit that ends an episode in envs with lives |
| `--bomb-penalty` | `BOMB_PENALTY` | 1.0 | penalty per bomb used |
| `--bomb-refill` | `BOMB_REFILL` | off | refill the bomb stock to 3 after every hit (the game's rule; the default is one stock per episode, see above) |
| `--score-reward-scale` | `SCORE_REWARD_SCALE` | 0.1 | multiplier on the `log1p(score_delta / 1000)` score term |
| `--score-reward-cap` | `SCORE_REWARD_CAP` | none | optional per-frame cap on the score term |
| `--danger-weighted-score` | `DANGER_WEIGHTED_SCORE` | off | scale the score term by `1 - min(danger, 1)` so pickups under fire pay less |

All of them are logged to the wandb run config. Demos in `demos/` store rewards computed under the reward that was active when they were recorded, and pretraining fits the value head to their discounted returns; pass `--pretrain-skip-value` to only imitate the actions when that reward no longer matches.

### PPO knobs and the learning rate

`--gamma` (`GAMMA`) and `--gae-lambda` (`GAE_LAMBDA`) override PPO's discount and GAE lambda; unset, a loaded checkpoint keeps its saved values and a new model uses 0.99 / 0.95. `--target-kl` (`TARGET_KL`) enables SB3's early stop of the epoch loop when `approx_kl` exceeds 1.5x the value. Pretraining computes demo returns with the model's gamma.

`--learning-rate` is the level at the start of the run and `--lr-schedule constant|linear` its shape; a linear decay goes from that level to 0 over the steps left in `--total-steps` and is anchored to the loaded step count, so resuming at 60% progress still starts at the flag value. The clip range keeps its own 0.2 -> 0.05 schedule over `--total-steps`, so set `--total-steps` generously up front rather than raising it on a later resume.

`--lr-adaptive` turns on a KL-keyed controller: after each PPO update, `train/approx_kl` above 1.5x `--kl-target` (0.012) divides the LR by 1.5 and below `--kl-target` / 1.5 multiplies it, with a dead band in between. The level is clamped to [`--lr-min`, `--lr-max`] (1e-5, 1e-4), changed at most every `--lr-adapt-every` (5) updates, frozen for the first `--lr-freeze-updates` (20) updates after any (re)start, and logged as `train/adaptive_lr`. The linear shape still applies on top of the adapted level. The current level is saved in the checkpoint and a resume continues from it unless `--lr-reset` is passed. All of these also read the matching env vars (`LR_SCHEDULE`, `LR_ADAPTIVE`, `KL_TARGET`, `LR_MIN`, `LR_MAX`, `LR_ADAPT_EVERY`, `LR_FREEZE_UPDATES`, `LR_RESET`).

### Reward report

```
python src/main.py --reward-report --load train/checkpoints/<run>/<ckpt>.zip --eval-stages 1,2,3,4,5,6 --n-eval-episodes 10 --n-eval-envs 10
```

Runs the loaded policy stochastically (as in training, invincible unless `--lives` or `--mortal` is given) for the given number of episodes on each stage and prints, per stage, the mean per-episode sum of every reward term next to hits, score, frames and item pickups. It also reports the largest score reward collected in any 1 s window (`score_burst_1s_max`) and the score reward collected within ±1 s of a hit (`score_near_hit`), which is what a hit is traded for. The table is also written as JSON (with the per-episode rows) and CSV under `<output>/reports/`. Pass `--hit-penalty` etc. to see what a candidate balance would have paid the same policy.

### Recording a video

```
python src/main.py --record-video out.mp4 --load train/best/<run>/best_model.zip --stage 6
```
