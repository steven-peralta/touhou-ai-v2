# Handoff: generated stages (stage 0)

Written 2026-12-06 for whoever picks this up next. The feature is finished, tested in a container
and in review as merge request !5 (branch `claude/stage-randomizer`, not merged). What is left is
running trained checkpoints on it, putting it into the Runpod evals, and possibly tuning difficulty.

## Goal

The owner asked for a stage randomizer to evaluate the agent on stages it has never seen. It picks
from a pool of enemies and bosses to fight, and those enemies and bosses fire new patterns instead of
reusing the game's. The agent trains on stages 1-5 and is evaluated on stage 6. Stage 6 is a fixed
script, so a good stage 6 score could mean the agent memorised it. Stage 0 is a new stage every
episode.

## What it does

`--stage 0` / `--eval-stages 0` / `--train-stages ...,0` make the env play a generated stage. At each
reset the gym:

1. draws a stage seed from its `np_random`, or uses `generated_seed` if one was given;
2. calls `stage_gen.generate_stage(seed)`, which picks a host stage (1-6, or `--generated-hosts`) and
   writes a new ECL (enemy script) and MSG (dialogue script) for it;
3. registers them as file overrides in the engine (`ecl/ecldata<host>.ecl`, `msg/msg<host>.dat`) and
   starts the host stage.

The host stage provides the background, the starting power and the enemy sprites. The
script, and with it every enemy, path and bullet, is ours. `info` carries `stage_seed` and
`host_stage`. The README section "Generated stages (stage 0)" is the user-facing documentation. Read it
first.

A generated stage has:
- fairy waves for 3000-5000 frames. Each wave has a fairy kind from the host's pool, a formation, a
  path (stop, arc, straight or wander) and a pattern;
- a midboss in 70% of stages, then a boss with 3-5 phases that alternate non-spells with spell cards.
  The cards are named `Random Sign "..."`. Each phase has a life bar and a timer, as in the game;
- a one-line MSG script containing STAGEEND, which the timeline reads when the boss dies. It ends the
  stage the way the real ones end. In practice mode that means the result screen.

## Where things are

| File | What |
|---|---|
| `lib/th06/src/FileSystem.cpp` | `OpenPath` checks for an override (by base name) before reading the archives (`TH06_HEADLESS` only) |
| `lib/th06/src/headless/th06_headless.{h,cpp}` | `th06_set_file_override`, `th06_clear_file_overrides`, `th06_read_game_file`; the `th06_get_state` fix |
| `src/th06_engine.py` | `set_file_override(name, data)`, `clear_file_overrides()`, `read_game_file(name)` |
| `src/ecl.py` | ECL/MSG assembler and disassembler: opcode table, argument formats, `Sub`, `Timeline`, variables, bullet flags |
| `src/stage_gen.py` | the generator: `POOL`, `PatternMaker` (11 pattern families, and 7 heavy ones above difficulty 1), `StageBuilder`, `generate_stage`, the uniqueness check, `simulate`, the CLI (`--seed --hosts --difficulty --watch --simulate --shoot --disasm --check N --profile N`) |
| `src/touhou_gym.py` | `_load_stage()`; params `generated_hosts`, `generated_seed`; caches the original volley shapes per process |
| `src/main.py`, `src/train.py`, `src/callbacks.py`, `src/reward_report.py` | `--generated-hosts` (env `GENERATED_HOSTS`), `--eval-seed` (env `EVAL_SEED`); the eval callback and the reward report reseed their envs with it |

## Decisions made without the owner

These are mine. The owner did not choose them, so change any of them if they disagree.

- **The pool is per host stage.** The engine loads only the current stage's enemy sprite sheet
  (`stgNenm.anm`), so one stage cannot have Cirno and Remilia together. Every stage draws its fairies
  and bosses from one host's pool:

  | Host | Bosses |
  |---|---|
  | 1 | Rumia |
  | 2 | Daiyousei, Cirno |
  | 3 | Meiling |
  | 4 | Koakuma, Patchouli |
  | 5 | Sakuya |
  | 6 | Sakuya, Remilia |

  Daiyousei and Koakuma have no spell-card portrait, so as midboss or boss they fight non-spells only.
  Across many episodes the whole pool comes up. Mixing pools would need the engine to load a second
  enemy ANM into free slots; that is possible but not done.
- **What "unique" means.** Every volley is reduced to a coarse shape: opcode, sprite, counts, speeds
  rounded, spread, and effect flags. A volley whose shape matches one of the 563 shapes in the seven
  original stage scripts (`ecldata1-7`) is nudged and drawn again. Patterns also come from parameter
  ranges and combinations (turning rings, bouncers, re-aiming sprays, gravity rain...) that the game
  does not use in the same way, so the check is a backstop. With the check off, 4 of 7,498 shapes over
  300 stages would have matched; with it on, none match. Bullet *types* (sprites, colours) are the
  game's on purpose: the observation describes bullets by type, and new types would be out of
  distribution for another reason.
- **The eval seed is off by default.** Without `--eval-seed` every eval plays new stages, which is
  noisier. With it, every eval at every checkpoint plays the same stages, which is the setting for
  comparing checkpoints.
- **Difficulty was not tuned** when this was written. Since 2026-12-07 there is `--generated-difficulty` (README, "Generated stages"): 1.0 is the stage described here, 3.0 costs a trained policy about what stage 6 does. Since 2026-12-08 a difficulty above 1 also brings in seven heavy pattern families modelled on what stage 6 does (large and fast bullets, aimed bursts with tails, accelerating bullets, dense rings, slow fields, laser lattices), more boss phases (up to 9) and stages that are mostly their boss; 1.0 is unchanged. The owner asked for this after a death analysis of stage 6 (2026-12-08): the agent's losses there are spread over the last boss's nine phases, whose kinds of pattern stages 1-5 hardly contain.

## How it was verified

Everything was run in a Kennel container (CPU only, the game data from the owner's files share in
`res/game`). Nothing was run on the Runpod pods.

- `python src/stage_gen.py --check 24 --seed 100`: 24 stages, each played twice with an invincible
  player, once without input and once shooting from under the enemies. All 24 ended through their
  own STAGEEND, none had a copied volley, and none had an engine error. Without shooting a stage
  takes 161-308 s, because every boss phase times out; with shooting, 103-191 s.
- 2,000 seeds generate without errors in about 3 ms each. The largest ECL was 72 KB with 48 subs.
  All 11 families, all 6 hosts and all 8 bosses come up.
- Screenshots under Xvfb (`--watch`) show the right sprites, life bars, stars, timer, spell card
  names and bonuses, and the new patterns.
- A tiny CPU training run with `--eval-stages 0 --eval-seed 5`, and a reward report on stage 0, both
  ran. Reseeding gives the same stages again.
- Difficulty, measured by an invincible player standing still:

  | | Hits per minute | Bullets on screen (average) |
  |---|---|---|
  | Generated stages | 4.0-8.6 | 43-97 |
  | Real stages | 7.5-8.9 | 52-150 |

**Not verified:** how a trained agent does on generated stages, whether they are fair to a good
player (no unavoidable walls were seen in the screenshots, but nothing checks for them), the Docker
image build, and the Runpod pipeline with stage 0.

## Next steps

1. **Run a trained checkpoint on it.** Compare stage 0 with stage 6 under the same settings:

   ```bash
   python src/main.py --reward-report --load <ckpt>.zip --eval-stages 0 \
       --n-eval-episodes 30 --n-eval-envs 30 --mortal --eval-seed 1
   ```

   The report JSON lists `stage_seed` and `host_stage` per episode. Replay a bad one with
   `python src/stage_gen.py --seed <stage_seed> --watch`.
2. **Put it into the pod evals** once !5 is merged. `runpod/train.env` evaluates on `--eval-stages 6`.
   `rp.py start --set "EVAL_ARGS=--n-eval-envs 30 --n-eval-episodes 30 --eval-stages 0 --eval-seed 1"`
   would switch the eval. `--eval-stages` is already in `TRAIN_ARGS`; `EVAL_ARGS` comes after it on the
   command line, and argparse keeps the last value. Whether to replace stage 6 or evaluate on both (`--eval-stages 6,0`) is the owner's
   call. Metrics land under `..._stage0` in wandb. Changing the eval in a running run breaks
   comparisons with its earlier evals.
3. **Tune difficulty if the agent finds it easy.** The knobs are in `PatternMaker` (counts, speeds,
   intervals per family) and `StageBuilder.build` (wave gaps, boss phase lengths and life). Use
   `--check` before and after; it prints hits per minute and bullets on screen per stage.
4. Optional: mix pools across hosts (see above), and add more pattern families.

## Gotchas

- **One engine per process, and overrides are global.** The gym clears overrides when it moves from
  stage 0 to a real stage. Code that drives the engine some other way has to call
  `clear_file_overrides()` itself, or the real stage will load the last generated script.
- **`read_game_file` loads the CM and ST archives itself,** because ST is only loaded once a game
  starts. The original volley shapes are read that way once per process, and the CLI does it too
  whenever `res/game` exists.
- **ECL argument sizes come from the real files, not the decomp's headers.** Several instructions
  have different sizes than they appear to (for example `anmsetdeath` is `bbbx`, `exinscall` is `ii`,
  bullet ops are `hhiiffffi`). The formats in `ARG_FORMATS` were matched to the argument sizes found
  in `ecldata1-7`. Before using a new opcode, check its size there.
- **Variables in float arguments are float-encoded IDs,** for example `float(-10005)` for `VAR_F0`.
  Relative angles go through `mathfloatadd`.
- **An enemy holds 12 effects for its whole life** (`Enemy::effectArray`), and a spell card's aura (`spellcardeffect`) is three of them: a boss's fifth card with an aura crashes the engine. The generator gives the aura to a boss's first four cards (`MAX_CARD_AURAS`).
- **`shootoffset` moves where bullets and lasers start** (enemy position + offset) and stays set: `laser_lattice` sets it before every laser and back to zero after the last.
- **Boss phases** chain through life thresholds, timer and death callbacks. A phase sets
  `enemyflagdeath 2` so the boss survives into the next phase, and the final phase uses 3. The END
  sub clears the flag and kills the boss. If a boss never dies, check the callback sub IDs first;
  `--disasm` prints the script.
- **The `th06_get_state` crash:** stepping once more after `OUT_OF_GAME` freed the GUI, and the next
  `get_state` segfaulted. A guard was added. The gym never does this, but `simulate` did, and in a
  `multiprocessing.Pool` that showed up as a hang. `--check` uses a spawn-context
  `ProcessPoolExecutor`.
- **Setting up a fresh container for this:** SDL2 dev packages, premake5 (extract it outside `/tmp`;
  tar failed with a utime error there), xvfb + mesa for `--watch`, and a venv with numpy, gymnasium,
  CPU torch, sb3/sb3-contrib 2.8.0, pillow, PyVirtualDisplay, tqdm and rich.
