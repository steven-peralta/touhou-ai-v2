# PyTouhou vs EoSD 1.02h: engine audit

How the engine in `lib/touhou/pytouhou` compares with the EoSD decompilation ([GensokyoClub/th06](https://github.com/GensokyoClub/th06); its `master` branch is CC0, while the `portable` branch vendored in `lib/th06` is GPL-3.0). The goal was to play original `.rpy` replays back exactly.

**Status:** this audit is why the project moved to the headless engine in `lib/th06`, which plays 255 of 258 replay stages in sync (`src/replay_check.py`). The gym has moved to that engine too (`src/touhou_gym.py`); the findings below now only describe the PyTouhou fallback (`src/touhou_gym_pytouhou.py`), except where "Already done" says otherwise.

Paths written `decomp:` are relative to the decompilation's `src/`. Paths written `pt:` are relative to `lib/touhou/pytouhou/`.

## How these findings were checked

- **Reviewers:** five reviewers compared the two codebases, one per area. Every finding below was confirmed by reading both sides unless it is marked *suspected*.
- **Re-checks:** I re-read these myself:
  - item motion
  - the rank timer
  - the player and shot hitboxes
  - dialogue being disabled
  - replay inputs landing one frame late
  - circle-pattern angles
  - ECL ops 3 and 6
- **Replay test:** before the fixes listed under "Already done", PyTouhou kept 0 of 258 replay stages in sync; it has not been re-measured since, because the checker now runs on `lib/th06`. Where PyTouhou has a special case the decompilation lacks, the decompilation was taken as the reference: it is meant to compile back to the original machine code byte for byte, and the engine built from it does sync.

## Already done

Fixed in PyTouhou since the audit (the matching entries below are kept for reference and marked *fixed*):

- **Death, deathbomb and respawn:** the state machine is ported from `Player::OnUpdate` and tested.
- **Bomb timings:** duration and invulnerability per shot type are ported.
- **Replay reader:** `T6RP.read` works on Python 3, inputs apply on the frame they were recorded (`iter_keystates`), `fullPowerScoreIdx` is parsed, and `gamerunner.pyx` uses `next()`.
- **Hitboxes:** player 1.25, graze reach +21.25, item pickup reach 20, player shots and the MarisaB laser at half their former size.
- **Bullet patterns:** the angle formulas for ops 67-75 follow `SpawnSingleBullet`, and ops 72 and 73 exist.
- **Rank interpolation:** counts, speeds and shoot intervals use the original integer formulas and clamps; op 77 draws only when the interval is non-zero.
- **Firing:** a direct shot no longer resets the periodic shoot timer, which uses `>=` and stops when the enemy is dead.
- **RNG:** float draws are single precision; ECL ops 6-9 draw and round like the original, and op 7 exists.
- **ECL ops 3, 16 and 17:** the loop counter is always written back; integer divide and modulo truncate toward zero.

Still an approximation: **bomb effects** (`BombData.cpp` has not been ported).

## Tier 1: breaks every replay or most frames (fix first)

1. **Replay inputs land one frame late.** *Fixed, except the stage setup in `scripts/pytouhou`.*
   - Problem: `iter_keystates` yields the previous key through frame F.
   - Original: the key recorded at frame F applies on frame F.
   - Refs: decomp `ReplayManager.cpp:53-57`, pt `formats/t6rp.py:46-53`.
   - Also broken:
     - `T6RP.read` on Python 3 (`ord()` on bytes).
     - `gamerunner.pyx:144` uses `keys.next()`, which only exists in Python 2.
     - The replay setup in `scripts/pytouhou:226`: the previous stage's score and `fullPowerScoreIdx` (byte 12, read as `level.unknown`) are never restored.
2. **Dialogue is disabled.**
   - Problem: `call_msg` and `wait_msg` are `pass`, and the `update_msg` call is commented out.
   - Original: MSG_WAIT holds the timeline, firing and bombing are blocked during dialogue, and time-based rank and the gameplay ticks pause.
   - Refs: decomp `EnemyManager.cpp:316-323`, `Player.cpp:1001,1029`; pt `vm/eclrunner.py:94-103`, `game/game.pyx:298`.
   - Note: the gym's dialogue-skip code depends on this, so fixing it changes the gym.
3. **Frame order.**
   - Problem: the ECL timeline runs before the player. Each enemy runs its script and then moves.
   - Original: player (prio 7), then EnemyManager (prio 9: timeline, then each enemy *moves with last frame's speed, then* runs ECL), effects (10), then bullets (11; items are updated first, before bullets move and before graze/hit).
   - Refs: decomp `ChainPriorities.hpp`, `EnemyManager.cpp:503-537`, `BulletManager.cpp:649`; pt `game/game.pyx` `run_iter`, `game/enemy.pyx:522-548`.
   - Also: in velocity mode the original applies acceleration before moving.
4. **Enemy and bullet slot order.**
   - Problem: PyTouhou appends to a list and iterates in spawn order, and it updates newly appended enemies in the same frame.
   - Original: enemies take the lowest free slot of 256; bullets use a circular slot search; both iterate in slot order.
   - Effect: per-enemy RNG call order differs once a slot has been reused.
   - Refs: decomp `EnemyManager.cpp:94-110`, `BulletManager.cpp:122-151`.
5. **RNG consumers that don't match.** The u16 generator itself is bit-exact (checked for all 65536 seeds); what differs is who calls it, when, and how often.
   - Particles:
     - The original draws RNG lazily, on the effect's first update (prio 10).
     - The cost depends on the effect id: 4 u16 for ids 3–11, 2 u16 for ids 17–18, 0 for the rest.
     - PyTouhou draws 2 doubles (4 u16) in the constructor, immediately.
     - Refs: decomp `EffectManager.cpp:17-160`, pt `game/particle.pyx:25`.
     - PyTouhou also adds particles the original doesn't have: one when a bullet hits the player (`bullet.pyx:130`), and one every frame of a player laser hitting an enemy (`enemy.pyx:396`).
   - ANM op 16 (random sprite) uses Python's `random` instead of the game RNG. Refs: pt `vm/anmrunner.py:204`, decomp `AnmManager.cpp:995`. *Suspected* high impact: whether EoSD's scripts use this op is unchecked.
   - *Fixed:* ECL op 6: the original computes `u32 % range` and draws nothing when range is 0; PyTouhou computes `int(range * rand_double())` and always draws. Refs: decomp `EclManager.cpp:264`, pt `eclrunner.py:283`.
   - *Fixed:* op 77 always drew; the original skips the draw when the interval is 0.
   - Op 121, special function 1: the RNG calls differ.
   - Op 121, special function 8: the original draws random angles; PyTouhou draws none.
6. **Rank.**
   - Time-based rank never fires. The original adds `IncreaseSubrank(100)` every `(10-lives)*240` timeline frames when no dialogue is running; PyTouhou's check `frame % 1920 == 1920` is never true (decomp `EnemyManager.cpp:173-183`).
   - Bombs never lower rank (original −200) and deaths never lower it (original −1600) (`Player.cpp:1040,1080`).
   - An extend adds +2 to rank; the original adds +200 subrank.
   - `ResetRank` is missing from the timer, life and death callbacks.
   - Extra difficulty uses rank bounds 10/32; the original uses 14/18.
   - Between stages PyTouhou resets rank to 16; in the original, rank carries over to the next stage.
   - Rank interpolation (*fixed*):
     - Counts: the original uses integer `rank*(max-min)/32+min`, with counts clamped to at least 1.
     - Speed: the original skips the rank term when speed1 == 0.
     - Interval: the original uses `i += RankLerpInt(i/5, -i/5)`.
     - Refs: decomp `GameManager.hpp:97-105`, `EclManager.cpp:505-579`; pt `enemy.pyx:152-192`.
7. **Hitboxes.** *Fixed.*
   - The player hitbox is 1.25 in the original and 2.0 in PyTouhou (decomp `Player.cpp:1291`, pt `formats/exe.py:53`).
   - Graze reach is bullet half-size + 21.25 in the original and + 21 in PyTouhou.
   - Item pickup reach is 20 in the original and 21 in PyTouhou.
   - Player shot hitboxes are size/2 in the original; PyTouhou treats size as a half-size, so every shot is twice as wide (`ZunMath.hpp:33` vs `enemy.pyx:371`). The MarisaB laser's half-width is 5 in the original and 10 in PyTouhou.
8. **Bullet pattern angles.** *Fixed (the fan order now matches too).*
   - Circle (69/70): the original computes `aim + i·2π/n + layer·angle2 + angle1`. PyTouhou adds π/n when n is even and subtracts angle2·(n−1)/2.
   - Offset circle (71): the original always adds π/n and has no layer term. PyTouhou adds it only when n is odd, plus extra terms.
   - 74 has the same extra term as the circles.
   - Fan: the order differs (the original goes 0, −a, +a, …).
   - Ops 72 and 73 are missing.
   - Refs: decomp `BulletManager.cpp:156-207`, pt `enemy.pyx:198-229`.
9. **Item motion.**
   - Original: spawn velocity is −2.2, then +0.03 per frame up to 3.0.
   - PyTouhou: interpolates −2→0 over 60 frames, then 0→3 over 120.
   - Death drops: the original lerps for 60 frames, then falls at +0.03 per frame; PyTouhou falls at 0.025.
   - Removal: the original removes items at y ≥ 464; PyTouhou at 448.
   - Refs: decomp `ItemManager.cpp:41,138-161`, pt `game/item.pyx:63,170`.

## Tier 2: wrong behavior in common situations

- **Player inputs:**
  - Focus changes speed one frame late.
  - Opposite or triple direction keys give no movement. In the original, up beats down and right beats left.
  - Refs: decomp `Player.cpp:719-764`, pt `player.pyx:335-368`.
- **Fire cadence:**
  - The original fires when `t % rate == delay`. PyTouhou's formula only agrees when the rate divides 30.
  - It is wrong for ReimuA full-power homing (rate 16), ReimuB needles at levels 3–5 (rate 8), and MarisaA levels 3–4. In the original, MarisaA's delay ≥ rate means those shots never fire.
  - Refs: decomp `Player.cpp:46`, pt `player.pyx:230`.
  - The fire timer should be cancelled while dead or spawning, and no new cycle should start during dialogue.
- **Shot types:**
  - ReimuA homing is not implemented (`Player.cpp:197-240`).
  - MarisaA missiles accelerate at 0.3 per frame in the original and 0.15 in PyTouhou, and they lose their lingering explosion damage (`Player.cpp:245,374-428`).
  - Option shots spawn from last frame's option position.
  - The option focus animation is off by one frame, and reversing direction mid-transition jumps instead of continuing.
  - MarisaB: the 0.3× movement slowdown during the bomb is missing.
  - MarisaB laser: the spawn, duration and geometry differ; it uses a stale position and starts at (0,0) on its first frame.
  - Damage during bombs: bullets should do damage/3; bomb damage in spell cards should be /3, or 0 if the bomb started before the spell.
- **Graze and hits:**
  - The original grazes first and then checks the hit in the same frame: a fatal bullet still grazes, and invulnerable contact grazes and then despawns the bullet.
  - PyTouhou checks the hit first and skips the graze.
  - While DEAD or SPAWNING, already-grazed bullets should still despawn on contact.
  - Refs: decomp `BulletManager.cpp:877-904`, `Player.cpp:510-523`; pt `game.pyx:422-469`.
- **Bullet special behaviors:**
  - Acceleration (0x10) should use a fixed vector set at spawn; a duration ≤ 0 means it never stops; it should apply `dur` times, not `dur+1`.
  - Velocity flag (0x20) should apply `dur` times, not `dur+1`.
  - Angle-change flags (0x40/0x80/0x100) slow down at a different rate and in a different order, and other flags shouldn't suppress them.
  - Speed-up (0x01) finishes one frame early.
  - Bounce should use the speed given in ex-float 0.
  - On the frame a bullet finishes its spawn animation, it should also make the extra spawn-phase move.
  - Off-screen removal: bullets with angle or bounce flags get 256 frames of grace in the original; in PyTouhou they can leak and never be removed.
- **Firing** (*fixed*):
  - A direct shot resets the periodic shoot timer; it shouldn't.
  - Periodic shots use `==` where the original uses `>=`, and they keep firing after the enemy dies.
  - Refs: decomp `EclManager.cpp:1124-1134`, pt `enemy.pyx:163,194,586`.
- **Lasers:**
  - Collision uses last frame's state.
  - The active window runs from timer 0 to `duration` inclusive in the original.
  - The original has a small lethal box during warm-up and wind-down; PyTouhou has none.
  - The original checks bullets before lasers.
- **Enemy movement:**
  - Interpolated moves (56/57/59) should use k/D, not k/(D−1).
  - Ops 52/61 should ease as 1−t².
  - Ops 53, 54, 55, 58, 60, 62 and 64 are missing.
  - Op 51 ignores its arg0 offset.
  - Op 43 shouldn't force interpolation mode.
- **Callbacks:**
  - Timeout should fire at the start of the frame with `>=`. It should default to the death sub instead of killing the enemy, honor op 135, kill other non-boss enemies, and reset rank. Its phase timer shouldn't advance during time stop.
  - Life callback: the original uses `<`, clamps life, kills non-bosses, and resets rank.
  - Refs: decomp `EnemyManager.cpp:353-445`.
- **Damage and death:**
  - Enemies should only take damage or die if they have been on screen and are not invisible.
  - The default enemy hitbox is 12×12; PyTouhou uses 0×0.
  - Contact damage should come off life directly, without adding score.
  - Death score applies only to death modes 0 and 1; mode 3 drops nothing.
  - The boss bullet bonus applies only when no spell is active.
  - Enemies killed by a bomb drop items already magnetized.
  - Refs: decomp `EnemyManager.cpp:556-687`.
- **Timeline:**
  - Op 12 (wait for boss) should wait until the boss slot is freed.
  - Interrupts should be indexed and should push the call stack.
  - Op 110 is missing; op 101 raises when its id is ≥ 1.
  - Op 1 should stop the enemy's frame immediately.
  - *Fixed:* op 3 should always write the counter back.
- **Op 121 special functions:**
  - Functions 7, 9, 14 and 16 compute different values.
  - Functions 2, 5, 6, 10, 12 and 15 are missing, and so is op 122.
  - Missing ops in general: 11, 12, 19, 22, 24, 37, 38, 40–42, 44, 80, 89, 91, 110, 122, 125, 130, 134, 135 (7, 72 and 73 have since been added).
  - Unknown opcodes are silently skipped (`eclrunner.py:176-181`).
- **Stage start:**
  - The player should be fully re-initialized every stage (`Player.cpp:1283-1330`).
  - PyTouhou keeps the same `Player` object across stages.

## Tier 3: score and end-of-stage values (matter for checking replays at stage ends)

- **Spell cards:** no bonus when a spell ends. The original gives 2000+10 per bullet, up to 12800, plus the capture bonus `captureScore·(1+secs/10)` (`EclManager.cpp:893-927`).
- **Stage clear:** no stage-clear bonus (`Gui.cpp:1010-1058`). It is triggered by the MSG op `STAGE_RESULTS`, which PyTouhou's `msgrunner` lacks.
- **Point items:**
  - Value depends on difficulty and on the item's y. The original pays the top value when the item is above y=128, otherwise `bottom − (y−128)·mult`, with values per difficulty.
  - The rank bonus is +30 above the line and +3 below.
  - PyTouhou uses the player's y and the Normal-difficulty formula.
- **Star items and graze:**
  - Star value should be `(grazeInStage/3)·10 + 500`, or 100 during a bomb.
  - Graze should reset every stage, stop counting during bombs (1.02b+), and cap at 9999.
- **Power items:** a big power item below full power shouldn't reset the full-power bonus index or add subrank.
- **Extends:** they should be checked against the displayed score (`guiScore`), which climbs toward the real score by its own step rule; at most one extend per frame (`GameManager.cpp:113-156`).
- **Op 119:** item scatter should be ±72; PyTouhou uses ±64.
- **Laser cancel:** star items every 32 px from `startOffset`, with one extra at the laser position for a bonus cancel.
- **Item update timing:** magnet and collection run at the start of the bullet update; the magnet doesn't lag a frame.

## Tier 4: low impact

- **Precision:** the original uses float32 throughout (including `GetRandomF32 = (f32)u32/(f32)0xFFFFFFFF`, which can reach 1.0); PyTouhou uses doubles. This causes slow drift.
- **Table sizes:**
  - Player bullets: 80 in the original, 640 in PyTouhou.
  - Items: 512 in the original, 640 in PyTouhou.
  - When the bullet table is full, the original aborts the whole pattern.
- **Integer ops 16/17** (*fixed*): they should truncate toward zero, as C does; PyTouhou uses Python floor division and modulo.
- **Timeline score −1:** it means 100 in the original (*suspected*).
- **Missing variables:** −10020 and −10023 raise errors.
- **Mirrored enemies:** they should also mirror interpolated motion (low confidence on whether the data uses this).

## Matches the original

- **RNG:**
  - The u16 generator is bit-exact for all seeds, and the u32 composition matches.
  - Seed application and the two initial draws (`%3`, `%8`) match.
- **Engine data:**
  - Shot tables, speeds and power thresholds match; they are read from the exe.
  - The random item table and its 3-spawn counter match.
  - The difficulty mask matches.
  - ECL call/return and variable saving match, as do jump and compare semantics.
  - The variable IDs match.
- **Movement:** clamps and option offset curves match.
- **Collision:** per-bullet-type hit half-sizes match, as does the overlap test.
- **Graze and damage:**
  - Graze gives +500 score and +6 rank; graze happens once per bullet.
  - Damage per enemy is capped at 70 per frame, with score `(dmg/5)·10`.
  - The spell-card rule (≤7 → 1, otherwise /7) matches.
- **Items:** the full-power score table, extend thresholds and the 1up/bomb caps match.
- **Laser:** the hit geometry while fully active matches.
