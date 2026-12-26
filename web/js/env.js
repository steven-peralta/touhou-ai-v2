// One episode of the game as the gym plays it (src/touhou_gym.py): a stage started like stage
// practice on Lunatic, with Reimu A unless another shot is chosen (stage 7 is the Extra stage, at its own difficulty), the empty start skipped, dialogue played through with skip held,
// and a budget of hits. No rewards: the page only watches.
import { IN_GAME, KEY, PLAYER_DEAD } from './engine.js';

export const DIRECTIONS = [0, KEY.UP, KEY.DOWN, KEY.LEFT, KEY.RIGHT, KEY.UP | KEY.LEFT, KEY.UP | KEY.RIGHT,
  KEY.DOWN | KEY.LEFT, KEY.DOWN | KEY.RIGHT];
const DIFFICULTY = 3, START_BOMBS = 3;
// The character and shot, as the game numbers them. The models are trained with Reimu A.
export const SHOTTYPES = ['Reimu A', 'Reimu B', 'Marisa A', 'Marisa B'];
export const EXTRA_STAGE = 7;
const EXTRA_DIFFICULTY = 4; // the only difficulty the Extra stage has
const INVINCIBLE_LIVES = 8;
const PRESPAWN_MAX_FRAMES = 2000, DIALOGUE_MAX_FRAMES = 3600;

export function actionKeys([direction, shoot, focus, bomb]) {
  let keys = DIRECTIONS[direction];
  if (shoot) keys |= KEY.SHOOT;
  if (focus) keys |= KEY.FOCUS;
  if (bomb) keys |= KEY.BOMB;
  return keys;
}

export class Episode {
  // lives: hits the episode survives before it ends (0 = invincible), as the gym's `lives`.
  // shottype: an index into SHOTTYPES.
  constructor(engine, { stage, seed, lives = 1, shottype = 0, bombRefill = false }) {
    this.engine = engine;
    this.stage = stage;
    this.seed = seed;
    this.lives = lives;
    this.shottype = shottype;
    this.expectedLives = lives <= 0 ? INVINCIBLE_LIVES : lives - 1;
    engine.setBombRefill(bombRefill);
    engine.startGame(stage, stage === EXTRA_STAGE ? EXTRA_DIFFICULTY : DIFFICULTY, shottype, this.expectedLives, START_BOMBS, seed);
    for (let i = 0; i < PRESPAWN_MAX_FRAMES; i++) {
      if (engine.step(0) !== IN_GAME) throw new Error(`stage ${stage} ended before it started`);
      if (engine.enemyCount() || engine.bulletCount()) break;
    }
    const state = engine.state();
    this.lastMiss = state.misses;
    this.hits = 0;
    this.frames = 0;
    this.done = false;
    this.cleared = false;
  }

  livesFraction() {
    return this.lives <= 0 ? 1.0 : Math.max(this.expectedLives + 1, 0) / this.lives;
  }

  observation() {
    return this.engine.observation(this.livesFraction());
  }

  // Advance one game frame with these keys held (TouhouGym.step's loop body). Returns the state after it.
  frame(keys) {
    const engine = this.engine;
    let running = engine.step(keys) === IN_GAME;
    for (let i = 0; running && i < DIALOGUE_MAX_FRAMES && engine.state().msg_active; i++) {
      running = engine.step(KEY.SKIP) === IN_GAME;
    }
    this.frames++;

    const state = engine.state();
    const wasHit = state.misses > this.lastMiss;
    this.lastMiss = state.misses;
    const fatal = wasHit && this.lives > 0 && this.expectedLives <= 0;
    if (wasHit) {
      this.hits++;
      if (this.lives > 0) this.expectedLives--;
    }
    if (this.lives <= 0) {
      engine.setLives(INVINCIBLE_LIVES);
    } else {
      // The engine takes the life at the respawn, 30 frames after the hit (see the gym's _frame_reward).
      const pending = state.player_state === PLAYER_DEAD && !fatal ? 1 : 0;
      engine.setLives(Math.min(state.lives, Math.max(this.expectedLives, 0) + pending));
    }
    if (fatal || !running) {
      this.done = true;
      this.cleared = !fatal;
    }
    return state;
  }
}
