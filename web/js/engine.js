// The EoSD engine (lib/th06, compiled to WebAssembly by lib/th06/web/Makefile) behind the same calls
// src/th06_engine.py makes on the native library.
import createTh06 from '../engine/th06.js';

export const IN_GAME = 0, OUT_OF_GAME = 1, EXITED = 2, ERROR = 3;
export const KEY = { SHOOT: 1, BOMB: 2, FOCUS: 4, MENU: 8, UP: 16, DOWN: 32, LEFT: 64, RIGHT: 128, SKIP: 256 };
export const PLAYER_DEAD = 2;
export const DATA_FILES = ['CM.DAT', 'ED.DAT', 'IN.DAT', 'MD.DAT', 'ST.DAT', 'TL.DAT'];

const GAME_DIR = '/game';
const MAX_BULLETS = 640, MAX_ENEMIES = 257;
const BULLET_FIELDS = 13, ENEMY_FIELDS = 6;

// th06_state (th06_headless.h): 4-byte fields in this order, f = float.
const STATE_FIELDS = ['supervisor_state', 'stage', 'score', 'lives', 'bombs', 'power', 'rank', 'deaths', 'bombs_used',
  'f:player_x', 'f:player_y', 'player_state', 'replay_frame', 'misses', 'respawn_timer', 'invulnerable_frames',
  'bomb_active', 'graze', 'items_collected', 'point_items', 'msg_active', 'in_retry_menu', 'boss_present',
  'f:boss_x', 'f:boss_y', 'f:player_hitbox', 'frame', 'input', 'f:boss_life', 'boss_time_left', 'spellcard_active'];

// th06_observation's fields in the order th06_obs_layout reports their offsets: name, row width.
const OBS_FIELDS = [['n_bullets'], ['n_lasers'], ['n_enemies'], ['n_items'], ['player', 9], ['boss', 6],
  ['closest_bullet', 17], ['closest_item', 4], ['closest_enemy', 5], ['bullets', 17, 640], ['lasers', 11, 64],
  ['enemies', 5, 64], ['items', 4, 64]];

export class Engine {
  // files: {name: Uint8Array} of the game's data archives. canvas: where the game is drawn; without
  // one nothing is drawn (the native library's render = 0).
  static async create({ files, canvas = null, wasmBinary = undefined, log = () => {} }) {
    if (canvas) {
      // The game redraws parts of the screen (the frame around the playfield) only when they change,
      // so the canvas must keep what was drawn; SDL then gets this context when it asks for one.
      canvas.getContext('webgl', { alpha: false, depth: true, stencil: false, antialias: false,
        preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    }
    const module = await createTh06({ canvas, wasmBinary, print: log, printErr: log });
    module.FS.mkdir(GAME_DIR);
    for (const [name, data] of Object.entries(files)) {
      module.FS.writeFile(`${GAME_DIR}/${name}`, data);
    }
    const engine = new Engine(module, !!canvas);
    const dir = module.stringToNewUTF8(GAME_DIR);
    const result = module._th06_init(dir, canvas ? 1 : 0);
    module._free(dir);
    if (result !== 0) {
      throw new Error(`the engine failed to start (th06_init: ${result}); are the six .DAT files the game's?`);
    }
    return engine;
  }

  constructor(module, render) {
    this.m = module;
    this.render = render;
    this.statePtr = module._malloc(STATE_FIELDS.length * 4);
    this.scratch = module._malloc(MAX_BULLETS * BULLET_FIELDS * 4);
    const layout = module._malloc(14 * 4);
    module._th06_obs_layout(layout);
    const offsets = Array.from(new Int32Array(module.HEAP32.buffer, layout, 14));
    module._free(layout);
    this.obsPtr = module._malloc(offsets[13]);
    this.obsOffsets = offsets;
  }

  get dataVersion() { return this.m._th06_data_version(); }

  startGame(stage, difficulty, shottype, lives, bombs, seed) {
    this.m._th06_start_game(stage, difficulty, shottype, lives, bombs, seed);
  }

  step(keys) { return this.m._th06_step(keys); }
  setLives(lives) { this.m._th06_set_lives(lives); }
  setBombRefill(on) { this.m._th06_set_bomb_refill(on ? 1 : 0); }
  setSound(on) { this.m._th06_set_sound(on ? 1 : 0); }

  state() {
    this.m._th06_get_state(this.statePtr);
    const ints = new Int32Array(this.m.HEAP32.buffer, this.statePtr, STATE_FIELDS.length);
    const floats = new Float32Array(this.m.HEAPF32.buffer, this.statePtr, STATE_FIELDS.length);
    const state = {};
    STATE_FIELDS.forEach((field, i) => {
      if (field.startsWith('f:')) state[field.slice(2)] = floats[i];
      else state[field] = field === 'score' ? ints[i] >>> 0 : ints[i];
    });
    return state;
  }

  bulletCount() { return this.m._th06_get_bullets(this.scratch, MAX_BULLETS); }
  enemyCount() { return this.m._th06_get_enemies(this.scratch, MAX_ENEMIES); }

  // The gym's observation (th06_obs): flat rows as Float32Arrays, entity tables with their used rows
  // only (`rows` of them). The arrays are views of the engine's memory, valid until the next call.
  observation(livesFraction) {
    this.m._th06_obs(livesFraction, this.obsPtr);
    const heap = this.m.HEAPF32.buffer;
    const counts = new Int32Array(this.m.HEAP32.buffer, this.obsPtr, 4);
    const used = { bullets: counts[0], lasers: counts[1], enemies: counts[2], items: counts[3] };
    const obs = {};
    OBS_FIELDS.forEach(([name, width, max], i) => {
      if (width === undefined) return;
      const rows = max === undefined ? 1 : used[name];
      obs[name] = { rows, width, data: new Float32Array(heap, this.obsPtr + this.obsOffsets[i], Math.max(rows, 1) * width) };
    });
    return obs;
  }
}
