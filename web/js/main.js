// The page: loads the game data and the models, then runs episodes with the policy choosing the keys.
import * as ort from '../vendor/ort/ort.wasm.min.mjs';
import { Engine, DATA_FILES, KEY } from './engine.js';
import { Episode, DIRECTIONS, SHOTTYPES, actionKeys } from './env.js';
import { Policy } from './policy.js';

const FRAME_MS = 1000 / 60;
const MAX_CATCH_UP_FRAMES = 6;   // after a slow frame or a hidden tab the game slows down instead of jumping
const MAX_SPEED_BUDGET_MS = 12;  // "Max" speed: as many frames as fit in this much of a display frame
const NEXT_EPISODE_MS = 2500;
const VALUE_HISTORY = 560;

const $ = (id) => document.getElementById(id);
const ui = {
  canvas: $('canvas'), overlay: $('overlay'), overlayText: $('overlay-text'), progress: $('progress'),
  model: $('model'), stage: $('stage-select'), shot: $('shot'), seed: $('seed'), dice: $('dice'), lives: $('lives'),
  actions: $('actions'), speed: $('speed'), loop: $('loop'), sound: $('sound'), takeover: $('takeover'),
  start: $('start'), pause: $('pause'), status: $('status'), dpad: $('dpad'), value: $('value'), stats: $('stats'),
};

let engine = null;
let config = null;             // loadConfig(): where the game data and the models are
let models = [];              // the entries of models/index.json
const policies = new Map();   // file -> Policy
let policy = null;
let episode = null;
let paused = false;
let busy = false;
let keys = 0;                 // the keys held for the current agent step
let frameInStep = 0;
let lastTime = 0;
let owed = 0;                 // game frames due, fractional
let nextEpisodeAt = 0;
let startRequested = false;   // Start/Restart was pressed: the next tick starts an episode
let values = [];
let inferenceMs = 0;
let fps = 0, fpsFrames = 0, fpsSince = 0;
const held = new Set();       // keyboard keys held (the player's, for "Play")

function overlay(text, progress = null) {
  ui.overlay.classList.toggle('hidden', text === null);
  ui.overlayText.textContent = text ?? '';
  ui.progress.hidden = progress === null;
  if (progress !== null) ui.progress.value = progress;
}

async function fetchBytes(url, onProgress) {
  const response = await fetch(url).catch(() => {
    // the browser does not say why: the host is down, or it does not allow this page's origin (CORS)
    throw new Error(`${url} could not be fetched`);
  });
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = Number(response.headers.get('content-length')) || 0;
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received, total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

// Where the game's data files and the models are: config.json beside the page, with directories
// relative to the page or full URLs on another host (which must allow this page's origin with
// CORS). Without the file they are the page's own game/ and models/.
async function loadConfig() {
  const config = { game: 'game/', models: 'models/' };
  const response = await fetch('config.json', { cache: 'no-cache' }).catch(() => null);
  if (response && response.ok) Object.assign(config, await response.json());
  for (const key of ['game', 'models']) {
    config[key] = new URL(config[key].replace(/\/?$/, '/'), document.baseURI).href;
  }
  return config;
}

async function load() {
  overlay('Loading', 0);
  config = await loadConfig();
  const done = new Array(DATA_FILES.length).fill(0);
  const report = () => ui.progress.value = done.reduce((a, b) => a + b, 0) / DATA_FILES.length;
  const [index, ...data] = await Promise.all([
    fetch(`${config.models}index.json`).then((r) => {
      if (!r.ok) throw new Error(`${config.models}index.json: ${r.status}`);
      return r.json();
    }),
    ...DATA_FILES.map((name, i) => fetchBytes(`${config.game}${name}`, (received, total) => {
      done[i] = total ? received / total : 0;
      report();
    })),
  ]);
  models = index;
  if (!models.length) throw new Error('models/index.json lists no models');
  for (const meta of models) ui.model.add(new Option(meta.name, meta.file));

  const files = Object.fromEntries(DATA_FILES.map((name, i) => [name, data[i]]));
  // The game's text (dialogue, spell card names) needs a Japanese font; without one it is not drawn.
  const font = await fetch('vendor/NotoSansJP-Regular.ttf').then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null);
  if (font) files['NotoSansJP-Regular.ttf'] = new Uint8Array(font);
  engine = await Engine.create({ files, canvas: ui.canvas, log: (line) => console.debug(line) });

  ort.env.wasm.wasmPaths = new URL('../vendor/ort/', import.meta.url).href;
  ort.env.wasm.numThreads = 1;
  await selectModel();
  ui.start.disabled = false;
  overlay(null);
  ui.status.textContent = '';
}

async function selectModel() {
  const meta = models.find((m) => m.file === ui.model.value);
  if (!policies.has(meta.file)) {
    ui.status.textContent = `Loading ${meta.name}`;
    const bytes = await fetchBytes(`${config.models}${meta.file}`, () => {});
    policies.set(meta.file, await Policy.load(ort, meta, bytes, { executionProviders: ['wasm'] }));
    ui.status.textContent = '';
  }
  return policies.get(meta.file);
}

// The caller holds `busy` (tick does), so no frame runs while the game is replaced.
async function startEpisode() {
  startRequested = false;
  try {
    policy = await selectModel();
    policy.reset();
    const seed = Math.min(Math.max(Number(ui.seed.value) | 0, 0), 65535);
    ui.seed.value = seed;
    engine.setSound(false); // the skipped start of the stage is silent
    episode = new Episode(engine, { stage: Number(ui.stage.value), seed, lives: Number(ui.lives.value),
      shottype: Number(ui.shot.value) });
    applySound();
    values = [];
    frameInStep = 0;
    keys = 0;
    owed = 0;
    nextEpisodeAt = 0;
    paused = false;
    ui.pause.disabled = false;
    ui.pause.textContent = 'Pause';
    ui.start.textContent = 'Restart';
    ui.status.textContent = '';
  } catch (error) {
    episode = null;
    ui.status.textContent = String(error.message || error);
    console.error(error);
  }
}

function applySound() {
  // Sound is mixed a frame at a time, so it only makes sense at the game's own speed.
  if (engine) engine.setSound(ui.sound.checked && ui.speed.value === '1');
}

function playerKeys() {
  let k = 0;
  if (held.has('ArrowUp')) k |= KEY.UP;
  else if (held.has('ArrowDown')) k |= KEY.DOWN;
  if (held.has('ArrowRight')) k |= KEY.RIGHT;
  else if (held.has('ArrowLeft')) k |= KEY.LEFT;
  if (held.has('KeyZ')) k |= KEY.SHOOT;
  if (held.has('KeyX')) k |= KEY.BOMB;
  if (held.has('ShiftLeft') || held.has('ShiftRight')) k |= KEY.FOCUS;
  return k;
}

// One game frame. Every action_repeat frames the policy sees the game and chooses the keys.
async function advanceFrame() {
  if (frameInStep === 0) {
    const started = performance.now();
    const { logits, value } = await policy.step(episode.observation());
    inferenceMs += (performance.now() - started - inferenceMs) * 0.05;
    const action = policy.action(logits, ui.actions.value === 'sampled' ? Math.random : null);
    keys = actionKeys(action);
    values.push(value);
    if (values.length > VALUE_HISTORY) values.shift();
    showPolicy(logits);
  }
  const state = episode.frame(ui.takeover.checked ? playerKeys() : keys);
  frameInStep = (frameInStep + 1) % policy.meta.action_repeat;
  showKeys(ui.takeover.checked ? playerKeys() : keys);
  if (episode.done) {
    const seconds = Math.round(episode.frames / 60);
    ui.status.textContent = episode.cleared
      ? `Cleared in ${seconds} s, ${episode.hits} ${episode.hits === 1 ? 'hit' : 'hits'}`
      : `Hit after ${seconds} s`;
    ui.pause.disabled = true;
    nextEpisodeAt = ui.loop.checked ? performance.now() + NEXT_EPISODE_MS : 0;
  }
  return state;
}

async function tick(now) {
  requestAnimationFrame(tick);
  const elapsed = Math.min(now - lastTime, FRAME_MS * MAX_CATCH_UP_FRAMES);
  lastTime = now;
  if (busy) return;
  busy = true;
  try {
    if (episode && episode.done && nextEpisodeAt && now >= nextEpisodeAt) {
      ui.seed.value = (Number(ui.seed.value) + 1) % 65536;
      startRequested = true;
    }
    if (startRequested) {
      await startEpisode();
      return;
    }
    if (!episode || episode.done || paused) return;

    const speed = ui.speed.value;
    let state = null;
    if (speed === 'max') {
      const until = performance.now() + MAX_SPEED_BUDGET_MS;
      while (!episode.done && performance.now() < until) {
        state = await advanceFrame();
        fpsFrames++;
      }
    } else {
      owed += (elapsed / FRAME_MS) * Number(speed);
      for (; owed >= 1 && !episode.done; owed -= 1) {
        state = await advanceFrame();
        fpsFrames++;
      }
    }
    if (now - fpsSince >= 500) {
      fps = (fpsFrames * 1000) / (now - fpsSince);
      fpsFrames = 0;
      fpsSince = now;
    }
    if (state) showStats(state);
    drawValues();
  } catch (error) {
    episode = null;
    overlay(String(error.message || error));
    throw error;
  } finally {
    busy = false;
  }
}

// --- the side panel ---

// the 3x3 pad's cells in reading order, as indices into DIRECTIONS (neutral in the middle)
const PAD = [KEY.UP | KEY.LEFT, KEY.UP, KEY.UP | KEY.RIGHT, KEY.LEFT, 0, KEY.RIGHT, KEY.DOWN | KEY.LEFT, KEY.DOWN,
  KEY.DOWN | KEY.RIGHT].map((k) => DIRECTIONS.indexOf(k));
const ARROWS = ['↖', '↑', '↗', '←', '·', '→', '↙', '↓', '↘'];
const padCells = PAD.map((_, i) => {
  const cell = document.createElement('div');
  cell.innerHTML = `<i></i><b>${ARROWS[i]}</b>`;
  ui.dpad.append(cell);
  return cell;
});
const keyCells = { shoot: $('key-shoot'), focus: $('key-focus'), bomb: $('key-bomb') };

function softmax(logits) {
  const max = Math.max(...logits);
  const weights = Array.from(logits, (v) => Math.exp(v - max));
  const total = weights.reduce((a, b) => a + b, 0);
  return weights.map((w) => w / total);
}

// How likely the policy holds each key: the shading behind the pad and the buttons.
function showPolicy(logits) {
  const direction = softmax(logits.subarray(0, 9));
  padCells.forEach((cell, i) => { cell.firstChild.style.opacity = direction[PAD[i]]; });
  ['shoot', 'focus', 'bomb'].forEach((name, i) => {
    keyCells[name].lastChild.style.opacity = softmax(logits.subarray(9 + 2 * i, 11 + 2 * i))[1];
  });
}

// The keys held this frame: the outlined cells.
function showKeys(k) {
  const direction = DIRECTIONS.indexOf(k & (KEY.UP | KEY.DOWN | KEY.LEFT | KEY.RIGHT));
  padCells.forEach((cell, i) => cell.classList.toggle('on', PAD[i] === direction));
  keyCells.shoot.classList.toggle('on', !!(k & KEY.SHOOT));
  keyCells.focus.classList.toggle('on', !!(k & KEY.FOCUS));
  keyCells.bomb.classList.toggle('on', !!(k & KEY.BOMB));
}

function showStats(state) {
  const rows = [
    ['Score', state.score.toLocaleString()],
    ['Hits', episode.hits],
    ['Bombs', `${state.bombs_used} used, ${state.bombs} left`],
    ['Time', `${(episode.frames / 60).toFixed(0)} s`],
    ['Value', values.length ? values[values.length - 1].toFixed(2) : ''],
    ['Policy', `${inferenceMs.toFixed(1)} ms`],
    ['Speed', `${fps.toFixed(0)} fps`],
  ];
  ui.stats.innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join('');
}

// The value estimate (the return the policy expects from here) over the last steps.
function drawValues() {
  const c = ui.value.getContext('2d');
  const { width, height } = ui.value;
  c.clearRect(0, 0, width, height);
  if (values.length < 2) return;
  const low = Math.min(...values, 0), high = Math.max(...values, 1);
  c.strokeStyle = '#e0525f';
  c.lineWidth = 2;
  c.beginPath();
  values.forEach((v, i) => {
    const x = (i / (VALUE_HISTORY - 1)) * width;
    const y = height - 4 - ((v - low) / (high - low)) * (height - 8);
    if (i) c.lineTo(x, y);
    else c.moveTo(x, y);
  });
  c.stroke();
}

// --- controls ---

ui.start.addEventListener('click', () => { startRequested = true; });
ui.pause.addEventListener('click', () => {
  paused = !paused;
  ui.pause.textContent = paused ? 'Resume' : 'Pause';
});
ui.dice.addEventListener('click', () => { ui.seed.value = Math.floor(Math.random() * 65536); });
ui.sound.addEventListener('change', applySound);
ui.speed.addEventListener('change', applySound);
ui.takeover.addEventListener('change', () => { if (ui.takeover.checked) ui.canvas.focus(); });
ui.loop.addEventListener('change', () => {
  if (episode && episode.done) nextEpisodeAt = ui.loop.checked ? performance.now() + NEXT_EPISODE_MS : 0;
});

const GAME_KEYS = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'KeyZ', 'KeyX', 'ShiftLeft', 'ShiftRight']);
window.addEventListener('keydown', (event) => {
  if (!ui.takeover.checked || !GAME_KEYS.has(event.code) || event.target.matches('input, select')) return;
  held.add(event.code);
  event.preventDefault();
});
window.addEventListener('keyup', (event) => held.delete(event.code));
window.addEventListener('blur', () => held.clear());

SHOTTYPES.forEach((name, i) => ui.shot.add(new Option(name, i)));
showKeys(0);
requestAnimationFrame((now) => {
  lastTime = fpsSince = now;
  requestAnimationFrame(tick);
});
load().catch((error) => {
  overlay(String(error.message || error));
  console.error(error);
});
