// Replays a trace recorded on the native engine (src/web_check.py --trace) on the WebAssembly engine
// with the exported policy. The game must go the same way (score and player position after every
// step), and the observation and the policy's logits must agree to within float rounding.
//
//   node test/parity.mjs <trace.json> <model.onnx> [game dir]
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';
import { Engine, DATA_FILES } from '../js/engine.js';
import { Episode, actionKeys } from '../js/env.js';
import { Policy } from '../js/policy.js';

const here = dirname(fileURLToPath(import.meta.url));
const [tracePath, modelPath, gameDir = join(here, '../../res/game')] = process.argv.slice(2);
if (!tracePath || !modelPath) {
  console.error('usage: node test/parity.mjs <trace.json> <model.onnx> [game dir]');
  process.exit(2);
}
const OBS_TOLERANCE = 1e-5, SUM_TOLERANCE = 1e-3, LOGIT_TOLERANCE = 1e-3;

const trace = JSON.parse(readFileSync(tracePath));
const meta = JSON.parse(readFileSync(modelPath.replace(/\.onnx$/, '.json')));
const files = Object.fromEntries(DATA_FILES.map((name) => [name, readFileSync(join(gameDir, name))]));
const engine = await Engine.create({
  files, wasmBinary: readFileSync(join(here, '../engine/th06.wasm')), log: () => {},
});
ort.env.wasm.numThreads = 1;
const policy = await Policy.load(ort, meta, readFileSync(modelPath));

function digest(obs) {
  const out = {};
  for (const [name, table] of Object.entries(obs)) {
    if (['bullets', 'lasers', 'enemies', 'items'].includes(name)) {
      let sum = 0, weighted = 0;
      for (let i = 0; i < table.rows * table.width; i++) {
        sum += table.data[i];
        weighted += table.data[i] * (1 + (i % table.width));
      }
      out[name] = { rows: table.rows, sum, weighted };
    } else {
      out[name] = Array.from(table.data);
    }
  }
  return out;
}

let failed = false;
for (const recorded of trace.episodes) {
  const where = (i) => `stage ${recorded.stage} step ${i}`;
  const episode = new Episode(engine, { stage: recorded.stage, seed: recorded.seed & 0xffff, lives: recorded.lives,
    shottype: recorded.shottype ?? 0 });
  policy.reset();
  let worstObs = 0, worstLogit = 0, problem = null;
  for (let i = 0; i < recorded.steps.length && !problem; i++) {
    const step = recorded.steps[i];
    const got = digest(episode.observation());
    for (const [name, expected] of Object.entries(step.obs)) {
      if (Array.isArray(expected)) {
        expected.forEach((v, k) => { worstObs = Math.max(worstObs, Math.abs(v - got[name][k])); });
      } else {
        if (expected.rows !== got[name].rows) problem = `${where(i)}: ${got[name].rows} ${name}, the trace has ${expected.rows}`;
        const scale = Math.max(1, Math.abs(expected.sum), Math.abs(expected.weighted));
        if (Math.abs(expected.sum - got[name].sum) > SUM_TOLERANCE * scale ||
            Math.abs(expected.weighted - got[name].weighted) > SUM_TOLERANCE * scale) {
          problem = `${where(i)}: the ${name} table differs (sum ${got[name].sum} against ${expected.sum})`;
        }
      }
    }
    if (worstObs > OBS_TOLERANCE) problem = problem || `${where(i)}: the observation differs by ${worstObs}`;

    const { logits } = await policy.step(episode.observation());
    // the trace's logits are normalized per branch (log-probabilities); normalize ours the same way
    let offset = 0;
    for (const n of meta.action_dims) {
      const branch = Array.from(logits.subarray(offset, offset + n));
      const max = Math.max(...branch);
      const norm = max + Math.log(branch.reduce((a, v) => a + Math.exp(v - max), 0));
      branch.forEach((v, k) => { worstLogit = Math.max(worstLogit, Math.abs(v - norm - step.logits[offset + k])); });
      offset += n;
    }
    if (worstLogit > LOGIT_TOLERANCE) problem = problem || `${where(i)}: the logits differ by ${worstLogit}`;

    const keys = actionKeys(step.action);
    let state;
    for (let f = 0; f < recorded.action_repeat && !episode.done; f++) state = episode.frame(keys);
    if (state.score !== step.score || state.player_x !== step.x || state.player_y !== step.y) {
      problem = problem || `${where(i)}: the game diverged (score ${state.score} at ${state.player_x},${state.player_y}; ` +
        `the trace has ${step.score} at ${step.x},${step.y})`;
    }
    if (episode.done !== step.terminated) problem = problem || `${where(i)}: the episode ${episode.done ? 'ended' : 'did not end'} here`;
  }
  if (problem) {
    failed = true;
    console.log(`FAIL ${problem}`);
  } else {
    console.log(`stage ${recorded.stage}: ${recorded.steps.length} steps the same ` +
      `(observation within ${worstObs.toExponential(1)}, logits within ${worstLogit.toExponential(1)})`);
  }
}
process.exit(failed ? 1 : 0);
