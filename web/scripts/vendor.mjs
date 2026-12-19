// Copies what the page loads from node_modules into vendor/ (after `npm ci`): onnxruntime-web's
// WebAssembly build. The page loads nothing from other hosts.
import { cpSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const dist = join(root, 'node_modules/onnxruntime-web/dist');
const out = join(root, 'vendor/ort');
mkdirSync(out, { recursive: true });
for (const file of ['ort.wasm.min.mjs', 'ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
  cpSync(join(dist, file), join(out, file));
}
console.log(`copied onnxruntime-web to ${out}`);
