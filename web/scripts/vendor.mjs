// Puts what the page loads besides its own files into vendor/ (after `npm ci`): onnxruntime-web's
// WebAssembly build from node_modules, and Noto Sans JP (OFL), which the game draws its text with
// (stage and music titles, spell card names). The page itself loads nothing from other hosts.
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, writeFileSync } from 'node:fs';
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

// The engine looks for this name in the game directory when the game's own font (MS Gothic) is absent.
const FONT = join(root, 'vendor/NotoSansJP-Regular.ttf');
const FONT_URL = 'https://raw.githubusercontent.com/google/fonts/295d98a7a0c17c68f1341eaeea354e7960ea70d3/ofl/notosansjp/NotoSansJP%5Bwght%5D.ttf';
const FONT_SHA256 = 'c2f3b4d463500a2ddcd3849cded1fceeb9fd6d1c32e6cbecd568453ba50fc68f';
if (!existsSync(FONT)) {
  try {
    const response = await fetch(process.env.FONT_URL || FONT_URL);
    if (!response.ok) throw new Error(`status ${response.status}`);
    const data = Buffer.from(await response.arrayBuffer());
    const sha = createHash('sha256').update(data).digest('hex');
    if (sha !== FONT_SHA256) throw new Error(`unexpected content (sha256 ${sha})`);
    writeFileSync(FONT, data);
    console.log(`downloaded ${FONT}`);
  } catch (error) {
    // Not fatal: without the font the game plays the same and draws no text.
    console.warn(`could not download the font (${error.message}): the game's text will not be drawn`);
  }
}
