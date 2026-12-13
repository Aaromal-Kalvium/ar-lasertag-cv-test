#!/usr/bin/env node
/**
 * Copy the model and runtime binaries into public/ as size-limited chunks.
 * Cloudflare Workers static assets cap each file at 25 MiB, and the RTMO-s
 * graph (38 MB) and the WebGPU/JSEP WASM (29 MB) both exceed that.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync, copyFileSync, rmSync } from 'node:fs';
import { dirname, join } from 'node:path';

const root = new URL('..', import.meta.url).pathname.replace(/\/$/, '');
const CHUNK = 19 * 1024 * 1024;

const outModels = join(root, 'public/models');
const outOrt = join(root, 'public/ort');

function splitIntoChunks(src, destDir, name) {
  if (!existsSync(src)) throw new Error(`missing source: ${src}`);
  const buf = readFileSync(src);
  const parts = Math.max(1, Math.ceil(buf.length / CHUNK));
  mkdirSync(destDir, { recursive: true });
  for (let i = 1; i <= parts; i++) {
    const slice = buf.subarray((i - 1) * CHUNK, Math.min(buf.length, i * CHUNK));
    writeFileSync(join(destDir, `${name}.part${i}`), slice);
  }
  return { file: name, parts, bytes: buf.length };
}


rmSync(outModels, { recursive: true, force: true });
rmSync(outOrt, { recursive: true, force: true });
mkdirSync(outModels, { recursive: true });
mkdirSync(outOrt, { recursive: true });

const rtmo = splitIntoChunks(
  join(root, 'models/rtmo-s/end2end.onnx'),
  outModels,
  'rtmo-s_640.onnx',
);
const ortWasm = splitIntoChunks(
  join(root, 'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm'),
  outOrt,
  'ort-wasm-simd-threaded.jsep.wasm',
);

copyFileSync(
  join(root, 'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs'),
  join(outOrt, 'ort-wasm-simd-threaded.jsep.mjs'),
);

const osnetSrc = join(root, 'models/osnet_raw/osnet-onnx-float/osnet.onnx');
copyFileSync(osnetSrc, join(outModels, 'osnet_x1_0.onnx'));
const osnetBytes = readFileSync(osnetSrc).length;

copyFileSync(join(root, 'models/test_coco.jpg'), join(outModels, 'test_coco.jpg'));
copyFileSync(join(root, 'models/reference_rtmo_s.json'), join(outModels, 'reference_rtmo_s.json'));

const manifest = {
  rtmo,
  osnet: { file: 'osnet_x1_0.onnx', parts: 1, bytes: osnetBytes },
  ortWasm,
};
writeFileSync(join(outModels, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);

for (const [k, v] of Object.entries(manifest)) {
  console.log(`${k}: ${v.file} ${(v.bytes / 1048576).toFixed(1)} MB in ${v.parts} part(s)`);
}
