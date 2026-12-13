#!/usr/bin/env node
/**
 * Vite emits onnxruntime's bundled asyncify WASM as a static asset because the
 * ORT module references it with `new URL(...)`. This app always sets
 * ort.env.wasm.wasmPaths to the chunked JSEP build, so that asset is never
 * fetched. Remove it: it is 28 MB and would exceed the 25 MiB per-asset limit.
 */
import { readdirSync, rmSync, statSync } from 'node:fs';
import { join } from 'node:path';

const dir = new URL('../dist/assets', import.meta.url).pathname;
let removed = 0;
for (const name of readdirSync(dir)) {
  if (/asyncify.*\.wasm$/.test(name)) {
    const p = join(dir, name);
    const size = statSync(p).size;
    rmSync(p);
    removed++;
    console.log(`removed unused ${name} (${(size / 1048576).toFixed(1)} MB)`);
  }
}
if (removed === 0) console.log('no unused wasm assets in dist');
