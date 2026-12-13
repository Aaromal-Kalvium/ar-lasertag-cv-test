import { readFile, stat } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { defineConfig, type Plugin } from 'vite';

// Cross-origin isolation enables SharedArrayBuffer, so onnxruntime-web can use
// multi-threaded WASM. The deployed Worker sets the same headers.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
} as const;

const MIME: Record<string, string> = {
  '.mjs': 'text/javascript',
  '.js': 'text/javascript',
  '.wasm': 'application/wasm',
};

/**
 * The dev server refuses to serve files from public/ when the browser imports
 * them as ES modules. onnxruntime-web loads its Emscripten glue
 * (ort-wasm-simd-threaded.jsep.mjs) with a dynamic import, so serve /ort/*
 * raw, before Vite's transform middleware.
 */
function serveOrtRaw(): Plugin {
  const root = new URL('./public/ort/', import.meta.url).pathname;
  return {
    name: 'serve-ort-raw',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        const url = (req.url ?? '').split('?')[0];
        if (!url.startsWith('/ort/')) return next();
        const rel = normalize(url.slice('/ort/'.length));
        if (rel.includes('..')) return next();
        const file = join(root, rel);
        void stat(file)
          .then(async () => {
            const body = await readFile(file);
            res.setHeader('Content-Type', MIME[extname(file)] ?? 'application/octet-stream');
            res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
            res.end(body);
          })
          .catch(() => next());
      });
    },
  };
}

export default defineConfig({
  plugins: [serveOrtRaw()],
  server: { host: '0.0.0.0', port: 3000, strictPort: true, headers: isolation },
  preview: { host: '0.0.0.0', port: 3000, strictPort: true, headers: isolation },
  build: { target: 'esnext', assetsInlineLimit: 0, chunkSizeWarningLimit: 4096 },
});
