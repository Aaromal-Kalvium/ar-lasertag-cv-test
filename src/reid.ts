import * as ort from 'onnxruntime-web/webgpu';
import type { AssetManifest } from './engine';
import type { Detection } from './types';

/**
 * OSNet x1.0 person re-identification (torchreid / deep-person-reid weights,
 * exported to ONNX by Qualcomm AI Hub).
 *
 * Verified graph contract (onnx inspection + onnxruntime run):
 *   input  image      [1, 3, 256, 128] float32, RGB in 0..1
 *                     (ImageNet mean/std are folded into the graph as the
 *                      first Sub/Div nodes, so do not normalise outside)
 *   output embeddings [1, 512] float32, already L2-normalised
 */
const CROP_W = 128;
const CROP_H = 256;
const MARGIN = 0.08;

export class ReIdentifier {
  private session: ort.InferenceSession | null = null;
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private buf = new Float32Array(3 * CROP_H * CROP_W);
  private busy = false;

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = CROP_W;
    this.canvas.height = CROP_H;
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true, alpha: false });
    if (!ctx) throw new Error('2D canvas context unavailable');
    this.ctx = ctx;
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = 'medium';
  }

  get ready(): boolean {
    return this.session !== null;
  }

  async load(manifest: AssetManifest, onNote?: (s: string) => void): Promise<void> {
    if (this.session) return;
    const url = `/models/${manifest.osnet.file}`;
    onNote?.('Loading OSNet x1.0…');
    const res = await fetch(url, { cache: 'force-cache' });
    if (!res.ok) throw new Error(`OSNet: HTTP ${res.status}`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    this.session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
  }

  /** Embed one person crop. Slow on purpose: it is an optional test mode. */
  async embed(source: CanvasImageSource, det: Detection, srcW: number, srcH: number): Promise<Float32Array | null> {
    if (!this.session || this.busy) return null;
    this.busy = true;
    try {
      const [x1, y1, x2, y2] = det.box;
      const w = x2 - x1;
      const h = y2 - y1;
      const mx = w * MARGIN;
      const my = h * MARGIN;
      const sx = Math.max(0, x1 - mx);
      const sy = Math.max(0, y1 - my);
      const sw = Math.min(srcW - sx, w + mx * 2);
      const sh = Math.min(srcH - sy, h + my * 2);
      if (sw < 8 || sh < 16) return null;

      const ctx = this.ctx;
      ctx.drawImage(source, sx, sy, sw, sh, 0, 0, CROP_W, CROP_H);
      const rgba = ctx.getImageData(0, 0, CROP_W, CROP_H).data;
      const n = CROP_H * CROP_W;
      const out = this.buf;
      for (let i = 0, j = 0; i < n; i++, j += 4) {
        out[i] = rgba[j] / 255;
        out[n + i] = rgba[j + 1] / 255;
        out[2 * n + i] = rgba[j + 2] / 255;
      }
      const res = await this.session.run({ image: new ort.Tensor('float32', out, [1, 3, CROP_H, CROP_W]) });
      const emb = res.embeddings?.data as Float32Array | undefined;
      return emb ?? (Object.values(res)[0]?.data as Float32Array);
    } catch {
      return null;
    } finally {
      this.busy = false;
    }
  }
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}
