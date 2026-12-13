/**
 * RTMO-s preprocessing.
 *
 * Source of truth: the pipeline.json shipped in the official mmpose ONNX SDK
 * (rtmo-s_8xb32-600e_body7-640x640) and mmdeploy's onnxruntime config:
 *   - letterbox to 640x640, top-left anchored, pad value 114
 *   - Normalize(mean=0, std=1, to_rgb=false)  -> raw BGR values 0..255
 *   - NCHW float32, batch 1
 * The graph expects exactly 640x640 (its positional encodings are baked in),
 * so the model input size is not adjustable.
 */
export const MODEL_INPUT = 640;
const PAD = 114;

export interface Preprocessed {
  /** NCHW float32, BGR, 0..255. */
  data: Float32Array;
  /** sourcePixels = modelPixels / ratio */
  ratio: number;
}

export class Preprocessor {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private buf = new Float32Array(3 * MODEL_INPUT * MODEL_INPUT);

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = MODEL_INPUT;
    this.canvas.height = MODEL_INPUT;
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true, alpha: false });
    if (!ctx) throw new Error('2D canvas context unavailable');
    this.ctx = ctx;
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = 'medium';
  }

  process(source: CanvasImageSource, srcW: number, srcH: number): Preprocessed {
    if (!srcW || !srcH) throw new Error('empty frame');
    const ratio = Math.min(MODEL_INPUT / srcW, MODEL_INPUT / srcH);
    const dw = Math.max(1, Math.min(MODEL_INPUT, Math.round(srcW * ratio)));
    const dh = Math.max(1, Math.min(MODEL_INPUT, Math.round(srcH * ratio)));

    const ctx = this.ctx;
    ctx.fillStyle = `rgb(${PAD},${PAD},${PAD})`;
    ctx.fillRect(0, 0, MODEL_INPUT, MODEL_INPUT);
    ctx.drawImage(source, 0, 0, dw, dh);

    const rgba = ctx.getImageData(0, 0, MODEL_INPUT, MODEL_INPUT).data;
    const n = MODEL_INPUT * MODEL_INPUT;
    const out = this.buf;
    // RGBA -> planar BGR float32
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      out[i] = rgba[j + 2];
      out[n + i] = rgba[j + 1];
      out[2 * n + i] = rgba[j];
    }
    return { data: out, ratio };
  }
}
