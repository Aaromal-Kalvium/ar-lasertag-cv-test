import type { Detection } from './types';

export const NUM_KP = 17;

/**
 * Decode the official RTMO-s end2end ONNX outputs.
 *
 * Outputs (verified with onnx):
 *   dets      [1, N, 5]     x1, y1, x2, y2, score      (640x640 input pixels)
 *   keypoints [1, N, 17, 3] x, y, score                 (640x640 input pixels)
 * NMS and SimCC decoding already happen inside the graph, so invalid rows are
 * dropped by the score threshold only.
 */
export function decode(
  dets: Float32Array,
  kps: Float32Array,
  rows: number,
  ratio: number,
  scoreThr: number,
  srcW: number,
  srcH: number,
): Detection[] {
  const out: Detection[] = [];
  const inv = 1 / ratio;
  for (let r = 0; r < rows; r++) {
    const o = r * 5;
    const score = dets[o + 4];
    if (!(score >= scoreThr)) continue;

    let x1 = dets[o] * inv;
    let y1 = dets[o + 1] * inv;
    let x2 = dets[o + 2] * inv;
    let y2 = dets[o + 3] * inv;
    x1 = Math.max(0, Math.min(srcW, x1));
    y1 = Math.max(0, Math.min(srcH, y1));
    x2 = Math.max(0, Math.min(srcW, x2));
    y2 = Math.max(0, Math.min(srcH, y2));
    if (x2 - x1 < 2 || y2 - y1 < 2) continue;

    const kp = new Float32Array(NUM_KP * 3);
    const base = r * NUM_KP * 3;
    for (let k = 0; k < NUM_KP; k++) {
      kp[k * 3] = kps[base + k * 3] * inv;
      kp[k * 3 + 1] = kps[base + k * 3 + 1] * inv;
      kp[k * 3 + 2] = kps[base + k * 3 + 2];
    }
    out.push({ box: [x1, y1, x2, y2], score, kps: kp });
  }
  out.sort((a, b) => b.score - a.score);
  return out;
}

/** COCO-17 skeleton edges (0-based). */
export const SKELETON: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [0, 5],
  [0, 6],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
];
