import type { Detection, TrackedPerson } from './types';

/**
 * SORT-style tracker: constant-velocity motion prediction plus IoU matching,
 * with an optional appearance term from OSNet embeddings.
 *
 * This follows the BoT-SORT idea (motion + appearance in the association
 * cost) in a small, dependency-free form. It is not a full BoT-SORT port: no
 * camera-motion compensation and no separate high/low score stage.
 */
interface TrackState {
  id: number;
  box: [number, number, number, number];
  vw: number;
  vh: number;
  vx: number;
  vy: number;
  score: number;
  kps: Float32Array;
  hits: number;
  misses: number;
  emb: Float32Array | null;
}

const IOU_GATE = 0.15;
const MAX_AGE = 45;
const VEL_DAMP = 0.85;
const VEL_GAIN = 0.5;
const EMB_MOMENTUM = 0.85;
const APPEARANCE_WEIGHT = 0.45;

export interface TrackerOptions {
  appearance: boolean;
  matchSim: number;
}

function iou(a: [number, number, number, number], b: [number, number, number, number]): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const w = x2 - x1;
  const h = y2 - y1;
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return inter / (areaA + areaB - inter + 1e-6);
}

function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na * nb) + 1e-6);
}

export class Tracker {
  private tracks: TrackState[] = [];
  private nextId = 1;

  reset(): void {
    this.tracks = [];
    this.nextId = 1;
  }

  get activeCount(): number {
    return this.tracks.length;
  }

  update(dets: Detection[], opts: TrackerOptions): TrackedPerson[] {
    // 1. predict
    for (const t of this.tracks) {
      const w = t.box[2] - t.box[0];
      const h = t.box[3] - t.box[1];
      const cx = (t.box[0] + t.box[2]) / 2 + t.vx;
      const cy = (t.box[1] + t.box[3]) / 2 + t.vy;
      const nw = Math.max(2, w + t.vw);
      const nh = Math.max(2, h + t.vh);
      t.box = [cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2];
      t.vx *= VEL_DAMP;
      t.vy *= VEL_DAMP;
      t.vw *= VEL_DAMP;
      t.vh *= VEL_DAMP;
      t.misses++;
    }

    // 2. association cost (IoU, plus appearance when both sides have it)
    type Pair = { ti: number; di: number; cost: number; sim: number };
    const pairs: Pair[] = [];
    for (let ti = 0; ti < this.tracks.length; ti++) {
      const t = this.tracks[ti];
      for (let di = 0; di < dets.length; di++) {
        const d = dets[di];
        const overlap = iou(t.box, d.box);
        let sim = 0;
        const useEmb = opts.appearance && t.emb && d.emb;
        if (useEmb) sim = cosine(t.emb as Float32Array, d.emb as Float32Array);
        if (overlap < IOU_GATE && !(useEmb && sim >= opts.matchSim)) continue;
        const cost = useEmb
          ? (1 - APPEARANCE_WEIGHT) * (1 - overlap) + APPEARANCE_WEIGHT * (1 - sim)
          : 1 - overlap;
        pairs.push({ ti, di, cost, sim: useEmb ? sim : 0 });
      }
    }
    pairs.sort((a, b) => a.cost - b.cost);

    const trackUsed = new Set<number>();
    const detUsed = new Set<number>();
    const assigned = new Map<number, { di: number; sim: number }>();

    for (const p of pairs) {
      if (trackUsed.has(p.ti) || detUsed.has(p.di)) continue;
      trackUsed.add(p.ti);
      detUsed.add(p.di);
      assigned.set(p.ti, { di: p.di, sim: p.sim });
    }

    // 3. appearance-only revival for unmatched detections
    if (opts.appearance) {
      for (let di = 0; di < dets.length; di++) {
        if (detUsed.has(di) || !dets[di].emb) continue;
        let best = -1;
        let bestSim = opts.matchSim;
        for (let ti = 0; ti < this.tracks.length; ti++) {
          if (trackUsed.has(ti)) continue;
          const t = this.tracks[ti];
          if (!t.emb || t.misses > MAX_AGE) continue;
          const sim = cosine(t.emb, dets[di].emb as Float32Array);
          if (sim > bestSim) {
            bestSim = sim;
            best = ti;
          }
        }
        if (best >= 0) {
          trackUsed.add(best);
          detUsed.add(di);
          assigned.set(best, { di, sim: bestSim });
        }
      }
    }

    // 4. update matched tracks
    const out: TrackedPerson[] = [];
    for (const [ti, m] of assigned) {
      const t = this.tracks[ti];
      const d = dets[m.di];
      const pcx = (t.box[0] + t.box[2]) / 2;
      const pcy = (t.box[1] + t.box[3]) / 2;
      const pw = t.box[2] - t.box[0];
      const ph = t.box[3] - t.box[1];
      const dcx = (d.box[0] + d.box[2]) / 2;
      const dcy = (d.box[1] + d.box[3]) / 2;
      const dw = d.box[2] - d.box[0];
      const dh = d.box[3] - d.box[1];
      t.vx = (1 - VEL_GAIN) * t.vx + VEL_GAIN * (dcx - pcx);
      t.vy = (1 - VEL_GAIN) * t.vy + VEL_GAIN * (dcy - pcy);
      t.vw = (1 - VEL_GAIN) * t.vw + VEL_GAIN * (dw - pw);
      t.vh = (1 - VEL_GAIN) * t.vh + VEL_GAIN * (dh - ph);
      t.box = d.box;
      t.score = d.score;
      t.kps = d.kps;
      t.hits++;
      t.misses = 0;
      if (d.emb) {
        if (t.emb) {
          for (let i = 0; i < t.emb.length; i++) {
            t.emb[i] = EMB_MOMENTUM * t.emb[i] + (1 - EMB_MOMENTUM) * d.emb[i];
          }
        } else {
          t.emb = d.emb.slice();
        }
      }
      out.push({
        id: t.id,
        box: t.box,
        score: t.score,
        kps: t.kps,
        hits: t.hits,
        age: 0,
        appearance: m.sim > 0 ? m.sim : 1,
      });
    }

    // 5. new tracks for the remaining detections
    for (let di = 0; di < dets.length; di++) {
      if (detUsed.has(di)) continue;
      const d = dets[di];
      const t: TrackState = {
        id: this.nextId++,
        box: d.box,
        vx: 0,
        vy: 0,
        vw: 0,
        vh: 0,
        score: d.score,
        kps: d.kps,
        hits: 1,
        misses: 0,
        emb: d.emb ? d.emb.slice() : null,
      };
      this.tracks.push(t);
      out.push({ id: t.id, box: t.box, score: t.score, kps: t.kps, hits: 1, age: 0, appearance: 1 });
    }

    // 6. drop stale tracks
    this.tracks = this.tracks.filter((t) => t.misses <= MAX_AGE);

    return out;
  }
}
