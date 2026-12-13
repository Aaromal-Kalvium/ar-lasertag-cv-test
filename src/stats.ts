import type { PerfSample, SelfTestResult } from './types';

export function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

export interface Summary {
  durationMs: number;
  framesShown: number;
  inferenceRuns: number;
  failedRuns: number;
  skippedFrames: number;
  avgFps: number;
  inferMs: { avg: number; median: number; p95: number; min: number; max: number };
  preMs: { avg: number; p95: number };
  postMs: { avg: number; p95: number };
  reidMs: { avg: number; p95: number };
  people: { avg: number; max: number };
  confidence: { avg: number; p50: number; max: number };
}

export class Stats {
  private samples: PerfSample[] = [];
  private frameTimes: number[] = [];
  private sessionStart = 0;
  framesShown = 0;
  inferenceRuns = 0;
  failedRuns = 0;
  skippedFrames = 0;
  private reidRuns = 0;
  selfTest: SelfTestResult | null = null;
  private cap = 2000;

  reset(): void {
    this.samples = [];
    this.frameTimes = [];
    this.framesShown = 0;
    this.inferenceRuns = 0;
    this.failedRuns = 0;
    this.skippedFrames = 0;
    this.reidRuns = 0;
    this.sessionStart = performance.now();
  }

  start(): void {
    if (this.sessionStart === 0) this.sessionStart = performance.now();
  }

  markFrame(now: number): void {
    this.framesShown++;
    this.frameTimes.push(now);
    if (this.frameTimes.length > 90) this.frameTimes.shift();
  }

  get fps(): number {
    if (this.frameTimes.length < 10) return 0;
    const first = this.frameTimes[0];
    const last = this.frameTimes[this.frameTimes.length - 1];
    const span = (last - first) / 1000;
    return span > 0 ? (this.frameTimes.length - 1) / span : 0;
  }

  add(sample: PerfSample): void {
    this.inferenceRuns++;
    if (sample.reidMs > 0) this.reidRuns++;
    this.samples.push(sample);
    if (this.samples.length > this.cap) this.samples.shift();
  }

  raw(): PerfSample[] {
    return this.samples.slice();
  }

  summary(): Summary {
    const s = this.samples;
    const infer = s.map((x) => x.inferMs).sort((a, b) => a - b);
    const pre = s.map((x) => x.preMs).sort((a, b) => a - b);
    const post = s.map((x) => x.postMs).sort((a, b) => a - b);
    const reid = s.filter((x) => x.reidMs > 0).map((x) => x.reidMs).sort((a, b) => a - b);
    const people = s.map((x) => x.people);
    const conf = s.filter((x) => x.people > 0).map((x) => x.meanScore).sort((a, b) => a - b);
    const avg = (arr: number[]) => (arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0);
    const durationMs = this.sessionStart > 0 ? performance.now() - this.sessionStart : 0;
    return {
      durationMs: Math.round(durationMs),
      framesShown: this.framesShown,
      inferenceRuns: this.inferenceRuns,
      failedRuns: this.failedRuns,
      skippedFrames: this.skippedFrames,
      avgFps: Number(this.fps.toFixed(2)),
      inferMs: {
        avg: Number(avg(infer).toFixed(2)),
        median: Number(percentile(infer, 50).toFixed(2)),
        p95: Number(percentile(infer, 95).toFixed(2)),
        min: Number((infer[0] ?? 0).toFixed(2)),
        max: Number((infer[infer.length - 1] ?? 0).toFixed(2)),
      },
      preMs: { avg: Number(avg(pre).toFixed(2)), p95: Number(percentile(pre, 95).toFixed(2)) },
      postMs: { avg: Number(avg(post).toFixed(2)), p95: Number(percentile(post, 95).toFixed(2)) },
      reidMs: { avg: Number(avg(reid).toFixed(2)), p95: Number(percentile(reid, 95).toFixed(2)) },
      people: { avg: Number(avg(people).toFixed(2)), max: people.length ? Math.max(...people) : 0 },
      confidence: {
        avg: Number(avg(conf).toFixed(3)),
        p50: Number(percentile(conf, 50).toFixed(3)),
        max: conf.length ? Number(conf[conf.length - 1].toFixed(3)) : 0,
      },
    };
  }
}
