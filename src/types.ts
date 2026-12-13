export type EpKind = 'webgpu' | 'wasm';

/** One person produced by the pose model, in source-frame pixels. */
export interface Detection {
  box: [number, number, number, number];
  score: number;
  /** 17 x (x, y, score), source-frame pixels. */
  kps: Float32Array;
  /** Optional OSNet embedding (512, L2-normalised). */
  emb?: Float32Array;
}

export interface TrackedPerson extends Detection {
  id: number;
  hits: number;
  /** Frames since the track was last matched (0 = matched in this frame). */
  age: number;
  /** Cosine similarity that kept this ID, or 1 when matched by motion. */
  appearance: number;
}

export interface AppConfig {
  ep: EpKind;
  captureW: number;
  captureH: number;
  targetHz: number;
  scoreThr: number;
  kpThr: number;
  boxes: boolean;
  skeleton: boolean;
  ids: boolean;
  scores: boolean;
  tracking: boolean;
  reid: boolean;
}

export interface PerfSample {
  t: number;
  preMs: number;
  inferMs: number;
  postMs: number;
  reidMs: number;
  people: number;
  meanScore: number;
  maxScore: number;
}

export interface SelfTestResult {
  ranAt: string;
  passed: boolean;
  expected: number;
  matched: number;
  detected: number;
  scoreThreshold: number;
  inferMs: number;
  ep: EpKind | null;
  detail: string;
}
