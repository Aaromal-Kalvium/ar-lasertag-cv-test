import * as ort from 'onnxruntime-web/webgpu';
import type { EpKind } from './types';

/**
 * ONNX Runtime Web engine.
 *
 * The RTMO-s graph contains NonMaxSuppression, TopK and ConstantOfShape, which
 * the WebGPU execution provider does not implement (see onnxruntime docs
 * webgpu-operators.md). Those nodes are forced onto the WASM (CPU) EP so the
 * rest of the network still runs on the GPU. If the WebGPU session cannot be
 * created or fails its warm-up run, the engine falls back to full WASM.
 */
const CPU_NODES: string[] = [
  'TopK_467',
  'TopK_572',
  'NonMaxSuppression_493',
  'ConstantOfShape_527',
  'ConstantOfShape_540',
  'ConstantOfShape_554',
  'ConstantOfShape_560',
];

const MODEL_DIR = '/models/';
const ORT_DIR = '/ort/';
const ORT_MJS = `${ORT_DIR}ort-wasm-simd-threaded.jsep.mjs`;

export interface ChunkFile {
  file: string;
  parts: number;
  bytes: number;
}

export interface AssetManifest {
  rtmo: ChunkFile;
  osnet: ChunkFile;
  ortWasm: ChunkFile;
}

export type Progress = (loaded: number, total: number) => void;

export function webgpuAvailable(): boolean {
  return typeof navigator !== 'undefined' && 'gpu' in navigator;
}

export async function loadManifest(): Promise<AssetManifest> {
  const res = await fetch(`${MODEL_DIR}manifest.json`, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`model manifest: HTTP ${res.status}`);
  return (await res.json()) as AssetManifest;
}

async function fetchChunks(dir: string, item: ChunkFile, onProgress?: Progress): Promise<Uint8Array> {
  const out = new Uint8Array(item.bytes);
  let offset = 0;
  for (let i = 1; i <= item.parts; i++) {
    const url = `${dir}${item.file}.part${i}`;
    const res = await fetch(url, { cache: 'force-cache' });
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const chunk = new Uint8Array(await res.arrayBuffer());
    if (offset + chunk.length > out.length) throw new Error(`${url}: larger than manifest says`);
    out.set(chunk, offset);
    offset += chunk.length;
    onProgress?.(offset, item.bytes);
  }
  if (offset !== item.bytes) throw new Error(`${item.file}: expected ${item.bytes} bytes, got ${offset}`);
  return out;
}

let runtimeReady = false;
let wasmBlobUrl: string | null = null;
let runtimeInfo = { threads: 1, crossOriginIsolated: false };

export function getRuntimeInfo(): { threads: number; crossOriginIsolated: boolean; ortVersion: string } {
  return { ...runtimeInfo, ortVersion: ort.env.versions.common };
}

/** Load the ORT WASM binary (shipped in chunks) and configure the runtime. */
export async function initRuntime(manifest: AssetManifest, onProgress?: Progress): Promise<void> {
  if (runtimeReady) return;
  const isolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
  const cores = navigator.hardwareConcurrency || 4;
  // ?threads=N overrides the value, useful when a device misbehaves with pthreads.
  const forced = Number(new URLSearchParams(location.search).get('threads') ?? '0');
  const threads = forced > 0 ? Math.min(8, forced) : isolated ? Math.max(1, Math.min(4, cores)) : 1;

  ort.env.logLevel = 'error';
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;

  const wasmBytes = await fetchChunks(ORT_DIR, manifest.ortWasm, onProgress);
  const blob = new Blob([wasmBytes as BlobPart], { type: 'application/wasm' });
  wasmBlobUrl = URL.createObjectURL(blob);
  ort.env.wasm.wasmPaths = { wasm: wasmBlobUrl, mjs: ORT_MJS };
  runtimeInfo = { threads, crossOriginIsolated: isolated };
  runtimeReady = true;
}

function withTimeout<T>(promise: Promise<T>, ms: number, label: string): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`${label} timed out after ${ms} ms`)), ms);
    promise.then(
      (v) => {
        clearTimeout(timer);
        resolve(v);
      },
      (e) => {
        clearTimeout(timer);
        reject(e);
      },
    );
  });
}

export interface InferenceOutput {
  dets: Float32Array;
  kps: Float32Array;
  rows: number;
  ms: number;
}

export class PoseEngine {
  ep: EpKind | null = null;
  note = '';
  private session: ort.InferenceSession | null = null;
  private bytes: Uint8Array | null = null;
  private inputName = 'input';
  private detName = 'dets';
  private kpName = 'keypoints';

  get ready(): boolean {
    return this.session !== null;
  }

  get modelBytes(): number {
    return this.bytes?.length ?? 0;
  }

  async loadModel(manifest: AssetManifest, onProgress?: Progress): Promise<void> {
    if (this.bytes) return;
    this.bytes = await fetchChunks(MODEL_DIR, manifest.rtmo, onProgress);
  }

  /** Create (or recreate) the inference session for one execution provider. */
  async setProvider(ep: EpKind): Promise<void> {
    if (!this.bytes) throw new Error('model not loaded');
    type Providers = NonNullable<ort.InferenceSession.SessionOptions['executionProviders']>;
    const providers: Providers =
      ep === 'webgpu' ? [{ name: 'webgpu', forceCpuNodeNames: CPU_NODES }, 'wasm'] : ['wasm'];

    this.session?.release();
    this.session = null;
    this.note = '';

    const create = async (): Promise<ort.InferenceSession> =>
      ort.InferenceSession.create(this.bytes as Uint8Array, {
        executionProviders: providers,
        graphOptimizationLevel: 'all',
        enableCpuMemArena: true,
        enableMemPattern: false,
      });

    try {
      const s = await withTimeout(create(), ep === 'webgpu' ? 25000 : 120000, `${ep} session`);
      this.session = s;
      this.ep = ep;
      this.inputName = s.inputNames[0] ?? 'input';
      this.detName = s.outputNames.find((n) => n.toLowerCase().includes('det')) ?? s.outputNames[0];
      this.kpName = s.outputNames.find((n) => n.toLowerCase().includes('key')) ?? s.outputNames[1];
      await withTimeout(this.warmUp(), ep === 'webgpu' ? 25000 : 120000, `${ep} warm-up`);
    } catch (err) {
      if (ep !== 'webgpu') throw err;
      const reason = err instanceof Error ? err.message : String(err);
      this.session?.release();
      this.session = null;
      this.note = `WebGPU failed (${reason.slice(0, 160)}). Running on CPU.`;
      const s = await ort.InferenceSession.create(this.bytes as Uint8Array, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      this.session = s;
      this.ep = 'wasm';
      this.inputName = s.inputNames[0] ?? 'input';
      this.detName = s.outputNames.find((n) => n.toLowerCase().includes('det')) ?? s.outputNames[0];
      this.kpName = s.outputNames.find((n) => n.toLowerCase().includes('key')) ?? s.outputNames[1];
      await this.warmUp();
    }
  }

  private async warmUp(): Promise<void> {
    const zeros = new Float32Array(3 * 640 * 640);
    await this.run(zeros);
  }

  async run(input: Float32Array): Promise<InferenceOutput> {
    const s = this.session;
    if (!s) throw new Error('session not ready');
    const t0 = performance.now();
    const tensor = new ort.Tensor('float32', input, [1, 3, 640, 640]);
    const results = await s.run({ [this.inputName]: tensor });
    const ms = performance.now() - t0;

    const dets = results[this.detName];
    const kps = results[this.kpName];
    if (!dets || !kps) throw new Error(`unexpected outputs: ${Object.keys(results).join(', ')}`);
    const rows = dets.dims[1] ?? 0;
    return {
      dets: dets.data as Float32Array,
      kps: kps.data as Float32Array,
      rows,
      ms,
    };
  }

  release(): void {
    this.session?.release();
    this.session = null;
  }

  disposeBlob(): void {
    if (wasmBlobUrl) {
      URL.revokeObjectURL(wasmBlobUrl);
      wasmBlobUrl = null;
    }
  }
}

interface AdapterInfo {
  vendor?: string;
  architecture?: string;
  description?: string;
}
interface AdapterLike {
  info?: AdapterInfo;
}
interface GpuLike {
  requestAdapter(options?: { powerPreference?: string }): Promise<AdapterLike | null>;
}

/** GPU adapter description for the report (best effort, never required). */
export async function gpuDescription(): Promise<string> {
  if (!webgpuAvailable()) return 'WebGPU API not available';
  try {
    const gpu = (navigator as Navigator & { gpu?: GpuLike }).gpu;
    if (!gpu) return 'WebGPU API not available';
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return 'no WebGPU adapter';
    const info = adapter.info;
    if (info) {
      return [info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'WebGPU adapter';
    }
    return 'WebGPU adapter present';
  } catch (err) {
    return `adapter query failed: ${err instanceof Error ? err.message : String(err)}`;
  }
}
