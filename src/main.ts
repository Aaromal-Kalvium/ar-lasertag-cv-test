import './style.css';
import {
  PoseEngine,
  getRuntimeInfo,
  gpuDescription,
  initRuntime,
  loadManifest,
  webgpuAvailable,
  type AssetManifest,
} from './engine';
import { Preprocessor } from './preprocess';
import { decode } from './decode';
import { Tracker } from './tracker';
import { ReIdentifier } from './reid';
import { Stats } from './stats';
import { coverMapper, containMapper, drawScene } from './draw';
import { buildReportAsync, downloadJson } from './report';
import type { AppConfig, Detection, EpKind, SelfTestResult, TrackedPerson } from './types';

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`missing #${id}`);
  return el as T;
};

const video = $<HTMLVideoElement>('video');
const still = $<HTMLImageElement>('still');
const overlay = $<HTMLCanvasElement>('overlay');
const hint = $<HTMLDivElement>('stageHint');
const loader = $<HTMLDivElement>('loader');
const loaderTitle = $<HTMLParagraphElement>('loaderTitle');
const loaderBar = $<HTMLDivElement>('loaderBar');
const loaderNote = $<HTMLParagraphElement>('loaderNote');
const toastEl = $<HTMLDivElement>('toast');
const statusDot = $<HTMLSpanElement>('statusDot');
const statusText = $<HTMLSpanElement>('statusText');
const fpsEl = $<HTMLElement>('fps');
const latencyEl = $<HTMLElement>('latency');
const personsEl = $<HTMLElement>('persons');
const confEl = $<HTMLElement>('conf');
const epChip = $<HTMLElement>('epChip');
const panel = $<HTMLElement>('panel');
const btnFs = $<HTMLButtonElement>('btnFs');
const selfTestExit = $<HTMLButtonElement>('btnSelfTestExit');

const config: AppConfig = {
  ep: webgpuAvailable() ? 'webgpu' : 'wasm',
  captureW: 1280,
  captureH: 720,
  targetHz: 10,
  scoreThr: 0.4,
  kpThr: 0.3,
  boxes: true,
  skeleton: true,
  ids: true,
  scores: true,
  tracking: true,
  reid: false,
};

const engine = new PoseEngine();
const preprocessor = new Preprocessor();
const tracker = new Tracker();
const reid = new ReIdentifier();
const stats = new Stats();

let manifest: AssetManifest | null = null;
let stream: MediaStream | null = null;
let mode: 'idle' | 'video' | 'still' = 'idle';
let people: TrackedPerson[] = [];
let cameraSize = { w: 0, h: 0 };
let busy = false;
let lastInfer = 0;
let lastReid = 0;
let loopRunning = false;
let bootPromise: Promise<void> | null = null;
let toastTimer = 0;

/* ------------------------------------------------------------------ UI bits */

function toast(message: string, kind: 'info' | 'error' = 'info', ms = 5200): void {
  toastEl.textContent = message;
  toastEl.hidden = false;
  toastEl.classList.toggle('error', kind === 'error');
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    toastEl.hidden = true;
  }, ms);
}

function setStatus(text: string, kind: 'idle' | 'live' | 'busy' | 'error' = 'idle'): void {
  statusText.textContent = text;
  statusDot.className = `dot ${kind === 'idle' ? '' : kind}`.trim();
}

function showLoader(title: string, note = ''): void {
  loaderTitle.textContent = title;
  loaderNote.textContent = note;
  loaderBar.style.width = '0%';
  loader.hidden = false;
}

function setLoader(progress: number, note?: string): void {
  loaderBar.style.width = `${Math.round(Math.max(0, Math.min(1, progress)) * 100)}%`;
  if (note) loaderNote.textContent = note;
}

function hideLoader(): void {
  loader.hidden = true;
}

function mb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(0)} MB`;
}

/* -------------------------------------------------------------- model boot */

async function ensureReady(): Promise<void> {
  if (bootPromise) return bootPromise;
  bootPromise = (async () => {
    setStatus('loading', 'busy');
    showLoader('Loading on-device runtime');
    manifest = await loadManifest();

    await initRuntime(manifest, (loaded, total) => {
      setLoader(loaded / total, `ONNX Runtime WebAssembly · ${mb(loaded)} / ${mb(total)}`);
    });

    setLoader(0, 'RTMO-s model');
    await engine.loadModel(manifest, (loaded, total) => {
      setLoader(loaded / total, `RTMO-s graph · ${mb(loaded)} / ${mb(total)}`);
    });

    loaderTitle.textContent = 'Starting inference session';
    setLoader(0.65, `${config.ep === 'webgpu' ? 'WebGPU' : 'WASM'} · compiling kernels and warm-up run`);
    await engine.setProvider(config.ep);
    setLoader(1, 'ready');
    hideLoader();
    if (engine.note) toast(engine.note, 'error', 9000);
    updateMeta();
    setStatus(mode === 'video' ? 'live' : 'ready', mode === 'video' ? 'live' : 'idle');
  })().catch((err: unknown) => {
    bootPromise = null;
    hideLoader();
    setStatus('error', 'error');
    toast(`Load failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 10000);
    throw err;
  });
  return bootPromise;
}

function updateMeta(): void {
  const rt = getRuntimeInfo();
  epChip.textContent = engine.ep ? (engine.ep === 'webgpu' ? 'gpu' : 'cpu') : '—';
  epChip.style.color = engine.ep === 'webgpu' ? 'var(--accent-2)' : 'var(--accent)';
  $<HTMLElement>('modelMeta').textContent = `Model: RTMO-s · 640x640 fixed input · ${mb(engine.modelBytes)}`;
  $<HTMLElement>('runtimeMeta').textContent = `Runtime: onnxruntime-web ${rt.ortVersion} · ${engine.ep ?? '—'} · ${rt.threads} wasm thread(s) · COOP/COEP ${rt.crossOriginIsolated ? 'on' : 'off'}`;
  $<HTMLElement>('deviceMeta').textContent = `Device: ${navigator.userAgent}`;
  const note = $<HTMLElement>('epNote');
  if (!webgpuAvailable()) {
    note.textContent = 'WebGPU is not available in this browser. CPU (WASM) is used.';
  } else if (engine.note) {
    note.textContent = engine.note;
  } else {
    note.textContent = 'WebGPU available. Unsupported graph parts (NMS, TopK) stay on CPU.';
  }
  $<HTMLButtonElement>('segEp').querySelector<HTMLButtonElement>('[data-ep="webgpu"]')!.disabled =
    !webgpuAvailable();
}

/* ------------------------------------------------------------------- camera */

async function startCamera(): Promise<void> {
  if (!navigator.mediaDevices?.getUserMedia) {
    toast('This browser has no camera API.', 'error');
    return;
  }
  setStatus('camera', 'busy');
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: 'environment' },
        width: { ideal: config.captureW },
        height: { ideal: config.captureH },
        frameRate: { ideal: 30 },
      },
    });
  } catch (err) {
    setStatus('camera blocked', 'error');
    toast(
      `Camera error: ${err instanceof Error ? err.name + ' ' + err.message : String(err)}. HTTPS and camera permission are required.`,
      'error',
      9000,
    );
    return;
  }

  video.srcObject = stream;
  video.hidden = false;
  still.hidden = true;
  selfTestExit.hidden = true;
  hint.hidden = true;
  try {
    await video.play();
  } catch {
    /* autoplay guard; the muted+playsinline attributes normally cover this */
  }
  const track = stream.getVideoTracks()[0];
  const settings = track?.getSettings?.() ?? {};
  cameraSize = { w: settings.width ?? video.videoWidth, h: settings.height ?? video.videoHeight };

  mode = 'video';
  people = [];
  tracker.reset();
  stats.reset();
  stats.start();

  try {
    await ensureReady();
  } catch {
    return;
  }

  setStatus('live', 'live');
  startLoop();
}

async function stopCamera(): Promise<void> {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
}

function startLoop(): void {
  if (loopRunning) return;
  loopRunning = true;
  const step = (): void => {
    if (!loopRunning) return;
    if (mode !== 'video') {
      loopRunning = false;
      return;
    }
    if ('requestVideoFrameCallback' in video) {
      video.requestVideoFrameCallback((now) => {
        onFrame(now);
        step();
      });
    } else {
      requestAnimationFrame((now) => {
        onFrame(now);
        step();
      });
    }
  };
  step();
}

function onFrame(now: number): void {
  if (mode !== 'video' || !video.videoWidth) return;
  stats.markFrame(now);
  fpsEl.textContent = stats.fps.toFixed(0);
  void maybeInfer(now);
  drawFrame();
}

async function maybeInfer(now: number): Promise<void> {
  if (busy || document.hidden || !engine.ready || mode !== 'video') return;
  if (now - lastInfer < 1000 / Math.max(1, config.targetHz)) return;
  lastInfer = now;
  busy = true;
  const tPre = performance.now();
  try {
    const pre = preprocessor.process(video, video.videoWidth, video.videoHeight);
    const preMs = performance.now() - tPre;
    const out = await engine.run(pre.data);
    const dets = decode(
      out.dets,
      out.kps,
      out.rows,
      pre.ratio,
      config.scoreThr,
      video.videoWidth,
      video.videoHeight,
    );

    let reidMs = 0;
    if (config.reid && reid.ready && dets.length > 0 && now - lastReid > 900) {
      const tReid = performance.now();
      for (const d of dets.slice(0, 4)) {
        const emb = await reid.embed(video, d, video.videoWidth, video.videoHeight);
        if (emb) d.emb = emb;
      }
      reidMs = performance.now() - tReid;
      lastReid = now;
    }

    const tPost = performance.now();
    people = config.tracking
      ? tracker.update(dets, { appearance: config.reid, matchSim: 0.55 })
      : dets.map((d: Detection, i: number) => ({
          ...d,
          id: i + 1,
          hits: 1,
          age: 0,
          appearance: 1,
        }));
    const postMs = performance.now() - tPost;

    const scores = people.map((p) => p.score);
    stats.add({
      t: Math.round(performance.now()),
      preMs: Number(preMs.toFixed(2)),
      inferMs: Number(out.ms.toFixed(2)),
      postMs: Number(postMs.toFixed(2)),
      reidMs: Number(reidMs.toFixed(2)),
      people: people.length,
      meanScore: scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : 0,
      maxScore: scores.length ? Math.max(...scores) : 0,
    });

    personsEl.textContent = String(people.length);
    latencyEl.textContent = out.ms.toFixed(0);
    confEl.textContent = people.length
      ? (scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(2)
      : '–';
  } catch (err) {
    stats.failedRuns++;
    setStatus('inference error', 'error');
    toast(`Inference failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 8000);
  } finally {
    busy = false;
  }
}

function drawFrame(): void {
  if (mode !== 'video' || !video.videoWidth) return;
  const map = coverMapper(video.videoWidth, video.videoHeight, overlay.clientWidth, overlay.clientHeight);
  drawScene(overlay, people, config, map, config.ids);
}
