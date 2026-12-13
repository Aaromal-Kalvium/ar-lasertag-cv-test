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

/* ------------------------------------------------------------ still image test */

interface Reference {
  letterboxRatio: number;
  boxes: number[][];
  scores: number[];
}

function iou(a: number[], b: number[]): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const w = x2 - x1;
  const h = y2 - y1;
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  const aa = (a[2] - a[0]) * (a[3] - a[1]);
  const bb = (b[2] - b[0]) * (b[3] - b[1]);
  return inter / (aa + bb - inter + 1e-6);
}

async function runSelfTest(): Promise<void> {
  if (mode === 'video') await stopCamera();
  mode = 'still';
  hint.hidden = true;
  showLoader('Still-image self-test', 'Running RTMO-s once on a real photo');
  try {
    await ensureReady();
    const img = new Image();
    img.src = '/models/test_coco.jpg';
    await img.decode();
    still.src = img.src;
    still.hidden = false;
    video.hidden = true;
    selfTestExit.hidden = false;

    const t0 = performance.now();
    const pre = preprocessor.process(img, img.naturalWidth, img.naturalHeight);
    const out = await engine.run(pre.data);
    const dets = decode(out.dets, out.kps, out.rows, pre.ratio, 0.5, img.naturalWidth, img.naturalHeight);
    const totalMs = performance.now() - t0;

    people = dets.map((d, i) => ({ ...d, id: i + 1, hits: 1, age: 0, appearance: 1 }));
    const map = containMapper(img.naturalWidth, img.naturalHeight, overlay.clientWidth, overlay.clientHeight);
    drawScene(overlay, people, config, map, config.ids);
    personsEl.textContent = String(people.length);
    latencyEl.textContent = out.ms.toFixed(0);
    confEl.textContent = people.length
      ? (people.reduce((a, p) => a + p.score, 0) / people.length).toFixed(2)
      : '–';

    const refRes = await fetch('/models/reference_rtmo_s.json', { cache: 'force-cache' });
    const ref = (await refRes.json()) as Reference;
    const expected = ref.boxes.map((b) => b.map((v) => v / ref.letterboxRatio));
    const used = new Set<number>();
    let matched = 0;
    for (const box of expected) {
      let bestIdx = -1;
      let bestIou = 0.5;
      for (let i = 0; i < dets.length; i++) {
        if (used.has(i)) continue;
        const v = iou(box, dets[i].box);
        if (v > bestIou) {
          bestIou = v;
          bestIdx = i;
        }
      }
      if (bestIdx >= 0) {
        used.add(bestIdx);
        matched++;
      }
    }

    const result: SelfTestResult = {
      ranAt: new Date().toISOString(),
      passed: matched === expected.length && expected.length > 0,
      expected: expected.length,
      matched,
      detected: dets.length,
      scoreThreshold: 0.5,
      inferMs: Number(out.ms.toFixed(2)),
      ep: engine.ep,
      detail: `${matched}/${expected.length} reference people matched (IoU >= 0.5), ${dets.length} people detected, ${out.ms.toFixed(0)} ms inference, ${totalMs.toFixed(0)} ms end-to-end`,
    };
    stats.selfTest = result;
    setStatus(result.passed ? 'self-test pass' : 'self-test check', result.passed ? 'live' : 'error');
    toast(
      `${result.passed ? 'Self-test PASS' : 'Self-test REVIEW'} — ${result.detail}`,
      result.passed ? 'info' : 'error',
      9000,
    );
  } catch (err) {
    setStatus('self-test error', 'error');
    toast(`Self-test failed: ${err instanceof Error ? err.message : String(err)}`, 'error', 9000);
  } finally {
    hideLoader();
  }
}

function drawStill(): void {
  if (mode !== 'still' || !still.naturalWidth) return;
  const map = containMapper(still.naturalWidth, still.naturalHeight, overlay.clientWidth, overlay.clientHeight);
  drawScene(overlay, people, config, map, config.ids);
}

/* ------------------------------------------------------------------- report */

async function exportReport(): Promise<void> {
  {
    const report = await buildReportAsync({
      ep: engine.ep,
      modelBytes: engine.modelBytes,
      config,
      summary: stats.summary(),
      samples: stats.raw(),
      selfTest: stats.selfTest,
      camera: mode === 'video' ? { width: cameraSize.w, height: cameraSize.h } : null,
    });
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    downloadJson(report, `ar-lasertag-cv-report-${stamp}.json`);
    toast('Report saved as JSON (stays on this device).');
  }
}

/* ---------------------------------------------------------------- fullscreen */

async function toggleFullscreen(): Promise<void> {
  try {
    if (!document.fullscreenElement) {
      await document.documentElement.requestFullscreen({ navigationUI: 'hide' });
      const orientation = screen.orientation as ScreenOrientation & {
        lock?: (o: string) => Promise<void>;
      };
      if (orientation?.lock) {
        try {
          await orientation.lock('landscape');
        } catch {
          toast('Landscape lock not supported here. Rotate the phone by hand.');
        }
      }
      btnFs.textContent = '⤢';
    } else {
      await document.exitFullscreen();
      btnFs.textContent = '⛶';
    }
  } catch (err) {
    toast(`Fullscreen failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
  }
}

/* -------------------------------------------------------------- settings UI */

function syncControls(): void {
  $<HTMLElement>('valHz').textContent = String(config.targetHz);
  $<HTMLElement>('valScore').textContent = config.scoreThr.toFixed(2);
  $<HTMLElement>('valKp').textContent = config.kpThr.toFixed(2);
  for (const btn of $<HTMLElement>('segEp').querySelectorAll<HTMLButtonElement>('button')) {
    btn.classList.toggle('active', btn.dataset.ep === config.ep);
  }
}

function bindControls(): void {
  $<HTMLButtonElement>('btnStart').addEventListener('click', () => void startCamera());
  $<HTMLButtonElement>('btnSelfTest').addEventListener('click', () => void runSelfTest());
  selfTestExit.addEventListener('click', () => {
    mode = 'idle';
    still.hidden = true;
    selfTestExit.hidden = true;
    overlay.getContext('2d')?.clearRect(0, 0, overlay.width, overlay.height);
    hint.hidden = false;
    setStatus('idle');
  });
  $<HTMLButtonElement>('btnPanel').addEventListener('click', () => {
    panel.hidden = !panel.hidden;
  });
  $<HTMLButtonElement>('btnPanelClose').addEventListener('click', () => {
    panel.hidden = true;
  });
  btnFs.addEventListener('click', () => void toggleFullscreen());
  $<HTMLButtonElement>('btnReport').addEventListener('click', () => void exportReport());
  $<HTMLButtonElement>('btnReset').addEventListener('click', () => {
    stats.reset();
    stats.start();
    tracker.reset();
    people = [];
    personsEl.textContent = '0';
    latencyEl.textContent = '–';
    confEl.textContent = '–';
    toast('Statistics reset.');
  });

  const seg = $<HTMLElement>('segEp');
  seg.addEventListener('click', (ev) => {
    const btn = (ev.target as HTMLElement).closest<HTMLButtonElement>('button[data-ep]');
    if (!btn || btn.disabled) return;
    const ep = btn.dataset.ep as EpKind;
    if (ep === config.ep) return;
    void (async () => {
      try {
        await ensureReady();
        showLoader('Switching inference engine');
        config.ep = ep;
        syncControls();
        await engine.setProvider(ep);
        hideLoader();
        if (engine.note) toast(engine.note, 'error', 9000);
        updateMeta();
        setStatus('engine ready');
      } catch (err) {
        hideLoader();
        toast(`Engine switch failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
      }
    })();
  });

  $<HTMLSelectElement>('selCapture').addEventListener('change', (ev) => {
    const value = (ev.target as HTMLSelectElement).value;
    const [w, h] = value.split('x').map(Number);
    config.captureW = w;
    config.captureH = h;
    if (mode === 'video') {
      void (async () => {
        await stopCamera();
        mode = 'idle';
        loopRunning = false;
        await startCamera();
      })();
    }
  });

  $<HTMLInputElement>('rngHz').addEventListener('input', (ev) => {
    config.targetHz = Number((ev.target as HTMLInputElement).value);
    $<HTMLElement>('valHz').textContent = String(config.targetHz);
  });
  $<HTMLInputElement>('rngScore').addEventListener('input', (ev) => {
    config.scoreThr = Number((ev.target as HTMLInputElement).value) / 100;
    $<HTMLElement>('valScore').textContent = config.scoreThr.toFixed(2);
  });
  $<HTMLInputElement>('rngKp').addEventListener('input', (ev) => {
    config.kpThr = Number((ev.target as HTMLInputElement).value) / 100;
    $<HTMLElement>('valKp').textContent = config.kpThr.toFixed(2);
  });

  const toggle = (id: string, key: keyof AppConfig): void => {
    $<HTMLInputElement>(id).addEventListener('change', (ev) => {
      (config[key] as boolean) = (ev.target as HTMLInputElement).checked;
    });
  };
  toggle('chkBoxes', 'boxes');
  toggle('chkSkeleton', 'skeleton');
  toggle('chkIds', 'ids');
  toggle('chkScores', 'scores');
  toggle('chkTrack', 'tracking');

  $<HTMLInputElement>('chkReid').addEventListener('change', (ev) => {
    const input = ev.target as HTMLInputElement;
    const note = $<HTMLElement>('reidNote');
    if (!input.checked) {
      config.reid = false;
      note.textContent = 'Appearance matching off.';
      return;
    }
    void (async () => {
      try {
        await ensureReady();
        note.textContent = 'Loading OSNet x1.0…';
        await reid.load(manifest as AssetManifest, (s) => {
          note.textContent = s;
        });
        config.reid = true;
        note.textContent = 'OSNet x1.0 ready: 512-d embeddings, ~1 run per second, up to 4 people per run.';
      } catch (err) {
        input.checked = false;
        config.reid = false;
        note.textContent = `OSNet failed to load: ${err instanceof Error ? err.message : String(err)}`;
      }
    })();
  });

  window.addEventListener('resize', () => {
    if (mode === 'video') drawFrame();
    else drawStill();
  });
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement) btnFs.textContent = '⛶';
  });
}

/* --------------------------------------------------------------------- boot */

function boot(): void {
  bindControls();
  syncControls();
  setStatus('ready');
  epChip.textContent = webgpuAvailable() ? 'gpu?' : 'cpu';
  $<HTMLElement>('epNote').textContent = webgpuAvailable()
    ? 'WebGPU available. Unsupported graph parts (NMS, TopK) stay on CPU.'
    : 'WebGPU is not available in this browser. CPU (WASM) will be used.';
  $<HTMLElement>('deviceMeta').textContent = `Device: ${navigator.userAgent}`;
  void gpuDescription().then((d) => {
    if (d) $<HTMLElement>('epNote').textContent += ` GPU: ${d}.`;
  });

  // Debug hook for automated verification in a browser session.
  (window as unknown as { __cvTest: unknown }).__cvTest = {
    config,
    engine,
    stats,
    runSelfTest,
    startCamera,
    get people() {
      return people;
    },
    get mode() {
      return mode;
    },
  };
}

boot();
