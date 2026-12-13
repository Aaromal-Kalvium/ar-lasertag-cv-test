import { getRuntimeInfo, gpuDescription } from './engine';
import type { Summary } from './stats';
import type { AppConfig, EpKind, PerfSample, SelfTestResult } from './types';

export interface ReportMeta {
  ep: EpKind | null;
  modelBytes: number;
  config: AppConfig;
  summary: Summary;
  samples: PerfSample[];
  selfTest: SelfTestResult | null;
  camera: { width: number; height: number } | null;
}

const APP_VERSION = '0.1.0';

export function buildReport(meta: ReportMeta): Record<string, unknown> {
  const nav = navigator as Navigator & { deviceMemory?: number };
  const rt = getRuntimeInfo();
  const generated = new Date();
  return {
    report: 'ar-lasertag-cv-test',
    version: APP_VERSION,
    generatedAt: generated.toISOString(),
    note:
      'All numbers were measured on this device during this session. Frames are processed locally and never uploaded.',
    device: {
      userAgent: navigator.userAgent,
      platform: navigator.platform ?? '',
      hardwareConcurrency: navigator.hardwareConcurrency ?? null,
      deviceMemoryGb: nav.deviceMemory ?? null,
      crossOriginIsolated: rt.crossOriginIsolated,
      wasmThreads: rt.threads,
      gpu: 'pending',
      language: navigator.language,
      screen: `${window.screen.width}x${window.screen.height} @${window.devicePixelRatio}x`,
    },
    model: {
      name: 'RTMO-s (mmpose, body7 / COCO-17, 640x640)',
      source:
        'https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip',
      graphInput: 'input [1,3,640,640] float32, letterboxed BGR 0..255, pad 114',
      graphOutputs: 'dets [1,N,5] (x1,y1,x2,y2,score), keypoints [1,N,17,3] (x,y,score)',
      bytes: meta.modelBytes,
      executionProvider: meta.ep,
      runtime: `onnxruntime-web ${rt.ortVersion}`,
      selfTest: meta.selfTest,
    },
    config: {
      ...meta.config,
      modelInput: '640x640 (fixed by the exported graph)',
      tracking: meta.config.tracking ? 'SORT-style IoU + constant velocity, max age 45 frames' : 'off',
      appearance: meta.config.reid ? 'OSNet x1.0 512-d embeddings, cosine >= 0.55 to keep an ID' : 'off',
    },
    camera: meta.camera,
    summary: meta.summary,
    samples: meta.samples,
  };
}

export async function buildReportAsync(meta: ReportMeta): Promise<Record<string, unknown>> {
  const base = buildReport(meta);
  (base.device as Record<string, unknown>).gpu = await gpuDescription();
  return base;
}

export function downloadJson(data: unknown, filename: string): void {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
