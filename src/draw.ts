import { SKELETON } from './decode';
import type { AppConfig, TrackedPerson } from './types';

export interface Mapper {
  x(v: number): number;
  y(v: number): number;
  scale: number;
}

function build(
  srcW: number,
  srcH: number,
  cssW: number,
  cssH: number,
  mode: 'cover' | 'contain',
): Mapper {
  const scale =
    mode === 'cover' ? Math.max(cssW / srcW, cssH / srcH) : Math.min(cssW / srcW, cssH / srcH);
  const ox = (cssW - srcW * scale) / 2;
  const oy = (cssH - srcH * scale) / 2;
  return { x: (v) => ox + v * scale, y: (v) => oy + v * scale, scale };
}

export const coverMapper = (sw: number, sh: number, cw: number, ch: number) =>
  build(sw, sh, cw, ch, 'cover');
export const containMapper = (sw: number, sh: number, cw: number, ch: number) =>
  build(sw, sh, cw, ch, 'contain');

function hue(id: number): string {
  const h = (id * 67) % 360;
  return `hsl(${h} 85% 62%)`;
}

export function drawScene(
  canvas: HTMLCanvasElement,
  people: TrackedPerson[],
  cfg: AppConfig,
  map: Mapper,
  showIds: boolean,
): void {
  const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
  const cssW = canvas.clientWidth;
  const cssH = canvas.clientHeight;
  const w = Math.round(cssW * dpr);
  const h = Math.round(cssH * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  for (const p of people) {
    const color = hue(p.id);

    if (cfg.skeleton) {
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.9;
      ctx.beginPath();
      for (const [a, b] of SKELETON) {
        const ax = p.kps[a * 3];
        const ay = p.kps[a * 3 + 1];
        const as = p.kps[a * 3 + 2];
        const bx = p.kps[b * 3];
        const by = p.kps[b * 3 + 1];
        const bs = p.kps[b * 3 + 2];
        if (as < cfg.kpThr || bs < cfg.kpThr) continue;
        ctx.moveTo(map.x(ax), map.y(ay));
        ctx.lineTo(map.x(bx), map.y(by));
      }
      ctx.stroke();

      ctx.fillStyle = color;
      for (let k = 0; k < 17; k++) {
        if (p.kps[k * 3 + 2] < cfg.kpThr) continue;
        ctx.beginPath();
        ctx.arc(map.x(p.kps[k * 3]), map.y(p.kps[k * 3 + 1]), 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }

    if (cfg.boxes) {
      const x1 = map.x(p.box[0]);
      const y1 = map.y(p.box[1]);
      const x2 = map.x(p.box[2]);
      const y2 = map.y(p.box[3]);
      const c = Math.min(18, (x2 - x1) / 4, (y2 - y1) / 4);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      // corner brackets
      ctx.moveTo(x1, y1 + c);
      ctx.lineTo(x1, y1);
      ctx.lineTo(x1 + c, y1);
      ctx.moveTo(x2 - c, y1);
      ctx.lineTo(x2, y1);
      ctx.lineTo(x2, y1 + c);
      ctx.moveTo(x2, y2 - c);
      ctx.lineTo(x2, y2);
      ctx.lineTo(x2 - c, y2);
      ctx.moveTo(x1 + c, y2);
      ctx.lineTo(x1, y2);
      ctx.lineTo(x1, y2 - c);
      ctx.stroke();
      ctx.globalAlpha = 0.35;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.globalAlpha = 1;

      if (showIds || cfg.scores) {
        const label = [showIds ? `P${p.id}` : '', cfg.scores ? p.score.toFixed(2) : '']
          .filter(Boolean)
          .join(' ');
        if (label) {
          ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
          const tw = ctx.measureText(label).width;
          const ly = Math.max(12, y1 - 8);
          ctx.fillStyle = 'rgba(8,9,12,0.72)';
          ctx.fillRect(x1, ly - 11, tw + 10, 16);
          ctx.fillStyle = color;
          ctx.fillText(label, x1 + 5, ly);
        }
      }
    }
  }
}
