// SPDX-License-Identifier: Apache-2.0
// The share card, 1200x675 logical at 2x (2400x1350 backing store). Thumbnail first: at 350 px wide the number, the
// GPU name and the brand must still read. No text under 22 logical px, no stroke under 2. Three variants that can't
// be confused: verified (solid vermilion cells and a hash plate), probe (hollow ink cells, or measured GB/s with no
// plate) and recorded (solid ink cells, from a receipt).
import { drawMatrix, readoutText, rect, textCols } from './matrix';
import { drawPlate } from './plate';
import { drawTape, pacedTimes } from './tape';
import { CARD_URL } from './config';
import { factText } from './facts';
import { projBasis } from './gpuProbe';

export type CardData =
  | { kind: 'verified'; gpu: string; browser: string; os: string; prompt: string; tokens: number;
      plainTps: number; turboTps: number; plainTimes: number[]; turboTimes: number[]; sha256: string; date: string; drafter?: string }
  | { kind: 'probe'; gpu: string; browser: string; os: string; streamGBs: number; computeGFlops: number;
      projLo: number | null; projHi: number | null; projPoints?: number | null;
      caps: { webgpu: boolean; f16: boolean; sg32: boolean; maxBufferMiB: number }; date: string }
  | { kind: 'recorded'; gpu: string; browser: string; os: string; prompt: string; tokens: number;
      plainTps: number; turboTps: number; plainTtftMs: number; turboTtftMs: number; sha256?: string; date: string; receipt: string; drafter?: string };

export const W = 1200, H = 675;
type Pal = { bg: string; ink: string; ink2: string; ink3: string; off: string; signal: string; signalInk: string; ok: string; well: string };
const DARK: Pal = { bg: '#0a0a0b', ink: '#f3f1ec', ink2: '#b9b6ae', ink3: '#8a877f', off: 'rgba(243,241,236,.07)', signal: '#ff5a1f', signalInk: '#ff7a47', ok: '#35c486', well: '#060607' };
const LIGHT: Pal = { bg: '#f3f1ec', ink: '#141312', ink2: '#45423d', ink3: '#6b6760', off: 'rgba(20,19,18,.07)', signal: '#d63f0e', signalInk: '#b8360a', ok: '#12784a', well: '#e9e6df' };
const SANS = '"Geist", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
const MONO = '"Geist Mono", ui-monospace, "SF Mono", Menlo, monospace';
const r1 = (x: number) => (x + 1e-9).toFixed(1);

function fitText(c: CanvasRenderingContext2D, s: string, max: number, weight: number, from: number, to: number): void {
  for (let px = from; px >= to; px -= 2) { c.font = `${weight} ${px}px ${SANS}`; if (c.measureText(s).width <= max) return; }
}
function fitString(c: CanvasRenderingContext2D, s: string, max: number): string {
  if (c.measureText(s).width <= max) return s;
  let t = s;
  while (t.length > 1 && c.measureText(`${t}...`).width > max) t = t.slice(0, -1);
  return `${t}...`;
}

function header(c: CanvasRenderingContext2D, p: Pal, right: string): void {
  c.fillStyle = p.ink; rect(c, 56, 56, 48, 48, 11); c.fill();
  c.strokeStyle = p.signal; c.lineWidth = 3.6; c.lineCap = 'square'; c.lineJoin = 'miter';
  c.beginPath(); c.moveTo(68, 68); c.lineTo(80, 82); c.lineTo(92, 68); c.moveTo(80, 82); c.lineTo(80, 93); c.stroke();
  c.lineCap = 'butt';
  c.fillStyle = p.ink; c.font = `600 30px ${SANS}`; c.textAlign = 'left'; c.fillText('YouxAI WebGPU', 120, 90);
  c.fillStyle = p.ink2; c.font = `500 22px ${MONO}`; c.textAlign = 'right'; c.fillText(right, 1144, 90);
  c.textAlign = 'left';
}

function gpuLine(c: CanvasRenderingContext2D, p: Pal, gpu: string, y: number): void {
  c.fillStyle = p.ink;
  fitText(c, gpu, 820, 600, 50, 36);
  c.fillText(fitString(c, gpu, 820), 56, y);
}

function cta(c: CanvasRenderingContext2D, p: Pal, y: number): void {
  c.font = `500 26px ${SANS}`;
  c.fillStyle = p.ink; const lead = 'Test your GPU: '; c.fillText(lead, 56, y);
  c.fillStyle = p.signalInk; c.fillText(CARD_URL, 56 + c.measureText(lead).width, y);
}

function readout(c: CanvasRenderingContext2D, p: Pal, text: string, ink: string, style: 'fill' | 'hollow', x: number, y: number, cols: number, pitch: number): void {
  const gap = pitch * 0.2;
  drawMatrix(c, text, x, y, { cell: pitch - gap, gap, cols, on: ink, off: p.off, style });
}

export async function drawCard(d: CardData, theme: 'dark' | 'light', scale: 1 | 2 = 2, og = false): Promise<HTMLCanvasElement> {
  try {
    await Promise.all([`600 50px "Geist"`, `500 26px "Geist"`, `400 26px "Geist"`, `500 22px "Geist Mono"`].map((f) => document.fonts.load(f)));
  } catch { /* system fonts */ }
  const p = theme === 'light' ? LIGHT : DARK;
  const h = og ? 630 : H;
  const cv = document.createElement('canvas');
  cv.width = W * scale; cv.height = h * scale;
  const c = cv.getContext('2d')!;
  c.scale(scale, scale);
  c.fillStyle = p.bg; c.fillRect(0, 0, W, h);
  c.textBaseline = 'alphabetic';
  const dy = og ? -45 : 0; // the 1200x630 unfurl image drops the context line and lifts the lower band

  if (d.kind === 'probe') {
    const proj = d.projLo !== null && d.projHi !== null ? (d.projLo + d.projHi) / 2 : null;
    header(c, p, `GPU test, ${d.date}`);
    c.font = `500 22px ${MONO}`; c.fillStyle = p.ink3;
    c.fillText('measured, portable 4-bit probe GB/s', 56, 148);
    readout(c, p, readoutText(d.streamGBs), p.signal, 'fill', 56, 168, 27, 30);
    const useTflops = proj === null && d.computeGFlops >= 1000;
    const secLabel = proj !== null ? 'est. plain decode, tok/s' : useTflops ? 'measured, TFLOPS' : 'measured, GFLOPS';
    const secText = proj !== null ? readoutText(proj, '~') : useTflops ? readoutText(d.computeGFlops / 1000) : String(Math.round(d.computeGFlops));
    const secCols = Math.max(19, textCols(secText));
    const secPitch = secCols > 19 ? Math.max(8, Math.floor(209 / secCols)) : 11;
    c.font = `500 22px ${MONO}`; c.fillStyle = p.ink3; c.textAlign = 'right';
    c.fillText(secLabel, 1144, 148);
    readout(c, p, secText, p.ink, proj !== null ? 'hollow' : 'fill', 1144 - secCols * secPitch, 168, secCols, secPitch);
    c.font = `500 24px ${SANS}`; c.fillStyle = p.ok; c.fillText('known answer passed', 1144, 290); c.textAlign = 'left';
    gpuLine(c, p, d.gpu, 456);
    if (!og) { c.font = `400 26px ${SANS}`; c.fillStyle = p.ink2; c.fillText(`${d.browser} on ${d.os}. 10 second test, ${factText('probe.download')}.`, 56, 504); }
    const caps: [boolean, string][] = [[d.caps.webgpu, 'WebGPU'], [d.caps.f16, 'shader-f16'], [d.caps.sg32, '32-lane subgroups'], [d.caps.maxBufferMiB >= 1024, `max buffer ${d.caps.maxBufferMiB.toLocaleString('en-US')} MiB`]];
    let x = 56;
    c.font = `500 24px ${SANS}`;
    for (const [on, label] of caps) {
      c.lineWidth = 2;
      if (on) { c.fillStyle = p.ink; rect(c, x, 548 + dy, 22, 22, 3); c.fill(); }
      else { c.strokeStyle = p.ink3; rect(c, x + 1, 549 + dy, 20, 20, 3); c.stroke(); }
      c.fillStyle = on ? p.ink : p.ink3; c.fillText(label, x + 34, 568 + dy);
      x += 34 + c.measureText(label).width + 40;
    }
    c.font = `400 22px ${SANS}`; c.fillStyle = p.ink3;
    c.fillText(proj !== null ? `A 10 s kernel test, ${d.projPoints ? projBasis(d.projPoints) : 'an estimate'}. Verified runs carry a hash plate.` : 'A 10 s kernel test with a known answer check. Verified runs carry a hash plate.', 56, 606 + dy);
    cta(c, p, 646 + dy);
    return cv;
  }

  const verified = d.kind === 'verified';
  header(c, p, `${verified ? 'verified run' : 'recorded run'}, ${d.date}`);
  c.font = `500 22px ${MONO}`; c.fillStyle = p.ink3;
  c.fillText(`tokens per second, Turbo, ${d.prompt}`, 56, 148);
  readout(c, p, readoutText(d.turboTps), verified ? p.signal : p.ink, 'fill', 56, 168, 27, 30);
  if (d.sha256) {
    c.font = `500 22px ${MONO}`; c.fillStyle = p.ink3; c.textAlign = 'right'; c.fillText(`SHA-256, ${d.tokens} tokens`, 1144, 148);
    drawPlate(c, d.sha256, 936, 168, { pitch: 13, on: p.ink, off: p.off });
    c.font = `500 24px ${SANS}`; c.fillStyle = p.ok; c.fillText(verified ? 'same hash on both runs' : 'same hash', 1144, 412); c.textAlign = 'left';
  }
  gpuLine(c, p, d.gpu, 456);
  if (!og) { c.font = `400 26px ${SANS}`; c.fillStyle = p.ink2; c.fillText(`Qwen3.5-2B in ${d.browser} on ${d.os}. No server.`, 56, 504); }
  const plainT = verified ? d.plainTimes : pacedTimes(d.plainTtftMs, d.plainTps, d.tokens);
  const turboT = verified ? d.turboTimes : pacedTimes(d.turboTtftMs, d.turboTps, d.tokens);
  const tMax = Math.max(plainT[plainT.length - 1] ?? 1, turboT[turboT.length - 1] ?? 1);
  c.font = `500 22px ${MONO}`; c.fillStyle = p.ink3;
  c.fillText('plain', 56, 558 + dy); c.fillText('Turbo', 56, 592 + dy);
  drawTape(c, plainT, 150, 540 + dy, { width: 700, height: 22, tMax, ink: p.ink2, lane: p.well });
  drawTape(c, turboT, 150, 574 + dy, { width: 700, height: 22, tMax, ink: verified ? p.signal : p.ink, lane: p.well });
  c.textAlign = 'right'; c.font = `600 26px ${SANS}`; c.fillStyle = p.ink;
  c.fillText(`${r1(d.plainTps)} tok/s`, 1144, 560 + dy);
  // The drafter that made the Turbo run: the native MTP head by default, EAGL1 on the Wave 0 receipts and with ?drafter=.
  c.fillText(`${(d.turboTps / d.plainTps + 1e-9).toFixed(2)}x with ${d.drafter ?? 'EAGL1'}`, 1144, 594 + dy);
  c.textAlign = 'left';
  if (!verified) { c.font = `400 22px ${SANS}`; c.fillStyle = p.ink3; c.textAlign = 'right'; c.fillText('tapes paced from the measured rate', 1144, 646 + dy); c.textAlign = 'left'; }
  cta(c, p, 646 + dy);
  return cv;
}

export async function cardBlob(d: CardData, theme: 'dark' | 'light'): Promise<Blob> {
  const cv = await drawCard(d, theme, 2);
  const b = await new Promise<Blob | null>((res) => cv.toBlob(res, 'image/png'));
  if (!b) throw new Error('PNG encode failed');
  return b;
}

export function cardName(d: CardData): string {
  const slug = d.gpu.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'gpu';
  return `youxai-${d.kind}-${slug}-${d.date}.png`;
}
