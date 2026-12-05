// SPDX-License-Identifier: Apache-2.0
// 1200x675 PNG benchmark receipt, drawn on a canvas. Works for the recorded M1 receipt and for a live run.
import { BRAND, PRODUCT, REPO_SLUG } from './config';

export type CardData = {
  kind: 'recorded' | 'live';
  prompt: string;
  tokens: number;
  plainTps: number;
  specTps: number;
  tau: number;
  gpu: string;
  browser: string;
  exact: boolean;
  exactLine: string; // e.g. "720/720 live runs" or "sha256 3fa1c0..."
  date: string;
  /** Live runs only: how this GPU compares with the recorded Apple M1 receipt. */
  vsM1?: string;
};

const W = 1200, H = 675;

type Pal = { bg: string; card: string; ink: string; ink2: string; muted: string; line: string; signal: string; titanium: string; ok: string; bad: string; grid: string };
const DARK: Pal = { bg: '#0b0c0e', card: '#121317', ink: '#f4f2ec', ink2: '#b4b9c3', muted: '#7f8794', line: 'rgba(255,255,255,0.09)', signal: '#e85d2a', titanium: '#7c8698', ok: '#2ec27e', bad: '#ef5b4f', grid: 'rgba(255,255,255,0.06)' };
const LIGHT: Pal = { bg: '#f7f5ef', card: '#fffdf8', ink: '#14171d', ink2: '#3c424d', muted: '#6b7280', line: 'rgba(20,23,29,0.12)', signal: '#d9531f', titanium: '#6f7a8c', ok: '#138a52', bad: '#c0352b', grid: 'rgba(20,23,29,0.07)' };

const SANS = '"Geist", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
const MONO = '"Geist Mono", ui-monospace, "SF Mono", Menlo, monospace';
const SERIF = '"Instrument Serif", Georgia, serif';

function rr(c: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  c.beginPath(); c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r);
  c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
}

function fit(c: CanvasRenderingContext2D, s: string, max: number): string {
  if (c.measureText(s).width <= max) return s;
  let t = s;
  while (t.length > 1 && c.measureText(`${t}...`).width > max) t = t.slice(0, -1);
  return `${t}...`;
}

export async function drawReceipt(d: CardData, theme: 'dark' | 'light'): Promise<HTMLCanvasElement> {
  try {
    await Promise.all([`600 20px "Geist"`, `500 20px "Geist Mono"`, `italic 40px "Instrument Serif"`].map((f) => document.fonts.load(f)));
  } catch { /* fall back to system fonts */ }
  const p = theme === 'light' ? LIGHT : DARK;
  const cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const c = cv.getContext('2d')!;

  // Matte canvas with the house ring motif: hairline concentric rings and a soft vermilion core, top right.
  c.fillStyle = p.bg; c.fillRect(0, 0, W, H);
  const cx = 1080, cy = 40;
  const g = c.createRadialGradient(cx, cy, 10, cx, cy, 420);
  g.addColorStop(0, theme === 'light' ? 'rgba(217,83,31,0.10)' : 'rgba(232,93,42,0.15)'); g.addColorStop(1, 'rgba(0,0,0,0)');
  c.fillStyle = g; c.fillRect(0, 0, W, H);
  c.save();
  c.beginPath(); c.rect(28, 28, W - 56, H - 56); c.clip();
  const hair = theme === 'light' ? '20,23,29' : '255,255,255';
  ([[380, 0.07, []], [290, 0.06, []], [200, 0.06, [3, 7]], [112, 0.0, []]] as [number, number, number[]][]).forEach(([r, a, dash]) => {
    c.setLineDash(dash); c.lineWidth = 1;
    c.strokeStyle = a ? `rgba(${hair},${a})` : (theme === 'light' ? 'rgba(217,83,31,0.35)' : 'rgba(232,93,42,0.40)');
    c.beginPath(); c.arc(cx, cy, r, 0, Math.PI * 2); c.stroke();
  });
  c.setLineDash([]);
  c.restore();
  c.strokeStyle = p.line; c.lineWidth = 1;
  rr(c, 28.5, 28.5, W - 57, H - 57, 22); c.stroke();

  // Header.
  c.fillStyle = p.ink; rr(c, 64, 62, 40, 40, 10); c.fill();
  c.fillStyle = p.bg; c.font = `italic 400 32px ${SERIF}`; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillText('Y', 84, 83);
  c.textAlign = 'left'; c.textBaseline = 'alphabetic';
  c.fillStyle = p.ink; c.font = `600 24px ${SANS}`; c.fillText(BRAND, 120, 82);
  c.fillStyle = p.muted; c.font = `500 15px ${MONO}`; c.fillText(PRODUCT.toUpperCase(), 120, 103);
  c.textAlign = 'right';
  c.fillStyle = p.muted; c.font = `500 14px ${MONO}`;
  c.fillText(d.kind === 'live' ? 'LIVE RUN RECEIPT' : 'RECORDED BENCHMARK RECEIPT', W - 64, 80);
  c.fillText(d.date, W - 64, 102);
  c.textAlign = 'left';
  c.strokeStyle = p.line; c.setLineDash([4, 6]); c.beginPath(); c.moveTo(64, 132); c.lineTo(W - 64, 132); c.stroke(); c.setLineDash([]);

  // Headline: speedup.
  const speed = d.plainTps > 0 ? d.specTps / d.plainTps : NaN;
  c.fillStyle = p.muted; c.font = `500 14px ${MONO}`; c.fillText('SPEEDUP OVER PLAIN GREEDY DECODE', 64, 178);
  c.fillStyle = p.signal; c.font = `italic 400 150px ${SERIF}`;
  const sp = Number.isFinite(speed) ? `${speed.toFixed(2)}x` : 'n/a';
  c.fillText(sp, 58, 312);
  const spW = c.measureText(sp).width;
  c.fillStyle = p.ink2; c.font = `500 18px ${SANS}`;
  c.fillText(fit(c, `Qwen3.5-2B · ${d.prompt} · ${d.tokens} tokens`, 470 - Math.max(0, spW - 300)), 64, 350);

  // Bars.
  const bx = 600, bw = 536, max = Math.max(120, Math.ceil(Math.max(d.plainTps, d.specTps) / 20) * 20);
  const bar = (y: number, label: string, v: number, color: string, strong: boolean) => {
    c.fillStyle = p.muted; c.font = `500 13px ${MONO}`; c.fillText(label, bx, y);
    c.fillStyle = p.grid; rr(c, bx, y + 14, bw, 30, 7); c.fill();
    c.fillStyle = color; rr(c, bx, y + 14, Math.max(8, (v / max) * bw), 30, 7); c.fill();
    c.textAlign = 'right';
    c.font = `500 13px ${MONO}`; c.fillStyle = p.muted; c.fillText('TOK/S', bx + bw, y);
    const uw = c.measureText('TOK/S').width + 10;
    c.fillStyle = strong ? p.ink : p.ink2; c.font = `600 ${strong ? 44 : 34}px ${MONO}`;
    c.fillText(v.toFixed(2), bx + bw - uw, y);
    c.textAlign = 'left';
  };
  bar(206, 'PLAIN GREEDY · d0', d.plainTps, p.titanium, false);
  bar(316, 'SPECULATIVE · EAGL1 K=2', d.specTps, p.signal, true);

  // Detail grid.
  const rows: [string, string][] = [
    ['GPU', d.gpu], ['BROWSER', d.browser],
    ['TAU (TOKENS/PASS)', Number.isFinite(d.tau) && d.tau > 0 ? d.tau.toFixed(3) : 'n/a'],
    d.vsM1 ? ['VS APPLE M1 RECEIPT', d.vsM1] : ['DRAFTER', 'EAGL1 25.9 MiB, 4-bit target'],
  ];
  const gy = 420;
  c.strokeStyle = p.line; c.beginPath(); c.moveTo(64, gy - 22); c.lineTo(W - 64, gy - 22); c.stroke();
  rows.forEach(([k, v], i) => {
    const x = 64 + (i % 2) * 536, y = gy + Math.floor(i / 2) * 58;
    c.fillStyle = p.muted; c.font = `500 12.5px ${MONO}`; c.fillText(k, x, y);
    c.fillStyle = p.ink; c.font = `500 19px ${SANS}`; c.fillText(fit(c, v, 500), x, y + 26);
  });

  // Seal.
  const sy = 546;
  const ok = d.exact;
  c.fillStyle = ok ? (theme === 'light' ? 'rgba(19,138,82,0.09)' : 'rgba(46,194,126,0.12)') : 'rgba(239,91,79,0.12)';
  rr(c, 64, sy, 640, 58, 12); c.fill();
  c.strokeStyle = ok ? p.ok : p.bad; c.lineWidth = 1.5; rr(c, 64.5, sy + .5, 639, 57, 12); c.stroke();
  c.lineWidth = 2.4; c.lineCap = 'round'; c.lineJoin = 'round';
  c.beginPath(); c.moveTo(92, sy + 16); c.lineTo(80, sy + 21); c.lineTo(80, sy + 30); c.quadraticCurveTo(80, sy + 42, 92, sy + 47);
  c.quadraticCurveTo(104, sy + 42, 104, sy + 30); c.lineTo(104, sy + 21); c.closePath(); c.stroke();
  if (ok) { c.beginPath(); c.moveTo(86.5, sy + 31); c.lineTo(90.5, sy + 35); c.lineTo(98, sy + 27); c.stroke(); }
  c.fillStyle = ok ? p.ok : p.bad; c.font = `600 19px ${MONO}`;
  c.fillText(ok ? 'SHA-256 EXACT MATCH' : 'SHA-256 MISMATCH', 120, sy + 27);
  c.font = `500 14px ${MONO}`; c.fillStyle = p.ink2; c.fillText(fit(c, d.exactLine, 560), 120, sy + 47);

  // Archival stamp.
  c.save();
  c.translate(1046, 560); c.rotate(-0.16);
  const ink = d.exact ? p.signal : p.bad;
  c.strokeStyle = ink; c.fillStyle = ink; c.globalAlpha = 0.88;
  c.lineWidth = 2.5; c.beginPath(); c.arc(0, 0, 70, 0, Math.PI * 2); c.stroke();
  c.lineWidth = 1; c.beginPath(); c.arc(0, 0, 51, 0, Math.PI * 2); c.stroke();
  c.textAlign = 'center'; c.textBaseline = 'middle';
  c.font = `italic 400 27px ${SERIF}`; c.fillText(d.exact ? 'Verified' : 'Mismatch', 0, -4);
  c.font = `600 9.5px ${MONO}`; c.fillText(d.kind === 'live' ? 'LIVE RUN' : 'M1 · W14A', 0, 19);
  c.font = `600 10px ${MONO}`;
  const ring = `${BRAND.toUpperCase()} · ARCHIVAL · ${d.exact ? 'VERIFIED' : 'UNVERIFIED'} RECEIPT · `.split('');
  ring.forEach((ch, i) => { c.save(); c.rotate((i / ring.length) * Math.PI * 2); c.fillText(ch, 0, -60.5); c.restore(); });
  c.restore();

  // Footer.
  c.textAlign = 'left'; c.textBaseline = 'alphabetic'; c.globalAlpha = 1;
  c.fillStyle = p.muted; c.font = `500 13px ${MONO}`;
  c.fillText(`github.com/${REPO_SLUG}`, 64, 632);
  return cv;
}

export async function downloadReceipt(d: CardData, theme: 'dark' | 'light', name: string): Promise<void> {
  const cv = await drawReceipt(d, theme);
  const blob = await new Promise<Blob | null>((res) => cv.toBlob(res, 'image/png'));
  if (!blob) return;
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
