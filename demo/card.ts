// SPDX-License-Identifier: Apache-2.0
// 1200x675 PNG benchmark receipt, drawn on a canvas. Works for the recorded M1 receipt and for a live run.
import { BRAND, REPO_SLUG } from './config';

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
  /** Recorded runs: the small label inside the stamp. */
  stamp?: string;
};

const W = 1200, H = 675;

type Pal = { bg: string; card: string; ink: string; ink2: string; muted: string; line: string; signal: string; titanium: string; ok: string; bad: string; grid: string };
const DARK: Pal = { bg: '#090a0d', card: '#101115', ink: '#f2f1ed', ink2: '#b3b5bb', muted: '#80838c', line: 'rgba(255,255,255,0.09)', signal: '#ff5b24', titanium: '#7c8698', ok: '#3ccf8e', bad: '#ff5f56', grid: 'rgba(255,255,255,0.06)' };
const LIGHT: Pal = { bg: '#f4f3ef', card: '#fbfaf7', ink: '#111216', ink2: '#3d4048', muted: '#6c6f77', line: 'rgba(17,18,22,0.12)', signal: '#e2470f', titanium: '#6f7a8c', ok: '#138a52', bad: '#c0352b', grid: 'rgba(17,18,22,0.07)' };

const SANS = '"Geist", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif';
const MONO = '"Geist Mono", ui-monospace, "SF Mono", Menlo, monospace';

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
    await Promise.all([`600 20px "Geist"`, `500 20px "Geist Mono"`].map((f) => document.fonts.load(f)));
  } catch { /* fall back to system fonts */ }
  const p = theme === 'light' ? LIGHT : DARK;
  const cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const c = cv.getContext('2d')!;

  // Matte canvas with the house dot matrix, brightest toward the top right.
  c.fillStyle = p.bg; c.fillRect(0, 0, W, H);
  const hair = theme === 'light' ? '17,18,22' : '255,255,255';
  for (let y = 50; y < H - 40; y += 22) for (let x = 50; x < W - 40; x += 22) {
    const d = Math.hypot(x - 1100, y - 40) / 900;
    const a = Math.max(0, 0.11 - d * 0.1);
    if (a > 0.004) { c.fillStyle = `rgba(${hair},${a.toFixed(3)})`; c.fillRect(x - 1, y - 1, 2, 2); }
  }
  c.strokeStyle = p.line; c.lineWidth = 1;
  rr(c, 28.5, 28.5, W - 57, H - 57, 22); c.stroke();

  // Header.
  c.fillStyle = p.ink; rr(c, 64, 62, 40, 40, 9); c.fill();
  c.strokeStyle = p.signal; c.lineWidth = 3.2; c.lineCap = 'square'; c.lineJoin = 'miter';
  c.beginPath(); c.moveTo(74, 72); c.lineTo(84, 84); c.lineTo(94, 72); c.moveTo(84, 84); c.lineTo(84, 93); c.stroke();
  c.lineCap = 'butt';
  c.fillStyle = p.ink; c.font = `600 24px ${SANS}`; c.fillText(BRAND, 120, 82);
  c.fillStyle = p.muted; c.font = `500 15px ${MONO}`; c.fillText('YOUXAI WEBGPU · QWEN3.5-2B', 120, 103);
  c.textAlign = 'right';
  c.fillStyle = p.muted; c.font = `500 14px ${MONO}`;
  c.fillText(d.kind === 'live' ? 'LIVE RUN RECEIPT' : 'RECORDED BENCHMARK RECEIPT', W - 64, 80);
  c.fillText(d.date, W - 64, 102);
  c.textAlign = 'left';
  c.strokeStyle = p.line; c.setLineDash([4, 6]); c.beginPath(); c.moveTo(64, 132); c.lineTo(W - 64, 132); c.stroke(); c.setLineDash([]);

  // Headline: speedup.
  const speed = d.plainTps > 0 ? d.specTps / d.plainTps : NaN;
  c.fillStyle = p.muted; c.font = `500 14px ${MONO}`; c.fillText('SPEEDUP OVER PLAIN GREEDY DECODE', 64, 178);
  c.fillStyle = p.signal; c.font = `600 132px ${SANS}`;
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
  c.font = `600 22px ${SANS}`; c.fillText(d.exact ? 'Verified' : 'Mismatch', 0, -4);
  c.font = `600 9.5px ${MONO}`; c.fillText(d.kind === 'live' ? 'LIVE RUN' : (d.stamp ?? 'M1 RECEIPT'), 0, 19);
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
