// SPDX-License-Identifier: Apache-2.0
// The recorded race stage: replays the timing of the Apple M1 receipt for one prompt domain.
// Plain decode emits one token per recorded ms/token. The drafted run emits verify-pass bursts of
// 1 to 3 tokens (K=2) whose mean matches the recorded tau; burst order is simulated, total time is not.
import { RECEIPTS } from './receipts';

export type Row = (typeof RECEIPTS.qwen.rows)[number];
const Q = RECEIPTS.qwen;
const COLS = 25;
const GAUGE_MAX = 120;
const ARC = Math.PI * 90;

const $ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const fmt = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '-');

function gaugeSvg(): string {
  const ticks = [0, 30, 60, 90, 120].map((v) => {
    const a = Math.PI * (1 - v / GAUGE_MAX);
    const c = Math.cos(a), s = Math.sin(a);
    const x1 = 110 + c * 100, y1 = 112 - s * 100, x2 = 110 + c * 106, y2 = 112 - s * 106;
    const lx = 110 + c * 118, ly = 112 - s * 118 + 3;
    return `<line class="g-tick" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}"/>`
      + `<text class="g-lbl" x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle">${v}</text>`;
  }).join('');
  return `<svg viewBox="-12 -12 244 140" role="img" aria-label="tokens per second">
    ${ticks}
    <path class="g-track" d="M20 112 A90 90 0 0 1 200 112"/>
    <path class="g-fill" d="M20 112 A90 90 0 0 1 200 112" stroke-dasharray="${ARC.toFixed(2)}" stroke-dashoffset="${ARC.toFixed(2)}"/>
    <text class="g-val" x="110" y="98" text-anchor="middle">0.0</text>
    <text class="g-unit" x="110" y="120" text-anchor="middle">TOK/S</text>
  </svg>`;
}

function setGauge(lane: HTMLElement, tps: number): void {
  const fill = $<SVGPathElement>('.g-fill', lane), val = $<SVGTextElement>('.g-val', lane);
  const f = Math.max(0, Math.min(1, tps / GAUGE_MAX));
  fill.setAttribute('stroke-dashoffset', (ARC * (1 - f)).toFixed(2));
  val.textContent = fmt(tps, 2);
}

// Small seeded PRNG so every visit sees the same burst pattern for a prompt.
function rng(seed: string): () => number {
  let h = 2166136261;
  for (const ch of seed) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  return () => {
    h += 0x6d2b79f5; let t = h;
    t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Burst sizes 1 + [d1 accepted] + [d1 and d2 accepted], with per-draft acceptance a chosen so
// that 1 + a + a^2 = tau. Returns cumulative token counts per verify pass.
export function bursts(r: Row): number[] {
  const a = (-1 + Math.sqrt(Math.max(0, 4 * r.tau - 3))) / 2;
  const rand = rng(r.id);
  const out: number[] = [];
  let n = 0;
  while (n < r.tokens) {
    let c = 1;
    if (rand() < a) { c++; if (rand() < a) c++; }
    n = Math.min(r.tokens, n + c);
    out.push(n);
  }
  return out;
}

export function mountStage(onDownload: (r: Row) => void): { row: () => Row } {
  const tabs = $('#domainTabs');
  const laneA = $('.lane-a'), laneB = $('.lane-b');
  const versus = $('.versus'), seal = $('#seal');
  let idx = 0, raf = 0;

  $('#stageMeta').innerHTML = `Recorded receipt · ${Q.machine}<span class="drafter"> · ${Q.drafter}</span>`;
  for (const lane of [laneA, laneB]) $('.gauge', lane).innerHTML = gaugeSvg();
  const maxTok = Math.max(...Q.rows.map((r) => r.tokens));
  const cellHtml = Array.from({ length: Math.ceil(maxTok / COLS) * COLS }, () => '<i></i>').join('');
  const cellsA = $('[data-cells="a"]'), cellsB = $('[data-cells="b"]');
  cellsA.innerHTML = cellHtml; cellsB.innerHTML = cellHtml;
  const cA = Array.from(cellsA.children) as HTMLElement[], cB = Array.from(cellsB.children) as HTMLElement[];

  tabs.innerHTML = Q.rows.map((r, i) => `<button role="tab" type="button" aria-selected="${i === 0}" data-i="${i}">${r.label}<small>${r.speedup.toFixed(2)}x</small></button>`).join('');

  const stat = (lane: HTMLElement, k: string, v: string) => { const el = lane.querySelector(`[data-s="${k}"]`); if (el) el.textContent = v; };

  function reset(r: Row): void {
    cancelAnimationFrame(raf);
    [cA, cB].forEach((cells) => cells.forEach((c, i) => { c.className = i < r.tokens ? '' : 'pad'; }));
    for (const lane of [laneA, laneB]) { setGauge(lane, 0); stat(lane, 'ms', '-'); stat(lane, 'n', `0/${r.tokens}`); stat(lane, 't', '0.00 s'); }
    $('#vsNum').textContent = `${r.speedup.toFixed(2)}x`;
    $('#vsTau').textContent = `tau ${r.tau.toFixed(3)}`;
    versus.classList.remove('win');
    seal.classList.remove('stamp');
  }

  function finish(r: Row): void {
    cA.forEach((c, i) => { if (i < r.tokens) c.className = 'on'; });
    cB.forEach((c, i) => { if (i < r.tokens) c.className = 'on'; });
    const lanes: [HTMLElement, number, number][] = [[laneA, r.plainTokS, r.plainMsPerTok], [laneB, r.draftTokS, r.draftMsPerTok]];
    for (const [lane, tps, ms] of lanes) {
      setGauge(lane, tps); stat(lane, 'ms', fmt(ms, 2)); stat(lane, 'n', `${r.tokens}/${r.tokens}`); stat(lane, 't', `${fmt((r.tokens * ms) / 1000, 2)} s`);
    }
    void versus.offsetWidth; versus.classList.add('win');
    void seal.offsetWidth; seal.classList.add('stamp');
  }

  function play(): void {
    const r = Q.rows[idx]!;
    reset(r);
    const b = bursts(r);
    const totalB = r.tokens * r.draftMsPerTok;
    const passMs = totalB / b.length;
    let shownA = 0, shownB = 0, lastBurst: number[] = [];
    const t0 = performance.now();
    const frame = (now: number) => {
      // The first rAF timestamp can precede t0, so clamp elapsed time at zero.
      const t = Math.max(0, now - t0);
      const nA = Math.min(r.tokens, Math.floor(t / r.plainMsPerTok));
      const pass = Math.min(b.length, Math.floor(t / passMs));
      const nB = pass ? b[pass - 1]! : 0;
      for (let i = shownA; i < nA; i++) cA[i]!.className = 'on';
      if (nB > shownB) {
        lastBurst.forEach((i) => { cB[i]!.className = 'on'; });
        lastBurst = [];
        for (let i = shownB; i < nB; i++) { cB[i]!.className = 'on burst'; lastBurst.push(i); }
      }
      shownA = nA; shownB = nB;
      // Rate as tokens over (elapsed + one step), so the needle spins up instead of spiking on the first burst.
      if (nA < r.tokens) { setGauge(laneA, (nA / (t + r.plainMsPerTok)) * 1000); stat(laneA, 'n', `${nA}/${r.tokens}`); stat(laneA, 't', `${fmt(t / 1000, 2)} s`); }
      if (nB < r.tokens) { setGauge(laneB, (nB / (t + passMs)) * 1000); stat(laneB, 'n', `${nB}/${r.tokens}`); stat(laneB, 't', `${fmt(t / 1000, 2)} s`); }
      else if (laneB.dataset.done !== '1') {
        laneB.dataset.done = '1';
        setGauge(laneB, r.draftTokS); stat(laneB, 'ms', fmt(r.draftMsPerTok, 2)); stat(laneB, 'n', `${r.tokens}/${r.tokens}`); stat(laneB, 't', `${fmt(totalB / 1000, 2)} s`);
        lastBurst.forEach((i) => { cB[i]!.className = 'on'; });
      }
      if (nA < r.tokens) raf = requestAnimationFrame(frame);
      else { laneB.dataset.done = ''; finish(r); }
    };
    laneB.dataset.done = '';
    raf = requestAnimationFrame(frame);
  }

  tabs.querySelectorAll<HTMLButtonElement>('button').forEach((btn) => btn.addEventListener('click', () => {
    idx = Number(btn.dataset.i);
    tabs.querySelectorAll('button').forEach((x) => x.setAttribute('aria-selected', String(x === btn)));
    play();
  }));
  $('#playStage').addEventListener('click', play);
  $('#dlRecorded').addEventListener('click', () => onDownload(Q.rows[idx]!));

  // Ready on arrival: play once when the stage is on screen, or show the final state if motion is reduced.
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  reset(Q.rows[0]!);
  if (reduce) finish(Q.rows[0]!);
  else {
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); setTimeout(play, 350); } }, { threshold: 0.35 });
    io.observe($('#stage'));
  }
  return { row: () => Q.rows[idx]! };
}
