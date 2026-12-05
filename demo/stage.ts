// SPDX-License-Identifier: Apache-2.0
// The recorded race stage: replays the timing of the Apple M1 receipt for one prompt domain, with
// representative text streaming in both lanes. Plain decode emits one token per recorded ms/token.
// The drafted run emits verify-pass bursts of 1 to 3 tokens (K=2) whose mean matches the recorded
// tau; burst order is simulated, the token count and total time are the receipt's.
import { RECEIPTS } from './receipts';
import { SAMPLES, splitTokens } from './samples';

export type Row = (typeof RECEIPTS.qwen.rows)[number];
const Q = RECEIPTS.qwen;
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

async function sha256Text(s: string): Promise<string> {
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(s)));
  return Array.from(h, (b) => b.toString(16).padStart(2, '0')).join('');
}

export function mountStage(onDownload: (r: Row) => void): { row: () => Row } {
  const tabs = $('#domainTabs');
  const laneA = $('.lane-a'), laneB = $('.lane-b');
  const versus = $('.versus'), seal = $('#seal'), sealMain = $('.seal-main', seal), sealSub = $('.seal-sub', seal);
  const textA = $('[data-stream="a"] .stream-text'), textB = $('[data-stream="b"] .stream-text');
  const barA = $<HTMLElement>('[data-stream="a"] .stream-bar i'), barB = $<HTMLElement>('[data-stream="b"] .stream-bar i');
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let idx = 0, raf = 0, run = 0;

  $('#stageMeta').innerHTML = `Recorded receipt · ${Q.machine}<span class="drafter"> · ${Q.drafter}</span>`;
  for (const lane of [laneA, laneB]) $('.gauge', lane).innerHTML = gaugeSvg();
  tabs.innerHTML = Q.rows.map((r, i) => `<button role="tab" type="button" aria-selected="${i === 0}" data-i="${i}">${r.label}<small>${r.speedup.toFixed(2)}x</small></button>`).join('');

  const stat = (lane: HTMLElement, k: string, v: string) => { const el = lane.querySelector(`[data-s="${k}"]`); if (el) el.textContent = v; };
  const toks = (r: Row) => splitTokens(SAMPLES[r.id] ?? '', r.tokens);
  // Keep the newest line in view without fighting a reader who scrolled up.
  const follow = (el: HTMLElement) => { const box = el.parentElement!; if (box.scrollHeight - box.scrollTop - box.clientHeight < 80) box.scrollTop = box.scrollHeight; };

  function reset(r: Row): void {
    cancelAnimationFrame(raf); run++;
    textA.textContent = ''; textB.textContent = '';
    textA.parentElement!.scrollTop = 0; textB.parentElement!.scrollTop = 0;
    barA.style.transform = 'scaleX(0)'; barB.style.transform = 'scaleX(0)';
    for (const lane of [laneA, laneB]) { setGauge(lane, 0); stat(lane, 'ms', '-'); stat(lane, 'n', `0/${r.tokens}`); stat(lane, 't', '0.00 s'); lane.classList.remove('done'); }
    $('#vsNum').textContent = `${r.speedup.toFixed(2)}x`;
    $('#vsTau').textContent = `tau ${r.tau.toFixed(3)}`;
    versus.classList.remove('win');
    seal.className = 'seal pending';
    sealMain.textContent = 'SHA-256 · hashing when both lanes finish';
    sealSub.textContent = `${Q.cumulativeExactRuns}/${Q.cumulativeRuns} recorded M1 runs exact`;
  }

  function settle(lane: HTMLElement, r: Row, tps: number, ms: number): void {
    setGauge(lane, tps); stat(lane, 'ms', fmt(ms, 2)); stat(lane, 'n', `${r.tokens}/${r.tokens}`); stat(lane, 't', `${fmt((r.tokens * ms) / 1000, 2)} s`);
    lane.classList.add('done');
  }

  async function finish(r: Row, t: string[], myRun: number): Promise<void> {
    const full = t.join('');
    if (textA.textContent !== full) textA.textContent = full;
    if (textB.textContent !== full) textB.textContent = full;
    barA.style.transform = 'scaleX(1)'; barB.style.transform = 'scaleX(1)';
    settle(laneA, r, r.plainTokS, r.plainMsPerTok); settle(laneB, r, r.draftTokS, r.draftMsPerTok);
    void versus.offsetWidth; versus.classList.add('win');
    // Hash what each lane actually shows. They match by construction here; the live runner below hashes model token ids.
    const [ha, hb] = await Promise.all([sha256Text(textA.textContent ?? ''), sha256Text(textB.textContent ?? '')]);
    if (myRun !== run) return;
    const same = ha === hb;
    seal.className = `seal ${same ? 'ok' : 'bad'}`;
    sealMain.textContent = same ? `SHA-256 EXACT MATCH · ${ha.slice(0, 12)}` : 'SHA-256 MISMATCH';
    sealSub.textContent = `${Q.cumulativeExactRuns}/${Q.cumulativeRuns} recorded M1 runs exact`;
    void seal.offsetWidth; seal.classList.add('stamp');
  }

  function play(): void {
    const r = Q.rows[idx]!;
    reset(r);
    const myRun = run;
    const t = toks(r);
    if (reduce) { void finish(r, t, myRun); return; }
    const b = bursts(r);
    const totalB = r.tokens * r.draftMsPerTok;
    const passMs = totalB / b.length;
    let shownA = 0, shownB = 0, doneB = false;
    const t0 = performance.now();
    const frame = (now: number) => {
      if (myRun !== run) return;
      // The first rAF timestamp can precede t0, so clamp elapsed time at zero.
      const el = Math.max(0, now - t0);
      const nA = Math.min(r.tokens, Math.floor(el / r.plainMsPerTok));
      const pass = Math.min(b.length, Math.floor(el / passMs));
      const nB = pass ? b[pass - 1]! : 0;
      if (nA > shownA) {
        textA.append(t.slice(shownA, nA).join(''));
        shownA = nA; follow(textA);
        barA.style.transform = `scaleX(${nA / r.tokens})`;
      }
      if (nB > shownB) {
        // Every verify pass that landed since the last frame becomes its own highlighted burst.
        let from = shownB;
        for (let p = 0; p < pass; p++) {
          const end = b[p]!;
          if (end <= from) continue;
          const span = document.createElement('span');
          span.className = `bt n${end - from}`;
          span.textContent = t.slice(from, end).join('');
          textB.append(span); from = end;
        }
        shownB = nB; follow(textB);
        barB.style.transform = `scaleX(${nB / r.tokens})`;
      }
      // Rate as tokens over (elapsed + one step), so the needle spins up instead of spiking on the first burst.
      if (nA < r.tokens) { setGauge(laneA, (nA / (el + r.plainMsPerTok)) * 1000); stat(laneA, 'n', `${nA}/${r.tokens}`); stat(laneA, 't', `${fmt(el / 1000, 2)} s`); if (nA) stat(laneA, 'ms', fmt(el / nA, 2)); }
      if (nB < r.tokens) { setGauge(laneB, (nB / (el + passMs)) * 1000); stat(laneB, 'n', `${nB}/${r.tokens}`); stat(laneB, 't', `${fmt(el / 1000, 2)} s`); if (nB) stat(laneB, 'ms', fmt(el / nB, 2)); }
      else if (!doneB) { doneB = true; settle(laneB, r, r.draftTokS, r.draftMsPerTok); }
      if (nA < r.tokens) raf = requestAnimationFrame(frame);
      else void finish(r, t, myRun);
    };
    raf = requestAnimationFrame(frame);
  }

  tabs.querySelectorAll<HTMLButtonElement>('button').forEach((btn) => btn.addEventListener('click', () => {
    idx = Number(btn.dataset.i);
    tabs.querySelectorAll('button').forEach((x) => x.setAttribute('aria-selected', String(x === btn)));
    play();
  }));
  $('#playStage').addEventListener('click', play);
  $('#heroPlay')?.addEventListener('click', () => {
    $('#stage').scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' });
    setTimeout(play, reduce ? 0 : 450);
  });
  $('#dlRecorded').addEventListener('click', () => onDownload(Q.rows[idx]!));

  // Ready on arrival: play once when the stage is on screen, or show the final state if motion is reduced.
  reset(Q.rows[0]!);
  if (reduce) void finish(Q.rows[0]!, toks(Q.rows[0]!), run);
  else {
    const io = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) { io.disconnect(); setTimeout(play, 350); } }, { threshold: 0.3 });
    io.observe($('#stage'));
  }
  return { row: () => Q.rows[idx]! };
}
