// SPDX-License-Identifier: Apache-2.0
// How it works: the DeltaNet rewind as one figure with a four stop control, and quant drift as a dot plot.
import { DRIFT, RECOVERY, factText } from './facts';
import { repoPath } from './config';
import { fitCanvas, redrawOn, rect, token } from './matrix';

const $ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const chip = (key: string) => `<span class="rc" data-fact="${key}">${factText(key)}</span>`;

// ------------------------------------------------------------------------------- rewind
const STOPS = [
  { t: 'Draft', m: 'K=2',
    title: 'The drafter proposes two tokens',
    body: () => `The drafter guesses two tokens from the target model's own hidden state. By default that's Qwen3.5's own MTP head; one call of the trained EAGL1 drafter takes ${chip('stage.draft')} on the M1.` },
  { t: 'Verify', m: 'one pass',
    title: 'One pass checks all three columns',
    body: () => `The live DeltaNet state is read, never written. Candidate states go to an ${chip('stage.side')} side buffer and each column's projections to a ${chip('stage.proj')} buffer. The pass takes ${chip('stage.verify')}.` },
  { t: 'Accept or reject', m: 'partial accept',
    title: 'Here the target keeps the first draft and rejects the second',
    body: () => `It wanted a quote and comma where the drafter guessed a comma. The verify pass already produced the right token. On a full accept the matching side buffer state is committed in ${chip('stage.commit')}.` },
  { t: 'Replay', m: 'exact',
    title: 'Only the kept tokens are replayed into the live state',
    body: () => `The saved projections replay the accepted tokens in ${chip('stage.replay')} on the M1. The state equals what plain decoding would have built, which is why Turbo output hashes the same as plain.` },
];

export function mountRewind(): void {
  const stops = $('#rwStops'), cv = $<HTMLCanvasElement>('#rwCanvas');
  let n = 0;
  stops.innerHTML = STOPS.map((s, i) => `<button role="tab" type="button" aria-selected="${i === 0}" data-i="${i}"><b>${s.t}</b><span>${s.m}</span></button>`).join('');
  const draw = () => {
    const { w, h, c } = fitCanvas(cv);
    c.clearRect(0, 0, w, h);
    const ink = token('--ink'), ink2 = token('--ink-2'), ink3 = token('--ink-3'), off = token('--cell-off'), bad = token('--bad'), ok = token('--ok'), rule = token('--rule-2');
    // Token row.
    const toks = [
      { s: '{"name": "Lena', st: 'done' }, { s: ' Ortiz', st: n === 0 ? 'draft' : n === 1 ? 'check' : 'keep' },
      { s: ',', st: n === 0 ? 'draft' : n === 1 ? 'check' : 'drop' }, { s: '",', st: n >= 2 ? 'fix' : 'none' },
    ];
    c.font = '500 14px "Geist Mono", ui-monospace, monospace'; c.textBaseline = 'middle';
    let x = 0;
    for (const t of toks) {
      if (t.st === 'none') continue;
      const tw = c.measureText(t.s).width + 20;
      c.lineWidth = 2;
      if (t.st === 'done' || t.st === 'keep' || t.st === 'fix') { c.fillStyle = off; rect(c, x, 8, tw, 32, 6); c.fill(); c.strokeStyle = t.st === 'fix' ? ok : ink3; rect(c, x + 1, 9, tw - 2, 30, 6); c.stroke(); }
      else { c.strokeStyle = t.st === 'drop' ? bad : ink2; c.setLineDash([4, 3]); rect(c, x + 1, 9, tw - 2, 30, 6); c.stroke(); c.setLineDash([]); }
      c.fillStyle = t.st === 'drop' ? bad : t.st === 'draft' || t.st === 'check' ? ink2 : ink;
      c.fillText(t.s, x + 10, 24);
      if (t.st === 'drop') { c.strokeStyle = bad; c.beginPath(); c.moveTo(x + 6, 24); c.lineTo(x + tw - 6, 24); c.stroke(); }
      x += tw + 8;
    }
    // Three state blocks drawn from cells.
    const blocks = [
      { k: 'live DeltaNet state', note: n === 1 ? 'read only during verify' : n === 3 ? 'equals plain decoding' : 'committed tokens only', lit: n === 3 ? 1 : 0.7, edge: n === 3 ? ok : rule },
      { k: `side buffer, ${factText('stage.side')}`, note: 'S+1, S+2 candidates', lit: n >= 1 ? (n === 3 ? 0.15 : 0.6) : 0, edge: n === 1 || n === 2 ? ink3 : rule },
      { k: `projection buffer, ${factText('stage.proj')}`, note: 'q, k, v, gates per column', lit: n >= 1 ? 0.5 : 0, edge: n === 3 ? ink3 : rule },
    ];
    const gap = 16, bw = (w - gap * 2) / 3, top = 64, cols = 16, rows = 5;
    blocks.forEach((b, i) => {
      const bx = i * (bw + gap);
      c.strokeStyle = b.edge; c.lineWidth = 2; rect(c, bx + 1, top + 1, bw - 2, h - top - 2, 10); c.stroke();
      c.fillStyle = ink3; c.font = '500 12px "Geist Mono", ui-monospace, monospace'; c.textBaseline = 'alphabetic';
      c.fillText(b.k, bx + 12, top + 22);
      const pitch = Math.min(14, (bw - 24) / cols), cell = pitch * 0.8;
      for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) {
        const on = ((q * 7 + r * 13 + i * 5) % 10) / 10 < b.lit;
        c.fillStyle = on ? (i === 0 ? ink : ink2) : off;
        rect(c, bx + 12 + q * pitch, top + 36 + r * pitch, cell, cell, 2); c.fill();
      }
      c.fillStyle = ink2; c.font = '400 13px "Geist", ui-sans-serif, system-ui, sans-serif';
      c.fillText(b.note, bx + 12, h - 14);
    });
  };
  const set = (i: number) => {
    n = (i + 4) % 4;
    stops.querySelectorAll('button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.i === String(n))));
    $('#rwTitle').textContent = STOPS[n]!.title;
    $('#rwBody').innerHTML = STOPS[n]!.body();
    draw();
  };
  stops.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => set(Number(b.dataset.i))));
  $('#rewindFig').addEventListener('keydown', (e) => {
    const k = (e as KeyboardEvent).key;
    if (k === 'ArrowRight') { set(n + 1); (stops.querySelector(`[data-i="${n}"]`) as HTMLElement).focus(); }
    if (k === 'ArrowLeft') { set(n - 1); (stops.querySelector(`[data-i="${n}"]`) as HTMLElement).focus(); }
  });
  redrawOn(cv, draw);
  set(0);
}

// -------------------------------------------------------------------------------- drift
export function mountDrift(): void {
  const view = $('#driftView'), tabs = $('#driftTabs');
  const render = (m: 'qwen' | 'gemma') => {
    const d = DRIFT[m];
    const rows = d.dots.map((b) => `<div class="drow"><span class="dl">${b.label}<small>${b.detail}</small></span>`
      + `<div class="dtrack"><i class="${b.tone === 'cliff' ? 'cliff' : ''}" style="left:${(b.cos * 100).toFixed(2)}%"></i>`
      // A dot near the right end hangs its label to the left, so the text never runs past the axis.
      + `<span class="dv${b.cos > 0.7 ? ' r' : ''}" style="${b.cos > 0.7 ? `right:${Math.max(0, 100 - b.cos * 100).toFixed(2)}%` : `left:${Math.max(8, b.cos * 100).toFixed(2)}%`}">cos ${b.cos.toFixed(4)}, argmax ${b.argmax.toFixed(2)}%</span></div></div>`).join('');
    const side = m === 'gemma'
      ? `<p class="dtitle">Retrained on the shipped features</p><p class="dsub">tau at K=4, offline replay on 8 held-out domains</p>
        <p class="dbig">${RECOVERY.before.tau.toFixed(3)} to ${RECOVERY.after.tau.toFixed(3)}</p>
        <p class="dnote">tau went up in ${RECOVERY.domainsUp} domains, and live on the M1 it stayed exact on ${RECOVERY.liveExact} runs. It isn't faster on Gemma in wall clock yet, because its WebGPU verify pass costs about two plain decode steps.</p>`
      : `<p class="dtitle">Retrained on the 4-bit features</p><p class="dsub">clean base weights, Apple M1, mean of 4 prompts</p>
        <div class="dkv"><span>plain decoding</span><b>${chip('m1.plain.mean')}</b><span>Turbo with the EAGL1 drafter</span><b>${chip('m1.turbo.mean')}</b><span>ratio</span><b>${chip('m1.speedup')}</b></div>
        <p class="dnote">The drafter was trained on the 4-bit engine's own hidden states, because those are what it sees in the browser.</p>`;
    view.innerHTML = `<div class="panel dcard"><p class="dtitle">${d.name}, mean cosine against fp32</p><p class="dsub">${d.arch}. ${d.positions}.</p>
      ${rows}<div class="daxis"><span></span><div><span>0</span><span>0.25</span><span>0.5</span><span>0.75</span><span>1.0</span></div></div>
      <p class="dnote">${d.note} <a href="${repoPath(d.source.replace(/\/[^/]+$/, ''))}" target="_blank" rel="noopener">Receipt</a></p></div>
      <div class="panel dcard">${side}</div>`;
  };
  tabs.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => {
    tabs.querySelectorAll('button').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
    render(b.dataset.m as 'qwen' | 'gemma');
  }));
  render('qwen');
}
