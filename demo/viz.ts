// SPDX-License-Identifier: Apache-2.0
// Rewind stepper, quant-drift explorer, and the benchmark chart and sortable table.
import { RECEIPTS } from './receipts';
import { STAGE, DRIFT, RECOVERY } from './facts';
import { repoPath } from './config';

const Q = RECEIPTS.qwen;
const $ = <T extends Element = HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const fmt = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '-');

// ------------------------------------------------------------------------------- rewind
const STEPS = [
  { t: 'Draft', m: `K=2 · ${fmt(STAGE.draftMs, 1)} ms`,
    title: `Draft two tokens in ${fmt(STAGE.draftMs, 3)} ms`,
    body: 'The 25.9 MiB EAGL1 drafter proposes two tokens from the target model’s own hidden state. One call takes 0.885 ms on the M1.' },
  { t: 'Verify', m: `${STAGE.sideBufferMB} MB side buffer`,
    title: `Verify all three columns in one ${fmt(STAGE.verifyMs, 1)} ms pass`,
    body: `The live DeltaNet state is never written during verify. Candidate states go to an ${STAGE.sideBufferMB} MB side buffer, and each column’s projections go to a ${STAGE.projBufferMB} MB buffer.` },
  { t: 'Reject?', m: 'partial accept',
    title: 'In this example the target keeps the first draft and rejects the second',
    body: `It wanted “",” where the drafter guessed “,”. The verify pass already produced the right token. On a full accept the matching side-buffer state is committed in ${STAGE.commitMs} ms and that’s it.` },
  { t: 'Replay', m: `${STAGE.projBufferMB} MB · ${STAGE.replayMs} ms`,
    title: 'Replay the accepted tokens. The state matches exactly.',
    body: `Only the accepted tokens are replayed into the live state from the saved projections, ${STAGE.replayMs} to ${STAGE.replayMsHigh} ms on the M1. The result equals what plain decode would have built, which is why 720 of 720 live runs matched token for token.` },
];

export function mountRewind(): void {
  const host = $('#stepper'), list = $('.steps', host);
  list.innerHTML = STEPS.map((s, i) => `<li><button role="tab" type="button" aria-selected="${i === 0}" data-i="${i + 1}">`
    + `<span class="sn">0${i + 1}</span><span class="st">${s.t}</span><span class="sm">${s.m}</span></button></li>`).join('');
  const note = $('[data-live-note]', host);
  const set = (n: number) => {
    host.dataset.step = String(n);
    list.querySelectorAll('button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.i === String(n))));
    const s = STEPS[n - 1]!;
    $('#stepTitle').textContent = s.title; $('#stepBody').textContent = s.body;
    note.textContent = n === 4 ? 'exact match with plain decode' : n === 2 ? 'read only during verify' : 'committed tokens only';
  };
  let timer = 0;
  list.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => { clearInterval(timer); set(Number(b.dataset.i)); }));
  $('#stepPlay').addEventListener('click', () => {
    clearInterval(timer); let n = 1; set(n);
    timer = window.setInterval(() => { n++; if (n > 4) { clearInterval(timer); return; } set(n); }, 2200);
  });
  set(1);
}

// -------------------------------------------------------------------------------- drift
export function mountDrift(): void {
  const view = $('#driftView'), tabs = $('#driftTabs');
  const render = (m: 'qwen' | 'gemma') => {
    const d = DRIFT[m];
    const bars = d.bars.map((b) => `<div class="dbar"><span class="dl">${b.label}<small>${b.detail}</small></span>`
      + `<div class="dtrack"><div class="dfill ${b.tone}" data-w="${b.cos}"><b>${b.cos.toFixed(4)}</b></div></div>`
      + `<span class="dmeta">argmax agreement ${b.argmax.toFixed(2)}%</span></div>`).join('');
    const side = m === 'gemma'
      ? `<p class="dtitle">Retrain on the shipped features</p><p class="dsub">tau at K=4, offline replay on 8 held-out domains</p>
        <p class="big-delta">${RECOVERY.before.tau.toFixed(3)} → ${RECOVERY.after.tau.toFixed(3)}</p>
        ${[RECOVERY.before, RECOVERY.after].map((r, i) => `<div class="rec-row ${i ? 'after' : ''}"><div class="rl"><span>${r.label}, alpha1 ${r.alpha1.toFixed(4)}</span><b>${r.tau.toFixed(3)}</b></div>`
          + `<div class="rtrack2"><div class="rfill2" data-w="${r.tau / 2.4}"></div></div></div>`).join('')}
        <p class="dnote">tau went up in ${RECOVERY.domainsUp} domains. Live on the M1 it stayed exact: ${RECOVERY.liveExact} runs matched plain greedy by SHA-256.</p>
        <p class="caveat">It didn’t get faster on Gemma yet. Its WebGPU verify pass costs about 2.06 plain decode steps at 2 columns, so no drafter can win there. Qwen’s fused verify kernel sits near 1.25, which is why the same idea pays off on that engine.</p>`
      : `<p class="dtitle">Retrain on the 4-bit features</p><p class="dsub">EAGL1 v8k drafter, live on the Apple M1, mean of 6 prompts</p>
        <p class="big-delta">${fmt(Q.meanDraft / Q.meanPlain, 2)}x</p>
        ${[{ label: 'Plain greedy decode', v: Q.meanPlain, c: '' }, { label: 'Drafter, GPU-resident rounds', v: Q.meanDraft, c: 'after' }].map((r) => `<div class="rec-row ${r.c}"><div class="rl"><span>${r.label}</span><b>${fmt(r.v, 2)} tok/s</b></div>`
          + `<div class="rtrack2"><div class="rfill2" data-w="${r.v / 110}"></div></div></div>`).join('')}
        <p class="dnote">The drafter was trained on the 4-bit engine’s own hidden states, because those are what it sees in the browser.</p>`;
    view.innerHTML = `<div class="dcard"><p class="dtitle">${d.name} · mean cosine vs fp32</p><p class="dsub">${d.arch}. ${d.positions}.</p>
      ${bars}<div class="daxis"><span></span><div><span>0</span><span>0.25</span><span>0.5</span><span>0.75</span><span>1.0</span></div></div>
      <p class="dnote">${d.note} <a href="${repoPath(d.source.replace(/\/[^/]+$/, ''))}" rel="noopener">Receipt</a></p></div>
      <div class="dcard">${side}</div>`;
    requestAnimationFrame(() => requestAnimationFrame(() => {
      view.querySelectorAll<HTMLElement>('[data-w]').forEach((el) => { el.style.width = `${Math.min(1, Number(el.dataset.w)) * 100}%`; });
    }));
  };
  tabs.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => {
    tabs.querySelectorAll('button').forEach((x) => x.setAttribute('aria-selected', String(x === b)));
    render(b.dataset.m as 'qwen' | 'gemma');
  }));
  render('qwen');
}

// -------------------------------------------------------------------------------- bench
// One row of the chart and table. Receipt rows come from the M1 run; a live run on the visitor's GPU
// adds one more, marked `you`, with NaN for the columns that run did not measure.
export type BenchRow = {
  id: string; label: string; sub?: string; tokens: number; plainTokS: number; hostTokS: number; draftTokS: number;
  plainMsPerTok: number; draftMsPerTok: number; tau: number; speedup: number; you?: boolean;
};
type Col = { k: string; label: string; get: (r: BenchRow) => number | string; cell: (r: BenchRow) => string; cls?: string };
const COLS: Col[] = [
  { k: 'label', label: 'Prompt', get: (r) => r.label, cell: (r) => (r.you ? `<span class="you-tag">Your GPU</span>${r.label}` : r.label) },
  { k: 'tokens', label: 'Tokens', get: (r) => r.tokens, cell: (r) => String(r.tokens) },
  { k: 'plain', label: 'Plain d0', get: (r) => r.plainTokS, cell: (r) => fmt(r.plainTokS, 2) },
  { k: 'host', label: 'Host loop', get: (r) => r.hostTokS, cell: (r) => fmt(r.hostTokS, 2) },
  { k: 'gpu', label: 'GPU-resident', get: (r) => r.draftTokS, cell: (r) => fmt(r.draftTokS, 2), cls: 'hot' },
  { k: 'speedup', label: 'Speedup', get: (r) => r.speedup, cell: (r) => (Number.isFinite(r.speedup) ? `${r.speedup.toFixed(2)}x` : '-') },
  { k: 'tau', label: 'tau', get: (r) => r.tau, cell: (r) => (Number.isFinite(r.tau) ? r.tau.toFixed(3) : '-') },
];
const num = (v: number) => (Number.isFinite(v) ? v : -Infinity);
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

export type Bench = { setYou: (r: BenchRow | null) => void };

export function mountBench(): Bench {
  const mean = Q.meanDraft / Q.meanPlain;
  $('#benchNote').textContent = `${Q.machine}. Drafter ${Q.drafter}, K=${Q.K}, GPU-resident rounds (B=${Q.gpuResident}, ${Q.gpuResidentDepth} batches in flight). `
    + `The host-driven loop ran in the same session. ${Q.exactRuns}/${Q.totalRuns} runs in this session matched plain greedy decode, ${Q.cumulativeExactRuns}/${Q.cumulativeRuns} across every recorded M1 run.`;
  const json = Q.rows.find((r) => r.id === 'json_autofill')!, math = Q.rows.find((r) => r.id === 'cold_math')!;
  $('#tiles').innerHTML = [
    { k: 'JSON fill', v: fmt(json.draftTokS, 2), u: 'tok/s', s: `${json.speedup.toFixed(2)}x plain (${fmt(json.plainTokS, 2)})`, c: 'hot' },
    { k: 'Math', v: fmt(math.draftTokS, 2), u: 'tok/s', s: `${math.speedup.toFixed(2)}x plain (${fmt(math.plainTokS, 2)})`, c: 'hot' },
    { k: 'Mean, 6 prompts', v: fmt(Q.meanDraft, 2), u: 'tok/s', s: `${fmt(mean, 2)}x plain, host loop ${fmt(Q.meanHost, 2)}`, c: '' },
    { k: 'Exact live runs', v: `${Q.cumulativeExactRuns}/${Q.cumulativeRuns}`, u: '', s: 'matched plain decode by SHA-256', c: 'good' },
  ].map((t) => `<div class="tile ${t.c}"><div class="tile-k">${t.k}</div><div class="tile-v">${t.v}${t.u ? `<small>${t.u}</small>` : ''}</div><div class="tile-s">${t.s}</div></div>`).join('');

  const base: BenchRow[] = Q.rows.map((r) => ({ ...r }));
  let you: BenchRow | null = null;
  const rows = () => (you ? [you, ...base] : base);

  // Grouped horizontal bars on one shared tok/s axis. The axis grows when a fast GPU joins.
  const chart = $('#chart');
  const tip = $('#tip'), fig = $('.chart-fig');
  const drawChart = () => {
    const all = rows();
    const top = Math.max(...all.flatMap((r) => [r.plainTokS, r.hostTokS, r.draftTokS].filter(Number.isFinite)));
    const step = top > 240 ? 50 : top > 120 ? 40 : 20;
    const max = Math.max(120, Math.ceil(top / step) * step);
    const ticks = Array.from({ length: max / step + 1 }, (_, i) => i * step);
    const bar = (cls: string, v: number, d: number) => (Number.isFinite(v) ? `<div class="cbar ${cls}" style="width:${(v / max) * 100}%"><b>${fmt(v, d)}</b></div>` : '');
    chart.innerHTML = `<div class="axis">${ticks.map((t) => `<span style="left:${(t / max) * 100}%">${t}</span>`).join('')}</div>`
      + all.map((r, i) => `<div class="crow${r.you ? ' you' : ''}" data-i="${i}" tabindex="0" aria-label="${esc(r.label)}: plain ${fmt(r.plainTokS, 2)}, host loop ${fmt(r.hostTokS, 2)}, GPU-resident ${fmt(r.draftTokS, 2)} tokens per second">
        <div class="clabel">${r.you ? `<span class="you-tag">Your GPU</span>` : ''}${esc(r.label)}<small>${Number.isFinite(r.speedup) ? `${r.speedup.toFixed(2)}x` : ''}${r.sub ? ` · ${esc(r.sub)}` : ''}</small></div>
        <div class="ctrack">${ticks.map((t) => `<i class="grid" style="left:${(t / max) * 100}%"></i>`).join('')}
          ${bar('a', r.plainTokS, 1)}${bar('h', r.hostTokS, 1)}${bar('b', r.draftTokS, 2)}
        </div></div>`).join('');
    const show = (el: HTMLElement) => {
      const r = all[Number(el.dataset.i)]!;
      tip.innerHTML = `<strong>${r.you ? 'Your GPU · ' : ''}${esc(r.label)} · ${r.tokens} tokens</strong>`
        + `<div class="tr"><span><i class="swatch a"></i>Plain d0</span><span>${fmt(r.plainTokS, 2)} tok/s · ${fmt(r.plainMsPerTok, 2)} ms</span></div>`
        + (Number.isFinite(r.hostTokS) ? `<div class="tr"><span><i class="swatch h"></i>Host loop</span><span>${fmt(r.hostTokS, 2)} tok/s</span></div>` : '')
        + (Number.isFinite(r.draftTokS) ? `<div class="tr hl"><span><i class="swatch b"></i>GPU-resident</span><span>${fmt(r.draftTokS, 2)} tok/s · ${fmt(r.draftMsPerTok, 2)} ms</span></div>` : '')
        + `<div class="tr"><span>tau, speedup</span><span>${fmt(r.tau, 3)} · ${fmt(r.speedup, 2)}x</span></div>`;
      tip.hidden = false;
      const box = el.getBoundingClientRect(), f = fig.getBoundingClientRect();
      const left = Math.max(0, Math.min(f.width - tip.offsetWidth, box.left - f.left + 90));
      tip.style.left = `${left}px`; tip.style.top = `${box.bottom - f.top + 6}px`;
    };
    chart.querySelectorAll<HTMLElement>('.crow').forEach((el) => {
      el.addEventListener('mouseenter', () => show(el)); el.addEventListener('focus', () => show(el));
      el.addEventListener('mouseleave', () => { tip.hidden = true; }); el.addEventListener('blur', () => { tip.hidden = true; });
    });
  };

  // Sortable table. Click a header to sort, again to flip the order. Your GPU stays pinned on top.
  const table = $('#table');
  let sortK = 'gpu', dir = -1;
  const drawTable = () => {
    const col = COLS.find((c) => c.k === sortK)!;
    const sorted = [...base].sort((a, b) => {
      const x = col.get(a), y = col.get(b);
      return (typeof x === 'string' ? x.localeCompare(String(y)) : num(x) - num(y as number)) * dir;
    });
    const body = you ? [you, ...sorted] : sorted;
    table.innerHTML = `<thead><tr>${COLS.map((c) => `<th scope="col"${c.k === sortK ? ` aria-sort="${dir > 0 ? 'ascending' : 'descending'}"` : ''}>`
      + `<button type="button" data-k="${c.k}">${c.label}<span class="arr">${c.k === sortK ? (dir > 0 ? '▲' : '▼') : '▼'}</span></button></th>`).join('')}</tr></thead>`
      + `<tbody>${body.map((r) => `<tr${r.you ? ' class="you"' : ''}>${COLS.map((c, i) => `<td class="${i ? 'n' : ''} ${c.cls ?? ''}">${c.cell(r)}</td>`).join('')}</tr>`).join('')}</tbody>`
      + `<tfoot><tr><td>M1 mean</td><td></td><td class="n">${fmt(Q.meanPlain, 2)}</td><td class="n">${fmt(Q.meanHost, 2)}</td><td class="n hot">${fmt(Q.meanDraft, 2)}</td><td class="n">${fmt(mean, 2)}x</td><td></td></tr></tfoot>`;
    table.querySelectorAll<HTMLButtonElement>('th button').forEach((b) => b.addEventListener('click', () => {
      if (b.dataset.k === sortK) dir = -dir; else { sortK = b.dataset.k!; dir = sortK === 'label' ? 1 : -1; }
      drawTable();
      table.querySelector<HTMLButtonElement>(`th button[data-k="${sortK}"]`)?.focus();
    }));
  };
  drawChart(); drawTable();
  return { setYou: (r) => { you = r ? { ...r, you: true } : null; drawChart(); drawTable(); } };
}
