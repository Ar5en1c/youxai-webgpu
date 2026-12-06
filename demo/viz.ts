// SPDX-License-Identifier: Apache-2.0
// Rewind stepper and quant-drift explorer.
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
