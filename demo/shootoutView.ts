// SPDX-License-Identifier: Apache-2.0
// The Wave 0 same-session shootout: four token tapes on one time axis (YouxAI plain, YouxAI Turbo, Transformers.js,
// WebLLM), one compact table with multiples, a per-prompt disclosure and the notes that keep it honest. Tapes are paced
// from each engine's measured TTFT and decode rate; the receipt keeps no per-token times.
import { ENGINES, SHOOTOUT_META as M, SHOOTOUT_PROMPTS } from './shootout';
import { drawTape, pacedTimes } from './tape';
import { fitCanvas, redrawOn, token } from './matrix';
import { num } from './facts';

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const runtime = (e: { jsBytes: number; wasmBytes: number; otherRuntimeBytes: number }) => e.jsBytes + e.wasmBytes + e.otherRuntimeBytes;
const size = (b: number) => (b >= 1e9 ? `${num(b / 1e9, 2)} GB` : b >= 1e6 ? `${num(b / 1e6, 1)} MB` : `${Math.floor(b / 1e3)} KB`);
const SHORT: Record<string, string> = { json: 'JSON', math: 'Math', code: 'Code', prose: 'Prose' };
type PromptId = 'json' | 'math' | 'code' | 'prose';

const LANES = [
  { key: 'base', name: 'YouxAI WebGPU', sub: 'plain decoding', ink: '--ink' },
  { key: 'turbo', name: 'YouxAI WebGPU Turbo', sub: 'with the EAGL1 drafter', ink: '--ink' },
  { key: 'tjs', name: `Transformers.js ${ENGINES.tjs.version}`, sub: 'no drafter here', ink: '--ink-2' },
  { key: 'webllm', name: `WebLLM ${ENGINES.webllm.version}`, sub: 'no drafter here', ink: '--ink-3' },
] as const;

export function mountShootout(): void {
  $('#shootLede').textContent = `Qwen3.5-2B on three browser engines, each with its own 4-bit build. The same four prompts, greedy decoding, ${M.rounds} alternated rounds per engine, all in one session on one ${M.hw} in ${M.chrome.replace('Google ', '').replace(/\.\d+\.\d+\.\d+$/, '')}, ${M.date}.`;
  mountTapeRace();
  mountTable();
  mountNotes();
}

function mountTapeRace(): void {
  const lanesEl = $('#rfLanes'), chips = $('#rfPrompts'), call = $('#rfCall');
  let pid: PromptId = 'math', t = 0, raf = 0, t0 = 0, played = false;
  lanesEl.innerHTML = LANES.map((l) => `<div class="rf-lane" data-k="${l.key}"><span class="n">${l.name}<small>${l.sub}</small></span><canvas aria-hidden="true"></canvas><span class="v"><b></b><small></small></span></div>`).join('');
  chips.innerHTML = SHOOTOUT_PROMPTS.map((p) => `<button class="chip" type="button" role="radio" data-p="${p.id}" aria-checked="${p.id === pid}">${SHORT[p.id]}</button>`).join('');
  const lanes = () => LANES.map((l) => {
    const pp = ENGINES[l.key].perPrompt[pid];
    const times = pacedTimes(pp.ttftMs, pp.tokS, pp.tokens);
    return { ...l, pp, times, end: times[times.length - 1]! };
  });
  const draw = () => {
    const ls = lanes(), tMax = Math.max(...ls.map((l) => l.end));
    for (const l of ls) {
      const row = $(`.rf-lane[data-k="${l.key}"]`, lanesEl), cv = $<HTMLCanvasElement>('canvas', row);
      const { w, h, c } = fitCanvas(cv);
      c.clearRect(0, 0, w, h);
      drawTape(c, l.times.filter((x) => x <= t), 0, 0, { width: w, height: h, tMax, ink: token(l.ink), lane: token('--well'), playhead: t < tMax ? t : undefined, head: token('--ink-3') });
      const n = l.times.filter((x) => x <= t).length;
      $('b', row).textContent = `${num(l.pp.tokS)} tok/s`;
      $('small', row).textContent = n >= l.pp.tokens ? `${l.pp.tokens} tokens in ${num(l.end / 1000, 2)} s` : `${n} of ${l.pp.tokens} tokens`;
    }
    const base = ls[0]!;
    if (t >= base.end) {
      const pct = (l: (typeof ls)[number]) => Math.round((l.times.filter((x) => x <= base.end).length / l.pp.tokens) * 100);
      call.innerHTML = `<b>YouxAI done in ${num(base.end / 1000, 2)} s.</b> Transformers.js is at ${pct(ls[2]!)}%, WebLLM at ${pct(ls[3]!)}%.`;
    } else call.textContent = '';
  };
  const play = () => {
    cancelAnimationFrame(raf);
    const tMax = Math.max(...lanes().map((l) => l.end));
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { t = tMax; draw(); return; }
    t0 = performance.now(); t = 0;
    const step = () => { t = performance.now() - t0; draw(); if (t < tMax) raf = requestAnimationFrame(step); else { t = tMax; draw(); } };
    raf = requestAnimationFrame(step);
  };
  chips.querySelectorAll<HTMLButtonElement>('.chip').forEach((b) => b.addEventListener('click', () => {
    pid = b.dataset.p as PromptId;
    chips.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-checked', String(c === b)));
    play();
  }));
  $('#rfReplay').addEventListener('click', play);
  // Rest frame is the finished race; it replays once when the figure scrolls into view.
  t = Math.max(...lanes().map((l) => l.end));
  redrawOn(lanesEl, draw);
  const io = new IntersectionObserver(([e]) => { if (e?.isIntersecting && !played) { played = true; play(); io.disconnect(); } }, { threshold: 0.4 });
  io.observe($('#raceFig'));
}

function mountTable(): void {
  const T = ENGINES.turbo, B = ENGINES.base, J = ENGINES.tjs, W = ENGINES.webllm;
  const rows = [
    { name: 'YouxAI WebGPU Turbo', sub: 'EAGL1 drafter, K=2', e: T, muted: false },
    { name: 'YouxAI WebGPU', sub: 'plain decoding', e: B, muted: false },
    { name: `Transformers.js ${J.version}`, sub: 'ONNX q4f16', e: J, muted: true },
    { name: `WebLLM ${W.version}`, sub: 'MLC q4f16_1', e: W, muted: true },
  ];
  const maxTok = Math.max(...rows.map((r) => r.e.meanTokS));
  // Lower is better for the last four columns, so each value carries its multiple of YouxAI's.
  const mult = (v: number, ref: number, word: string) => (Math.abs(v / ref - 1) < 0.005 ? '' : `<small>${num(v / ref, v / ref >= 10 ? 0 : 2)}x ${word}</small>`);
  $('#shootTable').classList.add('stack');
  $('#shootTable').innerHTML = '<thead><tr><th>Engine</th><th class="n">Decode, tok/s</th><th class="n">First token</th><th class="n">Peak RAM</th><th class="n">Runtime</th><th class="n">Weights</th></tr></thead><tbody>'
    + rows.map((r) => `<tr class="${r.muted ? 'muted' : ''}"><th scope="row">${r.name}<small>${r.sub}</small></th>`
      + `<td class="n" data-l="decode, tok/s"><b>${num(r.e.meanTokS)}</b><span class="bar"><i style="width:${((r.e.meanTokS / maxTok) * 100).toFixed(1)}%"></i></span></td>`
      + `<td class="n" data-l="first token"><b>${Math.round(r.e.meanTtftMs)} ms</b>${mult(r.e.meanTtftMs, T.meanTtftMs, 'YouxAI')}</td>`
      + `<td class="n" data-l="peak RAM"><b>${num(r.e.ramPeakMB / 1000, 2)} GB</b>${mult(r.e.ramPeakMB, T.ramPeakMB, 'more')}</td>`
      + `<td class="n" data-l="runtime"><b>${size(runtime(r.e))}</b>${mult(runtime(r.e), runtime(T), 'larger')}</td>`
      + `<td class="n" data-l="weights"><b>${size(r.e.weightBytes)}</b>${mult(r.e.weightBytes, T.weightBytes, 'YouxAI')}</td></tr>`).join('')
    + '</tbody>';
  const ids = SHOOTOUT_PROMPTS.map((p) => p.id);
  $('#ppTable').innerHTML = `<thead><tr><th>Engine</th>${ids.map((id) => `<th class="n">${SHORT[id]}</th>`).join('')}</tr></thead><tbody>`
    + rows.map((r) => `<tr><th scope="row">${r.name}</th>${ids.map((id) => `<td class="n">${num(r.e.perPrompt[id].tokS)}<small>${r.e.perPrompt[id].tokens} tokens</small></td>`).join('')}</tr>`).join('')
    + '</tbody>';
}

function mountNotes(): void {
  const Qy = M.quality.youxai, Qt = M.quality.tjs, Qw = M.quality.webllm;
  const qLine = (name: string, q: { json: string; jsonPass: boolean; code: string }) => `${name} JSON ${q.json}${q.jsonPass ? '' : ' (wrong shape)'}, code ${q.code}`;
  $('#shootNotes').innerHTML = `
    <h3 class="leaves-title">What this comparison leaves out</h3>
    <div><h3>How it was run</h3><p>The same four prompts this page uses, rendered to the same chat template string for every engine and checked byte for byte.
      Greedy decode everywhere. All three engines ran in one session: ${M.rounds} rounds each, a fresh Chrome profile per round, alternating order, on ${M.hw} on battery power with ${M.chrome.replace('Google ', '')} on ${M.os.replace(/ \(.*\)/, '')}.
      Weights were served from the same machine, so no number includes network time. YouxAI Turbo matched YouxAI plain greedy on ${M.exactMatches} of ${M.exactPairs} runs by SHA-256 of the token ids.</p></div>
    <div><h3>Plain vs plain, and Turbo vs plain</h3><p>The fair engine comparison is plain decode against plain decode: YouxAI base is ${num(M.speedupBaseVsTjs, 2)}x Transformers.js and ${num(M.speedupBaseVsWebllm, 2)}x WebLLM.
      Turbo adds the EAGL1 drafter, which the other two engines don't have here, for ${num(M.speedupTurboVsBase, 2)}x over YouxAI base and ${num(M.speedupTurboVsTjs, 2)}x over Transformers.js. Turbo output is token for token the same as plain greedy.</p></div>
    <div><h3>Vocabulary</h3><p>YouxAI WebGPU runs the zero-LoRA <code>v140k-broad</code> export: it keeps ${M.vocabKept.toLocaleString('en-US')} of Qwen3.5's ${M.vocabFull.toLocaleString('en-US')} tokens (English, code and Latin script).
      Transformers.js and WebLLM use the full vocabulary. A smaller vocabulary makes the output layer cheaper, so the trim accounts for some of the gap. This run didn't measure how much.</p></div>
    <div><h3>Output quality</h3><p>Each engine runs its own 4-bit build, so their greedy outputs differ. ${qLine('YouxAI', Qy)}; ${qLine('Transformers.js', Qt)}; ${qLine('WebLLM', Qw)}.
      JSON counts the four people extracted exactly. Code runs the refactored function on 7 inputs against the original, after stripping TypeScript with esbuild.</p></div>
    <p class="src">Load is the median time to ready from a local server. Weights are the bytes each engine fetched. Memory is the Chrome process footprint, not GPU memory.
      <a href="./receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json" target="_blank" rel="noopener">Raw receipt JSON</a></p>`;
}
