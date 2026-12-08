// SPDX-License-Identifier: Apache-2.0
// The Wave 0 same-session shootout, read top down: one bar chart of decode speed with YouxAI in vermilion, four small
// cards for first token, peak RAM, runtime size and weights (lower is better, and the weights card shows a rival
// ahead), then four token tapes on one time axis. The full table and the per-prompt numbers sit in one disclosure,
// and the notes that keep it honest fold to a title and one line each. Tapes are paced from each engine's measured
// TTFT and decode rate; the receipt keeps no per-token times.
import { ENGINES, SHOOTOUT_META as M, SHOOTOUT_PROMPTS } from './shootout';
import { drawTape, pacedTimes } from './tape';
import { fitCanvas, redrawOn, token } from './matrix';
import { num } from './facts';
import { MODEL_CONFIG } from './model';

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const runtime = (e: { jsBytes: number; wasmBytes: number; otherRuntimeBytes: number }) => e.jsBytes + e.wasmBytes + e.otherRuntimeBytes;
const size = (b: number) => (b >= 1e9 ? `${num(b / 1e9, 2)} GB` : b >= 1e6 ? `${num(b / 1e6, 1)} MB` : `${Math.floor(b / 1e3)} KB`);
const SHORT: Record<string, string> = { json: 'JSON', math: 'Math', code: 'Code', prose: 'Prose' };
type PromptId = 'json' | 'math' | 'code' | 'prose';

const LANES = [
  { key: 'turbo', name: 'YouxAI WebGPU Turbo', sub: 'with the EAGL1 drafter', ink: '--signal' },
  { key: 'base', name: 'YouxAI WebGPU', sub: 'plain decoding', ink: '--ink' },
  { key: 'tjs', name: `Transformers.js ${ENGINES.tjs.version}`, sub: 'no drafter here', ink: '--ink-2' },
  { key: 'webllm', name: `WebLLM ${ENGINES.webllm.version}`, sub: 'no drafter here', ink: '--ink-3' },
] as const;

export function mountShootout(): void {
  $('#shootLede').textContent = `Qwen3.5-2B on three browser engines, each with its own 4-bit build. The same four prompts, greedy decoding, ${M.rounds} alternated rounds per engine, all in one session on one ${M.hw} in ${M.chrome.replace('Google ', '').replace(/\.\d+\.\d+\.\d+$/, '')}, ${M.date}.`;
  mountBars();
  mountTapeRace();
  mountTable();
  mountNotes();
}

const esc = (t: string) => t.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
const pct = (v: number, max: number) => `${Math.max(1.2, (v / max) * 100).toFixed(1)}%`;

/** The glance layer: decode speed as four bars, then four lower-is-better cards with YouxAI against each rival. */
function mountBars(): void {
  const T = ENGINES.turbo, B = ENGINES.base, J = ENGINES.tjs, W = ENGINES.webllm;
  const speed = [
    { name: 'YouxAI WebGPU Turbo', sub: `EAGL1 drafter, K=${MODEL_CONFIG.K}`, v: T.meanTokS, cls: 'us win' },
    { name: 'YouxAI WebGPU', sub: 'plain decoding', v: B.meanTokS, cls: 'us plain' },
    { name: `Transformers.js ${J.version}`, sub: 'ONNX q4f16, plain decoding', v: J.meanTokS, cls: '' },
    { name: `WebLLM ${W.version}`, sub: 'MLC q4f16_1, plain decoding', v: W.meanTokS, cls: '' },
  ];
  const top = Math.max(...speed.map((r) => r.v));
  $('#sxSpeed').innerHTML = `
    <div class="sx-head">
      <div><p class="sx-k">Decode speed, mean of four prompts</p>
        <p class="sx-claim"><b>${num(M.speedupTurboVsTjs, 2)}x</b> Transformers.js and <b>${num(M.speedupTurboVsWebllm, 2)}x</b> WebLLM, with Turbo on</p></div>
      <p class="sx-unit">tok/s, higher is better</p>
    </div>
    <div class="sx-bars" role="list">${speed.map((r) => `
      <div class="sx-row ${r.cls}" role="listitem" title="${esc(r.name)}: ${num(r.v)} tok/s, ${M.hw}, ${M.date}">
        <span class="sx-n">${esc(r.name)}<small>${esc(r.sub)}</small></span>
        <span class="sx-track"><i style="width:${pct(r.v, top)}"></i></span>
        <span class="sx-v"><b>${num(r.v)}</b>${r.v === top ? '<small>fastest</small>' : ''}</span>
      </div>`).join('')}
    </div>
    <figcaption class="sx-cap">Plain against plain, YouxAI is ${num(M.speedupBaseVsTjs, 2)}x Transformers.js and ${num(M.speedupBaseVsWebllm, 2)}x WebLLM. Turbo adds the EAGL1 drafter, which the other two engines don't have here.</figcaption>`;

  type Eng = { meanTtftMs: number; ramPeakMB: number; weightBytes: number; jsBytes: number; wasmBytes: number; otherRuntimeBytes: number };
  const cards: { k: string; note: string; get: (e: Eng) => number; fmt: (v: number) => string; best: string }[] = [
    { k: 'First token', note: 'time to the first token', get: (e) => e.meanTtftMs, fmt: (v) => `${Math.round(v)} ms`, best: 'fastest' },
    { k: 'Peak RAM', note: 'Chrome process footprint', get: (e) => e.ramPeakMB * 1e6, fmt: (v) => size(v), best: 'lowest' },
    { k: 'Runtime', note: 'JS and WASM the page loads', get: (e) => runtime(e), fmt: (v) => size(v), best: 'smallest' },
    { k: 'Weights', note: 'bytes each engine fetched', get: (e) => e.weightBytes, fmt: (v) => size(v), best: 'smallest' },
  ];
  const engines: { name: string; e: Eng; us: boolean }[] = [{ name: 'YouxAI WebGPU', e: T, us: true }, { name: 'Transformers.js', e: J, us: false }, { name: 'WebLLM', e: W, us: false }];
  $('#sxTrio').innerHTML = cards.map((c) => {
    const vals = engines.map((x) => c.get(x.e)), max = Math.max(...vals), min = Math.min(...vals), ours = vals[0]!;
    return `<figure class="panel sx-card" title="${c.k}: ${c.note}, ${M.hw}, ${M.date}"><figcaption><b>${c.k}</b><span>lower is better</span></figcaption>${engines.map((x, i) => {
      const v = vals[i]!, ratio = v / ours;
      const tag = v === min ? c.best : x.us ? '' : `${num(ratio, ratio >= 10 ? 0 : 2)}x YouxAI`;
      return `<div class="sx-mini${x.us ? ' us' : ''}${v === min ? ' win' : ''}"><p><span>${x.name}</span><b>${c.fmt(v)}</b></p><span class="sx-track"><i style="width:${pct(v, max)}"></i></span><small>${tag}</small></div>`;
    }).join('')}</figure>`;
  }).join('');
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
    const base = ls.find((l) => l.key === 'base')!;
    if (t >= base.end) {
      const at = (l: (typeof ls)[number]) => Math.round((l.times.filter((x) => x <= base.end).length / l.pp.tokens) * 100);
      call.innerHTML = `<b>YouxAI plain decoding is done in ${num(base.end / 1000, 2)} s.</b> By then Transformers.js is at ${at(ls.find((l) => l.key === 'tjs')!)}% and WebLLM at ${at(ls.find((l) => l.key === 'webllm')!)}%.`;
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
    { name: 'YouxAI WebGPU Turbo', sub: `EAGL1 drafter, K=${MODEL_CONFIG.K}`, e: T, muted: false },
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
  const leaf = (title: string, gist: string, body: string) => `<details class="leaf"><summary><b>${title}</b><span>${gist}</span></summary><p>${body}</p></details>`;
  $('#shootNotes').innerHTML = `
    <h3 class="leaves-title">What this comparison leaves out</h3>
    ${leaf('How it was run', `One session, ${M.rounds} alternated rounds per engine, a fresh Chrome profile for each round.`,
    `The same four prompts this page uses, rendered to the same chat template string for every engine and checked byte for byte.
      Greedy decode everywhere. All three engines ran in one session: ${M.rounds} rounds each, a fresh Chrome profile per round, alternating order, on ${M.hw} on battery power with ${M.chrome.replace('Google ', '')} on ${M.os.replace(/ \(.*\)/, '')}.
      Weights were served from the same machine, so no number includes network time. YouxAI Turbo matched YouxAI plain greedy on ${M.exactMatches} of ${M.exactPairs} runs by SHA-256 of the token ids.`)}
    ${leaf('Plain vs plain, and Turbo vs plain', `Plain against plain is the fair engine comparison: ${num(M.speedupBaseVsTjs, 2)}x Transformers.js and ${num(M.speedupBaseVsWebllm, 2)}x WebLLM.`,
    `The fair engine comparison is plain decode against plain decode: YouxAI base is ${num(M.speedupBaseVsTjs, 2)}x Transformers.js and ${num(M.speedupBaseVsWebllm, 2)}x WebLLM.
      Turbo adds the EAGL1 drafter, which the other two engines don't have here, for ${num(M.speedupTurboVsBase, 2)}x over YouxAI base and ${num(M.speedupTurboVsTjs, 2)}x over Transformers.js. Turbo output is token for token the same as plain greedy.`)}
    ${leaf('Vocabulary', `YouxAI keeps ${M.vocabKept.toLocaleString('en-US')} of Qwen3.5's ${M.vocabFull.toLocaleString('en-US')} tokens, and that accounts for some of the gap.`,
    `YouxAI WebGPU runs the zero-LoRA <code>v140k-broad</code> export: it keeps ${M.vocabKept.toLocaleString('en-US')} of Qwen3.5's ${M.vocabFull.toLocaleString('en-US')} tokens (English, code and Latin script).
      Transformers.js and WebLLM use the full vocabulary. A smaller vocabulary makes the output layer cheaper, so the trim accounts for some of the gap. This run didn't measure how much.`)}
    ${leaf('Output quality', `Each engine runs its own 4-bit build, so their greedy outputs differ. ${qLine('YouxAI', Qy)}.`,
    `Each engine runs its own 4-bit build, so their greedy outputs differ. ${qLine('YouxAI', Qy)}; ${qLine('Transformers.js', Qt)}; ${qLine('WebLLM', Qw)}.
      JSON counts the four people extracted exactly. Code runs the refactored function on 7 inputs against the original, after stripping TypeScript with esbuild.`)}
    <p class="src">Load is the median time to ready from a local server. Weights are the bytes each engine fetched. Memory is the Chrome process footprint, not GPU memory.
      <a href="./receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json" target="_blank" rel="noopener">Raw receipt JSON</a></p>`;
}
