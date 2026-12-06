// SPDX-License-Identifier: Apache-2.0
// Section 01: the Wave 14E same-day shootout as four comparison meters, a per-prompt table and the notes
// that keep it honest (vocab trim, different quantizations, output quality).
import { ENGINES, SHOOTOUT_META as M, SHOOTOUT_PROMPTS } from './shootout';

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const fmt = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '-');
const runtime = (e: { jsBytes: number; wasmBytes: number; otherRuntimeBytes: number }) => e.jsBytes + e.wasmBytes + e.otherRuntimeBytes;
const size = (b: number) => (b >= 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.floor(b / 1e3)} KB`);
const SHORT: Record<string, string> = { json: 'JSON', math: 'Math', code: 'Code', prose: 'Prose' };
const median = (xs: readonly number[]) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)]!;

type Bar = { k: string; v: number; label: string; c: string };
type Metric = { title: string; unit: string; better: 'higher' | 'lower'; bars: Bar[]; note: string };

export function mountShootout(): void {
  const T = ENGINES.turbo, B = ENGINES.base, J = ENGINES.tjs, W = ENGINES.webllm;
  const metrics: Metric[] = [
    { title: 'Decode speed', unit: 'tok/s, mean of 4 prompts', better: 'higher', note: `Turbo ${fmt(M.speedupTurboVsTjs, 2)}x and base ${fmt(M.speedupBaseVsTjs, 2)}x Transformers.js`,
      bars: [{ k: 'YouxAI Turbo', v: T.meanTokS, label: fmt(T.meanTokS, 2), c: 'hot' }, { k: 'YouxAI base', v: B.meanTokS, label: fmt(B.meanTokS, 2), c: 'warm' },
        { k: 'Transformers.js', v: J.meanTokS, label: fmt(J.meanTokS, 2), c: 'mid' }, { k: 'WebLLM', v: W.meanTokS, label: fmt(W.meanTokS, 2), c: 'low' }] },
    { title: 'Chrome memory', unit: 'GB, peak footprint', better: 'lower', note: `${fmt(J.ramPeakMB / T.ramPeakMB, 1)}x less than Transformers.js`,
      bars: [{ k: 'YouxAI', v: T.ramPeakMB, label: fmt(T.ramPeakMB / 1000, 2), c: 'hot' }, { k: 'WebLLM', v: W.ramPeakMB, label: fmt(W.ramPeakMB / 1000, 2), c: 'low' },
        { k: 'Transformers.js', v: J.ramPeakMB, label: `${fmt(J.ramPeakRangeMB[0] / 1000, 1)} to ${fmt(J.ramPeakRangeMB[1] / 1000, 1)}`, c: 'mid' }] },
    { title: 'Runtime download', unit: 'JS + WASM', better: 'lower', note: 'Hand-written WGSL, no WASM, no runtime npm dependencies',
      bars: [{ k: 'YouxAI', v: runtime(T), label: size(runtime(T)), c: 'hot' }, { k: 'WebLLM', v: runtime(W), label: size(runtime(W)), c: 'low' },
        { k: 'Transformers.js', v: runtime(J), label: size(runtime(J)), c: 'mid' }] },
    { title: 'Time to first token', unit: 'ms, mean of 4 prompts', better: 'lower', note: 'Includes tokenizing and prefilling a 31 to 121 token prompt',
      bars: [{ k: 'YouxAI', v: B.meanTtftMs, label: String(Math.round(B.meanTtftMs)), c: 'hot' }, { k: 'Transformers.js', v: J.meanTtftMs, label: String(Math.round(J.meanTtftMs)), c: 'mid' },
        { k: 'WebLLM', v: W.meanTtftMs, label: String(Math.round(W.meanTtftMs)), c: 'low' }] },
  ];
  $('#metrics').innerHTML = metrics.map((m) => {
    const max = Math.max(...m.bars.map((b) => b.v));
    return `<figure class="metric"><figcaption><span class="mt">${m.title}</span><span class="mu">${m.unit} · ${m.better} is better</span></figcaption>`
      + m.bars.map((b) => `<div class="mb ${b.c}"><span class="mk">${b.k}</span><span class="mtr"><i style="--w:${Math.max(0.006, b.v / max).toFixed(4)}"></i></span><b>${b.label}</b></div>`).join('')
      + `<p class="mn">${m.note}</p></figure>`;
  }).join('');

  const ids = SHOOTOUT_PROMPTS.map((p) => p.id);
  const rows = [
    { name: 'YouxAI WebGPU Turbo', sub: 'EAGL1 K=2, GPU-resident', e: T, cls: 'hot' },
    { name: 'YouxAI WebGPU base', sub: 'plain greedy', e: B, cls: '' },
    { name: 'Transformers.js 4.3.2', sub: 'ONNX q4f16, ORT Web 1.31', e: J, cls: '' },
    { name: 'WebLLM 0.2.89', sub: 'MLC q4f16_1', e: W, cls: '' },
  ];
  $('#shootTable').innerHTML = `<thead><tr><th>Engine</th>${SHOOTOUT_PROMPTS.map((p) => `<th class="n">${SHORT[p.id]}</th>`).join('')}`
    + '<th class="n">Mean tok/s</th><th class="n">vs Transformers.js</th><th class="n">TTFT</th><th class="n">RAM peak</th><th class="n">Runtime</th><th class="n">Weights</th><th class="n">Load</th></tr></thead><tbody>'
    + rows.map((r) => `<tr class="${r.cls}"><th scope="row">${r.name}<small>${r.sub}</small></th>`
      + ids.map((id) => `<td class="n">${fmt(r.e.perPrompt[id].tokS, 2)}</td>`).join('')
      + `<td class="n strong">${fmt(r.e.meanTokS, 2)}</td><td class="n">${fmt(r.e.meanTokS / J.meanTokS, 2)}x</td>`
      + `<td class="n">${Math.round(r.e.meanTtftMs)} ms</td><td class="n">${fmt(r.e.ramPeakMB / 1000, 2)} GB</td><td class="n">${size(runtime(r.e))}</td>`
      + `<td class="n">${(r.e.weightBytes / 1e6).toLocaleString(undefined, { maximumFractionDigits: 0 })} MB</td><td class="n">${fmt(median(r.e.loadMs) / 1000, 1)} s</td></tr>`).join('')
    + '</tbody>';

  $('#shootNotes').innerHTML = `
    <div><p class="nt">How it was run</p><p>The same four prompts this page uses, rendered to the same chat template string for every engine and checked byte for byte.
      Greedy decode everywhere. Each engine ran ${M.rounds} rounds, each in a fresh Chrome profile, in alternating order, on ${M.hw} with ${M.chrome.replace('Google ', '')} on ${M.os.replace(/ \(.*\)/, '')}.
      Weights were served from the same machine, so no number includes network time. YouxAI Turbo matched YouxAI base on ${M.exactMatches} of ${M.exactPairs} runs by SHA-256.</p></div>
    <div><p class="nt">Vocabulary</p><p>YouxAI WebGPU keeps ${M.vocabKept.toLocaleString()} of Qwen3.5's ${M.vocabFull.toLocaleString()} tokens. Transformers.js and WebLLM use the full vocabulary.
      A smaller vocabulary makes the output layer cheaper, so the trim accounts for some of the gap. This run didn't measure how much.</p></div>
    <div><p class="nt">Output quality</p><p>Each engine runs its own 4-bit build, so their greedy outputs differ. On this set Transformers.js gave the cleanest answers.
      The YouxAI 4-bit weights returned the JSON prompt in the wrong shape (8 elements, with a bare name before each object) and misspelled one word.
      WebLLM's code refactor changed the function's behaviour on 4 of 7 test inputs.</p></div>
    <p class="src">Load is the median time to ready from a local server. Weights are the bytes each engine fetched. Memory is the Chrome process footprint, not GPU memory.
      <a href="./receipts/wave14e-m1-engine-shootout.summary.json" rel="noopener">Raw receipt JSON</a></p>`;
}
