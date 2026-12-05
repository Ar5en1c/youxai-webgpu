// SPDX-License-Identifier: Apache-2.0
// Draft race demo: plain greedy decode vs EAGL1 speculative decode on Qwen3.5-2B, both in this tab.
// Without WebGPU + shader-f16 the page still shows the recorded M1 receipts and their replay.
import { loadDecoder, decodeEagleModel, type DecoderEngine } from '../src/decoder';
import { RECEIPTS } from './receipts';

// Placeholders until the weights are uploaded. Override with ?model= and ?drafter=.
const DEFAULT_MODEL = 'https://huggingface.co/Ar5en1c/qwen3.5-2b-g32-d8-v64k-w8e/resolve/main';
const DEFAULT_DRAFTER = 'https://huggingface.co/Ar5en1c/qwen35-2b-eagle-w12a-v8k/resolve/main/qwen35-2b-eagle-w12a-v8k.eagl1';
const DRAFTER_SHA256 = '81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3';
const K = 2;
// GPU-resident rounds: B draft/verify/accept rounds per submit, with D batches in flight (the setting the recorded M1 run used).
const GPU_RESIDENT = { gpuResident: 2, gpuResidentDepth: 2 } as const;

const PROMPTS = [
  { id: 'json', label: 'JSON extraction', max: 160, text: 'Extract every person from this text as a JSON array of objects with keys name, role and city. Return only JSON.\n\nAt the harbour meeting, Lena Ortiz (harbour master, Porto) opened the session. Sam Whitaker, a ferry engineer from Bristol, reported on the new engines. Priya Nair, the council treasurer from Kochi, presented the budget, and Tomas Berg (marine biologist, Bergen) closed with the survey results.' },
  { id: 'math', label: 'Math derivation', max: 200, text: 'Derive the formula for the sum of the first n odd numbers, then use it to compute the sum of the first 25 odd numbers. Show each step.' },
  { id: 'code', label: 'Code refactor', max: 220, text: 'Refactor this function to use early returns and clearer names. Keep the behavior identical and return only the code.\n\n```ts\nfunction f(u: any) {\n  let r = null;\n  if (u) {\n    if (u.active) {\n      if (u.roles && u.roles.length > 0) {\n        r = u.roles[0];\n      } else {\n        r = "guest";\n      }\n    }\n  }\n  return r;\n}\n```' },
  { id: 'prose', label: 'Technical prose', max: 200, text: 'Explain in two short paragraphs how a write-ahead log lets a database recover after a crash.' },
];

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const fmt = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '-');

// ---------------------------------------------------------------------------------- probe
async function probe(): Promise<{ ok: boolean; why: string }> {
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  if (!gpu) return { ok: false, why: 'This browser has no WebGPU.' };
  let adapter: GPUAdapter | null = null;
  try { adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch { adapter = null; }
  if (!adapter) return { ok: false, why: 'WebGPU is present but no GPU adapter was granted.' };
  if (!adapter.features.has('shader-f16')) return { ok: false, why: 'This GPU adapter has no shader-f16 support, which the engine needs.' };
  return { ok: true, why: 'WebGPU with shader-f16 is available.' };
}

// ------------------------------------------------------------------------------ recorded
const Q = RECEIPTS.qwen;
function renderRecorded(): void {
  $('#recordedNote').textContent = `${Q.machine}, drafter ${Q.drafter}, K=${Q.K}, GPU-resident rounds (B=${Q.gpuResident}, ${Q.gpuResidentDepth} batches in flight). `
    + `Mean ${fmt(Q.meanPlain, 2)} tok/s plain, ${fmt(Q.meanDraft, 2)} tok/s with the drafter (${fmt(Q.meanDraft / Q.meanPlain, 2)}x). `
    + `The host-driven drafter loop ran ${fmt(Q.meanHost, 2)} tok/s in the same session. ${Q.exactRuns}/${Q.totalRuns} runs in this session matched plain greedy decode, `
    + `${Q.cumulativeExactRuns}/${Q.cumulativeRuns} across every recorded M1 run.`;
  const pick = $<HTMLSelectElement>('#recordedPick');
  pick.innerHTML = Q.rows.map((r, i) => `<option value="${i}">${r.label}</option>`).join('');

  // Paired horizontal bars: one shared tok/s axis, values labeled on every bar.
  const max = Math.ceil(Math.max(...Q.rows.map((r) => r.draftTokS)) / 20) * 20;
  const ticks = Array.from({ length: max / 20 + 1 }, (_, i) => i * 20);
  const chart = $('#chart');
  chart.innerHTML = `<div class="axis">${ticks.map((t) => `<span style="left:${(t / max) * 100}%">${t}</span>`).join('')}</div>`
    + Q.rows.map((r, i) => `
    <div class="crow" data-i="${i}" tabindex="0">
      <div class="clabel">${r.label}<small>${r.speedup.toFixed(2)}x</small></div>
      <div class="ctrack">
        ${ticks.map((t) => `<i class="grid" style="left:${(t / max) * 100}%"></i>`).join('')}
        <div class="cbar a" style="width:${(r.plainTokS / max) * 100}%"><b>${fmt(r.plainTokS)}</b></div>
        <div class="cbar b" style="width:${(r.draftTokS / max) * 100}%"><b>${fmt(r.draftTokS)}</b></div>
      </div>
    </div>`).join('');
  const tip = $('#tip');
  const show = (el: HTMLElement) => {
    const r = Q.rows[Number(el.dataset.i)];
    tip.innerHTML = `<strong>${r.label}</strong> (${r.tokens} tokens)<br>Plain ${fmt(r.plainTokS, 2)} tok/s, ${fmt(r.plainMsPerTok, 2)} ms/token`
      + `<br>Drafter, GPU-resident ${fmt(r.draftTokS, 2)} tok/s, ${fmt(r.draftMsPerTok, 2)} ms/token<br>Drafter, host loop ${fmt(r.hostTokS, 2)} tok/s (same session)`
      + `<br>tau ${r.tau.toFixed(3)}, speedup ${r.speedup.toFixed(2)}x`;
    tip.hidden = false;
    const box = el.getBoundingClientRect(), fig = chart.getBoundingClientRect();
    tip.style.top = `${box.bottom - fig.top + 4}px`;
  };
  chart.querySelectorAll<HTMLElement>('.crow').forEach((el) => {
    el.addEventListener('mouseenter', () => show(el)); el.addEventListener('focus', () => show(el));
    el.addEventListener('mouseleave', () => { tip.hidden = true; }); el.addEventListener('blur', () => { tip.hidden = true; });
  });

  $('#table').innerHTML = '<thead><tr><th>Prompt</th><th>Tokens</th><th>Plain tok/s</th><th>Host loop tok/s</th><th>GPU-resident tok/s</th><th>Speedup</th><th>tau</th></tr></thead><tbody>'
    + Q.rows.map((r) => `<tr><td>${r.label}</td><td class="n">${r.tokens}</td><td class="n">${fmt(r.plainTokS, 2)}</td><td class="n">${fmt(r.hostTokS, 2)}</td><td class="n">${fmt(r.draftTokS, 2)}</td><td class="n">${r.speedup.toFixed(2)}x</td><td class="n">${r.tau.toFixed(3)}</td></tr>`).join('')
    + `</tbody><tfoot><tr><td>Mean</td><td></td><td class="n">${fmt(Q.meanPlain, 2)}</td><td class="n">${fmt(Q.meanHost, 2)}</td><td class="n">${fmt(Q.meanDraft, 2)}</td><td class="n">${fmt(Q.meanDraft / Q.meanPlain, 2)}x</td><td></td></tr></tfoot>`;

  $('#playRecorded').addEventListener('click', () => playRecorded(Q.rows[Number(pick.value)]));
}

let recordedTimer = 0;
function playRecorded(r: (typeof Q.rows)[number]): void {
  cancelAnimationFrame(recordedTimer);
  const host = $('#raceBars');
  host.innerHTML = ['a', 'b'].map((k) => `<div class="race"><span class="swatch ${k}"></span><div class="rtrack"><div class="rfill ${k}"></div></div><span class="rcount" data-k="${k}">0</span></div>`).join('')
    + '<p class="note">Token counts advance at the recorded ms/token of each run. No text is replayed, only the timing.</p>';
  const fills = host.querySelectorAll<HTMLElement>('.rfill'), counts = host.querySelectorAll<HTMLElement>('.rcount');
  const ms = [r.plainMsPerTok, r.draftMsPerTok];
  const t0 = performance.now();
  const frame = (now: number) => {
    let done = true;
    ms.forEach((m, i) => {
      const n = Math.min(r.tokens, Math.floor((now - t0) / m));
      if (n < r.tokens) done = false;
      fills[i]!.style.width = `${(n / r.tokens) * 100}%`;
      counts[i]!.textContent = n < r.tokens ? `${n}` : `${r.tokens} in ${fmt((r.tokens * m) / 1000, 2)} s`;
    });
    if (!done) recordedTimer = requestAnimationFrame(frame);
  };
  recordedTimer = requestAnimationFrame(frame);
}

// ----------------------------------------------------------------------------------- live
type Run = { ids: number[]; text: string; texts: string[]; times: number[]; tps: number; msPerTok: number; eagle: DecoderEngine['lastEagleStats'] };
let engine: DecoderEngine | null = null;
let promptIdx = 0;
let last: { a: Run; b: Run } | null = null;

function params(): void {
  const q = new URLSearchParams(location.search);
  $<HTMLInputElement>('#modelUrl').value = q.get('model') ?? DEFAULT_MODEL;
  $<HTMLInputElement>('#drafterUrl').value = q.get('drafter') ?? DEFAULT_DRAFTER;
  $<HTMLInputElement>('#drafterSha').value = q.get('sha') ?? DRAFTER_SHA256;
}

async function sha256Hex(data: BufferSource): Promise<string> {
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(h, (b) => b.toString(16).padStart(2, '0')).join('');
}

async function load(): Promise<void> {
  const status = $('#loadStatus'), bar = $<HTMLProgressElement>('#loadBar'), btn = $<HTMLButtonElement>('#load');
  btn.disabled = true; bar.hidden = false;
  try {
    const base = $<HTMLInputElement>('#modelUrl').value.replace(/\/+$/, '');
    status.textContent = 'Loading model weights...';
    engine = await loadDecoder(base, {
      maxContext: 4096, prefillChunk: 512,
      onProgress: (p) => { if (p.total) { bar.value = (p.loaded ?? 0) / p.total; status.textContent = `Weights ${fmt(((p.loaded ?? 0) / 1e6), 0)} / ${fmt(p.total / 1e6, 0)} MB`; } },
    });
    status.textContent = 'Fetching drafter...';
    const res = await fetch($<HTMLInputElement>('#drafterUrl').value);
    if (!res.ok) throw Error(`drafter download failed: HTTP ${res.status}`);
    const bytes = new Uint8Array(await res.arrayBuffer());
    const want = $<HTMLInputElement>('#drafterSha').value.trim().toLowerCase();
    const got = await sha256Hex(bytes);
    if (got !== want) throw Error(`drafter SHA-256 mismatch: got ${got}, expected ${want}`);
    engine.attachEagle(decodeEagleModel(bytes), { initialK: K, minK: K, maxK: K, missCooldownThreshold: 1e9, cooldownSteps: 0, reuseHidden: true });
    await engine.eagleDrafter?.ready;
    status.textContent = 'Compiling kernels...';
    await engine.warmup();
    status.innerHTML = `Ready. Drafter SHA-256 verified (<code>${got.slice(0, 12)}...</code>, ${bytes.byteLength.toLocaleString()} bytes).`;
    bar.hidden = true;
    $<HTMLButtonElement>('#race').disabled = false;
  } catch (e) {
    status.textContent = `Could not load: ${e instanceof Error ? e.message : String(e)}`;
    btn.disabled = false; bar.hidden = true;
  }
}

async function runOnce(pane: HTMLElement, opts: { draft: number; drafter?: 'eagle'; gpuResident?: number; gpuResidentDepth?: number }): Promise<Run> {
  const eng = engine!;
  const p = PROMPTS[promptIdx]!;
  const out = $('.out', pane); out.textContent = '';
  eng.lastStats = null; eng.lastEagleStats = null;
  const ids: number[] = [], times: number[] = [], texts: string[] = [];
  let text = '';
  const t0 = performance.now();
  for await (const ch of eng.generate([{ role: 'user', content: p.text }], { maxNewTokens: p.max, ...opts })) {
    times.push(performance.now() - t0); ids.push(ch.token); text = ch.text; texts.push(text); out.textContent = text;
    const n = ids.length;
    if (n > 1) {
      const dec = times[n - 1]! - times[0]!;
      setStat(pane, 'tps', fmt(((n - 1) / dec) * 1000)); setStat(pane, 'ms', fmt(dec / (n - 1), 2));
    }
    setStat(pane, 'n', String(n));
  }
  const n = ids.length, dec = n > 1 ? times[n - 1]! - times[0]! : 0;
  return { ids, text, texts, times, tps: n > 1 ? ((n - 1) / dec) * 1000 : 0, msPerTok: n > 1 ? dec / (n - 1) : 0, eagle: eng.lastEagleStats };
}

function setStat(pane: HTMLElement, k: string, v: string): void {
  const el = pane.querySelector<HTMLElement>(`[data-k="${k}"]`); if (el) el.textContent = v;
}

async function race(): Promise<void> {
  const btn = $<HTMLButtonElement>('#race'), rep = $<HTMLButtonElement>('#replay'), ex = $('#exact');
  btn.disabled = true; rep.disabled = true; ex.textContent = ''; ex.className = 'exact';
  const A = $('#paneA'), B = $('#paneB');
  for (const pane of [A, B]) pane.querySelectorAll('dd').forEach((d) => { d.textContent = '-'; });
  $('.out', B).textContent = '';
  try {
    const a = await runOnce(A, { draft: 0 });
    const b = await runOnce(B, { draft: K, drafter: 'eagle', ...($<HTMLInputElement>('#gres').checked ? GPU_RESIDENT : {}) });
    const st = b.eagle;
    setStat(B, 'speedup', a.tps ? `${fmt(b.tps / a.tps, 2)}x` : '-');
    if (st && st.passes) {
      setStat(B, 'tau', fmt(st.tokens / st.passes, 2));
      setStat(B, 'acc', `${st.eagleAccepted}/${st.eagleDrafted}`);
      // GPU-resident rounds draft and verify inside one submit, so only the whole round has a time: decode ms per pass.
      setStat(B, 'draftMs', st.gpuResident ? 'on GPU' : st.eaglePasses ? fmt(st.draftMs / st.eaglePasses, 2) : '-');
      setStat(B, 'verifyMs', st.gpuResident ? `${fmt((b.times[b.times.length - 1]! - b.times[0]!) / st.passes, 2)} (round)` : fmt(st.verifyMs / st.passes, 2));
    }
    const [ha, hb] = await Promise.all([sha256Hex(new Uint32Array(a.ids)), sha256Hex(new Uint32Array(b.ids))]);
    const same = ha === hb && a.ids.length === b.ids.length;
    ex.className = `exact ${same ? 'ok' : 'bad'}`;
    ex.innerHTML = same
      ? `Bit-exact match verified: both runs produced the same ${a.ids.length} token ids. SHA-256 <code>${ha.slice(0, 16)}...</code>`
      : `Mismatch: the two runs differ (SHA-256 ${ha.slice(0, 12)} vs ${hb.slice(0, 12)}). Please report this with your GPU and browser.`;
    last = { a, b };
    rep.disabled = false;
  } catch (e) {
    ex.className = 'exact bad';
    ex.textContent = `Run failed: ${e instanceof Error ? e.message : String(e)}`;
  } finally {
    btn.disabled = false;
  }
}

// Plays both recorded runs at once, each token at the time it arrived in its own run.
let replayTimer = 0;
async function replay(): Promise<void> {
  if (!last || !engine) return;
  cancelAnimationFrame(replayTimer);
  const runs = [last.a, last.b], panes = [$('#paneA'), $('#paneB')];
  panes.forEach((p) => { $('.out', p).textContent = ''; });
  const t0 = performance.now();
  const shift = runs.map((r) => r.times[0] ?? 0);
  const frame = (now: number) => {
    let done = true;
    runs.forEach((r, k) => {
      const t = now - t0 + shift[k]!;
      let n = 0; while (n < r.times.length && r.times[n]! <= t) n++;
      if (n < r.times.length) done = false;
      $('.out', panes[k]!).textContent = n ? r.texts[n - 1]! : '';
    });
    if (!done) replayTimer = requestAnimationFrame(frame);
  };
  replayTimer = requestAnimationFrame(frame);
}

function renderPrompts(): void {
  const host = $('.prompts');
  host.innerHTML = PROMPTS.map((p, i) => `<button class="chip" role="radio" aria-checked="${i === 0}" data-i="${i}">${p.label}</button>`).join('');
  host.querySelectorAll<HTMLButtonElement>('.chip').forEach((b) => b.addEventListener('click', () => {
    promptIdx = Number(b.dataset.i);
    host.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-checked', String(c === b)));
  }));
}

// ----------------------------------------------------------------------------------- boot
renderRecorded();
const pr = await probe();
const probeEl = $('#probe');
if (pr.ok) {
  probeEl.textContent = `${pr.why} You can run the live race below.`;
  probeEl.classList.add('ok');
  $('#live').hidden = false;
  params(); renderPrompts();
  $('#load').addEventListener('click', load);
  $('#race').addEventListener('click', race);
  $('#replay').addEventListener('click', replay);
} else {
  probeEl.textContent = `${pr.why} The live race needs desktop Chrome or Edge 121+ (or another browser with WebGPU and shader-f16). `
    + 'Below is a recorded run from an Apple M1 in Chrome, with the numbers taken straight from the receipts.';
  probeEl.classList.add('warnline');
}
