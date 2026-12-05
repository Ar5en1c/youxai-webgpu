// SPDX-License-Identifier: Apache-2.0
// Draft race demo: plain greedy decode vs EAGL1 speculative decode on Qwen3.5-2B, both in this tab.
// Without WebGPU + shader-f16 the page still shows the recorded M1 receipts and their replay.
import { loadDecoder, decodeEagleModel, type DecoderEngine } from '../src/decoder';
import { RECEIPTS } from './receipts';
import { BRAND, PRODUCT, REPO_URL, repoPath } from './config';
import { mountStage, type Row } from './stage';
import { mountRewind, mountDrift, mountBench, type Bench } from './viz';
import { downloadReceipt } from './card';
import { checkModel, checkDrafter, readWithProgress, explain, LoadError } from './loader';
import { cachingFetch, markModel, modelMark, clearCache, freeBytes } from './weightCache';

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
const today = () => new Date().toISOString().slice(0, 10);

// ---------------------------------------------------------------------------------- chrome
function theme(): 'dark' | 'light' { return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'; }
function setTheme(t: 'dark' | 'light'): void {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('yx-theme', t); } catch { /* private mode */ }
  $('#themeToggle').setAttribute('aria-label', `Switch to ${t === 'dark' ? 'light' : 'dark'} theme`);
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', t === 'dark' ? '#0b0c0e' : '#f7f5ef');
}

function chrome(): void {
  document.querySelectorAll<HTMLElement>('[data-brand]').forEach((el) => { el.textContent = BRAND; });
  document.querySelectorAll<HTMLElement>('[data-product]').forEach((el) => { el.textContent = PRODUCT; });
  document.querySelectorAll<HTMLAnchorElement>('a[data-repo]').forEach((a) => { a.href = REPO_URL; });
  document.querySelectorAll<HTMLAnchorElement>('a[data-repo-path]').forEach((a) => { a.href = repoPath(a.dataset.repoPath!); });
  setTheme(theme());
  $('#themeToggle').addEventListener('click', () => setTheme(theme() === 'dark' ? 'light' : 'dark'));
  document.querySelectorAll<HTMLAnchorElement>('#ctaLive, [data-live-link]').forEach((a) => a.addEventListener('click', (e) => {
    e.preventDefault();
    const live = $('#live');
    live.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
    live.classList.remove('flash'); void live.offsetWidth; live.classList.add('flash');
    setTimeout(() => live.classList.remove('flash'), 1400);
    history.replaceState(null, '', `${location.search}#live`);
    const btn = $<HTMLButtonElement>('#load');
    if (!btn.disabled) setTimeout(() => btn.focus({ preventScroll: true }), 500);
  }));
  reveal();
}

// Sections ease in once as they reach the viewport. The html.motion class (set before paint, only when
// motion is allowed) is what hides them first, so reduced motion and no-JS visitors see everything at once.
function reveal(): void {
  const els = document.querySelectorAll<HTMLElement>('.reveal');
  if (!document.documentElement.classList.contains('motion') || !('IntersectionObserver' in window)) { els.forEach((el) => el.classList.add('in')); return; }
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { rootMargin: '0px 0px -8% 0px', threshold: 0.04 });
  els.forEach((el) => io.observe(el));
}

// ---------------------------------------------------------------------------------- probe
type Probe = { ok: boolean; why: string; webgpu: boolean; f16: boolean | null; adapter: string; arch: string };
async function probe(): Promise<Probe> {
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  const base: Probe = { ok: false, why: '', webgpu: !!gpu, f16: null, adapter: 'none', arch: '-' };
  if (!gpu) return { ...base, why: 'This browser has no WebGPU.' };
  let adapter: GPUAdapter | null = null;
  try { adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch { adapter = null; }
  if (!adapter) return { ...base, why: 'WebGPU is present but no GPU adapter was granted.' };
  const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
  // Chrome often reports only a vendor and an architecture ("nvidia", "blackwell"), so build the best name it allows.
  const VENDOR: Record<string, string> = { nvidia: 'NVIDIA', amd: 'AMD', intel: 'Intel', apple: 'Apple', qualcomm: 'Qualcomm', arm: 'Arm' };
  const v = info?.vendor ? (VENDOR[info.vendor.toLowerCase()] ?? info.vendor) : '';
  const d = info?.description || info?.device || '';
  const name = (d ? (v && !d.toLowerCase().includes(v.toLowerCase()) ? `${v} ${d}` : d) : [v, info?.architecture].filter(Boolean).join(' ')) || 'granted (name hidden)';
  const out = { ...base, adapter: name, arch: info?.architecture || '-', f16: adapter.features.has('shader-f16') };
  if (!out.f16) return { ...out, why: 'This GPU adapter has no shader-f16 support, which the engine needs.' };
  return { ...out, ok: true, why: 'WebGPU with shader-f16 is available.' };
}

function browserName(): string {
  const ua = navigator.userAgent;
  const m = ua.match(/Edg\/(\d+)/) ?? ua.match(/Chrome\/(\d+)/) ?? ua.match(/Firefox\/(\d+)/) ?? ua.match(/Version\/(\d+).*Safari/);
  const name = /Edg\//.test(ua) ? 'Edge' : /Chrome\//.test(ua) ? 'Chrome' : /Firefox\//.test(ua) ? 'Firefox' : /Safari\//.test(ua) ? 'Safari' : 'Browser';
  const os = /Mac OS X/.test(ua) ? 'macOS' : /Windows/.test(ua) ? 'Windows' : /Android/.test(ua) ? 'Android' : /iPhone|iPad/.test(ua) ? 'iOS' : /Linux/.test(ua) ? 'Linux' : '';
  return `${name}${m ? ` ${m[1]}` : ''}${os ? ` · ${os}` : ''}`;
}

// ------------------------------------------------------------------------------ recorded
const Q = RECEIPTS.qwen;
function downloadRecorded(r: Row): void {
  void downloadReceipt({
    kind: 'recorded', prompt: r.label, tokens: r.tokens, plainTps: r.plainTokS, specTps: r.draftTokS, tau: r.tau,
    gpu: 'Apple M1 (AC power)', browser: 'Chrome 158 · macOS', exact: true,
    exactLine: `${Q.cumulativeExactRuns}/${Q.cumulativeRuns} live M1 runs matched plain greedy decode token for token`,
    date: 'WAVE 14A · 2026-12-05',
  }, theme(), `youxai-labs-receipt-m1-${r.id}.png`);
}

// ----------------------------------------------------------------------------------- live
type Run = { ids: number[]; text: string; texts: string[]; times: number[]; tps: number; msPerTok: number; eagle: DecoderEngine['lastEagleStats'] };
let engine: DecoderEngine | null = null;
let promptIdx = 0;
let last: { a: Run; b: Run; same: boolean; hash: string } | null = null;
let hw: Probe | null = null;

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

const MB = 1e6;
const mb = (b: number) => (b / MB >= 100 ? Math.round(b / MB).toLocaleString() : (b / MB).toFixed(1));
let bench: Bench | null = null;

type Phase = 'check' | 'weights' | 'drafter' | 'compile';
function phase(name: Phase, state: 'run' | 'ok' | 'fail' | '', note = ''): void {
  const li = $(`#phases [data-ph="${name}"]`);
  li.className = state; $('.ph-note', li).textContent = note;
}

function status(kind: 'info' | 'ok' | 'bad', html: string): void {
  const el = $('#loadStatus'); el.className = `status ${kind}`; el.innerHTML = html;
}

// Throughput readout: bytes from the fetch wrapper, sampled a few times a second into a smoothed MB/s.
function meterFor(total: () => number) {
  const fill = $('#meterFill'), bytesEl = $('#meterBytes'), rateEl = $('#meterRate');
  let got = 0, disk = 0, rate = 0, lastT = performance.now(), lastB = 0, raf = 0;
  const tick = () => {
    const now = performance.now(), dt = now - lastT;
    if (dt > 250) { const inst = ((got - lastB) / dt) * 1000; rate = rate ? rate * 0.6 + inst * 0.4 : inst; lastT = now; lastB = got; }
    const T = total();
    fill.style.transform = `scaleX(${T ? Math.min(1, got / T) : 0})`;
    bytesEl.textContent = T ? `${mb(got)} / ${mb(T)} MB` : `${mb(got)} MB`;
    const left = T && rate > 1e5 ? Math.max(0, (T - got) / rate) : NaN;
    rateEl.textContent = rate > 1e4 ? `${(rate / MB).toFixed(1)} MB/s${disk > got / 2 ? ' from IndexedDB' : ''}${Number.isFinite(left) && left > 1 ? ` · ${Math.ceil(left)} s left` : ''}` : '';
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
  return {
    add: (n: number, fromDisk: boolean) => { got += n; if (fromDisk) disk += n; },
    reset: () => { got = 0; disk = 0; rate = 0; lastB = 0; lastT = performance.now(); },
    stop: () => cancelAnimationFrame(raf),
  };
}

async function showCacheState(): Promise<void> {
  const chip = $('#cacheChip'), btn = $<HTMLButtonElement>('#load');
  const base = $<HTMLInputElement>('#modelUrl').value.replace(/\/+$/, '');
  const mark = await modelMark(base);
  chip.hidden = !mark;
  if (mark) {
    chip.textContent = `Cached in IndexedDB · ${mb(mark.bytes)} MB · instant load`;
    if (!engine) btn.textContent = 'Load from cache';
  } else if (!engine) btn.textContent = 'Load model and drafter';
}

async function load(): Promise<void> {
  const btn = $<HTMLButtonElement>('#load'), phases = $('#phases'), meterEl = $('#meter');
  btn.disabled = true; phases.hidden = false; meterEl.hidden = true;
  (['check', 'weights', 'drafter', 'compile'] as Phase[]).forEach((p) => phase(p, ''));
  status('info', 'Checking the weight host...');
  const base = $<HTMLInputElement>('#modelUrl').value.trim().replace(/\/+$/, '');
  const drafterUrl = $<HTMLInputElement>('#drafterUrl').value.trim();
  let weightsTotal = 0, drafterTotal = 0, stage: 'weights' | 'drafter' = 'weights';
  const meter = meterFor(() => (stage === 'weights' ? weightsTotal : drafterTotal));
  const room = await freeBytes();
  const useCache = room > 1.3e9;
  try { if (useCache) await navigator.storage?.persist?.(); } catch { /* optional */ }
  const net = cachingFetch((n, fromDisk) => meter.add(n, fromDisk), useCache);
  let current: Phase = 'check';
  try {
    // 1. Both hosts answer before any big download starts.
    phase('check', 'run');
    const [cfg, drafterLen] = await Promise.all([checkModel(base, net.fetch), checkDrafter(drafterUrl)]);
    phase('check', 'ok', cfg.arch);

    // 2. Weights, streamed straight into GPU buffers.
    current = 'weights'; phase('weights', 'run'); meterEl.hidden = false; meter.reset();
    status('info', useCache ? 'Streaming weights to the GPU. A copy stays in IndexedDB for your next visit.'
      : 'Streaming weights to the GPU. This browser doesn\'t have enough free storage to keep a copy, so the next visit downloads them again.');
    engine = await loadDecoder(base, {
      maxContext: 4096, prefillChunk: 512, fetch: net.fetch,
      onProgress: (p) => { if (p.total) weightsTotal = p.total; },
    });
    const fromDisk = net.stats.fromDisk > net.stats.fromNet;
    phase('weights', 'ok', `${mb(weightsTotal)} MB${fromDisk ? ' · IndexedDB' : ''}`);

    // 3. Drafter, checked against its SHA-256 before it touches the engine.
    current = 'drafter'; stage = 'drafter'; meter.reset(); drafterTotal = Number.isFinite(drafterLen) ? drafterLen : 27_190_992;
    phase('drafter', 'run');
    status('info', 'Fetching the drafter and checking its SHA-256...');
    const res = await net.fetch(drafterUrl);
    if (!res.ok) throw new LoadError(`The drafter host answered HTTP ${res.status}.`, 'Check the drafter URL under Weights location.');
    const bytes = await readWithProgress(res, (_l, t) => { if (Number.isFinite(t)) drafterTotal = t; });
    const want = $<HTMLInputElement>('#drafterSha').value.trim().toLowerCase();
    const got = await sha256Hex(bytes);
    if (got !== want) throw Error(`drafter SHA-256 mismatch: got ${got}, expected ${want}`);
    engine.attachEagle(decodeEagleModel(bytes), { initialK: K, minK: K, maxK: K, missCooldownThreshold: 1e9, cooldownSteps: 0, reuseHidden: true });
    await engine.eagleDrafter?.ready;
    phase('drafter', 'ok', `${got.slice(0, 8)} verified`);

    // 4. Kernels.
    current = 'compile'; phase('compile', 'run'); meter.stop(); meterEl.hidden = true;
    status('info', 'Compiling kernels...');
    await engine.warmup();
    phase('compile', 'ok');
    status('ok', `Ready. Drafter SHA-256 verified (<code>${got.slice(0, 12)}...</code>, ${bytes.byteLength.toLocaleString()} bytes)${fromDisk ? '. Weights came from IndexedDB.' : '.'}`);
    btn.textContent = 'Loaded'; btn.className = 'btn btn-ghost';
    $<HTMLButtonElement>('#race').disabled = false;
    if (useCache) { await net.settled(); if (!net.stats.writeFailed) { await markModel(base, weightsTotal); await showCacheState(); btn.textContent = 'Loaded'; } }
  } catch (e) {
    meter.stop(); meterEl.hidden = true;
    phase(current, 'fail');
    const { msg, hint } = explain(e);
    status('bad', `<b>${esc(msg)}</b><span>${esc(hint)}</span>`);
    engine = null;
    btn.disabled = false; btn.textContent = 'Retry';
  }
}

const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);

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
  const btn = $<HTMLButtonElement>('#race'), rep = $<HTMLButtonElement>('#replay'), dl = $<HTMLButtonElement>('#dlLive'), ex = $('#exact');
  btn.disabled = true; rep.disabled = true; dl.disabled = true; ex.textContent = ''; ex.className = 'exact';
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
      ? `SHA-256 EXACT MATCH · both runs produced the same ${a.ids.length} token ids · <code>${ha.slice(0, 16)}...</code>`
      : `Mismatch: the two runs differ (SHA-256 ${ha.slice(0, 12)} vs ${hb.slice(0, 12)}). Please report this with your GPU and browser.`;
    last = { a, b, same, hash: ha };
    rep.disabled = false; dl.disabled = false;
    showYou();
  } catch (e) {
    ex.className = 'exact bad';
    ex.textContent = `Run failed: ${e instanceof Error ? e.message : String(e)}`;
  } finally {
    btn.disabled = false;
  }
}

function downloadLive(): void {
  if (!last) return;
  const { a, b, same, hash } = last;
  const st = b.eagle;
  void downloadReceipt({
    kind: 'live', prompt: PROMPTS[promptIdx]!.label, tokens: b.ids.length, plainTps: a.tps, specTps: b.tps,
    tau: st && st.passes ? st.tokens / st.passes : NaN,
    gpu: hw?.adapter ?? 'unknown GPU', browser: browserName(), exact: same,
    exactLine: same ? `sha256 ${hash.slice(0, 24)}... · ${a.ids.length} token ids identical` : 'the two token streams differ, please report it',
    date: `LIVE · ${today()}`,
    vsM1: `${fmt(b.tps / Q.meanDraft, 2)}x the M1 drafted mean (${fmt(Q.meanDraft, 2)} tok/s)`,
  }, theme(), `youxai-labs-receipt-${slug(gpuName())}-${today()}.png`);
}

const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 40) || 'gpu';
function gpuName(): string {
  const raw = hw?.adapter && hw.adapter !== 'none' ? hw.adapter : 'Your GPU';
  return raw === 'granted (name hidden)' ? `GPU (${hw?.arch && hw.arch !== '-' ? hw.arch : 'name hidden'})` : raw;
}

// After a live race: one row for this GPU in the benchmark chart and table, plus a strip in the runner
// and in the benchmarks that compares it with the recorded M1 mean and offers this GPU's PNG receipt.
function showYou(): void {
  if (!last || !bench) return;
  const { a, b, same } = last;
  const st = b.eagle, gres = !!st?.gpuResident;
  const tau = st && st.passes ? st.tokens / st.passes : NaN;
  const p = PROMPTS[promptIdx]!;
  bench.setYou({
    id: 'you', label: p.label, sub: gpuName(), tokens: b.ids.length, plainTokS: a.tps,
    hostTokS: gres ? NaN : b.tps, draftTokS: gres ? b.tps : NaN,
    plainMsPerTok: a.msPerTok, draftMsPerTok: b.msPerTok, tau, speedup: a.tps ? b.tps / a.tps : NaN,
  });
  document.querySelector<HTMLElement>('.legend-you')!.hidden = false;
  const ratio = b.tps / Q.meanDraft;
  const html = `<div class="you-copy"><p class="you-k">Your GPU vs Apple M1</p>
      <p class="you-v"><b>${fmt(b.tps, 2)}</b> tok/s drafted on <span>${esc(gpuName())}</span></p>
      <p class="you-s">${fmt(ratio, 2)}x the M1 receipt's drafted mean of ${fmt(Q.meanDraft, 2)} tok/s · plain ${fmt(a.tps, 2)} vs ${fmt(Q.meanPlain, 2)} · ${p.label} · ${same ? 'SHA-256 exact' : 'streams differ'}</p></div>
    <button class="btn btn-primary" type="button" data-dl-you>
      <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2v8M4.5 6.8 8 10.3l3.5-3.5M2.5 13.5h11"/></svg><span>Download your GPU receipt</span></button>`;
  for (const id of ['#youLive', '#youBench']) {
    const el = $(id); el.innerHTML = html; el.hidden = false;
    $('[data-dl-you]', el).addEventListener('click', downloadLive);
  }
  $('#dlLive').textContent = 'Download your GPU receipt';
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
  host.innerHTML = PROMPTS.map((p, i) => `<button class="chip" type="button" role="radio" aria-checked="${i === 0}" data-i="${i}">${p.label}</button>`).join('');
  host.querySelectorAll<HTMLButtonElement>('.chip').forEach((b) => b.addEventListener('click', () => {
    promptIdx = Number(b.dataset.i);
    host.querySelectorAll('.chip').forEach((c) => c.setAttribute('aria-checked', String(c === b)));
  }));
}

function showHardware(p: Probe): void {
  const set = (k: string, v: string, cls = '') => { const el = $(`[data-hw="${k}"]`); el.textContent = v; el.className = cls; };
  set('webgpu', p.webgpu ? 'yes' : 'no', p.webgpu ? 'yes' : 'no');
  set('adapter', p.adapter);
  set('arch', p.arch);
  set('f16', p.f16 === null ? '-' : p.f16 ? 'yes' : 'no', p.f16 === null ? '' : p.f16 ? 'yes' : 'no');
  set('browser', browserName());
}

// ----------------------------------------------------------------------------------- boot
chrome();
mountStage(downloadRecorded);
mountRewind();
mountDrift();
bench = mountBench();
params(); renderPrompts();
$('#dlLive').addEventListener('click', downloadLive);
void showCacheState();
$<HTMLInputElement>('#modelUrl').addEventListener('change', () => { void showCacheState(); });
$('#clearCache').addEventListener('click', async () => {
  await clearCache(); await showCacheState();
  status('info', 'Cached weights cleared. The next load downloads them again.');
});

const pr = await probe();
hw = pr;
showHardware(pr);
const probeEl = $('#probe'), probeText = $('.probe-text', probeEl);
if (pr.ok) {
  probeText.textContent = `${pr.why} You can run the live race here.`;
  probeEl.classList.add('ok');
  $('#load').addEventListener('click', load);
  $('#race').addEventListener('click', race);
  $('#replay').addEventListener('click', replay);
} else {
  probeText.textContent = `${pr.why} The live race needs desktop Chrome or Edge 121+ (or another browser with WebGPU and shader-f16). `
    + 'The recorded Apple M1 race above uses the numbers straight from the receipts.';
  probeEl.classList.add('warnline');
  $<HTMLButtonElement>('#load').disabled = true;
}
