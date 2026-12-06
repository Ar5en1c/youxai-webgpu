// SPDX-License-Identifier: Apache-2.0
// YouxAI WebGPU demo. The first screen is a bench instrument: Path 1 measures the visitor's GPU in 10 seconds with no
// download; Path 2 loads Qwen3.5-2B and its EAGL1 drafter into this tab for a chat and a SHA-256 verify race. A small
// state machine (rest, probing, probed, loading, ready) drives the two hero keys. Every number comes from facts.ts.
import { loadDecoder, decodeEagleModel, type DecoderEngine } from '../src/decoder';
import { BRAND, REPO_URL, repoPath, BUILD } from './config';
import { MODEL_CONFIG, DEFAULT_MODEL, DEFAULT_DRAFTER } from './model';
import { FACTS, factText, COPY, num } from './facts';
import { mountShootout } from './shootoutView';
import { mountMatrix } from './multiModelView';
import { mountRewind, mountDrift } from './viz';
import { mountPlayground } from './playground';
import { checkModel, checkDrafter, readWithProgress, explain, skipAbsent, validateRemoteUrl, isTrustedWeightHost, LoadError, SUBGROUP_HINT } from './loader';
import { cachingFetch, markModel, modelMark, clearCache, freeBytes, cacheAvailable } from './weightCache';
import { mountScoreboard, probeIssueUrl, probePayloadOf, type LiveProbe } from './scoreboard';
import { mountHero } from './heroInstrument';
import { detect, type HW } from './hardware';
import { runProbe, projBasis, type ProbeResult } from './gpuProbe';
import { mountShareSheet, probeText } from './share';
import { initGpuName } from './gpuName';
import type { CardData } from './card';

const K = MODEL_CONFIG.K;
// Optional files the tokenizer probes that the default weight repo doesn't publish. Answering them here keeps a
// 404 out of the console on every load; any other base URL is probed as usual.
const ABSENT: Record<string, readonly string[]> = { [DEFAULT_MODEL]: ['generation_config.json'] };

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
const smooth = () => (matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth') as ScrollBehavior;
const go = (sel: string) => $(sel).scrollIntoView({ behavior: smooth(), block: 'start' });

// ---------------------------------------------------------------------------------- chrome
function theme(): 'dark' | 'light' { return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'; }
function setTheme(t: 'dark' | 'light'): void {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('yx-theme', t); } catch { /* private mode */ }
  $('#themeToggle').setAttribute('aria-label', `Switch to ${t === 'dark' ? 'light' : 'dark'} theme`);
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', t === 'dark' ? '#0a0a0b' : '#f3f1ec');
}

function chrome(): void {
  document.querySelectorAll<HTMLElement>('[data-brand]').forEach((el) => { el.textContent = BRAND; });
  document.querySelectorAll<HTMLAnchorElement>('a[data-repo]').forEach((a) => { a.href = REPO_URL; });
  document.querySelectorAll<HTMLAnchorElement>('a[data-repo-path]').forEach((a) => { a.href = repoPath(a.dataset.repoPath!); });
  document.querySelectorAll<HTMLAnchorElement>('a[data-repo-issues]').forEach((a) => { a.href = `${REPO_URL}/issues`; });
  document.querySelectorAll<HTMLAnchorElement>('a[data-hf]').forEach((a) => {
    a.href = `https://huggingface.co/${a.dataset.hf === 'drafter' ? MODEL_CONFIG.drafterRepo : MODEL_CONFIG.repo}`;
  });
  $<HTMLAnchorElement>('#sbJson').href = `${REPO_URL}/blob/main/demo/scoreboard.json`;
  $('#build').textContent = BUILD.slice(0, 7);
  if (window.self !== window.top) $('#fullPage').hidden = false;
  setTheme(theme());
  $('#themeToggle').addEventListener('click', () => setTheme(theme() === 'dark' ? 'light' : 'dark'));
}

// ---------------------------------------------------------------------------- receipt chips
function sourceHref(src: string): string {
  if (src.startsWith('receipts/')) return `./${src}`;
  if (src === 'scoreboard.json' || src.endsWith('.ts')) return `${REPO_URL}/blob/main/demo/${src}`;
  if (src === 'README.md' || src === 'package.json') return `${REPO_URL}/blob/main/${src}`;
  return `${REPO_URL}/blob/main/${src}`;
}
function receipts(): void {
  const pop = $('#rcPop');
  let owner: HTMLElement | null = null;
  const close = () => { pop.hidden = true; owner?.setAttribute('aria-expanded', 'false'); owner = null; };
  const open = (el: HTMLElement) => {
    const key = el.dataset.fact!, f = FACTS[key];
    if (!f) return;
    const rows: [string, string | undefined][] = [['machine', f.machine], ['browser', f.browser], ['date', f.date], ['runs', f.runs], ['exact', f.exact]];
    pop.innerHTML = `<p class="v">${esc(factText(key))}</p><dl>${rows.filter(([, v]) => v).map(([k, v]) => `<dt>${k}</dt><dd>${esc(v!)}</dd>`).join('')}`
      + `<dt>source</dt><dd><a href="${esc(sourceHref(f.source))}" target="_blank" rel="noopener">${esc(f.source)}</a></dd></dl>`;
    pop.hidden = false;
    const r = el.getBoundingClientRect(), pw = pop.offsetWidth;
    pop.style.left = `${Math.max(16, Math.min(window.scrollX + r.left, window.scrollX + document.documentElement.clientWidth - pw - 16))}px`;
    pop.style.top = `${window.scrollY + r.bottom + 8}px`;
    owner = el; el.setAttribute('aria-expanded', 'true');
  };
  document.querySelectorAll<HTMLElement>('.rc[data-fact]').forEach((el) => { el.tabIndex = 0; el.setAttribute('role', 'button'); });
  document.addEventListener('click', (e) => {
    const el = (e.target as HTMLElement).closest<HTMLElement>('.rc[data-fact]');
    if (el) { e.preventDefault(); if (owner === el) close(); else open(el); return; }
    if (!(e.target as HTMLElement).closest('#rcPop')) close();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') close();
    const el = (e.target as HTMLElement).closest?.<HTMLElement>('.rc[data-fact]');
    if (el && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); open(el); }
  });
  // Dynamic chips (explainers) get focus and a role when they appear.
  new MutationObserver(() => document.querySelectorAll<HTMLElement>('.rc[data-fact]:not([role])').forEach((el) => { el.tabIndex = 0; el.setAttribute('role', 'button'); }))
    .observe(document.body, { childList: true, subtree: true });
}

// ------------------------------------------------------------------------------------- SDK
const SNIPPET_PLAIN = `import { loadDecoder } from 'youxai-webgpu/decoder';

const engine = await loadDecoder('${DEFAULT_MODEL}');

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain a write-ahead log in two sentences.' }],
  { maxNewTokens: 128 },
)) {
  output.textContent = chunk.text;
}`;
const SNIPPET_TURBO = `import { loadDecoder, decodeEagleModel } from 'youxai-webgpu/decoder';

const engine = await loadDecoder('${DEFAULT_MODEL}');
const bytes = new Uint8Array(await (await fetch('${DEFAULT_DRAFTER}')).arrayBuffer());
engine.attachEagle(decodeEagleModel(bytes), { initialK: ${K}, minK: ${K}, maxK: ${K}, missCooldownThreshold: 1e9, cooldownSteps: 0, reuseHidden: true });
await engine.eagleDrafter?.ready;

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain a write-ahead log in two sentences.' }],
  { maxNewTokens: 128, drafter: 'eagle', draft: ${K} },
)) {
  output.textContent = chunk.text;
}`;
function mountSdk(): void {
  const pre = $('#sdkCode'), tabs = $('#sdkTabs');
  let which: 'plain' | 'turbo' = 'plain';
  const show = () => {
    pre.textContent = which === 'plain' ? SNIPPET_PLAIN : SNIPPET_TURBO;
    tabs.querySelectorAll('button').forEach((b) => b.setAttribute('aria-selected', String((b as HTMLElement).dataset.s === which)));
  };
  tabs.querySelectorAll<HTMLButtonElement>('button').forEach((b) => b.addEventListener('click', () => { which = b.dataset.s as 'plain' | 'turbo'; show(); }));
  $('#sdkCopy').addEventListener('click', () => {
    navigator.clipboard?.writeText(pre.textContent ?? '').then(() => { $('#sdkCopy').textContent = 'Copied'; setTimeout(() => { $('#sdkCopy').textContent = 'Copy'; }, 2000); }, () => {});
  });
  show();
}

// ----------------------------------------------------------------------------------- load
let engine: DecoderEngine | null = null;
let loading: Promise<void> | null = null;
let loadAbort: AbortController | null = null;
let cached = false;
let paramWarn = '';
const MB = 1e6;
const mb = (b: number) => (b / MB >= 100 ? Math.round(b / MB).toLocaleString('en-US') : (b / MB).toFixed(1));

function params(): void {
  const q = new URLSearchParams(location.search);
  const rawModel = q.get('model')?.trim() ?? '';
  const rawDrafter = q.get('drafter')?.trim() ?? '';
  const rawSha = q.get('sha')?.trim() ?? '';
  const warns: string[] = [];
  let model = DEFAULT_MODEL;
  let drafter = DEFAULT_DRAFTER;
  let sha: string = MODEL_CONFIG.drafterSha256;
  let drafterRejected = false;

  if (rawModel) {
    try {
      const u = validateRemoteUrl(rawModel, 'model');
      if (isTrustedWeightHost(u)) model = rawModel;
      else warns.push(`Ignored untrusted ?model= host (${u.host}). Only huggingface.co and localhost are accepted in page URLs; enter custom hosts under Developer options.`);
    } catch {
      warns.push('Ignored invalid ?model= URL parameter.');
    }
  }
  if (rawDrafter) {
    try {
      const u = validateRemoteUrl(rawDrafter, 'drafter');
      if (isTrustedWeightHost(u)) drafter = rawDrafter;
      else { drafterRejected = true; warns.push(`Ignored untrusted ?drafter= host (${u.host}). Only huggingface.co and localhost are accepted in page URLs; enter custom hosts under Developer options.`); }
    } catch {
      drafterRejected = true;
      warns.push('Ignored invalid ?drafter= URL parameter.');
    }
  }
  if (rawSha && !drafterRejected) {
    if (/^[0-9a-f]{64}$/i.test(rawSha)) sha = rawSha.toLowerCase();
    else warns.push('Ignored invalid ?sha= parameter (expected 64 hex characters).');
  }
  if (rawModel || rawDrafter || rawSha) $<HTMLDetailsElement>('#modelPick').open = true;
  $<HTMLInputElement>('#modelUrl').value = model;
  $<HTMLInputElement>('#drafterUrl').value = drafter;
  $<HTMLInputElement>('#drafterSha').value = sha;
  paramWarn = warns.join(' ');
}

async function sha256Hex(data: BufferSource): Promise<string> {
  const h = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(h, (b) => b.toString(16).padStart(2, '0')).join('');
}

type Phase = 'check' | 'weights' | 'drafter' | 'compile';
function phase(name: Phase, state: 'run' | 'ok' | 'fail' | '', note = ''): void {
  const li = $(`#phases [data-ph="${name}"]`);
  li.className = state; $('.ph-note', li).textContent = note;
}
function status(kind: 'info' | 'ok' | 'bad' | 'note', html: string): void {
  const el = $('#loadStatus'); el.className = `status ${kind}`; el.innerHTML = html;
}
function conState(s: 'ready' | 'busy', text: string): void {
  const el = $('#conState'); el.dataset.s = s; el.textContent = text;
}

// The 64 cell meter: network bytes fill in vermilion, bytes read from IndexedDB in ink, so a cached load looks different.
const meterEl = $('#meter');
meterEl.innerHTML = '<i></i>'.repeat(64);
function meterFor(total: () => number) {
  const cells = Array.from(meterEl.querySelectorAll('i'));
  const bytesEl = $('#meterBytes'), rateEl = $('#meterRate');
  let got = 0, disk = 0, rate = 0, lastT = performance.now(), lastB = 0, raf = 0, filled = 0, lastFromDisk = false;
  const tick = () => {
    const now = performance.now(), dt = now - lastT;
    if (dt > 250) { const inst = ((got - lastB) / dt) * 1000; rate = rate ? rate * 0.6 + inst * 0.4 : inst; lastT = now; lastB = got; }
    const T = total();
    const want = T ? Math.min(64, Math.floor((got / T) * 64)) : 0;
    for (; filled < want; filled++) cells[filled]!.className = lastFromDisk ? 'disk' : 'net';
    bytesEl.textContent = T ? `${mb(got)} of ${mb(T)} MB` : got ? `${mb(got)} MB` : '';
    const left = T && rate > 1e5 ? Math.max(0, (T - got) / rate) : NaN;
    rateEl.textContent = rate > 1e4 ? `${(rate / MB).toFixed(1)} MB/s${disk > got / 2 ? ' from this device' : ''}${Number.isFinite(left) && left > 1 ? `, ${Math.ceil(left)} s left` : ''}` : '';
    raf = requestAnimationFrame(tick);
  };
  raf = requestAnimationFrame(tick);
  return {
    add: (n: number, fromDisk: boolean) => { got += n; lastFromDisk = fromDisk; if (fromDisk) disk += n; },
    reset: () => { got = 0; disk = 0; rate = 0; lastB = 0; filled = 0; lastT = performance.now(); cells.forEach((c) => { c.className = ''; }); },
    stop: () => { cancelAnimationFrame(raf); rateEl.textContent = ''; },
  };
}

async function showCacheState(): Promise<void> {
  const base = $<HTMLInputElement>('#modelUrl').value.replace(/\/+$/, '');
  const mark = await modelMark(base);
  cached = !!mark;
  const chip = $('#cacheChip');
  chip.hidden = !mark;
  if (mark) chip.textContent = `stored on this device, ${mb(mark.bytes)} MB`;
  if (!engine) {
    $('#load .key-l').textContent = mark ? 'Load from this device' : 'Load model';
    $('#loadSub').textContent = mark ? 'no download' : COPY.download;
  }
  keys();
}

async function load(): Promise<void> {
  if (engine) return;
  if (loading) return loading;
  loading = doLoad().finally(() => { loading = null; loadAbort = null; keys(); });
  keys();
  return loading;
}

function handleDeviceLost(reason: string): void {
  if (engine) { try { engine.dispose(); } catch { /* already gone */ } engine = null; }
  pg.reset();
  $('#console').hidden = true;
  $('#bay').hidden = false;
  const btn = $<HTMLButtonElement>('#load');
  btn.disabled = false;
  $('#load .key-l').textContent = 'Reload model';
  status('bad', `<b>The GPU device was lost${reason ? ` (${esc(reason)})` : ''}.</b><span>Press Reload model to start again${cached ? ' from this device' : ''}.</span>`);
  keys();
}

async function doLoad(): Promise<void> {
  const btn = $<HTMLButtonElement>('#load');
  const ac = new AbortController();
  loadAbort = ac;
  btn.disabled = false;
  $('#load .key-l').textContent = 'Cancel';
  (['check', 'weights', 'drafter', 'compile'] as Phase[]).forEach((p) => phase(p, ''));
  status('info', 'Checking the weight host...');
  const base = $<HTMLInputElement>('#modelUrl').value.trim().replace(/\/+$/, '');
  const drafterUrl = $<HTMLInputElement>('#drafterUrl').value.trim();
  let weightsTotal = 0, drafterTotal = 0, stage: 'weights' | 'drafter' = 'weights';
  const meter = meterFor(() => (stage === 'weights' ? weightsTotal : drafterTotal));
  const [room, mark, idb] = await Promise.all([freeBytes(), modelMark(base), cacheAvailable()]);
  // A model already marked cached reads from IndexedDB whatever the quota says. A fresh download only writes a copy when there's room.
  const useCache = idb && (!!mark || room > 1.3e9);
  try { if (useCache && !mark) await navigator.storage?.persist?.(); } catch { /* optional */ }
  const net = cachingFetch((n, fromDisk) => meter.add(n, fromDisk), useCache);
  const abortable: typeof fetch = (input, init) => net.fetch(input, { ...init, signal: init?.signal ?? ac.signal });
  const get = skipAbsent(base, ABSENT[base] ?? [], abortable);
  let current: Phase = 'check';
  let eng: DecoderEngine | null = null;
  let ready = '';
  const t0 = performance.now();
  try {
    phase('check', 'run');
    const modelU = validateRemoteUrl(base, 'model');
    const drafterU = validateRemoteUrl(drafterUrl, 'drafter');
    const customHosts = [modelU, drafterU].filter((u) => !isTrustedWeightHost(u)).map((u) => u.host);
    if (customHosts.length) {
      status('note', `<b>Loading from custom host (${esc([...new Set(customHosts)].join(', '))}).</b><span>Verify you trust this URL before continuing.</span>`);
    }
    const [cfg, drafterLen] = await Promise.all([checkModel(base, get, ac.signal), checkDrafter(drafterUrl, ac.signal)]);
    phase('check', 'ok', cfg.arch);

    current = 'weights'; phase('weights', 'run'); meter.reset();
    status('info', mark && useCache ? 'Reading the weights from IndexedDB into the GPU.'
      : useCache ? 'Streaming weights to the GPU. A copy stays in IndexedDB for your next visit.'
      : idb ? 'Streaming weights to the GPU. This browser doesn\'t have room to keep a copy, so the next visit downloads them again.'
      : 'Streaming weights to the GPU. IndexedDB is off in this window (private browsing or blocked site data), so the next visit downloads them again.');
    eng = await loadDecoder(base, {
      maxContext: 4096, prefillChunk: 512, fetch: get,
      onProgress: (p) => { if (p.total) weightsTotal = p.total; },
    });
    if (ac.signal.aborted) throw new DOMException('Download cancelled', 'AbortError');
    const fromDisk = net.stats.fromDisk > net.stats.fromNet;
    phase('weights', 'ok', `${mb(weightsTotal)} MB${fromDisk ? ', from this device' : ''}`);

    current = 'drafter'; stage = 'drafter'; meter.reset(); drafterTotal = Number.isFinite(drafterLen) ? drafterLen : MODEL_CONFIG.drafterBytes;
    phase('drafter', 'run');
    status('info', 'Fetching the drafter and checking its SHA-256...');
    const res = await abortable(drafterUrl);
    if (!res.ok) throw new LoadError(`The drafter host answered HTTP ${res.status}.`, 'Check the drafter URL under Developer options.');
    const bytes = await readWithProgress(res, (_l, t) => { if (Number.isFinite(t)) drafterTotal = t; }, ac.signal);
    const want = $<HTMLInputElement>('#drafterSha').value.trim().toLowerCase();
    const got = await sha256Hex(bytes);
    if (got !== want) throw Error(`drafter SHA-256 mismatch: got ${got}, expected ${want}`);
    eng.attachEagle(decodeEagleModel(bytes), { initialK: K, minK: K, maxK: K, missCooldownThreshold: 1e9, cooldownSteps: 0, reuseHidden: true });
    await eng.eagleDrafter?.ready;
    phase('drafter', 'ok', `${got.slice(0, 8)} verified`);

    current = 'compile'; phase('compile', 'run'); meter.stop();
    btn.disabled = true;
    status('info', 'Compiling WGSL kernels...');
    await eng.warmup();
    if (ac.signal.aborted) throw new DOMException('Download cancelled', 'AbortError');
    phase('compile', 'ok');
    engine = eng;
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    ready = `Ready in ${secs} s. Drafter SHA-256 verified (<code>${got.slice(0, 12)}</code>)${fromDisk ? ', weights read from this device.' : '.'}`;
    status('ok', ready);
    $('#bay').hidden = true;
    $('#console').hidden = false;
    conState('ready', 'Ready');
    pg.ready(eng, { modelId: modelIdOf(base), drafterSha: got });
    pg.tab('chat');
  } catch (e) {
    if (eng && eng !== engine) { try { eng.dispose(); } catch { /* device already lost */ } }
    meter.stop();
    const cancelled = ac.signal.aborted || (e instanceof DOMException && e.name === 'AbortError');
    phase(current, cancelled ? '' : 'fail');
    const { msg, hint } = explain(e);
    status(cancelled ? 'info' : 'bad', `<b>${esc(msg)}</b><span>${esc(hint)}</span>`);
    btn.disabled = false; $('#load .key-l').textContent = cancelled ? (cached ? 'Load from this device' : 'Load model') : 'Retry';
    return;
  }
  if (!useCache) return;
  await net.settled();
  const kept = !net.stats.writeFailed && await markModel(base, weightsTotal);
  if (kept) { await showCacheState(); return; }
  status('note', `${ready}<span>The copy for your next visit didn't fit in IndexedDB (storage full, or the browser refused it), so the next visit downloads the weights again.</span>`);
}

/** "owner/repo" for a Hugging Face base URL, otherwise the URL itself. */
function modelIdOf(base: string): string {
  const m = /huggingface\.co\/([^/]+\/[^/]+)/.exec(base);
  return m ? m[1]! : base === DEFAULT_MODEL ? MODEL_CONFIG.repo : base.includes(MODEL_CONFIG.weightsName) ? MODEL_CONFIG.repo : base;
}

// ----------------------------------------------------------------------------------- keys
type State = 'rest' | 'probing' | 'probed' | 'loading' | 'ready';
let hw: HW | null = null;
let probe: Extract<ProbeResult, { ok: true }> | null = null;
let probeAbort: AbortController | null = null;
let probeSheet: ReturnType<typeof mountShareSheet> | null = null;

function state(): State {
  if (engine) return 'ready';
  if (loading) return 'loading';
  if (probeAbort) return 'probing';
  return probe ? 'probed' : 'rest';
}

type KeyDef = { label: string; legend?: string; act: () => void; disabled?: boolean } | null;
function setKey(el: HTMLButtonElement, d: KeyDef): void {
  el.hidden = !d;
  if (!d) return;
  $('.key-l', el).textContent = d.label;
  const s = el.querySelector<HTMLElement>('.key-s');
  if (s) { s.hidden = !d.legend; if (d.legend) s.textContent = d.legend; }
  el.disabled = !!d.disabled;
  el.onclick = d.act;
}

const TEST: KeyDef = { label: 'Test your GPU in 10 s', legend: `${factText('probe.download')} download. Works in any WebGPU browser.`, act: () => { void startProbe(); } };
const openPlayground = () => { go('#playground'); if (engine) setTimeout(() => pg.focus(), 450); };

function keys(): void {
  if (!hw) return;
  const a = $<HTMLButtonElement>('#keyA'), b = $<HTMLButtonElement>('#keyB'), note = $('#keyNote');
  const s = state();
  note.hidden = true;
  let A: KeyDef, B: KeyDef;
  if (!hw.webgpu || !hw.adapterOk) {
    A = { label: 'Watch the recorded race', legend: 'Three engines on one Apple M1', act: () => go('#shootout') };
    B = null;
  } else if (s === 'probing') {
    A = { label: 'Stop', legend: 'Nothing is downloaded', act: () => probeAbort?.abort('stopped') };
    B = { label: 'Launch Qwen3.5-2B', legend: `${COPY.download} once, then it loads from this device.`, act: () => {}, disabled: true };
  } else if (s === 'ready' || s === 'loading') {
    A = { label: 'Open playground', legend: s === 'loading' ? 'Loading now' : 'The model is loaded in this tab', act: openPlayground };
    B = { ...TEST! };
  } else if (cached && hw.ok) {
    A = { label: 'Open playground', legend: 'Loads from this device', act: () => { go('#playground'); void load(); } };
    B = { ...TEST! };
  } else if (s === 'probed') {
    A = hw.ok
      ? { label: 'Launch Qwen3.5-2B', legend: `${COPY.download} once, then it loads from this device.`, act: () => go('#playground') }
      : { label: 'Copy card', legend: 'PNG to the clipboard', act: () => { $('#yourCard').scrollIntoView({ behavior: smooth(), block: 'center' }); document.querySelector<HTMLButtonElement>('#probeShare [data-a="copy"]')?.click(); } };
    B = { label: 'Test again', legend: '10 seconds, no download', act: () => { void startProbe(); } };
  } else {
    A = { ...TEST! };
    B = hw.ok ? { label: 'Launch Qwen3.5-2B', legend: `${COPY.download} once, then it loads from this device.`, act: () => go('#playground') }
      : { label: 'Copy link', legend: 'Open this page on a laptop', act: () => { void navigator.clipboard?.writeText(location.href.split('#')[0]!).then(() => { $('#keyB .key-l').textContent = 'Link copied'; }, () => {}); } };
    if (!hw.ok) { note.hidden = false; note.textContent = 'Qwen3.5-2B needs 32-lane WebGPU subgroups, and this GPU doesn\'t have them. Apple Silicon and NVIDIA work today in desktop Chrome or Edge.'; }
  }
  setKey(a, A); setKey(b, B);
  $('.breath', a).hidden = s !== 'rest';
  const dk = $<HTMLButtonElement>('#dockKey');
  if (A) { $('.key-l', dk).textContent = A.label; dk.onclick = A.act; dk.disabled = !!A.disabled; }
}

// ---------------------------------------------------------------------------------- probe
async function startProbe(): Promise<void> {
  if (!hw || probeAbort || loading) return;
  if (!$('#top').contains(document.activeElement) || window.scrollY > 200) $('#top').scrollIntoView({ behavior: smooth(), block: 'start' });
  probeAbort = new AbortController();
  const ac = probeAbort;
  keys();
  const onVis = () => { if (document.hidden) ac.abort('hidden'); };
  document.addEventListener('visibilitychange', onVis);
  const t0 = performance.now();
  hero.probing('adapter', 'Checking the adapter');
  const timer = setInterval(() => hero.tick(performance.now() - t0), 200);
  let r: ProbeResult;
  try {
    r = await runProbe((s, text) => hero.probing(s, text), (g) => hero.value(g), ac.signal, { phone: hw.phone });
  } catch (e) {
    r = { ok: false, reason: 'error', message: e instanceof Error ? e.message : String(e) };
  } finally {
    clearInterval(timer);
    document.removeEventListener('visibilitychange', onVis);
    probeAbort = null;
  }
  if (r.ok) {
    probe = r;
    hero.tick(1e9);
    hero.probed(r, hw);
    saveProbe(r);
    showProbeCard(r, 'tab');
    lastProbePill(null);
  } else {
    hero.failed(r.message);
  }
  keys();
}

// The latest probe stays on this device, so a returning visitor sees their last reading and can post or submit it
// without testing again. Stored as the probe result plus the adapter string and a timestamp.
type OkProbe = Extract<ProbeResult, { ok: true }>;
type SavedProbe = OkProbe & { adapter: string; at: number };
const PROBE_KEY = 'yx-probe';

function saveProbe(r: OkProbe): void {
  if (!hw) return;
  try { localStorage.setItem(PROBE_KEY, JSON.stringify({ ...r, adapter: hw.name, at: Date.now() } satisfies SavedProbe)); } catch { /* private mode */ }
}

function loadProbe(): SavedProbe | null {
  try {
    const x = JSON.parse(localStorage.getItem(PROBE_KEY) ?? 'null') as Partial<SavedProbe> | null;
    if (!x || x.ok !== true || !Number.isFinite(x.streamGBs) || !Number.isFinite(x.computeGFlops) || !x.knownAnswer?.pass) return null;
    if (typeof x.date !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(x.date)) return null;
    return { ...x, adapter: typeof x.adapter === 'string' ? x.adapter : '', at: Number(x.at) || 0, proj: x.proj ?? null } as SavedProbe;
  } catch { return null; }
}

function agoText(at: number): string {
  const d = Math.floor((Date.now() - at) / 864e5);
  return !at ? '' : d <= 0 ? 'today' : d === 1 ? 'yesterday' : d < 30 ? `${d} days ago` : 'a while ago';
}

/** The returning visitor pill under the hero keys. Hidden once this tab measures its own probe. */
function lastProbePill(saved: SavedProbe | null): void {
  const el = $('#lastProbe');
  if (!saved || probe || probeAbort) { el.hidden = true; return; }
  el.hidden = false;
  const when = agoText(saved.at);
  $('#lastProbeText', el).textContent = `Last test on this device${when ? `, ${when}` : ''}: ${num(saved.streamGBs)} GB/s, ${num(saved.computeGFlops, 0)} GFLOPS.`;
  $('#lastProbeRun', el).onclick = () => { void startProbe(); };
  $('#lastProbeCard', el).onclick = () => { showProbeCard(saved, 'saved'); $('#yourCard').scrollIntoView({ behavior: smooth(), block: 'start' }); };
}

function liveProbe(r: OkProbe, gpu: string, from: LiveProbe['from']): LiveProbe | null {
  if (!hw) return null;
  return {
    gpu, adapter: hw.name, vendor: hw.vendor, arch: hw.arch, os: hw.os, browser: hw.browser,
    streamGBs: r.streamGBs, computeGFlops: r.computeGFlops, bufferMiB: r.bufferMiB, knownAnswerRows: r.knownAnswer.rows,
    f16: hw.f16, subgroups: hw.sgText, qwen35: hw.ok, projection: r.proj, date: r.date, from,
  };
}

function showProbeCard(r: OkProbe, from: LiveProbe['from']): void {
  if (!hw) return;
  const h = hw;
  const first = liveProbe(r, h.name, from);
  if (first) scoreboard.probe(first);
  $('#yourCard').hidden = false;
  $('#cardLede').textContent = from === 'saved'
    ? `Your last 10 second test on this device, from ${r.date}. Run it again any time, or launch the model to get a measured tok/s number with a SHA-256 check.`
    : r.proj
      ? `This is a projection from a 10 second kernel test, an ${projBasis(r.proj.points)}. Launch the model to get a measured number with a SHA-256 check.`
      : 'A 10 second kernel test with a known answer check. Launch the model to get a measured tok/s number with a SHA-256 check.';
  probeSheet = mountShareSheet($('#probeShare'), (gpu) => {
    const lp = liveProbe(r, gpu, from)!;
    const card: CardData = {
      kind: 'probe', gpu, browser: h.browser, os: h.os, streamGBs: r.streamGBs, computeGFlops: r.computeGFlops,
      projLo: r.proj?.lo ?? null, projHi: r.proj?.hi ?? null, projPoints: r.proj?.points ?? null,
      caps: { webgpu: true, f16: h.f16, sg32: h.sg32 === true, maxBufferMiB: h.maxBufferMiB }, date: r.date,
    };
    return { card, text: probeText(gpu, r.streamGBs, r.proj?.mid ?? null, r.proj?.points ?? null), json: probePayloadOf(lp), issue: probeIssueUrl(lp), issueLabel: 'Submit probe to scoreboard' };
  });
  void probeSheet;
}

// ----------------------------------------------------------------------------------- boot
chrome();
receipts();
const hero = mountHero();
hero.rest();
mountShootout();
mountMatrix();
mountRewind();
mountDrift();
mountSdk();
params();

const scoreboard = mountScoreboard();
const pg = mountPlayground({
  onVerified: (run) => { scoreboard.live(run); hero.verified(run); },
  onBusy: (busy) => conState(busy ? 'busy' : 'ready', busy ? 'Generating' : 'Ready'),
  onDeviceLost: handleDeviceLost,
  theme,
});

document.addEventListener('click', (e) => {
  const a = (e.target as HTMLElement).closest<HTMLAnchorElement>('[data-go]');
  if (!a) return;
  e.preventDefault();
  go('#playground');
  if (engine) pg.tab(a.dataset.go as 'chat' | 'race');
});

// Mobile: once the hero keys scroll away, dock the current action to the bottom of the screen.
const dock = $('#dock');
new IntersectionObserver(([e]) => {
  const show = !!e && !e.isIntersecting && e.boundingClientRect.top < 0 && innerWidth < 1080;
  dock.hidden = !show; document.body.classList.toggle('docked', show);
}).observe($('#keys'));

void showCacheState();
$<HTMLInputElement>('#modelUrl').addEventListener('change', () => { void showCacheState(); });
$('#clearCache').addEventListener('click', async () => {
  try {
    await clearCache(); await showCacheState();
    status('info', 'Cached weights cleared. The next load downloads them again.');
  } catch {
    status('bad', '<b>Could not clear cached weights.</b><span>Browser storage may be blocked in this window.</span>');
  }
});

hw = await detect();
initGpuName(hw.adapterOk ? hw.name : '', hw.vendor);
hero.status(hw);
pg.hardware(hw);
scoreboard.hardware(hw);
keys();
const stored = hw.webgpu && hw.adapterOk ? loadProbe() : null;
// A probe saved on another adapter (an external GPU unplugged, say) isn't this GPU's reading.
const savedProbe = stored && (!stored.adapter || stored.adapter === hw.name) ? stored : null;
if (savedProbe) {
  const lp = liveProbe(savedProbe, hw.name, 'saved');
  if (lp) scoreboard.probe(lp);
  lastProbePill(savedProbe);
}
document.addEventListener('click', (e) => {
  if (!(e.target as HTMLElement).closest('[data-probe-card]')) return;
  e.preventDefault();
  const r = probe ?? savedProbe;
  if (r) { showProbeCard(r, probe ? 'tab' : 'saved'); $('#yourCard').scrollIntoView({ behavior: smooth(), block: 'start' }); }
});
if (hw.ok) {
  if (paramWarn) status('note', `<b>URL parameter ignored.</b><span>${esc(paramWarn)}</span>`);
  $('#load').addEventListener('click', () => {
    if (loadAbort) { loadAbort.abort('cancelled'); return; }
    void load();
  });
} else {
  status('bad', `<b>${esc(hw.why)}</b><span>${esc(hw.hint ?? SUBGROUP_HINT)}</span>`);
  $<HTMLButtonElement>('#load').disabled = true;
}
