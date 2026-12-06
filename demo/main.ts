// SPDX-License-Identifier: Apache-2.0
// YouxAI WebGPU playground. The opening stage replays the recorded three engine shootout; Launch loads
// Qwen3.5-2B and its EAGL1 drafter into this tab for a local chat and a SHA-256 exactness race.
// Without WebGPU + shader-f16 the page still shows every recorded receipt.
import { loadDecoder, decodeEagleModel, type DecoderEngine } from '../src/decoder';
import { BRAND, REPO_URL, repoPath } from './config';
import { mountField } from './field';
import { mountVelocity } from './velocity';
import { mountShootout } from './shootoutView';
import { mountRewind, mountDrift } from './viz';
import { mountPlayground, type Probe } from './playground';
import { checkModel, checkDrafter, readWithProgress, explain, skipAbsent, LoadError, SUBGROUP_HINT } from './loader';
import { cachingFetch, markModel, modelMark, clearCache, freeBytes, cacheAvailable } from './weightCache';
import { mountScoreboard } from './scoreboard';

// Default weights: the zero-LoRA clean base export `qwen3.5-2b-g32-d8-v140k-broad` (GPTQ 4-bit g32 on a broad public corpus,
// int8 down_proj, 140,189 of Qwen3.5's 248,320 vocabulary rows). This Hugging Face repo is uploaded right before the
// public push; until then, point ?model= at a local copy of the folder.
//   model.safetensors  1,086,869,400 B (1.09 GB)  SHA-256 b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535
//   tokenizer.json        12,807,982 B (12.8 MB, full; the compacted 140K tokenizer is 3,948,245 B, 3.95 MB)
//   drafter               27,190,992 B (27.2 MB)  qwen35-2b-eagle-w12a-v8k.eagl1
export const MODEL_CONFIG = {
  repo: 'Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU',
  weightsSha256: 'b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535',
  weightsBytes: 1_086_869_400,
  drafterRepo: 'Ar5en1c/qwen35-2b-eagle-w12a-v8k',
  drafterFile: 'qwen35-2b-eagle-w12a-v8k.eagl1',
  drafterSha256: '81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3',
  drafterBytes: 27_190_992,
  vocabKept: 140_189,
  vocabFull: 248_320,
} as const;
const DEFAULT_MODEL_REPO = MODEL_CONFIG.repo;
const DEFAULT_MODEL = `https://huggingface.co/${DEFAULT_MODEL_REPO}/resolve/main`;
const DEFAULT_DRAFTER = `https://huggingface.co/${MODEL_CONFIG.drafterRepo}/resolve/main/${MODEL_CONFIG.drafterFile}`;
const DRAFTER_SHA256 = MODEL_CONFIG.drafterSha256;
const K = 2;
// Optional files the tokenizer probes that the default weight repo doesn't publish. Answering them here keeps a
// 404 out of the console on every load; any other base URL is probed as usual.
const ABSENT: Record<string, readonly string[]> = { [DEFAULT_MODEL]: ['generation_config.json'] };

const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document) => root.querySelector(sel) as T;
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
const smooth = () => (matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth') as ScrollBehavior;

// ---------------------------------------------------------------------------------- chrome
function theme(): 'dark' | 'light' { return document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'; }
function setTheme(t: 'dark' | 'light'): void {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('yx-theme', t); } catch { /* private mode */ }
  $('#themeToggle').setAttribute('aria-label', `Switch to ${t === 'dark' ? 'light' : 'dark'} theme`);
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', t === 'dark' ? '#090a0d' : '#f4f3ef');
}

function chrome(): void {
  document.querySelectorAll<HTMLElement>('[data-brand]').forEach((el) => { el.textContent = BRAND; });
  document.querySelectorAll<HTMLAnchorElement>('a[data-repo]').forEach((a) => { a.href = REPO_URL; });
  document.querySelectorAll<HTMLAnchorElement>('a[data-repo-path]').forEach((a) => { a.href = repoPath(a.dataset.repoPath!); });
  setTheme(theme());
  $('#themeToggle').addEventListener('click', () => setTheme(theme() === 'dark' ? 'light' : 'dark'));
  const els = document.querySelectorAll<HTMLElement>('.reveal');
  if (!document.documentElement.classList.contains('motion') || !('IntersectionObserver' in window)) { els.forEach((el) => el.classList.add('in')); return; }
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } }), { rootMargin: '0px 0px -6% 0px', threshold: 0.02 });
  els.forEach((el) => io.observe(el));
}

// ---------------------------------------------------------------------------------- probe
async function probe(): Promise<Probe> {
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  const base: Probe = { ok: false, why: '', webgpu: !!gpu, f16: null, adapter: 'none', vendor: '', arch: '-' };
  if (!gpu) return { ...base, why: 'This browser has no WebGPU.' };
  let adapter: GPUAdapter | null = null;
  try { adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch { adapter = null; }
  if (!adapter) return { ...base, why: 'WebGPU is present but no GPU adapter was granted.' };
  const info = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
  // Chrome often reports only a vendor and an architecture ("nvidia", "blackwell"), so build the best name it allows.
  const VENDOR: Record<string, string> = { nvidia: 'NVIDIA', amd: 'AMD', intel: 'Intel', apple: 'Apple', qualcomm: 'Qualcomm', arm: 'Arm' };
  const v = info?.vendor ? (VENDOR[info.vendor.toLowerCase()] ?? info.vendor) : '';
  const d = info?.description || info?.device || '';
  const name = (d ? (v && !d.toLowerCase().includes(v.toLowerCase()) ? `${v} ${d}` : d) : [v, info?.architecture].filter(Boolean).join(' ')) || 'GPU (name hidden)';
  const out = { ...base, adapter: name, vendor: info?.vendor ?? '', arch: info?.architecture || '-', f16: adapter.features.has('shader-f16') };
  if (!out.f16) return { ...out, why: 'This GPU adapter has no shader-f16, which the engine needs.' };
  // Safari and every iOS browser (all WebKit) aren't verified with the hybrid kernels yet, so say so before any download.
  const ua = navigator.userAgent;
  if (/iPhone|iPad|iPod/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1) || (/Safari\//.test(ua) && !/Chrome\/|Chromium\/|Edg\/|Firefox\//.test(ua))) {
    return { ...out, why: 'Safari and iOS aren\'t supported for Qwen3.5 yet.', hint: SUBGROUP_HINT };
  }
  // Hybrid Qwen3.5 needs 32-lane subgroups. Catch the clear misses here, before a 1 GB download; the engine still runs
  // its known answer subgroup test at load for adapters that pass this check.
  if (!adapter.features.has('subgroups')) return { ...out, why: 'This GPU adapter has no WebGPU subgroups, which the hybrid Qwen3.5 kernels need.', hint: SUBGROUP_HINT };
  const sg = info as (GPUAdapterInfo & { subgroupMinSize?: number; subgroupMaxSize?: number }) | undefined;
  if (sg?.subgroupMinSize && sg.subgroupMaxSize && (sg.subgroupMinSize > 32 || sg.subgroupMaxSize < 32)) {
    return { ...out, why: `This GPU runs ${sg.subgroupMinSize === sg.subgroupMaxSize ? sg.subgroupMinSize : `${sg.subgroupMinSize} to ${sg.subgroupMaxSize}`}-lane subgroups, and the hybrid Qwen3.5 kernels need 32.`, hint: SUBGROUP_HINT };
  }
  return { ...out, ok: true, why: 'WebGPU with shader-f16 and subgroups is ready.' };
}

// ----------------------------------------------------------------------------------- load
let engine: DecoderEngine | null = null;
let loading: Promise<void> | null = null;
const MB = 1e6;
const mb = (b: number) => (b / MB >= 100 ? Math.round(b / MB).toLocaleString() : (b / MB).toFixed(1));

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

type Phase = 'check' | 'weights' | 'drafter' | 'compile';
function phase(name: Phase, state: 'run' | 'ok' | 'fail' | '', note = ''): void {
  const li = $(`#phases [data-ph="${name}"]`);
  li.className = state; $('.ph-note', li).textContent = note;
}
function status(kind: 'info' | 'ok' | 'bad' | 'note', html: string): void {
  const el = $('#loadStatus'); el.className = `status ${kind}`; el.innerHTML = html;
}
function conState(s: 'idle' | 'load' | 'ready' | 'fail' | 'busy', text: string): void {
  const el = $('#conState'); el.dataset.s = s; el.textContent = text;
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
  const base = $<HTMLInputElement>('#modelUrl').value.replace(/\/+$/, '');
  const mark = await modelMark(base);
  const chip = $('#cacheChip');
  chip.hidden = !mark;
  if (mark) chip.textContent = `Cached in IndexedDB · ${mb(mark.bytes)} MB`;
  if (engine) return;
  setLaunch(mark ? 'Launch Instant' : 'Launch Playground', mark ? 'Cached' : '1.13 GB');
  $('#load .bl-main').textContent = mark ? 'Load from cache' : 'Load model';
  $('#load .bl-sub').textContent = mark ? 'Cached' : '1.13 GB';
}

function setLaunch(main: string, sub: string): void {
  $('#launch .bl-main').textContent = main; $('#launch .bl-sub').textContent = sub;
}

async function load(): Promise<void> {
  if (engine) return;
  if (loading) return loading;
  loading = doLoad().finally(() => { loading = null; });
  return loading;
}

async function doLoad(): Promise<void> {
  const btn = $<HTMLButtonElement>('#load'), meterEl = $('#meter');
  btn.disabled = true; $<HTMLButtonElement>('#launch').disabled = true; meterEl.hidden = true;
  setLaunch('Loading', '...');
  conState('load', 'Loading');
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
  const get = skipAbsent(base, ABSENT[base] ?? [], net.fetch);
  let current: Phase = 'check';
  let eng: DecoderEngine | null = null;
  let ready = '';
  const t0 = performance.now();
  try {
    // 1. Both hosts answer before any big download starts.
    phase('check', 'run');
    const [cfg, drafterLen] = await Promise.all([checkModel(base, get), checkDrafter(drafterUrl)]);
    phase('check', 'ok', cfg.arch);

    // 2. Weights, streamed straight into GPU buffers.
    current = 'weights'; phase('weights', 'run'); meterEl.hidden = false; meter.reset();
    status('info', mark && useCache ? 'Reading the weights from IndexedDB into the GPU.'
      : useCache ? 'Streaming weights to the GPU. A copy stays in IndexedDB for your next visit.'
      : idb ? 'Streaming weights to the GPU. This browser doesn\'t have room to keep a copy, so the next visit downloads them again.'
      : 'Streaming weights to the GPU. IndexedDB is off in this window (private browsing or blocked site data), so the next visit downloads them again.');
    eng = await loadDecoder(base, {
      maxContext: 4096, prefillChunk: 512, fetch: get,
      onProgress: (p) => { if (p.total) weightsTotal = p.total; },
    });
    const fromDisk = net.stats.fromDisk > net.stats.fromNet;
    phase('weights', 'ok', `${mb(weightsTotal)} MB${fromDisk ? ' · IndexedDB' : ''}`);

    // 3. Drafter, checked against its SHA-256 before it touches the engine.
    current = 'drafter'; stage = 'drafter'; meter.reset(); drafterTotal = Number.isFinite(drafterLen) ? drafterLen : 27_190_992;
    phase('drafter', 'run');
    status('info', 'Fetching the drafter and checking its SHA-256...');
    const res = await net.fetch(drafterUrl);
    if (!res.ok) throw new LoadError(`The drafter host answered HTTP ${res.status}.`, 'Check the drafter URL under Model.');
    const bytes = await readWithProgress(res, (_l, t) => { if (Number.isFinite(t)) drafterTotal = t; });
    const want = $<HTMLInputElement>('#drafterSha').value.trim().toLowerCase();
    const got = await sha256Hex(bytes);
    if (got !== want) throw Error(`drafter SHA-256 mismatch: got ${got}, expected ${want}`);
    eng.attachEagle(decodeEagleModel(bytes), { initialK: K, minK: K, maxK: K, missCooldownThreshold: 1e9, cooldownSteps: 0, reuseHidden: true });
    await eng.eagleDrafter?.ready;
    phase('drafter', 'ok', `${got.slice(0, 8)} verified`);

    // 4. Kernels.
    current = 'compile'; phase('compile', 'run'); meter.stop(); meterEl.hidden = true;
    status('info', 'Compiling WGSL kernels...');
    await eng.warmup();
    phase('compile', 'ok');
    engine = eng;
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    ready = `Ready in ${secs} s. Drafter SHA-256 verified (<code>${got.slice(0, 12)}...</code>)${fromDisk ? ', weights read from IndexedDB.' : '.'}`;
    status('ok', ready);
    conState('ready', `Ready · ${secs} s`);
    setLaunch('Open Playground', 'Ready');
    $<HTMLButtonElement>('#launch').disabled = false;
    document.body.classList.add('loaded');
    pg.ready(eng, { modelId: modelIdOf(base), drafterSha: got });
  } catch (e) {
    // Weights already on the GPU (about 1 GB) go with the engine: free them so Retry doesn't stack a second copy.
    if (eng && eng !== engine) { try { eng.dispose(); } catch { /* device already lost */ } }
    meter.stop(); meterEl.hidden = true;
    phase(current, 'fail');
    const { msg, hint } = explain(e);
    status('bad', `<b>${esc(msg)}</b><span>${esc(hint)}</span>`);
    conState('fail', 'Load failed');
    btn.disabled = false; $('#load .bl-main').textContent = 'Retry';
    $<HTMLButtonElement>('#launch').disabled = false; setLaunch('Retry Launch', '1.13 GB');
    return;
  }
  // The engine is live. Now find out whether the IndexedDB copy actually landed, and say so if it didn't.
  if (!useCache) return;
  await net.settled();
  const kept = !net.stats.writeFailed && await markModel(base, weightsTotal);
  if (kept) { await showCacheState(); return; }
  status('note', `${ready}<span>The copy for your next visit didn't fit in IndexedDB (storage full, or the browser refused it), so the next visit downloads the weights again.</span>`);
}

/** "owner/repo" for a Hugging Face base URL, otherwise the URL itself. */
function modelIdOf(base: string): string {
  const m = /huggingface\.co\/([^/]+\/[^/]+)/.exec(base);
  return m ? m[1]! : base;
}

// ----------------------------------------------------------------------------------- boot
chrome();
const field = mountField($<HTMLCanvasElement>('#field'));
let stageRate = 0, chatRate = 0;
const pushRate = () => field.velocity(Math.max(stageRate, chatRate));
const stage = mountVelocity($('#vstage'), (r) => { stageRate = r; pushRate(); });
mountShootout();
mountRewind();
mountDrift();
params();

const scoreboard = mountScoreboard();
const pg = mountPlayground({
  onRate: (r) => { chatRate = r; pushRate(); },
  onVerified: (run) => scoreboard.live(run),
  onBusy: (busy) => { stage.pause(busy); conState(busy ? 'busy' : 'ready', busy ? 'Generating' : 'Ready'); },
  theme,
});

function goPlayground(tab?: 'chat' | 'race'): void {
  if (tab) pg.tab(tab);
  $('#playground').scrollIntoView({ behavior: smooth(), block: 'start' });
}
document.querySelectorAll<HTMLAnchorElement>('[data-go]').forEach((a) => a.addEventListener('click', (e) => {
  e.preventDefault();
  const tab = a.dataset.go as 'chat' | 'race';
  goPlayground(tab);
  history.replaceState(null, '', `${location.search}#${tab === 'race' ? 'verify' : 'playground'}`);
}));
if (location.hash === '#verify') requestAnimationFrame(() => goPlayground('race'));

void showCacheState();
$<HTMLInputElement>('#modelUrl').addEventListener('change', () => { void showCacheState(); });
$('#clearCache').addEventListener('click', async () => {
  await clearCache(); await showCacheState();
  status('info', 'Cached weights cleared. The next load downloads them again.');
});

const pr = await probe();
pg.hardware(pr);
scoreboard.hardware(pr);
const probeEl = $('#probe');
$('.pl-t', probeEl).textContent = pr.ok ? `${pr.why} ${pr.adapter}.` : `${pr.why} The recorded race and receipts still work.`;
probeEl.dataset.s = pr.ok ? 'ok' : 'warn';
$('#conDev').textContent = pr.ok ? pr.adapter : 'No usable WebGPU adapter';
if (pr.ok) {
  $('#launch').addEventListener('click', () => {
    goPlayground('chat');
    if (engine) setTimeout(() => pg.focus(), 450); else void load();
  });
  $('#load').addEventListener('click', () => { void load(); });
} else {
  status('bad', `<b>${esc(pr.why)}</b><span>${esc(pr.hint ?? 'The playground needs desktop Chrome or Edge 121+ with WebGPU, shader-f16 and 32-lane subgroups (Apple Silicon or NVIDIA today). The recorded Apple M1 race above uses the receipt numbers.')}</span>`);
  conState('fail', 'Unavailable');
  $<HTMLButtonElement>('#load').disabled = true;
  setLaunch('Needs WebGPU', 'See below');
  $('#launch').addEventListener('click', () => goPlayground('chat'));
}
