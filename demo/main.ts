// SPDX-License-Identifier: Apache-2.0
// Draft race demo: plain greedy decode vs EAGL1 speculative decode on Qwen3.5-2B, both in this tab.
// Without WebGPU + shader-f16 the page still shows the recorded M1 receipts and their replay.
import { loadDecoder, decodeEagleModel, type DecoderEngine } from '../src/decoder';
import { RECEIPTS } from './receipts';
import { BRAND, PRODUCT, REPO_URL, repoPath } from './config';
import { mountStage, type Row } from './stage';
import { mountRewind, mountDrift, mountBench } from './viz';
import { downloadReceipt } from './card';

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
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', t === 'dark' ? '#0d0f13' : '#f8f6f1');
}

function chrome(): void {
  document.querySelectorAll<HTMLElement>('[data-brand]').forEach((el) => { el.textContent = BRAND; });
  document.querySelectorAll<HTMLElement>('[data-product]').forEach((el) => { el.textContent = PRODUCT; });
  document.querySelectorAll<HTMLAnchorElement>('a[data-repo]').forEach((a) => { a.href = REPO_URL; });
  document.querySelectorAll<HTMLAnchorElement>('a[data-repo-path]').forEach((a) => { a.href = repoPath(a.dataset.repoPath!); });
  setTheme(theme());
  $('#themeToggle').addEventListener('click', () => setTheme(theme() === 'dark' ? 'light' : 'dark'));
  $('#ctaLive').addEventListener('click', (e) => {
    e.preventDefault();
    const live = $('#live');
    live.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
    live.classList.remove('flash'); void live.offsetWidth; live.classList.add('flash');
    setTimeout(() => live.classList.remove('flash'), 1400);
    history.replaceState(null, '', `${location.search}#live`);
    const btn = $<HTMLButtonElement>('#load');
    if (!btn.disabled) setTimeout(() => btn.focus({ preventScroll: true }), 500);
  });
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
  const name = [info?.vendor, info?.description || info?.device].filter(Boolean).join(' ') || 'granted (name hidden)';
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
  }, theme(), `youxai-labs-receipt-live-${today()}.png`);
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
mountBench();
params(); renderPrompts();
$('#dlLive').addEventListener('click', downloadLive);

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
