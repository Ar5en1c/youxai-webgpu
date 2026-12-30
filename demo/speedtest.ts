// SPDX-License-Identifier: Apache-2.0
// One-page WebGPU real-model speed test, model-fit advisor, share card, and zero-server crowd leaderboard.
// Results stay strictly local unless the visitor explicitly clicks Share or Submit.
import { loadGguf, Qwen3Engine, classifyEngineError, EngineError, type DecoderEngine } from '../src/decoder';
import { detect } from './hardware';
import { cachingFetch, clearCache, cacheAvailable } from './weightCache';
import leaderboardData from './speedtest-leaderboard.json';

interface ModelEntry {
  id: string;
  name: string;
  params: string;
  arch: string;
  sizeMB: number;
  minBufMB: number;
  default: boolean;
  url: string;
}

interface FitEntry {
  name: string;
  sizeMB: number;
  minBufMB: number;
  byteWeight: number;
  note: string;
}

interface LeaderboardRow {
  id: string;
  gpu: string;
  vendor: string;
  os: string;
  browser: string;
  tier: string;
  modelId: string;
  modelName: string;
  decodeToks: number;
  ttftMs: number;
  selfTest: string;
  status: string;
  date: string;
  source?: string;
}

interface SpeedResultPayload {
  schema: 'youxai-speedtest-v1';
  date: string;
  status: 'pass' | 'fail';
  gpu: string;
  vendor: string;
  architecture: string;
  os: string;
  browser: string;
  isFallbackAdapter: boolean;
  subgroupRange: string;
  features: string[];
  maxBufferMB: number;
  maxWorkgroupStorageB: number;
  tier: string;
  tierReason: string;
  modelId: string;
  modelName: string;
  decodeToks: number | null;
  prefillToks: number | null;
  ttftMs: number | null;
  loadMs: number | null;
  warmupMs: number | null;
  longestSubmitMs: number | null;
  dawnErrors: number;
  errorCode: string | null;
  errorReason: string | null;
}

const MODELS: ModelEntry[] = leaderboardData.models;
const FIT_CATALOG: FitEntry[] = leaderboardData.fitCatalog;
const ROWS: LeaderboardRow[] = leaderboardData.rows;
const ISSUE_BASE = leaderboardData.issueTemplateUrl;

const PROMPT_TEXT =
  'Explain how a browser uses WebGPU compute shaders to run matrix multiplication on a local graphics card. '
  + 'Cover workgroups, shared memory, and why reading model weights from memory sets token speed. '
  + 'Keep the answer clear, concrete, and concise in four numbered points.';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);
const r1 = (n: number) => Math.round(n * 10) / 10;
const r2 = (n: number) => Math.round(n * 100) / 100;
const med = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)]! : 0;
};

// ------------------------------------------------------------------------ GPU submit timing hook
let longestSubmitMs = 0;
let lastDone = 0;
let trackingSubmits = false;
const pendingTimers: Promise<void>[] = [];

function installSubmitTracker(): void {
  const proto = (globalThis as any).GPUQueue?.prototype;
  if (!proto || proto.__yxSpeedtestTracked) return;
  const orig = proto.submit;
  proto.submit = function (this: GPUQueue, cbs: Iterable<GPUCommandBuffer>) {
    const t0 = performance.now();
    const res = orig.call(this, cbs);
    if (trackingSubmits) {
      try {
        const p = this.onSubmittedWorkDone().then(() => {
          const done = performance.now();
          const dt = done - Math.max(t0, lastDone);
          lastDone = Math.max(lastDone, done);
          if (dt > longestSubmitMs) longestSubmitMs = dt;
        }, () => {});
        pendingTimers.push(p);
        if (pendingTimers.length > 64) pendingTimers.splice(0, pendingTimers.length - 64);
      } catch { /* ignore */ }
    }
    return res;
  };
  proto.__yxSpeedtestTracked = true;
}

// ------------------------------------------------------------------------ Theme
function initTheme(): void {
  const apply = (t: 'dark' | 'light') => {
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem('yx-theme', t); } catch {}
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', t === 'dark' ? '#0a0a0b' : '#f3f1ec');
  };
  const cur = document.documentElement.dataset.theme === 'light' ? 'light' : 'dark';
  apply(cur);
  $('themeToggle').addEventListener('click', () => {
    apply(document.documentElement.dataset.theme === 'light' ? 'dark' : 'light');
    if (lastPayload) renderShareCard(lastPayload);
  });
}

// ------------------------------------------------------------------------ Hardware snapshot
interface HwSnapshot {
  gpuLabel: string;
  vendor: string;
  architecture: string;
  os: string;
  browser: string;
  isFallback: boolean;
  subgroupRange: string;
  features: string[];
  maxBufferMB: number;
  maxWorkgroupStorageB: number;
  hasWebGpu: boolean;
  hasAdapter: boolean;
}

let hwSnap: HwSnapshot | null = null;
let lastPayload: SpeedResultPayload | null = null;

async function probeHardware(): Promise<HwSnapshot> {
  const d = await detect();
  let vendor = '', architecture = '', isFallback = false, sgRange = 'unknown';
  let features: string[] = [], maxBufferMB = 0, maxWorkgroupStorageB = 0;
  let hasAdapter = false;
  const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
  if (gpu) {
    try {
      const a = (await gpu.requestAdapter({ powerPreference: 'high-performance' })) ?? (await gpu.requestAdapter());
      if (a) {
        hasAdapter = true;
        const info = (a.info ?? {}) as any;
        vendor = String(info.vendor ?? '');
        architecture = String(info.architecture ?? '');
        isFallback = Boolean((a as any).isFallbackAdapter ?? info.isFallbackAdapter ?? false);
        sgRange = info.subgroupMinSize != null ? `${info.subgroupMinSize}..${info.subgroupMaxSize}` : 'unreported';
        features = [...a.features].filter((f) => ['shader-f16', 'subgroups', 'timestamp-query', 'subgroup-size-control'].includes(f)).sort();
        maxBufferMB = Math.round(Number(a.limits.maxBufferSize) / (1024 * 1024));
        maxWorkgroupStorageB = Number(a.limits.maxComputeWorkgroupStorageSize);
      }
    } catch { /* handled on run */ }
  }
  const gpuLabel = d.name || [vendor, architecture].filter(Boolean).join(' / ') || (gpu ? 'No WebGPU adapter' : 'No WebGPU');
  const snap: HwSnapshot = {
    gpuLabel, vendor, architecture, os: d.os, browser: d.browser, isFallback,
    subgroupRange: sgRange, features, maxBufferMB, maxWorkgroupStorageB,
    hasWebGpu: !!gpu, hasAdapter,
  };
  hwSnap = snap;
  $('hwGpu').textContent = isFallback ? `${gpuLabel} (software fallback)` : gpuLabel;
  $('hwBrowser').textContent = `${d.browser} / ${d.os}`;
  $('hwFeats').textContent = hasAdapter
    ? `f16=${features.includes('shader-f16') ? 'yes' : 'no'}, sg=${sgRange}, maxBuf=${maxBufferMB} MiB`
    : (gpu ? 'no adapter' : 'WebGPU off');
  return snap;
}

// ------------------------------------------------------------------------ URL hash share codec
function encodeShareHash(p: SpeedResultPayload): string {
  const slim = {
    g: p.gpu, o: p.os, b: p.browser, t: p.tier, m: p.modelName,
    d: p.decodeToks, f: p.ttftMs, p: p.prefillToks, s: p.status, dt: p.date,
  };
  const bytes = new TextEncoder().encode(JSON.stringify(slim));
  let bin = '';
  for (const byte of bytes) bin += String.fromCharCode(byte);
  return '#r=' + btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function decodeShareHash(hash: string): SpeedResultPayload | null {
  if (!hash.startsWith('#r=')) return null;
  try {
    const b64 = hash.slice(3).replace(/-/g, '+').replace(/_/g, '/');
    const bin = atob(b64);
    const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
    const s = JSON.parse(new TextDecoder().decode(bytes));
    if (!s || typeof s.g !== 'string' || typeof s.m !== 'string') return null;
    return {
      schema: 'youxai-speedtest-v1',
      date: String(s.dt ?? ''),
      status: s.s === 'fail' ? 'fail' : 'pass',
      gpu: String(s.g),
      vendor: '',
      architecture: '',
      os: String(s.o ?? ''),
      browser: String(s.b ?? ''),
      isFallbackAdapter: false,
      subgroupRange: '',
      features: [],
      maxBufferMB: 0,
      maxWorkgroupStorageB: 0,
      tier: String(s.t ?? ''),
      tierReason: 'shared link',
      modelId: '',
      modelName: String(s.m),
      decodeToks: typeof s.d === 'number' ? s.d : null,
      prefillToks: typeof s.p === 'number' ? s.p : null,
      ttftMs: typeof s.f === 'number' ? s.f : null,
      loadMs: null,
      warmupMs: null,
      longestSubmitMs: null,
      dawnErrors: 0,
      errorCode: null,
      errorReason: null,
    };
  } catch {
    return null;
  }
}

// ------------------------------------------------------------------------ Model fit advisor
function renderModelFit(measuredModel: ModelEntry, decodeToks: number, maxBufferMB: number): void {
  const body = $('fitBody');
  const rowsHtml: string[] = [];
  for (const item of FIT_CATALOG) {
    const isMeasured = item.name === measuredModel.name;
    // Decode speed is memory-bandwidth bound, scaling roughly inversely with active quantized model bytes.
    const estToks = isMeasured ? decodeToks : r1(decodeToks * (measuredModel.sizeMB / item.byteWeight));
    const tooLarge = maxBufferMB > 0 && item.minBufMB > maxBufferMB;
    let badgeClass = 'b-fast';
    let label = 'Fast';
    if (tooLarge) { badgeClass = 'b-no'; label = 'Too large'; }
    else if (estToks < 3) { badgeClass = 'b-no'; label = 'Too slow'; }
    else if (estToks < 12) { badgeClass = 'b-slow'; label = 'Slow'; }
    else if (estToks < 35) { badgeClass = 'b-usable'; label = 'Usable'; }
    const speedStr = tooLarge
      ? 'Exceeds GPU limit'
      : isMeasured
        ? `${estToks.toFixed(1)} tok/s (measured)` // fact-ok
        : `~${estToks.toFixed(1)} tok/s (est.)`; // fact-ok
    rowsHtml.push(
      `<tr>`
      + `<td><strong>${esc(item.name)}</strong></td>`
      + `<td class="num">${item.sizeMB} MB</td>` // fact-ok
      + `<td class="num">${esc(speedStr)}</td>`
      + `<td><span class="badge ${badgeClass}">${esc(label)}</span></td>`
      + `<td style="color:var(--muted);font-size:13px;">${esc(item.note)}</td>`
      + `</tr>`,
    );
  }
  body.innerHTML = rowsHtml.join('');
  $('fitIntro').textContent = `Based on your measured ${measuredModel.name} run (${decodeToks.toFixed(1)} tok/s) and GPU buffer limit (${maxBufferMB || 'default'} MiB). Larger models are bandwidth-scaled estimates until you run them.`; // fact-ok
  $('fitSection').hidden = false;
}

// ------------------------------------------------------------------------ Canvas PNG share card
function renderShareCard(p: SpeedResultPayload): void {
  const canvas = $<HTMLCanvasElement>('cardCanvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const W = canvas.width, H = canvas.height;
  const light = document.documentElement.dataset.theme === 'light';
  const bg = light ? '#f3f1ec' : '#0a0a0b';
  const panel = light ? '#faf9f6' : '#131519';
  const ink = light ? '#121214' : '#f4f2ec';
  const muted = light ? '#5b5952' : '#9c988f';
  const line = light ? 'rgba(18,18,20,0.14)' : 'rgba(244,242,236,0.13)';
  const accent = light ? '#e04710' : '#ff5a1f';
  const ok = light ? '#148556' : '#35c486';

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = line;
  ctx.lineWidth = 2;
  ctx.strokeRect(28, 28, W - 56, H - 56);

  // Header
  ctx.fillStyle = accent;
  ctx.beginPath(); ctx.arc(72, 76, 7, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = muted;
  ctx.font = '600 18px "Geist Mono", ui-monospace, monospace';
  ctx.fillText('YOUXAI WEBGPU SPEED TEST', 92, 82);
  ctx.textAlign = 'right';
  ctx.fillText(p.date || new Date().toISOString().slice(0, 10), W - 64, 82);
  ctx.textAlign = 'left';

  // GPU + Browser
  ctx.fillStyle = ink;
  ctx.font = '700 38px "Geist", system-ui, sans-serif';
  ctx.fillText(p.gpu.slice(0, 44), 64, 152);
  ctx.fillStyle = muted;
  ctx.font = '500 22px "Geist", system-ui, sans-serif';
  ctx.fillText(`${p.browser} on ${p.os}  |  ${p.modelName}`, 64, 190);

  // Main metric boxes
  const boxY = 236, boxH = 210;
  const drawBox = (x: number, w: number, k: string, v: string, sub: string, color: string, valFont = '700 54px "Geist Mono", ui-monospace, monospace') => {
    ctx.fillStyle = panel;
    ctx.fillRect(x, boxY, w, boxH);
    ctx.strokeStyle = line;
    ctx.strokeRect(x, boxY, w, boxH);
    ctx.fillStyle = muted;
    ctx.font = '600 16px "Geist Mono", ui-monospace, monospace';
    ctx.fillText(k, x + 24, boxY + 42);
    ctx.fillStyle = color;
    ctx.font = valFont;
    ctx.fillText(v, x + 24, boxY + 122);
    ctx.fillStyle = muted;
    ctx.font = '500 18px "Geist", system-ui, sans-serif';
    ctx.fillText(sub, x + 24, boxY + 172);
  };

  const toksStr = p.decodeToks != null ? `${p.decodeToks.toFixed(1)}` : 'FAIL';
  const ttftStr = p.ttftMs != null ? `${Math.round(p.ttftMs)} ms` : 'n/a'; // fact-ok
  drawBox(64, 340, 'DECODE SPEED', toksStr, 'tokens per second (real model)', accent);
  drawBox(426, 320, 'TIME TO FIRST TOKEN', ttftStr, p.prefillToks ? `prefill ${Math.round(p.prefillToks)} tok/s` : 'prompt read', ink); // fact-ok
  drawBox(768, 368, 'KERNEL TIER', p.tier || 'n/a', p.status === 'pass' ? 'self-test passed' : (p.errorCode ?? 'error'), p.status === 'pass' ? ok : accent, '700 32px "Geist Mono", ui-monospace, monospace');

  // Footer
  ctx.fillStyle = muted;
  ctx.font = '500 18px "Geist Mono", ui-monospace, monospace';
  ctx.fillText('Zero server. Zero WASM. Real model on WebGPU.', 64, H - 68);
  ctx.textAlign = 'right';
  ctx.fillText('github.com/Ar5en1c/youxai-webgpu', W - 64, H - 68);
  ctx.textAlign = 'left';

  $<HTMLImageElement>('cardPreview').src = canvas.toDataURL('image/png');
}

// ------------------------------------------------------------------------ GitHub issue builder
function buildIssueUrl(p: SpeedResultPayload): string {
  const params = new URLSearchParams();
  params.set('template', 'speedtest.yml');
  const tag = p.status === 'pass'
    ? `${p.gpu} (${p.decodeToks?.toFixed(1) ?? '?'} tok/s on ${p.modelName})` // fact-ok
    : `${p.gpu} FAIL (${p.errorCode ?? 'ERROR'})`;
  params.set('title', `[speedtest] ${tag}`);
  params.set('gpu', `${p.gpu}, ${p.os}`);
  params.set('browser', p.browser);
  params.set('outcome', p.status === 'pass' ? 'Pass (speed measured)' : 'Fail (engine or WebGPU error)');
  params.set('payload', JSON.stringify(p, null, 2));
  const base = ISSUE_BASE.split('?')[0]!;
  return `${base}?${params.toString()}`;
}

function buildPrRowJson(p: SpeedResultPayload): string {
  const slug = `${p.gpu}-${p.browser}-${p.modelId || 'model'}`.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  const row: LeaderboardRow = {
    id: slug,
    gpu: p.gpu,
    vendor: p.vendor || 'unknown',
    os: p.os,
    browser: p.browser,
    tier: p.tier,
    modelId: p.modelId,
    modelName: p.modelName,
    decodeToks: p.decodeToks ?? 0,
    ttftMs: p.ttftMs ?? 0,
    selfTest: p.status === 'pass' ? 'pass' : 'fail',
    status: p.status,
    date: p.date,
    source: 'community speed test submission',
  };
  return JSON.stringify(row, null, 2);
}

// ------------------------------------------------------------------------ Leaderboard rendering
function renderLeaderboard(filterModelId = 'all', extraRow?: LeaderboardRow): void {
  const all = extraRow ? [extraRow, ...ROWS] : [...ROWS];
  const filtered = filterModelId === 'all' ? all : all.filter((r) => r.modelId === filterModelId);
  filtered.sort((a, b) => b.decodeToks - a.decodeToks);
  $('lbBody').innerHTML = filtered.map((r) =>
    `<tr>`
    + `<td><strong>${esc(r.gpu)}</strong>${r.id === extraRow?.id ? ' <span class="badge b-usable">You</span>' : ''}</td>`
    + `<td>${esc(r.browser)} / ${esc(r.os)}</td>`
    + `<td><span class="badge b-tier">${esc(r.tier)}</span></td>`
    + `<td>${esc(r.modelName)}</td>`
    + `<td class="num"><strong>${r.decodeToks.toFixed(2)} tok/s</strong></td>` // fact-ok
    + `<td class="num">${Math.round(r.ttftMs)} ms</td>` // fact-ok
    + `<td class="num">${esc(r.date)}</td>`
    + `</tr>`,
  ).join('');
}

// ------------------------------------------------------------------------ Progress & error helpers
function setProgress(pct: number, stage: string, meta = ''): void {
  $('progressWrap').hidden = false;
  $('progressFill').style.width = `${Math.max(0, Math.min(100, pct))}%`;
  $('progressStage').textContent = stage;
  $('progressMeta').textContent = meta;
}

function showFailure(err: unknown, model: ModelEntry, hw: HwSnapshot): void {
  const classified: EngineError = err instanceof EngineError ? err : classifyEngineError(err);
  $('errorBox').hidden = false;
  $('errorHeading').textContent = `Could not finish on ${hw.gpuLabel}`;
  $('errorReason').textContent = classified.reason;
  $('errorSuggestion').textContent = `What to try instead: ${classified.suggestion}`;
  $('errorCode').textContent = `Code: ${classified.code}${classified.detail ? ` (${classified.detail})` : ''}`;

  const payload: SpeedResultPayload = {
    schema: 'youxai-speedtest-v1',
    date: new Date().toISOString().slice(0, 10),
    status: 'fail',
    gpu: hw.gpuLabel,
    vendor: hw.vendor,
    architecture: hw.architecture,
    os: hw.os,
    browser: hw.browser,
    isFallbackAdapter: hw.isFallback,
    subgroupRange: hw.subgroupRange,
    features: hw.features,
    maxBufferMB: hw.maxBufferMB,
    maxWorkgroupStorageB: hw.maxWorkgroupStorageB,
    tier: 'failed',
    tierReason: classified.code,
    modelId: model.id,
    modelName: model.name,
    decodeToks: null,
    prefillToks: null,
    ttftMs: null,
    loadMs: null,
    warmupMs: null,
    longestSubmitMs: longestSubmitMs ? r1(longestSubmitMs) : null,
    dawnErrors: 0,
    errorCode: classified.code,
    errorReason: classified.reason,
  };
  lastPayload = payload;
  $<HTMLAnchorElement>('reportFailLink').href = buildIssueUrl(payload);
  $('payloadPreview').textContent = JSON.stringify(payload, null, 2);
  $('shareSection').hidden = false;
  renderShareCard(payload);
  $<HTMLAnchorElement>('submitIssueBtn').href = buildIssueUrl(payload);
}

// ------------------------------------------------------------------------ Main benchmark run
let running = false;

async function runSpeedTest(): Promise<void> {
  if (running) return;
  running = true;
  installSubmitTracker();
  longestSubmitMs = 0;
  lastDone = 0;
  trackingSubmits = true;
  $('errorBox').hidden = true;
  $('fitSection').hidden = true;
  $('shareSection').hidden = true;
  $('startBtn').setAttribute('disabled', 'true');
  $('mToks').textContent = '...';
  $('mTtft').textContent = '...';
  $('mPrefill').textContent = '...';
  $('mTier').textContent = '...';
  $('mSubmit').textContent = '...';
  $('streamBox').textContent = 'Running startup self-test...';

  const selId = $<HTMLSelectElement>('modelSelect').value;
  const model = MODELS.find((m) => m.id === selId) ?? MODELS[0]!;
  const localFile = $<HTMLInputElement>('localGguf').files?.[0] ?? null;
  const hw = hwSnap ?? (await probeHardware());

  let eng: DecoderEngine | null = null;
  try {
    setProgress(8, 'Running WebGPU tier self-test...', hw.gpuLabel);
    // Run openDevice first so bad WebGPU/adapter/self-test fails cleanly before downloading weights.
    const dv = await Qwen3Engine.openDevice({});
    const tier = !dv.hasF16 ? 'portable-wg-f32' : dv.reduce === 'subgroup' ? 'fast-sg32-f16' : 'portable-wg-f16';
    $('hwTier').textContent = `${tier} (self-test passed)`;
    $('mTier').textContent = tier;
    $('mTierSub').textContent = `${dv.reduceWhy}; ${dv.precisionWhy}`;
    dv.device.destroy();

    setProgress(15, localFile ? `Loading ${localFile.name}...` : `Downloading ${model.name}...`, `${model.sizeMB} MB`); // fact-ok
    const useCache = !localFile && (await cacheAvailable());
    const net = cachingFetch(() => {}, useCache);
    const tLoad0 = performance.now();
    eng = await loadGguf(localFile ?? model.url, {
      maxContext: 512,
      fetch: localFile ? undefined : net.fetch,
      onProgress: (p) => {
        const loaded = p.loaded ?? 0;
        if (p.total && p.total > 0) {
          const frac = Math.min(1, loaded / p.total);
          setProgress(15 + frac * 45, `Loading ${model.name}...`, `${Math.round(loaded / 1e6)} / ${Math.round(p.total / 1e6)} MB`); // fact-ok
        }
      },
    });
    const loadMs = r1(performance.now() - tLoad0);

    setProgress(65, 'Compiling shaders and timing GPU submits...', `loaded in ${(loadMs / 1000).toFixed(1)} s`);
    const tWarm0 = performance.now();
    await eng.warmup();
    const warmupMs = r1(performance.now() - tWarm0);

    const promptIds = eng.encodePrompt([{ role: 'user', content: PROMPT_TEXT }]);
    const maxNew = hw.isFallback ? 12 : 64;
    const rounds = hw.isFallback ? 1 : 2;
    const decodeList: number[] = [];
    const ttftList: number[] = [];
    const prefillList: number[] = [];

    for (let r = 0; r < rounds; r++) {
      setProgress(75 + (r / rounds) * 20, `Running timed generation (${r + 1}/${rounds})...`, `${promptIds.length} prompt tokens, ${maxNew} output tokens`);
      eng.reset();
      $('streamBox').textContent = '';
      const s0 = performance.now();
      let tFirst = 0;
      let count = 0;
      let text = '';
      for await (const ch of eng.generateIds(promptIds, { maxNewTokens: maxNew })) {
        if (count === 0) tFirst = performance.now();
        count++;
        text += ch.text;
        $('streamBox').textContent = text;
        $('streamBox').scrollTop = $('streamBox').scrollHeight;
      }
      const tEnd = performance.now();
      const ttft = tFirst - s0;
      const decMs = count > 1 ? tEnd - tFirst : 0;
      const decToks = decMs > 0 ? ((count - 1) * 1000) / decMs : 0;
      const preToks = ttft > 0 ? (promptIds.length * 1000) / ttft : 0;
      ttftList.push(ttft);
      decodeList.push(decToks);
      prefillList.push(preToks);
      if (r === 0 && (tEnd - s0) > 25000) break;
    }

    await Promise.allSettled(pendingTimers.splice(0));
    trackingSubmits = false;

    const decodeToks = r2(med(decodeList));
    const ttftMs = r1(med(ttftList));
    const prefillToks = r1(med(prefillList));
    const maxSub = r1(longestSubmitMs);
    const errs = eng.deviceErrors();
    const actualTier = eng.adapterInfo.tier ?? tier;

    $('mToks').textContent = `${decodeToks.toFixed(1)} tok/s`; // fact-ok
    $('mToksSub').textContent = `${rounds} run${rounds > 1 ? 's' : ''}, median on ${model.name}`;
    $('mTtft').textContent = `${Math.round(ttftMs)} ms`; // fact-ok
    $('mTtftSub').textContent = `${promptIds.length} prompt tokens`;
    $('mPrefill').textContent = `${Math.round(prefillToks)} tok/s`; // fact-ok
    $('mTier').textContent = actualTier;
    $('mTierSub').textContent = errs.errors.length === 0 ? 'self-test passed, 0 GPU errors' : `${errs.errors.length} GPU error(s)`;
    $('mSubmit').textContent = `${Math.round(maxSub)} ms`; // fact-ok
    setProgress(100, 'Done', `load ${(loadMs / 1000).toFixed(1)} s, warmup ${(warmupMs / 1000).toFixed(1)} s`);

    const payload: SpeedResultPayload = {
      schema: 'youxai-speedtest-v1',
      date: new Date().toISOString().slice(0, 10),
      status: 'pass',
      gpu: hw.gpuLabel,
      vendor: eng.adapterInfo.vendor || hw.vendor,
      architecture: eng.adapterInfo.architecture || hw.architecture,
      os: hw.os,
      browser: hw.browser,
      isFallbackAdapter: hw.isFallback,
      subgroupRange: hw.subgroupRange,
      features: hw.features,
      maxBufferMB: hw.maxBufferMB,
      maxWorkgroupStorageB: hw.maxWorkgroupStorageB,
      tier: actualTier,
      tierReason: `${eng.adapterInfo.reduceReason ?? ''}; ${eng.adapterInfo.precisionReason ?? ''}`.trim(),
      modelId: model.id,
      modelName: localFile ? localFile.name : model.name,
      decodeToks,
      prefillToks,
      ttftMs,
      loadMs,
      warmupMs,
      longestSubmitMs: maxSub,
      dawnErrors: errs.errors.length,
      errorCode: null,
      errorReason: null,
    };
    lastPayload = payload;
    renderModelFit(model, decodeToks, hw.maxBufferMB);
    renderShareCard(payload);
    $('payloadPreview').textContent = JSON.stringify(payload, null, 2);
    $<HTMLAnchorElement>('submitIssueBtn').href = buildIssueUrl(payload);
    $('shareSection').hidden = false;

    const myRow: LeaderboardRow = {
      id: 'local-run',
      gpu: hw.gpuLabel,
      vendor: payload.vendor,
      os: hw.os,
      browser: hw.browser,
      tier: actualTier,
      modelId: model.id,
      modelName: payload.modelName,
      decodeToks,
      ttftMs,
      selfTest: 'pass',
      status: 'pass',
      date: payload.date,
    };
    renderLeaderboard($<HTMLSelectElement>('lbFilter').value, myRow);
  } catch (err) {
    trackingSubmits = false;
    setProgress(100, 'Stopped with an error', '');
    showFailure(err, model, hw);
  } finally {
    try { eng?.dispose(); } catch {}
    $('startBtn').removeAttribute('disabled');
    running = false;
  }
}

// ------------------------------------------------------------------------ Boot
async function boot(): Promise<void> {
  initTheme();
  const sel = $<HTMLSelectElement>('modelSelect');
  const lbFilter = $<HTMLSelectElement>('lbFilter');
  for (const m of MODELS) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = `${m.name} (${m.sizeMB} MB)`; // fact-ok
    if (m.default) opt.selected = true;
    sel.appendChild(opt);
    const fopt = document.createElement('option');
    fopt.value = m.id;
    fopt.textContent = m.name;
    lbFilter.appendChild(fopt);
  }
  $('wantedList').innerHTML = leaderboardData.wanted.map((w: string) => `<span>${esc(w)}</span>`).join('');
  renderLeaderboard('all');
  lbFilter.addEventListener('change', () => renderLeaderboard(lbFilter.value));

  // Shared URL hash preview (#r=...)
  const shared = decodeShareHash(location.hash);
  if (shared) {
    $('sharedBanner').hidden = false;
    $('sharedTitle').textContent = `Shared result: ${shared.gpu}`;
    $('sharedSummary').textContent = shared.status === 'pass'
      ? `${shared.decodeToks?.toFixed(1) ?? 'n/a'} tok/s decode, ${shared.ttftMs != null ? Math.round(shared.ttftMs) : 'n/a'} ms TTFT on ${shared.modelName} (${shared.tier}, ${shared.browser} on ${shared.os}, ${shared.date}).` // fact-ok
      : `Reported failure on ${shared.gpu} (${shared.browser} on ${shared.os}, ${shared.date}).`;
    lastPayload = shared;
    renderShareCard(shared);
    $('payloadPreview').textContent = JSON.stringify(shared, null, 2);
    $<HTMLAnchorElement>('submitIssueBtn').href = buildIssueUrl(shared);
    $('shareSection').hidden = false;
  }

  await probeHardware();

  $('startBtn').addEventListener('click', () => { void runSpeedTest(); });
  $('runOwnBtn').addEventListener('click', () => {
    $('sharedBanner').hidden = true;
    history.replaceState(null, '', location.pathname + location.search);
    void runSpeedTest();
  });
  $('clearCacheBtn').addEventListener('click', async () => {
    await clearCache();
    $('streamBox').textContent = 'Cleared cached model weights from this browser.';
  });
  $('downloadPngBtn').addEventListener('click', () => {
    const canvas = $<HTMLCanvasElement>('cardCanvas');
    const a = document.createElement('a');
    a.download = `youxai-webgpu-speedtest-${new Date().toISOString().slice(0, 10)}.png`;
    a.href = canvas.toDataURL('image/png');
    a.click();
    $('shareNote').textContent = 'Downloaded PNG share card.';
  });
  $('copyLinkBtn').addEventListener('click', async () => {
    if (!lastPayload) return;
    const url = `${location.origin}${location.pathname}${encodeShareHash(lastPayload)}`;
    try {
      await navigator.clipboard.writeText(url);
      $('shareNote').textContent = 'Copied shareable result link.';
    } catch {
      $('shareNote').textContent = url;
    }
  });
  $('copyPrJsonBtn').addEventListener('click', async () => {
    if (!lastPayload) return;
    const json = buildPrRowJson(lastPayload);
    try {
      await navigator.clipboard.writeText(json);
      $('shareNote').textContent = 'Copied leaderboard row JSON for demo/speedtest-leaderboard.json.';
    } catch {
      $('shareNote').textContent = 'Select and copy the JSON in the payload box below.';
    }
  });
  $('copyFailBtn').addEventListener('click', async () => {
    if (!lastPayload) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(lastPayload, null, 2));
      $('failCopyNote').textContent = 'Copied failure report JSON.';
    } catch {
      $('failCopyNote').textContent = 'Select and copy the JSON in the payload box below.';
    }
  });

  // Expose hook for automated Playwright verification
  (window as any).__speedtest = { runSpeedTest, getLastPayload: () => lastPayload, showSimulatedError: (code: string) => {
    const hw = hwSnap ?? { gpuLabel: 'Simulated GPU', vendor: 'intel', architecture: 'xe', os: 'Windows', browser: 'Chrome', isFallback: false, subgroupRange: '8..32', features: [], maxBufferMB: 256, maxWorkgroupStorageB: 16384, hasWebGpu: true, hasAdapter: true };
    const m = MODELS[0]!;
    showFailure(new EngineError(code as any, 'This GPU ran out of memory while loading the model weights.', 'Try a smaller model like SmolLM2-360M Q4_0, close other browser tabs, or lower maxContext.'), m, hw);
  } };
}

void boot();
