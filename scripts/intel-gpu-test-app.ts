// SPDX-License-Identifier: Apache-2.0
// Standalone single-file GPU diagnostic and benchmark app for file:// (no server, no install, nothing sent anywhere).
// Bundled inline as an IIFE into youxai-gpu-test.html
// against the timed-submit engine branch (commit 2199d60) so Windows 2s TDR prefill splitting is active on every tier.
import {
  Qwen3Engine,
  loadDecoder,
  loadGguf,
  parseScoreHead,
  verifyGgmlKernels,
  GGML,
  type DecoderEngine,
  type SelfTestRow,
} from '@engine';
import { runSubgroupSelfTest } from '@engine-core';

const SMOL_URL = 'https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_0.gguf';
const QWEN35_URL = 'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf';
const FIT_BASE = 'https://huggingface.co/YouxAI-Labs/youxai-fit-0.8b-webgpu-q4f16/resolve/0a1cbbf15377954e682c24e33714735b22c498c8';
const FIT_HEAD_FILE = 'score-head-w11a-B-ridge.json';

declare const __KNOWN_REFS__: {
  smollm2Q4_0: string[];
  qwen35Q4KM: string[];
  engineCommit: string;
  builtAt: string;
};

const SHORT_PROMPTS = [
  'The capital of France is',
  'def fibonacci(n):',
];

const LONG_SENTENCE = 'WebGPU lets a web page run matrix math on the local graphics chip without installing a desktop app or uploading user data to a remote server. ';

const FIT_SELF_CHECK_MESSAGES = [
  { role: 'system' as const, content: 'You are an objective job-fit evaluator. Be conservative and evidence-based.' },
  {
    role: 'user' as const,
    content: [
      'CANDIDATE PROFILE:',
      'Headline: Backend software engineer, 5 years',
      'Skills: TypeScript, Node.js, PostgreSQL, AWS, Docker, REST APIs, Redis',
      'Experience: Software Engineer at a payments startup, built Node.js services on AWS and moved billing to PostgreSQL.',
      '',
      'JOB TITLE: Backend Software Engineer',
      '',
      'KEY JOB REQUIREMENTS:',
      '3+ years building backend services in TypeScript or Go. PostgreSQL and Redis in production. AWS, Docker.',
    ].join('\n'),
  },
  { role: 'user' as const, content: 'Rate this candidate against this job: roleFit, skillsFit, seniorityFit, each 0-100.' },
];
const FIT_EXPECTED = { roleFit: 81.13, skillsFit: 78.94, seniorityFit: 56.52 };
const FIT_TOL = 2.0;

const CORE_SELFTEST_TYPES = [
  GGML.Q4_0, GGML.Q5_0, GGML.Q8_0, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.Q2_0, GGML.Q1_0, GGML.F16, GGML.F32,
];
const CORE_SELFTEST_MIXED: [number, number][] = [
  [GGML.Q4_K, GGML.Q6_K],
  [GGML.Q5_0, GGML.Q8_0],
  [GGML.Q4_K, GGML.F16],
];

// ------------------------------------------------------------------------ GPU submit wall-clock tracker
type SubmitStat = { ms: number; stage: string; index: number };
let activeStage = 'init';
let submitIndex = 0;
let lastWorkDoneTime = 0;
let globalLongestSubmit: SubmitStat = { ms: 0, stage: 'none', index: 0 };
let globalLongestQueueDrain: SubmitStat = { ms: 0, stage: 'none', index: 0 };
let stageSubmits: SubmitStat[] = [];
let stageDrains: SubmitStat[] = [];
let over2000Count = 0;
let over1500Count = 0;
const pendingSubmitTimers: Promise<void>[] = [];

function installSubmitTracker(): void {
  const proto = (globalThis as any).GPUQueue?.prototype;
  if (!proto || proto.__yxSubmitTracked) return;
  const orig = proto.submit;
  proto.submit = function (this: GPUQueue, commandBuffers: Iterable<GPUCommandBuffer>) {
    const t0 = performance.now();
    const idx = ++submitIndex;
    const stg = activeStage;
    const ret = orig.call(this, commandBuffers);
    try {
      const p = this.onSubmittedWorkDone().then(() => {
        const doneAt = performance.now();
        const drainDt = doneAt - t0;
        const singleDt = doneAt - Math.max(t0, lastWorkDoneTime);
        lastWorkDoneTime = Math.max(lastWorkDoneTime, doneAt);
        const entry: SubmitStat = { ms: Number(singleDt.toFixed(1)), stage: stg, index: idx };
        const drainEntry: SubmitStat = { ms: Number(drainDt.toFixed(1)), stage: stg, index: idx };
        stageSubmits.push(entry);
        stageDrains.push(drainEntry);
        if (singleDt > globalLongestSubmit.ms) globalLongestSubmit = entry;
        if (drainDt > globalLongestQueueDrain.ms) globalLongestQueueDrain = drainEntry;
        if (singleDt >= 2000) over2000Count++;
        if (singleDt >= 1500) over1500Count++;
      }, () => { /* device lost */ });
      pendingSubmitTimers.push(p);
      if (pendingSubmitTimers.length > 64) pendingSubmitTimers.splice(0, pendingSubmitTimers.length - 64);
    } catch { /* ignore */ }
    return ret;
  };
  proto.__yxSubmitTracked = true;
}

async function flushSubmitTimers(stageName: string): Promise<{ count: number; maxMs: number; maxQueueDrainMs: number; over1500: number; over2000: number }> {
  await Promise.allSettled(pendingSubmitTimers.splice(0));
  const mine = stageSubmits.filter((s) => s.stage === stageName);
  const mineDrain = stageDrains.filter((s) => s.stage === stageName);
  const maxMs = mine.length ? Math.max(...mine.map((s) => s.ms)) : 0;
  const maxDrain = mineDrain.length ? Math.max(...mineDrain.map((s) => s.ms)) : 0;
  return {
    count: mine.length,
    maxMs: Number(maxMs.toFixed(1)),
    maxQueueDrainMs: Number(maxDrain.toFixed(1)),
    over1500: mine.filter((s) => s.ms >= 1500).length,
    over2000: mine.filter((s) => s.ms >= 2000).length,
  };
}

// ------------------------------------------------------------------------ Subgroup size probe
async function probeObservedSubgroupSizes(device: GPUDevice): Promise<Record<string, number[] | string>> {
  const out: Record<string, number[] | string> = {};
  for (const wg of [32, 64, 128, 256]) {
    if (wg > (device.limits?.maxComputeInvocationsPerWorkgroup ?? 256)) {
      out[`wg${wg}`] = 'skipped (limit)';
      continue;
    }
    const code = `
enable subgroups;
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(${wg})
fn main(@builtin(local_invocation_index) lid: u32, @builtin(subgroup_size) sgSize: u32) {
  if (lid == 0u) { out[0] = sgSize; }
  out[lid + 1u] = sgSize;
}`;
    let buf: GPUBuffer | null = null, stg: GPUBuffer | null = null;
    try {
      device.pushErrorScope('validation');
      const pipe = device.createComputePipeline({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
      });
      const bytes = (wg + 1) * 4;
      buf = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      stg = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
      enc.copyBufferToBuffer(buf, 0, stg, 0, bytes);
      device.queue.submit([enc.finish()]);
      await stg.mapAsync(GPUMapMode.READ);
      const arr = new Uint32Array(stg.getMappedRange().slice(0));
      stg.unmap();
      const err = await device.popErrorScope();
      if (err) out[`wg${wg}`] = `validation error: ${err.message}`;
      else out[`wg${wg}`] = [...new Set(arr)].sort((a, b) => a - b);
    } catch (e) {
      try { await device.popErrorScope(); } catch {}
      out[`wg${wg}`] = `error: ${e instanceof Error ? e.message : String(e)}`;
    } finally {
      try { buf?.destroy(); stg?.destroy(); } catch {}
    }
  }
  return out;
}

// ------------------------------------------------------------------------ UI helpers
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const flushPaint = () => new Promise<void>((r) => requestAnimationFrame(() => setTimeout(r, 0)));
const med = (xs: number[]) => {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)]!;
};
const r1 = (x: number) => Number(x.toFixed(1));
const r2 = (x: number) => Number(x.toFixed(2));
const mb = (b: number) => `${(b / 1e6).toFixed(1)} MB`;

function appendLog(status: 'run' | 'pass' | 'fail' | 'skip' | 'info', title: string, detail = ''): HTMLElement {
  const list = $('steps');
  const row = document.createElement('div');
  row.className = `step st-${status}`;
  row.innerHTML = `<span class="badge">${status.toUpperCase()}</span><div class="st-body"><div class="st-title"></div><div class="st-detail"></div></div><span class="st-time">${new Date().toLocaleTimeString()}</span>`;
  row.querySelector('.st-title')!.textContent = title;
  row.querySelector('.st-detail')!.textContent = detail;
  list.appendChild(row);
  row.scrollIntoView({ block: 'nearest' });
  return row;
}

function updateLog(row: HTMLElement, status: 'run' | 'pass' | 'fail' | 'skip' | 'info', title: string, detail = ''): void {
  row.className = `step st-${status}`;
  row.querySelector('.badge')!.textContent = status.toUpperCase();
  row.querySelector('.st-title')!.textContent = title;
  row.querySelector('.st-detail')!.textContent = detail;
  row.querySelector('.st-time')!.textContent = new Date().toLocaleTimeString();
}

function setBanner(kind: 'idle' | 'running' | 'pass' | 'partial' | 'fail', headline: string, sub: string): void {
  const b = $('verdict');
  b.className = `verdict v-${kind}`;
  $('verdictTitle').textContent = headline;
  $('verdictSub').textContent = sub;
}

function setMetric(id: string, val: string, warn = false): void {
  const el = $(id);
  el.textContent = val;
  el.classList.toggle('warn', warn);
}

// ------------------------------------------------------------------------ Cached in-memory fetch for fit-0.8b (downloads once, tests all tiers)
async function fetchFitBundle(onProgress: (text: string) => void): Promise<Map<string, Uint8Array>> {
  const files = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab_keep.json', FIT_HEAD_FILE, 'model.safetensors'];
  const map = new Map<string, Uint8Array>();
  for (const name of files) {
    onProgress(`Downloading ${name}...`);
    await flushPaint();
    const res = await fetch(`${FIT_BASE}/${name}`, { mode: 'cors' });
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${name}`);
    const total = Number(res.headers.get('content-length') ?? 0);
    if (!res.body || total < 1e6) {
      map.set(name, new Uint8Array(await res.arrayBuffer()));
      continue;
    }
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let got = 0;
    let lastPaint = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.byteLength;
      const now = performance.now();
      if (now - lastPaint > 200) {
        lastPaint = now;
        onProgress(`Downloading ${name}: ${mb(got)}${total ? ` / ${mb(total)}` : ''}`);
        await flushPaint();
      }
    }
    const out = new Uint8Array(got);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.byteLength; }
    map.set(name, out);
  }
  return map;
}

function makeMemoryFetch(base: string, map: Map<string, Uint8Array>): typeof fetch {
  return (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    if (!url.startsWith(base)) return new Response(null, { status: 404 });
    const rel = url.slice(base.length).replace(/^\/+/, '');
    const data = map.get(rel);
    if (!data) return new Response(null, { status: 404 });
    const h = new Headers(init?.headers);
    const range = h.get('Range');
    if (range) {
      const m = /^bytes=(\d+)-(\d*)$/.exec(range);
      if (m) {
        const s = Number(m[1]);
        const e = m[2] ? Math.min(Number(m[2]), data.byteLength - 1) : data.byteLength - 1;
        const slice = data.slice(s, e + 1);
        return new Response(slice, {
          status: 206,
          headers: { 'Content-Range': `bytes ${s}-${e}/${data.byteLength}`, 'Content-Length': String(slice.byteLength) },
        });
      }
    }
    return new Response(data.slice(), { status: 200, headers: { 'Content-Length': String(data.byteLength) } });
  }) as typeof fetch;
}

// ------------------------------------------------------------------------ Text parity helper
function compareText(got: string, ref: string): { match: boolean; firstDiffChar: number } {
  const n = Math.min(got.length, ref.length);
  if (n === 0) return { match: false, firstDiffChar: 0 };
  for (let i = 0; i < n; i++) {
    if (got[i] !== ref[i]) return { match: false, firstDiffChar: i };
  }
  return { match: true, firstDiffChar: -1 };
}

// ------------------------------------------------------------------------ Main benchmark runner
let lastReport: Record<string, unknown> | null = null;
let running = false;

async function runAll(): Promise<void> {
  if (running) return;
  running = true;
  installSubmitTracker();
  submitIndex = 0;
  lastWorkDoneTime = 0;
  globalLongestSubmit = { ms: 0, stage: 'none', index: 0 };
  globalLongestQueueDrain = { ms: 0, stage: 'none', index: 0 };
  stageSubmits = [];
  stageDrains = [];
  over2000Count = 0;
  over1500Count = 0;
  $('steps').innerHTML = '';
  $('runBtn').setAttribute('disabled', 'true');
  $('copyBtn').setAttribute('disabled', 'true');
  $('saveBtn').setAttribute('disabled', 'true');
  setBanner('running', 'Running GPU test...', 'Keep this tab in front. Progress writes after every step.');

  const report: Record<string, any> = {
    schema: 'youxai-intel-gpu-test-v1',
    startedAt: new Date().toISOString(),
    engineCommit: __KNOWN_REFS__.engineCommit,
    builtAt: __KNOWN_REFS__.builtAt,
    system: {
      userAgent: navigator.userAgent,
      platform: navigator.platform || '',
      hardwareConcurrency: navigator.hardwareConcurrency || null,
      deviceMemoryGB: (navigator as any).deviceMemory ?? null,
      protocol: location.protocol,
      isSecureContext: window.isSecureContext,
      screen: `${screen.width}x${screen.height}`,
    },
    adapter: null,
    lowPowerAdapter: null,
    naturalTier: null,
    subgroupProbe: null,
    selfTests: {},
    models: {},
    fit08b: {},
    gpuSubmits: null,
    verdict: null,
  };

  let failCount = 0;
  let passCount = 0;
  const finishReport = () => {
    report.finishedAt = new Date().toISOString();
    report.gpuSubmits = {
      totalSubmits: submitIndex,
      longestSubmitMs: globalLongestSubmit.ms,
      longestSubmitStage: globalLongestSubmit.stage,
      longestQueueDrainMs: globalLongestQueueDrain.ms,
      longestQueueDrainStage: globalLongestQueueDrain.stage,
      submitsOver1500ms: over1500Count,
      submitsOver2000ms: over2000Count,
      top5Submits: [...stageSubmits].sort((a, b) => b.ms - a.ms).slice(0, 5),
    };
    setMetric('mSubmit', `${globalLongestSubmit.ms} ms`, globalLongestSubmit.ms >= 1500);
    lastReport = report;
    $('jsonPreview').textContent = JSON.stringify(report, null, 2);
    $('copyBtn').removeAttribute('disabled');
    $('saveBtn').removeAttribute('disabled');
  };

  try {
    // ---------------------------------------------------------------- Step 1: Adapter & System
    activeStage = 'adapter';
    const row1 = appendLog('run', 'Step 1: Checking browser and WebGPU adapter...');
    await flushPaint();
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    if (!gpu) {
      updateLog(row1, 'fail', 'Step 1: No WebGPU in this browser', `protocol=${location.protocol}, secureContext=${window.isSecureContext}`);
      report.adapter = { error: 'navigator.gpu is undefined' };
      failCount++;
      setBanner('fail', 'FAIL: No WebGPU', 'Open this file in desktop Chrome or Edge with hardware acceleration on.');
      finishReport();
      return;
    }
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
      ?? await gpu.requestAdapter();
    if (!adapter) {
      updateLog(row1, 'fail', 'Step 1: WebGPU returned no GPU adapter', 'Try updating the graphics driver or enabling hardware acceleration.');
      report.adapter = { error: 'requestAdapter returned null' };
      failCount++;
      setBanner('fail', 'FAIL: No GPU adapter', 'WebGPU is present, but no GPU adapter was granted.');
      finishReport();
      return;
    }
    const info = (adapter.info ?? {}) as any;
    const isFallback = Boolean((adapter as any).isFallbackAdapter ?? info.isFallbackAdapter ?? false);
    const features = [...adapter.features].sort();
    const limits: Record<string, number> = {};
    for (const k of [
      'maxStorageBufferBindingSize', 'maxBufferSize', 'maxStorageBuffersPerShaderStage',
      'maxComputeWorkgroupStorageSize', 'maxComputeInvocationsPerWorkgroup',
      'maxComputeWorkgroupSizeX', 'maxComputeWorkgroupsPerDimension', 'minStorageBufferOffsetAlignment',
    ] as const) {
      limits[k] = Number((adapter.limits as any)[k]);
    }
    report.adapter = {
      vendor: String(info.vendor ?? ''),
      architecture: String(info.architecture ?? ''),
      device: String(info.device ?? ''),
      description: String(info.description ?? ''),
      subgroupMinSize: info.subgroupMinSize ?? null,
      subgroupMaxSize: info.subgroupMaxSize ?? null,
      isFallbackAdapter: isFallback,
      features,
      limits,
    };
    try {
      const lp = await gpu.requestAdapter({ powerPreference: 'low-power' });
      if (lp) {
        const li = (lp.info ?? {}) as any;
        report.lowPowerAdapter = {
          vendor: String(li.vendor ?? ''), architecture: String(li.architecture ?? ''),
          description: String(li.description ?? ''), isFallbackAdapter: Boolean((lp as any).isFallbackAdapter ?? li.isFallbackAdapter ?? false),
        };
      }
    } catch { /* optional */ }

    const gpuSummary = [report.adapter.vendor, report.adapter.architecture, report.adapter.description || report.adapter.device].filter(Boolean).join(' / ') || 'Unknown GPU';
    const sgSummary = report.adapter.subgroupMinSize != null ? `sg ${report.adapter.subgroupMinSize}..${report.adapter.subgroupMaxSize}` : 'sg unknown';
    setMetric('mGpu', gpuSummary);
    updateLog(
      row1,
      'pass',
      `Step 1: ${gpuSummary}`,
      `${sgSummary}, f16=${features.includes('shader-f16')}, subgroups=${features.includes('subgroups')}, fallback=${isFallback}, maxBuf=${Math.round(limits.maxBufferSize / 1048576)} MiB, wgMem=${limits.maxComputeWorkgroupStorageSize} B`,
    );
    passCount++;
    await flushPaint();

    // Natural tier routing check
    try {
      const dv = await Qwen3Engine.openDevice({});
      const tier = !dv.hasF16 ? 'portable-wg-f32' : dv.reduce === 'subgroup' ? 'fast-sg32-f16' : 'portable-wg-f16';
      report.naturalTier = { tier, reduce: dv.reduce, reduceReason: dv.reduceWhy, precision: dv.hasF16 ? 'f16' : 'f32', precisionReason: dv.precisionWhy };
      setMetric('mTier', tier);
      dv.device.destroy();
    } catch (e) {
      report.naturalTier = { error: String(e) };
    }

    // ---------------------------------------------------------------- Step 2: Self-check on EVERY tier
    const hasF16 = features.includes('shader-f16');
    const hasSubgroups = features.includes('subgroups');
    const tiersToTest: Array<{ name: string; xf16: boolean; reduce: 'subgroup' | 'workgroup'; feats: GPUFeatureName[]; available: boolean; skipReason?: string }> = [
      { name: 'fast-sg32-f16', xf16: true, reduce: 'subgroup', feats: ['shader-f16', 'subgroups' as GPUFeatureName], available: hasF16 && hasSubgroups, skipReason: !hasF16 ? 'no shader-f16' : 'no subgroups' },
      { name: 'portable-wg-f16', xf16: true, reduce: 'workgroup', feats: ['shader-f16'], available: hasF16, skipReason: 'no shader-f16' },
      { name: 'portable-wg-f32', xf16: false, reduce: 'workgroup', feats: [], available: true },
    ];

    let anySelfTestPass = false;
    let portableF16Pass = false;
    let portableF32Pass = false;

    for (const t of tiersToTest) {
      activeStage = `selftest:${t.name}`;
      if (!t.available) {
        report.selfTests[t.name] = { skipped: true, reason: t.skipReason };
        appendLog('skip', `Step 2 (${t.name}): Skipped`, t.skipReason || '');
        await flushPaint();
        continue;
      }
      const row = appendLog('run', `Step 2 (${t.name}): Running known-answer math self-test...`);
      await flushPaint();
      let dev: GPUDevice | null = null;
      try {
        // Request a fresh GPUAdapter per tier: WebGPU spec marks an adapter consumed after requestDevice().
        const tierAdapter = await gpu.requestAdapter({ powerPreference: 'high-performance' })
          ?? await gpu.requestAdapter();
        if (!tierAdapter) throw new Error('requestAdapter returned null for ' + t.name);
        dev = await tierAdapter.requestDevice({
          requiredFeatures: t.feats,
          requiredLimits: {
            maxStorageBufferBindingSize: tierAdapter.limits.maxStorageBufferBindingSize,
            maxBufferSize: tierAdapter.limits.maxBufferSize,
            maxStorageBuffersPerShaderStage: tierAdapter.limits.maxStorageBuffersPerShaderStage,
            maxComputeWorkgroupStorageSize: tierAdapter.limits.maxComputeWorkgroupStorageSize,
            maxComputeInvocationsPerWorkgroup: tierAdapter.limits.maxComputeInvocationsPerWorkgroup,
            maxComputeWorkgroupSizeX: tierAdapter.limits.maxComputeWorkgroupSizeX,
          },
        });
        const valErrors: string[] = [];
        let lostReason: string | null = null;
        dev.addEventListener('uncapturederror', (e: any) => valErrors.push(String(e.error?.message ?? e)));
        void dev.lost.then((i) => { lostReason = i.message || i.reason || 'lost'; }).catch(() => {});

        let sgSelfTest: boolean | null = null;
        if (t.name === 'fast-sg32-f16') {
          report.subgroupProbe = await probeObservedSubgroupSizes(dev);
          sgSelfTest = await runSubgroupSelfTest(dev);
        }

        dev.pushErrorScope('validation');
        dev.pushErrorScope('out-of-memory');
        const t0 = performance.now();
        const rows: SelfTestRow[] = await verifyGgmlKernels(dev, {
          xf16: t.xf16,
          reduce: t.reduce,
          types: CORE_SELFTEST_TYPES,
          mixed: CORE_SELFTEST_MIXED,
        });
        const oomErr = await dev.popErrorScope();
        const valScope = await dev.popErrorScope();
        const ms = r1(performance.now() - t0);
        const subStats = await flushSubmitTimers(activeStage);
        const bad = rows.filter((x) => !x.ok);
        const worstRel = rows.length ? Math.max(...rows.map((x) => (Number.isFinite(x.maxRel) ? x.maxRel : 999))) : 0;
        const ok = bad.length === 0 && valErrors.length === 0 && !oomErr && !valScope && !lostReason && (sgSelfTest !== false);

        report.selfTests[t.name] = {
          ok,
          passed: rows.length - bad.length,
          total: rows.length,
          ms,
          worstRel: Number.isFinite(worstRel) ? Number(worstRel.toExponential(2)) : 'NaN',
          subgroupSelfTest: sgSelfTest,
          valErrors,
          oomError: oomErr?.message ?? null,
          valScope: valScope?.message ?? null,
          lostReason,
          submits: subStats,
          failures: bad.slice(0, 12),
        };
        if (ok) {
          anySelfTestPass = true;
          if (t.name === 'portable-wg-f16') portableF16Pass = true;
          if (t.name === 'portable-wg-f32') portableF32Pass = true;
          passCount++;
          updateLog(row, 'pass', `Step 2 (${t.name}): PASS ${rows.length}/${rows.length} (${ms} ms)`, `worst rel err ${worstRel.toExponential(2)}, max submit ${subStats.maxMs} ms${sgSelfTest !== null ? `, sg32=${sgSelfTest}` : ''}`);
        } else {
          // Expected on non-32-lane GPUs for fast-sg32-f16; record clearly!
          const expectedSgFail = t.name === 'fast-sg32-f16' && sgSelfTest === false;
          if (!expectedSgFail) failCount++;
          updateLog(
            row,
            'fail',
            `Step 2 (${t.name}): FAIL ${rows.length - bad.length}/${rows.length} (${ms} ms)`,
            `${expectedSgFail ? 'Subgroups are not fixed 32 lanes (expected on Intel/AMD; engine uses portable tier). ' : ''}bad=${bad.length}, sg32=${sgSelfTest}, valErr=${valErrors.length}, oom=${oomErr?.message ?? 'none'}, scope=${valScope?.message ?? 'none'}`,
          );
        }
      } catch (e) {
        failCount++;
        report.selfTests[t.name] = { ok: false, error: String(e instanceof Error ? e.message : e) };
        updateLog(row, 'fail', `Step 2 (${t.name}): Crashed`, String(e instanceof Error ? e.message : e));
      } finally {
        try { dev?.destroy(); } catch {}
      }
      finishReport();
      await flushPaint();
    }

    setMetric('mSelf', anySelfTestPass ? 'PASS' : 'FAIL', !anySelfTestPass);

    // Helper to run one GGUF model: load + 2 known-answer prompts + 3 rounds of ~1000-tok prefill + 64-tok decode
    async function runGgufBenchmark(
      key: string,
      label: string,
      url: string,
      localFile: File | null,
      refs: string[],
      metricId: string,
    ): Promise<void> {
      activeStage = `model:${key}`;
      const row = appendLog('run', `Step (${label}): Downloading and loading...`);
      await flushPaint();
      const mr: Record<string, any> = { label, url: localFile ? `local:${localFile.name}` : url, loadOk: false };
      let eng: DecoderEngine | null = null;
      try {
        const t0 = performance.now();
        let lastProg = 0;
        eng = await loadGguf(localFile ?? url, {
          maxContext: 1536,
          onProgress: (p) => {
            const now = performance.now();
            if (now - lastProg > 250) {
              lastProg = now;
              updateLog(row, 'run', `Step (${label}): Loading weights...`, `${mb(p.loaded)}${p.total ? ` / ${mb(p.total)}` : ''}`);
            }
          },
        });
        mr.loadMs = r1(performance.now() - t0);
        mr.loadOk = true;
        mr.tier = eng.adapterInfo.tier;
        mr.adapterInfo = { ...eng.adapterInfo };
        mr.vram = eng.vramReport();

        updateLog(row, 'run', `Step (${label}): Warming up and timing submits...`, `Loaded in ${(mr.loadMs / 1000).toFixed(1)} s on ${mr.tier}`);
        await flushPaint();
        const w0 = performance.now();
        await eng.warmup();
        mr.warmupMs = r1(performance.now() - w0);
        mr.engineSpeedEstimate = (eng as any).speed ?? null;
        mr.submitTokenLayers = eng.adapterInfo.submitTokenLayers ?? null;

        // Known-answer check on 2 short prompts
        updateLog(row, 'run', `Step (${label}): Checking known-answer text (2 prompts)...`, `tier=${mr.tier}, warmup=${mr.warmupMs} ms`);
        await flushPaint();
        const checks = [];
        let matched = 0;
        for (let i = 0; i < SHORT_PROMPTS.length; i++) {
          eng.reset();
          const ids = eng.tok.encodeRawPrompt(SHORT_PROMPTS[i]!);
          const outIds: number[] = [];
          for await (const ch of eng.generateIds(ids, { maxNewTokens: 32 })) outIds.push(ch.token);
          const text = eng.tok.decode(outIds);
          const cmp = compareText(text, refs[i] ?? '');
          if (cmp.match) matched++;
          checks.push({ prompt: SHORT_PROMPTS[i], match: cmp.match, firstDiffChar: cmp.firstDiffChar, gotHead: text.slice(0, 80), refHead: (refs[i] ?? '').slice(0, 80), ids: outIds });
        }
        mr.knownAnswer = { matched, total: SHORT_PROMPTS.length, checks };

        // Build ~1,000-token prompt
        let longText = LONG_SENTENCE;
        let longIds = eng.tok.encodeRawPrompt(longText);
        while (longIds.length < 980) {
          longText += LONG_SENTENCE;
          longIds = eng.tok.encodeRawPrompt(longText);
        }
        longIds = longIds.slice(0, 1000);
        mr.longPromptTokens = longIds.length;

        const rounds = [];
        let maxRounds = 3;
        for (let r = 0; r < maxRounds; r++) {
          updateLog(row, 'run', `Step (${label}): Round ${r + 1}/${maxRounds} (reading ${longIds.length} tokens, writing 64)...`, `known answer ${matched}/${SHORT_PROMPTS.length}`);
          await flushPaint();
          eng.reset();
          const s0 = performance.now();
          let tFirst = 0;
          const outIds: number[] = [];
          for await (const ch of eng.generateIds(longIds, { maxNewTokens: 64 })) {
            if (!outIds.length) tFirst = performance.now();
            outIds.push(ch.token);
          }
          const tEnd = performance.now();
          const ttftMs = tFirst - s0;
          const decMs = outIds.length > 1 ? tEnd - tFirst : 0;
          const decodeToks = decMs > 0 ? ((outIds.length - 1) * 1000) / decMs : 0;
          const prefillToks = ttftMs > 0 ? (longIds.length * 1000) / ttftMs : 0;
          rounds.push({
            round: r + 1,
            promptTokens: longIds.length,
            newTokens: outIds.length,
            ttftMs: r1(ttftMs),
            prefillToks: r2(prefillToks),
            decodeToks: r2(decodeToks),
            totalMs: r1(tEnd - s0),
            firstIds: outIds.slice(0, 8),
            textHead: eng.tok.decode(outIds).slice(0, 80),
          });
          // Keep total test time near 5 minutes on very slow chips
          if (r === 0 && (tEnd - s0) > 45000) {
            maxRounds = 1;
            mr.roundsCappedReason = `Round 1 took ${r1((tEnd - s0) / 1000)} s, capped to 1 round to stay within 5 minutes.`;
          }
        }
        mr.rounds = rounds;
        mr.medianTtftMs = r1(med(rounds.map((x) => x.ttftMs)));
        mr.medianPrefillToks = r2(med(rounds.map((x) => x.prefillToks)));
        mr.medianDecodeToks = r2(med(rounds.map((x) => x.decodeToks)));
        mr.deterministic = rounds.every((x) => x.firstIds.join(',') === rounds[0]!.firstIds.join(','));
        const errs = eng.deviceErrors();
        mr.dawnErrors = errs.errors;
        mr.lostReason = errs.lostReason;
        mr.submits = await flushSubmitTimers(activeStage);

        const ok = matched === SHORT_PROMPTS.length && errs.errors.length === 0 && !errs.lostReason && mr.deterministic;
        mr.ok = ok;
        setMetric(metricId, `${mr.medianDecodeToks} tok/s`, !ok);
        if (ok) {
          passCount++;
          updateLog(
            row,
            'pass',
            `Step (${label}): ${mr.medianDecodeToks} tok/s decode, ${mr.medianPrefillToks} tok/s prefill`,
            `tier=${mr.tier}, match=${matched}/${SHORT_PROMPTS.length}, 1K TTFT=${mr.medianTtftMs} ms, max submit=${mr.submits.maxMs} ms, dawnErr=0`,
          );
        } else {
          failCount++;
          updateLog(
            row,
            'fail',
            `Step (${label}): Failed check (${mr.medianDecodeToks} tok/s)`,
            `tier=${mr.tier}, match=${matched}/${SHORT_PROMPTS.length}, det=${mr.deterministic}, dawnErr=${errs.errors.length}, lost=${errs.lostReason ?? 'none'}`,
          );
        }
      } catch (e) {
        failCount++;
        mr.ok = false;
        mr.error = String(e instanceof Error ? e.message : e);
        mr.submits = await flushSubmitTimers(activeStage);
        setMetric(metricId, 'FAIL', true);
        updateLog(row, 'fail', `Step (${label}): Error`, mr.error);
      } finally {
        try { eng?.dispose(); } catch {}
      }
      report.models[key] = mr;
      finishReport();
      await flushPaint();
    }

    // ---------------------------------------------------------------- Step 3: SmolLM2-360M Q4_0
    const smolLocal = ($('localSmol') as HTMLInputElement).files?.[0] ?? null;
    await runGgufBenchmark('smollm2_q4_0', 'SmolLM2-360M Q4_0', SMOL_URL, smolLocal, __KNOWN_REFS__.smollm2Q4_0, 'mSmol');

    // ---------------------------------------------------------------- Step 4: Qwen3.5-0.8B Q4_K_M
    const qwenLocal = ($('localQwen35') as HTMLInputElement).files?.[0] ?? null;
    if (limits.maxBufferSize >= 128 * 1048576) {
      await runGgufBenchmark('qwen35_0_8b', 'Qwen3.5-0.8B Q4_K_M', QWEN35_URL, qwenLocal, __KNOWN_REFS__.qwen35Q4KM, 'mQwen35');
    } else {
      report.models.qwen35_0_8b = { skipped: true, reason: `maxBufferSize ${limits.maxBufferSize} B < 128 MiB` };
      appendLog('skip', 'Step (Qwen3.5-0.8B Q4_K_M): Skipped', 'GPU buffer limit under 128 MiB');
      setMetric('mQwen35', 'SKIP');
      await flushPaint();
    }

    // ---------------------------------------------------------------- Step 5: Extension fit-0.8b scorer per tier (Product 1 request)
    if (($('runFitChk') as HTMLInputElement).checked) {
      const fitRow = appendLog('run', 'Step 5 (fit-0.8b scorer): Downloading pinned YouxAI-Labs/youxai-fit-0.8b-webgpu-q4f16 (267 MB)...');
      await flushPaint();
      try {
        const bundle = await fetchFitBundle((msg) => updateLog(fitRow, 'run', 'Step 5 (fit-0.8b scorer): Downloading...', msg));
        const headJson = JSON.parse(new TextDecoder().decode(bundle.get(FIT_HEAD_FILE)!));
        const head = parseScoreHead(headJson);
        const memFetch = makeMemoryFetch(FIT_BASE, bundle);
        updateLog(fitRow, 'pass', 'Step 5 (fit-0.8b scorer): Downloaded once (testing supported tiers next)');
        await flushPaint();

        const fitTiers: Array<{ name: string; opts: Record<string, unknown>; enabled: boolean }> = [
          { name: 'auto', opts: { prefillPrecision: 'hmul', maxContext: 2048 }, enabled: true },
          { name: 'portable-wg-f16', opts: { reduce: 'workgroup', prefillPrecision: 'hmul', maxContext: 2048 }, enabled: hasF16 && portableF16Pass },
          { name: 'portable-wg-f32', opts: { reduce: 'workgroup', precision: 'f32', prefillPrecision: 'hmul', maxContext: 2048 }, enabled: portableF32Pass || !hasF16 },
        ];
        const seenActualTier = new Set<string>();
        let fitPassAny = false;
        for (const ft of fitTiers) {
          if (!ft.enabled) continue;
          if (ft.name !== 'auto' && seenActualTier.has(ft.name)) continue;
          activeStage = `fit08b:${ft.name}`;
          const tr = appendLog('run', `Step 5 (fit-0.8b, ${ft.name}): Loading and scoring layer 16...`);
          await flushPaint();
          let eng: DecoderEngine | null = null;
          try {
            const t0 = performance.now();
            eng = await loadDecoder(FIT_BASE, { ...ft.opts, fetch: memFetch } as any);
            const loadMs = r1(performance.now() - t0);
            const actualTier = eng.adapterInfo.tier ?? ft.name;
            seenActualTier.add(actualTier);
            await eng.warmup();
            const promptIds = eng.encodePrompt(FIT_SELF_CHECK_MESSAGES);
            const scoreTimes: number[] = [];
            let answer: Record<string, number> = {};
            for (let k = 0; k < 3; k++) {
              eng.reset();
              const s0 = performance.now();
              answer = await eng.scoreHead(promptIds, { ...head, round: false }, { stopAtLayer: 16, savePrefix: false });
              scoreTimes.push(r1(performance.now() - s0));
            }
            const diffs = {
              roleFit: r2(Math.abs(answer.roleFit! - FIT_EXPECTED.roleFit)),
              skillsFit: r2(Math.abs(answer.skillsFit! - FIT_EXPECTED.skillsFit)),
              seniorityFit: r2(Math.abs(answer.seniorityFit! - FIT_EXPECTED.seniorityFit)),
            };
            const maxDiff = Math.max(diffs.roleFit, diffs.skillsFit, diffs.seniorityFit);
            const ok = Object.values(answer).every((v) => Number.isFinite(v)) && maxDiff <= FIT_TOL && eng.deviceErrors().errors.length === 0;
            const subStats = await flushSubmitTimers(activeStage);
            report.fit08b[actualTier] = {
              ok,
              tier: actualTier,
              subgroupMinSize: report.adapter.subgroupMinSize,
              subgroupMaxSize: report.adapter.subgroupMaxSize,
              loadMs,
              promptTokens: promptIds.length,
              scoreMsAll: scoreTimes,
              scoreMsMedian: r1(med(scoreTimes)),
              answer: { roleFit: r2(answer.roleFit!), skillsFit: r2(answer.skillsFit!), seniorityFit: r2(answer.seniorityFit!) },
              expected: FIT_EXPECTED,
              maxAbsDiff: maxDiff,
              tolerance: FIT_TOL,
              submitTokenLayers: eng.adapterInfo.submitTokenLayers ?? null,
              slowestSubmitMs: subStats.maxMs,
              submits: subStats,
              dawnErrors: eng.deviceErrors().errors,
              lostReason: eng.deviceErrors().lostReason,
            };
            if (ok) {
              fitPassAny = true;
              passCount++;
              updateLog(
                tr,
                'pass',
                `Step 5 (fit-0.8b, ${actualTier}): PASS ${r2(answer.roleFit!)} / ${r2(answer.skillsFit!)} / ${r2(answer.seniorityFit!)} (${r1(med(scoreTimes))} ms)`,
                `maxDiff=${maxDiff} (tol ${FIT_TOL}), slowest submit=${subStats.maxMs} ms, tokens=${promptIds.length}`,
              );
            } else {
              failCount++;
              updateLog(
                tr,
                'fail',
                `Step 5 (fit-0.8b, ${actualTier}): FAIL ${r2(answer.roleFit ?? NaN)} / ${r2(answer.skillsFit ?? NaN)} / ${r2(answer.seniorityFit ?? NaN)}`,
                `expected 81.13 / 78.94 / 56.52 (tol 2), maxDiff=${maxDiff}, dawnErr=${eng.deviceErrors().errors.length}`,
              );
            }
          } catch (e) {
            failCount++;
            report.fit08b[ft.name] = { ok: false, error: String(e instanceof Error ? e.message : e) };
            updateLog(tr, 'fail', `Step 5 (fit-0.8b, ${ft.name}): Error`, String(e instanceof Error ? e.message : e));
          } finally {
            try { eng?.dispose(); } catch {}
          }
          finishReport();
          await flushPaint();
        }
        setMetric('mFit', fitPassAny ? 'PASS' : 'FAIL', !fitPassAny);
      } catch (e) {
        failCount++;
        report.fit08b.downloadError = String(e instanceof Error ? e.message : e);
        updateLog(fitRow, 'fail', 'Step 5 (fit-0.8b scorer): Download failed', String(e instanceof Error ? e.message : e));
        setMetric('mFit', 'FAIL', true);
      }
    } else {
      appendLog('skip', 'Step 5 (fit-0.8b scorer): Skipped by checkbox');
      setMetric('mFit', 'SKIP');
    }

    // ---------------------------------------------------------------- Final Verdict
    finishReport();
    const tdrWarn = globalLongestSubmit.ms >= 2000
      ? ` Warning: longest GPU submit was ${globalLongestSubmit.ms} ms (over 2000 ms Windows reset limit).`
      : '';
    if (failCount === 0) {
      report.verdict = 'PASS';
      setBanner('pass', `PASS (${report.naturalTier?.tier ?? 'unknown'})`, `All ${passCount} checks passed. Longest GPU submit: ${globalLongestSubmit.ms} ms.${tdrWarn}`);
    } else if (passCount > 1) {
      report.verdict = 'PARTIAL';
      setBanner('partial', `PARTIAL: ${failCount} failed, ${passCount} passed`, `Check the failed rows below. Longest GPU submit: ${globalLongestSubmit.ms} ms.${tdrWarn}`);
    } else {
      report.verdict = 'FAIL';
      setBanner('fail', `FAIL (${failCount} failed)`, `Copy or save the report below so we can diagnose this GPU.${tdrWarn}`);
    }
    finishReport();
  } finally {
    running = false;
    $('runBtn').removeAttribute('disabled');
  }
}

$('runBtn').addEventListener('click', () => { void runAll(); });
$('copyBtn').addEventListener('click', async () => {
  if (!lastReport) return;
  const text = JSON.stringify(lastReport, null, 2);
  try {
    await navigator.clipboard.writeText(text);
    $('actionNote').textContent = 'Copied report JSON to clipboard.';
  } catch {
    $('actionNote').textContent = 'Clipboard blocked here. Use Save report instead.';
  }
});
$('saveBtn').addEventListener('click', () => {
  if (!lastReport) return;
  const vendor = String((lastReport.adapter as any)?.vendor || 'gpu').toLowerCase().replace(/[^a-z0-9]+/g, '-');
  const day = new Date().toISOString().slice(0, 10);
  const blob = new Blob([JSON.stringify(lastReport, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `youxai-gpu-report-${vendor}-${day}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  $('actionNote').textContent = `Saved ${a.download}.`;
});

// Expose hook for automated file:// verification
(window as any).__yxRunAll = runAll;
(window as any).__yxGetReport = () => lastReport;
