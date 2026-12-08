// SPDX-License-Identifier: Apache-2.0
// Path 1: a 10 second GPU test with no download. Needs WebGPU and nothing else: no shader-f16, no subgroups, so it
// runs on Intel, AMD, Apple, NVIDIA, Safari and phones.
//
//   adapter   requestAdapter, limits
//   math      smokeTest() from bench/probe.ts, unchanged
//   stream    the workgroup form of the engine's 4-bit GEMV over a GPU-filled weight buffer, timed. A known answer
//             check reads back 16 rows and compares them with a CPU reference built from the same pcg weights.
//             If they differ, no speed is reported.
//   compute   dense f32 512x512 matmul, batched, timed
//   project   log-log fit through the scoreboard's calibration points. Fewer than two points: GB/s only.
//
// Never runs allocationLadder or hostMemoryLadder: they commit gigabytes and can kill a phone tab.
import { smokeTest } from '../bench/probe';
import board from './scoreboard.json';
import { MODEL_CONFIG } from './model';

export type ProbeStage = 'adapter' | 'math' | 'stream' | 'compute' | 'project';
export const STAGE_TEXT: Record<ProbeStage, string> = {
  adapter: 'Checking the adapter',
  math: 'Checking the math',
  stream: 'Streaming 4-bit weights',
  compute: 'Timing a compute kernel',
  project: 'Working out the projection',
};
const BUDGET_MS: Record<ProbeStage, number> = { adapter: 300, math: 300, stream: 4500, compute: 3000, project: 200 };

export type Projection = { lo: number; hi: number; mid: number; points: number };
export type ProbeResult = {
  ok: true;
  streamGBs: number; computeGFlops: number; bufferMiB: number;
  knownAnswer: { rows: number; pass: true };
  proj: Projection | null;
  projTurbo?: Projection | null;
  secs: number; date: string;
} | {
  ok: false; reason: 'wrong' | 'paused' | 'lost' | 'error' | 'stopped'; message: string;
};

const MiB = 2 ** 20;
const WPR = 512; // u32 words per row: 4,096 4-bit weights, the engine's hidden size order of magnitude
const COLS = WPR * 8;

/** PCG hash, the same in WGSL and here. */
export function pcg(v: number): number {
  const s = (Math.imul(v >>> 0, 747796405) + 2891336453) >>> 0;
  const x = Math.imul(((s >>> ((s >>> 28) + 4)) ^ s) >>> 0, 277803737) >>> 0;
  return ((x >>> 22) ^ x) >>> 0;
}
const xAt = (c: number) => (((c * 7) % 17) - 8) / 8;
const scaleAt = (row: number) => Math.fround((1 + (row % 7)) * 0.0625);

const PCG_WGSL = /* wgsl */`
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let x = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (x >> 22u) ^ x;
}`;

const FILL_WGSL = /* wgsl */`${PCG_WGSL}
struct P { n: u32, stride: u32 }
@group(0) @binding(0) var<storage, read_write> w: array<u32>;
@group(0) @binding(1) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * p.stride;
  if (i < p.n) { w[i] = pcg(i); }
}`;

const GEMV_WGSL = /* wgsl */`
struct P { rows: u32, nx: u32 }
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4f>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let row = wg.x + wg.y * p.nx;
  if (row >= p.rows) { return; }
  var acc = 0.0;
  let base = row * ${WPR}u;
  for (var k = li; k < ${WPR}u; k = k + 64u) {
    let q = w[base + k];
    let a = x[k * 2u];
    let b = x[k * 2u + 1u];
    let lo = vec4f(f32(q & 15u), f32((q >> 4u) & 15u), f32((q >> 8u) & 15u), f32((q >> 12u) & 15u)) - vec4f(8.0);
    let hi = vec4f(f32((q >> 16u) & 15u), f32((q >> 20u) & 15u), f32((q >> 24u) & 15u), f32((q >> 28u) & 15u)) - vec4f(8.0);
    acc = acc + dot(lo, a) + dot(hi, b);
  }
  part[li] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (li < s) { part[li] = part[li] + part[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) { y[row] = part[0] * sc[row]; }
}`;

const MATMUL_WGSL = /* wgsl */`
const N = 512u;
const T = 16u;
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
var<workgroup> As: array<f32, 256>;
var<workgroup> Bs: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_id) l: vec3u) {
  var acc = 0.0;
  for (var t = 0u; t < N; t = t + T) {
    As[l.y * T + l.x] = A[g.y * N + t + l.x];
    Bs[l.y * T + l.x] = B[(t + l.y) * N + g.x];
    workgroupBarrier();
    for (var k = 0u; k < T; k = k + 1u) { acc = acc + As[l.y * T + k] * Bs[k * T + l.x]; }
    workgroupBarrier();
  }
  C[g.y * N + g.x] = acc;
}`;

/** Split a large 1D workgroup count into a 2D grid under the 65,535 per-dimension limit. */
function grid(workgroups: number, maxDim: number): [number, number] {
  const nx = Math.min(workgroups, maxDim);
  return [nx, Math.ceil(workgroups / nx)];
}

/** CPU reference for one GEMV row. Every partial sum is a multiple of 1/8 under 2^15, so f32 is exact in any order. */
export function referenceRow(row: number): number {
  let acc = 0;
  for (let k = 0; k < WPR; k++) {
    const q = pcg(row * WPR + k);
    for (let j = 0; j < 8; j++) acc += (((q >>> (j * 4)) & 15) - 8) * xAt(k * 8 + j);
  }
  return Math.fround(Math.fround(acc) * scaleAt(row));
}

type Cal = { gbs: number; tps: number };
/** Calibration points: verified rows on the shipped weights that also ran this probe. */
export function calibration(mode: 'plain' | 'turbo' = 'plain'): Cal[] {
  return board.rows
    .filter((r) => r.modelId === MODEL_CONFIG.repo && typeof (mode === 'turbo' ? r.turboToks : r.plainToks) === 'number')
    .map((r) => ({ gbs: (r as { probe?: { streamGBs?: number } }).probe?.streamGBs ?? NaN, tps: (mode === 'turbo' ? r.turboToks : r.plainToks) as number }))
    .filter((c) => Number.isFinite(c.gbs) && c.gbs > 0);
}

/** How a projection is labelled everywhere it shows: an estimate, with the number of calibration machines behind it. */
export const projBasis = (points: number): string => `estimate from ${points} calibrated machine${points === 1 ? '' : 's'}`;

/** Plain decode projection, tokS = k * GBs^a, band = max(worst fit residual, 20%). Null below two points. With two
 *  points the fit passes through both exactly, so the band is the 20% floor; above the highest calibrated anchor, growth
 *  is capped at linear (exponent <= 1) so high-bandwidth cards do not receive super-linear extrapolations. */
export function project(streamGBs: number, cal: Cal[] = calibration()): Projection | null {
  if (cal.length < 2 || !(streamGBs > 0)) return null;
  const xs = cal.map((c) => Math.log(c.gbs)), ys = cal.map((c) => Math.log(c.tps));
  const mx = xs.reduce((s, v) => s + v, 0) / xs.length, my = ys.reduce((s, v) => s + v, 0) / ys.length;
  let sxy = 0, sxx = 0;
  xs.forEach((x, i) => { sxy += (x - mx) * (ys[i]! - my); sxx += (x - mx) ** 2; });
  const a = sxx > 0 ? sxy / sxx : 1, lk = my - a * mx;
  const worst = Math.max(...cal.map((c) => Math.abs(Math.exp(lk + a * Math.log(c.gbs)) / c.tps - 1)));
  const band = Math.max(0.2, worst);
  const maxGbs = Math.max(...cal.map((c) => c.gbs));
  const mid = (streamGBs > maxGbs && a > 1)
    ? Math.exp(lk + a * Math.log(maxGbs)) * (streamGBs / maxGbs)
    : Math.exp(lk + a * Math.log(streamGBs));
  return { mid, lo: mid * (1 - band), hi: mid * (1 + band), points: cal.length };
}

class Stop extends Error { constructor(readonly reason: 'paused' | 'stopped' | 'lost', msg: string) { super(msg); } }

export async function runProbe(
  onStage: (s: ProbeStage, text: string) => void,
  onValue: (gbs: number) => void,
  signal: AbortSignal,
  opts: { phone: boolean },
): Promise<ProbeResult> {
  const t0 = performance.now();
  let device: GPUDevice | null = null;
  let lost: string | null = null;
  let abortedBySignal = false;
  const onAbort = () => {
    abortedBySignal = true;
    try { device?.destroy(); } catch { /* already gone */ }
  };
  signal.addEventListener('abort', onAbort, { once: true });
  const check = () => {
    if (signal.aborted) throw new Stop(signal.reason === 'hidden' ? 'paused' : 'stopped', String(signal.reason ?? 'stopped'));
    if (lost) throw new Stop('lost', lost);
  };
  try {
    // ---------------------------------------------------------------------------- adapter
    onStage('adapter', STAGE_TEXT.adapter);
    const gpu = (navigator as Navigator & { gpu?: GPU }).gpu;
    if (!gpu) return { ok: false, reason: 'error', message: 'This browser has no WebGPU.' };
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { ok: false, reason: 'error', message: 'WebGPU is present but no GPU adapter was granted.' };
    const want = Math.min((opts.phone ? 128 : 256) * MiB, adapter.limits.maxStorageBufferBindingSize, adapter.limits.maxBufferSize);
    const bufBytes = Math.floor(want / (WPR * 4)) * WPR * 4;
    if (bufBytes < WPR * 4) return { ok: false, reason: 'error', message: 'This GPU adapter buffer limit is too small for the probe.' };
    device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize: bufBytes, maxBufferSize: bufBytes } });
    if (signal.aborted) { try { device.destroy(); } catch { /* ignore */ } check(); }
    void device.lost.then((i) => { if (!abortedBySignal && i.reason !== 'destroyed') lost = `The GPU device was lost (${i.message || i.reason}).`; }).catch(() => {});
    check();

    // ------------------------------------------------------------------------------- math
    onStage('math', STAGE_TEXT.math);
    const smoke = await smokeTest(device);
    if (!smoke.computeOk) return { ok: false, reason: 'wrong', message: `This GPU returned wrong results on a simple compute test (${smoke.computeDetail}).` };
    check();

    // ----------------------------------------------------------------------------- stream
    onStage('stream', STAGE_TEXT.stream);
    const words = bufBytes / 4, rows = words / WPR, maxDim = device.limits.maxComputeWorkgroupsPerDimension;
    const W = device.createBuffer({ size: bufBytes, usage: GPUBufferUsage.STORAGE });
    const X = device.createBuffer({ size: COLS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const S = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const Y = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const xs = new Float32Array(COLS); for (let c = 0; c < COLS; c++) xs[c] = xAt(c);
    const ss = new Float32Array(rows); for (let r = 0; r < rows; r++) ss[r] = scaleAt(r);
    device.queue.writeBuffer(X, 0, xs); device.queue.writeBuffer(S, 0, ss);

    // Fill the weights on the GPU, so nothing big crosses from JavaScript and the host isn't measured.
    const fill = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: FILL_WGSL }), entryPoint: 'main' } });
    const [fx, fy] = grid(Math.ceil(words / 64), maxDim);
    const fp = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(fp, 0, new Uint32Array([words, fx * 64]));
    {
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(fill);
      pass.setBindGroup(0, device.createBindGroup({ layout: fill.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: W } }, { binding: 1, resource: { buffer: fp } }] }));
      pass.dispatchWorkgroups(fx, fy); pass.end();
      device.queue.submit([enc.finish()]);
    }
    const gemv = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: GEMV_WGSL }), entryPoint: 'main' } });
    const [gx, gy] = grid(rows, maxDim);
    const gp = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(gp, 0, new Uint32Array([rows, gx]));
    const gbg = device.createBindGroup({ layout: gemv.getBindGroupLayout(0), entries: [W, X, S, Y, gp].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const passBytes = bufBytes + COLS * 4 + rows * 8;
    const batch = (n: number) => {
      const enc = device!.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(gemv); pass.setBindGroup(0, gbg);
      for (let i = 0; i < n; i++) pass.dispatchWorkgroups(gx, gy);
      pass.end(); device!.queue.submit([enc.finish()]);
      return device!.queue.onSubmittedWorkDone();
    };
    await batch(2); // warm up, and the fill above finishes first
    check();
    let n = 1, bytes = 0, ms = 0, lastShown = 0;
    const s0 = performance.now();
    while (performance.now() - s0 < BUDGET_MS.stream) {
      const b0 = performance.now();
      await batch(n);
      const dt = performance.now() - b0;
      check();
      bytes += n * passBytes; ms += dt;
      n = Math.max(1, Math.min(512, Math.round(n * (80 / Math.max(1, dt)))));
      if (performance.now() - lastShown > 125) { lastShown = performance.now(); onValue(bytes / ms / 1e6); }
    }
    const streamGBs = bytes / ms / 1e6;
    onValue(streamGBs);

    // Known answer: 16 rows spread over the buffer against the CPU reference.
    const R = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    { const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(Y, 0, R, 0, rows * 4); device.queue.submit([enc.finish()]); }
    await R.mapAsync(GPUMapMode.READ);
    const got = new Float32Array(R.getMappedRange().slice(0));
    R.unmap();
    for (let i = 0; i < 16; i++) {
      const row = Math.floor((i * (rows - 1)) / 15);
      const want = referenceRow(row);
      if (!(Math.abs(got[row]! - want) <= Math.abs(want) * 1e-6)) {
        return { ok: false, reason: 'wrong', message: `This GPU returned wrong results: row ${row} came back ${got[row]} where ${want} was expected.` };
      }
    }
    [W, X, S, Y, R, fp, gp].forEach((b) => b.destroy());
    check();

    // ---------------------------------------------------------------------------- compute
    onStage('compute', STAGE_TEXT.compute);
    const N = 512;
    const A = device.createBuffer({ size: N * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const Bm = device.createBuffer({ size: N * N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const C = device.createBuffer({ size: N * N * 4, usage: GPUBufferUsage.STORAGE });
    const init = new Float32Array(N * N); for (let i = 0; i < init.length; i++) init[i] = ((pcg(i) & 255) - 128) / 128;
    device.queue.writeBuffer(A, 0, init); device.queue.writeBuffer(Bm, 0, init);
    const mm = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: MATMUL_WGSL }), entryPoint: 'main' } });
    const mbg = device.createBindGroup({ layout: mm.getBindGroupLayout(0), entries: [A, Bm, C].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const mmBatch = (k: number) => {
      const enc = device!.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(mm); pass.setBindGroup(0, mbg);
      for (let i = 0; i < k; i++) pass.dispatchWorkgroups(N / 16, N / 16);
      pass.end(); device!.queue.submit([enc.finish()]);
      return device!.queue.onSubmittedWorkDone();
    };
    await mmBatch(1);
    let k = 1, flops = 0, cms = 0;
    const c0 = performance.now();
    while (performance.now() - c0 < BUDGET_MS.compute) {
      const b0 = performance.now();
      await mmBatch(k);
      const dt = performance.now() - b0;
      check();
      flops += k * 2 * N ** 3; cms += dt;
      k = Math.max(1, Math.min(1024, Math.round(k * (80 / Math.max(1, dt)))));
    }
    [A, Bm, C].forEach((b) => b.destroy());

    // ---------------------------------------------------------------------------- project
    onStage('project', STAGE_TEXT.project);
    const proj = project(streamGBs, calibration('plain'));
    const projTurbo = project(streamGBs, calibration('turbo'));
    return {
      ok: true, streamGBs, computeGFlops: flops / cms / 1e6, bufferMiB: bufBytes / MiB,
      knownAnswer: { rows: 16, pass: true }, proj, projTurbo, secs: (performance.now() - t0) / 1000, date: new Date().toISOString().slice(0, 10),
    };
  } catch (e) {
    if (signal.aborted) {
      return signal.reason === 'hidden'
        ? { ok: false, reason: 'paused', message: 'Paused. Keep this tab in front and press Test again.' }
        : { ok: false, reason: 'stopped', message: 'Stopped. Nothing was measured.' };
    }
    if (lost) {
      return { ok: false, reason: 'lost', message: `${lost} Press Test again to retry.` };
    }
    if (e instanceof Stop) {
      return e.reason === 'paused' ? { ok: false, reason: 'paused', message: 'Paused. Keep this tab in front and press Test again.' }
        : e.reason === 'lost' ? { ok: false, reason: 'lost', message: `${e.message} Press Test again to retry.` }
        : { ok: false, reason: 'stopped', message: 'Stopped. Nothing was measured.' };
    }
    return { ok: false, reason: 'error', message: e instanceof Error ? e.message : String(e) };
  } finally {
    signal.removeEventListener('abort', onAbort);
    try { device?.destroy(); } catch { /* already gone */ }
  }
}

export { BUDGET_MS };
