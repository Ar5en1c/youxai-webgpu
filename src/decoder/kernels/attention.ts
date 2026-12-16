// SPDX-License-Identifier: Apache-2.0
// Grouped-query decode attention over an f16 KV cache, split over key chunks (flash-decoding), plus
// the merge. One 32-lane workgroup per (key chunk, KV head, query column) runs all G query heads that
// share the KV head: lane l owns dims DV*l .. DV*l + DV - 1 (DV = D / 32: 4 for D = 128, 2 for D = 64),
// so each position's K and V rows are read once, fully coalesced, and serve all G heads. Online softmax
// in registers, no barriers. Each workgroup writes (acc[D], m, l) per query head; the merge kernel folds
// the chunks. Query column c sees keys 0..pos0 + c (causal), which makes the same kernel serve decode
// (C = 1), verify widths, and a simple prefill.
// reduce 'workgroup' is the portable fallback (no subgroups feature): same kernel, scores summed through
// workgroup memory with barriers (attnDecodeWgWgsl below).
import { wgReduce32, wgRedSlots, type ReduceMode } from './misc';
import { KV_Q8_DEQUANT_WGSL, q8LaneRead } from '../kvQuant';

/** Partial record per (column, head, chunk): 32 lane vectors of DV accumulators, then (m, l, ..):
 * 33 vectors of DV f32. Returned in f32 units for buffer sizing. */
export const partStride = (D: number) => 33 * (D / 32);

function vt(D: number) {
  if (D !== 128 && D !== 64) throw Error('attention: head_dim 64 or 128');
  return D === 128 ? { DV: 4, F: 'vec4<f32>', H: 'vec4<f16>', zero: 'vec4<f32>(0.0)' } : { DV: 2, F: 'vec2<f32>', H: 'vec2<f16>', zero: 'vec2<f32>(0.0)' };
}

/** The cache read of one lane: f16 rows (vec4<f16> / vec2<f16> per lane, the shipped text) or the q8_0 head rows of decoder/kvQuant.ts, dequantized to f32. */
function laneRead(D: number, q8g: number, F: string, buf: string, pos: string, f16 = true): string {
  if (q8g) return q8LaneRead(buf, pos, D, q8g);
  if (f16) return `${F}(${buf}[(${pos}) * 32u + lane])`;
  // portable-wg-f32: the same f16 rows as packed u32 pairs (pack2x16float low half first), unpacked to f32. Row = D / 2 words, lane owns DV / 2 words.
  return D === 128
    ? `vec4<f32>(unpack2x16float(${buf}[(${pos}) * 64u + lane * 2u]), unpack2x16float(${buf}[(${pos}) * 64u + lane * 2u + 1u]))`
    : `unpack2x16float(${buf}[(${pos}) * 32u + lane])`;
}

export function attnDecodeWgsl(D: number, G: number, U: number, reduce: ReduceMode = 'subgroup', q8g = 0, f16 = true): string {
  if (reduce === 'workgroup') return attnDecodeWgWgsl(D, G, U, q8g, f16);
  if (!f16) throw Error('attention: the f32 tier (no shader-f16) uses the workgroup reduction');
  const { DV, F, H, zero } = vt(D);
  const kvT = q8g ? 'u32' : H;
  const gs = Array.from({ length: G }, (_, i) => i);
  const us = Array.from({ length: U }, (_, i) => i);
  const S = partStride(D);
  return /* wgsl */ `
enable f16;
enable subgroups;
struct P { nq: u32, maxCtx: u32, pos0: u32, chunk: u32, maxChunks: u32, scale: f32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> q: array<${F}>;
@group(0) @binding(1) var<storage, read> kc: array<${kvT}>;
@group(0) @binding(2) var<storage, read> vc: array<${kvT}>;${q8g ? KV_Q8_DEQUANT_WGSL : ''}
@group(0) @binding(3) var<storage, read_write> part: array<${F}>;
@group(0) @binding(4) var<uniform> params: P;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let chunk = wid.x; let kvh = wid.y; let c = wid.z;
  let nPos = params.pos0 + c + 1u;
  let p0 = chunk * params.chunk;
  let p1 = min(p0 + params.chunk, nPos);
  ${gs.map(g => `let q${g} = q[(c * params.nq + kvh * ${G}u + ${g}u) * 32u + lane] * params.scale;
  var m${g} = -3.0e38; var l${g} = 0.0; var a${g} = ${zero};`).join('\n  ')}
  let base = kvh * params.maxCtx;
  var p = p0;
  for (; p + ${U}u <= p1; p = p + ${U}u) {
    ${us.map(u => `let k${u} = ${laneRead(D, q8g, F, 'kc', `base + p + ${u}u`)};
    let v${u} = ${laneRead(D, q8g, F, 'vc', `base + p + ${u}u`)};`).join('\n    ')}
    ${gs.map(g => `{
      ${us.map(u => `let s${u} = subgroupAdd(dot(q${g}, k${u}));`).join(' ')}
      let mx = max(m${g}, ${us.map(u => `s${u}`).reduce((a, b) => `max(${a}, ${b})`)});
      let cr = exp(m${g} - mx);
      ${us.map(u => `let e${u} = exp(s${u} - mx);`).join(' ')}
      l${g} = l${g} * cr + ${us.map(u => `e${u}`).join(' + ')};
      a${g} = a${g} * cr + ${us.map(u => `e${u} * v${u}`).join(' + ')};
      m${g} = mx;
    }`).join('\n    ')}
  }
  for (; p < p1; p = p + 1u) {
    let k0 = ${laneRead(D, q8g, F, 'kc', 'base + p')};
    let v0 = ${laneRead(D, q8g, F, 'vc', 'base + p')};
    ${gs.map(g => `{
      let s0 = subgroupAdd(dot(q${g}, k0));
      let mx = max(m${g}, s0);
      let cr = exp(m${g} - mx); let e0 = exp(s0 - mx);
      l${g} = l${g} * cr + e0; a${g} = a${g} * cr + e0 * v0; m${g} = mx;
    }`).join('\n    ')}
  }
  ${gs.map(g => `{
    let rec = ((c * params.nq + kvh * ${G}u + ${g}u) * params.maxChunks + chunk) * 33u;
    part[rec + lane] = a${g};
    if (lane == 0u) { var ml = ${zero}; ml.x = m${g}; ml.y = l${g}; part[rec + 32u] = ml; }
  }`).join('\n  ')}
}
`;
}

/**
 * The same kernel with every score's 32-lane sum done in workgroup memory (misc.ts wgReduce32) instead
 * of subgroupAdd: per iteration the G * U partial dots go through one batched tree (7 barriers), then
 * each head folds its U scores exactly as above. The workgroup is still exactly 32 invocations. Every
 * loop bound depends on workgroup id and uniforms only, so the barriers sit in uniform control flow.
 */
function attnDecodeWgWgsl(D: number, G: number, U: number, q8g = 0, f16 = true): string {
  if (!f16 && q8g) throw Error('attention: kvQuant q8_0 needs shader-f16 (not available on portable-wg-f32)');
  const { F, H, zero } = vt(D);
  const kvT = q8g || !f16 ? 'u32' : H;
  const gs = Array.from({ length: G }, (_, i) => i);
  const us = Array.from({ length: U }, (_, i) => i);
  const mainSlots = wgRedSlots(32, G * U), tailSlots = wgRedSlots(32, G);
  const slots = Math.max(mainSlots, tailSlots);
  const red = (sl: number, ins: string[], outs: string[]) => wgReduce32(32, sl, ins, outs, 'sum', '    ', 'lane', 'lane').join('\n');
  const mainIns = gs.flatMap(g => us.map(u => `dot(q${g}, k${u})`)), mainOuts = gs.flatMap(g => us.map(u => `s${g}_${u}`));
  const tailIns = gs.map(g => `dot(q${g}, k0)`), tailOuts = gs.map(g => `t${g}`);
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { nq: u32, maxCtx: u32, pos0: u32, chunk: u32, maxChunks: u32, scale: f32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> q: array<${F}>;
@group(0) @binding(1) var<storage, read> kc: array<${kvT}>;
@group(0) @binding(2) var<storage, read> vc: array<${kvT}>;${q8g ? KV_Q8_DEQUANT_WGSL : ''}
@group(0) @binding(3) var<storage, read_write> part: array<${F}>;
@group(0) @binding(4) var<uniform> params: P;
var<workgroup> wred: array<f32, ${slots * 32}>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let chunk = wid.x; let kvh = wid.y; let c = wid.z;
  let nPos = params.pos0 + c + 1u;
  let p0 = chunk * params.chunk;
  let p1 = min(p0 + params.chunk, nPos);
  ${gs.map(g => `let q${g} = q[(c * params.nq + kvh * ${G}u + ${g}u) * 32u + lane] * params.scale;
  var m${g} = -3.0e38; var l${g} = 0.0; var a${g} = ${zero};`).join('\n  ')}
  let base = kvh * params.maxCtx;
  var p = p0;
  for (; p + ${U}u <= p1; p = p + ${U}u) {
    ${us.map(u => `let k${u} = ${laneRead(D, q8g, F, 'kc', `base + p + ${u}u`, f16)};
    let v${u} = ${laneRead(D, q8g, F, 'vc', `base + p + ${u}u`, f16)};`).join('\n    ')}
${red(mainSlots, mainIns, mainOuts)}
    ${gs.map(g => `{
      let mx = max(m${g}, ${us.map(u => `s${g}_${u}`).reduce((a, b) => `max(${a}, ${b})`)});
      let cr = exp(m${g} - mx);
      ${us.map(u => `let e${u} = exp(s${g}_${u} - mx);`).join(' ')}
      l${g} = l${g} * cr + ${us.map(u => `e${u}`).join(' + ')};
      a${g} = a${g} * cr + ${us.map(u => `e${u} * v${u}`).join(' + ')};
      m${g} = mx;
    }`).join('\n    ')}
  }
  for (; p < p1; p = p + 1u) {
    let k0 = ${laneRead(D, q8g, F, 'kc', 'base + p', f16)};
    let v0 = ${laneRead(D, q8g, F, 'vc', 'base + p', f16)};
${red(tailSlots, tailIns, tailOuts)}
    ${gs.map(g => `{
      let s0 = t${g};
      let mx = max(m${g}, s0);
      let cr = exp(m${g} - mx); let e0 = exp(s0 - mx);
      l${g} = l${g} * cr + e0; a${g} = a${g} * cr + e0 * v0; m${g} = mx;
    }`).join('\n    ')}
  }
  ${gs.map(g => `{
    let rec = ((c * params.nq + kvh * ${G}u + ${g}u) * params.maxChunks + chunk) * 33u;
    part[rec + lane] = a${g};
    if (lane == 0u) { var ml = ${zero}; ml.x = m${g}; ml.y = l${g}; part[rec + 32u] = ml; }
  }`).join('\n  ')}
}
`;
}

/** Fold the chunk partials: one workgroup of 32 per (query head, column); writes out [C][nq * D]. */
// NVIDIA lane (Nov 18 2026): U > 1 issues U partials' loads before folding them, in the same order,
// so the fold is the same sequence of f32 operations (bit-identical) with U loads in flight instead
// of one. U = 1 is the shipped text to the byte.
export const ATTN_MERGE_WGSL = (out16: boolean, D = 128, U = 1) => {
  const { DV, F, H, zero } = vt(D);
  const S = partStride(D);
  if (U > 1) return attnMergeUnrolled(out16, D, U);
  return /* wgsl */ `
${out16 ? 'enable f16;' : ''}
struct P { nq: u32, maxCtx: u32, pos0: u32, chunk: u32, maxChunks: u32, scale: f32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> part: array<${F}>;
@group(0) @binding(1) var<storage, read_write> outv: array<${out16 ? H : F}>;
@group(0) @binding(2) var<uniform> params: P;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let h = wid.x; let c = wid.y;
  let nPos = params.pos0 + c + 1u;
  let n = (nPos + params.chunk - 1u) / params.chunk;
  let rec0 = (c * params.nq + h) * params.maxChunks;
  var M = -3.0e38;
  for (var i = 0u; i < n; i = i + 1u) { M = max(M, part[(rec0 + i) * 33u + 32u].x); }
  var L = 0.0; var acc = ${zero};
  for (var i = 0u; i < n; i = i + 1u) {
    let ml = part[(rec0 + i) * 33u + 32u];
    let w = exp(ml.x - M);
    L = L + ml.y * w;
    acc = acc + part[(rec0 + i) * 33u + lane] * w;
  }
  outv[(c * params.nq + h) * 32u + lane] = ${out16 ? `${H}(acc / L)` : 'acc / L'};
}
`;
};

function attnMergeUnrolled(out16: boolean, D: number, U: number): string {
  const { F, H, zero } = vt(D);
  const us = Array.from({ length: U }, (_, i) => i);
  return /* wgsl */ `
${out16 ? 'enable f16;' : ''}
struct P { nq: u32, maxCtx: u32, pos0: u32, chunk: u32, maxChunks: u32, scale: f32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> part: array<${F}>;
@group(0) @binding(1) var<storage, read_write> outv: array<${out16 ? H : F}>;
@group(0) @binding(2) var<uniform> params: P;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let h = wid.x; let c = wid.y;
  let nPos = params.pos0 + c + 1u;
  let n = (nPos + params.chunk - 1u) / params.chunk;
  let nU = (n / ${U}u) * ${U}u;
  let rec0 = (c * params.nq + h) * params.maxChunks;
  var M = -3.0e38;
  for (var i = 0u; i < nU; i = i + ${U}u) {
${us.map((u) => `    let x${u} = part[(rec0 + i + ${u}u) * 33u + 32u].x;`).join('\n')}
${us.map((u) => `    M = max(M, x${u});`).join('\n')}
  }
  for (var i = nU; i < n; i = i + 1u) { M = max(M, part[(rec0 + i) * 33u + 32u].x); }
  var L = 0.0; var acc = ${zero};
  for (var i = 0u; i < nU; i = i + ${U}u) {
${us.map((u) => `    let ml${u} = part[(rec0 + i + ${u}u) * 33u + 32u];
    let pv${u} = part[(rec0 + i + ${u}u) * 33u + lane];`).join('\n')}
${us.map((u) => `    let w${u} = exp(ml${u}.x - M);
    L = L + ml${u}.y * w${u};
    acc = acc + pv${u} * w${u};`).join('\n')}
  }
  for (var i = nU; i < n; i = i + 1u) {
    let ml = part[(rec0 + i) * 33u + 32u];
    let w = exp(ml.x - M);
    L = L + ml.y * w;
    acc = acc + part[(rec0 + i) * 33u + lane] * w;
  }
  outv[(c * params.nq + h) * 32u + lane] = ${out16 ? `${H}(acc / L)` : 'acc / L'};
}
`;
}
