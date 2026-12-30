// SPDX-License-Identifier: Apache-2.0
// Small kernels of the Llama-style decoder path: the group-32 embedding gather, the per-head
// QK-norm + RoPE + f16 KV store prologue, and the two-stage argmax.
//
// Also the shared helpers of the portable reduction policy. Every decoder kernel that reduces across
// a 32-lane group takes `reduce: 'subgroup' | 'workgroup'`. 'subgroup' is the shipped text, byte for
// byte. 'workgroup' (devices without the subgroups feature, or whose subgroup size excludes 32, or
// whose known-answer self test failed) never enables the feature and never names a subgroup builtin:
// it reduces in workgroup memory with barriers that every invocation reaches.

import { kvQ8RowWords, q8StoreTail } from '../kvQuant';

export type ReduceMode = 'subgroup' | 'workgroup';

/** Bytes of workgroup memory the batched tree reduction below may take (a quarter of the 16,384 B
 * the WebGPU specification guarantees, so the kernels it sits in stay inside the floor). */
export const WG_RED_CAP = 8192;

/** Slots (values reduced together) per batch for a workgroup of `wg` invocations. */
export const wgRedSlots = (wg: number, n: number, capBytes = WG_RED_CAP) => Math.max(1, Math.min(n, Math.floor(capBytes / (4 * wg))));

/**
 * WGSL lines that reduce one f32 per invocation per slot across each aligned 32-lane group of the
 * workgroup, in workgroup memory `arr` (f32, slots * wg entries), and bind the group's total to
 * `outs[i]` in every lane (what subgroupAdd / subgroupMax gave). When `lid === lane` (a workgroup of
 * exactly 32) the group base is 0. A tree: write, then strides
 * 16, 8, 4, 2, 1 with a barrier after each. Every barrier is unconditional; only the arithmetic
 * sits under `if (lane < stride)`, so control flow stays uniform wherever the caller's is.
 * More than `slots` values go through in successive batches (a leading barrier orders each batch's
 * writes after the previous batch's reads). `lid` is the local invocation index, `lane` = lid & 31.
 */
export function wgReduce32(wg: number, slots: number, ins: string[], outs: string[], op: 'sum' | 'max', ind: string,
  lid = 'lid', lane = 'lane', arr = 'wred'): string[] {
  if (wg % 32 || wg > 256) throw Error('wgReduce32: workgroup of a multiple of 32, at most 256');
  const comb = (a: string, b: string) => (op === 'sum' ? `${a} + ${b}` : `max(${a}, ${b})`);
  const L: string[] = [];
  for (let k = 0; k < ins.length; k += slots) {
    const n = Math.min(slots, ins.length - k);
    const at = (s: number, extra = '') => `${arr}[${s * wg}u + ${lid}${extra}]`;
    L.push(`${ind}workgroupBarrier();`);
    for (let s = 0; s < n; s++) L.push(`${ind}${at(s)} = ${ins[k + s]};`);
    L.push(`${ind}workgroupBarrier();`);
    for (const st of [16, 8, 4, 2, 1]) {
      L.push(`${ind}if (${lane} < ${st}u) {`);
      for (let s = 0; s < n; s++) L.push(`${ind}  ${at(s)} = ${comb(at(s), at(s, ` + ${st}u`))};`);
      L.push(`${ind}}`);
      L.push(`${ind}workgroupBarrier();`);
    }
    for (let s = 0; s < n; s++) L.push(`${ind}let ${outs[k + s]} = ${arr}[${s * wg}u${lid === lane ? '' : ` + (${lid} - ${lane})`}];`);
  }
  return L;
}

/** out[c, k] = dequant(embed[ids[c], k]); one thread per element, H/4 vec4s per column. */
export const EMBED_WGSL = /* wgsl */ `
struct P { H: u32, cols: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> wq: array<u32>;
@group(0) @binding(1) var<storage, read> sc: array<u32>;
@group(0) @binding(2) var<storage, read> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> outv: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> params: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let per = params.H / 4u;
  let i = gid.x;
  if (i >= per * params.cols) { return; }
  let c = i / per; let k4 = i % per;
  let row = ids[c];
  let word = wq[row * (params.H / 8u) + k4 / 2u];
  let sh = (k4 & 1u) * 16u;
  let si = row * (params.H / 32u) + k4 / 8u;
  let sp = unpack2x16float(sc[si >> 1u]);
  let s = select(sp.x, sp.y, (si & 1u) == 1u);
  let q = vec4<f32>((vec4<u32>(word >> sh) >> vec4<u32>(0u, 4u, 8u, 12u)) & vec4<u32>(15u)) - vec4<f32>(8.0);
  outv[i] = q * s;
}
`;

/** The K / V store of the prologue: f16 rows (the shipped text, `q8g` 0) or q8_0 head rows with groups of `q8g` (kvQuant.ts). */
function prologueStore(D: number, q8g: number, f16 = true): string {
  if (!q8g && !f16) {
    // portable-wg-f32: K / V rows are packed f16 pairs in a u32 cache (pack2x16float, low half = even element): the final values go through
    // `vals` (barrier first, so every rope read of it is done), then each even thread packs its pair. Barriers sit outside every branch.
    return `if (head < params.nq) {
    qOut[c * params.nq * ${D}u + head * ${D}u + d] = v;
  }
  workgroupBarrier();
  vals[d] = v;
  workgroupBarrier();
  if (head >= params.nq && (d & 1u) == 0u) {
    let pk = pack2x16float(vec2<f32>(vals[d], vals[d + 1u]));
    if (isK) { kc[((head - params.nq) * params.maxCtx + pos) * ${D / 2}u + (d >> 1u)] = pk; }
    else { vc[((head - params.nq - params.nkv) * params.maxCtx + pos) * ${D / 2}u + (d >> 1u)] = pk; }
  }`;
  }
  if (!q8g) {
    return `if (head < params.nq) {
    qOut[c * params.nq * ${D}u + head * ${D}u + d] = v;
  } else if (isK) {
    kc[((head - params.nq) * params.maxCtx + pos) * ${D}u + d] = f16(v);
  } else {
    vc[((head - params.nq - params.nkv) * params.maxCtx + pos) * ${D}u + d] = f16(v);
  }`;
  }
  return `if (head < params.nq) {
    qOut[c * params.nq * ${D}u + head * ${D}u + d] = v;
  }
${q8StoreTail(D, q8g, (isK) => (isK ? 'kc' : 'vc'), `(select(head - params.nq - params.nkv, head - params.nq, isK) * params.maxCtx + pos) * ${kvQ8RowWords(D, q8g)}u`)}`;
}

/**
 * The attention prologue for C columns at positions pos0 + c. One workgroup of D threads per
 * (head, column), heads ordered q heads, then k heads, then v heads, as the fused qkv rows are.
 * q and k heads: per-head RMSNorm with their own weight (when the model has QK-norm), then
 * rotate-half RoPE from a host-computed cos/sin table; q goes to qOut (f32), k to the f16 K cache.
 * v heads: straight to the f16 V cache. Cache layout per layer: [kvHead][maxCtx][D].
 */
export function prologueWgsl(D: number, qkNorm: boolean, rotary = D, rope = true, reduce: ReduceMode = 'subgroup', q8g = 0, f16 = true): string {
  if (reduce === 'workgroup') return prologueWgWgsl(D, qkNorm, rotary, rope, q8g, f16);
  if (!f16) throw Error('prologue: the f32 tier (no shader-f16) uses the workgroup reduction');
  // Partial rotary (Phi): rotate-half over the first `rotary` dims, the rest pass through. NoPE layers
  // (SmolLM3) skip the rotation.
  const half = rotary / 2;
  return /* wgsl */ `
enable f16;
enable subgroups;
struct P { nq: u32, nkv: u32, pos0: u32, maxCtx: u32, eps: f32, qkvStride: u32, rotary: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> qOut: array<f32>;
@group(0) @binding(2) var<storage, read_write> kc: array<${q8g ? 'u32' : 'f16'}>;
@group(0) @binding(3) var<storage, read_write> vc: array<${q8g ? 'u32' : 'f16'}>;
@group(0) @binding(4) var<storage, read> rope: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> nw: array<f32>;
@group(0) @binding(6) var<uniform> params: P;
var<workgroup> red: array<f32, ${D / 32}>;
var<workgroup> vals: array<f32, ${D}>;${q8g ? `
var<workgroup> qcode: array<u32, ${D}>;
var<workgroup> qabs: array<f32, ${D}>;` : ''}
@compute @workgroup_size(${D})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let head = wid.x; let c = wid.y;
  let pos = params.pos0 + c;
  var v = qkv[c * params.qkvStride + head * ${D}u + d];
  let isV = head >= params.nq + params.nkv;
  // Uniform per workgroup: every branch below depends on the workgroup id only.
  let isK = head >= params.nq && !isV;
  var ss = subgroupAdd(v * v);
  if (d % 32u == 0u) { red[d / 32u] = ss; }
  workgroupBarrier();
  var tot = 0.0;
  for (var i = 0u; i < ${D / 32}u; i = i + 1u) { tot = tot + red[i]; }
  // Without QK-norm the weight buffer holds ones (engine.ts), and reading it keeps the binding in
  // the auto layout.
  ${qkNorm ? `if (!isV) { v = v * inverseSqrt(tot / ${D}.0 + params.eps) * nw[select(0u, ${D}u, isK) + d]; }` : `if (!isV) { v = v * nw[select(0u, ${D}u, isK) + d]; }`}
  vals[d] = v;
  workgroupBarrier();
  ${rope ? `if (!isV && d < ${rotary}u) {
    let cs = rope[pos * ${half}u + (d % ${half}u)];
    let other = vals[select(d + ${half}u, d - ${half}u, d >= ${half}u)];
    v = select(v * cs.x - other * cs.y, v * cs.x + other * cs.y, d >= ${half}u);
  }` : `let keep = rope[0].x * 0.0 + f32(params.rotary) * 0.0; v = v + keep;`}
  ${prologueStore(D, q8g)}
}
`;
}

/** The prologue with the sum of squares reduced in workgroup memory: one tree over all D threads. */
function prologueWgWgsl(D: number, qkNorm: boolean, rotary: number, rope: boolean, q8g = 0, f16 = true): string {
  if (!f16 && q8g) throw new Error('prologue: kvQuant q8_0 needs shader-f16 (not available on portable-wg-f32)');
  if (!Number.isInteger(D) || D < 2 || (D & (D - 1)) !== 0) {
    throw new Error(`prologueWgWgsl: headDim must be a power of two >= 2, got ${D}`);
  }
  const half = rotary / 2;
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { nq: u32, nkv: u32, pos0: u32, maxCtx: u32, eps: f32, qkvStride: u32, rotary: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> qOut: array<f32>;
@group(0) @binding(2) var<storage, read_write> kc: array<${q8g || !f16 ? 'u32' : 'f16'}>;
@group(0) @binding(3) var<storage, read_write> vc: array<${q8g || !f16 ? 'u32' : 'f16'}>;
@group(0) @binding(4) var<storage, read> rope: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read> nw: array<f32>;
@group(0) @binding(6) var<uniform> params: P;
var<workgroup> red: array<f32, ${D}>;
var<workgroup> vals: array<f32, ${D}>;${q8g ? `
var<workgroup> qcode: array<u32, ${D}>;
var<workgroup> qabs: array<f32, ${D}>;` : ''}
@compute @workgroup_size(${D})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let head = wid.x; let c = wid.y;
  let pos = params.pos0 + c;
  var v = qkv[c * params.qkvStride + head * ${D}u + d];
  let isV = head >= params.nq + params.nkv;
  let isK = head >= params.nq && !isV;
  red[d] = v * v;
  workgroupBarrier();
  for (var s = ${D / 2}u; s > 0u; s = s >> 1u) {
    if (d < s) { red[d] = red[d] + red[d + s]; }
    workgroupBarrier();
  }
  let tot = red[0];
  ${qkNorm ? `if (!isV) { v = v * inverseSqrt(tot / ${D}.0 + params.eps) * nw[select(0u, ${D}u, isK) + d]; }` : `if (!isV) { v = v * nw[select(0u, ${D}u, isK) + d]; }`}
  vals[d] = v;
  workgroupBarrier();
  ${rope ? `if (!isV && d < ${rotary}u) {
    let cs = rope[pos * ${half}u + (d % ${half}u)];
    let other = vals[select(d + ${half}u, d - ${half}u, d >= ${half}u)];
    v = select(v * cs.x - other * cs.y, v * cs.x + other * cs.y, d >= ${half}u);
  }` : `let keep = rope[0].x * 0.0 + f32(params.rotary) * 0.0; v = v + keep;`}
  ${prologueStore(D, q8g, f16)}
}
`;
}

/** Sentinel token id emitted by argmax kernels if any logit is IEEE 754 NaN (prevents silent garbage tokens). */
export const ARGMAX_NAN_SENTINEL = 0xfffffffe;

/** Stage 1: each workgroup of 256 reduces 256 * PER logits to (value, index). */
export const ARGMAX_PER = 16;
export const ARGMAX_PARTIAL_WGSL = /* wgsl */ `
struct P { n: u32, cols: u32, stride: u32, parts: u32 }
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> part: array<vec2<u32>>;
@group(0) @binding(2) var<uniform> params: P;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let c = wid.y;
  let base = wid.x * ${256 * ARGMAX_PER}u;
  var best = -3.0e38; var bidx = 0xffffffffu; var hasNan = false;
  for (var j = 0u; j < ${ARGMAX_PER}u; j = j + 1u) {
    let i = base + j * 256u + t;
    if (i < params.n) {
      let v = logits[c * params.stride + i];
      if ((bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u) { hasNan = true; }
      else if (v > best) { best = v; bidx = i; }
    }
  }
  bv[t] = best; bi[t] = select(bidx, ${ARGMAX_NAN_SENTINEL}u, hasNan);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) {
      let ov = bv[t + s]; let oi = bi[t + s];
      if (bi[t] == ${ARGMAX_NAN_SENTINEL}u || oi == ${ARGMAX_NAN_SENTINEL}u) { bi[t] = ${ARGMAX_NAN_SENTINEL}u; }
      else if (ov > bv[t] || (ov == bv[t] && oi < bi[t])) { bv[t] = ov; bi[t] = oi; }
    }
    workgroupBarrier();
  }
  if (t == 0u) { part[c * params.parts + wid.x] = vec2<u32>(bitcast<u32>(bv[0]), bi[0]); }
}
`;
export const ARGMAX_FINAL_WGSL = /* wgsl */ `
struct P { n: u32, cols: u32, stride: u32, parts: u32 }
@group(0) @binding(0) var<storage, read> part: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> outIds: array<u32>;
@group(0) @binding(2) var<uniform> params: P;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let c = wid.x;
  var best = -3.0e38; var bidx = 0xffffffffu; var hasNan = false;
  for (var i = t; i < params.parts; i = i + 256u) {
    let p = part[c * params.parts + i]; let v = bitcast<f32>(p.x);
    if (p.y == ${ARGMAX_NAN_SENTINEL}u || (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u) { hasNan = true; }
    else if (v > best || (v == best && p.y < bidx)) { best = v; bidx = p.y; }
  }
  bv[t] = best; bi[t] = select(bidx, ${ARGMAX_NAN_SENTINEL}u, hasNan);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (t < s) {
      let ov = bv[t + s]; let oi = bi[t + s];
      if (bi[t] == ${ARGMAX_NAN_SENTINEL}u || oi == ${ARGMAX_NAN_SENTINEL}u) { bi[t] = ${ARGMAX_NAN_SENTINEL}u; }
      else if (ov > bv[t] || (ov == bv[t] && oi < bi[t])) { bv[t] = ov; bi[t] = oi; }
    }
    workgroupBarrier();
  }
  if (t == 0u) { outIds[c] = bi[0]; }
}
`;

/**
 * Opt-in repetition penalty, recorded into the decode step between the head GEMV and the argmax. One workgroup of 128
 * threads. `ring` = [count, token * 128]; `cfg` = [penalty (f32 bits), window]. The token being fed (ids[0], the previous
 * argmax) joins the window, then the most recent `window` DISTINCT tokens of the reply have their logit divided by the
 * penalty (positive) or multiplied by it (negative), the usual CTRL/HF rule. Only generated tokens count, never the prompt.
 * Distinct tokens only, so no two threads touch one logit. penalty <= 1 or window 0 changes nothing.
 */
export const REP_RING = 128;
export const REP_PENALTY_WGSL = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> logits: array<f32>;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> ring: array<u32>;
@group(0) @binding(3) var<storage, read> cfg: array<u32>;
@compute @workgroup_size(${REP_RING})
fn main(@builtin(local_invocation_index) t: u32) {
  let cnt = ring[0];
  let pen = bitcast<f32>(cfg[0]);
  let win = min(cfg[1], ${REP_RING}u);
  let cur = ids[0];
  var tok = 0xffffffffu;
  if (t == 0u) { tok = cur; } else if (t <= cnt) { tok = ring[1u + (cnt - t) % ${REP_RING}u]; }
  var live = t < win && tok != 0xffffffffu && pen > 1.0;
  if (live) {
    // a more recent slot holding the same token owns the update
    for (var u = 0u; u < t; u = u + 1u) {
      var o = 0xffffffffu;
      if (u == 0u) { o = cur; } else if (u <= cnt) { o = ring[1u + (cnt - u) % ${REP_RING}u]; }
      if (o == tok) { live = false; }
    }
  }
  if (live) {
    let v = logits[tok];
    logits[tok] = select(v * pen, v / pen, v > 0.0);
  }
  workgroupBarrier(); // every thread has read ring[] before thread 0 advances it
  if (t == 0u) { ring[1u + cnt % ${REP_RING}u] = cur; ring[0] = cnt + 1u; }
}
`;

/** Copy `n` floats from `src[srcOff..]` to `dst[dstOff..]`. Used to collect residual taps. */
export const COPY_ROW_WGSL = /* wgsl */ `
struct P { n: u32, srcOff: u32, dstOff: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  dst[params.dstOff + i] = src[params.srcOff + i];
}
`;
