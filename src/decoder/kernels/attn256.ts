// SPDX-License-Identifier: Apache-2.0
// Full-attention kernels for head_dim 256 with an output gate (Qwen3.5 `full_attention` layers: 8 query heads, 2 KV heads,
// partial rotary 64 of 256 dims, f16 KV, attn_output_gate). The shipped decoder kernels take head_dim 64 or 128, so these
// are the Wave 7A kill-test's own, written from the same schedules (kernels/attention.ts flash-decoding with a merge,
// kernels/attnPrefill.ts general prefill) with a lane owning 8 dims (two vec4) instead of 4. Not wired into the engine.
//
// qkv row of a token (the fused projection output): per query head [q 256 | gate 256] (8 * 512), then k (2 * 256), then v (2 * 256).
// KV cache per layer: [kvHead][maxCtx][256] f16, K and V in separate buffers. The output gate multiplies the merged attention
// output: out = attn * sigmoid(gate), f16, ready for the o-projection.

import { wgReduce32, type ReduceMode } from './misc';

export const A256 = { D: 256, NQ: 8, NKV: 2, G: 4, ROT: 64 } as const;
export const a256QkvRows = (nq: number = A256.NQ, nkv: number = A256.NKV) => nq * 2 * A256.D + 2 * nkv * A256.D;

const UNPACK4_WGSL = 'fn unpack4(u: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(u.x), unpack2x16float(u.y)); }';

/** QK-norm (RMSNorm with weight), partial rotate-half RoPE on the first 64 dims, K/V stores. Grid (nq + 2 nkv, T), 256 threads.
 *  Bindings: 0 qkv, 1 qOut [T][nq][256], 2 gOut [T][nq][256], 3 kc (f16 or packed u32), 4 vc (f16 or packed u32), 5 rope [maxCtx][32] vec2 (cos, sin), 6 nw [q 256 | k 256], 7 params. */
export function attn256PrologueWgsl(posBuf = false, f16 = true, ms = false): string {
  // ms (v0.4 generateMany): column t is one decode token of the stream in slot cmap[t] at position cmap[16 + t] (binding 8); the K / V caches hold
  // one [nkv][maxCtx][256] block per slot. Same expressions as a T = 1 decode column (rope offset 0), so the rows and q equal a single stream step.
  if (ms && posBuf) throw Error('attn256: the multi-stream prologue has no posIdx form');
  const kvBase = ms ? 'cmap[t] * nkv + ' : '';
  // Wave 9A: the RoPE position is pos0 + t + params.p0 (p0 = rope offset, 0 unless a pruned prefill moved the rows), or with posBuf the
  // original position posIdx[params.p1 + t] of a compacted column. K and V always go to row pos0 + t.
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { nq: u32, nkv: u32, pos0: u32, maxCtx: u32, eps: f32, stride: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> qOut: array<f32>;
@group(0) @binding(2) var<storage, read_write> gOut: array<f32>;
@group(0) @binding(3) var<storage, read_write> kc: array<${f16 ? 'f16' : 'u32'}>;
@group(0) @binding(4) var<storage, read_write> vc: array<${f16 ? 'f16' : 'u32'}>;
@group(0) @binding(5) var<storage, read> rope: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> nw: array<f32>;
@group(0) @binding(7) var<uniform> params: P;
${posBuf ? '@group(0) @binding(8) var<storage, read> posIdx: array<u32>;' : ''}${ms ? '@group(0) @binding(8) var<storage, read> cmap: array<u32>;' : ''}
var<workgroup> red: array<f32, 256>;
var<workgroup> vals: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let slot = wid.x; let t = wid.y;
  let pos = ${ms ? 'cmap[16u + t]' : 'params.pos0 + t'};
  let rp = ${posBuf ? 'posIdx[params.p1 + t]' : 'pos + params.p0'};
  let nq = params.nq; let nkv = params.nkv;
  let isQ = slot < nq;
  let isV = slot >= nq + nkv;
  let isK = !isQ && !isV;
  let rowb = t * params.stride;
  var v = 0.0;
  if (isQ) {
    v = qkv[rowb + slot * 512u + d];
    gOut[(t * nq + slot) * 256u + d] = qkv[rowb + slot * 512u + 256u + d];
  } else if (isK) {
    v = qkv[rowb + nq * 512u + (slot - nq) * 256u + d];
  } else {
    v = qkv[rowb + nq * 512u + nkv * 256u + (slot - nq - nkv) * 256u + d];
  }
  if (!isV) {
    red[d] = v * v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
      if (d < s) { red[d] = red[d] + red[d + s]; }
      workgroupBarrier();
    }
    v = v * inverseSqrt(red[0] / 256.0 + params.eps) * nw[select(0u, 256u, isK) + d];
    vals[d] = v;
    workgroupBarrier();
    if (d < 32u) {
      let cs = rope[rp * 32u + d];
      v = vals[d] * cs.x - vals[d + 32u] * cs.y;
    } else if (d < 64u) {
      let cs = rope[rp * 32u + d - 32u];
      v = vals[d] * cs.x + vals[d - 32u] * cs.y;
    }
  }
  ${f16 ? `if (isQ) {
    qOut[(t * nq + slot) * 256u + d] = v;
  } else if (isK) {
    kc[((${kvBase}slot - nq) * params.maxCtx + pos) * 256u + d] = f16(v);
  } else {
    vc[((${kvBase}slot - nq - nkv) * params.maxCtx + pos) * 256u + d] = f16(v);
  }` : `if (isQ) {
    qOut[(t * nq + slot) * 256u + d] = v;
  } else {
    workgroupBarrier();
    vals[d] = v;
    workgroupBarrier();
    if (d < 128u) {
      let pk = pack2x16float(vec2<f32>(vals[2u * d], vals[2u * d + 1u]));
      if (isK) { kc[((${kvBase}slot - nq) * params.maxCtx + pos) * 128u + d] = pk; }
      else { vc[((${kvBase}slot - nq - nkv) * params.maxCtx + pos) * 128u + d] = pk; }
    }
  }`}
}
`;
}

/** Host RoPE table [maxCtx][32] (cos, sin) for rotary 64 and the given base. */
export function attn256RopeTable(maxCtx: number, theta = 10000000): Float32Array {
  const tab = new Float32Array(maxCtx * 32 * 2);
  for (let p = 0; p < maxCtx; p++) for (let i = 0; i < 32; i++) {
    const a = p * Math.pow(theta, -(2 * i) / 64);
    tab[(p * 32 + i) * 2] = Math.cos(a); tab[(p * 32 + i) * 2 + 1] = Math.sin(a);
  }
  return tab;
}

/** Flash-decoding partials for one query token. Grid (chunks, kvHeads), 32 lanes, a lane owns dims 8 lane .. 8 lane + 7.
 *  Bindings: 0 q (vec4<f32> [nq][256]), 1 kc (vec4<f16> or vec2<u32>), 2 vc, 3 part (vec4<f32>, 65 per (head, chunk)), 4 params. */
export function attn256DecodeWgsl(U = 4, reduce: ReduceMode = 'subgroup', f16 = true, ms = false): string {
  // ms (v0.4 generateMany): grid (chunks of the longest stream, nkv, N); column t = wid.z reads the KV block of slot cmap[t] (binding 5) up to its own
  // position cmap[16 + t], params.p0 is nkv. A chunk past that position returns (uniformly per workgroup); every other chunk runs the T = 1 code.
  const G = A256.G;
  const gs = Array.from({ length: G }, (_, i) => i), us = Array.from({ length: U }, (_, i) => i);
  const wgr = reduce === 'workgroup';
  const qh = ms ? 't * params.nq + ' : '';
  const ld = (buf: string, idx: string) => (f16 ? `vec4<f32>(${buf}[${idx}])` : `unpack4(${buf}[${idx}])`);
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}${wgr ? '' : 'enable subgroups;\n'}struct P { nq: u32, maxCtx: u32, pos0: u32, chunk: u32, maxChunks: u32, scale: f32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<${f16 ? 'vec4<f16>' : 'vec2<u32>'}>;
@group(0) @binding(2) var<storage, read> vc: array<${f16 ? 'vec4<f16>' : 'vec2<u32>'}>;
@group(0) @binding(3) var<storage, read_write> part: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> params: P;${ms ? '\n@group(0) @binding(5) var<storage, read> cmap: array<u32>;' : ''}
${wgr ? `var<workgroup> wred: array<f32, ${U * 32}>;` : ''}
${f16 ? '' : UNPACK4_WGSL}
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let chunk = wid.x; let kvh = wid.y;${ms ? '\n  let t = wid.z;' : ''}
  let nPos = ${ms ? 'cmap[16u + t] + 1u' : 'params.pos0 + 1u'};
  let p0 = chunk * params.chunk;${ms ? '\n  if (p0 >= nPos) { return; }' : ''}
  let p1 = min(p0 + params.chunk, nPos);
  ${gs.map(g => `let qa${g} = q[(${qh}kvh * ${G}u + ${g}u) * 64u + lane * 2u] * params.scale; let qb${g} = q[(${qh}kvh * ${G}u + ${g}u) * 64u + lane * 2u + 1u] * params.scale;
  var m${g} = -3.0e38; var l${g} = 0.0; var a${g} = vec4<f32>(0.0); var b${g} = vec4<f32>(0.0);`).join('\n  ')}
  let base = ${ms ? '(cmap[t] * params.p0 + kvh) * params.maxCtx' : 'kvh * params.maxCtx'};
  var p = p0;
  for (; p + ${U}u <= p1; p = p + ${U}u) {
    ${us.map(u => `let ka${u} = ${ld('kc', `(base + p + ${u}u) * 64u + lane * 2u`)}; let kb${u} = ${ld('kc', `(base + p + ${u}u) * 64u + lane * 2u + 1u`)};
    let va${u} = ${ld('vc', `(base + p + ${u}u) * 64u + lane * 2u`)}; let vb${u} = ${ld('vc', `(base + p + ${u}u) * 64u + lane * 2u + 1u`)};`).join('\n    ')}
    ${gs.map(g => `{
      ${wgr
        ? wgReduce32(32, U, us.map(u => `dot(qa${g}, ka${u}) + dot(qb${g}, kb${u})`), us.map(u => `s${u}`), 'sum', '      ', 'lane', 'lane').join('\n')
        : us.map(u => `let s${u} = subgroupAdd(dot(qa${g}, ka${u}) + dot(qb${g}, kb${u}));`).join(' ')}
      let mx = max(m${g}, ${us.map(u => `s${u}`).reduce((a, b) => `max(${a}, ${b})`)});
      let cr = exp(m${g} - mx);
      ${us.map(u => `let e${u} = exp(s${u} - mx);`).join(' ')}
      l${g} = l${g} * cr + ${us.map(u => `e${u}`).join(' + ')};
      a${g} = a${g} * cr + ${us.map(u => `e${u} * va${u}`).join(' + ')};
      b${g} = b${g} * cr + ${us.map(u => `e${u} * vb${u}`).join(' + ')};
      m${g} = mx;
    }`).join('\n    ')}
  }
  for (; p < p1; p = p + 1u) {
    let ka = ${ld('kc', '(base + p) * 64u + lane * 2u')}; let kb = ${ld('kc', '(base + p) * 64u + lane * 2u + 1u')};
    let va = ${ld('vc', '(base + p) * 64u + lane * 2u')}; let vb = ${ld('vc', '(base + p) * 64u + lane * 2u + 1u')};
    ${gs.map(g => `{
      ${wgr
        ? wgReduce32(32, U, [`dot(qa${g}, ka) + dot(qb${g}, kb)`], ['s0'], 'sum', '      ', 'lane', 'lane').join('\n')
        : `let s0 = subgroupAdd(dot(qa${g}, ka) + dot(qb${g}, kb));`}
      let mx = max(m${g}, s0);
      let cr = exp(m${g} - mx); let e0 = exp(s0 - mx);
      l${g} = l${g} * cr + e0; a${g} = a${g} * cr + e0 * va; b${g} = b${g} * cr + e0 * vb; m${g} = mx;
    }`).join('\n    ')}
  }
  ${gs.map(g => `{
    let rec = ((${qh}kvh * ${G}u + ${g}u) * params.maxChunks + chunk) * 65u;
    part[rec + lane * 2u] = a${g}; part[rec + lane * 2u + 1u] = b${g};
    if (lane == 0u) { part[rec + 64u] = vec4<f32>(m${g}, l${g}, 0.0, 0.0); }
  }`).join('\n  ')}
}
`;
}

/** Fold the chunk partials and apply the output gate. Grid (nq, 1), 32 lanes. Bindings: 0 part, 1 gate (vec4<f32> [nq][256]), 2 out (vec4<f16> or vec4<f32> [nq][256]), 3 params. */
export function attn256MergeWgsl(f16 = true, ms = false): string {
  // ms (v0.4 generateMany): grid (nq, N); column t = wid.y folds its own chunks (position cmap[16 + t], binding 4) and writes its own rows.
  const hq = ms ? '(t * params.nq + h)' : 'h';
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { nq: u32, maxCtx: u32, pos0: u32, chunk: u32, maxChunks: u32, scale: f32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> part: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> gate: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outv: array<${f16 ? 'vec4<f16>' : 'vec4<f32>'}>;
@group(0) @binding(3) var<uniform> params: P;${ms ? '\n@group(0) @binding(4) var<storage, read> cmap: array<u32>;' : ''}
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let h = wid.x;${ms ? '\n  let t = wid.y;' : ''}
  let nPos = ${ms ? 'cmap[16u + t] + 1u' : 'params.pos0 + 1u'};
  let n = (nPos + params.chunk - 1u) / params.chunk;
  let rec0 = ${hq} * params.maxChunks;
  var M = -3.0e38;
  for (var i = 0u; i < n; i = i + 1u) { M = max(M, part[(rec0 + i) * 65u + 64u].x); }
  var L = 0.0; var a = vec4<f32>(0.0); var b = vec4<f32>(0.0);
  for (var i = 0u; i < n; i = i + 1u) {
    let ml = part[(rec0 + i) * 65u + 64u];
    let w = exp(ml.x - M);
    L = L + ml.y * w;
    a = a + part[(rec0 + i) * 65u + lane * 2u] * w;
    b = b + part[(rec0 + i) * 65u + lane * 2u + 1u] * w;
  }
  let ga = gate[${hq} * 64u + lane * 2u]; let gb = gate[${hq} * 64u + lane * 2u + 1u];
  let oa = a / L / (vec4<f32>(1.0) + exp(-ga));
  let ob = b / L / (vec4<f32>(1.0) + exp(-gb));
  outv[${hq} * 64u + lane * 2u] = ${f16 ? 'vec4<f16>(oa)' : 'oa'};
  outv[${hq} * 64u + lane * 2u + 1u] = ${f16 ? 'vec4<f16>(ob)' : 'ob'};
}
`;
}

/** Bytes of var<workgroup> the prefill kernel declares. */
export const attn256PrefillStorageBytes = (BK = 32, reduce: ReduceMode = 'subgroup', BQ = 8) =>
  BK * 65 * 8 + (reduce === 'workgroup' ? (128 + BQ * 128) * 4 : 0);

/**
 * Causal GQA prefill attention, head_dim 256, G = 4, with the output gate (general schedule of kernels/attnPrefill.ts).
 * One workgroup of 128 threads (4 x 32-lane groups) per (block of BQ query tokens, KV head); the groups split the BQ * 4 rows.
 * Keys in blocks of BK (32 or 16) staged in workgroup memory (vec4<f16> or packed vec2<u32>, always 8 B per vec4).
 * Bindings: 0 q (vec4<f32> [T][nq][256]), 1 kc, 2 vc (vec4<f16> or vec2<u32>),
 * 3 gate (vec4<f32> same layout as q), 4 out (f16 or f32 [T][nq * 256]), 5 params {nq, maxCtx, pos0, T, scale}. Grid (ceil(T / BQ), nkv).
 */
export function attn256PrefillWgsl(BQ = 8, reduce: ReduceMode = 'subgroup', f16 = true, BK = 32): string {
  const G = A256.G, ROWS = BQ * G;
  if (ROWS % 4) throw Error('attn256 prefill: BQ * 4 must be a multiple of 4');
  if (BK !== 32 && BK !== 16) throw Error('attn256 prefill: BK must be 32 or 16');
  const RPS = ROWS / 4, D4 = 64;
  const rs = Array.from({ length: RPS }, (_, i) => i);
  const wgr = reduce === 'workgroup';
  const kType = f16 ? 'vec4<f16>' : 'vec2<u32>';
  const kZero = f16 ? 'vec4<f16>(0.0h)' : 'vec2<u32>(0u)';
  const ld = (expr: string) => (f16 ? `vec4<f32>(${expr})` : `unpack4(${expr})`);
  const cv = (expr: string) => (f16 ? `f16(${expr})` : expr);
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}${wgr ? '' : 'enable subgroups;\n'}struct P { nq: u32, maxCtx: u32, pos0: u32, T: u32, p4: u32, scale: f32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<${kType}>;
@group(0) @binding(2) var<storage, read> vc: array<${kType}>;
@group(0) @binding(3) var<storage, read> gate: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> outv: array<${f16 ? 'f16' : 'f32'}>;
@group(0) @binding(5) var<uniform> params: P;
var<workgroup> ksh: array<${kType}, ${BK * (D4 + 1)}>;
${wgr ? `var<workgroup> wred: array<f32, 128>;\nvar<workgroup> psh: array<f32, ${RPS * 128}>;` : ''}
${f16 ? '' : UNPACK4_WGSL}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let kvh = wid.y;
  let tok0 = wid.x * ${BQ}u;
  let lane = t & 31u; let sg = t >> 5u;
  ${rs.map(r => `let qb${r} = (min(tok0 + (sg * ${RPS}u + ${r}u) / ${G}u, params.T - 1u) * params.nq + kvh * ${G}u + (sg * ${RPS}u + ${r}u) % ${G}u) * ${D4}u;`).join('\n  ')}
  let lastTok = min(tok0 + ${BQ}u, params.T) - 1u;
  let nKeys = params.pos0 + lastTok + 1u;
  ${rs.map(r => `var m${r} = -3.0e38; var l${r} = 0.0; var a${r} = vec4<f32>(0.0); var b${r} = vec4<f32>(0.0);
  let lim${r} = params.pos0 + tok0 + (sg * ${RPS}u + ${r}u) / ${G}u;`).join('\n  ')}
  let base = kvh * params.maxCtx;
  for (var kb = 0u; kb < nKeys; kb = kb + ${BK}u) {
    workgroupBarrier();
    for (var i = t; i < ${BK * D4}u; i = i + 128u) {
      let kk = kb + i / ${D4}u;
      var kv = ${kZero};
      if (kk < nKeys) { kv = kc[(base + kk) * ${D4}u + i % ${D4}u]; }
      ksh[(i / ${D4}u) * ${D4 + 1}u + i % ${D4}u] = kv;
    }
    workgroupBarrier();
    ${rs.map(r => `var s${r} = 0.0;`).join(' ')}
    ${BK < 32 ? `if (lane < ${BK}u) {` : ''}
    for (var i = 0u; i < ${D4}u; i = i + 1u) {
      let kv = ${ld(`ksh[${BK < 32 ? `min(lane, ${BK - 1}u)` : 'lane'} * ${D4 + 1}u + i]`)};
      ${rs.map(r => `s${r} = s${r} + dot(q[qb${r} + i], kv);`).join('\n      ')}
    }
    ${BK < 32 ? '}' : ''}
    let key = kb + lane;
    ${rs.map(r => `{
      let sv = select(-3.0e38, s${r} * params.scale, ${BK < 32 ? `lane < ${BK}u && ` : ''}key <= lim${r});
      ${wgr
        ? wgReduce32(128, 1, ['sv'], ['rmx'], 'max', '      ', 't', 'lane').join('\n') +
          `\n      let mx = max(m${r}, rmx);\n      let cr = exp(m${r} - mx);\n      s${r} = select(0.0, exp(sv - mx), ${BK < 32 ? `lane < ${BK}u && ` : ''}key <= lim${r});\n` +
          wgReduce32(128, 1, [`s${r}`], ['rsum'], 'sum', '      ', 't', 'lane').join('\n') +
          `\n      l${r} = l${r} * cr + rsum;\n      psh[${r * 128}u + t] = s${r};`
        : `let mx = max(m${r}, subgroupMax(sv));
      let cr = exp(m${r} - mx);
      s${r} = select(0.0, exp(sv - mx), ${BK < 32 ? `lane < ${BK}u && ` : ''}key <= lim${r});
      l${r} = l${r} * cr + subgroupAdd(s${r});`}
      a${r} = a${r} * cr; b${r} = b${r} * cr;
      m${r} = mx;
    }`).join('\n    ')}
    ${wgr ? 'workgroupBarrier();' : ''}
    for (var j = 0u; j < ${BK}u; j = j + 1u) {
      let vp = (base + min(kb + j, nKeys - 1u)) * ${D4}u + lane * 2u;
      let va = ${ld('vc[vp]')}; let vb = ${ld('vc[vp + 1u]')};
      ${rs.map(r => `{ let pj = ${wgr ? `psh[${r * 128}u + sg * 32u + j]` : `subgroupShuffle(s${r}, j)`}; a${r} = a${r} + pj * va; b${r} = b${r} + pj * vb; }`).join('\n      ')}
    }
  }
  ${rs.map(r => `{
    let row = sg * ${RPS}u + ${r}u; let tk = tok0 + row / ${G}u; let h = kvh * ${G}u + row % ${G}u;
    if (tk < params.T) {
      let gi = (tk * params.nq + h) * ${D4}u + lane * 2u;
      let oa = a${r} / l${r} / (vec4<f32>(1.0) + exp(-gate[gi])); let ob = b${r} / l${r} / (vec4<f32>(1.0) + exp(-gate[gi + 1u]));
      let o = (tk * params.nq + h) * 256u + lane * 8u;
      outv[o] = ${cv('oa.x')}; outv[o + 1u] = ${cv('oa.y')}; outv[o + 2u] = ${cv('oa.z')}; outv[o + 3u] = ${cv('oa.w')};
      outv[o + 4u] = ${cv('ob.x')}; outv[o + 5u] = ${cv('ob.y')}; outv[o + 6u] = ${cv('ob.z')}; outv[o + 7u] = ${cv('ob.w')};
    }
  }`).join('\n  ')}
}
`;
}

// ------------------------------------------------------------------------------------------------ CPU oracle (one layer, f64)
/** Round to the nearest f16 (ties to even), returned as a number: what the f16 KV cache holds. */
export function f16round(x: number): number {
  if (x === 0 || !Number.isFinite(x)) return x;
  const a = Math.abs(x), e = Math.max(Math.floor(Math.log2(a)), -14), q = 2 ** (e - 10);
  let r = a / q; const fl = Math.floor(r), diff = r - fl; r = diff > 0.5 || (diff === 0.5 && fl % 2 === 1) ? fl + 1 : fl;
  return Math.sign(x) * r * q;
}
/** Reference of the whole attention block from the fused qkv rows: QK-norm, partial RoPE, causal GQA softmax attention over `ctx0` cached (k, v) rows plus the T new ones, output gate. Returns [T][nq*256]. */
export function attn256Ref(qkv: Float32Array, T: number, pos0: number, nw: Float32Array, rope: Float32Array, kc: Float64Array[], vc: Float64Array[], eps = 1e-6, nq = A256.NQ, nkv = A256.NKV): Float64Array {
  const D = 256, stride = nq * 512 + 2 * nkv * 256;
  const norm = (x: Float64Array, w: number) => { let ss = 0; for (let d = 0; d < D; d++) ss += x[d] * x[d]; const r = 1 / Math.sqrt(ss / D + eps); return x.map((v, d) => v * r * nw[w + d]); };
  const rot = (x: Float64Array, pos: number) => {
    const o = Float64Array.from(x);
    for (let i = 0; i < 32; i++) {
      const c = rope[(pos * 32 + i) * 2], s = rope[(pos * 32 + i) * 2 + 1];
      o[i] = x[i] * c - x[i + 32] * s; o[i + 32] = x[i + 32] * c + x[i] * s;
    }
    return o;
  };
  // new K/V rows into the cache (kc[kvh][pos])
  for (let t = 0; t < T; t++) for (let g = 0; g < nkv; g++) {
    const k = Float64Array.from({ length: D }, (_, d) => qkv[t * stride + nq * 512 + g * 256 + d]);
    const v = Float64Array.from({ length: D }, (_, d) => qkv[t * stride + nq * 512 + nkv * 256 + g * 256 + d]);
    kc[g * 100000 + pos0 + t] = rot(norm(k, 256), pos0 + t).map(f16round); vc[g * 100000 + pos0 + t] = v.map(f16round);
  }
  const out = new Float64Array(T * nq * D), G = nq / nkv;
  for (let t = 0; t < T; t++) for (let h = 0; h < nq; h++) {
    const q = rot(norm(Float64Array.from({ length: D }, (_, d) => qkv[t * stride + h * 512 + d]), 0), pos0 + t);
    const gate = (d: number) => qkv[t * stride + h * 512 + 256 + d];
    const g = Math.floor(h / G), n = pos0 + t + 1, sc = new Float64Array(n);
    let mx = -Infinity;
    for (let p = 0; p < n; p++) { let s = 0; for (let d = 0; d < D; d++) s += q[d] * kc[g * 100000 + p][d]; sc[p] = s / Math.sqrt(D); mx = Math.max(mx, sc[p]); }
    let L = 0; for (let p = 0; p < n; p++) { sc[p] = Math.exp(sc[p] - mx); L += sc[p]; }
    for (let d = 0; d < D; d++) {
      let a = 0; for (let p = 0; p < n; p++) a += sc[p] * vc[g * 100000 + p][d];
      out[(t * nq + h) * D + d] = (a / L) / (1 + Math.exp(-gate(d)));
    }
  }
  return out;
}
