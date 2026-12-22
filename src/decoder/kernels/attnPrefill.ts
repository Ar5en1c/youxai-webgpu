// SPDX-License-Identifier: Apache-2.0
// Causal GQA prefill attention over the f16 KV cache (online softmax), the general form: any GQA ratio
// G and head_dim 64 or 128. kernels/attnTile.ts is the faster tiled form for G = 2, D = 128.
// One workgroup of 128 threads (4 x 32-lane subgroups) per (block of BQ query tokens, KV head); the
// subgroups split its BQ x G query rows. Keys go in blocks of 32 staged in workgroup memory (K only).
// Scores: lane j owns key j and dots it with each of its subgroup's query rows, read straight from
// global memory (uniform addresses). Softmax: one subgroupMax and one subgroupAdd per row per block.
// P.V: lane l owns dims DV*l..DV*l + DV - 1 (DV = D / 32), takes p_j by subgroupShuffle and reads V
// from global memory. Query token t sits at position pos0 + t and sees keys 0..pos0 + t.
// reduce 'workgroup' (no subgroups feature): the same schedule with the row max and row sum reduced in
// workgroup memory (misc.ts wgReduce32) and P handed to the P.V loop through workgroup memory instead
// of subgroupShuffle (attnPrefillWgWgsl below). Needs BK * (D / 4 + 1) * 8 + BQ * G * 128 B of workgroup
// memory (attnPrefillStorageBytes), 128 invocations.
import { wgReduce32, type ReduceMode } from './misc';
import { KV_Q8_DEQUANT_WGSL, q8LaneRead, q8Vec4Read } from '../kvQuant';

export const ATTN_PREFILL_DEFAULT = { BQ: 8, BK: 32, qGlobal: true, vGlobal: true };

/** Bytes of var<workgroup> the kernel declares: the K block, plus (workgroup form) one f32 per row per thread. */
export function attnPrefillStorageBytes(D: number, G: number, BQ: number, BK = 32, reduce: ReduceMode = 'subgroup'): number {
  const k = BK * (D / 4 + 1) * 8;
  return reduce === 'workgroup' ? k + ((BQ * G) / 4) * 128 * 4 : k;
}

/**
 * Which keys a query row may read, for models whose layers are not plain causal (LFM3). 'causal' (the default) is the text of every other model.
 *   window  causal and at most params.p6 positions back, itself included; keys no row of the block can read are skipped
 *   both    every key of the pass, before and after the query (pos0 + T keys)
 */
export type AttnPrefillMask = 'causal' | 'window' | 'both';
const maskText = (m: AttnPrefillMask) => ({
  nKeys: m === 'both' ? 'params.pos0 + params.T' : 'params.pos0 + lastTok + 1u',
  kb0: m === 'window' ? 'select(0u, (params.pos0 + tok0 + 1u - params.p6) / 32u * 32u, params.pos0 + tok0 + 1u > params.p6)' : '0u',
  sees: (r: number) => (m === 'both' ? 'key < nKeys' : m === 'window' ? `key <= lim${r} && key + params.p6 > lim${r}` : `key <= lim${r}`),
});

export function attnPrefillWgsl(D: number, G: number, BQ: number, BK: number, _qGlobal = true, _vGlobal = true, reduce: ReduceMode = 'subgroup', q8g = 0, f16 = true, mask: AttnPrefillMask = 'causal'): string {
  const mt = maskText(mask);
  if ((D !== 128 && D !== 64) || BK !== 32) throw Error('attnPrefill: D 64 or 128, BK 32');
  const ROWS = BQ * G;
  if (ROWS % 4) throw Error('attnPrefill: BQ * G must be a multiple of 4');
  if (reduce === 'workgroup') return attnPrefillWgWgsl(D, G, BQ, BK, q8g, f16, mask);
  if (!f16) throw Error('attnPrefill: the f32 tier (no shader-f16) uses the workgroup reduction');
  const RPS = ROWS / 4, D4 = D / 4, DV = D / 32;
  const F = DV === 4 ? 'vec4<f32>' : 'vec2<f32>';
  const rs = Array.from({ length: RPS }, (_, i) => i);
  // V for lane l: dims DV*l.., so one vec4 for D = 128, half of vec4 l/2 for D = 64.
  const vRead = q8g ? (pos: string) => q8LaneRead('vc', pos, D, q8g)
    : DV === 4 ? (pos: string) => `vec4<f32>(vc[(${pos}) * ${D4}u + lane])`
    : (pos: string) => `select(vec4<f32>(vc[(${pos}) * ${D4}u + lane / 2u]).xy, vec4<f32>(vc[(${pos}) * ${D4}u + lane / 2u]).zw, (lane & 1u) == 1u)`;
  return /* wgsl */ `
enable f16;
enable subgroups;
struct P { nq: u32, maxCtx: u32, pos0: u32, T: u32, p4: u32, scale: f32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<${q8g ? 'u32' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read> vc: array<${q8g ? 'u32' : 'vec4<f16>'}>;${q8g ? KV_Q8_DEQUANT_WGSL : ''}
@group(0) @binding(3) var<storage, read_write> outv: array<f32>;
@group(0) @binding(4) var<uniform> params: P;
var<workgroup> ksh: array<vec4<f16>, ${BK * (D4 + 1)}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let kvh = wid.y;
  let tok0 = wid.x * ${BQ}u;
  let lane = t & 31u; let sg = t >> 5u;
  ${rs.map(r => `let qb${r} = (min(tok0 + (sg * ${RPS}u + ${r}u) / ${G}u, params.T - 1u) * params.nq + kvh * ${G}u + (sg * ${RPS}u + ${r}u) % ${G}u) * ${D4}u;`).join('\n  ')}
  let lastTok = min(tok0 + ${BQ}u, params.T) - 1u;
  let nKeys = ${mt.nKeys};
  ${rs.map(r => `var m${r} = -3.0e38; var l${r} = 0.0; var a${r} = ${F}(0.0);
  let lim${r} = params.pos0 + tok0 + (sg * ${RPS}u + ${r}u) / ${G}u;`).join('\n  ')}
  let base = kvh * params.maxCtx;
  for (var kb = ${mt.kb0}; kb < nKeys; kb = kb + ${BK}u) {
    workgroupBarrier();
    for (var i = t; i < ${BK * D4}u; i = i + 128u) {
      let kk = kb + i / ${D4}u;
      var kv = vec4<f16>(0.0h);
      if (kk < nKeys) { kv = ${q8g ? `vec4<f16>(${q8Vec4Read('kc', 'base + kk', D, `i % ${D4}u`, q8g)})` : `kc[(base + kk) * ${D4}u + i % ${D4}u]`}; }
      ksh[(i / ${D4}u) * ${D4 + 1}u + i % ${D4}u] = kv;
    }
    workgroupBarrier();
    ${rs.map(r => `var s${r} = 0.0;`).join(' ')}
    for (var i = 0u; i < ${D4}u; i = i + 1u) {
      let kv = vec4<f32>(ksh[lane * ${D4 + 1}u + i]);
      ${rs.map(r => `s${r} = s${r} + dot(q[qb${r} + i], kv);`).join('\n      ')}
    }
    let key = kb + lane;
    ${rs.map(r => `{
      let sv = select(-3.0e38, s${r} * params.scale, ${mt.sees(r)});
      let mx = max(m${r}, subgroupMax(sv));
      let cr = exp(m${r} - mx);
      s${r} = exp(sv - mx);
      l${r} = l${r} * cr + subgroupAdd(s${r});
      a${r} = a${r} * cr;
      m${r} = mx;
    }`).join('\n    ')}
    for (var j = 0u; j < 32u; j = j + 1u) {
      let vv = ${vRead('base + min(kb + j, nKeys - 1u)')};
      ${rs.map(r => `a${r} = a${r} + subgroupShuffle(s${r}, j) * vv;`).join('\n      ')}
    }
  }
  ${rs.map(r => `{
    let row = sg * ${RPS}u + ${r}u; let tk = tok0 + row / ${G}u; let h = kvh * ${G}u + row % ${G}u;
    if (tk < params.T) { let o = a${r} / l${r}; for (var e = 0u; e < ${DV}u; e = e + 1u) { outv[(tk * params.nq + h) * ${D}u + lane * ${DV}u + e] = o[e]; } }
  }`).join('\n  ')}
}
`;
}

function attnPrefillWgWgsl(D: number, G: number, BQ: number, BK: number, q8g = 0, f16 = true, mask: AttnPrefillMask = 'causal'): string {
  const mt = maskText(mask);
  if (!f16 && q8g) throw Error('attnPrefill: kvQuant q8_0 needs shader-f16 (not available on portable-wg-f32)');
  const ROWS = BQ * G;
  const RPS = ROWS / 4, D4 = D / 4, DV = D / 32;
  const F = DV === 4 ? 'vec4<f32>' : 'vec2<f32>';
  const rs = Array.from({ length: RPS }, (_, i) => i);
  // portable-wg-f32: the cache is array<vec2<u32>> (a vec4<f16> row slice as two packed pairs); same bytes, same f16 values.
  const up = (e: string) => `vec4<f32>(unpack2x16float((${e}).x), unpack2x16float((${e}).y))`;
  const vRead = q8g ? (pos: string) => q8LaneRead('vc', pos, D, q8g)
    : !f16 ? (DV === 4 ? (pos: string) => up(`vc[(${pos}) * ${D4}u + lane]`)
      : (pos: string) => `select(${up(`vc[(${pos}) * ${D4}u + lane / 2u]`)}.xy, ${up(`vc[(${pos}) * ${D4}u + lane / 2u]`)}.zw, (lane & 1u) == 1u)`)
    : DV === 4 ? (pos: string) => `vec4<f32>(vc[(${pos}) * ${D4}u + lane])`
    : (pos: string) => `select(vec4<f32>(vc[(${pos}) * ${D4}u + lane / 2u]).xy, vec4<f32>(vc[(${pos}) * ${D4}u + lane / 2u]).zw, (lane & 1u) == 1u)`;
  const tree = (op: 'max' | 'sum', ins: string[], outs: string[]) => wgReduce32(128, RPS, ins, outs, op, '    ', 't', 'lane').join('\n');
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { nq: u32, maxCtx: u32, pos0: u32, T: u32, p4: u32, scale: f32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<${q8g ? 'u32' : f16 ? 'vec4<f16>' : 'vec2<u32>'}>;
@group(0) @binding(2) var<storage, read> vc: array<${q8g ? 'u32' : f16 ? 'vec4<f16>' : 'vec2<u32>'}>;${q8g ? KV_Q8_DEQUANT_WGSL : ''}
@group(0) @binding(3) var<storage, read_write> outv: array<f32>;
@group(0) @binding(4) var<uniform> params: P;
var<workgroup> ksh: array<${f16 ? 'vec4<f16>' : 'vec2<u32>'}, ${BK * (D4 + 1)}>;
var<workgroup> wred: array<f32, ${RPS * 128}>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let kvh = wid.y;
  let tok0 = wid.x * ${BQ}u;
  let lane = t & 31u; let sg = t >> 5u;
  ${rs.map(r => `let qb${r} = (min(tok0 + (sg * ${RPS}u + ${r}u) / ${G}u, params.T - 1u) * params.nq + kvh * ${G}u + (sg * ${RPS}u + ${r}u) % ${G}u) * ${D4}u;`).join('\n  ')}
  let lastTok = min(tok0 + ${BQ}u, params.T) - 1u;
  let nKeys = ${mt.nKeys};
  ${rs.map(r => `var m${r} = -3.0e38; var l${r} = 0.0; var a${r} = ${F}(0.0);
  let lim${r} = params.pos0 + tok0 + (sg * ${RPS}u + ${r}u) / ${G}u;`).join('\n  ')}
  let base = kvh * params.maxCtx;
  for (var kb = ${mt.kb0}; kb < nKeys; kb = kb + ${BK}u) {
    workgroupBarrier();
    for (var i = t; i < ${BK * D4}u; i = i + 128u) {
      let kk = kb + i / ${D4}u;
      var kv = ${f16 ? 'vec4<f16>(0.0h)' : 'vec2<u32>(0u)'};
      if (kk < nKeys) { kv = ${q8g ? `vec4<f16>(${q8Vec4Read('kc', 'base + kk', D, `i % ${D4}u`, q8g)})` : `kc[(base + kk) * ${D4}u + i % ${D4}u]`}; }
      ksh[(i / ${D4}u) * ${D4 + 1}u + i % ${D4}u] = kv;
    }
    workgroupBarrier();
    ${rs.map(r => `var s${r} = 0.0;`).join(' ')}
    for (var i = 0u; i < ${D4}u; i = i + 1u) {
      let kv = ${f16 ? `vec4<f32>(ksh[lane * ${D4 + 1}u + i])` : `vec4<f32>(unpack2x16float(ksh[lane * ${D4 + 1}u + i].x), unpack2x16float(ksh[lane * ${D4 + 1}u + i].y))`};
      ${rs.map(r => `s${r} = s${r} + dot(q[qb${r} + i], kv);`).join('\n      ')}
    }
    let key = kb + lane;
    ${rs.map(r => `let sv${r} = select(-3.0e38, s${r} * params.scale, ${mt.sees(r)});`).join('\n    ')}
${tree('max', rs.map(r => `sv${r}`), rs.map(r => `bm${r}`))}
    ${rs.map(r => `let mx${r} = max(m${r}, bm${r});
    let cr${r} = exp(m${r} - mx${r});
    s${r} = exp(sv${r} - mx${r});
    a${r} = a${r} * cr${r};
    m${r} = mx${r};`).join('\n    ')}
${tree('sum', rs.map(r => `s${r}`), rs.map(r => `bs${r}`))}
    ${rs.map(r => `l${r} = l${r} * cr${r} + bs${r};`).join('\n    ')}
    workgroupBarrier();
    ${rs.map(r => `wred[${r * 128}u + t] = s${r};`).join('\n    ')}
    workgroupBarrier();
    for (var j = 0u; j < 32u; j = j + 1u) {
      let vv = ${vRead('base + min(kb + j, nKeys - 1u)')};
      ${rs.map(r => `a${r} = a${r} + wred[${r * 128}u + sg * 32u + j] * vv;`).join('\n      ')}
    }
  }
  ${rs.map(r => `{
    let row = sg * ${RPS}u + ${r}u; let tk = tok0 + row / ${G}u; let h = kvh * ${G}u + row % ${G}u;
    if (tk < params.T) { let o = a${r} / l${r}; for (var e = 0u; e < ${DV}u; e = e + 1u) { outv[(tk * params.nq + h) * ${D}u + lane * ${DV}u + e] = o[e]; } }
  }`).join('\n  ')}
}
`;
}
