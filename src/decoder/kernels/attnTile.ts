// SPDX-License-Identifier: Apache-2.0
// Causal GQA prefill attention, tiled like a GEMM (flash attention with outer-product register tiles).
// One workgroup of 256 threads per (64 / G query tokens, KV head): its 64 query rows (row = token * G
// + g) walk the keys in blocks of 32. head_dim D is 64 or 128. When G does not divide 64 (G = 3: Llama
// 3.2 3B, Phi-4-mini) the workgroup takes floor(64 / G) tokens and its last 64 mod G rows idle.
// (From arms/qwen3-gen2, Nov 14; the G-not-dividing-64 case added in arms/decoder.)
//   S phase: thread (rg = t / 16, kg = t % 16) computes rows 4rg..4rg+3 x keys 2kg, 2kg+1 by outer
//            products over d from k-major tiles Qs[d][row] and Ks[d][key] (f16).
//   softmax: each row's 32 scores live in 16 consecutive lanes; max and sum by subgroupShuffleXor
//            1, 2, 4, 8. P (f16) and the per-row rescale go through workgroup memory.
//   PV phase: thread (rq = t % 16, dq = t / 16) owns rows 4rq..4rq+3 x dims D/16 * dq .. + D/16,
//            outer products over the block's keys from Ps[key][row] and Vs[key][d].
// Every workgroup store is a whole vec4 (a component store may be implemented as a vector store, and
// neighbouring threads would race): Q and K are transposed 4 x 4 in registers before they are stored.
// Query token t is at position pos0 + t and sees keys 0..pos0 + t. Scores and accumulators are f32.
//
// reduce 'workgroup' (no subgroups feature): the four shuffle-xor rounds of the max and of the sum become an
// all-gather through one f32 workgroup array, one row component at a time (every thread writes its value, a
// barrier, every thread reads the 16 values of its row group, combines them in registers, a barrier). The
// 16 values are combined as the balanced pairwise tree the xor butterfly computes (adds commute), so all 16
// lanes agree bit for bit and match the subgroup build up to compiler contraction (measured on an Apple M1:
// 1e-7 relative in f32 output, f16 output within one f16 rounding step). That adds 256 * 4 B of workgroup memory;
// attnTileStorageBytes says what the kernel declares (32,512 B at head_dim 128, inside a 32 KiB device),
// and the engine falls back to the general kernel (attnPrefill.ts) when it does not fit.
import type { ReduceMode } from './misc';
import { KV_Q8_DEQUANT_WGSL, q8Vec4Read } from '../kvQuant';

export const ATTN_TILE = { ROWS: 64, BK: 32 };

/** Bytes of var<workgroup> the kernel declares (f16 vec4 tiles, f32 corr and lsum, and the workgroup form's gather scratch). */
export function attnTileStorageBytes(D: number, G: number, reduce: ReduceMode = 'subgroup'): number {
  const R = 64, BK = 32, QP = R + 4, KP = BK + 4;
  const base = D * QP * 2 + Math.max(D * KP, BK * D) * 2 + BK * QP * 2 + R * 4 + R * 4;
  return reduce === 'workgroup' ? base + 256 * 4 : base;
}
export const attnTileTokens = (G: number) => Math.floor(64 / G);

export function attnTileWgsl(D: number, G: number, out16 = false, reduce: ReduceMode = 'subgroup', q8g = 0): string {
  if ((D !== 128 && D !== 64) || G > 16) throw Error('attnTile: D 64 or 128, G up to 16');
  const R = 64, BK = 32, TPW = Math.floor(64 / G), LIVE = TPW * G, D4 = D / 4, NV = D / 64; // vec4 of output dims per PV thread
  const QP = R + 4, KP = BK + 4;
  const nvs = Array.from({ length: NV }, (_, v) => v);
  const rs = [0, 1, 2, 3];
  const wgr = reduce === 'workgroup';
  // The 16 lanes of a row group (kg = 0..15) reduce one vec4 component at a time through `bred`: the pairwise
  // tree ((v0 v1)(v2 v3))((v4 v5)(v6 v7)) ... of the xor butterfly (strides 1, 2, 4, 8).
  const pair = (vs: string[], comb: (a: string, b: string) => string): string =>
    vs.length === 1 ? vs[0] : comb(pair(vs.slice(0, vs.length / 2), comb), pair(vs.slice(vs.length / 2), comb));
  const gather = (v: string, comb: (a: string, b: string) => string) => ['x', 'y', 'z', 'w'].flatMap(c => [
    'workgroupBarrier();', `bred[t] = ${v}.${c};`, 'workgroupBarrier();',
    `${v}.${c} = ${pair(Array.from({ length: 16 }, (_, i) => `bred[(t & 0xfffffff0u) + ${i}u]`), comb)};`,
  ]).join('\n    ');
  const sgEnable = wgr ? '' : 'enable subgroups;\n';
  const bredDecl = wgr ? 'var<workgroup> bred: array<f32, 256>;\n' : '';
  const maxReduce = wgr ? gather('bx', (a, b) => `max(${a}, ${b})`)
    : `bx = max(bx, subgroupShuffleXor(bx, 1u)); bx = max(bx, subgroupShuffleXor(bx, 2u));
    bx = max(bx, subgroupShuffleXor(bx, 4u)); bx = max(bx, subgroupShuffleXor(bx, 8u));`;
  const sumReduce = wgr ? gather('ls', (a, b) => `(${a} + ${b})`)
    : `ls = ls + subgroupShuffleXor(ls, 1u); ls = ls + subgroupShuffleXor(ls, 2u);
    ls = ls + subgroupShuffleXor(ls, 4u); ls = ls + subgroupShuffleXor(ls, 8u);`;
  return /* wgsl */ `
enable f16;
${sgEnable}struct P { nq: u32, maxCtx: u32, pos0: u32, T: u32, p4: u32, scale: f32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kc: array<${q8g ? 'u32' : 'vec4<f16>'}>;
@group(0) @binding(2) var<storage, read> vc: array<${q8g ? 'u32' : 'vec4<f16>'}>;${q8g ? KV_Q8_DEQUANT_WGSL : ''}
@group(0) @binding(3) var<storage, read_write> outv: array<${out16 ? 'vec4<f16>' : 'vec4<f32>'}>;
@group(0) @binding(4) var<uniform> params: P;
var<workgroup> qs: array<vec4<f16>, ${(D * QP) / 4}>;
var<workgroup> kvs: array<vec4<f16>, ${Math.max(D * KP, BK * D) / 4}>;
var<workgroup> ps: array<vec4<f16>, ${(BK * QP) / 4}>;
var<workgroup> corr: array<f32, ${R}>;
var<workgroup> lsum: array<f32, ${R}>;
${bredDecl}@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let kvh = wid.y;
  let tok0 = wid.x * ${TPW}u;
  for (var it = t; it < ${(R / 4) * D4}u; it = it + 256u) {
    let rgq = it / ${D4}u; let dq4 = it % ${D4}u;
    var m = mat4x4<f32>();
    for (var r = 0u; r < 4u; r = r + 1u) {
      let row = 4u * rgq + r; let tk = tok0 + row / ${G}u;
      if (tk < params.T && row < ${LIVE}u) {
        let b = (tk * params.nq + kvh * ${G}u + row % ${G}u) * ${D}u + dq4 * 4u;
        m[r] = vec4<f32>(q[b], q[b + 1u], q[b + 2u], q[b + 3u]) * params.scale;
      }
    }
    for (var e = 0u; e < 4u; e = e + 1u) {
      qs[((dq4 * 4u + e) * ${QP}u + 4u * rgq) >> 2u] = vec4<f16>(vec4<f32>(m[0][e], m[1][e], m[2][e], m[3][e]));
    }
  }
  if (t < ${R}u) { lsum[t] = 0.0; }
  let rg = t / 16u; let kg = t % 16u;
  let rq = t % 16u; let dq = t / 16u;
  var m0 = -3.0e38; var m1 = -3.0e38; var m2 = -3.0e38; var m3 = -3.0e38;
  ${nvs.map(v => rs.map(r => `var o${v}_${r} = vec4<f32>(0.0);`).join(' ')).join('\n  ')}
  let lastTok = min(tok0 + ${TPW}u, params.T) - 1u;
  let nKeys = params.pos0 + lastTok + 1u;
  let base = kvh * params.maxCtx;
  ${rs.map(i => `let lim${i} = params.pos0 + tok0 + (4u * rg + ${i}u) / ${G}u;`).join('\n  ')}
  for (var kb = 0u; kb < nKeys; kb = kb + ${BK}u) {
    workgroupBarrier();
    for (var it = t; it < ${(BK / 4) * D4}u; it = it + 256u) {
      let kq4 = it / ${D4}u; let dq4 = it % ${D4}u;
      var m = mat4x4<f32>();
      for (var r = 0u; r < 4u; r = r + 1u) {
        let key = kb + 4u * kq4 + r;
        if (key < nKeys) { m[r] = ${q8g ? q8Vec4Read('kc', 'base + key', D, 'dq4', q8g) : `vec4<f32>(kc[(base + key) * ${D4}u + dq4])`}; }
      }
      for (var e = 0u; e < 4u; e = e + 1u) {
        kvs[((dq4 * 4u + e) * ${KP}u + 4u * kq4) >> 2u] = vec4<f16>(vec4<f32>(m[0][e], m[1][e], m[2][e], m[3][e]));
      }
    }
    workgroupBarrier();
    var s0 = vec2<f32>(0.0); var s1 = vec2<f32>(0.0); var s2 = vec2<f32>(0.0); var s3 = vec2<f32>(0.0);
    for (var d = 0u; d < ${D}u; d = d + 1u) {
      let qv = vec4<f32>(qs[(d * ${QP}u + 4u * rg) >> 2u]);
      let kq = vec4<f32>(kvs[(d * ${KP}u + 4u * (kg / 2u)) >> 2u]);
      let kk = select(kq.xy, kq.zw, (kg & 1u) == 1u);
      s0 = fma(vec2<f32>(qv.x), kk, s0); s1 = fma(vec2<f32>(qv.y), kk, s1);
      s2 = fma(vec2<f32>(qv.z), kk, s2); s3 = fma(vec2<f32>(qv.w), kk, s3);
    }
    let key0 = kb + 2u * kg;
    ${rs.map(i => `s${i} = select(vec2<f32>(-3.0e38), s${i}, vec2<bool>(key0 <= lim${i}, key0 + 1u <= lim${i}));`).join('\n    ')}
    var bx = vec4<f32>(max(s0.x, s0.y), max(s1.x, s1.y), max(s2.x, s2.y), max(s3.x, s3.y));
    ${maxReduce}
    let mo = vec4<f32>(m0, m1, m2, m3);
    let mn = max(mo, bx);
    m0 = mn.x; m1 = mn.y; m2 = mn.z; m3 = mn.w;
    let p0 = exp(s0 - vec2<f32>(mn.x)); let p1 = exp(s1 - vec2<f32>(mn.y));
    let p2 = exp(s2 - vec2<f32>(mn.z)); let p3 = exp(s3 - vec2<f32>(mn.w));
    var ls = vec4<f32>(p0.x + p0.y, p1.x + p1.y, p2.x + p2.y, p3.x + p3.y);
    ${sumReduce}
    let cr = exp(mo - mn);
    if (kg == 0u) {
      for (var i = 0u; i < 4u; i = i + 1u) { corr[4u * rg + i] = cr[i]; lsum[4u * rg + i] = lsum[4u * rg + i] * cr[i] + ls[i]; }
    }
    ps[((2u * kg) * ${QP}u + 4u * rg) >> 2u] = vec4<f16>(vec4<f32>(p0.x, p1.x, p2.x, p3.x));
    ps[((2u * kg + 1u) * ${QP}u + 4u * rg) >> 2u] = vec4<f16>(vec4<f32>(p0.y, p1.y, p2.y, p3.y));
    workgroupBarrier();
    for (var i = t; i < ${BK * D4}u; i = i + 256u) {
      let key = i / ${D4}u; let d4 = i % ${D4}u;
      var vv = vec4<f16>(0.0h);
      if (kb + key < nKeys) { vv = ${q8g ? `vec4<f16>(${q8Vec4Read('vc', 'base + kb + key', D, 'd4', q8g)})` : `vc[(base + kb + key) * ${D4}u + d4]`}; }
      kvs[i] = vv;
    }
    workgroupBarrier();
    let c = vec4<f32>(corr[4u * rq], corr[4u * rq + 1u], corr[4u * rq + 2u], corr[4u * rq + 3u]);
    ${nvs.map(v => rs.map(r => `o${v}_${r} = o${v}_${r} * c.${'xyzw'[r]};`).join(' ')).join('\n    ')}
    for (var j = 0u; j < ${BK}u; j = j + 1u) {
      let pv = vec4<f32>(ps[(j * ${QP}u + 4u * rq) >> 2u]);
      ${nvs.map(v => `let v${v} = vec4<f32>(kvs[j * ${D4}u + ${NV}u * dq + ${v}u]);
      ${rs.map(r => `o${v}_${r} = fma(vec4<f32>(pv.${'xyzw'[r]}), v${v}, o${v}_${r});`).join(' ')}`).join('\n      ')}
    }
  }
  workgroupBarrier();
  let rows = 4u * rq;
  let l = vec4<f32>(lsum[rows], lsum[rows + 1u], lsum[rows + 2u], lsum[rows + 3u]);
  ${rs.map(r => `{
    let row = rows + ${r}u; let tk = tok0 + row / ${G}u;
    if (tk < params.T && row < ${LIVE}u) {
      let at = (tk * params.nq + kvh * ${G}u + row % ${G}u) * ${D4}u + ${NV}u * dq;
      ${nvs.map(v => `outv[at + ${v}u] = ${out16 ? `vec4<f16>(o${v}_${r} / l.${'xyzw'[r]})` : `o${v}_${r} / l.${'xyzw'[r]}`};`).join(' ')}
    }
  }`).join('\n  ')}
}
`;
}
