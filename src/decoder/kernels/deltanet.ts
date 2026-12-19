// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet (Qwen3.5 `linear_attention` layer) kernels for the decoder path, plus the CPU oracle they are held to.
// Wave 7A kill-test; nothing here is wired into the shipped decoder, so no existing kernel text changes.
//
// The layer (Qwen/Qwen3.5-2B: H = 16 key/value heads, d_k = d_v = 128, conv kernel 4, f32 recurrent state):
//   proj row of a token: [q 3H*128 channels = q | k | v][z H*128][b H][a H]    (stride 4*H*128 + 2H)
//   conv:   y_c = silu(sum_{i<4} w[c][i] * x_c[t - 3 + i]) over the 3 * H * 128 q/k/v channels, causal, history in a
//           3 slot ring of RAW inputs (state [3][C], slot 0 oldest)
//   gates:  g = -exp(A_log) * softplus(a + dt_bias)  (log decay, < 0),  beta = sigmoid(b)
//   norm:   q = l2norm(q) / sqrt(d_k),  k = l2norm(k)                 (x * rsqrt(sum x^2 + 1e-6))
//   delta:  S = exp(g) S;  d = beta (v - S^T k);  S += k d^T;  o = S^T q          (S [d_k][d_v] per head)
//   out:    rmsnorm(o) * w * silu(z), per head, then the 2048 -> 2048 output projection (a normal GEMV/GEMM)
//
// Kernels (all f32 state and math, the projections feed them f32):
//   deltaPrepWgsl     conv1d(k = 4) + silu + L2 norm + gates for T tokens, writes the next conv ring (ping-pong, so
//                     workgroups of different tokens never race on the state). One workgroup per (head, token).
//   deltaRecWgsl      the SEQUENTIAL recurrence: S lives in registers, thread (j, ks) of a 128-thread workgroup owns
//                     v column j of a block of 32 and a quarter (32 rows) of d_k; the four quarters of a column are four
//                     adjacent lanes, summed with subgroupShuffleXor. T = 1 is decode (state loaded and stored once);
//                     T = chunk is a prefill, no barriers inside the token loop.
//   deltaChunkPrepWgsl / deltaChunkRecWgsl   the chunked WY form (chunk 32): per (head, chunk) the unit-lower-triangular
//                     solve T = (I + A)^-1 gives `value` and `k_cumdecay` and the causal q.k decay matrix; the second kernel
//                     walks the chunks per (head, v block) with matrix-form state updates.
//   deltaGnormWgsl    gated RMSNorm per head, writes f16 for the output projection.
//
// State layout on the GPU (internal): [head][vblock 4][i 32][tid 128], tid = j * 4 + ks, k index = ks * 32 + i, v column
// = vblock * 32 + j. deltaStateToGpu / deltaStateFromGpu convert to and from the canonical [head][k][v].

import type { ReduceMode } from './misc';

export const DN = { DK: 128, DV: 128, KCONV: 4, CHUNK: 32, VB: 32, WG: 128 } as const;
export const DELTA_L2_EPS = 1e-6;
export const DELTA_NORM_EPS = 1e-6;

export const deltaHD = (H: number) => H * DN.DK;
// H is the value head count; Hk (default H) the key head count. Qwen3.5-4B has Hk = 16 and H = 32: q and k carry Hk heads, v and z carry H heads, and
// value head h reads key head h % Hk (llama.cpp's tiled order). The conv ring and the in-projection rows hold the native Hk-head q and k; the prep
// kernel expands q and k to H heads in `cv` ([q | k | v] of H * 128 each), so the recurrence and everything after it is unchanged.
/** Conv channels: q and k of Hk * 128 each, v of H * 128. */
export const deltaConvCh = (H: number, Hk: number = H) => (2 * Hk + H) * DN.DK;
/** f32 per token row of the projection output buffer: q | k | v | z | b | a. */
export const deltaProjStride = (H: number, Hk: number = H) => (2 * Hk + 2 * H) * DN.DK + 2 * H;
/** f32 words of the recurrent state. */
export const deltaStateWords = (H: number) => H * DN.DK * DN.DV;

// ------------------------------------------------------------------------------------------------ WGSL
const f32s = (n: number) => Array.from({ length: n }, (_, i) => i);

/** Multi-stream column map of the v0.4 batched decode (generateMany): u32 [slot of column c for c < MS_MAX_COLS | position of column c]. */
export const MS_MAX_COLS = 16;

/** conv1d + silu + L2 norm + gates. Bindings: 0 proj, 1 convIn [3][C], 2 convW [C][4], 3 convOut [3][C], 4 cv [T][C], 5 gb [T][2H], 6 gp [aLog H | dtBias H], 7 params. Grid (H, T).
 *  ms (v0.4 generateMany): every column t is one token of its own stream (slot cmap[t], binding 8): convIn / convOut hold one [3][C] ring per slot,
 *  and column t runs exactly the T = 1 expressions against its slot's ring, so its outputs and next ring equal a single stream decode step bit for bit. */
export function deltaPrepWgsl(guard = false, ms = false): string {
  const sec = [0, 1, 2];
  const xAt = ms ? 'proj[t * params.ps + c]' : 'proj[u32(tt) * params.ps + c]';
  const rAt = ms ? 'cin[rb + u32(3 + tt) * C + c]' : 'cin[u32(3 + tt) * C + c]';
  const tauExpr = ms ? '-2 + i32(sl)' : 'i32(params.T) - 3 + i32(sl)';
  const outAt = ms ? 'cout[rb + sl * C + c]' : 'cout[sl * C + c]';
  const tauX = ms ? 'proj[t * params.ps + c]' : 'proj[u32(tau) * params.ps + c]';
  const tauR = ms ? 'cin[rb + (1u + sl) * C + c]' : 'cin[(params.T + sl) * C + c]';
  return /* wgsl */ `
struct P { T: u32, H: u32, ps: u32, Hk: u32, eps: f32, qscale: f32, p1: u32, p2: u32 }
@group(0) @binding(0) var<storage, read> proj: array<f32>;
@group(0) @binding(1) var<storage, read> cin: array<f32>;
@group(0) @binding(2) var<storage, read> cw: array<f32>;
@group(0) @binding(3) var<storage, read_write> cout: array<f32>;
@group(0) @binding(4) var<storage, read_write> cv: array<f32>;
@group(0) @binding(5) var<storage, read_write> gb: array<f32>;
@group(0) @binding(6) var<storage, read> gp: array<f32>;
@group(0) @binding(7) var<uniform> params: P;${ms ? '\n@group(0) @binding(8) var<storage, read> cmap: array<u32>;' : ''}
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let h = wid.x; let t = wid.y;${guard ? '\n  if (t >= params.T) { return; } // Wave 14A replay: a grid of C - 1 rows, T = k (0 = no replay this round)' : ''}
  let HD = params.H * 128u;
  let kh = h % params.Hk;
  let NQ = params.Hk * 128u;
  let C = 2u * NQ + HD;
  let Cx = 3u * HD;
  let last = ${ms ? 'true' : 't == params.T - 1u'};${ms ? '\n  let rb = cmap[t] * 3u * C;' : ''}
${sec.map(s => `  var y${s} = 0.0;
  {
    let c = ${s === 0 ? 'kh * 128u + d' : s === 1 ? 'NQ + kh * 128u + d' : '2u * NQ + h * 128u + d'};
    var acc = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
      let tt = ${ms ? '-3 + i32(i)' : 'i32(t) - 3 + i32(i)'};
      var x = 0.0;
      if (tt >= 0) { x = ${xAt}; } else { x = ${rAt}; }
      acc = acc + cw[c * 4u + i] * x;
    }
    y${s} = acc / (1.0 + exp(-acc));
    if (last${s === 2 ? '' : ' && h < params.Hk'}) {
      for (var sl = 0u; sl < 3u; sl = sl + 1u) {
        let tau = ${tauExpr};
        if (tau >= 0) { ${outAt} = ${tauX}; } else { ${outAt} = ${tauR}; }
      }
    }
  }`).join('\n')}
  red[d] = y0 * y0; red[128u + d] = y1 * y1;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st = st >> 1u) {
    if (d < st) { red[d] = red[d] + red[d + st]; red[128u + d] = red[128u + d] + red[128u + d + st]; }
    workgroupBarrier();
  }
  let rq = inverseSqrt(red[0] + params.eps) * params.qscale;
  let rk = inverseSqrt(red[128] + params.eps);
  let o = t * Cx + h * 128u + d;
  cv[o] = y0 * rq;
  cv[o + HD] = y1 * rk;
  cv[o + 2u * HD] = y2;
  if (d == 0u) {
    let bz = proj[t * params.ps + C + HD + h];
    let az = proj[t * params.ps + C + HD + params.H + h] + gp[params.H + h];
    let sp = select(log(1.0 + exp(az)), az, az > 20.0);
    gb[t * 2u * params.H + h] = -exp(gp[h]) * sp;
    gb[t * 2u * params.H + params.H + h] = 1.0 / (1.0 + exp(-bz));
  }
}
`;
}

/**
 * Sequential recurrence. Bindings: 0 cv (array<vec4<f32>>, [T][C] q | k | v), 1 gb, 2 state, 3 oRaw [T][H*128], 4 params.
 * Grid (4 v blocks, H). 128 threads; the quad of lanes tid & ~3 shares one v column. Needs the subgroups feature
 * (subgroup size >= 4; the quad is four adjacent lanes).
 * split (Wave 10C, the rewindable verify): the final state goes to binding 5 `stOut` instead of back to `st`, which the pass then leaves as it
 * was (a free snapshot). The loop and every expression are unchanged, so the state and outputs are the same bits.
 */
export function deltaRecWgsl(split = false, guard = false, reduce: ReduceMode = 'subgroup', ms = false): string {
  // ms (v0.4 generateMany): grid (4, H, N); column t = wid.z is one decode token of the stream in slot cmap[t] (binding 5), whose state is the
  // slot-th [H][128][128] block of `st`. The body is the T = 1 iteration of the loop below, so every column equals a single stream step bit for bit.
  if (ms && (split || guard)) throw Error('deltanet: the multi-stream recurrence has no split or guard form');
  const rows = f32s(32), g8 = f32s(8);
  const wgr = reduce === 'workgroup';
  return /* wgsl */ `
${wgr ? '' : 'enable subgroups;\n'}struct P { T: u32, H: u32, p0: u32, p1: u32 }
@group(0) @binding(0) var<storage, read> cv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> gb: array<f32>;
@group(0) @binding(2) var<storage, read_write> st: array<f32>;
@group(0) @binding(3) var<storage, read_write> oraw: array<f32>;
@group(0) @binding(4) var<uniform> params: P;${split ? '\n@group(0) @binding(5) var<storage, read_write> stOut: array<f32>;' : ''}${ms ? '\n@group(0) @binding(5) var<storage, read> cmap: array<u32>;' : ''}
${wgr ? 'var<workgroup> qsh: array<vec3<f32>, 128>;' : 'fn quad(v: f32) -> f32 { let a = v + subgroupShuffleXor(v, 1u); return a + subgroupShuffleXor(a, 2u); }'}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {${guard ? '\n  if (params.T == 0u) { return; } // Wave 14A replay: T = 0 when this round commits or does nothing' : ''}
  let vb = wid.x; let h = wid.y;
  let H = params.H;
  let HD = H * 128u;
  let C = 3u * HD;
  let j = tid >> 2u; let ks = tid & 3u;
  let vcol = vb * 32u + j;
  ${ms ? 'let t = wid.z;\n  let sb = cmap[t] * H * 16384u + ((h * 4u + vb) * 32u) * 128u + tid;' : 'let sb = ((h * 4u + vb) * 32u) * 128u + tid;'}
${rows.map(i => `  var s${i} = st[sb + ${i * 128}u];`).join('\n')}
  ${ms ? '{' : 'for (var t = 0u; t < params.T; t = t + 1u) {'}
    let qb = (t * C + h * 128u + ks * 32u) / 4u;
    let kb = qb + HD / 4u;
    let vi = t * C + 2u * HD + h * 128u + vcol;
    let vv = cv[vi >> 2u][vi & 3u];
    let g = exp(gb[t * 2u * H + h]);
    let beta = gb[t * 2u * H + H + h];
    var a = 0.0; var b = 0.0; var c = 0.0;
${g8.map(m => `    {
      let k4 = cv[kb + ${m}u]; let q4 = cv[qb + ${m}u];
      let s4 = vec4<f32>(s${4 * m}, s${4 * m + 1}, s${4 * m + 2}, s${4 * m + 3});
      a = a + dot(s4, k4); b = b + dot(s4, q4); c = c + dot(k4, q4);
    }`).join('\n')}
    ${wgr ? `qsh[tid] = vec3<f32>(a, b, c);
    workgroupBarrier();
    let qb0 = tid & 0xfffffffcu;
    let qsum = (qsh[qb0] + qsh[qb0 + 1u]) + (qsh[qb0 + 2u] + qsh[qb0 + 3u]);
    a = qsum.x; b = qsum.y; c = qsum.z;
    workgroupBarrier();` : 'a = quad(a); b = quad(b); c = quad(c);'}
    let delta = beta * (vv - g * a);
    let o = g * b + delta * c;
${g8.map(m => `    {
      let k4 = cv[kb + ${m}u];
      s${4 * m} = g * s${4 * m} + k4.x * delta; s${4 * m + 1} = g * s${4 * m + 1} + k4.y * delta;
      s${4 * m + 2} = g * s${4 * m + 2} + k4.z * delta; s${4 * m + 3} = g * s${4 * m + 3} + k4.w * delta;
    }`).join('\n')}
    if (ks == 0u) { oraw[t * HD + h * 128u + vcol] = o; }
  }
${rows.map(i => `  ${split ? 'stOut' : 'st'}[sb + ${i * 128}u] = s${i};`).join('\n')}
}
`;
}

/** Gated RMSNorm per head: out[t][h*128 + d] = (o * rsqrt(mean(o^2) + eps) * w[d] * silu(z)) as f16 (default) or f32. Bindings: 0 oRaw, 1 proj, 2 w [128], 3 out, 4 params. Grid (H, T). */
export function deltaGnormWgsl(f16 = true): string {
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { T: u32, H: u32, ps: u32, zo: u32, eps: f32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> oraw: array<f32>;
@group(0) @binding(1) var<storage, read> proj: array<f32>;
@group(0) @binding(2) var<storage, read> nw: array<f32>;
@group(0) @binding(3) var<storage, read_write> outv: array<${f16 ? 'f16' : 'f32'}>;
@group(0) @binding(4) var<uniform> params: P;
var<workgroup> red: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let h = wid.x; let t = wid.y;
  let HD = params.H * 128u;
  let o = oraw[t * HD + h * 128u + d];
  red[d] = o * o;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s = s >> 1u) {
    if (d < s) { red[d] = red[d] + red[d + s]; }
    workgroupBarrier();
  }
  let rn = inverseSqrt(red[0] / 128.0 + params.eps);
  let z = proj[t * params.ps + params.zo + h * 128u + d];
  let res = o * rn * nw[d] * (z / (1.0 + exp(-z)));
  outv[t * HD + h * 128u + d] = ${f16 ? 'f16(res)' : 'res'};
}
`;
}

/**
 * Chunked WY prep, chunk 32. Bindings: 0 cv (array<vec4<f32>>), 1 gb, 2 value [T][HD], 3 kcd [T][HD], 4 aq [nChunks][H][32][32],
 * 5 gcum [T][H] (cumulative log decay inside the chunk), 6 params. Grid (H, nChunks), 128 threads.
 *   A[i][j] = -(beta_i k_i.k_j) exp(gc_i - gc_j)  (j < i);  T = (I + A)^-1 by row forward substitution;
 *   value = T (beta v), kcd = T (beta k exp(gc)), aq[i][m] = (q_i.k_m) exp(gc_i - gc_m)  (m <= i).
 */
export function deltaChunkPrepWgsl(): string {
  return /* wgsl */ `
struct P { T: u32, H: u32, nChunks: u32, p0: u32 }
@group(0) @binding(0) var<storage, read> cv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> gb: array<f32>;
@group(0) @binding(2) var<storage, read_write> value: array<f32>;
@group(0) @binding(3) var<storage, read_write> kcd: array<f32>;
@group(0) @binding(4) var<storage, read_write> aq: array<f32>;
@group(0) @binding(5) var<storage, read_write> gcum: array<f32>;
@group(0) @binding(6) var<uniform> params: P;
var<workgroup> A: array<f32, 1024>;
var<workgroup> gc: array<f32, 32>;
var<workgroup> bt: array<f32, 32>;
fn cvs(i: u32) -> f32 { return cv[i >> 2u][i & 3u]; }
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let h = wid.x; let c = wid.y;
  let H = params.H; let HD = H * 128u; let C = 3u * HD;
  let tb = c * 32u;
  let n = min(32u, params.T - tb);
  if (tid == 0u) {
    var acc = 0.0;
    for (var i = 0u; i < 32u; i = i + 1u) {
      if (i < n) { acc = acc + gb[(tb + i) * 2u * H + h]; }
      gc[i] = acc;
      bt[i] = select(0.0, gb[(tb + i) * 2u * H + H + h], i < n);
    }
  }
  workgroupBarrier();
  for (var idx = tid; idx < 1024u; idx = idx + 128u) {
    let i = idx >> 5u; let m = idx & 31u;
    var kk = 0.0; var qk = 0.0;
    if (i < n && m < n) {
      let ib = ((tb + i) * C + h * 128u) / 4u;
      let mb = ((tb + m) * C + HD + h * 128u) / 4u;
      for (var d4 = 0u; d4 < 32u; d4 = d4 + 1u) {
        let km = cv[mb + d4];
        kk = kk + dot(cv[ib + HD / 4u + d4], km);
        qk = qk + dot(cv[ib + d4], km);
      }
    }
    let dec = exp(min(gc[i] - gc[m], 0.0));
    A[idx] = select(0.0, -(bt[i] * kk * dec), m < i && i < n);
    aq[((c * H + h) * 32u + i) * 32u + m] = select(0.0, qk * dec, m <= i && i < n);
  }
  workgroupBarrier();
  for (var i = 1u; i < 32u; i = i + 1u) {
    var nv = 0.0;
    if (tid < i) {
      nv = A[i * 32u + tid];
      for (var m = tid + 1u; m < i; m = m + 1u) { nv = nv + A[i * 32u + m] * A[m * 32u + tid]; }
    }
    workgroupBarrier();
    if (tid < i) { A[i * 32u + tid] = nv; }
    workgroupBarrier();
  }
  var bvv: array<f32, 32>;
  var kbv: array<f32, 32>;
  for (var m = 0u; m < 32u; m = m + 1u) {
    if (m < n) {
      let tm = tb + m;
      bvv[m] = bt[m] * cvs(tm * C + 2u * HD + h * 128u + tid);
      kbv[m] = bt[m] * cvs(tm * C + HD + h * 128u + tid) * exp(gc[m]);
    } else { bvv[m] = 0.0; kbv[m] = 0.0; }
  }
  for (var i = 0u; i < n; i = i + 1u) {
    var val = 0.0; var kc = 0.0;
    for (var m = 0u; m < i; m = m + 1u) { let a = A[i * 32u + m]; val = val + a * bvv[m]; kc = kc + a * kbv[m]; }
    val = val + bvv[i]; kc = kc + kbv[i];
    value[(tb + i) * HD + h * 128u + tid] = val;
    kcd[(tb + i) * HD + h * 128u + tid] = kc;
  }
  if (tid < n) { gcum[(tb + tid) * H + h] = gc[tid]; }
}
`;
}

/**
 * Chunked WY recurrence over the chunks, chunk 32, state in registers like deltaRecWgsl (same state layout and bindings of state/oRaw).
 * Bindings: 0 cv, 1 value, 2 kcd, 3 aq, 4 gcum, 5 state, 6 oRaw, 7 params. Grid (4 v blocks, H).
 */
export function deltaChunkRecWgsl(reduce: ReduceMode = 'subgroup'): string {
  const rows = f32s(32), g8 = f32s(8), is = f32s(32);
  const wgr = reduce === 'workgroup';
  return /* wgsl */ `
${wgr ? '' : 'enable subgroups;\n'}struct P { T: u32, H: u32, nChunks: u32, p0: u32 }
@group(0) @binding(0) var<storage, read> cv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> value: array<f32>;
@group(0) @binding(2) var<storage, read> kcd: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> aq: array<f32>;
@group(0) @binding(4) var<storage, read> gcum: array<f32>;
@group(0) @binding(5) var<storage, read_write> st: array<f32>;
@group(0) @binding(6) var<storage, read_write> oraw: array<f32>;
@group(0) @binding(7) var<uniform> params: P;
${wgr ? 'var<workgroup> qsh: array<vec2<f32>, 128>;' : 'fn quad(v: f32) -> f32 { let a = v + subgroupShuffleXor(v, 1u); return a + subgroupShuffleXor(a, 2u); }'}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
  let vb = wid.x; let h = wid.y;
  let H = params.H;
  let HD = H * 128u;
  let C = 3u * HD;
  let j = tid >> 2u; let ks = tid & 3u;
  let vcol = vb * 32u + j;
  let sb = ((h * 4u + vb) * 32u) * 128u + tid;
${rows.map(i => `  var s${i} = st[sb + ${i * 128}u];`).join('\n')}
  for (var c = 0u; c < params.nChunks; c = c + 1u) {
    let tb = c * 32u;
    let n = min(32u, params.T - tb);
    let gl = gcum[(tb + n - 1u) * H + h];
    let aqb = (c * H + h) * 1024u;
${is.map(i => `    var vn${i} = 0.0;`).join('\n')}
${is.map(i => `    if (${i}u < n) {
      let ti = tb + ${i}u;
      let egc = exp(gcum[ti * H + h]);
      let qb = (ti * C + h * 128u + ks * 32u) / 4u;
      let kcb = (ti * HD + h * 128u + ks * 32u) / 4u;
      var vp = 0.0; var it = 0.0;
${g8.map(m => `      {
        let kc4 = kcd[kcb + ${m}u]; let q4 = cv[qb + ${m}u];
        let s4 = vec4<f32>(s${4 * m}, s${4 * m + 1}, s${4 * m + 2}, s${4 * m + 3});
        vp = vp + dot(s4, kc4); it = it + dot(s4, q4);
      }`).join('\n')}
      ${wgr ? `qsh[tid] = vec2<f32>(vp, it);
      workgroupBarrier();
      let qb0 = tid & 0xfffffffcu;
      let qsum = (qsh[qb0] + qsh[qb0 + 1u]) + (qsh[qb0 + 2u] + qsh[qb0 + 3u]);
      vp = qsum.x; it = qsum.y;
      workgroupBarrier();` : 'vp = quad(vp); it = quad(it);'}
      vn${i} = value[ti * HD + h * 128u + vcol] - vp;
      var o = egc * it;
${f32s(i + 1).map(m => `      o = o + aq[aqb + ${i * 32 + m}u] * vn${m};`).join('\n')}
      if (ks == 0u) { oraw[ti * HD + h * 128u + vcol] = o; }
    }`).join('\n')}
    let eg = exp(gl);
${rows.map(i => `    s${i} = s${i} * eg;`).join('\n')}
${is.map(i => `    if (${i}u < n) {
      let ti = tb + ${i}u;
      let coef = exp(gl - gcum[ti * H + h]) * vn${i};
      let kb = (ti * C + HD + h * 128u + ks * 32u) / 4u;
${g8.map(m => `      {
        let k4 = cv[kb + ${m}u];
        s${4 * m} = s${4 * m} + k4.x * coef; s${4 * m + 1} = s${4 * m + 1} + k4.y * coef;
        s${4 * m + 2} = s${4 * m + 2} + k4.z * coef; s${4 * m + 3} = s${4 * m + 3} + k4.w * coef;
      }`).join('\n')}
    }`).join('\n')}
  }
${rows.map(i => `  st[sb + ${i * 128}u] = s${i};`).join('\n')}
}
`;
}

/** Uniform blocks (32 bytes). */
export function deltaPrepParams(T: number, H: number, Hk: number = H): ArrayBuffer {
  const b = new ArrayBuffer(32), u = new Uint32Array(b), f = new Float32Array(b);
  u[0] = T; u[1] = H; u[2] = deltaProjStride(H, Hk); u[3] = Hk; f[4] = DELTA_L2_EPS; f[5] = 1 / Math.sqrt(DN.DK);
  return b;
}
export function deltaRecParams(T: number, H: number, nChunks = 0): ArrayBuffer { return new Uint32Array([T, H, nChunks, 0, 0, 0, 0, 0]).buffer; }
export function deltaGnormParams(T: number, H: number, Hk: number = H): ArrayBuffer {
  const b = new ArrayBuffer(32), u = new Uint32Array(b), f = new Float32Array(b);
  u[0] = T; u[1] = H; u[2] = deltaProjStride(H, Hk); u[3] = deltaConvCh(H, Hk); f[4] = DELTA_NORM_EPS;
  return b;
}
export const deltaChunks = (T: number, chunk: number = DN.CHUNK) => Math.ceil(T / chunk);

// ------------------------------------------------------------------------------------------------ state layout
/** canonical [h][k][v] -> GPU [h][vb][i][tid]. */
export function deltaStateToGpu(S: ArrayLike<number>, H: number): Float32Array {
  const out = new Float32Array(deltaStateWords(H));
  for (let h = 0; h < H; h++) for (let vb = 0; vb < 4; vb++) for (let i = 0; i < 32; i++) for (let tid = 0; tid < 128; tid++) {
    const j = tid >> 2, ks = tid & 3;
    out[((h * 4 + vb) * 32 + i) * 128 + tid] = S[(h * 128 + ks * 32 + i) * 128 + vb * 32 + j];
  }
  return out;
}
export function deltaStateFromGpu(G: ArrayLike<number>, H: number): Float32Array {
  const out = new Float32Array(deltaStateWords(H));
  for (let h = 0; h < H; h++) for (let vb = 0; vb < 4; vb++) for (let i = 0; i < 32; i++) for (let tid = 0; tid < 128; tid++) {
    const j = tid >> 2, ks = tid & 3;
    out[(h * 128 + ks * 32 + i) * 128 + vb * 32 + j] = G[((h * 4 + vb) * 32 + i) * 128 + tid];
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ CPU oracle
export interface DeltaWeights {
  /** conv weights [C][4] (tap i multiplies the input at t - 3 + i). */
  convW: Float32Array;
  aLog: Float32Array;
  dtBias: Float32Array;
  /** gated RMSNorm weight [128]. */
  normW: Float32Array;
}
export interface DeltaState {
  /** canonical [h][k][v], f32. */
  S: Float32Array;
  /** raw input ring [3][C], slot 0 oldest. */
  conv: Float32Array;
}
export const deltaNewState = (H: number, Hk: number = H): DeltaState => ({ S: new Float32Array(deltaStateWords(H)), conv: new Float32Array(3 * deltaConvCh(H, Hk)) });
export const deltaCloneState = (s: DeltaState): DeltaState => ({ S: s.S.slice(), conv: s.conv.slice() });

const silu = (x: number) => x / (1 + Math.exp(-x));
const f32 = Math.fround;

/** conv + silu + L2 norm + gates for T tokens; updates st.conv. proj is [T][stride]. Returns cv [T][3 H 128] (q | k | v, q and k expanded to H heads: value head h takes key head h % Hk) and gb [T][2H] (g | beta). */
export function deltaPrepRef(proj: Float32Array, T: number, H: number, w: DeltaWeights, st: DeltaState, Hk: number = H): { cv: Float32Array; gb: Float32Array } {
  const HD = deltaHD(H), NQ = Hk * DN.DK, Cn = deltaConvCh(H, Hk), C = 3 * HD, ps = deltaProjStride(H, Hk);
  const cv = new Float32Array(T * C), gb = new Float32Array(T * 2 * H);
  const inAt = (tt: number, c: number) => (tt >= 0 ? proj[tt * ps + c] : st.conv[(3 + tt) * Cn + c]);
  for (let t = 0; t < T; t++) {
    for (let h = 0; h < H; h++) {
      const y = [new Float64Array(128), new Float64Array(128), new Float64Array(128)];
      for (let s = 0; s < 3; s++) for (let d = 0; d < 128; d++) {
        const kh = h % Hk, c = s === 0 ? kh * 128 + d : s === 1 ? NQ + kh * 128 + d : 2 * NQ + h * 128 + d;
        let acc = 0;
        for (let i = 0; i < 4; i++) acc += w.convW[c * 4 + i] * inAt(t - 3 + i, c);
        y[s][d] = silu(acc);
      }
      let sq = 0, sk = 0;
      for (let d = 0; d < 128; d++) { sq += y[0][d] * y[0][d]; sk += y[1][d] * y[1][d]; }
      const rq = 1 / Math.sqrt(sq + DELTA_L2_EPS) / Math.sqrt(DN.DK), rk = 1 / Math.sqrt(sk + DELTA_L2_EPS);
      for (let d = 0; d < 128; d++) {
        const o = t * C + h * 128 + d;
        cv[o] = y[0][d] * rq; cv[o + HD] = y[1][d] * rk; cv[o + 2 * HD] = y[2][d];
      }
      const bz = proj[t * ps + Cn + HD + h];
      const az = proj[t * ps + Cn + HD + H + h] + w.dtBias[h];
      const sp = az > 20 ? az : Math.log(1 + Math.exp(az));
      gb[t * 2 * H + h] = -Math.exp(w.aLog[h]) * sp;
      gb[t * 2 * H + H + h] = 1 / (1 + Math.exp(-bz));
    }
  }
  // next ring
  const next = new Float32Array(3 * Cn);
  for (let sl = 0; sl < 3; sl++) {
    const tau = T - 3 + sl;
    for (let c = 0; c < Cn; c++) next[sl * Cn + c] = tau >= 0 ? proj[tau * ps + c] : st.conv[(T + sl) * Cn + c];
  }
  st.conv.set(next);
  return { cv, gb };
}

/** Token-by-token recurrence (the definition). Updates st.S (f32 rounding at every state store). Returns oRaw [T][HD]. */
export function deltaRecSeqRef(cv: Float32Array, gb: Float32Array, T: number, H: number, st: DeltaState): Float32Array {
  const HD = deltaHD(H), C = 3 * HD;
  const out = new Float32Array(T * HD);
  const kv = new Float64Array(128);
  for (let t = 0; t < T; t++) for (let h = 0; h < H; h++) {
    const q = t * C + h * 128, k = q + HD, v = q + 2 * HD;
    const g = Math.exp(gb[t * 2 * H + h]), beta = gb[t * 2 * H + H + h];
    const Sb = h * 128 * 128;
    kv.fill(0);
    for (let kk = 0; kk < 128; kk++) { const kval = cv[k + kk]; const row = Sb + kk * 128; for (let vv = 0; vv < 128; vv++) kv[vv] += g * st.S[row + vv] * kval; }
    for (let vv = 0; vv < 128; vv++) kv[vv] = beta * (cv[v + vv] - kv[vv]);
    for (let kk = 0; kk < 128; kk++) { const kval = cv[k + kk]; const row = Sb + kk * 128; for (let vv = 0; vv < 128; vv++) st.S[row + vv] = g * st.S[row + vv] + kval * kv[vv]; }
    for (let vv = 0; vv < 128; vv++) {
      let o = 0;
      for (let kk = 0; kk < 128; kk++) o += st.S[Sb + kk * 128 + vv] * cv[q + kk];
      out[t * HD + h * 128 + vv] = o;
    }
  }
  return out;
}

/** Chunked WY form (torch_chunk_gated_delta_rule of the Qwen3-Next reference, one head at a time), chunk `chunk` (32 or 64). Same inputs and outputs as deltaRecSeqRef. */
export function deltaRecChunkRef(cv: Float32Array, gb: Float32Array, T: number, H: number, st: DeltaState, chunk: number = DN.CHUNK): Float32Array {
  const HD = deltaHD(H), C = 3 * HD;
  const out = new Float32Array(T * HD);
  for (let h = 0; h < H; h++) {
    const Sb = h * 128 * 128;
    for (let tb = 0; tb < T; tb += chunk) {
      const n = Math.min(chunk, T - tb);
      const q = (i: number, d: number) => cv[(tb + i) * C + h * 128 + d];
      const k = (i: number, d: number) => cv[(tb + i) * C + HD + h * 128 + d];
      const v = (i: number, d: number) => cv[(tb + i) * C + 2 * HD + h * 128 + d];
      const gc = new Float64Array(n), bt = new Float64Array(n);
      let acc = 0;
      for (let i = 0; i < n; i++) { acc += gb[(tb + i) * 2 * H + h]; gc[i] = acc; bt[i] = gb[(tb + i) * 2 * H + H + h]; }
      const A = Array.from({ length: n }, () => new Float64Array(n));
      const Aq = Array.from({ length: n }, () => new Float64Array(n));
      for (let i = 0; i < n; i++) for (let m = 0; m <= i; m++) {
        let kk = 0, qk = 0;
        for (let d = 0; d < 128; d++) { kk += k(i, d) * k(m, d); qk += q(i, d) * k(m, d); }
        const dec = Math.exp(gc[i] - gc[m]);
        if (m < i) A[i][m] = -(bt[i] * kk * dec);
        Aq[i][m] = qk * dec;
      }
      for (let i = 1; i < n; i++) {
        const orig = A[i].slice();
        for (let j = 0; j < i; j++) { let s = orig[j]; for (let m = j + 1; m < i; m++) s += orig[m] * A[m][j]; A[i][j] = s; }
      }
      for (let i = 0; i < n; i++) A[i][i] = 1;
      const value = Array.from({ length: n }, () => new Float64Array(128));
      const kc = Array.from({ length: n }, () => new Float64Array(128));
      for (let i = 0; i < n; i++) for (let m = 0; m <= i; m++) for (let d = 0; d < 128; d++) {
        value[i][d] += A[i][m] * bt[m] * v(m, d);
        kc[i][d] += A[i][m] * bt[m] * k(m, d) * Math.exp(gc[m]);
      }
      const vnew = Array.from({ length: n }, () => new Float64Array(128));
      for (let i = 0; i < n; i++) for (let vv = 0; vv < 128; vv++) {
        let vp = 0, it = 0;
        for (let kk = 0; kk < 128; kk++) { const s = st.S[Sb + kk * 128 + vv]; vp += kc[i][kk] * s; it += q(i, kk) * s; }
        vnew[i][vv] = value[i][vv] - vp;
        let o = Math.exp(gc[i]) * it;
        for (let m = 0; m <= i; m++) o += Aq[i][m] * vnew[m][vv];
        out[(tb + i) * HD + h * 128 + vv] = o;
      }
      const gl = gc[n - 1];
      for (let kk = 0; kk < 128; kk++) for (let vv = 0; vv < 128; vv++) {
        let s = st.S[Sb + kk * 128 + vv] * Math.exp(gl);
        for (let i = 0; i < n; i++) s += k(i, kk) * Math.exp(gl - gc[i]) * vnew[i][vv];
        st.S[Sb + kk * 128 + vv] = f32(s);
      }
    }
  }
  return out;
}

/** Gated RMSNorm per head: out = o * rsqrt(mean(o^2) + eps) * w * silu(z). Returns f32 [T][HD] (the kernel stores f16 of this). */
export function deltaGnormRef(oRaw: Float32Array, proj: Float32Array, T: number, H: number, w: DeltaWeights, Hk: number = H): Float32Array {
  const HD = deltaHD(H), ps = deltaProjStride(H, Hk), zo = deltaConvCh(H, Hk);
  const out = new Float32Array(T * HD);
  for (let t = 0; t < T; t++) for (let h = 0; h < H; h++) {
    let ss = 0;
    for (let d = 0; d < 128; d++) ss += oRaw[t * HD + h * 128 + d] ** 2;
    const rn = 1 / Math.sqrt(ss / 128 + DELTA_NORM_EPS);
    for (let d = 0; d < 128; d++) {
      const z = proj[t * ps + zo + h * 128 + d];
      out[t * HD + h * 128 + d] = oRaw[t * HD + h * 128 + d] * rn * w.normW[d] * silu(z);
    }
  }
  return out;
}

/** Whole layer core (conv .. gated norm) for T tokens on the oracle; mode picks the recurrence. */
export function deltaForwardRef(proj: Float32Array, T: number, H: number, w: DeltaWeights, st: DeltaState, mode: 'seq' | 'chunk32' | 'chunk64' = 'seq', Hk: number = H): Float32Array {
  const { cv, gb } = deltaPrepRef(proj, T, H, w, st, Hk);
  const o = mode === 'seq' ? deltaRecSeqRef(cv, gb, T, H, st) : deltaRecChunkRef(cv, gb, T, H, st, mode === 'chunk32' ? 32 : 64);
  return deltaGnormRef(o, proj, T, H, w, Hk);
}

/** Deterministic test inputs (mulberry32 + Box-Muller) shaped like a trained layer's activations. */
export function deltaRandom(seed: number) {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const n = () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
  return { u, n };
}
export function deltaTestWeights(H: number, seed = 7, Hk: number = H): DeltaWeights {
  const r = deltaRandom(seed), C = deltaConvCh(H, Hk);
  return {
    convW: Float32Array.from({ length: C * 4 }, () => r.n() * 0.5),
    aLog: Float32Array.from({ length: H }, () => Math.log(0.5 + 15.5 * r.u())),
    dtBias: Float32Array.from({ length: H }, () => -1 + 2 * r.u()),
    normW: Float32Array.from({ length: 128 }, () => 1 + 0.2 * r.n()),
  };
}
export function deltaTestProj(T: number, H: number, seed = 11, Hk: number = H): Float32Array {
  const r = deltaRandom(seed), ps = deltaProjStride(H, Hk), zo = deltaConvCh(H, Hk) + deltaHD(H);
  const p = new Float32Array(T * ps);
  for (let t = 0; t < T; t++) for (let c = 0; c < ps; c++) p[t * ps + c] = c >= zo ? r.n() * 1.5 : r.n();
  return p;
}
