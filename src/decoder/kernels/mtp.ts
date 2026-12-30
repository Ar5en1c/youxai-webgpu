// SPDX-License-Identifier: Apache-2.0
// Lane 48B: the three small kernels the native Qwen3.5 MTP head needs on top of the engine's own attention and GEMV kernels.

/** fuse[c] = [ rmsnorm(e[c]) * ne | rmsnorm(h[c]) * nh ] as f16 (default) or f32 (embedding first, hidden second; norms stored as 1 + w). */
export function mtpFuseWgsl(f16 = true): string {
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { H: u32, cols: u32, eps: f32, p3: u32 }
@group(0) @binding(0) var<storage, read> e: array<f32>;
@group(0) @binding(1) var<storage, read> h: array<f32>;
@group(0) @binding(2) var<storage, read> ne: array<f32>;
@group(0) @binding(3) var<storage, read> nh: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<${f16 ? 'f16' : 'f32'}>;
@group(0) @binding(5) var<uniform> params: P;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let c = wid.x; let half = wid.y; let H = params.H;
  var ss = 0.0;
  for (var i = d; i < H; i = i + 256u) {
    var v = 0.0;
    if (half == 0u) { v = e[c * H + i]; } else { v = h[c * H + i]; }
    ss = ss + v * v;
  }
  red[d] = ss;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) {
    if (d < s) { red[d] = red[d] + red[d + s]; }
    workgroupBarrier();
  }
  let r = inverseSqrt(red[0] / f32(H) + params.eps);
  for (var i = d; i < H; i = i + 256u) {
    if (half == 0u) { let val = e[c * H + i] * r * ne[i]; o[c * 2u * H + i] = ${f16 ? 'f16(val)' : 'val'}; }
    else { let val = h[c * H + i] * r * nh[i]; o[c * 2u * H + H + i] = ${f16 ? 'f16(val)' : 'val'}; }
  }
}
`;
}

export const MTP_FUSE_WGSL = mtpFuseWgsl(true);

/** dst[r][w] = src[rows[r]][w] for n rows of W u32 words (gathers the hot head's 4-bit rows and scales out of the engine's tied table). */
export const MTP_GATHER_WGSL = /* wgsl */ `
struct P { W: u32, n: u32, stride: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read> rows: array<i32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> params: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total = params.W * params.n;
  for (var i = gid.x; i < total; i = i + params.stride) {
    let r = i / params.W; let w = i % params.W;
    dst[i] = src[u32(rows[r]) * params.W + w];
  }
}
`;

/** draft[s] = rows[idx[0]] and tok[0] = the same id: the hot index the argmax picked, as an engine token id, and the next step's input. */
export const MTP_MAP_WGSL = /* wgsl */ `
struct P { s: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> idx: array<u32>;
@group(0) @binding(1) var<storage, read> rows: array<i32>;
@group(0) @binding(2) var<storage, read_write> draft: array<u32>;
@group(0) @binding(3) var<storage, read_write> tok: array<u32>;
@group(0) @binding(4) var<uniform> params: P;
@compute @workgroup_size(1)
fn main() {
  let t = u32(rows[idx[0]]);
  draft[params.s] = t;
  tok[0] = t;
}
`;

/** GPU-resident MTP: out = z row st[feat] (the sync column whose output is draft step 1, k - 1 of the last round). Grid ceil(H / 256). */
export function mtpPickWgsl(H: number, featWord: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> st: array<u32>;
@group(0) @binding(1) var<storage, read> z: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < ${H}u) { o[i] = z[st[${featWord}u] * ${H}u + i]; }
}
`;
}

/**
 * GPU-resident MTP: write the position word (word 2) of every MTP uniform slot from SpecState. k = feat + 1 rows were kept by the last verify, so the
 * sync pass covers MTP rows pos - k .. pos - k + K (columns past k - 1 are scratch that later writes overwrite before any read), and chain step s
 * (1..K-1) sits at row pos + s - 1. Slots: 0 sync prologue, 1..K+1 sync column attention, then (prologue, attention) per chain step.
 */
export function mtpPosWgsl(K: number, posWord: number, featWord: number, pickOnly = false, CS = K + 1, eosWord = 6): string {
  const W = 64; // CS: columns of the sync pass, at least the previous round's K + 1
  let chain = '';
  for (let s = 1; s < K; s++) chain += `  dyn[${(CS + 2 * s - 1) * W + 2}u] = pos + ${s - 1}u;\n  dyn[${(CS + 2 * s) * W + 2}u] = pos + ${s - 1}u;\n`;
  // pickOnly (Wave 2B, the GGUF MTP layer): the sync pass attends for the kept column alone, at row p0 + feat = pos - 1, through slot 1.
  const att = pickOnly ? `  dyn[${W + 2}u] = pos - 1u;` : `  for (var t = 0u; t < ${CS}u; t = t + 1u) { dyn[(1u + t) * ${W}u + 2u] = p0 + t; }`;
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> st: array<u32>;
@group(0) @binding(1) var<storage, read_write> dyn: array<u32>;
@compute @workgroup_size(1)
fn main() {
  let pos = st[${posWord}u];
  let p0 = select(pos - (st[${featWord}u] + 1u), pos, st[${eosWord}u] >= 2u);
  dyn[2u] = p0;
${att}
${chain}}
`;
}

/**
 * Wave 2B, the GGUF MTP sync pass: only the last kept column (st[feat]) needs the layer's attention, o and MLP (the others only store their K / V
 * rows), so its rows move to column 0 and those run on one column: out = z row feat; q and gate row feat are copied to row 0 in place (element i
 * reads index feat * qd + i and writes index i, never another thread's source). Grid ceil(max(H, qd) / 256).
 */
export function mtpPickColWgsl(H: number, qd: number, featWord: number): string {
  return /* wgsl */ `
@group(0) @binding(0) var<storage, read> st: array<u32>;
@group(0) @binding(1) var<storage, read> z: array<f32>;
@group(0) @binding(2) var<storage, read_write> o: array<f32>;
@group(0) @binding(3) var<storage, read_write> q: array<f32>;
@group(0) @binding(4) var<storage, read_write> gate: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let f = st[${featWord}u];
  if (i < ${H}u) { o[i] = z[f * ${H}u + i]; }
  if (i < ${qd}u) { q[i] = q[f * ${qd}u + i]; gate[i] = gate[f * ${qd}u + i]; }
}
`;
}
