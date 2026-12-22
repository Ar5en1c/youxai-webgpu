// SPDX-License-Identifier: Apache-2.0
// The kernels LFM3 needs beside the shared GGUF matmuls, RoPE prologue and attention. All of them are core WebGPU 1.0 apart from the f16 activation
// type of the f16 tiers: reductions go through workgroup memory, so one text serves every tier.

const T16 = (f16: boolean) => (f16 ? 'vec4<f16>' : 'vec4<f32>');

/** x[t] += rmsnorm(y[t]) * w, the sandwich norm after an operator or the MLP (a plain add without `norm`). One workgroup per token row. Bindings: 0 y, 1 x, 2 params { K, T, eps }, 3 w. */
export function postNormAddWgsl(norm: boolean): string {
  return /* wgsl */ `
struct P { K: u32, T: u32, eps: f32, p3: u32 }
@group(0) @binding(0) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> params: P;
${norm ? '@group(0) @binding(3) var<storage, read> nw: array<vec4<f32>>;\nvar<workgroup> red: array<f32, 256>;' : ''}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) t: u32) {
  let n = params.K / 4u; let base = wid.x * n;
  ${norm ? `var ss = 0.0;
  for (var i = t; i < n; i = i + 256u) { let v = y[base + i]; ss = ss + dot(v, v); }
  red[t] = ss;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s >> 1u) { if (t < s) { red[t] = red[t] + red[t + s]; } workgroupBarrier(); }
  let rn = inverseSqrt(red[0] / f32(params.K) + params.eps);` : ''}
  for (var i = t; i < n; i = i + 256u) { x[base + i] = x[base + i] + y[base + i]${norm ? ' * rn * nw[i]' : ''}; }
}
`;
}

/**
 * The gated short convolution between its two projections. bcx rows are [b | c | x] (H each); u = b * x is filtered per channel by a causal kernel of
 * `width` taps (w[h * width + k], k = 0 the oldest) that starts from the state (the last width - 1 rows of u), and the output is c * conv(u).
 * Bindings: 0 bcx, 1 state in, 2 w, 3 out (the next matmul's activations), 4 params { H, T }.
 */
export function shortConvWgsl(width: number, f16: boolean): string {
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { H: u32, T: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> bcx: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> st: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<${T16(f16)}>;
@group(0) @binding(4) var<uniform> params: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) i: u32) {
  let n = params.H / 4u; let t = wid.y; let j = wid.x * 256u + i;
  if (j >= n) { return; }
  var a = vec4<f32>(0.0);
  for (var k = 0u; k < ${width}u; k = k + 1u) {
    let at = t + k; var u: vec4<f32>;
    if (at < ${width - 1}u) { u = st[at * n + j]; } else { let r = (at - ${width - 1}u) * 3u * n; u = bcx[r + j] * bcx[r + 2u * n + j]; }
    let q = j * 4u;
    a = a + u * vec4<f32>(w[q * ${width}u + k], w[(q + 1u) * ${width}u + k], w[(q + 2u) * ${width}u + k], w[(q + 3u) * ${width}u + k]);
  }
  o[t * n + j] = ${T16(f16)}(bcx[(t * 3u + 1u) * n + j] * a);
}
`;
}

/** The convolution state after T tokens: the last width - 1 rows of u = b * x, the older ones carried over when T is shorter. Bindings: 0 bcx, 1 state in, 2 state out, 3 params { H, T }. */
export function convStateWgsl(width: number): string {
  return /* wgsl */ `
struct P { H: u32, T: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> bcx: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> st: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> so: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) i: u32) {
  let n = params.H / 4u; let k = wid.y; let j = wid.x * 256u + i;
  if (j >= n) { return; }
  let at = params.T + k;
  if (at < ${width - 1}u) { so[k * n + j] = st[at * n + j]; }
  else { let r = (at - ${width - 1}u) * 3u * n; so[k * n + j] = bcx[r + j] * bcx[r + 2u * n + j]; }
}
`;
}

/**
 * One sigmoid gate per query head on the attention output. 'move' reads f32 rows and writes the next matmul's activations (prefill), 'inplace' scales the
 * activations the decode merge already wrote. Bindings: 0 gate [T, heads], [1 att, move only], then the activations, then params { heads, D, T }.
 */
export function headGateWgsl(mode: 'move' | 'inplace', f16: boolean): string {
  const mv = mode === 'move', V = T16(f16);
  return /* wgsl */ `
${f16 ? 'enable f16;\n' : ''}struct P { heads: u32, D: u32, T: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> gate: array<f32>;
${mv ? '@group(0) @binding(1) var<storage, read> att: array<vec4<f32>>;' : ''}
@group(0) @binding(${mv ? 2 : 1}) var<storage, read_write> o: array<${V}>;
@group(0) @binding(${mv ? 3 : 2}) var<uniform> params: P;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) i: u32) {
  let d4 = params.D / 4u; let n = params.heads * d4; let t = wid.y; let j = wid.x * 256u + i;
  if (j >= n) { return; }
  let g = 1.0 / (1.0 + exp(-gate[t * params.heads + j / d4]));
  o[t * n + j] = ${V}(vec4<f32>(${mv ? 'att' : 'o'}[t * n + j]) * g);
}
`;
}
