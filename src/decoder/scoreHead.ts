// SPDX-License-Identifier: Apache-2.0
// Linear and 1-hidden-layer MLP scoring heads read from one or more layers' last-token residual stream,
// so a model scores with zero decode steps.
//
//   y = norm(h) . W + b      h: residual after `layer` layers (no final norm), norm 'rms' divides by
//                            sqrt(mean(h^2) + eps), 'none' leaves it unchanged.
//
// Format 'linear-score-head-v1':
//   { format, layer, norm, eps, dim, outputs: [...], weightF16 (base64 little-endian f16 row-major [d][o])
//     or weight (number[]), bias: [...], clamp?: [lo, hi], round?: boolean, layers?: number[] }
//
// Format 'mlp-score-head-v1' adds one hidden layer: z = act(norm(h) . W1 + b1), y = z . W + b
// with hiddenSize, weight1F16 / weight1 ([d][k]), bias1, act ('relu' | 'gelu'), and weightF16 / weight ([k][o]).

export interface LinearScoreHead {
  layer: number;
  norm: 'none' | 'rms';
  eps: number;
  dim: number;
  outputs: string[];
  /** dim * outputs (or hidden.size * outputs for MLP), row major [d][o]. */
  weight: Float32Array;
  bias: Float32Array;
  /** Clamp every output to [lo, hi] (for example 0..100). */
  clamp?: [number, number];
  /** Round outputs to integers. */
  round?: boolean;
  /** Read several layers' last-token states concatenated in ascending order (each normalized on its own);
   *  `layer` is the last of them and `dim` is their total. Absent: single `layer`. */
  layers?: number[];
  /** Optional hidden layer for 'mlp-score-head-v1'. */
  hidden?: { size: number; weight: Float32Array; bias: Float32Array; act: 'relu' | 'gelu' };
}

/** IEEE 754 half to float. */
export function f16ToF32(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

function base64Bytes(b64: string): Uint8Array {
  if (typeof atob === 'function') {
    const s = atob(b64);
    const out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  const B = (globalThis as unknown as { Buffer?: { from(s: string, enc: string): Uint8Array } }).Buffer;
  if (!B) throw Error('scoreHead: no base64 decoder');
  return new Uint8Array(B.from(b64, 'base64'));
}

function readWeights(f16: unknown, f32: unknown, n: number, name: string): Float32Array {
  if (typeof f16 === 'string') {
    const bytes = base64Bytes(f16);
    if (bytes.length !== n * 2) throw Error(`scoreHead: ${name}F16 has ${bytes.length} bytes, want ${n * 2}`);
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) w[i] = f16ToF32(dv.getUint16(i * 2, true));
    return w;
  }
  if (Array.isArray(f32)) {
    if (f32.length !== n) throw Error(`scoreHead: ${name} has ${f32.length} values, want ${n}`);
    return Float32Array.from(f32 as number[]);
  }
  throw Error(`scoreHead: no ${name}`);
}

/** Parse a score head JSON object. */
export function parseScoreHead(j: Record<string, unknown>): LinearScoreHead {
  const mlp = j.format === 'mlp-score-head-v1';
  if (j.format !== 'linear-score-head-v1' && !mlp) throw Error(`scoreHead: unknown format ${String(j.format)}`);
  const dim = Number(j.dim), outputs = j.outputs as string[], layer = Number(j.layer);
  if (!(dim > 0) || !Array.isArray(outputs) || outputs.length === 0 || !(layer >= 1)) throw Error('scoreHead: bad dim, outputs or layer');
  let hidden: LinearScoreHead['hidden'];
  if (mlp) {
    const size = Number(j.hiddenSize);
    if (!(size > 0)) throw Error('scoreHead: bad hiddenSize');
    const bias1 = Float32Array.from((j.bias1 ?? []) as number[]);
    if (bias1.length !== size) throw Error('scoreHead: bias1 length');
    if (j.act !== 'relu' && j.act !== 'gelu') throw Error(`scoreHead: unknown act ${String(j.act)}`);
    hidden = { size, weight: readWeights(j.weight1F16, j.weight1, dim * size, 'weight1'), bias: bias1, act: j.act };
  }
  const weight = readWeights(j.weightF16, j.weight, (hidden ? hidden.size : dim) * outputs.length, 'weight');
  if (!Array.isArray(j.bias) || j.bias.length !== outputs.length) throw Error('scoreHead: bias length');
  const bias = Float32Array.from(j.bias as number[]);
  const norm = j.norm === 'rms' ? 'rms' : 'none';
  const clamp = Array.isArray(j.clamp) && j.clamp.length === 2 ? [Number(j.clamp[0]), Number(j.clamp[1])] as [number, number] : undefined;
  let layers: number[] | undefined;
  if (j.layers !== undefined) {
    if (!Array.isArray(j.layers)) throw Error('scoreHead: layers must be an array');
    layers = j.layers.map(Number);
    if (layers.length < 1 || layers.some((l, i) => !(Number.isInteger(l) && l >= 1) || (i && l <= layers![i - 1])) || layers[layers.length - 1] !== layer || dim % layers.length) {
      throw Error('scoreHead: layers must be ascending layer counts ending at layer, with dim a multiple of their count');
    }
  }
  return { layer, norm, eps: Number(j.eps ?? 1e-6), dim, outputs, weight, bias, clamp, round: j.round === true, ...(layers ? { layers } : {}), ...(hidden ? { hidden } : {}) };
}

const gelu = (x: number): number => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

/** Apply a parsed score head to one hidden vector. Returns one value per output name. */
export function applyScoreHead(head: LinearScoreHead, h: Float32Array): Record<string, number> {
  if (h.length !== head.dim) throw Error(`scoreHead: hidden has ${h.length} values, head wants ${head.dim}`);
  const segs = head.layers ? head.layers.length : 1, seg = head.dim / segs, scales = new Float64Array(segs).fill(1);
  if (head.norm === 'rms') {
    for (let s = 0; s < segs; s++) {
      let ss = 0;
      for (let i = s * seg; i < (s + 1) * seg; i++) ss += h[i] * h[i];
      scales[s] = 1 / Math.sqrt(ss / seg + head.eps);
    }
  }
  const scaleAt = (d: number) => scales[segs === 1 ? 0 : Math.floor(d / seg)];
  const O = head.outputs.length, acc = new Float64Array(O);
  if (head.hidden) {
    const { size, weight: W1, bias: b1, act } = head.hidden, z = new Float64Array(size);
    for (let d = 0; d < head.dim; d++) {
      const x = h[d] * scaleAt(d);
      if (x === 0) continue;
      const r = d * size;
      for (let k = 0; k < size; k++) z[k] += x * W1[r + k];
    }
    for (let k = 0; k < size; k++) {
      const v = z[k] + b1[k], a = act === 'relu' ? Math.max(0, v) : gelu(v);
      if (a === 0) continue;
      const r = k * O;
      for (let o = 0; o < O; o++) acc[o] += a * head.weight[r + o];
    }
  } else {
    for (let d = 0; d < head.dim; d++) {
      const x = h[d] * scaleAt(d);
      if (x === 0) continue;
      const r = d * O;
      for (let o = 0; o < O; o++) acc[o] += x * head.weight[r + o];
    }
  }
  const out: Record<string, number> = {};
  for (let o = 0; o < O; o++) {
    let v = acc[o] + head.bias[o];
    if (head.clamp) v = Math.min(head.clamp[1], Math.max(head.clamp[0], v));
    if (head.round) v = Math.round(v);
    out[head.outputs[o]] = v;
  }
  return out;
}
