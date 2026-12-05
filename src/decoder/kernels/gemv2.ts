// SPDX-License-Identifier: Apache-2.0
// 2-bit group-32 GEMV (decode) for a very wide, memory-bound matrix such as a 248,320 x 2,048 lm_head. Wave 7A kill-test.
// Adapted from the word form of kernels/gemvMulti.ts (wordWgsl): a lane owns one u32 word per row, here 16 codes of 2 bits,
// walking words lane, lane + 32, ...; a subgroup owns R rows; one f16 scale per 32 weights (two words), w = (code - 2) * scale
// (codes 0..3), the zero point folded out per word: sum((c - 2) x) = sum(c x) - 2 sum(x). f16 activations, f32 accumulate,
// subgroupAdd, one guarded store. Same bindings and param block as the 4-bit word kernel, so a call site swaps the pipeline.
// Weight bytes per weight: 0.25 + 2 / 32 = 0.3125 (4-bit g32: 0.5625).
//
// Not the Gemma engine's 2-bit family (kernels/qgemv.ts, tile layout qlayout.ts): that one is tied to Gemma's per-layer
// tile format and MLP-fold plans; this is the plain row-major group-32 format, which is what a tied lm_head would be exported as.

export interface Word2Opts { wg: number; R: number }
export const word2Name = (o: Word2Opts) => `g32-gemvw2-store-w${o.wg}r${o.R}`;
export const word2RowsPerWg = (o: Word2Opts) => (o.wg / 32) * o.R;

export function word2Wgsl(o: Word2Opts): string {
  const { wg, R } = o;
  if (wg % 32 || wg > 256 || R < 1 || R > 16) throw Error('gemvw2: bad geometry ' + JSON.stringify(o));
  const rows = Array.from({ length: R }, (_, i) => i);
  const L: string[] = [];
  L.push('enable f16;', 'enable subgroups;');
  L.push('struct P { numRows: u32, nGroups: u32, kVec4: u32, eps: f32, dstStride: u32, xStride: u32, p0: u32, p1: u32 }');
  L.push('@group(0) @binding(0) var<storage, read> wq: array<u32>;');
  L.push('@group(0) @binding(1) var<storage, read> sc: array<u32>;');
  L.push('@group(0) @binding(2) var<storage, read> x: array<vec4<f16>>;');
  L.push('@group(0) @binding(3) var<storage, read_write> dst: array<f32>;');
  L.push('@group(0) @binding(4) var<uniform> params: P;');
  L.push('fn scaleAt(i: u32) -> f32 { let p = unpack2x16float(sc[i >> 1u]); return select(p.x, p.y, (i & 1u) == 1u); }');
  L.push('fn c4(w: u32, s: u32) -> vec4<f32> { return vec4<f32>((vec4<u32>(w >> s) >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u)); }');
  L.push(`@compute @workgroup_size(${wg})`);
  L.push('fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {');
  L.push('  let lane = lid & 31u;');
  L.push('  let group = wid.x + nwg.x * wid.y;');
  L.push(`  let rowBase = (group * ${wg / 32}u + (lid >> 5u)) * ${R}u;`);
  L.push('  let kWords = params.nGroups * 2u;');
  for (const i of rows) L.push(`  let rr${i} = min(rowBase + ${i}u, params.numRows - 1u);`);
  for (const i of rows) L.push(`  var a${i} = 0.0;`);
  L.push('  for (var wi = lane; wi < kWords; wi = wi + 32u) {');
  for (let j = 0; j < 4; j++) L.push(`    let x${j} = vec4<f32>(x[wi * 4u + ${j}u]);`);
  L.push('    let xs = 2.0 * dot(x0 + x1 + x2 + x3, vec4<f32>(1.0));');
  for (const i of rows) {
    L.push('    {');
    L.push(`      let w = wq[rr${i} * kWords + wi]; let s = scaleAt(rr${i} * params.nGroups + wi / 2u);`);
    L.push(`      a${i} = a${i} + s * ((dot(c4(w, 0u), x0) + dot(c4(w, 8u), x1) + dot(c4(w, 16u), x2) + dot(c4(w, 24u), x3)) - xs);`);
    L.push('    }');
  }
  L.push('  }');
  for (const i of rows) L.push(`  let t${i} = subgroupAdd(a${i});`);
  L.push('  if (lane == 0u) {');
  for (const i of rows) L.push(`    if (rowBase + ${i}u < params.numRows) { dst[rowBase + ${i}u] = t${i}; }`);
  L.push('  }');
  L.push('}');
  return L.join('\n');
}

export function word2Dispatch(o: Word2Opts, rows: number): [number, number, number] {
  const groups = Math.ceil(rows / word2RowsPerWg(o));
  if (groups <= 65535) return [groups, 1, 1];
  const y = Math.ceil(groups / 65535);
  return [Math.ceil(groups / y), y, 1];
}

/** Pack codes [rows][K] (0..3) into u32 words, code j of a word at bits 2j. */
export function pack2bit(codes: ArrayLike<number>, rows: number, K: number): Uint32Array {
  const kw = K / 16, out = new Uint32Array(rows * kw);
  for (let r = 0; r < rows; r++) for (let w = 0; w < kw; w++) {
    let v = 0;
    for (let j = 0; j < 16; j++) v |= (codes[r * K + w * 16 + j] & 3) << (2 * j);
    out[r * kw + w] = v >>> 0;
  }
  return out;
}

/** CPU reference of the kernel's maths: y[r] = sum_k (code - 2) * scale[r][k / 32] * x[k]. */
export function gemv2Ref(codes: ArrayLike<number>, scales: ArrayLike<number>, x: ArrayLike<number>, rows: number, K: number): Float64Array {
  const y = new Float64Array(rows), ng = K / 32;
  for (let r = 0; r < rows; r++) {
    let a = 0;
    for (let g = 0; g < ng; g++) { let d = 0; for (let k = 0; k < 32; k++) d += (codes[r * K + g * 32 + k] - 2) * x[g * 32 + k]; a += scales[r * ng + g] * d; }
    y[r] = a;
  }
  return y;
}
