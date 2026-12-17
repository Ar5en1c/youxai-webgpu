// SPDX-License-Identifier: Apache-2.0
// GGML block formats the engine runs, their GPU layout, and a CPU reference dequantizer written in ggml's own loop order
// (ggml-quants.c dequantize_row_*), so it is an independent check of the WGSL kernels' sub-block formulas.
//
// GPU layout. Every block is stored as the file has it, except four types whose odd byte sizes would force unaligned u32 reads
// in WGSL; their blocks are padded to a whole number of words at load (a copy, no re-quantization, bit-exact):
//   Q2_0  18 B -> 20 B: d f16 @0, 2 pad bytes, qs[16] @4 (64 two-bit codes, 16 per u32 word; PQ2_0 34 B -> 36 B the same way, qs[32] @4)
//   Q4_0  18 B -> 20 B: d f16 @0, 2 pad bytes, qs[16] @4
//   Q1_0  18 B -> 20 B: d f16 @0, 2 pad bytes, qs[16] @4 (128 sign bits = 4 units of 32 weights, one u32 word each)
//   Q8_0  34 B -> 36 B: d f16 @0, 2 pad bytes, qs int8[32] @4
//   Q5_0  22 B -> 24 B: d f16 @0, 2 pad bytes, qh u32 @4, qs[16] @8
//   Q6_K 210 B -> 212 B: the block, then 2 pad bytes (d f16 stays @208)
// Q4_K (144 B), Q5_K (176 B), IQ4_XS (136 B), F16 and F32 are word aligned as stored.
import { GGML, GGML_TYPES, ggmlTypeName } from './reader';

export interface GpuQuant {
  id: number;
  name: string;
  /** Weights per block (32 per unit for F16 / F32). */
  blockElems: number;
  /** Bytes per block in the file. */
  fileBytes: number;
  /** u32 words per block on the GPU. */
  gpuWords: number;
}

export const GPU_QUANTS: Readonly<Record<number, GpuQuant>> = {
  // F32 and F16 have no block; the kernels treat 32 consecutive weights as one unit, so a row of K is K / 32 units.
  [GGML.F32]: { id: GGML.F32, name: 'F32', blockElems: 32, fileBytes: 128, gpuWords: 32 },
  [GGML.F16]: { id: GGML.F16, name: 'F16', blockElems: 32, fileBytes: 64, gpuWords: 16 },
  // Q1_0: 128 weights per block (4 units of 32), 18 B in the file, 20 B (5 words) on the GPU.
  [GGML.Q1_0]: { id: GGML.Q1_0, name: 'Q1_0', blockElems: 128, fileBytes: 18, gpuWords: 5 },
  // Q2_0 (ternary Bonsai-2): 64 weights per block (2 units of 32), 18 B in the file, 20 B (5 words) on the GPU. PQ2_0 is the same codec at 128 per block.
  [GGML.Q2_0]: { id: GGML.Q2_0, name: 'Q2_0', blockElems: 64, fileBytes: 18, gpuWords: 5 },
  [GGML.PQ2_0]: { id: GGML.PQ2_0, name: 'PQ2_0', blockElems: 128, fileBytes: 34, gpuWords: 9 },
  [GGML.Q4_0]: { id: GGML.Q4_0, name: 'Q4_0', blockElems: 32, fileBytes: 18, gpuWords: 5 },
  [GGML.Q5_0]: { id: GGML.Q5_0, name: 'Q5_0', blockElems: 32, fileBytes: 22, gpuWords: 6 },
  [GGML.Q8_0]: { id: GGML.Q8_0, name: 'Q8_0', blockElems: 32, fileBytes: 34, gpuWords: 9 },
  [GGML.Q4_K]: { id: GGML.Q4_K, name: 'Q4_K', blockElems: 256, fileBytes: 144, gpuWords: 36 },
  [GGML.Q5_K]: { id: GGML.Q5_K, name: 'Q5_K', blockElems: 256, fileBytes: 176, gpuWords: 44 },
  [GGML.Q6_K]: { id: GGML.Q6_K, name: 'Q6_K', blockElems: 256, fileBytes: 210, gpuWords: 53 },
  [GGML.IQ4_XS]: { id: GGML.IQ4_XS, name: 'IQ4_XS', blockElems: 256, fileBytes: 136, gpuWords: 34 },
};
/** ggml's kvalues_iq4nl: the non-linear 4-bit codebook of IQ4_NL / IQ4_XS. */
export const KVALUES_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113] as const;
export const SUPPORTED_GGML_TYPES = Object.values(GPU_QUANTS).map((q) => q.name);

export function gpuQuant(type: number): GpuQuant {
  const q = GPU_QUANTS[type];
  if (!q) throw Error(`gguf: weight type ${ggmlTypeName(type)} is not supported (supported: ${SUPPORTED_GGML_TYPES.join(', ')})`);
  return q;
}

/** u32 words of one GPU row of K weights. */
export function gpuRowWords(type: number, K: number): number {
  const q = gpuQuant(type);
  if (K % q.blockElems) throw Error(`gguf: a row of ${K} is not a whole number of ${q.name} blocks (${q.blockElems})`);
  return (K / q.blockElems) * q.gpuWords;
}

const f32buf = new Float32Array(1);
const u32buf = new Uint32Array(f32buf.buffer);
/** IEEE half to f32 (exact for every finite half, subnormals included). */
export function f16ToF32(h: number): number {
  const s = (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
  if (e === 0) {
    if (m === 0) { u32buf[0] = s; return f32buf[0]; }
    const v = m / 1024 * Math.pow(2, -14);
    return s ? -v : v;
  }
  if (e === 31) { u32buf[0] = s | 0x7f800000 | (m << 13); return f32buf[0]; }
  u32buf[0] = s | ((e + 112) << 23) | (m << 13);
  return f32buf[0];
}
/** f32 to the nearest half (ties to even); used by the tests' quantizers and the config reader. */
export function f32ToF16(x: number): number {
  f32buf[0] = x;
  const b = u32buf[0], s = (b >>> 16) & 0x8000;
  let e = ((b >>> 23) & 255) - 112, m = b & 0x7fffff;
  if (((b >>> 23) & 255) === 255) return s | 0x7c00 | (m ? 0x200 : 0);
  if (e >= 31) return s | 0x7c00;
  if (e <= 0) {
    if (e < -10) return s;
    m |= 0x800000;
    const sh = 14 - e;
    let h = m >> sh;
    const rem = m & ((1 << sh) - 1), half = 1 << (sh - 1);
    if (rem > half || (rem === half && (h & 1))) h++;
    return s | h;
  }
  let h = s | (e << 10) | (m >> 13);
  const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
  return h;
}

/** Copy blocks into their GPU layout. `raw` holds nBlocks whole blocks of `type` as the file stores them. */
export function repackForGpu(type: number, raw: Uint8Array): Uint8Array {
  const q = gpuQuant(type);
  if (type === GGML.F32 || type === GGML.F16 || type === GGML.Q4_K || type === GGML.Q5_K || type === GGML.IQ4_XS) {
    if (raw.length % 4 === 0) return raw;
    const o = new Uint8Array(Math.ceil(raw.length / 4) * 4); o.set(raw); return o;
  }
  if (raw.length % q.fileBytes) throw Error(`gguf: ${q.name} tensor is ${raw.length} B, not a multiple of ${q.fileBytes}`);
  const n = raw.length / q.fileBytes, gb = q.gpuWords * 4, out = new Uint8Array(n * gb);
  for (let b = 0; b < n; b++) {
    const s = b * q.fileBytes, d = b * gb;
    if (type === GGML.Q6_K) out.set(raw.subarray(s, s + 210), d);
    else { out[d] = raw[s]; out[d + 1] = raw[s + 1]; out.set(raw.subarray(s + 2, s + q.fileBytes), d + 4); }
  }
  return out;
}

function scaleMinK4(sc: Uint8Array, o: number, j: number): [number, number] {
  if (j < 4) return [sc[o + j] & 63, sc[o + j + 4] & 63];
  return [(sc[o + j + 4] & 15) | ((sc[o + j - 4] >> 6) << 4), (sc[o + j + 4] >> 4) | ((sc[o + j] >> 6) << 4)];
}
const f = Math.fround;
const h16 = (b: Uint8Array, o: number) => f16ToF32(b[o] | (b[o + 1] << 8));
const i8 = (x: number) => (x << 24) >> 24;

/** Dequantize `n` weights (a whole number of blocks) of `type` stored as the FILE has them (no padding). ggml's loop order and f32 rounding. */
export function dequantTensor(type: number, b: Uint8Array, n: number): Float32Array {
  const y = new Float32Array(n);
  switch (type) {
    case GGML.F32: { const dv = new DataView(b.buffer, b.byteOffset, b.byteLength); for (let i = 0; i < n; i++) y[i] = dv.getFloat32(4 * i, true); return y; }
    case GGML.F16: for (let i = 0; i < n; i++) y[i] = f16ToF32(b[2 * i] | (b[2 * i + 1] << 8)); return y;
    case GGML.BF16: { for (let i = 0; i < n; i++) { u32buf[0] = (b[2 * i] | (b[2 * i + 1] << 8)) << 16; y[i] = f32buf[0]; } return y; }
    case GGML.Q1_0: {
      // ggml-quants.c dequantize_row_q1_0: weight j of a block = bit (j % 8) of qs[j / 8]; a set bit is +d, a clear bit is -d.
      for (let blk = 0; blk < n / 128; blk++) {
        const o = blk * 18, d = h16(b, o);
        for (let j = 0; j < 128; j++) y[blk * 128 + j] = (b[o + 2 + (j >> 3)] >> (j & 7)) & 1 ? d : -d;
      }
      return y;
    }
    case GGML.Q2_0: case GGML.PQ2_0: {
      // ggml-quants.c dequantize_row_q2_0 / dequantize_row_pq2_0: code j of a block = bits 2 * (j % 4) of qs[j / 4]; (code - 1) * d (00 = -1, 01 = 0, 10 = +1, 11 = +2).
      const qk = type === GGML.Q2_0 ? 64 : 128, bb = 2 + qk / 4;
      for (let blk = 0; blk < n / qk; blk++) {
        const o = blk * bb, d = h16(b, o);
        for (let j = 0; j < qk; j++) y[blk * qk + j] = (((b[o + 2 + (j >> 2)] >> ((j & 3) * 2)) & 3) - 1) * d;
      }
      return y;
    }
    case GGML.Q4_0: {
      for (let blk = 0; blk < n / 32; blk++) {
        const o = blk * 18, d = h16(b, o);
        for (let j = 0; j < 16; j++) { y[blk * 32 + j] = f(((b[o + 2 + j] & 15) - 8) * d); y[blk * 32 + j + 16] = f(((b[o + 2 + j] >> 4) - 8) * d); }
      }
      return y;
    }
    case GGML.Q5_0: {
      for (let blk = 0; blk < n / 32; blk++) {
        const o = blk * 22, d = h16(b, o), qh = (b[o + 2] | (b[o + 3] << 8) | (b[o + 4] << 16) | (b[o + 5] << 24)) >>> 0;
        for (let j = 0; j < 16; j++) {
          const x0 = ((b[o + 6 + j] & 15) | (((qh >>> j) << 4) & 16)) - 16, x1 = ((b[o + 6 + j] >> 4) | ((qh >>> (j + 12)) & 16)) - 16;
          y[blk * 32 + j] = f(x0 * d); y[blk * 32 + j + 16] = f(x1 * d);
        }
      }
      return y;
    }
    case GGML.IQ4_XS: {
      for (let blk = 0; blk < n / 256; blk++) {
        const o = blk * 136, d = h16(b, o), sh = b[o + 2] | (b[o + 3] << 8);
        for (let ib = 0; ib < 8; ib++) {
          const ls = ((b[o + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
          const dl = f(d * (ls - 32)), q = o + 8 + 16 * ib, yo = blk * 256 + 32 * ib;
          for (let j = 0; j < 16; j++) { y[yo + j] = f(dl * KVALUES_IQ4NL[b[q + j] & 15]); y[yo + j + 16] = f(dl * KVALUES_IQ4NL[b[q + j] >> 4]); }
        }
      }
      return y;
    }
    case GGML.Q8_0: {
      for (let blk = 0; blk < n / 32; blk++) { const o = blk * 34, d = h16(b, o); for (let j = 0; j < 32; j++) y[blk * 32 + j] = f(d * i8(b[o + 2 + j])); }
      return y;
    }
    case GGML.Q4_K: {
      for (let blk = 0; blk < n / 256; blk++) {
        const o = blk * 144, d = h16(b, o), mn = h16(b, o + 2);
        let q = o + 16, is = 0, yo = blk * 256;
        for (let j = 0; j < 256; j += 64) {
          const [s1, m1] = scaleMinK4(b, o + 4, is), [s2, m2] = scaleMinK4(b, o + 4, is + 1);
          const d1 = f(d * s1), mm1 = f(mn * m1), d2 = f(d * s2), mm2 = f(mn * m2);
          for (let l = 0; l < 32; l++) y[yo++] = f(f(d1 * (b[q + l] & 15)) - mm1);
          for (let l = 0; l < 32; l++) y[yo++] = f(f(d2 * (b[q + l] >> 4)) - mm2);
          q += 32; is += 2;
        }
      }
      return y;
    }
    case GGML.Q5_K: {
      for (let blk = 0; blk < n / 256; blk++) {
        const o = blk * 176, d = h16(b, o), mn = h16(b, o + 2), qh = o + 16;
        let ql = o + 48, is = 0, u1 = 1, u2 = 2, yo = blk * 256;
        for (let j = 0; j < 256; j += 64) {
          const [s1, m1] = scaleMinK4(b, o + 4, is), [s2, m2] = scaleMinK4(b, o + 4, is + 1);
          const d1 = f(d * s1), mm1 = f(mn * m1), d2 = f(d * s2), mm2 = f(mn * m2);
          for (let l = 0; l < 32; l++) y[yo++] = f(f(d1 * ((b[ql + l] & 15) + (b[qh + l] & u1 ? 16 : 0))) - mm1);
          for (let l = 0; l < 32; l++) y[yo++] = f(f(d2 * ((b[ql + l] >> 4) + (b[qh + l] & u2 ? 16 : 0))) - mm2);
          ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
      }
      return y;
    }
    case GGML.Q6_K: {
      for (let blk = 0; blk < n / 256; blk++) {
        const o = blk * 210, d = h16(b, o + 208);
        let ql = o, qh = o + 128, sc = o + 192, yo = blk * 256;
        for (let h = 0; h < 256; h += 128) {
          for (let l = 0; l < 32; l++) {
            const is = l >> 4;
            const q1 = ((b[ql + l] & 15) | (((b[qh + l] >> 0) & 3) << 4)) - 32;
            const q2 = ((b[ql + l + 32] & 15) | (((b[qh + l] >> 2) & 3) << 4)) - 32;
            const q3 = ((b[ql + l] >> 4) | (((b[qh + l] >> 4) & 3) << 4)) - 32;
            const q4 = ((b[ql + l + 32] >> 4) | (((b[qh + l] >> 6) & 3) << 4)) - 32;
            y[yo + l] = f(f(d * i8(b[sc + is])) * q1);
            y[yo + l + 32] = f(f(d * i8(b[sc + is + 2])) * q2);
            y[yo + l + 64] = f(f(d * i8(b[sc + is + 4])) * q3);
            y[yo + l + 96] = f(f(d * i8(b[sc + is + 6])) * q4);
          }
          yo += 128; ql += 64; qh += 32; sc += 8;
        }
      }
      return y;
    }
  }
  throw Error(`gguf: CPU dequant of ${ggmlTypeName(type)} is not implemented`);
}

/** Bytes of `n` weights of `type` as the file stores them. */
export function fileBytesOf(type: number, n: number): number {
  const ti = GGML_TYPES[type];
  if (!ti) throw Error(`gguf: unknown type ${type}`);
  return (n / ti.blockSize) * ti.typeSize;
}
