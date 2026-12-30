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
//   Q3_K 110 B -> 112 B: the block, then 2 pad bytes (hmask[32] @0, qs[64] @32, scales[12] @96, d f16 @108)
//   IQ4_NL 18 B -> 20 B: d f16 @0, 2 pad bytes, qs[16] @4 (the Q4_0 layout)
// Q4_K (144 B), Q5_K (176 B), Q2_K (84 B), Q4_1 (20 B), Q5_1 (24 B), IQ4_XS (136 B), F16 and F32 are word aligned as stored.
//
// Ternary types that are RE-ENCODED (lossless, a CPU repack at load, no re-quantization) into the PQ2_0 GPU block (36 B: d f16 @0, 2 zero bytes,
// 32 bytes of 2-bit codes @4, code = trit + 1, 4 per byte, lowest bits first), so every kernel reads them with the PQ2_0 decoder:
//   PTQ1_0 28 B per 128 (5 trits per byte, d @26)        -> 1 PQ2_0 block (9 words)
//   TQ2_0  66 B per 256 (qs[64], d @64)                  -> 2 PQ2_0 blocks side by side (18 words), the f16 d written to both
//   TQ1_0  54 B per 256 (qs[48], qh[4], d @52)           -> 2 PQ2_0 blocks side by side (18 words), the f16 d written to both
// Weight 0..127 of a 256 block are in the first PQ2_0 block, 128..255 in the second, so a unit of 32 weights is wholly inside one PQ2_0 block.
import { GGML, GGML_TYPES, ggmlTypeName } from './reader';
import { unsupportedQuantError } from '../errors';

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
  // PTQ1_0 (PrismML, 143): 128 trits per 28 B in the file, repacked at load into one PQ2_0 GPU block (9 words); see the layout notes above.
  [GGML.PTQ1_0]: { id: GGML.PTQ1_0, name: 'PTQ1_0', blockElems: 128, fileBytes: 28, gpuWords: 9 },
  // TQ1_0 / TQ2_0 (ggml 34 / 35): 256 ternary weights per block, repacked at load into TWO PQ2_0 GPU blocks (18 words) with a duplicated d.
  [GGML.TQ1_0]: { id: GGML.TQ1_0, name: 'TQ1_0', blockElems: 256, fileBytes: 54, gpuWords: 18 },
  [GGML.TQ2_0]: { id: GGML.TQ2_0, name: 'TQ2_0', blockElems: 256, fileBytes: 66, gpuWords: 18 },
  [GGML.Q4_0]: { id: GGML.Q4_0, name: 'Q4_0', blockElems: 32, fileBytes: 18, gpuWords: 5 },
  [GGML.Q4_1]: { id: GGML.Q4_1, name: 'Q4_1', blockElems: 32, fileBytes: 20, gpuWords: 5 },
  [GGML.Q5_0]: { id: GGML.Q5_0, name: 'Q5_0', blockElems: 32, fileBytes: 22, gpuWords: 6 },
  [GGML.Q5_1]: { id: GGML.Q5_1, name: 'Q5_1', blockElems: 32, fileBytes: 24, gpuWords: 6 },
  [GGML.Q8_0]: { id: GGML.Q8_0, name: 'Q8_0', blockElems: 32, fileBytes: 34, gpuWords: 9 },
  [GGML.IQ4_NL]: { id: GGML.IQ4_NL, name: 'IQ4_NL', blockElems: 32, fileBytes: 18, gpuWords: 5 },
  [GGML.Q2_K]: { id: GGML.Q2_K, name: 'Q2_K', blockElems: 256, fileBytes: 84, gpuWords: 21 },
  [GGML.Q3_K]: { id: GGML.Q3_K, name: 'Q3_K', blockElems: 256, fileBytes: 110, gpuWords: 28 },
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
  if (!q) throw unsupportedQuantError(ggmlTypeName(type));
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

// Trit digits of a ggml TQ1_0 / PTQ1_0 byte: digit k of byte b is (((b * 3^k) & 255) * 3) >> 8 in 0..2 (trit + 1), the trick of ggml's dequantize_row_tq1_0.
const TRIT = (() => {
  const t = new Uint8Array(256 * 5), p = [1, 3, 9, 27, 81];
  for (let b = 0; b < 256; b++) for (let k = 0; k < 5; k++) t[b * 5 + k] = (((b * p[k]) & 255) * 3) >> 8;
  return t;
})();

/** The 128 codes (trit + 1, 0..2) of one PTQ1_0 block of the file at `o` into `w`. Layout recovered from the PQ2_0 twins of the Bonsai-2 files (verified byte for byte). */
function ptq1Codes(b: Uint8Array, o: number, w: Uint8Array): void {
  // qs[0..15]: weight i (0..79) is digit i / 16 of byte i % 16
  for (let i = 0; i < 16; i++) { const L = b[o + i] * 5; w[i] = TRIT[L]; w[16 + i] = TRIT[L + 1]; w[32 + i] = TRIT[L + 2]; w[48 + i] = TRIT[L + 3]; w[64 + i] = TRIT[L + 4]; }
  // qs[16..23]: weight 80 + m (m 0..39) is digit m / 8 of byte 16 + m % 8
  for (let i = 0; i < 8; i++) { const L = b[o + 16 + i] * 5; w[80 + i] = TRIT[L]; w[88 + i] = TRIT[L + 1]; w[96 + i] = TRIT[L + 2]; w[104 + i] = TRIT[L + 3]; w[112 + i] = TRIT[L + 4]; }
  // qs[24..25]: weight 120 + m (m 0..7) is digit m / 2 of byte 24 + m % 2 (four digits each)
  for (let i = 0; i < 2; i++) { const L = b[o + 24 + i] * 5; w[120 + i] = TRIT[L]; w[122 + i] = TRIT[L + 1]; w[124 + i] = TRIT[L + 2]; w[126 + i] = TRIT[L + 3]; }
}

/** The 256 codes (trit + 1, 0..2) of one TQ1_0 block at `o` into `w`, in ggml's dequantize_row_tq1_0 order: qs[0..31] x 5 digits x 32, qs[32..47] x 5 x 16, then qh[0..3] x 4 digits x 4. */
function tq1Codes(b: Uint8Array, o: number, w: Uint8Array): void {
  for (let n = 0; n < 5; n++) for (let m = 0; m < 32; m++) w[n * 32 + m] = TRIT[b[o + m] * 5 + n];
  for (let n = 0; n < 5; n++) for (let m = 0; m < 16; m++) w[160 + n * 16 + m] = TRIT[b[o + 32 + m] * 5 + n];
  for (let n = 0; n < 4; n++) for (let m = 0; m < 4; m++) w[240 + n * 4 + m] = TRIT[b[o + 48 + m] * 5 + n];
}

// PTQ1_0 repack tables: PK[(digit * 4 + k) * 256 + byte] = (digit of `byte`) << 2k, the code placed at bit 2k of the output byte that holds it, so one output
// byte is the OR of four lookups (no intermediate 128-code array). 5120 B.
const PK = (() => {
  const t = new Uint8Array(5 * 4 * 256);
  for (let dg = 0; dg < 5; dg++) for (let k = 0; k < 4; k++) for (let b = 0; b < 256; b++) t[(dg * 4 + k) * 256 + b] = TRIT[b * 5 + dg] << (2 * k);
  return t;
})();

/** PTQ1_0 -> PQ2_0 GPU blocks (36 B) for `n` blocks; same result as ptq1Codes + putPq2Block, about twice as fast. */
function repackPtq1(raw: Uint8Array, n: number, out: Uint8Array): void {
  for (let b = 0, s = 0, d = 0; b < n; b++, s += 28, d += 36) {
    out[d] = raw[s + 26]; out[d + 1] = raw[s + 27]; out[d + 2] = 0; out[d + 3] = 0;
    const o = d + 4;
    // weights 0..79: digit dg of byte c is weight 16 dg + c, output byte 4 dg + (c >> 2), bits 2 (c & 3)
    for (let dg = 0; dg < 5; dg++) {
      const t = dg * 1024;
      for (let g = 0; g < 4; g++) { const i = s + 4 * g; out[o + 4 * dg + g] = PK[t + raw[i]] | PK[t + 256 + raw[i + 1]] | PK[t + 512 + raw[i + 2]] | PK[t + 768 + raw[i + 3]]; }
    }
    // weights 80..119: digit dg of byte 16 + c (c 0..7) is weight 80 + 8 dg + c, output byte 20 + 2 dg + (c >> 2)
    for (let dg = 0; dg < 5; dg++) {
      const t = dg * 1024;
      for (let g = 0; g < 2; g++) { const i = s + 16 + 4 * g; out[o + 20 + 2 * dg + g] = PK[t + raw[i]] | PK[t + 256 + raw[i + 1]] | PK[t + 512 + raw[i + 2]] | PK[t + 768 + raw[i + 3]]; }
    }
    // weights 120..127: digit dg (0..3) of byte 24 + c (c 0..1) is weight 120 + 2 dg + c: output bytes 30 (dg 0, 1) and 31 (dg 2, 3)
    const x = raw[s + 24], y = raw[s + 25];
    out[o + 30] = TRIT[x * 5] | (TRIT[y * 5] << 2) | (TRIT[x * 5 + 1] << 4) | (TRIT[y * 5 + 1] << 6);
    out[o + 31] = TRIT[x * 5 + 2] | (TRIT[y * 5 + 2] << 2) | (TRIT[x * 5 + 3] << 4) | (TRIT[y * 5 + 3] << 6);
  }
}

/** Write one PQ2_0 GPU block (36 B) at `d`: the f16 scale (2 bytes at `dsrc`), 2 zero bytes, then 128 codes packed 4 per byte, lowest bits first. */
function putPq2Block(out: Uint8Array, d: number, raw: Uint8Array, dsrc: number, w: Uint8Array, wo: number): void {
  out[d] = raw[dsrc]; out[d + 1] = raw[dsrc + 1]; out[d + 2] = 0; out[d + 3] = 0;
  for (let j = 0; j < 32; j++) { const i = wo + 4 * j; out[d + 4 + j] = w[i] | (w[i + 1] << 2) | (w[i + 2] << 4) | (w[i + 3] << 6); }
}

/** True for the types whose file blocks are already word aligned, so the GPU copy is the file bytes (no repack). */
export function storedAsIs(type: number): boolean {
  return type === GGML.F32 || type === GGML.F16 || type === GGML.Q4_K || type === GGML.Q5_K || type === GGML.IQ4_XS || type === GGML.Q4_1 || type === GGML.Q5_1 || type === GGML.Q2_K;
}

/** GPU bytes of `fileBytes` bytes of whole `type` blocks (as-is types round up to a word). */
export function gpuBytesOf(type: number, fileBytes: number): number {
  const q = gpuQuant(type);
  if (storedAsIs(type)) return Math.ceil(fileBytes / 4) * 4;
  if (fileBytes % q.fileBytes) throw Error(`gguf: ${q.name} tensor is ${fileBytes} B, not a multiple of ${q.fileBytes}`);
  return (fileBytes / q.fileBytes) * q.gpuWords * 4;
}

/** Copy blocks into their GPU layout. `raw` holds nBlocks whole blocks of `type` as the file stores them. Allocates the result. */
export function repackForGpu(type: number, raw: Uint8Array): Uint8Array {
  if (storedAsIs(type) && raw.length % 4 === 0) return raw;
  return repackInto(type, raw, new Uint8Array(gpuBytesOf(type, raw.length)));
}

/**
 * repackForGpu into a caller-owned scratch: writes the GPU layout of `raw` (whole blocks) to the start of `out` and returns that view, so a
 * streaming loader reuses one buffer for every chunk of every tensor. A word aligned as-is type returns `raw` itself (no copy). The bytes are
 * the same as repackForGpu's, which is this function with a fresh `out`; every block is independent, so a run of blocks repacks the same
 * whether it is a whole tensor or one chunk of it.
 */
export function repackInto(type: number, raw: Uint8Array, out: Uint8Array): Uint8Array {
  const q = gpuQuant(type), need = gpuBytesOf(type, raw.length);
  if (storedAsIs(type)) {
    if (raw.length % 4 === 0) return raw;
    if (out.length < need) throw Error(`gguf: repack scratch is ${out.length} B, ${q.name} needs ${need}`);
    out.set(raw); out.fill(0, raw.length, need); return out.subarray(0, need);
  }
  if (out.length < need) throw Error(`gguf: repack scratch is ${out.length} B, ${q.name} needs ${need}`);
  const n = raw.length / q.fileBytes, gb = q.gpuWords * 4;
  out = out.subarray(0, need);
  if (type === GGML.PTQ1_0) {
    repackPtq1(raw, n, out);
    return out;
  }
  if (type === GGML.TQ1_0) {
    const w = new Uint8Array(256);
    for (let b = 0; b < n; b++) { const s = b * 54, d = b * 72; tq1Codes(raw, s, w); putPq2Block(out, d, raw, s + 52, w, 0); putPq2Block(out, d + 36, raw, s + 52, w, 128); }
    return out;
  }
  if (type === GGML.TQ2_0) {
    // ggml dequantize_row_tq2_0: weight 128 h + 32 l + k (h 0..1, l 0..3, k 0..31) is bits 2 l of qs[32 h + k]. In PQ2_0 block h that weight is code 32 l + k = bits 2 (k % 4) of byte 8 l + k / 4.
    for (let b = 0; b < n; b++) {
      const s = b * 66, d = b * 72;
      for (let h = 0; h < 2; h++) {
        const o = d + 36 * h;
        out[o] = raw[s + 64]; out[o + 1] = raw[s + 65]; out[o + 2] = 0; out[o + 3] = 0;
        for (let l = 0; l < 4; l++) for (let kk = 0; kk < 8; kk++) {
          const i = s + 32 * h + 4 * kk, sh = 2 * l;
          out[o + 4 + 8 * l + kk] = ((raw[i] >> sh) & 3) | (((raw[i + 1] >> sh) & 3) << 2) | (((raw[i + 2] >> sh) & 3) << 4) | (((raw[i + 3] >> sh) & 3) << 6);
        }
      }
    }
    return out;
  }
  const aligned = (raw.byteOffset & 1) === 0 && (out.byteOffset & 3) === 0;
  if (aligned) {
    const r16 = new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength >> 1);
    const o32 = new Uint32Array(out.buffer, out.byteOffset, need >> 2);
    if (q.fileBytes === 18 && q.gpuWords === 5) {
      // Q4_0, Q1_0, Q2_0, IQ4_NL: 18 B -> 20 B. Process 2 blocks (36 B -> 40 B) via u32 loads when 4-byte aligned.
      let b = 0, si = 0, di = 0;
      if ((raw.byteOffset & 3) === 0 && n >= 2) {
        const r32 = new Uint32Array(raw.buffer, raw.byteOffset, raw.byteLength >> 2);
        const pairs = n >> 1;
        for (let p = 0, s32 = 0; p < pairs; p++, s32 += 9, di += 10) {
          const w0 = r32[s32], w1 = r32[s32 + 1], w2 = r32[s32 + 2], w3 = r32[s32 + 3], w4 = r32[s32 + 4];
          o32[di] = w0 & 0xffff;
          o32[di + 1] = (w0 >>> 16) | (w1 << 16);
          o32[di + 2] = (w1 >>> 16) | (w2 << 16);
          o32[di + 3] = (w2 >>> 16) | (w3 << 16);
          o32[di + 4] = (w3 >>> 16) | (w4 << 16);
          o32[di + 5] = w4 >>> 16;
          o32[di + 6] = r32[s32 + 5];
          o32[di + 7] = r32[s32 + 6];
          o32[di + 8] = r32[s32 + 7];
          o32[di + 9] = r32[s32 + 8];
        }
        b = pairs << 1;
        si = b * 9;
      }
      for (; b < n; b++, si += 9, di += 5) {
        o32[di] = r16[si];
        o32[di + 1] = r16[si + 1] | (r16[si + 2] << 16);
        o32[di + 2] = r16[si + 3] | (r16[si + 4] << 16);
        o32[di + 3] = r16[si + 5] | (r16[si + 6] << 16);
        o32[di + 4] = r16[si + 7] | (r16[si + 8] << 16);
      }
      return out;
    }
    if (q.fileBytes === 22 && q.gpuWords === 6) {
      // Q5_0: 22 B (d @0, qh+qs[20] @2) -> 24 B (d @0, 2 zero pad @2, payload @4)
      for (let b = 0, si = 0, di = 0; b < n; b++, si += 11, di += 6) {
        o32[di] = r16[si];
        o32[di + 1] = r16[si + 1] | (r16[si + 2] << 16);
        o32[di + 2] = r16[si + 3] | (r16[si + 4] << 16);
        o32[di + 3] = r16[si + 5] | (r16[si + 6] << 16);
        o32[di + 4] = r16[si + 7] | (r16[si + 8] << 16);
        o32[di + 5] = r16[si + 9] | (r16[si + 10] << 16);
      }
      return out;
    }
    if (q.fileBytes === 34 && q.gpuWords === 9) {
      // Q8_0, PQ2_0: 34 B (d @0, qs[32] @2) -> 36 B (d @0, 2 zero pad @2, qs[32] @4)
      for (let b = 0, si = 0, di = 0; b < n; b++, si += 17, di += 9) {
        o32[di] = r16[si];
        o32[di + 1] = r16[si + 1] | (r16[si + 2] << 16);
        o32[di + 2] = r16[si + 3] | (r16[si + 4] << 16);
        o32[di + 3] = r16[si + 5] | (r16[si + 6] << 16);
        o32[di + 4] = r16[si + 7] | (r16[si + 8] << 16);
        o32[di + 5] = r16[si + 9] | (r16[si + 10] << 16);
        o32[di + 6] = r16[si + 11] | (r16[si + 12] << 16);
        o32[di + 7] = r16[si + 13] | (r16[si + 14] << 16);
        o32[di + 8] = r16[si + 15] | (r16[si + 16] << 16);
      }
      return out;
    }
    if (type === GGML.Q6_K || type === GGML.Q3_K) {
      // Q6_K (210 -> 212 B) and Q3_K (110 -> 112 B): trailing 2 zero pad bytes
      const u16PerBlk = q.fileBytes >> 1;
      const fullWords = u16PerBlk >> 1;
      const u32PerBlk = q.gpuWords;
      for (let b = 0, si = 0, di = 0; b < n; b++, si += u16PerBlk, di += u32PerBlk) {
        for (let j = 0; j < fullWords; j++) o32[di + j] = r16[si + (j << 1)] | (r16[si + (j << 1) + 1] << 16);
        o32[di + fullWords] = r16[si + (fullWords << 1)];
      }
      return out;
    }
  }
  // Unaligned slice fallback: zero-allocation byte copy
  const fb = q.fileBytes;
  if (type === GGML.Q6_K || type === GGML.Q3_K) {
    for (let b = 0; b < n; b++) {
      const s = b * fb, d = b * gb;
      for (let j = 0; j < fb; j++) out[d + j] = raw[s + j];
      out[d + fb] = 0; out[d + fb + 1] = 0;
    }
  } else {
    for (let b = 0; b < n; b++) {
      const s = b * fb, d = b * gb;
      out[d] = raw[s]; out[d + 1] = raw[s + 1]; out[d + 2] = 0; out[d + 3] = 0;
      for (let j = 2; j < fb; j++) out[d + j + 2] = raw[s + j];
    }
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
    case GGML.PTQ1_0: {
      const w = new Uint8Array(128);
      for (let blk = 0; blk < n / 128; blk++) { const o = blk * 28, d = h16(b, o + 26); ptq1Codes(b, o, w); for (let j = 0; j < 128; j++) y[blk * 128 + j] = (w[j] - 1) * d; }
      return y;
    }
    case GGML.TQ1_0: {
      const w = new Uint8Array(256);
      for (let blk = 0; blk < n / 256; blk++) { const o = blk * 54, d = h16(b, o + 52); tq1Codes(b, o, w); for (let j = 0; j < 256; j++) y[blk * 256 + j] = (w[j] - 1) * d; }
      return y;
    }
    case GGML.TQ2_0: {
      // ggml-quants.c dequantize_row_tq2_0: for j in {0, 32}, l in 0..3, k in 0..31: y = ((qs[j + k] >> 2 l) & 3) - 1) * d
      for (let blk = 0; blk < n / 256; blk++) {
        const o = blk * 66, d = h16(b, o + 64);
        let yo = blk * 256;
        for (let j = 0; j < 64; j += 32) for (let l = 0; l < 4; l++) for (let k = 0; k < 32; k++) y[yo++] = (((b[o + j + k] >> (2 * l)) & 3) - 1) * d;
      }
      return y;
    }
    case GGML.Q4_1: {
      for (let blk = 0; blk < n / 32; blk++) {
        const o = blk * 20, d = h16(b, o), m = h16(b, o + 2);
        for (let j = 0; j < 16; j++) { y[blk * 32 + j] = f(f(d * (b[o + 4 + j] & 15)) + m); y[blk * 32 + j + 16] = f(f(d * (b[o + 4 + j] >> 4)) + m); }
      }
      return y;
    }
    case GGML.Q5_1: {
      for (let blk = 0; blk < n / 32; blk++) {
        const o = blk * 24, d = h16(b, o), m = h16(b, o + 2), qh = (b[o + 4] | (b[o + 5] << 8) | (b[o + 6] << 16) | (b[o + 7] << 24)) >>> 0;
        for (let j = 0; j < 16; j++) {
          const x0 = (b[o + 8 + j] & 15) | (((qh >>> j) << 4) & 16), x1 = (b[o + 8 + j] >> 4) | ((qh >>> (j + 12)) & 16);
          y[blk * 32 + j] = f(f(d * x0) + m); y[blk * 32 + j + 16] = f(f(d * x1) + m);
        }
      }
      return y;
    }
    case GGML.IQ4_NL: {
      for (let blk = 0; blk < n / 32; blk++) {
        const o = blk * 18, d = h16(b, o);
        for (let j = 0; j < 16; j++) { y[blk * 32 + j] = f(d * KVALUES_IQ4NL[b[o + 2 + j] & 15]); y[blk * 32 + j + 16] = f(d * KVALUES_IQ4NL[b[o + 2 + j] >> 4]); }
      }
      return y;
    }
    case GGML.Q2_K: {
      // ggml-quants.c dequantize_row_q2_K: scales[16] (low nibble: scale, high nibble: min), qs[64], d, dmin; per 128 weights 4 shifts x 2 groups of 16.
      for (let blk = 0; blk < n / 256; blk++) {
        const o = blk * 84, d = h16(b, o + 80), dmin = h16(b, o + 82);
        let is = 0, yo = blk * 256, q = o + 16;
        for (let nn = 0; nn < 256; nn += 128) {
          let shift = 0;
          for (let j = 0; j < 4; j++) {
            let sc = b[o + is++];
            let dl = f(d * (sc & 15)), ml = f(dmin * (sc >> 4));
            for (let l = 0; l < 16; l++) y[yo++] = f(f(dl * ((b[q + l] >> shift) & 3)) - ml);
            sc = b[o + is++];
            dl = f(d * (sc & 15)); ml = f(dmin * (sc >> 4));
            for (let l = 0; l < 16; l++) y[yo++] = f(f(dl * ((b[q + l + 16] >> shift) & 3)) - ml);
            shift += 2;
          }
          q += 32;
        }
      }
      return y;
    }
    case GGML.Q3_K: {
      // ggml-quants.c dequantize_row_q3_K: hmask[32], qs[64], scales[12] (6 bit, offset 32), d. A clear hmask bit subtracts 4.
      const sc = new Int8Array(16);
      for (let blk = 0; blk < n / 256; blk++) {
        const o = blk * 110, d = h16(b, o + 108);
        for (let i = 0; i < 16; i++) {
          const lo = i < 8 ? b[o + 96 + i] & 15 : b[o + 96 + i - 8] >> 4, hi = (b[o + 104 + (i & 3)] >> (2 * (i >> 2))) & 3;
          sc[i] = (lo | (hi << 4)) - 32;
        }
        let is = 0, yo = blk * 256, q = o + 32, m = 1;
        for (let nn = 0; nn < 256; nn += 128) {
          let shift = 0;
          for (let j = 0; j < 4; j++) {
            let dl = f(d * sc[is++]);
            for (let l = 0; l < 16; l++) y[yo++] = f(dl * (((b[q + l] >> shift) & 3) - (b[o + l] & m ? 0 : 4)));
            dl = f(d * sc[is++]);
            for (let l = 0; l < 16; l++) y[yo++] = f(dl * (((b[q + l + 16] >> shift) & 3) - (b[o + l + 16] & m ? 0 : 4)));
            shift += 2; m <<= 1;
          }
          q += 32;
        }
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
