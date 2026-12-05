// SPDX-License-Identifier: Apache-2.0
//
// q8_0 KV cache for the decoder family (Qwen3, Llama 3.2, Phi-4-mini, SmolLM3), opt in through
// `kvQuant: 'q8_0'` (default 'f16').
//
// WHY. The decoder's live K and V caches are f16: Qwen3-1.7B (28 layers, 8 KV heads, head_dim 128) spends
// 28 * 2 * 8 * 128 * 2 = 114,688 B per position, 470 MB at 4096 positions, and every decode token
// streams all of it through the attention kernel. q8_0 keeps one signed int8 code per element and one f16
// scale per block of 32 elements (llama.cpp's q8_0 block): 128 B of codes plus 8 B of scales is 136 B
// against 256 B, 1.88x smaller in live KV, in prefix snapshot bytes and in per token attention traffic.
//
// WHY BLOCKS OF 32 AND NOT ONE SCALE PER HEAD ROW. Measured on Qwen3-1.7B's real K rows (scripts/
// bench-decoder-kvq8.mjs --phases kvstats): a K row has one dominant channel (amax / rms about 10 to 11 in the
// early and last layers, so that one channel carries nearly all of the row's energy). One scale over 128 elements
// then leaves the other channels a step of about a third of their own size; the first live parity run with a
// per row scale gave KL(f16 || q8_0) = 0.045 nats a token and a 2.6 logit delta. A scale per 32 elements
// confines the outlier to its own block. The block size is a parameter (`kvQuantGroup`, 16 / 32 / 64 / 128)
// so the trade can be re-measured; 32 is the default.
//
// THE LAYOUT. It follows src/kvQuant.ts (the Gemma 4 q8_0 cache): one array<u32> per buffer, so no kernel gains a
// storage binding, four byte aligned throughout, signed codes unpacked with the same vector shift pair. Scales are
// f16 (as llama.cpp stores them) packed two to a word. The decoder keeps TWO buffers per layer (K and V), each head
// major, so a row here is one HEAD's row, not Gemma's all-heads row:
//
//   groups     NG = head_dim / G                     (G = 32: 4 for head_dim 128, 2 for 64)
//   row words  RW = head_dim / 4 + ceil(NG / 2)
//   word 0 .. head_dim/4 - 1      the codes, four to a word little endian (code 4w + b in bits 8b..8b+7)
//   word head_dim/4 + j           scales of groups 2j (low 16 bits) and 2j + 1 (high 16 bits), f16
//   row of (kvHead h, position p) starts at word (h * maxContext + p) * RW, in layer.k or layer.v
//
// A head_dim 128 row is 34 words (136 B), head_dim 64 is 17 words (68 B). Rows of every position of one head are
// contiguous, so the prefix cache's per head copies (engine.ts) work unchanged on a row width of kvHeads * RW * 4 B.
//
// THE QUANTIZER (store kernel: misc.ts prologueWgsl, kvq8). Per group: amax = max |x| (after QK-norm and RoPE
// for K), scale = f16(amax / 127), code = clamp(round(x / scale), -127, 127) with ties to even (WGSL round), where
// `scale` is the value actually stored (the kernel reads it back out of the packed word, so the codes always match
// the stored scale whatever way the device rounds f16). An all-zero group stores scale 0 and codes 0. A
// non-zero element's round trip error is at most scale / 2 (plus the clamp when the scale rounded down, under
// 0.1% of the block's peak). The attention kernels dequantize on read (code * scale in f32); nothing here needs
// packed_4x8_integer_dot_product.

export type DecoderKvQuant = 'f16' | 'q8_0';

/** Validate `kvQuant`: undefined is 'f16'; anything but 'f16' or 'q8_0' throws. */
export function resolveKvQuant(v: unknown): DecoderKvQuant {
  if (v === undefined || v === 'f16') return 'f16';
  if (v === 'q8_0') return 'q8_0';
  throw new Error(`decoder: kvQuant must be 'f16' or 'q8_0', got ${JSON.stringify(v)}`);
}

/** Elements sharing one f16 scale; the default `kvQuantGroup` (llama.cpp's q8_0 block). */
export const KV_Q8_GROUP = 32;
export type DecoderKvQuantGroup = 16 | 32 | 64 | 128;

/** Validate `kvQuantGroup` against a head_dim: undefined is 32; it must be 16, 32, 64 or 128 and divide head_dim. */
export function resolveKvQuantGroup(g: unknown, headDim: number): DecoderKvQuantGroup {
  const v = g === undefined ? KV_Q8_GROUP : g;
  if (v !== 16 && v !== 32 && v !== 64 && v !== 128) throw new Error(`decoder: kvQuantGroup must be 16, 32, 64 or 128, got ${JSON.stringify(g)}`);
  if (headDim % v !== 0) throw new Error(`decoder: kvQuantGroup ${v} does not divide head_dim ${headDim}`);
  return v;
}

/**
 * Shape check of `kvQuantF16Layers` that needs no model: undefined is none; anything else must be an array of
 * non-negative integers. Returns it sorted and de-duplicated. `resolveKvQuantF16Layers` adds the layer count.
 */
export function normalizeKvQuantF16Layers(v: unknown): number[] {
  if (v === undefined || v === null) return [];
  if (!Array.isArray(v)) throw new Error(`decoder: kvQuantF16Layers must be an array of layer indices, got ${JSON.stringify(v)}`);
  for (const x of v) {
    if (!Number.isInteger(x) || x < 0) throw new Error(`decoder: kvQuantF16Layers entries must be non-negative integers, got ${JSON.stringify(x)}`);
  }
  return Array.from(new Set<number>(v as number[])).sort((a, b) => a - b);
}

/**
 * Validate `kvQuantF16Layers` for a model of `layers` layers: the layers that keep a lossless f16 KV cache while
 * every other layer uses q8_0 (mixed precision for models whose outlier channels sit in a few layers, see
 * kvQuant.ts). Empty (the default) is the uniform cache. Needs `kvQuant: 'q8_0'` and every index below `layers`.
 */
export function resolveKvQuantF16Layers(v: unknown, layers: number, kvQuant: DecoderKvQuant): number[] {
  const list = normalizeKvQuantF16Layers(v);
  if (list.length === 0) return list;
  if (kvQuant !== 'q8_0') throw new Error(`decoder: kvQuantF16Layers needs kvQuant 'q8_0' (got '${kvQuant}'): with an f16 cache every layer is already f16`);
  for (const l of list) if (l >= layers) throw new Error(`decoder: kvQuantF16Layers entry ${l} is outside this model's ${layers} layers`);
  return list;
}

/** Elements per q8_0 scale for each layer, 0 where the layer keeps the f16 cache. */
export function decoderLayerKvGroups(layers: number, kvQuant: DecoderKvQuant, group: number, f16Layers: readonly number[] = []): number[] {
  const skip = new Set(f16Layers);
  return Array.from({ length: layers }, (_, l) => (kvQuant === 'q8_0' && !skip.has(l) ? group : 0));
}

function checkRow(headDim: number, group: number): void {
  if (!Number.isInteger(headDim) || headDim <= 0 || headDim % 4 !== 0) {
    throw new Error(`decoder q8_0 KV: head_dim must be a positive multiple of 4, got ${headDim}`);
  }
  if (!Number.isInteger(group) || group < 4 || group % 4 !== 0 || headDim % group !== 0) {
    throw new Error(`decoder q8_0 KV: group ${group} must be a multiple of 4 that divides head_dim ${headDim}`);
  }
}

/** Scale words of one head row: the f16 scales of its head_dim / group groups, two to a word. */
export function kvQ8ScaleWords(headDim: number, group = KV_Q8_GROUP): number {
  checkRow(headDim, group);
  return Math.ceil(headDim / group / 2);
}

/** u32 words of one head row in the q8_0 layout: head_dim / 4 code words, then the scale words. */
export function kvQ8RowWords(headDim: number, group = KV_Q8_GROUP): number {
  return headDim / 4 + kvQ8ScaleWords(headDim, group);
}

/** Bytes of one head row: f16 is head_dim * 2, q8_0 is kvQ8RowWords * 4 (136 for head_dim 128 at group 32). */
export function decoderKvHeadRowBytes(headDim: number, kvQuant: DecoderKvQuant = 'f16', group = KV_Q8_GROUP): number {
  return kvQuant === 'q8_0' ? kvQ8RowWords(headDim, group) * 4 : headDim * 2;
}

// ---------------------------------------------------------------------------------- CPU oracles

/** Round half to even, which is what WGSL round() does. */
function roundHalfEven(x: number): number {
  const r = Math.round(x);
  if (Math.abs(x % 1) === 0.5) return 2 * Math.round(x / 2);
  return r;
}

/** f32 -> f16 bits, round to nearest even (the oracle's rounding; the shader's pack2x16float is the device's). */
export function f32ToF16Bits(x: number): number {
  const f = new Float32Array(1), u = new Uint32Array(f.buffer);
  f[0] = x;
  const b = u[0]!, sign = (b >>> 16) & 0x8000, e = (b >>> 23) & 0xff, m = b & 0x7fffff;
  if (e === 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
  let exp = e - 127 + 15;
  if (exp >= 31) return sign | 0x7c00;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const mant = m | 0x800000, shift = 14 - exp;
    let h = mant >>> shift;
    const rem = mant & ((1 << shift) - 1), half = 1 << (shift - 1);
    if (rem > half || (rem === half && (h & 1))) h++;
    return sign | h;
  }
  let h = (exp << 10) | (m >>> 13);
  const rem = m & 0x1fff;
  if (rem > 0x1000 || (rem === 0x1000 && (h & 1))) h++;
  return sign | h;
}

/** f16 bits -> number. */
export function f16BitsToF32(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

/**
 * Quantize one head row to its packed words, with the arithmetic of the store kernel: per group of `group`
 * elements, scale = f16(amax / 127) and code = clamp(round(x / scale), -127, 127) against that stored scale.
 * Codes land in words 0..head_dim/4 - 1, the f16 scales (two a word, low half first) after them.
 */
export function quantizeKvRow(src: ArrayLike<number>, group = KV_Q8_GROUP): Uint32Array {
  const n = src.length;
  const out = new Uint32Array(kvQ8RowWords(n, group));
  const ng = n / group, sw = n / 4;
  const scaleBits: number[] = [];
  for (let g = 0; g < ng; g++) {
    let amax = 0;
    for (let i = 0; i < group; i++) { const a = Math.abs(Math.fround(src[g * group + i]!)); if (a > amax) amax = a; }
    const bits = f32ToF16Bits(Math.fround(amax / 127)), scale = f16BitsToF32(bits);
    scaleBits.push(bits);
    const inv = scale > 0 ? Math.fround(1 / scale) : 0;
    for (let i = 0; i < group; i++) {
      const e = g * group + i;
      const x = Math.fround(src[e]!);
      const code = Math.max(-127, Math.min(127, roundHalfEven(Math.fround(x * inv))));
      out[e >> 2]! |= (code & 0xff) << (8 * (e & 3));
    }
  }
  for (let g = 0; g < ng; g++) out[sw + (g >> 1)]! |= scaleBits[g]! << (16 * (g & 1));
  for (let i = 0; i < out.length; i++) out[i] = out[i]! >>> 0;
  return out;
}

/** The inverse of quantizeKvRow: code * scale per element, rounded to f32. */
export function dequantizeKvRow(words: ArrayLike<number>, headDim: number, group = KV_Q8_GROUP): Float32Array {
  const rw = kvQ8RowWords(headDim, group);
  if (words.length < rw) throw new Error(`dequantizeKvRow: ${words.length} words is short of ${rw}`);
  const out = new Float32Array(headDim), sw = headDim / 4;
  for (let e = 0; e < headDim; e++) {
    const g = Math.floor(e / group);
    const scale = f16BitsToF32((words[sw + (g >> 1)]! >>> (16 * (g & 1))) & 0xffff);
    out[e] = Math.fround((((words[e >> 2]! >>> (8 * (e & 3))) & 0xff) << 24 >> 24) * scale);
  }
  return out;
}

// -------------------------------------------------------------------------------------- WGSL

/** Module scope functions the q8_0 kernels share: four (or two) signed codes of a word as f32, and a group's f16 scale. */
export const KV_Q8_DEQUANT_WGSL = /* wgsl */ `
fn q8x4(w: u32) -> vec4<f32> {
  return vec4<f32>((vec4<i32>(bitcast<i32>(w)) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u));
}
fn q8x2(w: u32) -> vec2<f32> {
  return vec2<f32>((vec2<i32>(bitcast<i32>(w)) << vec2<u32>(24u, 16u)) >> vec2<u32>(24u));
}
fn q8Sc(w: u32, grp: u32) -> f32 {
  let p = unpack2x16float(w);
  return select(p.x, p.y, (grp & 1u) == 1u);
}
`;

/** WGSL expression: the f32 scale of the group that holds element `elem` (u32 expr) of the row starting at word `rowWord`. */
function q8ScaleAt(buf: string, rowWord: string, D: number, group: number, elem: string): string {
  const grp = `((${elem}) / ${group}u)`;
  return `q8Sc(${buf}[${rowWord} + ${D / 4}u + (${grp} >> 1u)], ${grp})`;
}

/**
 * WGSL expression: the dequantized f32 elements lane `lane` of a 32-lane group owns (head_dim / 32 of
 * them: vec4 for 128, vec2 for 64) of the row at position expression `pos` (a u32 expression counting
 * rows of one head from the start of the buffer, i.e. kvHead * maxCtx + position) of buffer `buf`.
 */
export function q8LaneRead(buf: string, pos: string, D: number, group = KV_Q8_GROUP, lane = 'lane'): string {
  const rw = kvQ8RowWords(D, group), row = `(${pos}) * ${rw}u`;
  if (D === 128) return `(q8x4(${buf}[${row} + ${lane}]) * ${q8ScaleAt(buf, row, D, group, `${lane} * 4u`)})`;
  if (D === 64) return `(q8x2(${buf}[${row} + (${lane} >> 1u)] >> ((${lane} & 1u) * 16u)) * ${q8ScaleAt(buf, row, D, group, `${lane} * 2u`)})`;
  throw new Error(`decoder q8_0 KV attention: head_dim 64 or 128, got ${D}`);
}

/** WGSL expression: the 4 dequantized f32 elements of code word `word4` (0 .. head_dim/4 - 1) of the row at `pos`. */
export function q8Vec4Read(buf: string, pos: string, D: number, word4: string, group = KV_Q8_GROUP): string {
  const rw = kvQ8RowWords(D, group), row = `(${pos}) * ${rw}u`;
  return `(q8x4(${buf}[${row} + ${word4}]) * ${q8ScaleAt(buf, row, D, group, `(${word4}) * 4u`)})`;
}

/**
 * The prologue's tail for a K or V head: per group max, f16 scale, codes, packed store. Runs in a workgroup of D
 * threads, thread d holding element d (`v`) of the head row; every thread reaches every barrier. The group max is a
 * tree over `qabs` in workgroup memory (the same text for every reduce policy: the groups are G consecutive
 * threads, whatever the subgroup size), then threads below head_dim / 4 write a code word each and the next
 * ceil(NG / 2) threads write a scale word each. Needs workgroup arrays `qabs: array<f32, D>` and `qcode: array<u32, D>`.
 * `dst` is the K or V buffer name, `rowWord` a WGSL u32 expression for the row's first word.
 */
export function q8StoreTail(D: number, group: number, dst: (isK: boolean) => string, rowWord: string): string {
  const d4 = D / 4, ng = D / group, sw = Math.ceil(ng / 2);
  const scaleOf = (e: string) => `unpack2x16float(pack2x16float(vec2<f32>(qabs[${e}] / 127.0, 0.0))).x`;
  return `  qabs[d] = abs(v);
  workgroupBarrier();
  for (var s = ${group / 2}u; s > 0u; s = s >> 1u) {
    if ((d & ${group - 1}u) < s) { qabs[d] = max(qabs[d], qabs[d + s]); }
    workgroupBarrier();
  }
  // The group's scale as stored (f16), so the codes agree with what the attention kernels read back.
  let q8Scale = ${scaleOf(`d & ${~(group - 1) >>> 0}u`)};
  let q8Inv = select(0.0, 1.0 / q8Scale, q8Scale > 0.0);
  qcode[d] = bitcast<u32>(i32(clamp(round(v * q8Inv), -127.0, 127.0))) & 255u;
  workgroupBarrier();
  if (head >= params.nq) {
    let rw = ${rowWord};
    if (d < ${d4}u) {
      let word = qcode[4u * d] | (qcode[4u * d + 1u] << 8u) | (qcode[4u * d + 2u] << 16u) | (qcode[4u * d + 3u] << 24u);
      if (isK) { ${dst(true)}[rw + d] = word; } else { ${dst(false)}[rw + d] = word; }
    }
    if (d >= ${d4}u && d < ${d4 + sw}u) {
      let j = d - ${d4}u;
      let sword = pack2x16float(vec2<f32>(qabs[(2u * j) * ${group}u] / 127.0, ${ng % 2 === 0 ? `qabs[(2u * j + 1u) * ${group}u] / 127.0` : `select(0.0, qabs[min((2u * j + 1u) * ${group}u, ${D - 1}u)] / 127.0, 2u * j + 1u < ${ng}u)`}));
      if (isK) { ${dst(true)}[rw + d] = sword; } else { ${dst(false)}[rw + d] = sword; }
    }
  }`;
}
