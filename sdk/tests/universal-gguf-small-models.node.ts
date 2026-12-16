// SPDX-License-Identifier: Apache-2.0
// Offline verification of the universal small-model path:
//   1. dense kernels on all three tiers (zero subgroup* on portable-wg-f16, zero f16 and zero subgroup* on portable-wg-f32, packed u32 KV,
//      <= 16,384 B workgroup memory) and the per-chunk submit split of dense prefill on the portable tiers;
//   2. the direct GGUF v3 loader: synthetic file round trip (Q4_K, Q6_K, Q8_0, F16, F32), tokenizer, ModelConfig for Llama 3.2 / SmolLM2 /
//      Qwen3 / SmolLM3 / Phi-4-mini, RoPE row un-permutation;
//   3. the GGML WGSL kernels: forbidden-extension checks per tier and an index-math mirror of the kernels against the ggml-order dequantizer.
import { attnDecodeWgsl, ATTN_MERGE_WGSL } from '../../src/decoder/kernels/attention';
import { prologueWgsl } from '../../src/decoder/kernels/misc';
import { attnPrefillWgsl, attnPrefillStorageBytes } from '../../src/decoder/kernels/attnPrefill';
import { wordWgsl } from '../../src/decoder/kernels/gemvMulti';
import { word8Wgsl } from '../../src/decoder/kernels/gemv8';
import { gemmWgsl, CAST_F16_WGSL } from '../../src/decoder/kernels/gemm';
import { blkWgsl } from '../../src/decoder/kernels/gemmBlk';
import { Qwen3Engine } from '../../src/decoder/engine';
import {
  parseGguf, bytesSource, blobSource, toByteSource, GGML, GGML_TYPES, rowBytes, type GgufFile, type GgufTensorInfo,
  dequantTensor, repackForGpu, GPU_QUANTS, ggufF16ToF32, ggufF32ToF16, gpuQuant,
  ggufToConfig, ggufTokenizer, loadGgufModel, unpermuteRopeRows, preTokenizerFor,
  ggmlGemvWgsl, ggmlEmbedWgsl, randomBlocks, loadGguf,
} from '../../src/decoder';
import { ggmlGemvGrid, ggmlGemvParams, type GgmlMode } from '../../src/decoder/gguf/wgsl';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
const strip = (w: string) => w.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
const hasSubgroup = (w: string) => { const s = strip(w); return /\benable\s+subgroups\b/.test(s) || /\bsubgroup[A-Z]\w*/.test(s) || /\bsubgroup_/.test(s); };
const hasF16 = (w: string) => { const s = strip(w); return /\benable\s+f16\b/.test(s) || /\bf16\b/.test(s) || /\d+\.\d+h\b/.test(s); };

/** Declared `var<workgroup>` bytes of a WGSL text. */
function workgroupBytes(wgsl: string): number {
  const size: Record<string, number> = { f32: 4, u32: 4, i32: 4, f16: 2, 'vec2<f32>': 8, 'vec2<u32>': 8, 'vec4<f32>': 16, 'vec4<u32>': 16, 'vec4<f16>': 8, 'vec2<f16>': 4, 'mat4x4<f32>': 64 };
  let total = 0;
  for (const m of strip(wgsl).matchAll(/var<workgroup>\s+\w+\s*:\s*array<\s*([^,>]+(?:<[^>]*>)?)\s*,\s*(\d+)\s*>/g)) {
    const t = m[1].trim();
    if (!(t in size)) throw new Error('unknown workgroup element type ' + t);
    total += size[t] * Number(m[2]);
  }
  return total;
}

// ------------------------------------------------------------------------------------------------ a tiny GGUF v3 writer
type KV = [string, number | boolean | string | (string | number)[], ('u32' | 'f32' | 'str' | 'bool' | 'arrStr' | 'arrI32' | 'arrF32' | 'u64')?][];
function writeGguf(kvs: KV, tensors: { name: string; ne: number[]; type: number; data: Uint8Array }[], alignment = 32): Uint8Array {
  const parts: number[] = [];
  const u32 = (v: number) => { parts.push(v & 255, (v >>> 8) & 255, (v >>> 16) & 255, (v >>> 24) & 255); };
  const u64 = (v: number) => { u32(v >>> 0); u32(Math.floor(v / 4294967296)); };
  const f32 = (v: number) => { const b = new Uint8Array(new Float32Array([v]).buffer); parts.push(...b); };
  const str = (s: string) => { const b = new TextEncoder().encode(s); u64(b.length); parts.push(...b); };
  parts.push(0x47, 0x47, 0x55, 0x46); u32(3); u64(tensors.length); u64(kvs.length);
  for (const [k, v, t] of kvs) {
    str(k);
    if (t === 'arrStr') { u32(9); u32(8); u64((v as string[]).length); for (const s of v as string[]) str(s); }
    else if (t === 'arrI32') { u32(9); u32(5); u64((v as number[]).length); for (const n of v as number[]) u32(n); }
    else if (t === 'arrF32') { u32(9); u32(6); u64((v as number[]).length); for (const n of v as number[]) f32(n); }
    else if (typeof v === 'string') { u32(8); str(v); }
    else if (typeof v === 'boolean') { u32(7); parts.push(v ? 1 : 0); }
    else if (t === 'f32') { u32(6); f32(v as number); }
    else if (t === 'u64') { u32(10); u64(v as number); }
    else { u32(4); u32(v as number); }
  }
  let off = 0; const offs: number[] = [];
  for (const t of tensors) { offs.push(off); off += Math.ceil(t.data.length / alignment) * alignment; }
  tensors.forEach((t, i) => { str(t.name); u32(t.ne.length); t.ne.forEach(u64); u32(t.type); u64(offs[i]); });
  while (parts.length % alignment) parts.push(0);
  const head = new Uint8Array(parts);
  const out = new Uint8Array(head.length + off); out.set(head, 0);
  tensors.forEach((t, i) => out.set(t.data, head.length + offs[i]));
  return out;
}

const f32Bytes = (a: number[] | Float32Array) => new Uint8Array(Float32Array.from(a).buffer);

/** Independent HF -> GGUF RoPE permutation (convert_hf_to_gguf.py permute) on rows of bytes. */
function permuteRows(raw: Uint8Array, rb: number, rows: number, nHeads: number): Uint8Array {
  const out = new Uint8Array(raw.length), hd = rows / nHeads;
  // weights.reshape(n_head, 2, hd/2, K).swapaxes(1, 2): [head][h][t] -> [head][t][h]
  for (let h = 0; h < nHeads; h++) for (let a = 0; a < 2; a++) for (let t = 0; t < hd / 2; t++) {
    const src = h * hd + a * (hd / 2) + t, dst = h * hd + t * 2 + a;
    out.set(raw.subarray(src * rb, (src + 1) * rb), dst * rb);
  }
  return out;
}

// A tiny byte-level BPE vocabulary.
function bytesToUnicode(): string[] {
  const bs: number[] = []; for (let b = 33; b <= 126; b++) bs.push(b); for (let b = 161; b <= 172; b++) bs.push(b); for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice(); let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const out = new Array<string>(256); bs.forEach((b, i) => { out[b] = String.fromCodePoint(cs[i]); }); return out;
}
function tinyVocab(): { tokens: string[]; types: number[]; merges: string[] } {
  const u = bytesToUnicode();
  const tokens = [...u]; const merges: string[] = [];
  const add = (a: string, b: string) => { merges.push(`${a} ${b}`); tokens.push(a + b); };
  add(u[104], u[101]); add(u[108], u[108]); add(u[104] + u[101], u[108] + u[108]); // h e, l l, he ll
  add(u[104] + u[101] + u[108] + u[108], u[111]);                                     // hell o
  const types = tokens.map(() => 1);
  for (const sp of ['<|im_start|>', '<|im_end|>', '<|endoftext|>']) { tokens.push(sp); types.push(3); }
  return { tokens, types, merges };
}

/** Header-only GgufFile for config tests (no tensor bytes needed). */
function fakeFile(kv: KV, tensors: [string, number[], number][]): GgufFile {
  const m = new Map<string, any>();
  for (const [k, v] of kv) m.set(k, v);
  const t = new Map<string, GgufTensorInfo>();
  for (const [name, ne, type] of tensors) t.set(name, { name, ne, type, absOffset: 0, byteLength: 0 });
  return { version: 3, label: 'fake', kv: m, tensors: t, alignment: 32, dataStart: 0, headerBytesFetched: 0 };
}

// ------------------------------------------------------------------------------------------------ a mirror of the WGSL index math
/** The kernels' arithmetic on the GPU layout (u32 words, same indices and shifts as gguf/wgsl.ts typeFns), for one 32-weight unit. */
function mirrorUnit(type: number, words: Uint32Array, ub: number, j: number): Float32Array {
  const out = new Float32Array(32), f = Math.fround;
  const sb = (i: number) => (words[ub + 1 + (i >> 2)] >>> ((i & 3) * 8)) & 255;
  const h2 = (w: number) => ggufF16ToF32(w & 65535);
  const h2hi = (w: number) => ggufF16ToF32(w >>> 16);
  const si8 = (x: number) => (x << 24) >> 24;
  for (let w = 0; w < 8; w++) {
    let a = 1, a2 = 1, b = 0; const q = [0, 0, 0, 0];
    for (let k = 0; k < 4; k++) {
      const sh = 8 * k;
      switch (type) {
        case GGML.Q4_0: { const wd = words[ub + 1 + (w & 3)]; q[k] = ((((wd >>> ((w >> 2) * 4)) >>> sh) & 15)) - 8; break; }
        case GGML.Q8_0: q[k] = si8((words[ub + 1 + w] >>> sh) & 255); break;
        case GGML.Q4_K: q[k] = ((words[ub + 4 + 8 * (j >> 1) + w] >>> ((j & 1) * 4)) >>> sh) & 15; break;
        case GGML.Q5_K: q[k] = (((words[ub + 12 + 8 * (j >> 1) + w] >>> ((j & 1) * 4)) >>> sh) & 15) + 16 * (((words[ub + 4 + w] >>> j) >>> sh) & 1); break;
        case GGML.Q6_K: {
          const h = j >> 2, c = j & 3;
          q[k] = ((((words[ub + 16 * h + 8 * (c & 1) + w] >>> ((c >> 1) * 4)) >>> sh) & 15) | ((((words[ub + 32 + 8 * h + w] >>> (2 * c)) >>> sh) & 3) << 4)) - 32; break;
        }
        case GGML.F16: { const wd = words[ub + 2 * w + (k >> 1)]; q[k] = k & 1 ? h2hi(wd) : h2(wd); break; }
        case GGML.F32: { q[k] = new Float32Array(new Uint32Array([words[ub + 4 * w + k]]).buffer)[0]; break; }
      }
    }
    if (type === GGML.Q4_0 || type === GGML.Q8_0) { a = a2 = h2(words[ub]); }
    else if (type === GGML.Q4_K || type === GGML.Q5_K) {
      const d = h2(words[ub]), dmin = h2hi(words[ub]);
      let sc: number, mn: number;
      if (j < 4) { sc = sb(j) & 63; mn = sb(j + 4) & 63; } else { sc = (sb(j + 4) & 15) | ((sb(j - 4) >> 6) << 4); mn = (sb(j + 4) >> 4) | ((sb(j) >> 6) << 4); }
      a = a2 = f(d * sc); b = f(dmin * mn);
    } else if (type === GGML.Q6_K) {
      const d = h2(words[ub + 52]);
      const s = (i: number) => si8((words[ub + 48 + (i >> 2)] >>> ((i & 3) * 8)) & 255);
      a = f(d * s(2 * j)); a2 = f(d * s(2 * j + 1));
    }
    for (let k = 0; k < 4; k++) out[4 * w + k] = f(f((w >= 4 ? a2 : a) * q[k]) - b);
  }
  return out;
}

export async function main(): Promise<number> {
  // ---------------------------------------------------------------------------------------- 1. dense kernels across the tiers
  await check('dense attention + prologue + prefill: portable-wg-f16 has zero subgroup tokens, portable-wg-f32 zero f16 and zero subgroup tokens', () => {
    let n = 0;
    for (const D of [64, 128]) for (const G of [1, 2, 3, 4, 8]) {
      const f16Set: [string, string][] = [
        ['decode-wg-f16', attnDecodeWgsl(D, G, 4, 'workgroup', 0, true)], ['prologue-wg-f16', prologueWgsl(D, true, D, true, 'workgroup', 0, true)],
        ['prologue-nope-wg-f16', prologueWgsl(D, false, D / 2, false, 'workgroup', 0, true)], ['merge-f16', ATTN_MERGE_WGSL(true, D, 1)], ['merge-f16-u8', ATTN_MERGE_WGSL(true, D, 8)],
      ];
      const f32Set: [string, string][] = [
        ['decode-wg-f32', attnDecodeWgsl(D, G, 4, 'workgroup', 0, false)], ['prologue-wg-f32', prologueWgsl(D, true, D, true, 'workgroup', 0, false)],
        ['prologue-nope-wg-f32', prologueWgsl(D, false, D / 2, false, 'workgroup', 0, false)], ['merge-f32', ATTN_MERGE_WGSL(false, D, 1)], ['merge-f32-u8', ATTN_MERGE_WGSL(false, D, 8)],
      ];
      for (const bq of [1, 2, 4, 8]) if ((bq * G) % 4 === 0) {
        f16Set.push([`prefill-wg-f16-bq${bq}`, attnPrefillWgsl(D, G, bq, 32, true, true, 'workgroup', 0, true)]);
        f32Set.push([`prefill-wg-f32-bq${bq}`, attnPrefillWgsl(D, G, bq, 32, true, true, 'workgroup', 0, false)]);
      }
      for (const [name, w] of f16Set) { assert(!hasSubgroup(w), `${name} D${D} G${G} has a subgroup token`); n++; }
      for (const [name, w] of f32Set) { assert(!hasSubgroup(w), `${name} D${D} G${G} has a subgroup token`); assert(!hasF16(w), `${name} D${D} G${G} has an f16 token`); n++; }
    }
    assert(n > 100, 'expected a broad sweep, ran ' + n);
  });

  await check('dense f32 tier keeps the KV cache as packed u32 pairs (pack2x16float / unpack2x16float), same bytes as f16', () => {
    for (const D of [64, 128]) {
      const dec = attnDecodeWgsl(D, 2, 4, 'workgroup', 0, false), pro = prologueWgsl(D, true, D, true, 'workgroup', 0, false), pre = attnPrefillWgsl(D, 2, 8, 32, true, true, 'workgroup', 0, false);
      assert(/array<u32>/.test(dec) && /unpack2x16float/.test(dec), `decode D${D} must read packed u32 K and V`);
      assert(/array<u32>/.test(pro) && /pack2x16float/.test(pro), `prologue D${D} must store packed u32 K and V`);
      assert(/array<vec2<u32>>/.test(pre) && /unpack2x16float/.test(pre), `prefill D${D} must read packed vec2<u32> K and V`);
    }
  });

  await check('dense f16 kernels are unchanged text: the fast-sg32-f16 and f16 q8 builds still carry their enables', () => {
    assert(/enable f16;/.test(attnDecodeWgsl(128, 4, 4, 'subgroup')) && /enable subgroups;/.test(attnDecodeWgsl(128, 4, 4, 'subgroup')), 'fast decode kernel lost its enables');
    assert(/enable subgroups;/.test(prologueWgsl(128, true, 128, true, 'subgroup')), 'fast prologue lost subgroups');
    let threw = false; try { attnDecodeWgsl(128, 4, 4, 'subgroup', 0, false); } catch { threw = true; }
    assert(threw, 'the subgroup build must refuse the f32 tier');
    threw = false; try { attnDecodeWgsl(128, 4, 4, 'workgroup', 32, false); } catch { threw = true; }
    assert(threw, 'q8_0 KV must be refused on the f32 tier');
  });

  await check('gemv / gemm kernels the dense path runs are f32-clean on portable-wg-f32 and subgroup-free on portable-wg-f16', () => {
    for (const mode of ['store', 'add', 'swiglu'] as const) for (const C of [1, 4, 8]) {
      const w16 = wordWgsl({ rowsPerWg: 4, unroll: 4, C, mode, out16: mode === 'swiglu' }, 'workgroup', true);
      assert(!hasSubgroup(w16), `word ${mode} C${C} f16 has subgroup`);
      const w32 = wordWgsl({ rowsPerWg: 4, unroll: 4, C, mode }, 'workgroup', false);
      assert(!hasSubgroup(w32) && !hasF16(w32), `word ${mode} C${C} f32 has f16 or subgroup`);
    }
    const w8 = word8Wgsl({ rowsPerWg: 4, unroll: 4, C: 1, mode: 'add' }, 'workgroup', false);
    assert(!hasSubgroup(w8) && !hasF16(w8), 'word8 f32 dirty');
    for (const mode of ['store', 'add', 'swiglu'] as const) {
      const blk = blkWgsl({ RQ: 1, TQ: 1, NX: 8, NY: 8, U: 4, mode, out16: false }, false);
      assert(!hasSubgroup(blk) && !hasF16(blk), `blk ${mode} f32 dirty`);
      assert(workgroupBytes(blk) <= 16384, `blk ${mode} f32 needs ${workgroupBytes(blk)} B`);
    }
    for (const norm of [false, true]) { const c = CAST_F16_WGSL(norm, false); assert(!hasF16(c) && !hasSubgroup(c), 'cast f32 dirty'); }
    for (const mode of ['store', 'add', 'swiglu'] as const) { const g = gemmWgsl({ BM: 32, BN: 32, BK: 32, TM: 4, TN: 4, mode, norm: true, blk: { RQ: 1, TQ: 1, NX: 8, NY: 8, U: 4 } }, false); assert(!hasF16(g) && !hasSubgroup(g), `gemm ${mode} f32 dirty`); }
  });

  await check('workgroup memory of the dense kernels fits the 16,384 B WebGPU floor on both portable tiers', () => {
    for (const D of [64, 128]) for (const G of [1, 2, 3, 4, 6, 8]) {
      let bq = 0;
      for (let b = 8; b >= 1; b--) { if ((b * G) % 4) continue; if (attnPrefillStorageBytes(D, G, b, 32, 'workgroup') <= 16384) { bq = b; break; } }
      assert(bq >= 1, `no prefill BQ fits 16,384 B for D${D} G${G}`);
      for (const f16 of [true, false]) {
        const w = attnPrefillWgsl(D, G, bq, 32, true, true, 'workgroup', 0, f16);
        assert(workgroupBytes(w) === attnPrefillStorageBytes(D, G, bq, 32, 'workgroup'), `prefill D${D} G${G} f16=${f16}: declared ${workgroupBytes(w)} B vs model ${attnPrefillStorageBytes(D, G, bq, 32, 'workgroup')} B`);
        assert(workgroupBytes(w) <= 16384, `prefill D${D} G${G} f16=${f16} uses ${workgroupBytes(w)} B`);
      }
      for (const f16 of [true, false]) {
        assert(workgroupBytes(attnDecodeWgsl(D, G, 4, 'workgroup', 0, f16)) <= 16384, 'decode wg memory');
        assert(workgroupBytes(prologueWgsl(D, true, D, true, 'workgroup', 0, f16)) <= 16384, 'prologue wg memory');
      }
    }
  });

  await check('dense prefill is cut into <= portablePrefillSubmitChunk token submits on portable tiers, one encoder on fast-sg32-f16', () => {
    (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
    const run = (reduce: 'subgroup' | 'workgroup', f16: boolean, n: number, o: { prefillChunk?: number; portablePrefillSubmitChunk?: number }) => {
      let submits = 0, encoders = 0; const chunks: number[] = [];
      const mkEnc = () => { encoders++; return { copyBufferToBuffer() {}, finish: () => ({}) }; };
      const dev = { createBuffer: () => ({ getMappedRange: () => new ArrayBuffer(4096), unmap() {} }), createCommandEncoder: mkEnc, queue: { submit: () => { submits++; } } };
      const e: any = Object.create(Qwen3Engine.prototype);
      Object.assign(e, { device: dev, reduce, hasF16: f16, opts: o, cfg: { hybrid: undefined }, bufs: { ids: {} }, ggml: new Map(), pos: 0, uniUsed: 7 });
      e.encodeGemmColumns = (_enc: unknown, T: number) => { chunks.push(T); };
      e.encodeGemvColumns = (_enc: unknown, T: number) => { chunks.push(T); };
      const ids = Array.from({ length: n }, (_, i) => i);
      e.encodePrefill(mkEnc(), ids);
      return { submits, chunks, encoders };
    };
    const fast = run('subgroup', true, 200, { prefillChunk: 512 });
    assert(fast.submits === 0 && fast.chunks.length === 1 && fast.chunks[0] === 200, `fast tier must stay one pass in one encoder: ${JSON.stringify(fast)}`);
    const pf16 = run('workgroup', true, 200, { prefillChunk: 512 });
    assert(pf16.submits === 3 && pf16.chunks.join() === '64,64,64,8', `portable-wg-f16 GEMM prefill: ${JSON.stringify(pf16)}`);
    const pf32 = run('workgroup', false, 200, { prefillChunk: 512 });
    assert(pf32.submits === 3 && pf32.chunks.join() === '64,64,64,8', `portable-wg-f32 GEMM prefill: ${JSON.stringify(pf32)}`);
    const gv = run('workgroup', false, 200, {});
    assert(gv.submits === 3 && gv.chunks.length === 25, `portable GEMV prefill: a submit per 64 tokens: ${JSON.stringify(gv)}`);
    const small = run('workgroup', true, 200, { prefillChunk: 512, portablePrefillSubmitChunk: 16 });
    assert(small.submits === 12 && small.chunks[0] === 16, `custom chunk 16: ${JSON.stringify(small)}`);
    const clamp = run('workgroup', true, 40, { prefillChunk: 512, portablePrefillSubmitChunk: 1 });
    assert(clamp.chunks[0] === 8 && clamp.submits === 4, `chunk below 8 clamps to 8: ${JSON.stringify(clamp)}`);
    const short = run('workgroup', false, 8, {});
    assert(short.submits === 0, `a short prompt never splits: ${JSON.stringify(short)}`);
  });

  // ---------------------------------------------------------------------------------------- 2. GGUF round trip
  const hidden = 256, inter = 512, heads = 4, kvh = 2, hd = 64, layers = 2;
  const vocab = tinyVocab();
  const V = vocab.tokens.length;
  const Vpad = 32;
  const rnd = (seed: number, n: number) => randomBlocks(GGML.Q4_K, n, seed);
  const q4k = (rows: number, K: number, seed: number) => randomBlocks(GGML.Q4_K, rows * K, seed);
  const q6k = (rows: number, K: number, seed: number) => randomBlocks(GGML.Q6_K, rows * K, seed);
  const q80 = (rows: number, K: number, seed: number) => randomBlocks(GGML.Q8_0, rows * K, seed);
  const f16t = (rows: number, K: number, seed: number) => randomBlocks(GGML.F16, rows * K, seed);
  void rnd;
  const llamaTensors = () => {
    const t: { name: string; ne: number[]; type: number; data: Uint8Array }[] = [];
    t.push({ name: 'token_embd.weight', ne: [hidden, Vpad], type: GGML.Q6_K, data: q6k(Vpad, hidden, 1) });
    t.push({ name: 'output_norm.weight', ne: [hidden], type: GGML.F32, data: f32Bytes(Array.from({ length: hidden }, (_, i) => 1 + i / 1000)) });
    for (let i = 0; i < layers; i++) {
      const p = `blk.${i}.`;
      t.push({ name: p + 'attn_norm.weight', ne: [hidden], type: GGML.F32, data: f32Bytes(new Array(hidden).fill(1)) });
      t.push({ name: p + 'attn_q.weight', ne: [hidden, heads * hd], type: GGML.Q4_K, data: q4k(heads * hd, hidden, 10 + i) });
      t.push({ name: p + 'attn_k.weight', ne: [hidden, kvh * hd], type: GGML.Q4_K, data: q4k(kvh * hd, hidden, 20 + i) });
      t.push({ name: p + 'attn_v.weight', ne: [hidden, kvh * hd], type: GGML.Q6_K, data: q6k(kvh * hd, hidden, 30 + i) });
      t.push({ name: p + 'attn_output.weight', ne: [heads * hd, hidden], type: GGML.Q8_0, data: q80(hidden, heads * hd, 40 + i) });
      t.push({ name: p + 'ffn_norm.weight', ne: [hidden], type: GGML.F32, data: f32Bytes(new Array(hidden).fill(1)) });
      t.push({ name: p + 'ffn_gate.weight', ne: [hidden, inter], type: GGML.Q4_K, data: q4k(inter, hidden, 50 + i) });
      t.push({ name: p + 'ffn_up.weight', ne: [hidden, inter], type: GGML.F16, data: f16t(inter, hidden, 60 + i) });
      t.push({ name: p + 'ffn_down.weight', ne: [inter, hidden], type: GGML.Q6_K, data: q6k(hidden, inter, 70 + i) });
    }
    return t;
  };
  const llamaKv = (): KV => [
    ['general.architecture', 'llama'], ['general.name', 'tiny-llama'], ['llama.block_count', layers], ['llama.embedding_length', hidden], ['llama.feed_forward_length', inter],
    ['llama.attention.head_count', heads], ['llama.attention.head_count_kv', kvh], ['llama.attention.layer_norm_rms_epsilon', 1e-5, 'f32'], ['llama.rope.freq_base', 500000, 'f32'],
    ['llama.rope.dimension_count', hd], ['llama.context_length', 8192],
    ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'llama-bpe'], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'], ['tokenizer.ggml.token_type', vocab.types, 'arrI32'],
    ['tokenizer.ggml.merges', vocab.merges, 'arrStr'], ['tokenizer.ggml.eos_token_id', vocab.tokens.indexOf('<|im_end|>')],
    ['tokenizer.chat_template', "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>' }} Cutting Knowledge Date: December 2023"],
  ];
  void V;
  const fileBytes = writeGguf(llamaKv(), llamaTensors());

  await check('GGUF v3 round trip: header, KV, tensor table and tensor bytes (Q4_K, Q6_K, Q8_0, F16, F32) from bytes, a Blob and HTTP Range', async () => {
    const tensors = llamaTensors();
    const sources: [string, any][] = [
      ['bytes', bytesSource(fileBytes)],
      ['blob', blobSource(new Blob([fileBytes]))],
      ['range', toByteSource('http://x/m.gguf', { fetch: (async (_u: any, init: any) => {
        const m = /bytes=(\d+)-(\d+)/.exec(init.headers.Range)!; const s = Number(m[1]), e = Math.min(Number(m[2]), fileBytes.length - 1);
        if (s >= fileBytes.length) return new Response(null, { status: 416 });
        return new Response(fileBytes.slice(s, e + 1), { status: 206, headers: { 'content-range': `bytes ${s}-${e}/${fileBytes.length}` } });
      }) as any })],
    ];
    for (const [label, src] of sources) {
      const f = await parseGguf(src, { chunk: 1024, maxChunk: 4096 });
      assert(f.version === 3 && f.kv.get('general.architecture') === 'llama' && f.kv.get('llama.block_count') === layers, `${label}: kv`);
      assert((f.kv.get('tokenizer.ggml.tokens') as string[]).length === vocab.tokens.length, `${label}: token array`);
      assert(f.tensors.size === tensors.length, `${label}: tensor count ${f.tensors.size}`);
      for (const t of tensors) {
        const g = f.tensors.get(t.name)!;
        assert(g && g.type === t.type && g.ne.join() === t.ne.join(), `${label}: ${t.name} info`);
        assert(g.byteLength === t.data.length, `${label}: ${t.name} byteLength ${g.byteLength} vs ${t.data.length}`);
        const raw = await src.read(g.absOffset, g.byteLength);
        assert(Buffer.compare(Buffer.from(raw), Buffer.from(t.data)) === 0, `${label}: ${t.name} bytes differ`);
      }
    }
    let bad = false; try { await parseGguf(bytesSource(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]))); } catch { bad = true; }
    assert(bad, 'a non-GGUF file must be rejected');
  });

  await check('GGML types: block geometry and the repacked GPU layout (Q4_0 18->20, Q8_0 34->36, Q6_K 210->212 bytes, others as stored)', () => {
    assert(GGML_TYPES[2].typeSize === 18 && GGML_TYPES[8].typeSize === 34 && GGML_TYPES[12].typeSize === 144 && GGML_TYPES[13].typeSize === 176 && GGML_TYPES[14].typeSize === 210, 'type sizes');
    for (const [type, gw] of [[GGML.Q4_0, 5], [GGML.Q8_0, 9], [GGML.Q4_K, 36], [GGML.Q5_K, 44], [GGML.Q6_K, 53]] as const) {
      const q = GPU_QUANTS[type]; assert(q.gpuWords === gw, `${q.name} gpuWords`);
      const raw = randomBlocks(type, 256 * 2, 3); const rp = repackForGpu(type, raw);
      assert(rp.length === (raw.length / q.fileBytes) * gw * 4, `${q.name} repack size`);
      assert(rowBytes(type, 512) === (512 / q.blockElems) * q.fileBytes, `${q.name} rowBytes`);
    }
    let threw = false; try { gpuQuant(10); } catch (e) { threw = /not supported/.test(String(e)); }
    assert(threw, 'an unsupported type (Q2_K) must be refused by name');
    for (const h of [0, 1, 0x3c00, 0x7bff, 0x0400, 0x0001, 0x8001, 0xc000]) { const x = ggufF16ToF32(h); assert(ggufF32ToF16(x) === h, `f16 round trip ${h}`); }
  });

  await check('CPU dequantizer (ggml loop order) equals the kernels\' sub-block index math on the GPU layout, every type', () => {
    for (const type of [GGML.Q4_0, GGML.Q8_0, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.F16, GGML.F32]) {
      const q = GPU_QUANTS[type], K = 512, rows = 3;
      const raw = randomBlocks(type, rows * K, 900 + type);
      const want = dequantTensor(type, raw, rows * K);
      const rp = repackForGpu(type, raw); const words = new Uint32Array(rp.buffer, rp.byteOffset, rp.length / 4);
      const rowWords = (K / q.blockElems) * q.gpuWords;
      let maxd = 0;
      for (let r = 0; r < rows; r++) for (let u = 0; u < K / 32; u++) {
        const kq = q.blockElems === 256;
        const ub = r * rowWords + (kq ? (u >> 3) * q.gpuWords : u * q.gpuWords), j = kq ? u & 7 : 0;
        const got = mirrorUnit(type, words, ub, j);
        for (let i = 0; i < 32; i++) maxd = Math.max(maxd, Math.abs(got[i] - want[r * K + u * 32 + i]));
      }
      assert(maxd === 0 || maxd < 1e-6, `${q.name}: mirror differs from ggml-order dequant by ${maxd}`);
    }
  });

  await check('dequantizer matches hand-computed blocks (Q8_0, Q4_0, Q4_K scale/min packing, Q6_K signed scales)', () => {
    const b8 = new Uint8Array(34); b8[0] = ggufF32ToF16(0.5) & 255; b8[1] = ggufF32ToF16(0.5) >> 8; for (let i = 0; i < 32; i++) b8[2 + i] = (i - 16) & 255;
    const d8 = dequantTensor(GGML.Q8_0, b8, 32); for (let i = 0; i < 32; i++) assert(d8[i] === 0.5 * (i - 16), `q8_0 ${i}`);
    const b4 = new Uint8Array(18); b4[0] = ggufF32ToF16(2) & 255; b4[1] = ggufF32ToF16(2) >> 8; for (let i = 0; i < 16; i++) b4[2 + i] = (i & 15) | (((15 - i) & 15) << 4);
    const d4 = dequantTensor(GGML.Q4_0, b4, 32); for (let i = 0; i < 16; i++) { assert(d4[i] === 2 * (i - 8), `q4_0 lo ${i}`); assert(d4[16 + i] === 2 * (15 - i - 8), `q4_0 hi ${i}`); }
    const k = new Uint8Array(144); const one = ggufF32ToF16(1); k[0] = one & 255; k[1] = one >> 8; k[2] = one & 255; k[3] = one >> 8;
    k[4 + 0] = 3; k[4 + 4] = 5; k[4 + 8] = 0x21; // sub 0: sc 3, m 5; sub 4: sc low nibble 1, m high nibble 2
    for (let i = 0; i < 128; i++) k[16 + i] = 0x31;
    const dk = dequantTensor(GGML.Q4_K, k, 256);
    assert(dk[0] === 3 * 1 - 5 && dk[31] === 3 * 1 - 5, `q4_k sub0 ${dk[0]}`);
    assert(dk[32] === 0, 'q4_k sub1 has scale 0 and min 0');
    assert(dk[128] === 1 * 1 - 2, `q4_k sub4 ${dk[128]}`);
    const s6 = new Uint8Array(210); s6[208] = one & 255; s6[209] = one >> 8; s6[192] = 0xfe; // scale -2 for weights 0..15
    for (let i = 0; i < 128; i++) s6[i] = 0x11; for (let i = 0; i < 64; i++) s6[128 + i] = 0; // q = (1 | 0) - 32 = -31 for the low nibble
    const d6 = dequantTensor(GGML.Q6_K, s6, 256); assert(d6[0] === -2 * -31, `q6_k signed scale ${d6[0]}`);
  });

  await check('ModelConfig mapping: Llama 3.2 1B, SmolLM2 360M, Qwen3 0.6B, SmolLM3 3B and Phi-4-mini from their GGUF metadata', async () => {
    const T = (hidden: number, vocab: number, extra: [string, number[], number][] = [], tied = true): [string, number[], number][] => [['token_embd.weight', [hidden, vocab], GGML.Q6_K], ...(tied ? [] : [['output.weight', [hidden, vocab], GGML.Q6_K] as [string, number[], number]]), ...extra];
    const noFac = async () => { throw new Error('no tensor read expected'); };
    // Llama 3.2 1B: llama3 rope_freqs tensor.
    const fac = Float32Array.from({ length: 32 }, (_, i) => (i < 8 ? 1 : i < 16 ? 1 + (i - 8) * 0.875 : 32));
    const l = await ggufToConfig(fakeFile([
      ['general.architecture', 'llama'], ['llama.block_count', 16], ['llama.embedding_length', 2048], ['llama.feed_forward_length', 8192], ['llama.attention.head_count', 32],
      ['llama.attention.head_count_kv', 8], ['llama.attention.layer_norm_rms_epsilon', 1e-5], ['llama.rope.freq_base', 500000], ['llama.rope.dimension_count', 64], ['llama.context_length', 131072],
    ], T(2048, 128256, [['rope_freqs.weight', [32], GGML.F32]])), async () => fac);
    assert(l.cfg.family === 'llama' && l.cfg.layers === 16 && l.cfg.heads === 32 && l.cfg.kvHeads === 8 && l.cfg.headDim === 64 && l.cfg.hidden === 2048 && l.cfg.intermediate === 8192, 'llama dims');
    assert(l.cfg.tied && !l.cfg.qkNorm && l.cfg.vocab === 128256 && l.cfg.rotaryDim === 64 && l.cfg.ropeTheta === 500000, 'llama flags');
    const plain = Math.fround(1 / Math.fround(Math.pow(500000, Math.fround(Math.fround(2 * 3) / 64))));
    assert(l.cfg.invFreq[3] === Math.fround(plain / fac[3]) && l.cfg.invFreq[20] === Math.fround(Math.fround(1 / Math.fround(Math.pow(500000, Math.fround(Math.fround(40) / 64)))) / fac[20]), 'llama rope_freqs divides the inverse frequencies');
    // SmolLM2 360M (llama arch, head_dim 64, hidden 960).
    const s2 = await ggufToConfig(fakeFile([
      ['general.architecture', 'llama'], ['llama.block_count', 32], ['llama.embedding_length', 960], ['llama.feed_forward_length', 2560], ['llama.attention.head_count', 15],
      ['llama.attention.head_count_kv', 5], ['llama.attention.layer_norm_rms_epsilon', 1e-5], ['llama.rope.freq_base', 100000], ['llama.rope.dimension_count', 64],
    ], T(960, 49152)), noFac);
    assert(s2.cfg.headDim === 64 && s2.cfg.heads === 15 && s2.cfg.kvHeads === 5 && s2.cfg.vocab === 49152 && s2.cfg.ropeTheta === 100000, 'smollm2 dims');
    // Qwen3 0.6B: explicit key_length 128, QK-norm, tied.
    const q3 = await ggufToConfig(fakeFile([
      ['general.architecture', 'qwen3'], ['qwen3.block_count', 28], ['qwen3.embedding_length', 1024], ['qwen3.feed_forward_length', 3072], ['qwen3.attention.head_count', 16],
      ['qwen3.attention.head_count_kv', 8], ['qwen3.attention.key_length', 128], ['qwen3.attention.layer_norm_rms_epsilon', 1e-6], ['qwen3.rope.freq_base', 1000000],
    ], T(1024, 151936, [['blk.0.attn_q_norm.weight', [128], GGML.F32]])), noFac);
    assert(q3.cfg.family === 'qwen3' && q3.cfg.qkNorm && q3.cfg.headDim === 128 && q3.cfg.heads === 16 && q3.cfg.tied && q3.cfg.rotaryDim === 128 && q3.cfg.eps === 1e-6, 'qwen3 config');
    // SmolLM3 3B: NoPE every 4th layer.
    const s3 = await ggufToConfig(fakeFile([
      ['general.architecture', 'smollm3'], ['smollm3.block_count', 36], ['smollm3.embedding_length', 2048], ['smollm3.feed_forward_length', 11008], ['smollm3.attention.head_count', 16],
      ['smollm3.attention.head_count_kv', 4], ['smollm3.attention.layer_norm_rms_epsilon', 1e-6], ['smollm3.rope.freq_base', 5000000], ['smollm3.rope.dimension_count', 128],
    ], T(2048, 128256)), noFac);
    assert(s3.cfg.headDim === 128 && s3.cfg.ropeLayers.filter((r) => !r).length === 9 && !s3.cfg.ropeLayers[3] && s3.cfg.ropeLayers[0] && !s3.cfg.ropeLayers[35], 'smollm3 NoPE layers 3, 7, ..., 35');
    // Phi-4-mini: partial rotary 96 of 128, longrope short factors, fused qkv.
    const ext = Float32Array.from({ length: 48 }, (_, i) => 1 + i / 48);
    const p4 = await ggufToConfig(fakeFile([
      ['general.architecture', 'phi3'], ['phi3.block_count', 32], ['phi3.embedding_length', 3072], ['phi3.feed_forward_length', 8192], ['phi3.attention.head_count', 24],
      ['phi3.attention.head_count_kv', 8], ['phi3.attention.layer_norm_rms_epsilon', 1e-5], ['phi3.rope.freq_base', 10000], ['phi3.rope.dimension_count', 96],
      ['phi3.context_length', 131072], ['phi3.rope.scaling.original_context_length', 4096],
    ], T(3072, 200064, [['rope_factors_short.weight', [48], GGML.F32], ['rope_factors_long.weight', [48], GGML.F32]])), async () => ext);
    assert(p4.cfg.headDim === 128 && p4.cfg.rotaryDim === 96 && p4.cfg.ropeExactUpTo === 4096 && p4.cfg.ropeScale > 1 && p4.cfg.invFreq.length === 48, 'phi4-mini longrope');
    assert(p4.cfg.invFreq[10] === Math.fround(1 / Math.fround(Math.fround(ext[10]) * Math.fround(Math.pow(10000, Math.fround(Math.fround(20) / 96))))), 'phi4-mini short factor inverse frequency');
    // Hybrid qwen35 metadata maps to ModelConfig.hybrid.
    const h = await ggufToConfig(fakeFile([
      ['general.architecture', 'qwen35'], ['qwen35.block_count', 24], ['qwen35.embedding_length', 2048], ['qwen35.feed_forward_length', 6144], ['qwen35.attention.head_count', 8],
      ['qwen35.attention.head_count_kv', 2], ['qwen35.attention.key_length', 256], ['qwen35.attention.layer_norm_rms_epsilon', 1e-6], ['qwen35.rope.freq_base', 10000000],
      ['qwen35.rope.dimension_count', 64], ['qwen35.full_attention_interval', 4], ['qwen35.ssm.inner_size', 2048], ['qwen35.ssm.time_step_rank', 16], ['qwen35.ssm.state_size', 128],
      ['qwen35.ssm.group_count', 16], ['qwen35.ssm.conv_kernel', 4],
    ], T(2048, 248320)), noFac);
    assert(h.cfg.hybrid && h.cfg.hybrid.layerTypes.filter((t) => t === 'attn').length === 6 && h.cfg.hybrid.deltaHeads === 16 && h.cfg.hybrid.layerTypes[3] === 'attn', 'qwen35 hybrid mapping');
    let threw = false; try { await ggufToConfig(fakeFile([['general.architecture', 'gemma2']], []), noFac); } catch (e) { threw = /not supported/.test(String(e)); }
    assert(threw, 'an unknown architecture is refused');
  });

  await check('loadGgufModel: bytes -> ModelConfig + tokenizer + tensor reader end to end; hybrid GGUF is refused with a clear error by Qwen3Engine.loadGguf', async () => {
    const m = await loadGgufModel(fileBytes.buffer.slice(fileBytes.byteOffset, fileBytes.byteOffset + fileBytes.byteLength) as ArrayBuffer);
    assert(m.cfg.family === 'llama' && m.cfg.layers === layers && m.cfg.hidden === hidden && m.cfg.headDim === hd && m.cfg.heads === heads && m.cfg.kvHeads === kvh && m.cfg.vocab === Vpad, 'cfg');
    assert(m.info.arch === 'llama' && m.info.quantTypes.Q4_K === 3 * layers && m.info.quantTypes.Q6_K === 1 + 2 * layers && m.info.quantTypes.Q8_0 === layers && m.info.quantTypes.F16 === layers, 'quant histogram ' + JSON.stringify(m.info.quantTypes));
    const norm = await m.readF32('output_norm.weight'); assert(norm.length === hidden && Math.abs(norm[5] - 1.005) < 1e-6, 'norm weights');
    const t = m.file.tensors.get('blk.1.attn_q.weight')!; const raw = await m.readRaw(t);
    const w = dequantTensor(t.type, raw, t.ne[0] * t.ne[1]); assert(w.length === hidden * heads * hd && w.every(Number.isFinite), 'dequantized tensor is finite');
    assert(typeof Qwen3Engine.loadGguf === 'function' && typeof loadGguf === 'function', 'public API');
    const hyb = writeGguf([
      ['general.architecture', 'qwen35'], ['qwen35.block_count', 4], ['qwen35.embedding_length', 2048], ['qwen35.feed_forward_length', 6144], ['qwen35.attention.head_count', 8], ['qwen35.attention.head_count_kv', 2],
      ['qwen35.attention.key_length', 256], ['qwen35.rope.dimension_count', 64], ['qwen35.full_attention_interval', 4], ['qwen35.ssm.inner_size', 2048], ['qwen35.ssm.time_step_rank', 16], ['qwen35.ssm.state_size', 128],
      ['qwen35.ssm.group_count', 16], ['qwen35.ssm.conv_kernel', 4], ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen2'], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'], ['tokenizer.ggml.merges', vocab.merges, 'arrStr'],
      ['tokenizer.ggml.eos_token_id', 0],
    ], [{ name: 'token_embd.weight', ne: [2048, 32], type: GGML.F16, data: f16t(32, 2048, 5) }]);
    let msg = ''; try { await Qwen3Engine.loadGguf(hyb); } catch (e) { msg = String(e); }
    assert(/SSM tensors are not wired/.test(msg), 'hybrid GGUF message: ' + msg);
  });

  await check('GGUF tokenizer: byte-level BPE from metadata encodes, decodes and renders chat templates (Llama 3, Qwen3, SmolLM3, Phi)', async () => {
    const tok = ggufTokenizer((await loadGgufModel(fileBytes)).file);
    const ids = tok.encode('hello');
    assert(ids.length === 1 && tok.decode(ids) === 'hello', `hello merges to one token, got ${ids.join()}`);
    const text = 'hello hello, héllo\n\twörld 123 \u{1F600}!';
    assert(tok.decode(tok.encode(text)) === text, 'round trip of mixed text');
    const sp = tok.encode('<|im_start|>hello<|im_end|>'); assert(sp.length === 3 && tok.decode(sp, false) === '<|im_start|>hello<|im_end|>', 'special tokens stay whole');
    assert(tok.eosIds.includes(vocab.tokens.indexOf('<|im_end|>')), 'eos ids');
    assert(tok.chatPrompt([{ role: 'user', content: 'hi' }]).startsWith('<|begin_of_text|><|start_header_id|>system<|end_header_id|>'), 'llama3 template style');
    const style = async (tpl: string, pre: string) => {
      const b = writeGguf([['general.architecture', 'llama'], ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', pre], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'], ['tokenizer.ggml.merges', vocab.merges, 'arrStr'],
        ['tokenizer.ggml.eos_token_id', 0], ['tokenizer.chat_template', tpl]], []);
      return ggufTokenizer(await parseGguf(bytesSource(b)));
    };
    const q3 = await style('<|im_start|> enable_thinking', 'qwen2');
    assert(q3.chatPrompt([{ role: 'user', content: 'hi' }]) === '<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', 'qwen3 template');
    const s3 = await style('<|im_start|> Reasoning Mode Knowledge Cutoff Date: June 2025', 'smollm');
    assert(s3.chatPrompt([{ role: 'user', content: 'hi' }]).includes('Reasoning Mode: /no_think'), 'smollm3 template');
    const ph = await style("{{ '<|' + message['role'] + '|>' }} <|end|>", 'gpt-4o');
    assert(ph.chatPrompt([{ role: 'user', content: 'hi' }]) === '<|user|>hi<|end|><|assistant|>', 'phi template');
    for (const pre of ['qwen2', 'qwen35', 'llama-bpe', 'gpt-4o', 'smollm', 'gpt-2']) preTokenizerFor(pre);
    let threw = false; try { preTokenizerFor('weird'); } catch (e) { threw = /not supported/.test(String(e)); }
    assert(threw, 'unknown pre-tokenizer refused');
    const spm = writeGguf([['general.architecture', 'llama'], ['tokenizer.ggml.model', 'llama'], ['tokenizer.ggml.tokens', ['a'], 'arrStr'], ['tokenizer.ggml.merges', [], 'arrStr']], []);
    threw = false; try { ggufTokenizer(await parseGguf(bytesSource(spm))); } catch (e) { threw = /SentencePiece/.test(String(e)); }
    assert(threw, 'SentencePiece vocabularies are refused clearly');
  });

  await check('llama arch: attn_q / attn_k rows are put back into Hugging Face (half-split RoPE) order, bit-exact', () => {
    for (const [nHeads, rows, K, type] of [[4, 4 * 64, 256, GGML.Q4_K], [2, 2 * 64, 256, GGML.Q6_K], [3, 3 * 64, 64, GGML.Q8_0]] as const) {
      const raw = randomBlocks(type, rows * K, 4242 + nHeads), rb = rowBytes(type, K);
      const perm = permuteRows(raw, rb, rows, nHeads);
      assert(Buffer.compare(Buffer.from(perm), Buffer.from(raw)) !== 0, 'the permutation must move rows');
      assert(Buffer.compare(Buffer.from(unpermuteRopeRows(perm, type, K, rows, nHeads)), Buffer.from(raw)) === 0, `unpermute (${nHeads} heads) does not restore the rows`);
    }
  });

  // ---------------------------------------------------------------------------------------- 3. GGML kernels on the three tiers
  await check('GGML kernels: portable-wg-f16 zero subgroup tokens, portable-wg-f32 zero f16 and zero subgroup tokens, fast-sg32-f16 keeps subgroups', () => {
    let n = 0;
    for (const type of [GGML.Q4_0, GGML.Q8_0, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.F16, GGML.F32]) {
      for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) for (const C of [1, 2, 4, 8]) {
        const w16 = ggmlGemvWgsl({ type, C, mode, xf16: true, out16: mode === 'swiglu', reduce: 'workgroup' });
        const w32 = ggmlGemvWgsl({ type, C, mode, xf16: false, reduce: 'workgroup' });
        const fast = ggmlGemvWgsl({ type, C, mode, xf16: true, out16: mode === 'swiglu', reduce: 'subgroup' });
        assert(!hasSubgroup(w16), `${GPU_QUANTS[type].name} ${mode} C${C} portable-wg-f16 has a subgroup token`);
        assert(!hasSubgroup(w32) && !hasF16(w32), `${GPU_QUANTS[type].name} ${mode} C${C} portable-wg-f32 has an f16 or subgroup token`);
        assert(hasSubgroup(fast) && /subgroupAdd/.test(fast), 'fast tier uses subgroupAdd');
        for (const w of [w16, w32, fast]) { assert(workgroupBytes(w) <= 16384, `workgroup memory ${workgroupBytes(w)} B`); assert(/@workgroup_size\(32\)/.test(w), 'workgroup of 32'); }
        assert(workgroupBytes(w16) === 4 * 32 * (mode === 'swiglu' ? 2 * C : C), 'workgroup memory is one f32 per lane per accumulator');
        n += 3;
      }
      const emb = ggmlEmbedWgsl(type); assert(!hasSubgroup(emb) && !hasF16(emb), `${GPU_QUANTS[type].name} embed dirty`);
    }
    assert(n === 7 * 3 * 4 * 3, 'swept ' + n);
    let threw = false; try { ggmlGemvWgsl({ type: GGML.Q4_K, C: 1, mode: 'store', xf16: false, reduce: 'subgroup' }); } catch { threw = true; }
    assert(threw, 'the subgroup build refuses f32 activations');
  });

  await check('GGML GEMV params and grid: 2D fold past 65535 rows, units and row words per type', () => {
    const g = ggmlGemvGrid(151936); assert(g[0] * g[1] >= 151936 && g[0] <= 65535 && g[1] === 3, `grid ${g}`);
    const p = new Uint32Array(ggmlGemvParams({ rows: 1024, K: 1024, type: GGML.Q6_K, xStride: 1024, dstStride: 1024, dstOff: 2048, rowOff0: 0, rowOff1: 3072 }));
    assert(p[0] === 1024 && p[1] === 32 && p[2] === 4 * 53 && p[3] === 256 && p[5] === 2048 && p[7] === 3072, 'params ' + Array.from(p).join());
    let threw = false; try { ggmlGemvParams({ rows: 1, K: 960, type: GGML.Q4_K, xStride: 960, dstStride: 1 }); } catch { threw = true; }
    assert(threw, 'K not a multiple of 256 is refused for K-quants');
  });

  console.log(`\nuniversal-gguf-small-models: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
