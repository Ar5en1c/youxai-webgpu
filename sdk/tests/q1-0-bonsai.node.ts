// SPDX-License-Identifier: Apache-2.0
// Offline verification of GGML_TYPE_Q1_0 (id 41, g128, PrismML llama.cpp fork), the 1-bit format of prism-ml/Bonsai-8B.gguf:
//   1. hand-computed blocks against ggml-quants.c dequantize_row_q1_0 (bit j of a block = bit (j % 8) of qs[j / 8], set = +d, clear = -d);
//   2. geometry (128 weights, 18 B in the file, 20 B / 5 words on the GPU) and the 18 -> 20 B repack;
//   3. kernel text per tier for Q1_0 and the mixed gate / up pairs, unitWord / unitSub (and the U variants) for 128-weight blocks,
//      workgroup memory <= 16,384 B, a CPU mirror of the WGSL index math;
//   4. the Bonsai-8B ModelConfig (Qwen3 8B, untied output.weight of 151,669 x 4,096 Q1_0 under the 128 MiB default binding limit);
//   5. the GPU known-answer test covers Q1_0 and the mixed Q1_0 pairs on every tier (recording mock device).
import {
  GGML, GGML_TYPES, GPU_QUANTS, dequantTensor, repackForGpu, ggufF32ToF16, ggufF16ToF32, rowBytes, randomBlocks, gpuQuant, ggufToConfig, verifyGgmlKernels,
} from '../../src/decoder';
import { ggmlGemvWgsl, ggmlGemvGenericWgsl, ggmlQ1GemvWgsl, ggmlGemvName, ggmlGemvRowTile, ggmlGemvGrid, ggmlGemvParams, ggmlEmbedWgsl, ggmlEmbedParams, typeFns, type GgmlMode } from '../../src/decoder/gguf/wgsl';
import { ggmlGemmWgsl, ggmlGemmSharedBytes } from '../../src/decoder/gguf/gemm';
import type { GgufFile, GgufTensorInfo } from '../../src/decoder';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
const strip = (w: string) => w.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
const hasSubgroup = (w: string) => { const s = strip(w); return /\benable\s+subgroups\b/.test(s) || /\bsubgroup[A-Z]\w*/.test(s) || /\bsubgroup_/.test(s); };
const hasF16 = (w: string) => { const s = strip(w); return /\benable\s+f16\b/.test(s) || /\bf16\b/.test(s) || /\d+\.\d+h\b/.test(s); };
function workgroupBytes(wgsl: string): number {
  const size: Record<string, number> = { f32: 4, u32: 4, f16: 2, 'vec4<f32>': 16, 'vec4<u32>': 16, 'vec4<f16>': 8 };
  let total = 0;
  for (const m of strip(wgsl).matchAll(/var<workgroup>\s+\w+\s*:\s*array<\s*([^,>]+(?:<[^>]*>)?)\s*,\s*(\d+)\s*>/g)) {
    const t = m[1].trim();
    if (!(t in size)) throw new Error('unknown workgroup element type ' + t);
    total += size[t] * Number(m[2]);
  }
  return total;
}
const h16 = (v: number) => { const h = ggufF32ToF16(v); return [h & 255, h >> 8]; };

/** Independent restatement of ggml-quants.c dequantize_row_q1_0 (a loop over bytes and bits, not the engine's j >> 3 form). */
function refDequantQ1_0(b: Uint8Array, nBlocks: number): Float32Array {
  const y = new Float32Array(nBlocks * 128);
  for (let i = 0; i < nBlocks; i++) {
    const d = ggufF16ToF32(b[i * 18] | (b[i * 18 + 1] << 8));
    for (let byte = 0; byte < 16; byte++) for (let bit = 0; bit < 8; bit++) y[i * 128 + byte * 8 + bit] = (b[i * 18 + 2 + byte] >> bit) & 1 ? d : -d;
  }
  return y;
}

/** The kernels' Q1_0 arithmetic on the GPU layout (same indices and shifts as wgsl.ts), one 32-weight unit. */
function mirrorQ1Unit(words: Uint32Array, ub: number, j: number): Float32Array {
  const out = new Float32Array(32), d = ggufF16ToF32(words[ub] & 65535);
  for (let w = 0; w < 8; w++) for (let k = 0; k < 4; k++) out[4 * w + k] = Math.fround(Math.fround(((words[ub + 1 + j] >>> (4 * w)) >>> k) & 1 ? 1 : -1) * d);
  return out;
}

const T = (hidden: number, vocab: number, extra: [string, number[], number][] = []): [string, number[], number][] => [['token_embd.weight', [hidden, vocab], GGML.Q1_0], ...extra];
function fakeFile(kv: [string, any][], tensors: [string, number[], number][]): GgufFile {
  const m = new Map<string, any>(kv);
  const t = new Map<string, GgufTensorInfo>();
  for (const [name, ne, type] of tensors) t.set(name, { name, ne, type, absOffset: 0, byteLength: 0 });
  return { version: 3, label: 'fake', kv: m, tensors: t, alignment: 32, dataStart: 0, headerBytesFetched: 0 };
}

export async function main(): Promise<number> {
  await check('Q1_0 dequantizer: hand-computed block (bit j % 8 of qs[j / 8], set = +d, clear = -d) equals the ggml-quants.c loop', () => {
    const b = new Uint8Array(18); b.set(h16(0.5), 0);
    b[2] = 0b10110001;   // weights 0, 4, 5, 7 positive; 1, 2, 3, 6 negative
    b[3] = 0xff;         // weights 8..15 positive
    b[4] = 0x00;         // weights 16..23 negative
    b[17] = 0x80;        // only weight 127 positive in the last byte
    const y = dequantTensor(GGML.Q1_0, b, 128);
    const want = [1, 0, 0, 0, 1, 1, 0, 1].map((v) => (v ? 0.5 : -0.5));
    for (let i = 0; i < 8; i++) assert(y[i] === want[i], `weight ${i} is ${y[i]}, want ${want[i]}`);
    for (let i = 8; i < 16; i++) assert(y[i] === 0.5, `weight ${i}`);
    for (let i = 16; i < 24; i++) assert(y[i] === -0.5, `weight ${i}`);
    assert(y[127] === 0.5 && y[126] === -0.5 && y[120] === -0.5, 'last byte 0x80 sets only weight 127');
    const r = refDequantQ1_0(b, 1);
    for (let i = 0; i < 128; i++) assert(r[i] === y[i], `reference differs at ${i}`);
    // random blocks, several scales (incl. a negative-looking small d), 4 blocks
    const rb = randomBlocks(GGML.Q1_0, 128 * 4, 11), ry = dequantTensor(GGML.Q1_0, rb, 512), rr = refDequantQ1_0(rb, 4);
    for (let i = 0; i < 512; i++) assert(ry[i] === rr[i], `random block weight ${i}`);
  });

  await check('Q1_0 quantizer round trip (quantize_row_q1_0_ref: d = mean |x|, sign bit set for x >= 0) dequantizes to +-d', () => {
    const x = Float32Array.from({ length: 128 }, (_, i) => Math.sin(i * 1.7) * (1 + (i % 5)));
    let sum = 0; for (const v of x) sum += Math.abs(v);
    const d = sum / 128, blk = new Uint8Array(18); blk.set(h16(d), 0);
    for (let j = 0; j < 128; j++) if (x[j] >= 0) blk[2 + (j >> 3)] |= 1 << (j % 8);
    const y = dequantTensor(GGML.Q1_0, blk, 128), dh = ggufF16ToF32(ggufF32ToF16(d));
    for (let j = 0; j < 128; j++) assert(y[j] === (x[j] >= 0 ? dh : -dh), `weight ${j}`);
  });

  await check('Q1_0 geometry: id 41, 128 weights, 18 B file block, 20 B (5 words) GPU block, rowBytes, 18 -> 20 B repack (d, 2 pad bytes, qs at byte 4)', () => {
    assert(GGML.Q1_0 === 41 && GGML_TYPES[41].name === 'Q1_0' && GGML_TYPES[41].blockSize === 128 && GGML_TYPES[41].typeSize === 18, 'reader type table');
    const q = GPU_QUANTS[GGML.Q1_0]; assert(q.blockElems === 128 && q.fileBytes === 18 && q.gpuWords === 5, 'GPU_QUANTS');
    assert(gpuQuant(41).name === 'Q1_0', 'gpuQuant');
    assert(rowBytes(GGML.Q1_0, 4096) === 4096 / 128 * 18 && rowBytes(GGML.Q1_0, 12288) === 96 * 18, 'rowBytes');
    let threw = false; try { rowBytes(GGML.Q1_0, 4000); } catch { threw = true; } assert(threw, 'a row that is not a multiple of 128 is refused');
    const raw = new Uint8Array(36).map((_, i) => i + 1), rp = repackForGpu(GGML.Q1_0, raw);
    assert(rp.length === 40, 'two blocks repack to 40 B');
    assert(rp[0] === raw[0] && rp[1] === raw[1] && rp[2] === 0 && rp[3] === 0 && rp[4] === raw[2] && rp[19] === raw[17] && rp[20] === raw[18] && rp[24] === raw[20] && rp[39] === raw[35], 'repack layout');
    assert(rp.length % 4 === 0, 'whole words');
  });

  await check('CPU mirror of the WGSL index math (unitWord (u >> 2) * 5, unitSub u & 3, word 1 + j, bit 4w + k) equals the ggml-order dequantizer', () => {
    const K = 512, rows = 5, raw = randomBlocks(GGML.Q1_0, rows * K, 4242);
    const want = dequantTensor(GGML.Q1_0, raw, rows * K), rp = repackForGpu(GGML.Q1_0, raw), words = new Uint32Array(rp.buffer, rp.byteOffset, rp.length / 4);
    const rowWords = (K / 128) * 5;
    for (let r = 0; r < rows; r++) for (let u = 0; u < K / 32; u++) {
      const got = mirrorQ1Unit(words, r * rowWords + (u >> 2) * 5, u & 3);
      for (let i = 0; i < 32; i++) assert(got[i] === want[r * K + u * 32 + i], `row ${r} unit ${u} weight ${i}`);
    }
  });

  await check('unitWord / unitSub: Q1_0 is (u >> 2u) * 5u and u & 3u (and the U variants), 32-weight types stay u * GW / 0u, 256-weight types (u >> 3u) * GW / u & 7u', () => {
    const f = typeFns(GGML.Q1_0, '', 'wq'), fu = typeFns(GGML.Q1_0, 'U', 'wq2');
    assert(f.includes('fn unitWord(u: u32) -> u32 { return (u >> 2u) * 5u; }') && f.includes('fn unitSub(u: u32) -> u32 { return u & 3u; }'), 'gate: ' + f.split('\n').slice(-2).join(' | '));
    assert(fu.includes('fn unitWordU(u: u32) -> u32 { return (u >> 2u) * 5u; }') && fu.includes('fn unitSubU(u: u32) -> u32 { return u & 3u; }'), 'up variants');
    assert(typeFns(GGML.Q4_0, '', 'wq').includes('return u * 5u; }') && typeFns(GGML.Q4_0, '', 'wq').includes('fn unitSub(u: u32) -> u32 { return 0u; }'), 'Q4_0 unchanged');
    assert(typeFns(GGML.Q4_K, '', 'wq').includes('(u >> 3u) * 36u') && typeFns(GGML.Q4_K, '', 'wq').includes('return u & 7u; }'), 'Q4_K unchanged');
    assert(typeFns(GGML.F16, '', 'wq').includes('return u * 16u; }'), 'F16 unchanged');
    for (const [a, b] of [[GGML.Q1_0, GGML.Q4_K], [GGML.Q4_0, GGML.Q1_0], [GGML.Q1_0, GGML.F16], [GGML.Q4_K, GGML.Q1_0]] as const) {
      for (const text of [ggmlGemvWgsl({ type: a, type2: b, C: 2, mode: 'swiglu', xf16: true, out16: true, reduce: 'workgroup' }), ggmlGemmWgsl({ type: a, type2: b, mode: 'swiglu', xf16: true, out16: true })]) {
        assert(text.includes('unitSubU(u)') && text.includes('unitWordU(u)') && text.includes('fn unitWordU') && text.includes('fn unitSubU') && text.includes('fn unitWord(') && text.includes('fn unitSub('), `${gpuQuant(a).name}+${gpuQuant(b).name} defines and uses both pairs`);
      }
    }
  });

  await check('three tiers: Q1_0 GEMV / GEMM / embed text (portable-wg-f16 zero subgroup, portable-wg-f32 zero f16 and zero subgroup, fast-sg32-f16 subgroupAdd), workgroup memory <= 16,384 B', () => {
    let n = 0;
    const pairs: [number, number | undefined][] = [[GGML.Q1_0, undefined], [GGML.Q1_0, GGML.Q4_K], [GGML.Q4_0, GGML.Q1_0], [GGML.Q1_0, GGML.F16]];
    for (const [type, type2] of pairs) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
      if (type2 !== undefined && mode !== 'swiglu') continue;
      for (const C of [1, 2, 4, 8]) {
        const w16 = ggmlGemvWgsl({ type, type2, C, mode, xf16: true, out16: mode === 'swiglu', reduce: 'workgroup' });
        const w32 = ggmlGemvWgsl({ type, type2, C, mode, xf16: false, reduce: 'workgroup' });
        const fast = ggmlGemvWgsl({ type, type2, C, mode, xf16: true, out16: mode === 'swiglu', reduce: 'subgroup' });
        assert(!hasSubgroup(w16), 'portable-wg-f16 has a subgroup token');
        assert(!hasSubgroup(w32) && !hasF16(w32), 'portable-wg-f32 has an f16 or subgroup token');
        assert(hasSubgroup(fast) && /subgroupAdd/.test(fast), 'fast tier uses subgroupAdd');
        for (const t of [w16, w32, fast]) assert(workgroupBytes(t) <= 16384, `gemv shared ${workgroupBytes(t)}`);
        n += 3;
      }
      const g16 = ggmlGemmWgsl({ type, type2, mode, xf16: true, out16: mode === 'swiglu' }), g32 = ggmlGemmWgsl({ type, type2, mode, xf16: false });
      assert(!hasSubgroup(g16) && !hasSubgroup(g32) && !hasF16(g32), 'gemm tier text');
      assert(workgroupBytes(g16) === ggmlGemmSharedBytes({ mode, xf16: true }) && workgroupBytes(g32) === ggmlGemmSharedBytes({ mode, xf16: false }), 'gemm shared bytes match');
      assert(workgroupBytes(g16) <= 16384 && workgroupBytes(g32) <= 16384, 'gemm shared <= 16,384 B');
      n += 2;
    }
    const emb = ggmlEmbedWgsl(GGML.Q1_0);
    assert(!hasSubgroup(emb) && !hasF16(emb) && /fn unitWord\(u: u32\)/.test(emb), 'embed kernel text');
    assert(n > 40, 'cases ' + n);
  });

  await check('Q1_0 decode fast path: C == 1 only, R = 8 rows (store, add) / 4 rows (swiglu) per workgroup, 16-entry nibble table, scale once per word, exact row bounds', () => {
    const fastText = (mode: GgmlMode, tier: 'fast' | 'w16' | 'w32') => ggmlGemvWgsl({ type: GGML.Q1_0, C: 1, mode, xf16: tier !== 'w32', out16: mode === 'swiglu' && tier !== 'w32', reduce: tier === 'fast' ? 'subgroup' : 'workgroup' });
    for (const tier of ['fast', 'w16', 'w32'] as const) for (const [mode, R] of [['store', 8], ['add', 8], ['swiglu', 4]] as [GgmlMode, number][]) {
      const t = fastText(mode, tier), s = strip(t);
      assert(ggmlGemvRowTile({ type: GGML.Q1_0, C: 1, mode, xf16: true, reduce: 'workgroup' }) === R, `${mode} row tile`);
      assert(s.includes(`let row0 = (wid.x + nwg.x * wid.y) * ${R}u;`), `${tier} ${mode}: row0 folds the 2D grid and scales by R = ${R}`);
      for (let k = 0; k < R; k++) {
        assert(s.includes(`min(r${k}, params.rows - 1u)`), `${tier} ${mode}: row ${k} clamps its weight reads`);
        assert(s.includes(`if (lane == 0u && r${k} < params.rows)`), `${tier} ${mode}: row ${k} guards its write`);
      }
      assert(!s.includes(`r${R}`) || !s.includes(`let r${R} =`), 'no row beyond R');
      assert(s.includes('var<workgroup> SG: array<vec4<f32>, 16>;') && s.includes('SG[(') && !/\buScale\b|\buCodes\b|- sc\.z/.test(s), `${tier} ${mode}: nibble table, no per-weight affine`);
      assert((s.match(/unpack2x16float\(wq\[ub\]\)/g) ?? []).length === R, `${tier} ${mode}: one scale read per row per word`);
      if (mode === 'swiglu') assert((s.match(/unpack2x16float\(wq2\[ub\]\)/g) ?? []).length === R, 'swiglu up scale reads');
      assert((s.match(/dot\(SG\[/g) ?? []).length === 8 * R * (mode === 'swiglu' ? 2 : 1), `${tier} ${mode}: 8 table dots per word per matrix row`);
      assert(!hasSubgroup(t) === (tier !== 'fast') && (tier !== 'fast' || /subgroupAdd/.test(t)), `${tier} subgroup tokens`);
      assert(tier !== 'w32' || !hasF16(t), 'portable-wg-f32 has no f16 token');
      assert(workgroupBytes(t) <= 16384, `${tier} ${mode} shared ${workgroupBytes(t)}`);
      assert(workgroupBytes(t) === 256 + (tier === 'fast' ? 0 : 32 * R * (mode === 'swiglu' ? 2 : 1) * 4), `${tier} ${mode} shared bytes ${workgroupBytes(t)}`);
      assert(/workgroupBarrier\(\);\n  let row0/.test(s), 'table barrier before the first (non-uniform) use, outside any branch');
    }
    // C > 1, mixed gate | up, and every other type keep the generic kernel text exactly
    const gen = (o: Parameters<typeof ggmlGemvWgsl>[0]) => assert(ggmlGemvWgsl(o) === ggmlGemvGenericWgsl(o) && ggmlGemvRowTile(o) === 1, `generic for ${JSON.stringify(o)}`);
    for (const reduce of ['subgroup', 'workgroup'] as const) {
      for (const C of [2, 4, 8]) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) gen({ type: GGML.Q1_0, C, mode, xf16: true, out16: mode === 'swiglu', reduce });
      for (const type2 of [GGML.Q4_K, GGML.F16, GGML.Q5_0]) gen({ type: GGML.Q1_0, type2, C: 1, mode: 'swiglu', xf16: true, out16: true, reduce });
      for (const type of [GGML.Q4_0, GGML.Q5_0, GGML.Q8_0, GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.IQ4_XS, GGML.F16, GGML.F32]) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
        const type2 = type === GGML.Q4_K && mode === 'swiglu' ? GGML.Q1_0 : undefined;
        // On fast-sg32-f16, unmixed Q4_0 / Q4_K / Q5_K / Q6_K / IQ4_XS take their dedicated coalesced C = 1 kernels; portable workgroup and mixed pairs stay generic.
        if (reduce === 'subgroup' && !type2 && (type === GGML.Q4_0 || type === GGML.Q4_K || type === GGML.Q5_K || type === GGML.Q6_K || type === GGML.IQ4_XS)) continue;
        gen({ type, type2, C: 1, mode, xf16: true, out16: mode === 'swiglu', reduce });
      }
    }
    assert(ggmlGemvWgsl({ type: GGML.Q1_0, type2: GGML.Q1_0, C: 1, mode: 'swiglu', xf16: false, reduce: 'workgroup' }).includes('var<workgroup> SG:'), 'Q1_0 + Q1_0 swiglu takes the fast path');
    const nm = (o: Parameters<typeof ggmlGemvName>[0]) => ggmlGemvName(o);
    assert(nm({ type: GGML.Q1_0, C: 1, mode: 'store', xf16: true, reduce: 'workgroup' }) !== nm({ type: GGML.Q1_0, C: 2, mode: 'store', xf16: true, reduce: 'workgroup' }) && nm({ type: GGML.Q1_0, C: 1, mode: 'store', xf16: true, reduce: 'workgroup' }).includes('q1f'), 'pipeline names differ');
    const mustThrow = (fn: () => unknown, label: string) => { let ok = false; try { fn(); } catch { ok = true; } assert(ok, label); };
    mustThrow(() => ggmlQ1GemvWgsl({ type: GGML.Q1_0, type2: GGML.Q4_K, C: 1, mode: 'swiglu', xf16: true, out16: true, reduce: 'workgroup' }, { R: 4 }), 'direct ggmlQ1GemvWgsl rejects mixed swiglu');
    mustThrow(() => ggmlQ1GemvWgsl({ type: GGML.Q1_0, C: 1, mode: 'store', xf16: true, reduce: 'workgroup' }, { R: 0 }), 'direct ggmlQ1GemvWgsl rejects R < 1');
    mustThrow(() => ggmlQ1GemvWgsl({ type: GGML.Q1_0, C: 1, mode: 'store', xf16: true, reduce: 'workgroup' }, { R: 2.5 }), 'direct ggmlQ1GemvWgsl rejects non-integer R');
  });

  await check('Q1_0 fast path index math (CPU mirror): partial last row tile (rows % R != 0), clamped reads, guarded writes, 2D grid fold, table dot equals the dequantized dot', () => {
    const K = 1024;
    const tbl = Array.from({ length: 16 }, (_, n) => [0, 1, 2, 3].map((b) => ((n >> b) & 1 ? 1 : -1)));
    for (const [rows, R] of [[37, 8], [37, 4], [8, 8], [9, 8], [1, 8], [3, 4], [64, 8]] as [number, number][]) {
      const raw = randomBlocks(GGML.Q1_0, rows * K, 900 + rows), want = dequantTensor(GGML.Q1_0, raw, rows * K), rp = repackForGpu(GGML.Q1_0, raw), words = new Uint32Array(rp.buffer, rp.byteOffset, rp.length / 4);
      const rowWords = (K / 128) * 5, x = Float64Array.from({ length: K }, (_, i) => Math.sin(i * 0.37) + 0.1 * (i % 7));
      const tiles = Math.ceil(rows / R), got = new Float64Array(rows).fill(NaN), writes = new Int32Array(rows);
      for (let wg = 0; wg < tiles; wg++) for (let k = 0; k < R; k++) {
        const r = wg * R + k, rr = Math.min(r, rows - 1);
        let acc = 0;
        for (let lane = 0; lane < 32; lane++) for (let u = lane; u < K / 32; u += 32) {
          const ub = rr * rowWords + (u >> 2) * 5, wd = words[ub + 1 + (u & 3)], d = ggufF16ToF32(words[ub] & 65535);
          let s = 0;
          for (let i = 0; i < 8; i++) { const sg = tbl[(wd >>> (4 * i)) & 15]; for (let c = 0; c < 4; c++) s += sg[c] * x[u * 32 + 4 * i + c]; }
          acc += d * s;
        }
        if (r < rows) { got[r] = acc; writes[r]++; }
      }
      for (let r = 0; r < rows; r++) {
        assert(writes[r] === 1, `rows ${rows} R ${R}: row ${r} written ${writes[r]} times`);
        let ref = 0; for (let i = 0; i < K; i++) ref += want[r * K + i] * x[i];
        assert(Math.abs(got[r] - ref) <= 1e-9 * Math.max(1, Math.abs(ref)), `rows ${rows} R ${R} row ${r}: ${got[r]} vs ${ref}`);
      }
      assert(tiles * R >= rows && (tiles - 1) * R < rows, `tiles ${tiles}`);
    }
    // the Bonsai head: 151,669 rows -> 18,959 tiles of 8, a 1D grid; the 2D fold takes over past 65,535 tiles and row0 = (x + nx * y) * R still covers every row once
    assert(Math.ceil(151669 / 8) === 18959 && ggmlGemvGrid(18959).join() === '18959,1,1', '1D head grid');
    for (const [rows, R] of [[151669 * 8, 8], [700001, 8], [300001, 4]] as [number, number][]) {
      const g = ggmlGemvGrid(Math.ceil(rows / R)); assert(g[0] <= 65535 && g[1] > 1 && g[0] * g[1] >= Math.ceil(rows / R), `fold ${g.join('x')}`);
      const hit = new Uint8Array(rows); let over = 0;
      for (let y = 0; y < g[1]; y++) for (let xg = 0; xg < g[0]; xg++) for (let k = 0; k < R; k++) { const r = (xg + g[0] * y) * R + k; if (r < rows) hit[r]++; else over++; }
      assert(hit.every((h) => h === 1), `fold covers each row once (${rows} rows, R ${R})`);
      assert(over < g[0] * g[1] * R - rows + 1, 'out-of-range rows are only the tail');
    }
  });

  await check('Bonsai-8B shapes: GEMV params (rows, units, row words) and a 2D grid fold for the 151,669 row Q1_0 head; head buffer under the 128 MiB default binding limit', () => {
    const p = new Uint32Array(ggmlGemvParams({ rows: 151669, K: 4096, type: GGML.Q1_0, xStride: 4096, dstStride: 151669 }));
    assert(p[0] === 151669 && p[1] === 128 && p[2] === 32 * 5 && p[3] === 1024 && p[8] === 32 * 5, 'params ' + Array.from(p).join());
    const g = ggmlGemvGrid(151669);
    assert(g[1] === 3 && g[0] * g[1] >= 151669 && g[0] <= 65535 && g[0] === Math.ceil(151669 / 3), 'grid ' + g.join('x'));
    const headBytes = 151669 * 32 * 5 * 4;
    assert(headBytes === 97_068_160 && headBytes <= 128 * 1024 * 1024, `head ${headBytes} B`);
    const e = new Uint32Array(ggmlEmbedParams(4096, 3, 4096, GGML.Q1_0));
    assert(e[0] === 4096 && e[1] === 3 && e[2] === 160, 'embed params');
    // the largest row index the embed kernel forms: ids * rowWords + unit words, within u32
    assert(151668 * 160 + 31 * 5 + 4 < 2 ** 32, 'u32 index');
    const ffn = new Uint32Array(ggmlGemvParams({ rows: 4096, K: 12288, type: GGML.Q1_0, xStride: 12288, dstStride: 4096 }));
    assert(ffn[1] === 384 && ffn[2] === 96 * 5, 'ffn_down params');
  });

  await check('Bonsai-8B ModelConfig: qwen3, 36 layers, hidden 4096, ffn 12288, 32 / 8 heads, head_dim 128, QK-norm, untied (output.weight present), vocab 151,669', async () => {
    const kv: [string, any][] = [
      ['general.architecture', 'qwen3'], ['qwen3.block_count', 36], ['qwen3.embedding_length', 4096], ['qwen3.feed_forward_length', 12288], ['qwen3.attention.head_count', 32],
      ['qwen3.attention.head_count_kv', 8], ['qwen3.attention.key_length', 128], ['qwen3.attention.layer_norm_rms_epsilon', 1e-6], ['qwen3.rope.freq_base', 1000000], ['qwen3.context_length', 40960],
    ];
    const t = T(4096, 151669, [['output.weight', [4096, 151669], GGML.Q1_0], ['blk.0.attn_q_norm.weight', [128], GGML.F32], ['blk.0.attn_q.weight', [4096, 4096], GGML.Q1_0]]);
    const r = await ggufToConfig(fakeFile(kv, t), async () => new Float32Array(0));
    const c = r.cfg;
    assert(c.family === 'qwen3' && c.layers === 36 && c.hidden === 4096 && c.intermediate === 12288 && c.heads === 32 && c.kvHeads === 8 && c.headDim === 128, 'dims');
    assert(c.qkNorm && !c.tied && c.vocab === 151669 && c.rotaryDim === 128 && c.ropeTheta === 1000000 && c.eps === 1e-6, 'flags');
    assert(r.info.quantTypes.Q1_0 === 3, 'quant histogram names Q1_0: ' + JSON.stringify(r.info.quantTypes));
    const tied = await ggufToConfig(fakeFile(kv, T(4096, 151669)), async () => new Float32Array(0));
    assert(tied.cfg.tied, 'without output.weight the head is tied');
  });

  await check('Bonsai-8B YaRN (factor 4, original context 16384, theta 1e6, head_dim 128): inverse frequencies and mscale equal an independent restatement of ggml_rope_yarn', async () => {
    const kv: [string, any][] = [
      ['general.architecture', 'qwen3'], ['qwen3.block_count', 36], ['qwen3.embedding_length', 4096], ['qwen3.feed_forward_length', 12288], ['qwen3.attention.head_count', 32],
      ['qwen3.attention.head_count_kv', 8], ['qwen3.attention.key_length', 128], ['qwen3.attention.layer_norm_rms_epsilon', 1e-6], ['qwen3.rope.freq_base', 1000000], ['qwen3.context_length', 65536],
      ['qwen3.rope.scaling.type', 'yarn'], ['qwen3.rope.scaling.factor', 4], ['qwen3.rope.scaling.original_context_length', 16384],
    ];
    const c = (await ggufToConfig(fakeFile(kv, T(4096, 151669, [['output.weight', [4096, 151669], GGML.Q1_0], ['blk.0.attn_q_norm.weight', [128], GGML.F32]])), async () => new Float32Array(0))).cfg;
    // ggml-rope.c: rope_yarn_corr_dims / rope_yarn_ramp / rope_yarn, ext_factor 1, beta_fast 32, beta_slow 1, attn_factor 1
    const nd = 128, corr = (b: number) => nd * Math.log(16384 / (b * 2 * Math.PI)) / (2 * Math.log(1e6));
    const lo = Math.max(0, Math.floor(corr(32))), hi = Math.min(nd - 1, Math.ceil(corr(1)));
    assert(lo === 20 && hi === 37, `correction dims ${lo}, ${hi}`);
    let ramped = 0, interp = 0, extrap = 0;
    for (let i = 0; i < 64; i++) {
      const plain = Math.pow(1e6, -(2 * i) / nd), y = (i - lo) / Math.max(0.001, hi - lo), mix = 1 - Math.min(1, Math.max(0, y));
      const want = plain * (0.25 * (1 - mix) + mix);
      assert(Math.abs(c.invFreq[i] - want) <= 2e-7 * want, `pair ${i}: ${c.invFreq[i]} vs ${want}`);
      if (mix === 1) extrap++; else if (mix === 0) interp++; else ramped++;
    }
    assert(extrap === 21 && interp === 27 && ramped === 16, `pairs extrapolated ${extrap}, interpolated ${interp}, blended ${ramped}`);
    assert(Math.abs(c.ropeScale - (1 + 0.1 * Math.log(4))) < 1e-6 && Math.abs(c.ropeScale - 1.1386294) < 1e-6, 'mscale ' + c.ropeScale);
  });

  await check('selftest: verifyGgmlKernels covers Q1_0 (gemv store/add/swiglu, gemm, embed) and the mixed Q1_0 pairs on all three tiers', async () => {
    (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
    (globalThis as any).GPUMapMode ??= { READ: 1 };
    for (const [name, o] of [['fast-sg32-f16', { xf16: true, reduce: 'subgroup' }], ['portable-wg-f16', { xf16: true, reduce: 'workgroup' }], ['portable-wg-f32', { xf16: false, reduce: 'workgroup' }]] as const) {
      const codes: string[] = [];
      const mk = () => ({ destroy() {}, mapAsync: async () => {}, getMappedRange: () => new ArrayBuffer(1 << 16), unmap() {} });
      const dev = {
        createBuffer: mk, createShaderModule: (d: { code: string }) => { codes.push(d.code); return {}; }, createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }), createBindGroup: () => ({}),
        createCommandEncoder: () => ({ beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }), copyBufferToBuffer() {}, finish: () => ({}) }),
        queue: { writeBuffer() {}, submit() {} },
      };
      const rows = await verifyGgmlKernels(dev as any, { ...o });
      const q1 = rows.filter((r) => r.type === 'Q1_0' && !r.type2), kinds = new Set(q1.map((r) => r.kernel + ':' + r.mode));
      for (const k of ['gemv:store', 'gemv:add', 'gemv:swiglu', 'gemm:store', 'gemm:add', 'gemm:swiglu', 'embed:embed']) assert(kinds.has(k), `${name} lacks Q1_0 ${k}`);
      const mixed = new Set(rows.filter((r) => r.type2).map((r) => `${r.type}+${r.type2}`));
      for (const pr of ['Q1_0+Q4_K', 'Q4_0+Q1_0', 'Q1_0+F16', 'Q1_0+Q5_0', 'Q4_K+Q1_0']) assert(mixed.has(pr), `${name} lacks mixed ${pr}`);
      assert(codes.some((c) => c.includes('fn unitWord(u: u32) -> u32 { return (u >> 2u) * 5u; }')), `${name} compiled a Q1_0 kernel`);
    }
  });

  console.log(`\nq1-0-bonsai: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
