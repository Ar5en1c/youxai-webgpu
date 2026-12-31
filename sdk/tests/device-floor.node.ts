// SPDX-License-Identifier: Apache-2.0
// Universal WebGPU 1.0 device floor (Lane A), offline:
//   1. gguf/rowSplit.ts: whole-row slices of the real embedding / head shapes under the floor (128 MiB binding, 256 MiB buffer) and under the
//      M1's granted limits (one slice, the path every earlier build took), 64-row aligned starts, full coverage, every slice in budget.
//   2. The WGSL of every pipeline the decoder can build, on all three tiers (fast-sg32-f16, portable-wg-f16, portable-wg-f32) and for every
//      supported GGML type, with the geometry the engine picks on a floor device: at most 8 storage buffers per stage, at most 16,384 B of
//      workgroup memory, workgroup size within 256 invocations (x, y <= 256, z <= 64).
//      The fused LoRA epilogue variant of every GGUF GEMV (GgmlGemvOpts.lora) is swept the same way.
//   3. A coverage guard: every WGSL generator engine.ts names is in the sweep, so a new kernel cannot skip this check.
//   4. The sliced embedding gather kernel: [rowStart, rowEnd) in the uniform, out-of-range ids leave the column alone, a whole table is [0, rows).
//   5. Streaming loader pieces: repackInto into a dirty reused scratch equals repackForGpu for every type, in chunks; the chunked RoPE unpermute
//      equals the whole-tensor one.
import fs from 'node:fs';
import path from 'node:path';
import { planRowSplit, ROW_SPLIT_ALIGN, WEBGPU_FLOOR_LIMITS } from '../../src/decoder/gguf/rowSplit';
import { GPU_QUANTS, gpuRowWords, repackForGpu, repackInto, gpuBytesOf, storedAsIs } from '../../src/decoder/gguf/dequant';
import { GGML, GGML_TYPES, rowBytes } from '../../src/decoder/gguf/reader';
import { unpermuteRopeRows } from '../../src/decoder/gguf/load';
import { ggmlQ4McWgsl, ggmlGemvWgsl, ggmlQ2McWgsl, ggmlQ4FastWgsl, ggmlK1Wgsl, ggmlKMcWgsl, isTwoBitGpuType, isKMcGpuType, ggmlBiasWgsl, ggmlEmbedWgsl, ggmlEmbedParams, GGML_GEMV_MAX_C, type GgmlMode } from '../../src/decoder/gguf/wgsl';
import { ggmlGemmWgsl } from '../../src/decoder/gguf/gemm';
import { ggmlBlkWgsl, GGML_BLK_FULL, GGML_BLK_SHORT } from '../../src/decoder/gguf/gemmBlk';
import { hadamardWgsl, hadamardStages, HADAMARD_MAX_BLOCK } from '../../src/decoder/gguf/hadamard';
import { wordWgsl } from '../../src/decoder/kernels/gemvMulti';
import { word8Wgsl } from '../../src/decoder/kernels/gemv8';
import { gemvWgsl } from '../../src/decoder/kernels/gemv';
import { gemmWgsl, CAST_F16_WGSL, GEMM_DEFAULT, type GemmOpts } from '../../src/decoder/kernels/gemm';
import { attnDecodeWgsl, ATTN_MERGE_WGSL } from '../../src/decoder/kernels/attention';
import { attnPrefillWgsl, attnPrefillStorageBytes, ATTN_PREFILL_DEFAULT } from '../../src/decoder/kernels/attnPrefill';
import { attnTileWgsl, attnTileStorageBytes } from '../../src/decoder/kernels/attnTile';
import { attn256PrologueWgsl, attn256DecodeWgsl, attn256MergeWgsl, attn256PrefillWgsl, attn256PrefillStorageBytes } from '../../src/decoder/kernels/attn256';
import { deltaPrepWgsl, deltaRecWgsl, deltaGnormWgsl, deltaChunkPrepWgsl, deltaChunkRecWgsl } from '../../src/decoder/kernels/deltanet';
import { COPY_ROW_WGSL, EMBED_WGSL, prologueWgsl, ARGMAX_PARTIAL_WGSL, ARGMAX_FINAL_WGSL, REP_PENALTY_WGSL } from '../../src/decoder/kernels/misc';
import { attnImportanceWgsl, gatherRowsWgsl, LOGIT_MASK_WGSL } from '../../src/decoder/kernels/prune';
import { mtpFuseWgsl, MTP_GATHER_WGSL, MTP_MAP_WGSL, mtpPickWgsl, mtpPickColWgsl, mtpPosWgsl } from '../../src/decoder/kernels/mtp';
import { draftRowsHistWgsl, draftRowsCutWgsl, draftRowsWriteWgsl } from '../../src/decoder/kernels/draftRows';
import { SPEC, specBeginWgsl, specIdsWgsl, specAcceptWgsl, specCommitWgsl } from '../../src/decoder/kernels/specResident';
import { loraDownWgsl, loraUpWgsl, loraSiluMulWgsl, loraTm, loraRj } from '../../src/decoder/lora';
import { EAGLE_WGSL_KERNELS } from '../../src/neuralDraft';

let passed = 0, failed = 0;
const assert = (c: unknown, m: string): void => { if (!c) throw new Error(m); };
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}

const F = WEBGPU_FLOOR_LIMITS;
const M1 = { maxStorageBufferBindingSize: 4_294_967_292, maxBufferSize: 4_294_967_296 };

// ------------------------------------------------------------------------------------------------ WGSL static limits
const strip = (w: string) => w.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
const SCALAR: Record<string, number> = { f32: 4, u32: 4, i32: 4, f16: 2, bool: 4 };
/** Size and array stride (WGSL alignment rules) of a workgroup variable's type. */
function typeSize(t: string): { size: number; stride: number } {
  t = t.replace(/\s+/g, '');
  if (t in SCALAR) return { size: SCALAR[t], stride: SCALAR[t] };
  let m = /^vec([234])<(\w+)>$/.exec(t);
  if (m) { const n = Number(m[1]), s = SCALAR[m[2]]; if (!s) throw Error('unknown vector element ' + t); const size = n * s, align = (n === 2 ? 2 : 4) * s; return { size, stride: Math.ceil(size / align) * align }; }
  m = /^atomic<(\w+)>$/.exec(t);
  if (m) return { size: 4, stride: 4 };
  m = /^array<(.+),(\d+)u?>$/.exec(t);
  if (m) { const e = typeSize(m[1]); return { size: e.stride * Number(m[2]), stride: e.stride * Number(m[2]) }; }
  throw Error('unknown workgroup type ' + t);
}
function workgroupBytes(wgsl: string): number {
  let total = 0;
  for (const m of strip(wgsl).matchAll(/var<workgroup>\s*\w+\s*:\s*([^;]+);/g)) total += typeSize(m[1]).size;
  return total;
}
const storageBuffers = (wgsl: string) => (strip(wgsl).match(/var<storage\b/g) ?? []).length;
function workgroupSize(wgsl: string): number[] {
  const m = /@workgroup_size\(\s*([^)]+)\)/.exec(strip(wgsl));
  if (!m) throw Error('no @workgroup_size');
  const dims = m[1].split(',').map((s) => s.trim()).filter(Boolean).map((s) => Number(s.replace(/u$/, '')));
  if (dims.some((d) => !Number.isInteger(d))) throw Error('non-literal workgroup size ' + m[1]);
  return [dims[0], dims[1] ?? 1, dims[2] ?? 1];
}
interface Built { name: string; wgsl: string }
function floorViolations(list: Built[]): string[] {
  const bad: string[] = [];
  for (const { name, wgsl } of list) {
    let dims: number[];
    try { dims = workgroupSize(wgsl); } catch (e) { bad.push(`${name}: ${String(e)}`); continue; }
    const sb = storageBuffers(wgsl), wb = workgroupBytes(wgsl), [x, y, z] = dims;
    if (sb > F.maxStorageBuffersPerShaderStage) bad.push(`${name}: ${sb} storage buffers`);
    if (wb > F.maxComputeWorkgroupStorageSize) bad.push(`${name}: ${wb} B workgroup memory`);
    if (x * y * z > F.maxComputeInvocationsPerWorkgroup || x > 256 || y > 256 || z > 64) bad.push(`${name}: workgroup ${x}x${y}x${z}`);
  }
  return bad;
}

const TIERS = [
  { name: 'fast-sg32-f16', f16: true, reduce: 'subgroup' as const },
  { name: 'portable-wg-f16', f16: true, reduce: 'workgroup' as const },
  { name: 'portable-wg-f32', f16: false, reduce: 'workgroup' as const },
];
const TYPES = Object.values(GPU_QUANTS).map((q) => q.id);
const MODES: GgmlMode[] = ['store', 'add', 'swiglu'];
// Engine-private shaders (engine.ts constants that are not exported): read from the source text, they have no interpolation.
const ENGINE_SRC = fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? path.join(process.cwd(), 'sdk/tests'), '../../src/decoder/engine.ts'), 'utf8');
function engineConst(name: string): string {
  const m = new RegExp(`const ${name} = /\\* wgsl \\*/ \`([\\s\\S]*?)\`;`).exec(ENGINE_SRC);
  if (!m) throw Error(`engine.ts has no WGSL constant ${name}`);
  if (m[1].includes('${')) throw Error(`${name} has an interpolation`);
  return m[1];
}

/** Floor picks, as engine.ts makes them from device.limits (16,384 B workgroup storage, 256 invocations). */
function floorAttn256Geom(reduce: 'subgroup' | 'workgroup'): { BQ: number; BK: number } {
  for (const [BQ, BK] of [[8, 32], [8, 16], [4, 16]] as [number, number][]) if (attn256PrefillStorageBytes(BK, reduce, BQ) <= F.maxComputeWorkgroupStorageSize) return { BQ, BK };
  throw Error('no attn256 prefill geometry fits the floor');
}
function floorPrefillBq(D: number, G: number, reduce: 'subgroup' | 'workgroup'): number {
  for (let bq = ATTN_PREFILL_DEFAULT.BQ; bq >= 1; bq--) {
    if ((bq * G) % 4) continue;
    if (attnPrefillStorageBytes(D, G, bq, ATTN_PREFILL_DEFAULT.BK, reduce) <= F.maxComputeWorkgroupStorageSize) return bq;
  }
  throw Error(`no prefill block fits the floor (D ${D} G ${G} ${reduce})`);
}
const tileFitsFloor = (D: number, G: number, f16: boolean, reduce: 'subgroup' | 'workgroup') => f16 && attnTileStorageBytes(D, G, reduce) <= F.maxComputeWorkgroupStorageSize;

/** Every pipeline the decoder builds, per tier, with the floor geometry. `names` collects the generator identifiers swept. */
function buildAll(names: Set<string>): Built[] {
  const out: Built[] = [];
  const add = (gen: string, name: string, f: () => string) => { names.add(gen); out.push({ name: `${gen} ${name}`, wgsl: f() }); };
  // engine-private
  add('SUBGROUP_SELFTEST_WGSL', '', () => engineConst('SUBGROUP_SELFTEST_WGSL'));
  add('FEAT_F16_TO_F32_WGSL', '', () => engineConst('FEAT_F16_TO_F32_WGSL'));
  add('FEAT_F32_COPY_WGSL', '', () => engineConst('FEAT_F32_COPY_WGSL'));
  // tier independent
  for (const [n, w] of [['COPY_ROW_WGSL', COPY_ROW_WGSL], ['EMBED_WGSL', EMBED_WGSL], ['ARGMAX_PARTIAL_WGSL', ARGMAX_PARTIAL_WGSL], ['ARGMAX_FINAL_WGSL', ARGMAX_FINAL_WGSL],
    ['REP_PENALTY_WGSL', REP_PENALTY_WGSL], ['LOGIT_MASK_WGSL', LOGIT_MASK_WGSL], ['MTP_GATHER_WGSL', MTP_GATHER_WGSL], ['MTP_MAP_WGSL', MTP_MAP_WGSL]] as [string, string][]) add(n, '', () => w);
  add('ggmlBiasWgsl', '', ggmlBiasWgsl);
  add('gatherRowsWgsl', '', gatherRowsWgsl);
  add('deltaChunkPrepWgsl', '', deltaChunkPrepWgsl);
  for (const H of [1024, 2048, 2560, 4096]) add('mtpPickWgsl', `H${H}`, () => mtpPickWgsl(H, SPEC.FEAT));
  for (let K = 1; K <= 7; K++) add('mtpPosWgsl', `K${K}`, () => mtpPosWgsl(K, SPEC.POS, SPEC.FEAT));
  // Wave 2B, the GGUF MTP layer's sync pass: the kept column alone runs attention, o and the MLP
  for (let K = 1; K <= 7; K++) add('mtpPosWgsl', `K${K}-pick`, () => mtpPosWgsl(K, SPEC.POS, SPEC.FEAT, true));
  // guided MTP draft rows: up to a million ids, every number of end ids
  for (const [vocab, rows] of [[65_536, 12_288], [151_936, 12_288], [248_320, 12_288], [248_320, 65_536], [1_048_576, 12_288]]) for (let n = 0; n <= 4; n++) {
    const c = { vocab, rows, core: 4096, eos: Array.from({ length: n }, (_, i) => vocab - 9 * (i + 1)) }, N = `v${vocab} n${rows} e${n}`;
    add('draftRowsHistWgsl', N, () => draftRowsHistWgsl(c, SPEC.FEAT, SPEC.LAST)); add('draftRowsCutWgsl', N, () => draftRowsCutWgsl(c)); add('draftRowsWriteWgsl', N, () => draftRowsWriteWgsl(c, SPEC.FEAT, SPEC.LAST));
  }
  for (const [H, qd] of [[1024, 2048], [2048, 2048], [2560, 4096], [4096, 4096]]) add('mtpPickColWgsl', `H${H}-q${qd}`, () => mtpPickColWgsl(H, qd, SPEC.FEAT));
  for (let K = 1; K <= 7; K++) for (const hidden of [1024, 2048, 2560]) {
    const cfg = { C: K + 1, K, vocab: 248_320, eos: [248_044, 248_046], hidden };
    add('specBeginWgsl', `K${K} h${hidden}`, () => specBeginWgsl(cfg)); add('specIdsWgsl', `K${K}`, () => specIdsWgsl(cfg)); add('specAcceptWgsl', `K${K}`, () => specAcceptWgsl(cfg));
  }
  for (const v of [1, 2, 4, 64, 128, 256, 512, 640, 1024]) add('specCommitWgsl', `v${v}`, () => specCommitWgsl(v));
  for (const t of TYPES) add('ggmlEmbedWgsl', GPU_QUANTS[t].name, () => ggmlEmbedWgsl(t));
  for (const k of EAGLE_WGSL_KERNELS) for (const variant of ['subgroup', 'workgroup'] as const) for (const b of k.builds) add('EAGLE_WGSL_KERNELS', `${k.name} ${variant} ${JSON.stringify(b)}`, () => k.wgslFor(variant, b));
  for (const tier of TIERS) {
    const { f16, reduce } = tier, T = tier.name;
    // GGUF GEMV: every type, every C, every mode, every second (up) type of a mixed gate | up pair
    // C runs to GGML_GEMV_MAX_C (16, the Wave 2A verify limit; the Q2 word-fold family on the fast tier); mixed gate | up pairs to 8
    for (const type of TYPES) for (let C = 1; C <= GGML_GEMV_MAX_C; C++) for (const mode of MODES) {
      const type2s = mode === 'swiglu' && C <= 8 ? [undefined, ...TYPES.filter((x) => x !== type)] : [undefined];
      for (const type2 of type2s) {
        add('ggmlGemvWgsl', `${T} ${GPU_QUANTS[type].name}${type2 !== undefined ? '+' + GPU_QUANTS[type2].name : ''} C${C} ${mode}`,
          () => ggmlGemvWgsl({ type, type2, C, mode, xf16: f16, out16: f16 && mode === 'swiglu', reduce }));
        // the fused LoRA epilogue variant of the same GEMV (Lane B): 3 more bindings (B, h storage; the site table as a uniform)
        add('ggmlGemvWgsl', `${T} ${GPU_QUANTS[type].name}${type2 !== undefined ? '+' + GPU_QUANTS[type2].name : ''} C${C} ${mode} lora`,
          () => ggmlGemvWgsl({ type, type2, C, mode, xf16: f16, out16: f16 && mode === 'swiglu', reduce, lora: { nd: mode === 'swiglu' ? 2 : 1 } }));
      }
    }
    // the row-mapped draft head: one more storage buffer than the plain store GEMV, every type; the 2-bit types also with their wide C = 1 kernel
    for (const type of TYPES) for (const q2FastC1 of isTwoBitGpuType(type) ? [false, true] : [false]) add('ggmlGemvWgsl', `${T} ${GPU_QUANTS[type].name} C1 store map${q2FastC1 ? ' wide' : ''}`,
      () => ggmlGemvWgsl({ type, C: 1, mode: 'store', xf16: f16, reduce, q2FastC1, rowMap: true }));
    if (reduce === 'subgroup') for (let C = 2; C <= 8; C++) for (const mode of ['store', 'add'] as const) add('ggmlQ4McWgsl', `${T} C${C} ${mode}`, () => ggmlQ4McWgsl({ C, mode }));
    // the Q2 word-fold multi-column family by name (fast-sg32-f16 only: subgroups and f16), with and without the fused LoRA epilogue
    if (reduce === 'subgroup') for (const type of TYPES.filter(isTwoBitGpuType)) for (let C = 1; C <= GGML_GEMV_MAX_C; C++) for (const mode of MODES) for (const lora of [false, true]) {
      add('ggmlQ2McWgsl', `${T} ${GPU_QUANTS[type].name} C${C} ${mode}${lora ? ' lora' : ''}`, () => ggmlQ2McWgsl({ type, C, mode, xf16: true, out16: mode === 'swiglu', reduce, ...(lora ? { lora: { nd: mode === 'swiglu' ? 2 : 1 } as const } : {}) }));
    }
    if (reduce === 'subgroup') for (const mode of MODES) for (const lora of [false, true]) {
      add('ggmlQ4FastWgsl', `${T} Q4_0 C1 ${mode}${lora ? ' lora' : ''}`, () => ggmlQ4FastWgsl({ type: GGML.Q4_0, C: 1, mode, xf16: true, out16: mode === 'swiglu', reduce, ...(lora ? { lora: { nd: mode === 'swiglu' ? 2 : 1 } as const } : {}) }));
    }
    // the coalesced K-quant family (fast-sg32-f16 only: Q4_K / Q5_K C = 1 via ggmlK1Wgsl, Q6_K C = 1 and all K-quants C >= 2 via ggmlKMcWgsl), with and without fused LoRA
    if (reduce === 'subgroup') for (const type of [GGML.Q4_K, GGML.Q5_K]) for (const mode of MODES) for (const lora of [false, true]) {
      add('ggmlK1Wgsl', `${T} ${GPU_QUANTS[type].name} C1 ${mode}${lora ? ' lora' : ''}`, () => ggmlK1Wgsl({ type, C: 1, mode, xf16: true, out16: mode === 'swiglu', reduce, ...(lora ? { lora: { nd: mode === 'swiglu' ? 2 : 1 } as const } : {}) }));
    }
    if (reduce === 'subgroup') for (const type of TYPES.filter(isKMcGpuType)) for (let C = type === GGML.Q6_K ? 1 : 2; C <= GGML_GEMV_MAX_C; C++) for (const mode of MODES) for (const lora of [false, true]) {
      add('ggmlKMcWgsl', `${T} ${GPU_QUANTS[type].name} C${C} ${mode}${lora ? ' lora' : ''}`, () => ggmlKMcWgsl({ type, C, mode, xf16: true, out16: mode === 'swiglu', reduce, ...(lora ? { lora: { nd: mode === 'swiglu' ? 2 : 1 } as const } : {}) }));
    }
    // GGUF register-blocked GEMM (prefill, f16 tiers: K-quants and 2-bit ternary types)
    if (f16) for (const type of [GGML.Q4_K, GGML.Q5_K, GGML.Q6_K, GGML.Q2_0, GGML.PQ2_0, GGML.PTQ1_0]) for (const mode of MODES) for (const geom of [GGML_BLK_FULL, GGML_BLK_SHORT]) {
      add('ggmlBlkWgsl', `${T} ${GPU_QUANTS[type].name} ${mode} tq${geom.TQ}`, () => ggmlBlkWgsl({ ...geom, type, mode, xf16: true, out16: mode === 'swiglu' }));
    }
    // GGUF GEMM (prefill): every type and mode, mixed pairs
    for (const type of TYPES) for (const mode of MODES) {
      const type2s = mode === 'swiglu' ? [undefined, ...TYPES.filter((x) => x !== type)] : [undefined];
      for (const type2 of type2s) for (const short of f16 ? [false, true] : [false]) add('ggmlGemmWgsl', `${T} ${GPU_QUANTS[type].name}${type2 !== undefined ? '+' + GPU_QUANTS[type2].name : ''} ${mode}${short ? ' t32' : ''}`,
        () => ggmlGemmWgsl({ type, type2, mode, xf16: f16, out16: f16 && mode === 'swiglu', short }));
    }
    // Hadamard rotations (block sizes the GGUF metadata may carry, power of two up to HADAMARD_MAX_BLOCK; above 512 as stage 'a' then stage 'b')
    for (let block = 2; block <= HADAMARD_MAX_BLOCK; block *= 2) for (const inverse of [false, true]) for (const perm of [false, true]) for (const io of [false, true]) {
      if (inverse && perm) continue;
      for (const stage of hadamardStages(block) === 2 ? (['a', 'b'] as const) : [undefined]) {
        add('hadamardWgsl', `${T} b${block}${stage ? ' s' + stage : ''}${inverse ? ' inv' : ''}${perm ? ' perm' : ''}${io ? ' f32io' : ''}`, () => hadamardWgsl({ block, xf16: f16, inverse, perm, inF32: io, outF32: io, stage }));
      }
    }
    // g32 GEMV (word, 8 bit word, plain), every role geometry the engine uses and every C
    for (let C = 1; C <= 8; C++) for (const [wg, R] of [[64, 2], [128, 4], [64, 4], [64, 8], [256, 4]]) for (const mode of MODES) for (const out16 of [false, true]) {
      if (out16 && mode !== 'swiglu') continue;
      add('wordWgsl', `${T} C${C} w${wg}r${R} ${mode}${out16 ? ' o16' : ''}`, () => wordWgsl({ wg, R, C, mode, out16 }, reduce, f16));
      if (mode !== 'swiglu') add('word8Wgsl', `${T} C${C} w${wg}r${R} ${mode}`, () => word8Wgsl({ wg, R, C, mode: mode as 'store' | 'add' }, reduce, f16));
    }
    // kernels/gemv.ts (imported by engine.ts, the reference single-row GEMV): its default geometry, every C and mode
    // (its f16-activation form takes a pre-normed input, so norm is the f32-activation form only)
    if (f16) for (const mode of MODES) for (const [xf16, norm] of [[true, false], [false, false], [false, true]] as [boolean, boolean][]) for (let C = 1; C <= 8; C++) {
      add('gemvWgsl', `${T} ${mode}${xf16 ? ' x16' : ''}${norm ? ' norm' : ''} C${C}`, () => gemvWgsl({ wg: 64, R: 4, C, norm, mode, xf16, out16: xf16 && mode === 'swiglu' }, reduce));
    }
    // g32 GEMM (prefill): the exact / fast / hmul presets, the 4x4 tile, and on the f32 tier the tile engine.ts picks under 16 KiB
    const blks: GemmOpts['blk'][] = f16 ? ['exact', 'fast', 'hmul', false] : [{ RQ: 1, TQ: 1, NX: 8, NY: 8, U: 4 } as any];
    for (const blk of blks) for (const mode of MODES) for (const norm of [false, true]) for (const w8 of [false, true]) {
      const o: GemmOpts = { ...GEMM_DEFAULT, blk, mode, norm, w8, out16: f16 && mode === 'swiglu' };
      if (w8 && (!blk || mode === 'swiglu')) continue;
      add('gemmWgsl', `${T} ${JSON.stringify(blk)} ${mode}${norm ? ' norm' : ''}${w8 ? ' w8' : ''}`, () => gemmWgsl(o, f16));
    }
    for (const norm of [false, true]) add('CAST_F16_WGSL', `${T}${norm ? ' norm' : ''}`, () => CAST_F16_WGSL(norm, f16));
    // attention: dense head_dim 64 / 128, every GQA group up to 16, the KV precisions (q8_0 needs shader-f16)
    const q8s = f16 ? [0, 16, 32, 64, 128] : [0];
    for (const D of [64, 128]) for (const G of [1, 2, 3, 4, 5, 6, 7, 8, 16]) for (const q8 of q8s) {
      if (q8 && q8 > D) continue;
      for (const U of [1, 2, 4, 8]) add('attnDecodeWgsl', `${T} D${D} G${G} U${U} q8g${q8}`, () => attnDecodeWgsl(D, G, U, reduce, q8, f16));
      // The tiled prefill attention is built only when it fits (engine.ts tileFits); at the floor it never does, and the general kernel runs.
      if (tileFitsFloor(D, G, f16, reduce)) add('attnTileWgsl', `${T} D${D} G${G} q8g${q8}`, () => attnTileWgsl(D, G, true, reduce, q8));
      else {
        const tw = f16 ? attnTileWgsl(D, G, true, reduce, q8) : '';
        if (f16 && workgroupBytes(tw) <= F.maxComputeWorkgroupStorageSize) throw Error(`attnTile D${D} G${G}: fits the floor but tileFits says no`);
        names.add('attnTileWgsl');
      }
      const BQ = floorPrefillBq(D, G, reduce);
      add('attnPrefillWgsl', `${T} D${D} G${G} BQ${BQ} q8g${q8}`, () => attnPrefillWgsl(D, G, BQ, ATTN_PREFILL_DEFAULT.BK, ATTN_PREFILL_DEFAULT.qGlobal, ATTN_PREFILL_DEFAULT.vGlobal, reduce, q8, f16));
      for (const qkNorm of [false, true]) for (const [rotary, rope] of [[D, true], [D / 2, true], [D, false]] as [number, boolean][]) {
        add('prologueWgsl', `${T} D${D} qk${qkNorm} r${rotary} rope${rope} q8g${q8}`, () => prologueWgsl(D, qkNorm, rotary, rope, reduce, q8, f16));
      }
    }
    for (const D of [64, 128]) for (const U of [1, 2, 4, 8]) add('ATTN_MERGE_WGSL', `${T} D${D} U${U}`, () => ATTN_MERGE_WGSL(f16, D, U));
    // head_dim 256 (Qwen3.5 / Bonsai-2 full attention)
    for (const posBuf of [false, true]) add('attn256PrologueWgsl', `${T} pos${posBuf}`, () => attn256PrologueWgsl(posBuf, f16));
    for (const U of [1, 2, 4, 8]) add('attn256DecodeWgsl', `${T} U${U}`, () => attn256DecodeWgsl(U, reduce, f16));
    add('attn256MergeWgsl', T, () => attn256MergeWgsl(f16));
    // v0.4 generateMany: the multi-stream (column map) variants of the decode kernels
    add('attn256PrologueWgsl', `${T} ms`, () => attn256PrologueWgsl(false, f16, true));
    for (const U of [1, 2, 4, 8]) add('attn256DecodeWgsl', `${T} U${U} ms`, () => attn256DecodeWgsl(U, reduce, f16, true));
    add('attn256MergeWgsl', `${T} ms`, () => attn256MergeWgsl(f16, true));
    const g256 = floorAttn256Geom(reduce);
    add('attn256PrefillWgsl', `${T} BQ${g256.BQ} BK${g256.BK}`, () => attn256PrefillWgsl(g256.BQ, reduce, f16, g256.BK));
    // Gated DeltaNet
    for (const guard of [false, true]) add('deltaPrepWgsl', `${T} guard${guard}`, () => deltaPrepWgsl(guard));
    for (const split of [false, true]) for (const guard of [false, true]) add('deltaRecWgsl', `${T} split${split} guard${guard}`, () => deltaRecWgsl(split, guard, reduce));
    add('deltaGnormWgsl', T, () => deltaGnormWgsl(f16));
    add('deltaPrepWgsl', `${T} ms`, () => deltaPrepWgsl(false, true));
    add('deltaRecWgsl', `${T} ms`, () => deltaRecWgsl(false, false, reduce, true));
    add('deltaChunkRecWgsl', T, () => deltaChunkRecWgsl(reduce));
    // pruning, MTP, LoRA
    add('attnImportanceWgsl', T, () => attnImportanceWgsl(f16));
    add('mtpFuseWgsl', T, () => mtpFuseWgsl(f16));
    for (const Tn of [1, 2, 4, 8, 64]) {
      const tm = loraTm(Tn), rj = loraRj(Tn);
      add('loraDownWgsl', `${T} T${Tn}`, () => loraDownWgsl({ f16, tm, rj }));
      for (const nd of [1, 2] as const) add('loraUpWgsl', `${T} T${Tn} nd${nd}`, () => loraUpWgsl({ f16, tm, nd }));
    }
    for (const o16 of f16 ? [false, true] : [false]) add('loraSiluMulWgsl', `${T} o16${o16}`, () => loraSiluMulWgsl(o16));
  }
  return out;
}

export async function main(): Promise<number> {
  await check('rowSplit: real embedding / head shapes at the WebGPU floor are whole-row slices, 64-row aligned, each within 128 MiB, covering every row once', () => {
    // [model, rows (vocab), GGML type, K (hidden), slices at the floor]; GPU bytes from the 1.1 table of the sprint plan
    const cases: [string, number, number, number, number, number][] = [
      ['Ternary-Bonsai-2-2B Q2_0', 248_320, GGML.Q2_0, 2048, 158_924_800, 2],
      ['Ternary-Bonsai-2-2B PTQ1_0', 248_320, GGML.PTQ1_0, 2048, 143_032_320, 2],
      ['Ternary-Bonsai-2-4B PTQ1_0', 248_320, GGML.PTQ1_0, 2560, 178_790_400, 2],
      ['Ternary-Bonsai-2-9B PTQ1_0', 248_320, GGML.PTQ1_0, 4096, 286_064_640, 3],
      ['Qwen3-1.7B Q4_K_M (Q6_K embed)', 151_936, GGML.Q6_K, 2048, 257_683_456, 2],
      ['Llama-3.2-3B Q4_K_M (Q6_K embed)', 128_256, GGML.Q6_K, 3072, 326_283_264, 3],
    ];
    for (const [name, rows, type, K, bytes, nSlices] of cases) {
      const rb = gpuRowWords(type, K) * 4;
      assert(rows * rb === bytes, `${name}: ${rows} x ${rb} = ${rows * rb}, want ${bytes}`);
      const p = planRowSplit(rows, rb, F);
      assert(p.slices.length === nSlices && !p.single, `${name}: ${p.slices.length} slices, want ${nSlices}`);
      let next = 0;
      for (const s of p.slices) {
        assert(s.row0 === next && s.row0 % ROW_SPLIT_ALIGN === 0, `${name}: slice at ${s.row0}`);
        assert(s.bytes === s.rows * rb && s.byteOffset === s.row0 * rb && s.bytes <= F.maxStorageBufferBindingSize && s.bytes <= F.maxBufferSize, `${name}: slice bytes ${s.bytes}`);
        assert((s.row0 * 4) % F.minStorageBufferOffsetAlignment === 0, `${name}: logits offset ${s.row0 * 4} not 256 B aligned`);
        next += s.rows;
      }
      assert(next === rows, `${name}: slices cover ${next} of ${rows} rows`);
      assert(p.rowsPerSlice % ROW_SPLIT_ALIGN === 0 && (p.rowsPerSlice + ROW_SPLIT_ALIGN) * rb > Math.min(F.maxStorageBufferBindingSize, F.maxBufferSize), `${name}: rowsPerSlice ${p.rowsPerSlice} is not the largest 64-row multiple`);
      const m1 = planRowSplit(rows, rb, M1);
      assert(m1.single && m1.slices.length === 1 && m1.slices[0].row0 === 0 && m1.slices[0].rows === rows, `${name}: the M1's limits must keep one buffer`);
    }
    // the > 256 MiB buffer case is cut by maxBufferSize too, a matrix that fits is untouched, and a row too wide for 64 rows is refused
    assert(planRowSplit(100, 4, F).single, 'a small matrix is one slice');
    let threw = ''; try { planRowSplit(64, 4 * 1024 * 1024, F); } catch (e) { threw = String(e); }
    assert(/do not fit/.test(threw), 'a row too large for 64 rows per binding must be refused');
    const tight = planRowSplit(10_000, 65_536, { maxStorageBufferBindingSize: 1 << 30, maxBufferSize: 64 * 65_536 + 100 });
    assert(tight.rowsPerSlice === 64 && tight.slices.length === 157, `maxBufferSize bounds the slice too (${tight.rowsPerSlice}, ${tight.slices.length})`);
  });

  const names = new Set<string>();
  let all: Built[] = [];
  await check('every pipeline generator builds with the floor geometry on all three tiers', () => { all = buildAll(names); assert(all.length > 10_000, `${all.length} builds`); });
  await check(`every decoder pipeline (${all.length} WGSL builds, 3 tiers, ${TYPES.length} GGML types) fits the WebGPU 1.0 floor: <= 8 storage buffers, <= 16,384 B workgroup memory, <= 256 invocations`, () => {
    const bad = floorViolations(all);
    assert(bad.length === 0, `${bad.length} violations:\n       ${bad.slice(0, 20).join('\n       ')}`);
    const maxSb = Math.max(...all.map((b) => storageBuffers(b.wgsl))), maxWb = Math.max(...all.map((b) => workgroupBytes(b.wgsl)));
    console.log(`       max storage buffers ${maxSb}, max workgroup bytes ${maxWb}`);
    assert(maxSb >= 7 && maxWb >= 12_000, 'the sweep must reach the heaviest kernels (attn256 prologue, f32 GEMM tile)');
  });

  await check('the analyzer catches what the floor refuses: attn256 prefill BK 32 (21,248 B) and the f32 r1t2x16y8 GEMM tile (24,576 B) exceed 16 KiB', () => {
    const bk32 = attn256PrefillWgsl(8, 'subgroup', true, 32);
    assert(workgroupBytes(bk32) === attn256PrefillStorageBytes(32, 'subgroup', 8) && workgroupBytes(bk32) > 16_384, `attn256 BK32 ${workgroupBytes(bk32)} B`);
    const g = gemmWgsl({ ...GEMM_DEFAULT, blk: { RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4 } as any, mode: 'swiglu', norm: false }, false);
    assert(workgroupBytes(g) === 24_576, `f32 big tile ${workgroupBytes(g)} B`);
    assert(floorViolations([{ name: 'x', wgsl: bk32 }]).length === 1, 'the floor check flags BK 32');
  });

  await check('coverage: every WGSL generator engine.ts uses is in the sweep', () => {
    const used = new Set<string>();
    for (const m of ENGINE_SRC.matchAll(/\b([A-Za-z0-9]+Wgsl|[A-Z0-9_]+_WGSL)\b/g)) used.add(m[1]);
    // names that are not pipelines: none today; the drafter kernels come from neuralDraft.ts (EAGLE_WGSL_KERNELS)
    const missing = [...used].filter((n) => !names.has(n));
    assert(missing.length === 0, `not swept: ${missing.join(', ')}`);
    console.log(`       ${used.size} generators named in engine.ts, ${names.size} swept`);
  });

  await check('sliced embedding gather: [rowStart, rowEnd) in the uniform, out-of-range ids return before any read, in-range ids read id - rowStart', () => {
    for (const t of TYPES) {
      const w = strip(ggmlEmbedWgsl(t));
      assert(/rowStart: u32, rowEnd: u32/.test(w), `${GPU_QUANTS[t].name}: uniform words`);
      assert(/if \(id < params\.rowStart \|\| id >= params\.rowEnd\) \{ return; \}/.test(w), `${GPU_QUANTS[t].name}: range test`);
      assert(/\(id - params\.rowStart\) \* params\.rowWords/.test(w), `${GPU_QUANTS[t].name}: local row`);
      const body = w.slice(w.indexOf('fn main'));
      assert(body.indexOf('params.rowStart ||') < body.indexOf('uScale(') && body.indexOf('params.rowStart ||') < body.indexOf('uCodes('), `${GPU_QUANTS[t].name}: the range test precedes the first weight read`);
    }
    const u = new Uint32Array(ggmlEmbedParams(2048, 3, 2048, GGML.Q2_0, 131_072, 248_320));
    assert(u[0] === 2048 && u[1] === 3 && u[2] === gpuRowWords(GGML.Q2_0, 2048) && u[3] === 131_072 && u[4] === 248_320, 'params words');
    const whole = new Uint32Array(ggmlEmbedParams(2048, 3, 2048, GGML.Q2_0));
    assert(whole[3] === 0 && whole[4] === 0xffffffff, 'a whole table is every id');
    let threw = false; try { ggmlEmbedParams(8, 1, 64, GGML.Q2_0, 10, 10); } catch { threw = true; }
    assert(threw, 'an empty range is refused');
    // CPU mirror of the gather over two slices: every column written exactly once, by the slice that holds its id
    const rows = 300, plan = planRowSplit(rows, 64 * 4, { maxStorageBufferBindingSize: 128 * 256, maxBufferSize: 1 << 30 });
    assert(plan.slices.length === 3, 'mirror slices ' + plan.slices.length);
    const ids = [0, 127, 128, 255, 256, 299], hits = new Array(ids.length).fill(0), local: number[] = new Array(ids.length).fill(-1);
    for (const s of plan.slices) ids.forEach((id, c) => { if (id >= s.row0 && id < s.row0 + s.rows) { hits[c]++; local[c] = id - s.row0; } });
    assert(hits.every((h) => h === 1) && local.join() === '0,127,0,127,0,43', 'mirror: ' + hits.join() + ' / ' + local.join());
  });

  await check('streaming repack: repackInto into one dirty reused scratch, in row chunks, equals repackForGpu for every type; pad bytes are zero', () => {
    let rnd = 12345;
    const rand = () => { rnd = (Math.imul(rnd, 1103515245) + 12345) >>> 0; return rnd >>> 24; };
    const scratch = new Uint8Array(1 << 16).fill(0xa5); // dirty on purpose: stale bytes must never leak into pad words
    for (const t of TYPES) {
      const q = GPU_QUANTS[t], ti = GGML_TYPES[t], K = Math.max(256, q.blockElems * 2), rows = 12;
      const rb = rowBytes(t, K), raw = new Uint8Array(rb * rows);
      for (let i = 0; i < raw.length; i++) raw[i] = rand();
      const want = repackForGpu(t, raw);
      assert(want.length === gpuRowWords(t, K) * 4 * rows && gpuBytesOf(t, raw.length) === want.length, `${q.name}: gpu bytes`);
      const got = new Uint8Array(want.length);
      for (const chunkRows of [1, 5, 12]) {
        scratch.fill(0xa5);
        for (let r = 0; r < rows; r += chunkRows) {
          const n = Math.min(chunkRows, rows - r), v = repackInto(t, raw.subarray(r * rb, (r + n) * rb), scratch);
          got.set(v, r * gpuRowWords(t, K) * 4);
        }
        assert(Buffer.compare(Buffer.from(got), Buffer.from(want)) === 0, `${q.name}: chunks of ${chunkRows} rows differ from repackForGpu (${ti.name})`);
      }
      if (storedAsIs(t)) assert(repackInto(t, raw, scratch) === raw, `${q.name}: an as-is type returns the raw bytes without a copy`);
    }
  });

  await check('streaming RoPE unpermute: whole heads per chunk into a reused scratch equal the whole-tensor unpermute', () => {
    for (const t of [GGML.Q4_K, GGML.Q6_K, GGML.Q8_0, GGML.F16]) {
      const K = 256, heads = 6, hd = 64, rows = heads * hd, rb = rowBytes(t, K), raw = new Uint8Array(rows * rb);
      for (let i = 0; i < raw.length; i++) raw[i] = (i * 2654435761) >>> 24;
      const want = unpermuteRopeRows(raw, t, K, rows, heads);
      const sc = new Uint8Array(4 * hd * rb).fill(7), got = new Uint8Array(raw.length);
      for (const headsPerChunk of [1, 2, 4]) {
        for (let r = 0; r < rows; r += headsPerChunk * hd) {
          const n = Math.min(headsPerChunk * hd, rows - r);
          got.set(unpermuteRopeRows(raw.subarray(r * rb, (r + n) * rb), t, K, n, n / hd, sc), r * rb);
        }
        assert(Buffer.compare(Buffer.from(got), Buffer.from(want)) === 0, `type ${t}: ${headsPerChunk} heads per chunk`);
      }
    }
  });

  console.log(`\ndevice-floor: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
