// SPDX-License-Identifier: Apache-2.0
// A config-driven Llama-style decoder (Qwen3 first) on WebGPU over purrview-g32 weights.
//
// Per layer (C token columns at positions pos0 .. pos0 + C - 1):
//   qkv   = W_qkv . rmsnorm(x)                       g32 GEMV/GEMM, norm fused
//   q, K, V cache <- QK-norm + RoPE (+ f16 store)     prologue
//   attn  = GQA attention over the cache             split chunks + merge
//   x    += W_o . attn                               residual fused
//   h     = silu(W_g . n) * (W_u . n), n = rmsnorm(x) one GEMV/GEMM, norm and SwiGLU fused
//   x    += W_down . h                               residual fused
// then logits = W_embed . rmsnorm(x_last) (tied head) and a two-stage argmax that writes the next
// token id straight into the embedding gather's id buffer.
import { readConfig, type ModelConfig } from './config';
import { DEFAULT_MAX_CONTEXT } from './kv';
import { BpeTokenizer, type ChatMessage, type ChatOptions } from './tokenizer';
import { CumulativeJsonStop } from '../jsonStop';
import { gemvWgsl, gemvDispatch, gemvParams, gemvName, type GemvOpts, type GemvMode } from './kernels/gemv';
import { wordWgsl, wordName, multiDispatch, type WordOpts } from './kernels/gemvMulti';
import { COPY_ROW_WGSL, EMBED_WGSL, prologueWgsl, ARGMAX_PARTIAL_WGSL, ARGMAX_FINAL_WGSL, ARGMAX_PER, ARGMAX_NAN_SENTINEL, REP_PENALTY_WGSL, REP_RING, type ReduceMode } from './kernels/misc';
import {
  EngineError, noWebGpuError, noAdapterError, deviceLostError, outOfMemoryError, bufferLimitError,
  workgroupLimitError, selfTestFailedError, nanOutputError, gpuTimeoutError, contextExceededError, assertFiniteFloat32,
} from './errors';
import { ArrayItemCap, findTailCycle, tailCycleExtent, repairTruncatedJson, stripLeadingFence } from '../jsonLoop';
import { attnDecodeWgsl, ATTN_MERGE_WGSL, partStride } from './kernels/attention';
import { word8Name, word8Wgsl, word8Dispatch, type Word8Opts } from './kernels/gemv8';
import { gemmWgsl, gemmName, gemmDispatch, gemmParams, GEMM_DEFAULT, type GemmOpts, CAST_F16_WGSL } from './kernels/gemm';
import { attnPrefillWgsl, attnPrefillStorageBytes, ATTN_PREFILL_DEFAULT } from './kernels/attnPrefill';
import { attnTileWgsl, attnTileTokens, attnTileStorageBytes } from './kernels/attnTile';
import { deltaPrepWgsl, deltaRecWgsl, deltaGnormWgsl, deltaPrepParams, deltaRecParams, deltaGnormParams, deltaProjStride, deltaConvCh, deltaStateWords, MS_MAX_COLS } from './kernels/deltanet';
import { hadamardWgsl, hadamardName, hadamardParams, hadamardGrid, hadamardStages, signOffset, type GdnPerm, type HadamardMeta, type HadamardKernelOpts } from './gguf/hadamard';
import { attn256PrologueWgsl, attn256DecodeWgsl, attn256MergeWgsl, attn256PrefillWgsl, attn256PrefillStorageBytes, a256QkvRows } from './kernels/attn256';
import { attnImportanceWgsl, gatherRowsWgsl, gatherParams, LOGIT_MASK_WGSL, choosePrunedPositions, jsonReplyState } from './kernels/prune';
import { applyScoreHead, type LinearScoreHead } from './scoreHead';
import { ggmlBiasWgsl, ggmlQ4McWgsl, Q4_MC, q2McEligible, q2McGroups, kMcEligible, isKMcGpuType, ggmlGemvWgsl, ggmlGemvName, ggmlGemvGrid, ggmlGemvRowTile, ggmlGemvParams, ggmlEmbedWgsl, ggmlEmbedParams, ggmlLoraTable, isTwoBitGpuType, GGML_GEMV_MAX_C, type GgmlGemvOpts, type GgmlMode } from './gguf/wgsl';
import { runFastGgmlSelfTest, type FastGgmlCase, type FastGgmlBlkCase } from './gguf/selftest';
import { loadGgufModel, loadGgufMtpSideLoad, checkMtpSideLoadFits, coalescingReader, resolveCoalesceConfig, unpermuteRopeRows, denseLayerTensors, STREAM_CHUNK, type GgufLoadOptions, type GgufModel, type GgufMtpSideLoad, type GgufTensorReader } from './gguf/load';
import { normalizeCacheOption, resolveMtpCacheOption } from './gguf/opfsCache';
import { GGML } from './gguf/reader';
import { gpuQuant, gpuRowWords, GPU_QUANTS, repackInto } from './gguf/dequant';
import { planRowSplit, WEBGPU_FLOOR_LIMITS } from './gguf/rowSplit';
import { ggmlGemmWgsl, ggmlGemmName, ggmlGemmGrid, ggmlGemmShort, type GgmlGemmOpts } from './gguf/gemm';
import { ggmlBlkWgsl, ggmlBlkName, ggmlBlkGrid, ggmlBlkPlan, ggmlBlkSharedBytes, GGML_BLK_FULL, GGML_BLK_SHORT, type GgmlBlkOpts } from './gguf/gemmBlk';
import { rowBytes as ggufRowBytes, type GgufSource, type GgufTensorInfo, type GgufFile } from './gguf/reader';
import { SPEC, SPEC_SLOT_BYTES, specSlots, specBeginWgsl, specIdsWgsl, specAcceptWgsl, specCommitWgsl, specReadBatch, type SpecConfig } from './kernels/specResident';
import { createNeuralDrafter, type EagleModel, type GpuNeuralDrafter, type NeuralDrafterOptions } from '../neuralDraft';
import {
  resolveLoraSource, loraKey, loraStats, packLoraWeights, loraDownWgsl, loraUpWgsl, loraSiluMulWgsl, loraDownParams, loraUpParams, loraDownGrid, loraUpGrid, loraName, loraLayerModules, loraModuleDims, isDeltaLayer, loraTm, loraRj, loraToEngineOrder, buildLoraSitePack,
  planLoraColumnGroups, type LoraSource, type LoraAdapterData, type LoraPair,
} from './lora';
import {
  PrefixStateError, prefixPayloadParts, prefixPayloadBytes, encodePrefixState, decodePrefixState, validatePrefixState, sha256, hex,
  type PrefixStateLayout,
} from './prefixState';
import {
  findStop, splitSharedPrefix, fieldQuestion, fieldStops, assembleFields, checkFields, planForkPacks, forkColumnAlign,
  type ForkPack, type GenerateManyStream, type GenerateManyOptions, type GenerateManyResult, type GenerateManyStreamResult, type GenerateManyMetrics, type GenerateManyFinish,
  type FieldSpec, type GenerateFieldsResult,
} from './generateMany';
import { mtpFuseWgsl, MTP_GATHER_WGSL, MTP_MAP_WGSL, mtpPickWgsl, mtpPickColWgsl, mtpPosWgsl } from './kernels/mtp';
import { draftRowsHistWgsl, draftRowsCutWgsl, draftRowsWriteWgsl, draftRowsChunks, draftRowsScratch, type DraftRowsConfig } from './kernels/draftRows';
import { decodeMtpModel, mtpChunkRows, mtpRowPasses, mtpTailNeeded, MtpRowTracker, MtpAutoDraft, mtpDeviceProfile, isAppleAdapter, isNvidiaAdapter, MTP_DEFAULT_HOT } from './mtpModel';
import {
  resolveKvQuant, resolveKvQuantGroup, resolveKvQuantF16Layers, normalizeKvQuantF16Layers, decoderLayerKvGroups, decoderKvHeadRowBytes, KV_Q8_GROUP,
  type DecoderKvQuant, type DecoderKvQuantGroup,
} from './kvQuant';
import {
  PrefixKvCache, createPrefixKvLayout, DEFAULT_PREFIX_MIN_TOKENS,
  type PrefixCacheStats, type PrefixGpuBuffer, type PrefixGpuDevice, type PrefixKvCacheOptions, type PrefixKvCopy, type PrefixKvCopyBackend,
  type PrefixKvLayout, type PrefixSaveOptions, type PrefixSaveResult,
} from '../prefixCache';

/** Exact GPU bytes the engine holds, by purpose. `totalLiveBytes` is their sum; `peakLiveBytes` its high-water mark.
 * Transient staging buffers (prompt id uploads, one-shot readbacks) are not counted. Zero after `dispose()`. */
export interface DecoderVramReport {
  /** Quantized weights, scales, norms (embedding and a tied head count once). */
  weightBytes: number;
  /** Live K and V caches (a hybrid model's: the full-attention layers' f16 K / V plus every DeltaNet layer's f32 state and conv ring): f16 is layers * 2 * kvHeads * maxContext * headDim * 2; with `kvQuant: 'q8_0'` it is
   * layers * 2 * kvHeads * maxContext * (headDim / 4 + scale words) * 4 (see kvQuant.ts). */
  kvBytes: number;
  /** Scratch and activation slots, the RoPE table, readback buffers and the uniform arena. */
  activationBytes: number;
  /** Prefix cache snapshots (compact, K then V per layer). */
  prefixCacheBytes: number;
  totalLiveBytes: number;
  peakLiveBytes: number;
}

export type DecoderVramCategory = 'weight' | 'kv' | 'activation' | 'prefix';

/** Running totals of the engine's buffer allocations. Pure bookkeeping, no GPU. */
export class DecoderVramTracker {
  private bytes: Record<DecoderVramCategory, number> = { weight: 0, kv: 0, activation: 0, prefix: 0 };
  private peak = 0;
  private total(): number { return this.bytes.weight + this.bytes.kv + this.bytes.activation + this.bytes.prefix; }
  add(category: DecoderVramCategory, bytes: number): void {
    this.bytes[category] += bytes;
    const t = this.total();
    if (t > this.peak) this.peak = t;
  }
  sub(category: DecoderVramCategory, bytes: number): void { this.bytes[category] = Math.max(0, this.bytes[category] - bytes); }
  reset(): void { this.bytes = { weight: 0, kv: 0, activation: 0, prefix: 0 }; this.peak = 0; }
  report(): DecoderVramReport {
    const total = this.total();
    return { weightBytes: this.bytes.weight, kvBytes: this.bytes.kv, activationBytes: this.bytes.activation, prefixCacheBytes: this.bytes.prefix,
      totalLiveBytes: total, peakLiveBytes: Math.max(this.peak, total) };
  }
}

type KvShape = { layers: number; kvHeads: number; headDim: number };

/** Bytes of one position's K row (also V's) of one layer: kvHeads head rows, each headDim f16 values (the
 * default) or, with `kvQuant: 'q8_0'`, headDim / 4 code words and one f32 scale word. */
export function decoderKvRowBytes(c: Pick<KvShape, 'kvHeads' | 'headDim'>, kvQuant: DecoderKvQuant = 'f16', group = KV_Q8_GROUP): number {
  return c.kvHeads * decoderKvHeadRowBytes(c.headDim, kvQuant, group);
}

/** Bytes of one position's K row of each layer: f16 by default, q8_0 with `kvQuant`, f16 again for the `f16Layers` of a q8_0 cache. */
function layerKvRowBytes(c: KvShape, kvQuant: DecoderKvQuant, group: number, f16Layers: readonly number[]): number[] {
  const f16Row = decoderKvRowBytes(c, 'f16', group), q8Row = kvQuant === 'q8_0' ? decoderKvRowBytes(c, 'q8_0', group) : f16Row;
  const keep = new Set(f16Layers);
  return Array.from({ length: c.layers }, (_, l) => (keep.has(l) ? f16Row : q8Row));
}

/** Bytes of the live K and V caches of every layer (f16 by default, q8_0 with `kvQuant`, the `f16Layers` of a q8_0 cache stay f16). */
export function decoderKvBytes(c: KvShape, maxContext: number, kvQuant: DecoderKvQuant = 'f16', group = KV_Q8_GROUP, f16Layers: readonly number[] = []): number {
  return layerKvRowBytes(c, kvQuant, group, f16Layers).reduce((a, r) => a + 2 * r * maxContext, 0);
}

/** The prefix cache's view of the decoder's live KV: one row width per layer. */
export function decoderPrefixLayout(c: KvShape, maxContext: number, kvQuant: DecoderKvQuant = 'f16', group = KV_Q8_GROUP, f16Layers: readonly number[] = []): PrefixKvLayout {
  return createPrefixKvLayout(maxContext, layerKvRowBytes(c, kvQuant, group, f16Layers));
}

/** Sizes (bytes, 16 byte granular) of the engine's named scratch buffers for `maxCols` columns. */
export function decoderScratchBytes(c: ModelConfig, maxContext: number, maxCols: number, attnChunk = 64, actBytes = 2): Record<string, number> {
  if (c.hybrid) return hybridScratchBytes(c, maxContext, maxCols, attnChunk, actBytes);
  const C = maxCols, qd = c.heads * c.headDim, kvd = c.kvHeads * c.headDim, maxChunks = Math.ceil(maxContext / attnChunk);
  const raw: Record<string, number> = {
    x: C * c.hidden * 4, qkv: C * (qd + 2 * kvd) * 4, q: C * qd * 4, attn: C * qd * 4, h: C * c.intermediate * 4,
    logits: 8 * c.vocab * 4, ids: C * 4, part: PREFILL_GEMV_COLS * c.heads * maxChunks * partStride(c.headDim) * 4,
    argPart: GGML_GEMV_MAX_C * Math.ceil(c.vocab / (256 * ARGMAX_PER)) * 8,
    x16: C * Math.max(c.hidden, c.intermediate, qd) * actBytes, a16: C * qd * actBytes, h16: C * c.intermediate * actBytes,
  };
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(raw)) out[k] = Math.max(16, Math.ceil(v / 16) * 16);
  return out;
}

/**
 * Qwen3.5 (`qwen3_5_text`) scratch for `maxCols` columns. `proj` holds the DeltaNet in-projection rows (q | k | v | z | b | a = 8,224 f32 a token) or the
 * full-attention rows ([q | gate] per head, k, v = 5,120); `q` and `gate` the attention prologue's outputs; `part` the flash-decode partials of the one
 * decode column. Only the C = 1 decode step and the f16/f32 GEMM chunk use them; nothing here is a Llama-form buffer.
 */
export function hybridScratchBytes(c: ModelConfig, maxContext: number, maxCols: number, attnChunk = 64, actBytes = 2): Record<string, number> {
  const C = maxCols, H = c.hybrid!.deltaHeads, qd = c.heads * c.headDim, maxChunks = Math.ceil(maxContext / attnChunk);
  const raw: Record<string, number> = {
    x: C * c.hidden * 4, proj: C * Math.max(deltaProjStride(H, c.hybrid!.keyHeads ?? H), a256QkvRows(c.heads, c.kvHeads)) * 4, cv: C * 3 * H * 128 * 4, gb: C * 2 * H * 4,
    oraw: C * H * 128 * 4, q: C * qd * 4, gate: C * qd * 4, a16: C * Math.max(qd, H * 128) * actBytes, x16: C * Math.max(c.hidden, c.intermediate, qd) * actBytes,
    h16: C * c.intermediate * actBytes, logits: c.vocab * 4, ids: C * 4, argPart: GGML_GEMV_MAX_C * Math.ceil(c.vocab / (256 * ARGMAX_PER)) * 8, part: c.heads * maxChunks * 65 * 16,
  };
  // Hadamard-folded GGUFs (ternary Bonsai-2) rotate every matmul input (and f32 latent embeddings) into this buffer first.
  if (c.rotBlock) raw.xrot = C * Math.max(c.hidden * 4, Math.max(c.hidden, c.intermediate, qd, H * 128) * actBytes);
  // A block over 512 (Ternary-Bonsai-2-9B: 4096) runs as two dispatches through an f32 scratch of K floats a row (gguf/hadamard.ts HADAMARD_STAGE_BLOCK).
  if (c.rotBlock && hadamardStages(c.rotBlock) === 2) raw.xwht = C * Math.max(c.hidden, c.intermediate, qd, H * 128) * 4;
  const out: Record<string, number> = {};
  for (const [k, v] of Object.entries(raw)) out[k] = Math.max(16, Math.ceil(v / 16) * 16);
  return out;
}

/** Bytes of the Gated DeltaNet recurrent state of one layer (f32 [heads][128][128]) and of its conv ring (f32 [3][3 * heads * 128]). */
export const deltaLayerStateBytes = (c: ModelConfig): { state: number; conv: number } => ({ state: deltaStateWords(c.hybrid!.deltaHeads) * 4, conv: 3 * deltaConvCh(c.hybrid!.deltaHeads, c.hybrid!.keyHeads) * 4 });
/** Bytes of the recurrent part of a prefix snapshot of a hybrid model: every DeltaNet layer's state and conv ring. Independent of the prefix length. */
export function hybridSnapshotStateBytes(c: ModelConfig): number {
  const { state, conv } = deltaLayerStateBytes(c);
  return c.hybrid!.layerTypes.filter((t) => t === 'delta').length * (state + conv);
}
/** Layers that keep a KV cache, in order (the full-attention layers of a hybrid model; every layer otherwise). */
export function kvLayersOf(c: ModelConfig): number[] {
  return c.hybrid ? c.hybrid.layerTypes.flatMap((t, i) => (t === 'attn' ? [i] : [])) : Array.from({ length: c.layers }, (_, i) => i);
}

/**
 * v0.4 generateMany: the stream slot buffers of `n` streams of `ctx` positions (ctx rounded up to the attention chunk) and the batched step's scratch, each one
 * GPU buffer (so each must fit one storage binding), plus `psPad` (the DeltaNet projection row stride of the batched step) and the column row bytes the
 * per-column LoRA ranges bind at (each must be a multiple of the 256 B storage offset alignment).
 */
export function generateManyBufferPlan(c: ModelConfig, n: number, ctx: number, attnChunk = 64, actBytes = 2): { ctx: number; chunks: number; psPad: number; perLayer: Record<string, number>; shared: Record<string, number>; totalBytes: number; columnRows: Record<string, number> } {
  if (!c.hybrid) throw Error('generateMany: hybrid (qwen35) models only');
  const H = c.hybrid.deltaHeads, Hk = c.hybrid.keyHeads ?? H, { state, conv } = deltaLayerStateBytes(c);
  ctx = Math.ceil(ctx / attnChunk) * attnChunk;
  const chunks = Math.ceil(ctx / attnChunk), psPad = Math.ceil(deltaProjStride(H, Hk) / 64) * 64;
  const nAttn = kvLayersOf(c).length, nDelta = c.layers - nAttn;
  const perLayer = { deltaState: n * state, deltaRing: n * conv, attnK: n * c.kvHeads * ctx * c.headDim * 2, attnV: n * c.kvHeads * ctx * c.headDim * 2 };
  const shared = { part: n * c.heads * chunks * 65 * 16, logits: n * c.vocab * 4, cmap: 2 * MS_MAX_COLS * 4, fork: hybridSnapshotStateBytes(c), first: 4 * MS_MAX_COLS, reads: 8 * 4 * MS_MAX_COLS };
  const totalBytes = nDelta * (perLayer.deltaState + 2 * perLayer.deltaRing) + nAttn * (perLayer.attnK + perLayer.attnV) + Object.values(shared).reduce((a, b) => a + b, 0);
  const qd = c.heads * c.headDim;
  const columnRows = { x16: c.hidden * actBytes, a16Delta: H * 128 * actBytes, a16Attn: qd * actBytes, h16: c.intermediate * actBytes, proj: psPad * 4, qkv: a256QkvRows(c.heads, c.kvHeads) * 4, x: c.hidden * 4, gateUp: c.intermediate * 4 };
  return { ctx, chunks, psPad, perLayer, shared, totalBytes, columnRows };
}

/** Activation bytes after load, before any uniform buffer: scratch slots, the RoPE table and the two readbacks. */
export function decoderActivationBytes(c: ModelConfig, maxContext: number, maxCols: number, attnChunk = 64): number {
  const scratch = Object.values(decoderScratchBytes(c, maxContext, maxCols, attnChunk)).reduce((a, b) => a + b, 0);
  return scratch + maxContext * c.rotaryDim * 4 + 16 + c.vocab * 4;
}

/** `true` is the cache's defaults; an object its options; anything else (false, undefined) no cache. */
export function resolvePrefixCacheOptions(v: boolean | PrefixKvCacheOptions | undefined | null): PrefixKvCacheOptions | null {
  if (v === true) return {};
  return v && typeof v === 'object' ? v : null;
}

/** The GEMM options the engine runs: the shipped defaults, then `prefillPrecision` ('fast' picks the faster
 * non-bit-identical blocked chains), then an explicit `gemm.blk`, which always wins. */
export function resolveGemmOptions(opts: Pick<EngineOptions, 'gemm' | 'prefillPrecision'>): GemmOpts {
  const p = opts.prefillPrecision ?? 'exact';
  if (p !== 'exact' && p !== 'fast' && p !== 'hmul') throw Error(`decoder: prefillPrecision must be 'exact', 'fast' or 'hmul', got ${JSON.stringify(p)}`);
  const base = { ...GEMM_DEFAULT, ...(opts.gemm ?? {}) };
  if (opts.gemm?.blk === undefined && p !== 'exact') base.blk = p;
  return base;
}

/** What a snapshot needs from the live caches: the K and V buffers of each layer (two buffers, each from offset 0). */
export interface DecoderLiveKv<B> { k: B; v: B }

/**
 * The prefix cache's copy backend over the decoder's TWO buffers per layer. The cache speaks Gemma 4's
 * one-buffer layout (K at live offset 0, V at maxContext * rowBytes); here live offset 0 is `layer.k`
 * at offset 0 and the V offset is `layer.v` at offset 0. A snapshot buffer is compact: n K rows, then n V rows.
 * `account` sees every snapshot allocation and free, for the VRAM report.
 */
export function createDecoderPrefixCopyBackend<B extends PrefixGpuBuffer>(
  device: PrefixGpuDevice<B>,
  layout: PrefixKvLayout,
  live: (layer: number) => DecoderLiveKv<B>,
  account?: { add(bytes: number): void; sub(bytes: number): void },
  kvHeads = 1,
): PrefixKvCopyBackend<B> {
  if (!Number.isInteger(kvHeads) || kvHeads < 1) {
    throw new Error(`prefix cache: kvHeads must be a positive integer, got ${kvHeads}`);
  }
  const sizes = new Map<B, number>();
  const run = (batch: readonly PrefixKvCopy<B>[], toLive: boolean) => {
    if (batch.length === 0) return;
    const encoder = device.createCommandEncoder({ label: toLive ? 'decoder-prefix-kv restore' : 'decoder-prefix-kv save' });
    for (const c of batch) {
      if (c.bytes <= 0 || c.bytes % 4 || c.snapshotOffset % 4 || c.liveOffset % 4) {
        throw new Error(`prefix cache: copy of layer ${c.layer} is not 4 byte aligned (bytes ${c.bytes}, snapshot ${c.snapshotOffset}, live ${c.liveOffset})`);
      }
      const r = layout.rowBytes[c.layer];
      if (r === undefined) throw new Error(`prefix cache: no layer ${c.layer}`);
      if (c.bytes > layout.maxContext * r) throw new Error(`prefix cache: copy of layer ${c.layer} is ${c.bytes} B, over the live cache's ${layout.maxContext * r} B`);
      const kv = live(c.layer);
      let buffer: B;
      if (c.liveOffset === 0) buffer = kv.k;
      else if (c.liveOffset === layout.maxContext * r) buffer = kv.v;
      else throw new Error(`prefix cache: live offset ${c.liveOffset} of layer ${c.layer} is neither the K start (0) nor the V start (${layout.maxContext * r})`);
      // Decoder live K/V buffers are head-major: [kvHead][maxContext][headDim] in f16, or [kvHead][maxContext][headDim / 4 + scale words]
      // u32 words with `kvQuant: 'q8_0'`; either way a head's rows are contiguous and `r` is the row bytes of ALL heads.
      // Each snapshot buffer holds N saved positions (total size 2 * N * r), laid out head-major inside
      // its K half [0 .. N*r) and V half [N*r .. 2*N*r), so head h starts at snapshotOffset + h * (N*r / kvHeads)
      // even on a partial prefix restore (k < N positions).
      const headBytes = c.bytes / kvHeads;
      const headStride = (layout.maxContext * r) / kvHeads;
      const snapTotal = sizes.get(c.snapshot);
      const snapHeadStride = kvHeads === 1 ? headBytes : snapTotal !== undefined ? (snapTotal / 2) / kvHeads : headBytes;
      if (
        !Number.isInteger(headBytes) || headBytes % 4 !== 0
        || !Number.isInteger(headStride) || headStride % 4 !== 0
        || !Number.isInteger(snapHeadStride) || snapHeadStride % 4 !== 0
        || headBytes > snapHeadStride
      ) {
        throw new Error(
          `prefix cache: layer ${c.layer} head slice is invalid (headBytes ${headBytes}, snapHeadStride ${snapHeadStride}, headStride ${headStride}, kvHeads ${kvHeads})`,
        );
      }
      for (let h = 0; h < kvHeads; h++) {
        const liveOff = h * headStride;
        const snapOff = c.snapshotOffset + h * snapHeadStride;
        if (toLive) encoder.copyBufferToBuffer(c.snapshot, snapOff, buffer, liveOff, headBytes);
        else encoder.copyBufferToBuffer(buffer, liveOff, c.snapshot, snapOff, headBytes);
      }
    }
    device.queue.submit([encoder.finish()]);
  };
  return {
    allocate: (_layer, bytes, label) => {
      const b = device.createBuffer({ size: bytes, usage: 4 | 8, label }); // COPY_SRC | COPY_DST
      sizes.set(b, bytes); account?.add(bytes);
      return b;
    },
    destroy: (buffer) => {
      const n = sizes.get(buffer);
      if (n !== undefined) { sizes.delete(buffer); account?.sub(n); }
      buffer.destroy();
    },
    copyFromLive: (batch) => run(batch, false),
    copyToLive: (batch) => run(batch, true),
  };
}

/** Per request knobs of `generate`, `generateIds` and `prefillPrompt` for the prefix cache. */
export interface DecoderPrefixRequest {
  /** A label `invalidatePrefixTag` drops as a group. */
  prefixCacheTag?: string;
  /** Alias for `prefixCacheTag` (matches `PrefixSaveOptions.tag`). */
  tag?: string;
  /** Never evicted to make room. */
  pinPrefix?: boolean;
  /** Alias for `pinPrefix` (matches `PrefixSaveOptions.pinned`). */
  pinned?: boolean;
  /** false skips the automatic snapshot of this prompt. Default true. */
  savePrefix?: boolean;
  /**
   * Snapshot only the first N prompt tokens (the part later requests share: a system prompt, tools, a
   * document) instead of the whole prompt, as `Gemma4Mobile`'s `savePrefixTokens` does. Floored and clamped
   * to 0..prompt length; 0 saves nothing. Absent saves the whole prompt. Ignored when `savePrefix` is false.
   */
  savePrefixTokens?: number;
}

export interface DecoderGenerateOptions extends DecoderPrefixRequest {
  maxNewTokens?: number;
  draft?: number;
  /**
   * Wave 11A, off by default. Which drafter feeds the exact greedy verify when `draft` > 0: 'lookup' (default, prompt lookup, the Wave 10C loop),
   * 'eagle' (the neural drafter attached with attachEagle, `draft` tokens per pass, at most its maxDraftSteps), or 'hybrid' (a prompt lookup match
   * of 2 or more tokens proposes up to `lookupDraft` tokens, otherwise the neural drafter does). The reply equals plain greedy in every mode.
   * 'mtp' (hybrid models, needs attachMtp): Qwen3.5's own 1-layer MTP head drafts `draft` tokens per round (2 is the measured best), always
   * GPU-resident (gpuResident defaults to 2 and gpuResidentDepth to 2 for it). Its KV rows are filled during the prefill (any prompt length up
   * to maxContext, chunked) and carried across reused prefixes; a request whose reused prefix it cannot make exact decodes plain (lastMtpInfo).
   * Wave 2B: a GGUF that stores its own MTP layer (loadGguf, EngineOptions.ggufMtp) needs no attachMtp, and drafts mtpDefaultDraft tokens at first, then adapts per batch (1 to 3 on Apple M1 and general GPUs, 1 to 2 on NVIDIA until live RTX 5070 calibration) when the request names no `draft`. An explicit `draft` (1 to 4) stays fixed.
   */
  drafter?: 'lookup' | 'eagle' | 'hybrid' | 'mtp';
  /** Wave 11A, with drafter 'hybrid': the most prompt lookup tokens per verify pass (default 7). */
  lookupDraft?: number;
  /**
   * Wave 14A, off by default (0). With drafter 'eagle' on a hybrid (Gated DeltaNet) model: run B (1 to 8) draft -> verify -> accept ->
   * commit / replay rounds per queue submit, entirely on the GPU, with one readback per batch (kernels/specResident.ts). Every round
   * drafts `draft` tokens (at most 4, fixed). The reply equals plain greedy, as in every other mode.
   */
  gpuResident?: number;
  /** Wave 14A, with gpuResident: batches in flight (1 default: submit, read, submit; 2: the next batch is queued before the current one is read). */
  gpuResidentDepth?: number;
  /**
   * Stop the reply as soon as the first top-level JSON object closes: brace depth back to 0, strings with `\"` and `\\`
   * escapes respected, an optional markdown fence and leading whitespace before the `{` allowed (src/jsonStop.ts). Kills
   * duplicate `{...}{...}` objects and runaway tails. The last chunk's `text` ends at the closing brace; the token ids
   * include the token that closed it. A reply that does not begin with an object (a top-level array, prose) is never
   * stopped early. Default false: behaviour and kernels unchanged.
   */
  stopOnJsonComplete?: boolean;
  /**
   * JSON mode for a model asked for one JSON object (off by default; greedy decoding is untouched). Implies
   * `stopOnJsonComplete`, plus: a tail that repeats one cycle of tokens (a list that loops one item) ends the reply with
   * stop reason 'loop'; the repeated copies are cut and the open object is closed (`repairTruncatedJson`) so the reply parses;
   * and a leading markdown fence is removed from the text, so the reply is bare JSON. The token ids are the raw tokens.
   */
  jsonMode?: boolean;
  /** Stop with reason 'loop' when the tail of the reply repeats one cycle of tokens (see `jsonMode`); the repeated copies are cut from the text, no repair. */
  stopOnLoop?: boolean;
  /** With `jsonMode`: end the reply (reason 'loop') once any array would get more than this many items; the list is cut at that item and closed. Default 12; 0 = no cap. */
  jsonMaxArrayItems?: number;
  /**
   * Repetition penalty over the last `repetitionWindow` (default 64, max 128) distinct generated tokens: a positive logit is
   * divided, a negative one multiplied, by this factor (1.05 to 1.10 is the useful range). Needs `EngineOptions.repetitionControl`
   * (the kernel is recorded into the decode step at load); throws without it. Hybrid (Qwen3.5) decode only. 1 or absent = off.
   */
  repetitionPenalty?: number;
  repetitionWindow?: number;
  /**
   * Wave 9A, hybrid (Qwen3.5) only, off by default. Mask the end tokens in the GPU argmax while the reply's root JSON object is open (brace
   * depth > 0 as far as the host has read), so a JSON reply cannot stop half written. Records a separate decode step with the mask kernel.
   */
  suppressEosInJson?: boolean;
  /**
   * Wave 9A, hybrid only, off by default. JSON key teleport: token spans fed straight into the model instead of decoded one step each.
   * `open` is appended to the prompt (prefilled with it) and comes first in the reply; `afterComma[i]` is fed, in one multi-column GEMV pass,
   * right after the token that ends with the reply's (i+1)-th top-level comma (the comma must be that token's last character, else the span is
   * left to the model). The forced tokens are part of the reply (ids and text). Build spans with `buildJsonTeleport` (kernels/prune.ts).
   * Implies `suppressEosInJson` while the object is open. Spans longer than 8 tokens are refused.
   */
  teleport?: { open?: number[]; afterComma?: (number[] | null)[] };
  /**
   * Wave 9A, hybrid only, off by default. Mid-prefill token pruning: the not yet cached part of the prompt runs layers 0..afterLayer (a full
   * attention layer, default the first one), then the positions in [max(start, protectHeadTo), length - protectTail) that the last `queries`
   * prompt columns attend to least in that layer are dropped (keep is the fraction kept), the hidden states and that layer's K/V rows are
   * compacted, and the remaining layers run on the kept columns at their original RoPE positions. Decoding continues at position
   * length (RoPE) with the compacted rows. Approximate by design; a region shorter than 64 tokens is prefilled normally.
   */
  prefillPrune?: { keep: number; protectHeadTo?: number; protectTail?: number; queries?: number; afterLayer?: number };
}

export interface EngineOptions {
  /** Record the repetition-penalty kernel into the decode step (default false: the decode step is exactly as before). Per request `repetitionPenalty` then turns it on. Hybrid models only. */
  repetitionControl?: boolean;
  maxContext?: number;
  /** GEMV geometry per matmul role; defaults from the M1 kbench tune. */
  gemv?: Partial<Record<'qkv' | 'o' | 'gateUp' | 'down' | 'head', Partial<GemvOpts>>>;
  attnChunk?: number;
  attnUnroll?: number;
  /** NVIDIA lane: loads in flight in the decode attention merge (1 = shipped text). Bit-identical fold order. */
  mergeUnroll?: number;
  /** Decode steps in flight in generate() (default 3 on NVIDIA outside JSON mask mode, 2 elsewhere; clamped to 2..4). Host only. */
  decodeDepth?: number;
  /** Prefill attention: the tiled kernel (default) or false for the subgroup kernel. */
  attnTile?: boolean;
  /** Prompt-lookup drafting: the largest number of draft tokens per verify pass (0 = off). */
  draft?: number;
  /** Prefill: stop every non-final chunk's last layer after its K/V store, and run the final chunk's last layer for its last token only (default on). */
  pruneLastLayer?: boolean;
  /** Prefill tokens per chunk (the GEMM's M). 0 = GEMV prefill in 8-token steps (reference path). */
  prefillChunk?: number;
  /** loadGguf only: false prefills through the GEMV columns (8 tokens a pass) instead of the GGML GEMM. Default true. */
  ggmlPrefillGemm?: boolean;
  gemm?: Partial<GemmOpts>;
  onProgress?: (p: { phase: string; loaded?: number; total?: number }) => void;
  timestamps?: boolean;
  /** Reduction policy. 'auto' (default): subgroup kernels when the device grants the subgroups feature, its
   * subgroup size range is fixed at 32 (32..32) and the known-answer self test passes; otherwise the portable
   * workgroup-memory kernels (works on Intel 8..32, AMD 64..64, Safari, and adapters without subgroups).
   * 'workgroup' forces the portable kernels (testing, or a driver you distrust). */
  reduce?: 'auto' | 'workgroup';
  /** Activation shader precision policy. 'auto' (default): uses shader-f16 when available, or falls back to
   * pure core WebGPU 1.0 f32 portable kernels (zero shader-f16, zero subgroups) on hybrid qwen3_5_text models.
   * 'f32' forces the portable f32 kernel tier even on shader-f16 adapters (testing and validation). */
  precision?: 'auto' | 'f32';
  /** Maximum prefill tokens submitted per GPU command buffer on portable tiers (`portable-wg-f16` and
   * `portable-wg-f32`). Prevents Windows WDDM 2-second TDR device loss on slow integrated GPUs while leaving
   * `fast-sg32-f16` completely untouched when timed splitting is off. Default 64 (min 8; auto-capped to 32 on Intel/mobile and 16 on software adapters). */
  portablePrefillSubmitChunk?: number;
  /** Most GPU time one prefill submit may take, in ms (default 150). warmup() starts with a small cold-start
   * split, times this GPU on dense and hybrid models alike, and cuts prefill (including prefillHidden / scoreHead)
   * between layers so every submit stays well under Windows' 2 s TDR limit on every tier. 0 turns timed splitting off. */
  maxSubmitMs?: number;
  /** Per-step GPU readback timeout in ms (default 60000; 0 disables). Prevents a hung driver from freezing the tab. */
  /** Per-step GPU readback timeout in milliseconds. Defaults to 60,000 ms for a single step and scales automatically with prompt length on prefill; set to 0 to disable. */
  gpuTimeoutMs?: number;
  /** Optional callback fired immediately if the underlying GPUDevice is lost. */
  onDeviceLost?: (reason: string) => void;
  /** Skip the startup math self-test (testing only; never recommended on untrusted GPUs). */
  skipSelfTest?: boolean;
  /** Fetch used for every model file (config, tokenizer, weights); default the global fetch. The SDK
   * passes an OPFS-backed one so a second load reads from disk. Host side only. */
  fetch?: typeof fetch;
  /** Multi-slot GPU prefix KV cache (`true` for defaults, or its options). Off by default. With it on, generate()
   * and prefillPrompt() restore the longest saved prefix of a prompt (GPU to GPU copy, no prefill) when it beats the
   * live cache, and snapshot each prompt after its prefill. Reuse is bit-exact only when prefill is chunk
   * invariant for the model (see src/prefixCache.ts); the KV buffers gain COPY usage when it is on. */
  prefixCache?: boolean | PrefixKvCacheOptions;
  /**
   * KV cache storage. 'f16' (default, bit-identical to every earlier build) or 'q8_0': one signed int8 code
   * per element and one f16 scale per block of `kvQuantGroup` (32) elements of a (position, KV head) row,
   * 1.88x smaller at head_dim 128 (136 B a row against 256 B) in live KV bytes, prefix snapshot bytes and per
   * token attention traffic, at the cost of a per block rounding error of at most scale / 2 (src/decoder/kvQuant.ts).
   * head_dim 64 or 128. Prefix snapshots are saved and restored in the same packed form, so a cache never mixes the two.
   */
  kvQuant?: DecoderKvQuant;
  /** q8_0 only: elements per scale, 16, 32 (default, llama.cpp's block), 64 or 128 (one scale per head row). Smaller
   * blocks cost bytes (head_dim 128: 144 B at 16, 136 at 32, 132 at 64 and 128) and track outlier channels better. */
  kvQuantGroup?: DecoderKvQuantGroup;
  /**
   * Mixed precision q8_0: the layers listed here keep the lossless f16 KV cache (the shipped f16 kernels and layout, byte
   * for byte), every other layer is q8_0. Needs `kvQuant: 'q8_0'`. Qwen3-1.7B's K rows have one dominant channel (10 to 11
   * times the row rms) in layers 0, 1, 5 and 27, which is where nearly all of q8_0's drift comes from; `[0, 1, 5, 27]` keeps
   * those four layers exact for 4/28 of an f16 cache's bytes. Prefix snapshots and the VRAM report use each layer's own width.
   */
  kvQuantF16Layers?: number[];
  /** GEMM prefill arithmetic. 'exact' (default) keeps the bit-identical blocked chains; 'fast' takes the faster
   * non-bit-identical ones (PREFILL.md: -14% TTFT on Qwen3-1.7B); 'hmul' (Wave 10E) the exact preset's tiles with f16 products,
   * the same outputs as 'fast' on the M1 and 5% faster than 'exact' on the Qwen3.5-2B prefill. An explicit `gemm.blk` overrides any. */
  prefillPrecision?: 'exact' | 'fast' | 'hmul';
  /**
   * Device limits to request. 'adapter' (default) asks for the adapter's maximum of the storage, buffer and workgroup limits, as every
   * earlier build did. 'floor' names no requiredLimits, so the device gets the WebGPU 1.0 defaults (128 MiB storage binding, 256 MiB
   * buffer, 8 storage buffers per stage, 16 KiB workgroup storage): what the weakest conforming adapter grants. Tables larger than a
   * binding are then cut into whole-row slices (gguf/rowSplit.ts) on either setting; tokens and logits are bit-identical to 'adapter'.
   */
  deviceLimits?: 'adapter' | 'floor';
  /** v0.4 prefix state: the model identity exportPrefix / importPrefix stamp into a blob's fingerprint (e.g. the SHA-256 of the model file). Default: a
   *  SHA-256 of the GGUF header (every scalar metadata key, array lengths and ends, the full tensor table) or of a g32 model's config and weight bytes. */
  modelFingerprint?: string;
  /**
   * Wave 2B: a GGUF that stores Qwen3.5's native MTP layer after its trunk (`qwen35.nextn_predict_layers` 1, as in
   * Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf) gets that layer loaded as the `drafter: 'mtp'` head (default true), streamed like every other
   * weight. false skips its tensors. The trunk is the same either way and a request without drafter 'mtp' never runs the head.
   */
  ggufMtp?: boolean;
  /**
   * How many rows of the tied output table the GGUF MTP head scores per draft (a multiple of 256, or the whole vocabulary); `ggufMtpRows` says which.
   * Defaults to GGUF_MTP_GUIDED (12,288) for guided rows, and for a prefix to GGUF_MTP_HOT (65,536) on lighter tied heads (< 4 bpw, e.g. PQ2_0 on
   * Ternary-Bonsai-2-4B) or GGUF_MTP_HOT_HEAVY (32,768) on heavier ones (>= 4 bpw, e.g. Q6_K on OCC-4B-IQ4_XS); the whole vocabulary when smaller. A token
   * outside the rows is never drafted; every emitted token is still the trunk's own argmax, so this changes speed only.
   */
  ggufMtpHot?: number;
  /**
   * v0.5.6: which rows the GGUF MTP head scores. 'guided' (default for tied heads of 4 bpw and up): picked on the GPU every round from the trunk's own logits at the
   * last kept token plus a small core of common ids, so drafts follow the text into any language or script (kernels/draftRows.ts). 'prefix': the first `ggufMtpHot`
   * ids, as in 0.5.5 (also what a table split over several buffers uses).
   */
  ggufMtpRows?: 'guided' | 'prefix';
  /**
   * Wave 2B: the accepted share of drafted tokens below which drafter 'mtp' on a GGUF MTP layer stops drafting for the active adapter (or the base model)
   * at that draft count and decodes plain, re-probing every GGUF_MTP_REPROBE requests. Default GGUF_MTP_MIN_ACC (0.35), or 0.2 for a K-quant or IQ4_XS trunk on
   * Apple GPUs, where a round costs less and drafting pays from about 0.18 (mtpDeviceProfile).
   */
  ggufMtpMinAcc?: number;
  /**
   * v0.4 Wave 2: a standalone MTP side-load GGUF (tools/extract_mtp.py: only `blk.{L}.*`, Q8_0 or Q4_0 matrices) to attach to a trunk GGUF that has no MTP
   * layer of its own (URL, bytes or Blob / File, like the trunk source). The layer streams through the same loader and drafts exactly like a bundled one
   * (drafter 'mtp', ggufMtpHot, the word-fold gate and the acceptance gate). Refused when the trunk already bundles a layer or the hyperparameters differ.
   */
  ggufMtpSource?: GgufSource;
}

interface Tensor { dtype: string; shape: number[]; data_offsets: [number, number] }
/** One GGML weight matrix on the GPU (blocks laid out as gguf/dequant.ts says): `rows` outputs of K weights. */
interface GgmlMat { buf: GPUBuffer; type: number; rows: number; K: number;
  /** Hadamard-folded weight (ternary Bonsai-2): its input is multiplied by the sign vector at `signOff` (-1: none), permuted (GDN ssm_out) and transformed per block first. */
  rot?: { signOff: number; perm?: GdnPerm };
  /** A latent (rotated) embedding table: a looked up row takes the inverse transform. */
  latent?: boolean;
  /** A matrix of the MTP drafter layer: its passes need no bit equality across column counts (ggmlQ4McWgsl). */
  drafter?: boolean;
  /** Whole-row slices (gguf/rowSplit.ts) of a table larger than one storage binding or buffer: each its own buffer of `m.rows` rows starting
   *  at row `row0`. Absent when the matrix is one buffer (then `buf` is the matrix); when present `buf` is the first slice's, only the
   *  embedding gather and the head GEMV (headGemv) read the matrix, and both run once per slice. */
  slices?: { row0: number; m: GgmlMat }[] }
/** A weight the GEMV runs: one matrix, q | k | v as three matrices into one fused qkv row, or gate | up (two matrices, or one tensor of 2 * intermediate rows). */
type GgmlEntry = { kind: 'mat'; m: GgmlMat; mode?: 'store' | 'add'; noBlk?: boolean } | { kind: 'qkv3'; parts: GgmlMat[] } | { kind: 'gu2'; gate: GgmlMat; up: GgmlMat; gateRow0: number; upRow0: number };
interface DeltaLayerW { kind: 'delta'; proj: [GPUBuffer, GPUBuffer]; o: [GPUBuffer, GPUBuffer]; gateUp: [GPUBuffer, GPUBuffer]; down: [GPUBuffer, GPUBuffer]; inNorm: GPUBuffer; postNorm: GPUBuffer;
  convW: GPUBuffer; gp: GPUBuffer; gnw: GPUBuffer; S: GPUBuffer; conv: [GPUBuffer, GPUBuffer] }
interface AttnLayerW { kind: 'attn'; qkv: [GPUBuffer, GPUBuffer]; o: [GPUBuffer, GPUBuffer]; gateUp: [GPUBuffer, GPUBuffer]; down: [GPUBuffer, GPUBuffer]; inNorm: GPUBuffer; postNorm: GPUBuffer;
  qkNorm: GPUBuffer; k: GPUBuffer; v: GPUBuffer }
type HybridLayerW = DeltaLayerW | AttnLayerW;
/** A weight matrix a LoRA can target: its layer, and the modules inside it with the output row offset each one adds into. */
interface LoraSite { layer: number; kind: 'qkv' | 'proj' | 'o' | 'gateUp' | 'down'; mods: { mod: string; off: number; rows: number }[] }
/** One fused site of an adapter: the stacked A of its modules, the packed transposed B, the module table (storage, for the B pass) and the same table as the
 *  uniform the fused GEMV epilogue reads (ltab, ggmlLoraTable), the stacked rank R and row count (see buildLoraSitePack). */
interface LoraGpuSite { A: GPUBuffer; B: GPUBuffer; tab: GPUBuffer; ltab: GPUBuffer; K: number; R: number; totalRows: number; nm: number; nd: 1 | 2 }
interface LoraGpu { id: string; sites: Map<string, LoraGpuSite>; nMods: number; bytes: number; params: number; gateUpLayers: Set<number>; r: number }
type RecOp = { p: GPUComputePipeline; bg: GPUBindGroup; grid: [number, number, number] };
/** v0.4 generateMany: the per-stream sequence state slots (slot i of every buffer is stream slot i) and the batched step's own scratch. */
interface StreamSet {
  n: number; ctx: number; chunks: number;
  /** DeltaNet in-projection row stride of the batched step (deltaProjStride rounded up to 64 f32, so every column range binds 256 B aligned). */
  psPad: number;
  /** Per DeltaNet layer: n recurrent states, and the two conv ring sets (ping-pong by step parity). */
  S: GPUBuffer[]; ring: [GPUBuffer, GPUBuffer][];
  /** Per full-attention layer: [slot][kvHead][ctx][headDim] f16 K and V. */
  K: GPUBuffer[]; V: GPUBuffer[];
  part: GPUBuffer; logits: GPUBuffer; cmap: GPUBuffer; fork: GPUBuffer; first: GPUBuffer; reads: GPUBuffer[]; readNext: number;
  owned: { b: GPUBuffer; cat: DecoderVramCategory }[]; uni: GPUBuffer[]; bytes: number;
}
/** Wave 14A: everything a GPU-resident speculation round dispatches, recorded once per drafter and K (see ensureGres). */
/** The native MTP head on the GPU: matrices in the engine's 4-bit g32 layout, its hot head (gathered from the tied table), its own f16 KV cache, scratch. */
interface MtpState {
  fc: [GPUBuffer, GPUBuffer]; qkv: [GPUBuffer, GPUBuffer]; o: [GPUBuffer, GPUBuffer]; gateUp: [GPUBuffer, GPUBuffer]; down: [GPUBuffer, GPUBuffer];
  inNorm: GPUBuffer; postNorm: GPUBuffer; qkNorm: GPUBuffer; norm: GPUBuffer; ne: GPUBuffer; nh: GPUBuffer;
  hot: [GPUBuffer, GPUBuffer]; hotRows: GPUBuffer; hotN: number;
  k: GPUBuffer; v: GPUBuffer;
  /** tok: the input token per column; draft: the K drafted engine ids; idx: the hot argmax; e / hid / fuse / z / logits: per-column scratch. */
  tok: GPUBuffer; draft: GPUBuffer; idx: GPUBuffer; e: GPUBuffer; hid: GPUBuffer; fuse: GPUBuffer; z: GPUBuffer; logits: GPUBuffer;
  /** promptH: f32 final-norm rows of one prefill chunk; promptTok: the prompt's ids (row t reads id t + 1); boundH: H_{n-1} at the boundary. */
  promptH: GPUBuffer; promptTok: GPUBuffer; boundH: GPUBuffer;
  owned: { b: GPUBuffer; cat: DecoderVramCategory; size: number }[];
  weightBytes: number; fileBytes: number;
  /** Wave 2B, an MTP layer loaded from the GGUF itself: its matrices are GGML entries (this.ggml), and the draft head is the tied output table,
   *  either whole ('full', headGemv with its row slices) or its first hotN rows (one GGML GEMV). Absent for an attachMtp() head (g32). */
  gguf?: { head: 'full' | GgmlEntry; keys: GPUBuffer[] };
  /** GGUF guided rows (kernels/draftRows.ts): hotRows is rewritten on the GPU at the start of every round; ids 0..core-1 are always in it. */
  guide?: { core: number; hist: GPUBuffer; plan: GPUBuffer };
}

/** A prefix snapshot's MTP half: MTP K / V rows 0..at-1 (head-major, K then V) and the boundary row H_{at-1}. */
interface MtpSnap { at: number; kv: GPUBuffer; h: GPUBuffer; bytes: number }

interface GresState {
  drafter: GpuNeuralDrafter; K: number; cfg: SpecConfig;
  spec: GPUBuffer; dyn: GPUBuffer; t2d: GPUBuffer; reads: GPUBuffer[]; readNext: number; owned: { b: GPUBuffer; size: number }[];
  begin: RecOp; ids: RecOp; accept: RecOp; feat: RecOp;
  /** By conv parity: the C column verify pass, the replay of k < C columns. */
  verify: [RecOp[], RecOp[]]; replay: [RecOp[], RecOp[]];
  commit: RecOp[];
  /** The verify passes' per-column attention grids: x is set per batch to the chunks of the furthest position the batch can reach. */
  attnGrids: [number, number, number][];
  /** Columns of the MTP sync pass (K + 1, or the widest K + 1 of a set whose K changes between batches), and the recorded MTP chain. */
  sync: number; chain: { spec: GPUBuffer; K: number; ops: RecOp[]; syncOps: number } | null;
}
interface LayerW { /** f32 [q | k | v] bias rows (qwen2 GGUF), added to the qkv rows before QK-norm and RoPE. */ qkvBias?: GPUBuffer; qkv: [GPUBuffer, GPUBuffer]; o: [GPUBuffer, GPUBuffer]; gateUp: [GPUBuffer, GPUBuffer]; down: [GPUBuffer, GPUBuffer]; inNorm: GPUBuffer; postNorm: GPUBuffer; qkNorm: GPUBuffer; k: GPUBuffer; v: GPUBuffer }

// M1 picks from kbench-g32 out/gemv-out.json (f16 activations; Nov 14 15:14 sweep).
const GEMV_M1: Record<string, Partial<GemvOpts>> = {
  qkv: { wg: 256, R: 1 }, o: { wg: 256, R: 1 }, gateUp: { wg: 64, R: 2 }, down: { wg: 128, R: 4 }, head: { wg: 256, R: 1 },
};
const PREFILL_GEMV_COLS = 8;
/**
 * The adaptive prompt-lookup cost model's prior: a C-column verify pass in plain decode steps, measured on the g32 Qwen3.5-2B (M1). Engines that are not
 * GGUF still use it. A GGUF engine measures its own costs on its real layers instead (calibrateVerify): on the Bonsai GGUFs this table was wrong by up to
 * 9x (7 drafts cost 18.4 steps against 2.04 here, Fable audit section 1.1).
 */
const G32_VERIFY_PRIOR = [0, 1.15, 1.20, 1.29, 1.47, 1.83, 1.99, 2.04, 2.44];
/** Column counts calibrateVerify times (the others are interpolated). */
const VERIFY_CAL_COLS = [2, 4, 8, 16];
/** A GGUF engine turns prompt-lookup drafting off when a 2-column verify pass costs more than this many plain steps (no fast multi-column kernel). */
const VERIFY_GATE_C2 = 1.5;
/**
 * Prefill tokens per GEMM pass of a GGUF model (four 64 token tiles). Lane B sweep on Apple M1 Chrome, fast tier, cold 1630 token TTFT, engines
 * interleaved in one page: 256 vs 64 paired median 0.842 on Ternary-Bonsai-2-2B and 0.675 on the 4B, 12/12 llama.cpp parity at both chunks
 * (research/receipts/lora_fused_bonsai2_2b_m1_receipt.json). The portable tiers still submit at most portableSubmitChunk() tokens at a time.
 */
const GGML_PREFILL_CHUNK = 256;
/**
 * Wave 2B: default draft vocabulary of a GGUF MTP head (EngineOptions.ggufMtpHot): the first 65,536 rows of the tied table. Ternary-Bonsai-2-4B, 12 prompts,
 * 128 tokens: accepted drafts per pass 0.854 / 1.547 / 2.030 / 2.397 at K = 1..4 against 0.882 / 1.592 / 2.119 / 2.519 with all 248,320 rows, the head
 * GEMV about 1.2 ms against 6.4 ms on the M1.
 */
const GGUF_MTP_HOT = 65536;
/**
 * For heavier tied output heads (>= 4.0 bpw, e.g. Q6_K on OCC-4B-IQ4_XS where 65,536 rows is 139 MB vs 49 MB on PQ2_0),
 * 32,768 rows cuts the MTP draft chain by ~33% (8.5 -> 5.7 ms balanced ABBA on Apple M1) with 100% bit-exact parity.
 * Acceptance trade-off vs 65,536 rows: Auto 67.7% -> 67.6% (-0.1%), K=2 67.3% -> 65.9% on the 6-prompt suite and 52.3% -> 47.8% on English+Rust.
 */
const GGUF_MTP_HOT_HEAVY = 32768;
/** Guided rows (EngineOptions.ggufMtpRows): ids per round, and how many of them are the fixed low-id core (at most a third of the rows). */
const GGUF_MTP_GUIDED = 12288, GGUF_MTP_CORE = 4096;
/**
 * Acceptance gate. A round of K drafts with accepted share a yields 1 + K a tokens for MTP_ROUND_COST plain steps (2.5 at K = 4), so drafting loses below a
 * share of 0.30, 0.32, 0.34 and 0.375 at K = 1..4 (a 2-bit trunk; a K-quant trunk on Apple breaks even near 0.18 and has its own bar, mtpDeviceProfile). A GGUF MTP request that drafted at least GGUF_MTP_GATE_MIN_DRAFTS tokens records its accepted share per adapter
 * (the base model is '') and draft count; while the last recorded share is under the bar, the next GGUF_MTP_REPROBE requests on that adapter and count decode
 * plain (lastMtpGated) and the one after drafts again to measure afresh. The suite's lowest shares: 0.64 at K = 1, 0.36 at K = 3 (1.04x plain), 0.29 at K = 4 (0.83x,
 * gated), all on prose-story.
 */
const GGUF_MTP_MIN_ACC = 0.35, GGUF_MTP_GATE_MIN_DRAFTS = 16, GGUF_MTP_REPROBE = 8;
/** Wave 9A: most query columns a pruned prefill scores keys with (sizes its score buffer). */
const PRUNE_MAX_QUERIES = 32;

// Word-form GEMV geometry per role and column count, M1 picks from kbench-g32 out/word-out.json. The
// per-row arithmetic of the word form does not depend on the geometry, so every width gives the
// same bits per column as a C = 1 decode step.
function wordGeom(role: string, C: number): { wg: number; R: number } {
  if (C === 1) return role === 'down' ? { wg: 128, R: 4 } : { wg: 64, R: 2 };
  if (C === 2) return role === 'qkv' ? { wg: 128, R: 4 } : role === 'head' ? { wg: 64, R: 4 } : { wg: 64, R: 2 };
  if (C <= 4) return role === 'head' ? { wg: 64, R: 8 } : role === 'gateUp' ? { wg: 128, R: 4 } : { wg: 256, R: 4 };
  return role === 'gateUp' ? { wg: 64, R: 2 } : { wg: 128, R: 4 };
}

function f16ToF32(h: number): number {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

// Known-answer subgroup self test. The decoder kernels assume the 32 lanes of an aligned group are one
// subgroup (subgroupAdd / Max over them, shuffles inside them). This dispatches a 64-wide workgroup that
// takes every subgroup builtin the kernels use over a known input, verifies @builtin(subgroup_size) == 32,
// and tests a divergent branch before subgroupAdd (catching NVIDIA D3D12 reconvergence miscompiles).
const SELFTEST_GROUPS = 4;
const SUBGROUP_SELFTEST_WGSL = /* wgsl */ `
enable subgroups;
@group(0) @binding(0) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3<u32>, @builtin(subgroup_size) sgSize: u32) {
  let idx = wid.x * 64u + lid;
  let v = f32(idx);
  var divStore = 0.0;
  if ((lid & 31u) == 0u) { divStore = 1.0; }
  let sumA = subgroupAdd(v);
  let maxA = subgroupMax(v);
  let shufA = subgroupShuffle(v, 5u);
  let xorA = subgroupShuffleXor(v, 8u);
  let okSize = select(0.0, 1.0, sgSize == 32u);
  out[idx * 4u] = sumA * okSize + divStore * 0.0;
  out[idx * 4u + 1u] = maxA * okSize;
  out[idx * 4u + 2u] = shufA * okSize;
  out[idx * 4u + 3u] = xorA * okSize;
}
`;
/** What SUBGROUP_SELFTEST_WGSL must write at out[4 * idx + k] when subgroups are exactly 32 lanes. */
export function subgroupSelfTestExpected(idx: number, k: number): number {
  const base = Math.floor(idx / 32) * 32, lane = idx % 32;
  return [32 * base + 496, base + 31, base + 5, base + (lane ^ 8)][k];
}

/** Expected [sum, sentinel] written by runTierSelfTest() on any conforming WebGPU device. */
export function tierSelfTestExpected(): [number, number] {
  let expectedSum = 0;
  const x = [0.25, -0.5, 0.75, -0.125];
  for (let lid = 0; lid < 64; lid++) {
    const word = (0x9a785634 ^ Math.imul(lid, 0x01010101)) >>> 0;
    for (let j = 0; j < 4; j++) expectedSum += (((word >>> (j * 4)) & 15) - 8) * x[j]!;
    for (let j = 0; j < 4; j++) expectedSum += (((word >>> (16 + j * 4)) & 15) - 8) * x[j]!;
  }
  return [expectedSum, 1.5];
}

/**
 * Fast known-answer math self-test for any tier (fast-sg32-f16, portable-wg-f16, portable-wg-f32).
 * Verifies workgroup-memory tree reduction, 4-bit nibble unpack + dot product, f16 cast/pack/unpack,
 * and finite non-NaN output before trusting an adapter/driver path.
 */
export async function runTierSelfTest(device: GPUDevice, o: { hasF16: boolean; reduce: ReduceMode }): Promise<boolean> {
  if (typeof device.createComputePipeline !== 'function') return true;
  const wgsl = /* wgsl */ `
${o.hasF16 ? 'enable f16;\n' : ''}@group(0) @binding(0) var<storage, read_write> out: array<f32>;
var<workgroup> smem: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lid: u32) {
  let word = 0x9a785634u ^ (lid * 0x01010101u);
  let lo = vec4<f32>(f32(word & 15u), f32((word >> 4u) & 15u), f32((word >> 8u) & 15u), f32((word >> 12u) & 15u)) - vec4<f32>(8.0);
  let hi = vec4<f32>(f32((word >> 16u) & 15u), f32((word >> 20u) & 15u), f32((word >> 24u) & 15u), f32((word >> 28u) & 15u)) - vec4<f32>(8.0);
  let x = vec4<f32>(0.25, -0.5, 0.75, -0.125);
  ${o.hasF16
    ? 'let acc = dot(vec4<f32>(vec4<f16>(lo)), vec4<f32>(vec4<f16>(x))) + dot(vec4<f32>(vec4<f16>(hi)), vec4<f32>(vec4<f16>(x)));'
    : 'let pk = unpack2x16float(pack2x16float(vec2<f32>(lo.x, lo.y))); let acc = dot(vec4<f32>(pk.x, pk.y, lo.z, lo.w), x) + dot(hi, x);'}
  smem[lid] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lid < s) { smem[lid] = smem[lid] + smem[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    out[0] = smem[0];
    out[1] = f32(lid) + 1.5;
  }
}
`;
  const [expectedSum, expectedSentinel] = tierSelfTestExpected();
  let out: GPUBuffer | null = null, staging: GPUBuffer | null = null;
  let scopes = 0;
  try {
    if (typeof device.pushErrorScope === 'function') {
      for (const f of ['out-of-memory', 'validation', 'internal'] as GPUErrorFilter[]) { device.pushErrorScope(f); scopes++; }
    }
    const pipeline = device.createComputePipeline({ label: `tier-selftest-${o.hasF16 ? 'f16' : 'f32'}`, layout: 'auto',
      compute: { module: device.createShaderModule({ label: `tier-selftest-${o.hasF16 ? 'f16' : 'f32'}`, code: wgsl }), entryPoint: 'main' } });
    out = device.createBuffer({ label: 'tier-selftest:out', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    staging = device.createBuffer({ label: 'tier-selftest:staging', size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: out } }] });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(1); pass.end();
    enc.copyBufferToBuffer(out, 0, staging, 0, 16);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const got = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    let error: GPUError | null = null;
    while (scopes > 0) { scopes--; const e = await device.popErrorScope(); error = error ?? e; }
    if (error) return false;
    if (!Number.isFinite(got[0]!) || !Number.isFinite(got[1]!)) return false;
    return Math.abs(got[0]! - expectedSum) <= 1e-4 && Math.abs(got[1]! - expectedSentinel) <= 1e-6;
  } catch {
    return false;
  } finally {
    while (scopes > 0) { scopes--; try { await device.popErrorScope(); } catch { /* ignore */ } }
    try { out?.destroy(); staging?.destroy(); } catch { /* ignore */ }
  }
}

/** Run the self test; true only when every value is exactly right. Never throws. */
export async function runSubgroupSelfTest(device: GPUDevice): Promise<boolean> {
  const n = SELFTEST_GROUPS * 64;
  let out: GPUBuffer | null = null, staging: GPUBuffer | null = null;
  let scopes = 0;
  try {
    for (const f of ['out-of-memory', 'validation', 'internal'] as GPUErrorFilter[]) { device.pushErrorScope(f); scopes++; }
    const pipeline = device.createComputePipeline({ label: 'subgroup-selftest', layout: 'auto',
      compute: { module: device.createShaderModule({ label: 'subgroup-selftest', code: SUBGROUP_SELFTEST_WGSL }), entryPoint: 'main' } });
    out = device.createBuffer({ label: 'subgroup-selftest:out', size: n * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    staging = device.createBuffer({ label: 'subgroup-selftest:staging', size: n * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: out } }] });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(SELFTEST_GROUPS); pass.end();
    enc.copyBufferToBuffer(out, 0, staging, 0, n * 16);
    device.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const got = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    let error: GPUError | null = null;
    while (scopes > 0) { scopes--; const e = await device.popErrorScope(); error = error ?? e; }
    if (error) return false;
    for (let i = 0; i < n; i++) for (let k = 0; k < 4; k++) if (got[i * 4 + k] !== subgroupSelfTestExpected(i, k)) return false;
    return true;
  } catch {
    return false;
  } finally {
    while (scopes > 0) { scopes--; try { await device.popErrorScope(); } catch { /* ignore */ } }
    try { out?.destroy(); staging?.destroy(); } catch { /* ignore */ }
  }
}

/**
 * Wave 11A: map an EAGL1 drafter's draft_to_target (ids of the full tokenizer) onto an engine vocabulary of `vocab` rows. `keep[newId]` is the
 * original id of each kept row (a trimmed vocabulary, strictly ascending) or null (untrimmed). A hot token the engine cannot emit maps to `vocab`
 * (one past the last row; config.vocabSize becomes max(vocab, draftVocabSize) + 1); the drafting loop ends a draft there. A model without a table is returned as is.
 */
export function remapEagleVocab(model: EagleModel, vocab: number, keep: ArrayLike<number> | null): EagleModel {
  if (!model.draftToTarget) return model;
  const toNew = new Map<number, number>();
  if (keep) for (let i = 0; i < keep.length; i++) toNew.set(keep[i], i);
  const lut = new Uint32Array(model.draftToTarget.length);
  for (let i = 0; i < lut.length; i++) {
    const t = model.draftToTarget[i];
    lut[i] = keep ? (toNew.get(t) ?? vocab) : (t < vocab ? t : vocab);
  }
  // vocabSize stays above draftVocabSize, so the embed table keeps being read by draft row (eagleEmbedByTarget), whatever the engine vocabulary.
  return { ...model, draftToTarget: lut, config: { ...model.config, vocabSize: Math.max(vocab, model.config.draftVocabSize) + 1 } };
}

/** Wave 11A: unpack f16 pairs to f32 (the final-norm feature rows for a neural drafter). Params {words}. */
const FEAT_F16_TO_F32_WGSL = /* wgsl */ `
struct P { n: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> params: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  dst[i] = unpack2x16float(src[i]);
}
`;

/** Portable f32 equivalent of FEAT_F16_TO_F32_WGSL: copies vec2<f32> pairs from x16 (stored as f32) to f32 dst. */
const FEAT_F32_COPY_WGSL = /* wgsl */ `
struct P { n: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<storage, read> src: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> params: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  dst[i] = src[i];
}
`;

/** True when the adapter's subgroup range guarantees exactly 32 lanes (or is unreported and left to the runtime self-test). */
export function isSubgroupSizeSupported(sgMin: number | undefined, sgMax: number | undefined): boolean {
  return sgMin === undefined || (sgMin === 32 && sgMax === 32);
}

/**
 * The text a GGUF model's default fingerprint hashes: the GGUF version, alignment and data offset, every metadata key with its scalar value (arrays as their
 * length, first and last 8 entries) and the whole tensor table (name, type, shape, offset, bytes). Two files with the same header and tensor table are the same model.
 */
export function ggufFingerprintSource(f: Pick<GgufFile, 'version' | 'alignment' | 'dataStart' | 'kv' | 'tensors'>): string {
  const js = (v: unknown) => JSON.stringify(v, (_k, x) => (typeof x === 'bigint' ? x.toString() : x));
  const val = (v: unknown) => (Array.isArray(v) ? `array(${v.length}:${js(v.slice(0, 8))}..${js(v.slice(-8))})` : js(v));
  const kv = [...f.kv.keys()].sort().map((k) => `${k}=${val(f.kv.get(k))}`);
  const ts = [...f.tensors.values()].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0)).map((t) => `${t.name}|${t.type}|${t.ne.join('x')}|${t.absOffset}|${t.byteLength}`);
  return `gguf|v${f.version}|align=${f.alignment}|data=${f.dataStart}\n${kv.join('\n')}\n${ts.join('\n')}`;
}

/** GPU time budget of one prefill submit in ms (EngineOptions.maxSubmitMs): far under Windows' 2 s limit even under 3x contention or on slow iGPUs. */
export const DEFAULT_MAX_SUBMIT_MS = 150;
/** How long warmup() repeats each of its timings. */
const TIMING_MS = 120;
/** Conservative token-layers per submit during cold warmup before the GPU has been timed (e.g. 3 layers of 20 tokens, or 4 layers of 16). */
const COLD_SUBMIT_BUDGET = 64;
/** Conservative token-layers per submit on the fast tier before warmup() has timed the GPU (e.g. 128 tokens x 32 layers = 4,096). Keeps un-warmed prefills far under Windows' 2 s TDR without changing chunk size or rounding. */
const UNTIMED_FAST_SUBMIT_BUDGET = 4096;

/**
 * How a prefill is cut. One token through one layer is the unit of work and `budget` is how many units fit one submit: `tokens` per chunk and
 * `layers` per submit of a full chunk. When a GPU clears one layer per full chunk, cuts fall strictly between layers and outputs stay bit-identical;
 * on a GPU too slow for one layer over `step`, the chunk shrinks to the largest power of two that fits (at least 8), which can change floating-point rounding.
 */
export function planPrefillSubmits(step: number, layers: number, budget: number): { tokens: number; layers: number } {
  if (!(budget < Infinity)) return { tokens: step, layers };
  let tokens = step;
  if (tokens > budget) { tokens = 8; while (tokens * 2 <= Math.min(step, budget)) tokens *= 2; }
  return { tokens: Math.min(step, tokens), layers: Math.max(1, Math.min(layers, Math.floor(budget / tokens))) };
}

export class Qwen3Engine {
  readonly cfg: ModelConfig;
  readonly tok: BpeTokenizer;
  readonly device: GPUDevice;
  readonly maxContext: number;
  /** KV cache storage this engine runs: 'f16' or 'q8_0'. */
  readonly kvQuant: DecoderKvQuant;
  /** Elements per q8_0 scale (32 unless `kvQuantGroup` says otherwise); 0 with the f16 cache. */
  readonly kvQuantGroup: number;
  /** Layers that keep an f16 cache inside a q8_0 engine (`kvQuantF16Layers`), sorted; empty for a uniform cache. */
  readonly kvQuantF16Layers: readonly number[];
  /** Per layer: elements per q8_0 scale, 0 where that layer's cache is f16. */
  private readonly layerKv: readonly number[];
  /** Which reduction kernels this device runs: subgroup builtins, or the portable workgroup-memory trees. */
  private readonly reduce: ReduceMode;
  /** True when shader-f16 activations are active; false runs pure core WebGPU 1.0 f32 activations and packed u32 KV. */
  private readonly hasF16: boolean;
  private opts: EngineOptions;
  private layers: LayerW[] = [];
  /** `qwen3_5_text` only: every layer, in order (this.layers stays empty). */
  private hl: HybridLayerW[] = [];
  /** Which of a DeltaNet layer's two conv ring buffers holds the current ring (the next pass reads it and writes the other). */
  private convPar = 0;
  /** Tokens the DeltaNet state has consumed. A recurrent state cannot be cut back, so it is reusable only when this equals the length of the prefix being reused. */
  private deltaPos = 0;
  private deltaZero = true;
  /** Recurrent halves of the prefix snapshots, by prefix-cache slot id (the KV halves live in the prefix cache). */
  private deltaSnaps = new Map<number, GPUBuffer>();
  private pendingDelta: { at: number; buf: GPUBuffer } | null = null;
  private prefixMinTokens = DEFAULT_PREFIX_MIN_TOKENS;
  private prefixUserMaxBytes = 0;
  /** Wave 10E: the slot count the hybrid prefix cache actually uses (see initHybridPrefixCache). */
  private prefixSlotsEffective = 0;
  /** GGUF weights: matrix descriptors by the first buffer of a weight pair. Empty for purrview-g32 models (loadGguf fills it). */
  private ggml = new Map<GPUBuffer, GgmlEntry>();
  /** Ternary Bonsai-2: the Hadamard metadata and the GPU copy of its sign vectors (null for every other model). */
  private hdmd: { meta: HadamardMeta; signs: GPUBuffer } | null = null;
  /** What loadGguf read (arch, quant histogram); null for a purrview-g32 model. */
  ggufInfo: GgufModel['info'] | null = null;
  /** v0.4 Wave 2: the MTP side-load GGUF attached at load (EngineOptions.ggufMtpSource), or null. */
  ggufMtpSideInfo: GgufMtpSideLoad['info'] | null = null;
  private embed!: [GPUBuffer, GPUBuffer];
  private head!: [GPUBuffer, GPUBuffer];
  private finalNorm!: GPUBuffer;
  private rope!: GPUBuffer;
  private bufs: Record<string, GPUBuffer> = {};
  private pipes = new Map<string, GPUComputePipeline>();
  private uni: GPUBuffer[] = [];
  private uniUsed = 0;
  private pos = 0;
  private errors: string[] = [];
  private lost: string | null = null;
  private maxCols: number;
  private attnChunk: number;
  private maxChunks: number;
  private bytesLoaded = 0;
  readonly adapterInfo: Record<string, string> = {};
  private nextIdsRead!: GPUBuffer;
  private verifyRead: GPUBuffer | null = null;
  /** Decode recording: ops built once for one column, replayed every step. */
  private rec: { p: GPUComputePipeline; bg: GPUBindGroup; grid: [number, number, number] }[] | null = null;
  private decodeDyn: { proU: GPUBuffer; pro: ArrayBuffer; attU: GPUBuffer; att: ArrayBuffer; grid: [number, number, number] } | null = null;
  /** Recorded passes by column count: C = 1 is the decode step, C > 1 a verify pass (all heads). */
  /** Unmerged LoRA adapters on the GPU (lora.ts), the active id, the weight buffer -> layer / module map, the [T, r] and gate / up scratch, and the recorded decode passes parked per adapter. */
  private loras = new Map<string, LoraGpu>();
  private activeLora: string | null = null;
  private loraSites = new Map<GPUBuffer, LoraSite>();
  private loraScratch: { h: GPUBuffer; g: GPUBuffer | null; u: GPUBuffer | null } | null = null;
  private loraParked = new Map<string, { passes: Qwen3Engine['passes']; rollOps: Qwen3Engine['rollOps']; passColDyn: Qwen3Engine['passColDyn'] }>();
  private passes = new Map<number, { ops: { p: GPUComputePipeline; bg: GPUBindGroup; grid: [number, number, number] }[]; dyn: NonNullable<Qwen3Engine['decodeDyn']> }>();
  private get decodeOps() { return (this.passes.get(1) ?? this.passes.get(1001))?.ops ?? null; }
  /** Weight buffers stored as signed bytes (a mixed precision export, meta down_bits '8': the down projections); every other matrix is 4 bit g32. */
  private w8 = new Set<GPUBuffer>();
  /** Wave 10C: the rewindable verify of a hybrid model (allocated on first use). projSave holds every DeltaNet layer's in-projection rows of
   * the verify columns (layer i at i * projStride bytes); sOut every DeltaNet layer's recurrent state after the pass (layer i at i * state bytes:
   * the verify recurrence writes there, so the live state stays the state before the pass); logits the head output of every column. */
  private vfy: { projSave: GPUBuffer; projStride: number; sOut: GPUBuffer; logits: GPUBuffer } | null = null;
  /** Per-column decode attention uniforms of a recorded multi-column pass: their position word and grid are rewritten every run. */
  private colDyn: { u: GPUBuffer; a: ArrayBuffer; t: number; grid: [number, number, number] }[] = [];
  /** Recorded DeltaNet replays (restore + conv + recurrence for k tokens), keyed by k + 16 * conv parity. */
  private rollOps = new Map<number, { p: GPUComputePipeline; bg: GPUBindGroup; grid: [number, number, number] }[]>();
  private passColDyn = new Map<number, Qwen3Engine['colDyn']>();
  private get hy(): boolean { return this.cfg.hybrid !== undefined; }
  private get isPortableTier(): boolean { return this.reduce === 'workgroup' || !this.hasF16; }
  /** Max prefill tokens per GPU queue.submit() on portable tiers (default 64, 32 on Intel/mobile, 16 on software fallback; prevents Windows 2s WDDM TDR). */
  private portableSubmitChunk(): number {
    if (this.opts.portablePrefillSubmitChunk !== undefined) {
      return Math.max(8, Math.floor(this.opts.portablePrefillSubmitChunk));
    }
    const ai = this.adapterInfo;
    const vendor = `${ai?.vendor ?? ''} ${ai?.description ?? ''} ${ai?.device ?? ''}`.toLowerCase();
    if (ai?.isFallback === 'true' || /swiftshader|lavapipe|llvmpipe|warp|basic render|software/.test(vendor)) return 16;
    if (/intel|mali|adreno|powervr|qualcomm|arm/.test(vendor)) return 32;
    return 64;
  }
  /** Units of work (one token through one layer) that fit one prefill submit, from warmup()'s timing. Infinity: not timed, or timing is off. */
  private submitBudget = Infinity;
  /** What warmup() measured on this GPU: prompt time per token (all layers) and the time of one plain decode step. Null before warmup(). */
  speed: { promptMsPerToken: number; stepMs: number } | null = null;
  /** True after the GPUDevice has been lost (e.g. driver reset or OOM). */
  isLost(): boolean { return this.lost !== null; }
  /** Why the last generate() ended: 'json' (stopOnJsonComplete saw the object close), 'eos', 'length' (the token budget) or 'aborted' (the consumer stopped reading). Null before the first. */
  lastStopReason: 'json' | 'eos' | 'length' | 'aborted' | 'loop' | null = null;
  /** Prompt tokens the last generate() / prefillPrompt() did not prefill because the live cache or a prefix snapshot already held them (0 on a cold prompt). */
  lastReusedTokens = 0;
  /** Drafting statistics of the last generate(). */
  lastStats: { passes: number; drafted: number; accepted: number; tokens: number; rollbacks?: number; plain?: number; restarts?: number; verifyMs?: number; byC?: number[]; accByC?: number[] } | null = null;
  /**
   * Wave 2A: what a verify pass of C columns costs on this GGUF engine, measured once on its real layers by calibrateVerify (the first prompt-lookup
   * request runs it): stepMs is the pipelined plain decode step, passMs[C] the median wall time of a verify pass, cost[C] = passMs[C] / stepMs for C = 0 ..
   * verifyCols (measured at 2, 4, 8, 16, linear in between). gated: cost[2] > 1.5, so draft > 0 runs as plain decoding. null until measured.
   */
  verifyCalibration: { stepMs: number; passMs: number[]; cost: number[]; gated: boolean; ms: number; cols: number } | null = null;
  private vmax?: number;
  private fastQ4 = true;
  private fastQ2 = true;
  private fastF32 = true;
  private fastK = true;
  private fastBlk = true;
  private fastWhtSg = true;
  private fastNormSg = true;
  /** Wave 9A: what the last generate() teleported (spans fed, tokens forced, how often the discarded model guess matched the span's first token). */
  lastTeleportStats: { spans: number; forced: number; openTokens: number; firstTokenAgree: number } | null = null;
  /** Wave 9A: the last pruned prefill (null when the last generate() did not prune). */
  lastPruneStats: { region: number; eligible: number; dropped: number; kept: number; layer: number; queries: number; fallback: boolean } | null = null;
  /** RoPE position minus KV row of the next column (the tokens a pruned prefill dropped); 0 otherwise. */
  private ropeOff = 0;
  /** Record / encode the logit mask kernel into heads (set around the encodes of a request that asks for it). */
  private maskEos = false;
  private maskCfg: GPUBuffer | null = null;
  private pruneBufs: { stash: GPUBuffer; kvTmp: GPUBuffer; score: GPUBuffer; scoreRead: GPUBuffer; pos: GPUBuffer; idx: GPUBuffer } | null = null;
  /** Residual taps: the hidden-state taps of prefillHidden (MAX_TAPS rows of `hidden` f32) and their readback, allocated on first use. */
  private tapBufs: { taps: GPUBuffer; read: GPUBuffer } | null = null;
  private readRing: GPUBuffer[] = [];
  private readNext = 0;
  /** Wave 11A: the attached neural (EAGL1) drafter, and the f32 copy of the final-norm feature rows of the last pass it reads (PREFILL_GEMV_COLS rows). */
  private eagle: GpuNeuralDrafter | null = null;
  /** Wave 14A: the GPU-resident speculation objects, built for one drafter and one K (ensureGres). */
  private gres: GresState | null = null;
  /** Every GPU-resident state built for the current drafter, by K and sync width; `gres` is the one in use. */
  private readonly gresPool = new Map<string, GresState>();
  /** Wave 14A: set while recording the GPU-resident verify pass: its position uniforms go to slots of one GPU-writable buffer. */
  private gresRec: { dyn: GPUBuffer; slot0: number; cols: { grid: [number, number, number]; t: number }[] } | null = null;
  private featBuf: GPUBuffer | null = null;
  /** The native MTP head (attachMtp), its GPU-resident drafter face, the recorded chain for the current GPU-resident state, and which of its KV rows are exact. */
  private mtp: MtpState | null = null;
  private mtpDrafter: GpuNeuralDrafter | null = null;
  private mtpChain: { spec: GPUBuffer; K: number; ops: RecOp[]; syncOps: number } | null = null;
  private readonly mtpTrack = new MtpRowTracker();
  /** Set around the prefill of an MTP request: the full prompt ids, and the final chunk (filled after the feature copy). */
  private mtpFill: { ids: number[]; last: { pos0: number; T: number } | null } | null = null;
  private pendingMtp: MtpSnap | null = null;
  private readonly mtpSnaps = new Map<number, MtpSnap>();
  /** What the last generate() with drafter 'mtp' did with the MTP KV rows: tokens reused, rows filled in the prefill, and why it fell back to plain decoding (null: it did not). */
  lastMtpInfo: { reusedTokens: number; boundaryRow: boolean; promptRows: number; fallback: string | null } | null = null;
  /** Wave 2B: the last generate() asked for drafter 'mtp' on a GGUF MTP layer and decoded plain: no word-fold verify kernels on this engine, or the acceptance gate (ggufMtpMinAcc) was closed for the active adapter and K. */
  lastMtpGated = false;
  /** Wave 2B: per adapter ('' for the base model) and K accepted share of the last GGUF MTP request that drafted enough, and how many requests it gated since. */
  private mtpAccGate = new Map<string, { rate: number; gated: number }>();
  /** Wave 11A: encode the feature copy after every verify pass (only inside a neural drafting generate()). */
  private featOn = false;
  /** Wave 11A: drafting statistics of the last neural generate(). */
  lastEagleStats: { eaglePasses: number; lookupPasses: number; eagleDrafted: number; eagleAccepted: number; lookupDrafted: number; lookupAccepted: number; draftMs: number; verifyMs: number; passes: number; tokens: number; byC: number[]; accByC: number[];
    gpuResident?: number; gpuResidentDepth?: number; batches?: number; noopRounds?: number; overshootTokens?: number; kHist?: number[]; /** automatic MTP draft count: rounds run at each K */ autoK?: number[]; encodeMs?: number; waitMs?: number; drainMs?: number } | null = null;
  private logitsRead!: GPUBuffer;
  private readonly vram = new DecoderVramTracker();
  private readonly gemmBase: GemmOpts;
  private prefixCache: PrefixKvCache<GPUBuffer> | null = null;
  /** Token at each KV position written so far, -1 where the id is unknown (a decode fed from the GPU argmax). */
  private cached: number[] = [];
  private generating = false;
  private disposed = false;
  /** v0.4: what the model fingerprint hashes (set at load), its cached SHA-256, and the cached kernel build hash. */
  private modelFpSrc = '';
  private modelFpHash: string | null = null;
  private kernelHash: string | null = null;
  /** v0.4 generateMany: the per-stream state slots and the recorded batched steps over them (keyed by columns, ring parity and column adapters). */
  private gm: StreamSet | null = null;
  private gmRec = new Map<string, { ops: RecOp[]; grid: [number, number, number] }>();
  /** Set while recording a batched step: the uniforms it creates belong to the stream set and are destroyed with it. */
  private recUni: GPUBuffer[] | null = null;

  private constructor(device: GPUDevice, cfg: ModelConfig, tok: BpeTokenizer, opts: EngineOptions, reduce: ReduceMode, hasF16 = true) {
    this.device = device; this.cfg = cfg; this.tok = tok; this.opts = opts; this.reduce = reduce; this.hasF16 = hasF16;
    const baseGemm = resolveGemmOptions(opts);
    if (!hasF16 && !opts.gemm?.blk) {
      // Pure f32 blocked GEMM stages vec4<f32> (2x bytes vs vec4<f16>). Pick the largest tile whose SwiGLU staging fits the device limit:
      // r1t2x16y8 needs 24,576 B (fits 32 KiB devices); r1t1x8y8 needs 12,288 B (fits the 16 KiB WebGPU minimum).
      const lim = device.limits?.maxComputeWorkgroupStorageSize ?? 16384;
      const f32Blk = lim >= 24576 ? { RQ: 1, TQ: 2, NX: 16, NY: 8, U: 4 } : { RQ: 1, TQ: 1, NX: 8, NY: 8, U: 4 };
      this.gemmBase = { ...baseGemm, blk: f32Blk };
    } else {
      this.gemmBase = baseGemm;
    }
    this.kvQuant = resolveKvQuant(opts.kvQuant);
    if (cfg.hybrid && this.kvQuant !== 'f16') throw Error(`decoder: ${cfg.family} keeps a lossless f16 KV cache for its full-attention layers; kvQuant '${this.kvQuant}' is not supported`);
    if (this.kvQuant === 'q8_0' && cfg.headDim !== 64 && cfg.headDim !== 128) {
      throw Error(`decoder: kvQuant 'q8_0' supports head_dim 64 or 128, this model has ${cfg.headDim}`);
    }
    if (!hasF16 && this.kvQuant !== 'f16') throw Error(`decoder: kvQuant '${this.kvQuant}' needs shader-f16; the portable-wg-f32 tier keeps the f16-valued KV cache as packed u32 pairs`);
    this.kvQuantGroup = this.kvQuant === 'q8_0' ? resolveKvQuantGroup(opts.kvQuantGroup, cfg.headDim) : 0;
    this.kvQuantF16Layers = resolveKvQuantF16Layers(opts.kvQuantF16Layers, cfg.layers, this.kvQuant);
    this.layerKv = decoderLayerKvGroups(cfg.layers, this.kvQuant, this.kvQuantGroup, this.kvQuantF16Layers);
    this.maxContext = opts.maxContext ?? DEFAULT_MAX_CONTEXT;
    this.attnChunk = opts.attnChunk ?? 64;
    this.maxChunks = Math.ceil(this.maxContext / this.attnChunk);
    this.maxCols = Math.max(PREFILL_GEMV_COLS, opts.prefillChunk ?? 0);
    device.addEventListener('uncapturederror', (e: any) => { this.errors.push(String(e.error?.message ?? e)); });
    device.lost.then(i => {
      const msg = i.message || i.reason || 'lost';
      this.lost = msg;
      if (!this.disposed) this.opts.onDeviceLost?.(msg);
    }).catch(() => {
      this.lost = 'lost';
      if (!this.disposed) this.opts.onDeviceLost?.('lost');
    });
  }

  /** Adapter, device and tier routing shared by load() and loadGguf(). Destroys the device itself when a later step here fails. */
  /** @internal */
  static async openDevice(opts: EngineOptions): Promise<{ device: GPUDevice; adapter: GPUAdapter; opts: EngineOptions; hasF16: boolean; reduce: ReduceMode; reduceWhy: string; precisionWhy: string }> {
    resolveGemmOptions(opts); // throws on a bad prefillPrecision before any GPU work
    resolveKvQuant(opts.kvQuant); // and on a bad kvQuant
    if (opts.kvQuantGroup !== undefined) resolveKvQuantGroup(opts.kvQuantGroup, 128);
    normalizeKvQuantF16Layers(opts.kvQuantF16Layers);
    const gpu = (globalThis.navigator as (Navigator & { gpu?: GPU }) | undefined)?.gpu;
    if (!gpu) throw noWebGpuError();
    const adapter = (await gpu.requestAdapter({ powerPreference: 'high-performance' })) ?? (await gpu.requestAdapter());
    if (!adapter) throw noAdapterError();
    if (opts.precision !== undefined && opts.precision !== 'auto' && opts.precision !== 'f32') {
      throw Error(`decoder: precision must be 'auto' or 'f32', got ${String(opts.precision)}`);
    }
    if (opts.deviceLimits !== undefined && opts.deviceLimits !== 'adapter' && opts.deviceLimits !== 'floor') {
      throw Error(`decoder: deviceLimits must be 'adapter' or 'floor', got ${String(opts.deviceLimits)}`);
    }
    const adapterHasF16 = adapter.features.has('shader-f16');
    const wantF16 = opts.precision !== 'f32' && adapterHasF16;
    const vendorRaw = String(((adapter as any).info?.vendor ?? '') + ' ' + ((adapter as any).info?.description ?? '')).toLowerCase();
    // NVIDIA lane (Nov 18 2026): per-device default. The unrolled merge is bit-identical (same fold order);
    // on the RTX 5070 it cuts the 8K decode merge from 1.11 to 0.13 ms a step (d2). Other vendors keep 1.
    if (((adapter as any).info?.vendor ?? '').toLowerCase() === 'nvidia') {
      if (opts.mergeUnroll === undefined) opts = { ...opts, mergeUnroll: 8 };
    }
    // Three-tier portable routing (every family, dense and hybrid):
    //   1. fast-sg32-f16:   shader-f16 + fixed 32-lane subgroups + self-test passed (Apple Silicon, NVIDIA RTX)
    //   2. portable-wg-f16: shader-f16 + workgroup-memory tree reductions (Intel 8..32, AMD 64..64, Safari, forced 'workgroup')
    //   3. portable-wg-f32: core WebGPU 1.0 (zero shader-f16, zero subgroups) when shader-f16 is absent, precision='f32', or f16 self-test fails
    const sgMin = (adapter.info as any)?.subgroupMinSize, sgMax = (adapter.info as any)?.subgroupMaxSize;
    // Vendors with variable or non-32 subgroup sizes (Intel SIMD8/16/32, AMD wave32/64, Mesa lavapipe AVX2 8-wide, mobile)
    // must report explicit 32..32 bounds to enter the fast subgroup path, never guessing from unreported bounds.
    const variableVendor = /intel|amd|qualcomm|arm|mali|adreno|llvmpipe|lavapipe|swiftshader|mesa/.test(vendorRaw);
    const sgSizeOk = sgMin === undefined ? !variableVendor : isSubgroupSizeSupported(sgMin, sgMax);
    const wantSubgroups = wantF16 && opts.reduce !== 'workgroup' && adapter.features.has('subgroups') && sgSizeOk;
    const reqDevice = async (a: GPUAdapter, feats: GPUFeatureName[]): Promise<GPUDevice> => {
      const L = a.limits;
      // 'floor': no requiredLimits, so the device enforces the WebGPU 1.0 defaults exactly (an exact floor emulation on any adapter).
      return a.requestDevice(opts.deviceLimits === 'floor' ? { requiredFeatures: feats } : {
        requiredFeatures: feats,
        requiredLimits: { maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxBufferSize: L.maxBufferSize,
          maxStorageBuffersPerShaderStage: L.maxStorageBuffersPerShaderStage, maxComputeWorkgroupStorageSize: L.maxComputeWorkgroupStorageSize,
          maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup, maxComputeWorkgroupSizeX: L.maxComputeWorkgroupSizeX },
      });
    };
    const features: GPUFeatureName[] = [];
    if (wantF16) features.push('shader-f16');
    if (wantSubgroups) features.push('subgroups' as GPUFeatureName);
    if (opts.timestamps && adapter.features.has('timestamp-query')) features.push('timestamp-query');
    let device = await reqDevice(adapter, features);
    try {
      let hasF16 = wantF16 && device.features.has('shader-f16');
      let precisionWhy = opts.precision === 'f32' ? 'forced f32'
        : !adapterHasF16 ? 'no shader-f16 feature'
        : hasF16 ? 'shader-f16 granted' : 'shader-f16 not granted';
      let reduce: ReduceMode = 'workgroup', reduceWhy = !hasF16 ? 'f32 portable tier'
        : opts.reduce === 'workgroup' ? 'forced'
        : !adapter.features.has('subgroups') ? 'no subgroups feature'
        : !sgSizeOk ? (sgMin === undefined ? `vendor ${vendorRaw.trim()} requires explicit 32..32 subgroup bounds` : `subgroup size ${sgMin}..${sgMax} is not fixed 32`) : 'subgroups not granted';
      if (wantSubgroups && hasF16 && device.features.has('subgroups' as GPUFeatureName)) {
        if (await runSubgroupSelfTest(device)) { reduce = 'subgroup'; reduceWhy = 'self test passed'; } else reduceWhy = 'subgroup self test failed';
      }
      // Always run a fast known-answer math self-test before trusting any tier; cascade down if a tier fails.
      if (!opts.skipSelfTest && typeof device.createComputePipeline === 'function') {
        let tierOk = await runTierSelfTest(device, { hasF16, reduce });
        if (!tierOk && reduce === 'subgroup') {
          reduce = 'workgroup';
          reduceWhy = 'tier math self test failed on subgroup path';
          tierOk = await runTierSelfTest(device, { hasF16, reduce });
        }
        if (!tierOk && hasF16) {
          hasF16 = false;
          reduce = 'workgroup';
          precisionWhy = 'f16 self test failed; fell back to f32';
          reduceWhy = 'f32 portable tier';
          tierOk = await runTierSelfTest(device, { hasF16: false, reduce: 'workgroup' });
        }
        if (!tierOk) {
          throw selfTestFailedError(`vendor=${vendorRaw.trim() || 'unknown'} f16=${adapterHasF16} sg=${sgMin ?? '?'}..${sgMax ?? '?'}`);
        }
      }
      return { device, adapter, opts, hasF16, reduce, reduceWhy, precisionWhy };
    } catch (err) {
      try { device.destroy(); } catch { /* already destroyed or lost */ }
      throw err;
    }
  }

  private static noteTier(e: Qwen3Engine, adapter: GPUAdapter, d: { hasF16: boolean; reduce: ReduceMode; reduceWhy: string; precisionWhy: string }): void {
    for (const k of ['vendor', 'architecture', 'device', 'description']) e.adapterInfo[k] = String((adapter.info as any)?.[k] ?? '');
    const isFallback = Boolean((adapter as any).isFallbackAdapter ?? (adapter.info as any)?.isFallbackAdapter ?? false);
    e.adapterInfo.isFallback = String(isFallback);
    e.adapterInfo.reduce = d.reduce; e.adapterInfo.reduceReason = d.reduceWhy;
    e.adapterInfo.precision = d.hasF16 ? 'f16' : 'f32'; e.adapterInfo.precisionReason = d.precisionWhy;
    e.adapterInfo.tier = !d.hasF16 ? 'portable-wg-f32' : d.reduce === 'subgroup' ? 'fast-sg32-f16' : 'portable-wg-f16';
    if (e.isPortableTier) e.adapterInfo.portablePrefillSubmitChunk = String(e.portableSubmitChunk());
    // What the device was granted (deviceLimits 'floor' gets the WebGPU 1.0 defaults), so a receipt shows the limits the run lived under.
    e.adapterInfo.deviceLimits = e.opts.deviceLimits ?? 'adapter';
    const G = e.device.limits;
    for (const k of ['maxStorageBufferBindingSize', 'maxBufferSize', 'maxStorageBuffersPerShaderStage', 'maxComputeWorkgroupStorageSize',
      'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX', 'maxComputeWorkgroupsPerDimension', 'minStorageBufferOffsetAlignment'] as const) {
      e.adapterInfo[`limit.${k}`] = String(G?.[k]);
    }
  }

  static async load(root: string, opts: EngineOptions = {}): Promise<Qwen3Engine> {
    const dv = await Qwen3Engine.openDevice(opts);
    const { device, adapter, hasF16, reduce } = dv;
    opts = dv.opts;
    const hasScopes = typeof device.pushErrorScope === 'function';
    if (hasScopes) device.pushErrorScope('out-of-memory');
    try {
      const get = opts.fetch ?? ((input: RequestInfo | URL, init?: RequestInit) => fetch(input, init));
      const [cfgJson, tok] = await Promise.all([get(`${root}/config.json`).then(r => r.json()), BpeTokenizer.load(root, get)]);
      const cfg = readConfig(cfgJson);
      const e = new Qwen3Engine(device, cfg, tok, opts, reduce, hasF16);
      Qwen3Engine.noteTier(e, adapter, dv);
      await e.loadWeights(`${root}/model.safetensors`);
      await e.verifyFastGgmlKernels();
      e.modelFpSrc = `g32|${JSON.stringify(cfgJson)}|weights=${e.bytesLoaded}`;
      e.allocate();
      e.initPrefixCache();
      if (hasScopes) {
        const oom = await device.popErrorScope();
        if (oom) throw outOfMemoryError(oom.message);
      }
      return e;
    } catch (err) {
      if (hasScopes) { try { await device.popErrorScope(); } catch { /* ignore */ } }
      try { device.destroy(); } catch { /* already destroyed or lost */ }
      throw err;
    }
  }

  /**
   * Load a standard, unmodified Hugging Face `.gguf` with no export step: header, tokenizer and config come from the file's own metadata and the
   * weights stay in their GGML block format on the GPU (Q1_0, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F16, F32 matrices; src/decoder/gguf/wgsl.ts). `source` is a URL
   * (HTTP Range), an ArrayBuffer / typed array, or a Blob / File. Dense `llama`, `qwen2` (with the q / k / v bias), `qwen3`, `phi3` and `smollm3` GGUFs and the hybrid `qwen35` (Qwen3.5) GGUF run on all three
   * tiers. Prefill runs the tiled GGML GEMM in 256 token chunks (`prefillChunk` overrides, `ggmlPrefillGemm: false` restores the GEMV columns).
   */
  static async loadGguf(source: GgufSource, opts: EngineOptions & GgufLoadOptions = {}): Promise<Qwen3Engine> {
    const t0 = performance.now();
    const checkAborted = () => {
      if (!opts.signal?.aborted) return;
      if (typeof opts.signal.throwIfAborted === 'function') opts.signal.throwIfAborted();
      throw opts.signal.reason ?? new Error('gguf: load aborted');
    };
    const cacheOpt = normalizeCacheOption(opts.cache);
    const mtpCache = resolveMtpCacheOption(opts.cache, opts.ggufMtpCache);
    const mtpCacheOpt = normalizeCacheOption(mtpCache);
    const allowUncachedFallback = Boolean(cacheOpt?.fallbackOnError || mtpCacheOpt?.fallbackOnError);
    const maxAttempts = allowUncachedFallback ? 3 : 2;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      checkAborted();
      const useCache = attempt < 2 ? opts.cache : 'none';
      const useMtpCache = attempt < 2 ? mtpCache : 'none';
      let model: GgufModel | null = null;
      let ownsModelSrc = false;
      let side: GgufMtpSideLoad | null = null;
      let ownsSideSrc = false;
      try {
        model = await loadGgufModel(source, { fetch: opts.fetch, fetchCache: opts.fetchCache, signal: opts.signal, cache: useCache });
        ownsModelSrc = model.src !== source;
        checkAborted();
        // The hybrid (qwen35) GGUFs share the hybrid prefix cache with the g32 models: the KV of the attention layers and a snapshot of the DeltaNet state.
        if (opts.prefixCache && !model.cfg.hybrid) throw Error('decoder: prefixCache is wired for hybrid (qwen35) GGUF models only');
        // Prefill runs the GGML GEMM (gguf/gemm.ts) in chunks of GGML_PREFILL_CHUNK tokens (the portable tiers split each into portableSubmitChunk() submits); `ggmlPrefillGemm: false` keeps the
        // old GEMV columns (8 tokens a pass), which the tests use as the reference.
        const eo: EngineOptions = { ...opts, prefillChunk: opts.ggmlPrefillGemm === false ? undefined : (opts.prefillChunk ?? GGML_PREFILL_CHUNK) };
        const dv = await Qwen3Engine.openDevice(eo);
        const { device, adapter, hasF16, reduce } = dv;
        const hasScopes = typeof device.pushErrorScope === 'function';
        if (hasScopes) device.pushErrorScope('out-of-memory');
        try {
          checkAborted();
          const e = new Qwen3Engine(device, model.cfg, model.tok, dv.opts, reduce, hasF16);
          Qwen3Engine.noteTier(e, adapter, dv);
          e.adapterInfo.modelCache = model.src.cacheStatus ?? 'none';
          e.fastQ4 = !isAppleAdapter(e.adapterInfo.vendor, e.adapterInfo.device);
          e.fastQ2 = e.fastQ4;
          e.ggufInfo = model.info;
          e.modelFpSrc = ggufFingerprintSource(model.file);
          // v0.4 Wave 2: a standalone MTP layer next to a trunk without one (opened and checked before any weight upload).
          if (opts.ggufMtpSource !== undefined && opts.ggufMtp !== false) {
            if (!model.cfg.hybrid) throw Error('gguf: an MTP side-load is wired for the qwen35 hybrid only');
            side = await loadGgufMtpSideLoad(opts.ggufMtpSource, { fetch: opts.fetch, fetchCache: opts.fetchCache, signal: opts.signal, cache: useMtpCache });
            ownsSideSrc = side.src !== opts.ggufMtpSource;
            checkMtpSideLoadFits(side.file, model.file);
            if (side.info.trunkLayers !== model.cfg.layers) throw Error(`gguf mtp: the side-load follows a ${side.info.trunkLayers} layer trunk, this one has ${model.cfg.layers}`);
            e.ggufMtpSideInfo = side.info;
          }
          await e.loadGgufWeights(model, side);
          e.fuseGgufQkv();
          checkAborted();
          if (ownsModelSrc) await model.src.finalize?.(opts.signal);
          if (ownsSideSrc) await side?.src.finalize?.(opts.signal);
          e.adapterInfo.modelCache = model.src.cacheStatus ?? 'none';
          checkAborted();
          await e.verifyFastGgmlKernels();
          checkAborted();
          e.allocate();
          e.initPrefixCache();
          if (hasScopes) {
            const oom = await device.popErrorScope();
            if (oom) throw outOfMemoryError(oom.message);
          }
          e.loadMs = performance.now() - t0;
          return e;
        } catch (err) {
          if (hasScopes) { try { await device.popErrorScope(); } catch { /* ignore */ } }
          try { device.destroy(); } catch { /* already destroyed or lost */ }
          throw err;
        }
      } catch (err) {
        const s = side as GgufMtpSideLoad | null;
        if (ownsSideSrc && s) { side = null; await s.src.close?.().catch(() => {}); }
        const m = model as GgufModel | null;
        if (ownsModelSrc && m) { model = null; await m.src.close?.().catch(() => {}); }
        if ((err as { code?: string })?.code === 'FILE_CHANGED' && attempt + 1 < maxAttempts && !opts.signal?.aborted) {
          if (attempt === 1) {
            try { cacheOpt?.onCacheError?.(err); } catch { /* ignore callback error */ }
            if (mtpCacheOpt && mtpCacheOpt !== cacheOpt) {
              try { mtpCacheOpt.onCacheError?.(err); } catch { /* ignore callback error */ }
            }
          }
          continue;
        }
        throw err;
      } finally {
        const s = side as GgufMtpSideLoad | null;
        if (ownsSideSrc && s) await s.src.close?.().catch(() => {});
        const m = model as GgufModel | null;
        if (ownsModelSrc && m) await m.src.close?.().catch(() => {});
      }
    }
    throw Error('gguf: unexpected load retry exhaustion');
  }

  /** Wall time of loadGguf (header, tokenizer, weight upload, buffers), ms; 0 for load(). */
  loadMs = 0;

  private async loadGgufWeights(m: GgufModel, side: GgufMtpSideLoad | null = null): Promise<void> {
    const lo = this.opts as EngineOptions & GgufLoadOptions;
    const { windowBytes, prefetch } = resolveCoalesceConfig({ deviceLimits: this.opts.deviceLimits, coalesce: lo.coalesce });
    const cm = coalescingReader(m, windowBytes, prefetch, lo.signal);
    const cs = side ? coalescingReader(side, windowBytes, prefetch, lo.signal) : null;
    try {
      await this.loadGgufWeightsInner({ ...m, ...cm }, side && cs ? { ...side, ...cs } : null);
    } finally {
      cm.dispose();
      cs?.dispose();
    }
  }

  private async loadGgufWeightsInner(mIn: GgufModel, sideIn: GgufMtpSideLoad | null = null): Promise<void> {
    const c = this.cfg, file = mIn.file, T = file.tensors;
    let total = 0, loaded = 0;
    // Wave 2B: a file's native MTP layer (blk.{layers}, after the trunk) loads only for the drafter; ggufMtp false skips it (and its bytes in the progress total).
    const mtpPrefix = mIn.info.nextnLayers > 0 ? `blk.${c.layers}.` : null, loadMtp = mtpPrefix !== null && this.opts.ggufMtp !== false;
    for (const t of T.values()) if (/\.weight$/.test(t.name) && (loadMtp || !mtpPrefix || !t.name.startsWith(mtpPrefix))) total += Math.max(0, t.byteLength);
    // v0.4 Wave 2: a side-loaded MTP layer (another GGUF) streams through the same loader after the trunk.
    if (sideIn) for (const t of sideIn.file.tensors.values()) if (/\.weight$/.test(t.name)) total += Math.max(0, t.byteLength);
    const upload = (label: string, bytes: Uint8Array): GPUBuffer => {
      const padded = bytes.length % 4 ? (() => { const p = new Uint8Array(Math.ceil(bytes.length / 4) * 4); p.set(bytes); return p; })() : bytes;
      const b = this.buf('weight', { label, size: padded.length, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(b, 0, padded);
      return b;
    };
    const had = mIn.hadamard;
    if (had) {
      const sv = had.signs.length ? had.signs : new Float32Array(4);
      this.hdmd = { meta: had, signs: upload('hadamard.signs', new Uint8Array(sv.buffer, sv.byteOffset, sv.byteLength)) };
    }
    const rotated = new Set<string>();
    // Streaming upload (no tensor-sized JS arrays): every matrix goes file -> one reused raw scratch -> (RoPE unpermute scratch) -> one reused
    // GPU-layout scratch -> queue.writeBuffer, in chunks of whole rows (whole heads when unpermuting) of at most STREAM_CHUNK bytes.
    // writeBuffer copies the bytes before it returns, so the scratch is reused at once and the JS heap holds about 3 chunks whatever the model.
    // A device always reports its limits; a missing object (a Node mock) is read as the WebGPU 1.0 floor.
    const DL = this.device.limits;
    const lim = { maxStorageBufferBindingSize: DL?.maxStorageBufferBindingSize ?? WEBGPU_FLOOR_LIMITS.maxStorageBufferBindingSize, maxBufferSize: DL?.maxBufferSize ?? WEBGPU_FLOOR_LIMITS.maxBufferSize };
    let sRaw: Uint8Array = new Uint8Array(0), sGpu: Uint8Array = new Uint8Array(0), sPerm: Uint8Array = new Uint8Array(0);
    const grow = (a: Uint8Array, n: number) => (a.length >= n ? a : new Uint8Array(Math.max(n, STREAM_CHUNK)));
    const preMats = new Map<string, GgmlMat>();
    const preF32 = new Map<string, Float32Array>();
    const matKey = (from: GgufTensorReader, name: string) => (from === mIn ? 'm:' : 's:') + name;
    const readF32Cached = async (from: GgufTensorReader, name: string): Promise<Float32Array> => {
      const k = matKey(from, name);
      const hit = preF32.get(k);
      if (hit) { preF32.delete(k); return hit; }
      return from.readF32(name);
    };
    const m: GgufModel = { ...mIn, readF32: (name) => readF32Cached(mIn, name) };
    const side: GgufMtpSideLoad | null = sideIn ? { ...sideIn, readF32: (name) => readF32Cached(sideIn, name) } : null;
    const loadMatNow = async (name: string, rowsWant: number, Kwant: number, permHeads = 0, from: GgufTensorReader = m): Promise<GgmlMat> => {
      const rawFrom = from === m ? mIn : from === side ? sideIn! : from;
      const t = rawFrom.file.tensors.get(name);
      if (!t) throw Error(`gguf: tensor ${name} is missing`);
      if (t.ne.length !== 2) throw Error(`gguf: ${name} is not a matrix (ne ${t.ne.join('x')})`);
      const [K, rows] = t.ne;
      if (K !== Kwant || rows !== rowsWant) throw Error(`gguf: ${name} is ${K}x${rows}, the config needs ${Kwant}x${rowsWant}`);
      gpuQuant(t.type);
      const fileRow = ggufRowBytes(t.type, K), gpuRow = gpuRowWords(t.type, K) * 4;
      if (fileRow * rows !== t.byteLength) throw Error(`gguf: ${name} is ${t.byteLength} B, not ${rows} rows of ${fileRow} B`);
      // Whole-row slices when the matrix is larger than one storage binding or one buffer (deviceLimits 'floor', or a small adapter).
      const plan = planRowSplit(rows, gpuRow, lim);
      if (!plan.single && name !== 'token_embd.weight' && name !== 'output.weight') {
        throw Error(`gguf: ${name} is ${plan.totalBytes} B, larger than this device's ${plan.limitBytes} B storage binding; only token_embd and output are sliced`);
      }
      if (!plan.single && permHeads) throw Error(`gguf: ${name} would need both row slicing and the RoPE unpermute`);
      const unit = permHeads ? rows / permHeads : 1;
      if (!Number.isInteger(unit)) throw Error(`gguf: ${rows} rows of ${name} do not split into ${permHeads} heads`);
      let chunkRows = Math.floor(STREAM_CHUNK / Math.max(fileRow, gpuRow));
      chunkRows = Math.max(unit, chunkRows - (chunkRows % unit));
      sRaw = grow(sRaw, chunkRows * fileRow); sGpu = grow(sGpu, chunkRows * gpuRow);
      if (permHeads) sPerm = grow(sPerm, chunkRows * fileRow);
      const bufs: GPUBuffer[] = [];
      const fusableQkv = /\.(attn_qkv|attn_gate|ssm_beta|ssm_alpha|attn_q|attn_k|attn_v)\.weight$/.test(name);
      const bufUsage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | (fusableQkv ? GPUBufferUsage.COPY_SRC : 0);
      for (const [si, sl] of plan.slices.entries()) {
        const b = this.buf('weight', { label: plan.single ? name : `${name}#${si}`, size: sl.bytes, usage: bufUsage });
        bufs.push(b);
        for (let r = sl.row0, end = sl.row0 + sl.rows; r < end; r += chunkRows) {
          const n = Math.min(chunkRows, end - r);
          const cap = sRaw.length; // read before the call: a detached array reports length 0
          const rv = (rawFrom as { readView?: (ti: GgufTensorInfo, at: number, len: number, fb: Uint8Array) => Promise<Uint8Array> }).readView;
          let raw: Uint8Array;
          if (rv) {
            raw = await rv(t, r * fileRow, n * fileRow, sRaw);
          } else {
            raw = await rawFrom.readInto(t, r * fileRow, sRaw.subarray(0, n * fileRow));
            sRaw = new Uint8Array(raw.buffer, 0, cap); // an in-place (BYOB) read may move the scratch to a new ArrayBuffer object
          }
          if (permHeads) raw = unpermuteRopeRows(raw, t.type, K, n, n / unit, sPerm);
          const gpu = repackInto(t.type, raw, sGpu);
          if (gpu.length !== n * gpuRow) throw Error(`gguf: ${name} chunk repacked to ${gpu.length} B, want ${n * gpuRow}`);
          this.device.queue.writeBuffer(b, (r - sl.row0) * gpuRow, gpu);
        }
      }
      loaded += t.byteLength; this.opts.onProgress?.({ phase: 'weights', loaded, total });
      const mm: GgmlMat = { buf: bufs[0], type: t.type, rows, K };
      if (!plan.single) mm.slices = plan.slices.map((sl, i) => ({ row0: sl.row0, m: { buf: bufs[i], type: t.type, rows: sl.rows, K } }));
      if (had && from === m && had.weightNames.has(name)) {
        if (K % had.blockSize) throw Error(`gguf: ${name} has ${K} inputs, not a whole number of ${had.blockSize} Hadamard blocks`);
        let perm: GdnPerm | undefined;
        if (had.gdnVGrouped && /\.ssm_out\.weight$/.test(name) && c.hybrid) {
          // the engine's value heads are llama.cpp's tiled order; the folded weight reads them grouped (see gguf/hadamard.ts)
          const Hv = c.hybrid.deltaHeads, Hk = c.hybrid.keyHeads ?? Hv;
          if (K !== Hv * 128) throw Error(`gguf: ${name} has ${K} inputs, the DeltaNet has ${Hv} value heads of 128`);
          if (Hv !== Hk) perm = { hd: 128, nk: Hk, rep: Hv / Hk };
        }
        mm.rot = { signOff: signOffset(had, K), perm };
        rotated.add(name);
      }
      if (had && from === m && had.inverseNames.has(name)) mm.latent = true;
      if (mm.slices) for (const sl of mm.slices) { sl.m.rot = mm.rot; sl.m.latent = mm.latent; }
      return mm;
    };

    // GGUF stores tensors in lexicographic name order (blk.0, blk.1, blk.10..19, blk.2...), not numeric layer order.
    // Streaming each file once in strictly ascending absOffset order lets coalescingReader fetch every byte sequentially with zero backward jumps.
    const permute = !c.hybrid && mIn.info.arch === 'llama';
    const preloadSequential = async (from: GgufTensorReader, rawFrom: GgufTensorReader, skipMtp: string | null) => {
      if (rawFrom.src.inMemory) return;
      const ordered = [...rawFrom.file.tensors.values()].sort((a, b) => a.absOffset - b.absOffset);
      for (const t of ordered) {
        if (skipMtp && t.name.startsWith(skipMtp)) continue;
        if (c.tied && t.name === 'output.weight') continue;
        if (t.name === 'rope_freqs.weight' || t.name.startsWith('prism.hadamard.')) continue;
        if (t.ne.length === 2 && !t.name.endsWith('ssm_conv1d.weight')) {
          if (!GPU_QUANTS[t.type]) continue;
          const permHeads = permute && /\.attn_q\.weight$/.test(t.name) ? c.heads : permute && /\.attn_k\.weight$/.test(t.name) ? c.kvHeads : 0;
          const mm = await loadMatNow(t.name, t.ne[1], t.ne[0], permHeads, from);
          preMats.set(matKey(rawFrom, t.name), mm);
        } else if (t.byteLength > 0 && t.byteLength <= 4 << 20) {
          if (t.type !== GGML.F32 && t.type !== GGML.F16) continue;
          preF32.set(matKey(rawFrom, t.name), await rawFrom.readF32(t.name));
        }
      }
    };
    await preloadSequential(m, mIn, !loadMtp ? mtpPrefix : null);
    if (!loadMtp && side && sideIn) await preloadSequential(side, sideIn, null);

    const mat = async (name: string, rowsWant: number, Kwant: number, permHeads = 0, from: GgufTensorReader = m): Promise<GgmlMat> => {
      const rawFrom = from === m ? mIn : from === side ? sideIn! : from;
      const k = matKey(rawFrom, name);
      const hit = preMats.get(k);
      if (hit) {
        preMats.delete(k);
        if (hit.K !== Kwant || hit.rows !== rowsWant) throw Error(`gguf: ${name} is ${hit.K}x${hit.rows}, the config needs ${Kwant}x${rowsWant}`);
        return hit;
      }
      return loadMatNow(name, rowsWant, Kwant, permHeads, from);
    };
    const vec = async (name: string, n: number, from: GgufTensorReader = m): Promise<GPUBuffer> => {
      const v = await from.readF32(name);
      if (v.length !== n) throw Error(`gguf: ${name} has ${v.length} values, expected ${n}`);
      return upload(name, new Uint8Array(v.buffer, v.byteOffset, v.byteLength));
    };
    const pair = (g: GgmlEntry, key: GPUBuffer): [GPUBuffer, GPUBuffer] => { this.ggml.set(key, g); return [key, key]; };
    const freeUnusedPreMats = () => {
      for (const mm of preMats.values()) {
        if (mm.slices) for (const sl of mm.slices) { this.vram.sub('weight', sl.m.buf.size); sl.m.buf.destroy(); }
        else { this.vram.sub('weight', mm.buf.size); mm.buf.destroy(); }
      }
      preMats.clear();
      preF32.clear();
    };
    const emb = await mat('token_embd.weight', c.vocab, c.hidden);
    this.embed = pair({ kind: 'mat', m: emb, mode: 'store', noBlk: true }, emb.buf);
    if (c.tied) this.head = this.embed;
    else { const h = await mat('output.weight', c.vocab, c.hidden); this.head = pair({ kind: 'mat', m: h, mode: 'store', noBlk: true }, h.buf); }
    this.finalNorm = await vec('output_norm.weight', c.hidden);
    const qd = c.heads * c.headDim, kvd = c.kvHeads * c.headDim;
    if (c.hybrid) {
      await this.loadGgufHybridLayers(m, { mat, vec, upload, pair });
      if (had) for (const n of had.weightNames) if (!rotated.has(n)) throw Error(`gguf: prism.hadamard lists ${n}, which the engine did not load as a matrix`);
      if (loadMtp) await this.loadGgufMtp(m, { mat, vec, upload, pair }, emb);
      else if (side) {
        await this.loadGgufMtp(side, { mat: (n, r, k, ph) => mat(n, r, k, ph, side), vec: (n, k) => vec(n, k, side), upload, pair }, emb);
        this.mtp!.fileBytes = side.info.fileBytes ?? this.mtp!.fileBytes;
      }
      freeUnusedPreMats();
      this.bytesLoaded = loaded; return;
    }
    if (had) throw Error('gguf: prism.hadamard is only wired for the qwen35 hybrid layers');
    if (side) throw Error('gguf: an MTP side-load is wired for the qwen35 hybrid only');
    for (let i = 0; i < c.layers; i++) {
      const p = `blk.${i}.`, lt = denseLayerTensors(file, i);
      const qkNormBuf = this.buf('weight', { label: `layers.${i}.qk_norm`, size: 2 * c.headDim * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      if (c.qkNorm) {
        const qn = await m.readF32(p + 'attn_q_norm.weight'), kn = await m.readF32(p + 'attn_k_norm.weight');
        if (qn.length !== c.headDim || kn.length !== c.headDim) throw Error(`gguf: ${p}attn_q_norm / attn_k_norm are not head_dim ${c.headDim} long`);
        const both = new Float32Array(2 * c.headDim); both.set(qn, 0); both.set(kn, c.headDim);
        this.device.queue.writeBuffer(qkNormBuf, 0, both);
      } else this.device.queue.writeBuffer(qkNormBuf, 0, new Float32Array(2 * c.headDim).fill(1));
      let qkv: [GPUBuffer, GPUBuffer];
      if (lt.fusedQkv) { const q = await mat(lt.qkv[0], qd + 2 * kvd, c.hidden); qkv = pair({ kind: 'mat', m: q, mode: 'store' }, q.buf); }
      else {
        const q = await mat(lt.qkv[0], qd, c.hidden, permute ? c.heads : 0), k = await mat(lt.qkv[1], kvd, c.hidden, permute ? c.kvHeads : 0), v = await mat(lt.qkv[2], kvd, c.hidden);
        qkv = pair({ kind: 'qkv3', parts: [q, k, v] }, q.buf);
      }
      // qwen2 / Qwen2.5 carry a bias on q, k and v (llama.cpp stores them as attn_{q,k,v}.bias, or fused as attn_qkv.bias); no other tensor has one.
      let qkvBias: GPUBuffer | undefined;
      const bq = p + 'attn_q.bias', bk = p + 'attn_k.bias', bv = p + 'attn_v.bias', bf = p + 'attn_qkv.bias';
      if (T.has(bf)) qkvBias = await vec(bf, qd + 2 * kvd);
      else if (T.has(bq) || T.has(bk) || T.has(bv)) {
        if (!(T.has(bq) && T.has(bk) && T.has(bv))) throw Error(`gguf: ${p} has some of attn_q / attn_k / attn_v bias but not all three`);
        const q = await m.readF32(bq), k = await m.readF32(bk), v = await m.readF32(bv);
        if (q.length !== qd || k.length !== kvd || v.length !== kvd) throw Error(`gguf: ${p}attn_{q,k,v}.bias lengths ${q.length}, ${k.length}, ${v.length} do not match ${qd}, ${kvd}, ${kvd}`);
        const all = new Float32Array(qd + 2 * kvd); all.set(q, 0); all.set(k, qd); all.set(v, qd + kvd);
        qkvBias = upload(p + 'qkv_bias', new Uint8Array(all.buffer));
      }
      const o = await mat(p + 'attn_output.weight', c.hidden, qd);
      let gateUp: [GPUBuffer, GPUBuffer];
      if (lt.fusedGateUp) { const gu = await mat(lt.up, 2 * c.intermediate, c.hidden); gateUp = pair({ kind: 'gu2', gate: gu, up: gu, gateRow0: 0, upRow0: c.intermediate }, gu.buf); }
      else { const g = await mat(lt.gate!, c.intermediate, c.hidden), u = await mat(lt.up, c.intermediate, c.hidden); gateUp = pair({ kind: 'gu2', gate: g, up: u, gateRow0: 0, upRow0: 0 }, g.buf); }
      const dn = await mat(p + 'ffn_down.weight', c.hidden, c.intermediate);
      const kvg = this.layerKv?.[i] ?? 0;
      const kvB = c.kvHeads * this.maxContext * decoderKvHeadRowBytes(c.headDim, kvg ? 'q8_0' : 'f16', kvg || KV_Q8_GROUP);
      const kvUsage = GPUBufferUsage.STORAGE | (resolvePrefixCacheOptions(this.opts.prefixCache) ? GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST : 0);
      this.layers.push({ qkv, qkvBias, o: pair({ kind: 'mat', m: o, mode: 'add' }, o.buf), gateUp, down: pair({ kind: 'mat', m: dn, mode: 'add' }, dn.buf),
        inNorm: await vec(p + 'attn_norm.weight', c.hidden), postNorm: await vec(p + 'ffn_norm.weight', c.hidden), qkNorm: qkNormBuf,
        k: this.buf('kv', { label: p + 'k', size: kvB, usage: kvUsage }), v: this.buf('kv', { label: p + 'v', size: kvB, usage: kvUsage }) });
    }
    freeUnusedPreMats();
    this.bytesLoaded = loaded;
  }

  /**
   * Row-fuse consecutive same-type matrices inside qkv3 projection groups into one contiguous GPU buffer
   * (zero net VRAM overhead: old buffers are destroyed after one copyBufferToBuffer submit; 100% bit-exact).
   * Eliminates tiny K/V and ssm_beta/ssm_alpha dispatches that under-utilize GPU cores during decode and verify.
   */
  private fuseGgufQkv(): void {
    const L = this.device.limits;
    const lim = L ? Math.min(L.maxStorageBufferBindingSize, L.maxBufferSize) : 1 << 27;
    const mergePair = (pair: [GPUBuffer, GPUBuffer], label: string) => {
      const entry = this.ggml.get(pair[0]);
      if (!entry || entry.kind !== 'qkv3' || entry.parts.length < 2) return;
      const merged: GgmlMat[] = [];
      const layerDestroy: GPUBuffer[] = [];
      let layerEnc: GPUCommandEncoder | null = null;
      let changed = false;
      for (let i = 0; i < entry.parts.length;) {
        const p0 = entry.parts[i];
        let j = i + 1;
        let bytes = p0.buf.size;
        let rows = p0.rows;
        while (j < entry.parts.length) {
          const pj = entry.parts[j];
          const sameRot = !p0.rot && !pj.rot;
          if (pj.type === p0.type && pj.K === p0.K && sameRot && !p0.slices && !pj.slices && !!pj.drafter === !!p0.drafter && bytes + pj.buf.size <= lim) {
            bytes += pj.buf.size;
            rows += pj.rows;
            j++;
          } else break;
        }
        if (j === i + 1) { merged.push(p0); i = j; continue; }
        changed = true;
        const fused = this.buf('weight', { label: `${label}.fused${i}`, size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        if (!layerEnc) layerEnc = this.device.createCommandEncoder({ label: 'gguf-fuse-qkv' });
        let off = 0;
        for (let k = i; k < j; k++) {
          const pk = entry.parts[k];
          layerEnc.copyBufferToBuffer(pk.buf, 0, fused, off, pk.buf.size);
          off += pk.buf.size;
          layerDestroy.push(pk.buf);
        }
        merged.push({ buf: fused, type: p0.type, rows, K: p0.K, ...(p0.drafter ? { drafter: true } : {}) });
        i = j;
      }
      if (!changed) return;
      if (layerEnc) {
        this.device.queue.submit([(layerEnc as GPUCommandEncoder).finish()]);
        for (const b of layerDestroy) { this.vram.sub('weight', b.size); b.destroy(); }
      }
      this.ggml.delete(pair[0]);
      const newKey = merged[0].buf;
      pair[0] = newKey;
      pair[1] = newKey;
      this.ggml.set(newKey, { kind: 'qkv3', parts: merged });
    };
    if (this.hy) {
      for (const [li, layer] of this.hl.entries()) {
        if (layer.kind === 'delta') mergePair(layer.proj, `blk.${li}.proj`);
        else mergePair(layer.qkv, `blk.${li}.qkv`);
      }
      if (this.mtp?.gguf) {
        const partBufs = () => { const g = this.ggml.get(this.mtp!.qkv[0]); return g?.kind === 'qkv3' ? g.parts.map((x) => x.buf) : []; };
        const before = new Set(partBufs());
        mergePair(this.mtp.qkv, 'mtp.qkv');
        this.mtp.gguf.keys = this.mtp.gguf.keys.filter((b) => !before.has(b)).concat(partBufs());
      }
    } else {
      for (const [li, layer] of this.layers.entries()) mergePair(layer.qkv, `blk.${li}.qkv`);
    }
  }

  /**
   * Load-time known-answer check for the fast GGML kernels: coalesced decode GEMVs (ggmlQ4FastWgsl for Q4_0, ggmlK1Wgsl for Q4_K / Q5_K C = 1,
   * and ggmlKMcWgsl for Q6_K C = 1 and K-quants C >= 2 on fast-sg32-f16) and register-blocked prefill GEMM (ggmlBlkWgsl on f16 tiers).
   * Runs the exact kernels and K sizes this model dispatches and falls back cleanly to the 0.5.0 generic GEMV / gemm.ts kernels (and verifyCols = 8
   * for K-quants) if any row is off or raises a WebGPU error. Untested GPU families never keep new fast kernels enabled when skipSelfTest is set.
   */
  private async verifyFastGgmlKernels(): Promise<void> {
    if (!this.hasF16) return;
    const isTestedVendor = isAppleAdapter(this.adapterInfo.vendor, this.adapterInfo.device) || isNvidiaAdapter(this.adapterInfo.vendor, this.adapterInfo.device);
    if (this.opts.skipSelfTest) {
      if (!isTestedVendor) { this.fastQ4 = false; this.fastQ2 = false; this.fastF32 = false; this.fastK = false; this.fastBlk = false; this.fastWhtSg = false; this.fastNormSg = false; this.vmax = undefined; }
      return;
    }
    const allowQ4 = this.reduce === 'subgroup' && this.fastQ4 && !isAppleAdapter(this.adapterInfo.vendor, this.adapterInfo.device);
    const allowQ2 = this.reduce === 'subgroup' && this.fastQ2 && !isAppleAdapter(this.adapterInfo.vendor, this.adapterInfo.device);
    const allowF32 = this.reduce === 'subgroup' && this.fastF32;
    const checkWhtSg = this.reduce === 'subgroup' && this.fastWhtSg && !!this.hdmd && this.hdmd.meta.blockSize === 512;
    const checkNormSg = this.reduce === 'subgroup' && this.fastNormSg;
    const specs: FastGgmlCase[] = [];
    const blkSpecs: FastGgmlBlkCase[] = [];
    const seen = new Set<string>(), blkSeen = new Set<string>();
    // Compact probe K keeps the exact warp-tail (Q4_0) or super-block parity (K-quants) while avoiding redundant large-K CPU/GPU work.
    const probeK = (type: number, K: number, isBlk: boolean): number => {
      if (isBlk) return K <= 512 ? K : 512;
      if (type === GGML.Q4_0) return K <= 512 ? K : (K % 256 === 0 ? 512 : 256 + (K % 256));
      if (isKMcGpuType(type)) return K <= 768 ? K : ((K / 256) % 2 === 0 ? 512 : 768);
      return K <= 512 ? K : 512;
    };
    const add = (type: number, mode: GgmlMode, C: number, K: number, grouped = false) => {
      if (this.reduce !== 'subgroup') return;
      if (type === GGML.Q4_0 && !allowQ4) return;
      if (type !== GGML.Q4_0 && !isKMcGpuType(type)) return;
      const pk = probeK(type, K, false);
      const key = `${type}:${mode}:${C}:${grouped ? 1 : 0}:${pk}`;
      if (seen.has(key)) return;
      seen.add(key);
      specs.push({ type, mode, C, K: pk, ...(grouped ? { grouped: true } : {}) });
    };
    const addBlk = (type: number, mode: GgmlMode, K: number, type2?: number, out16 = true) => {
      const t2 = mode === 'swiglu' && type2 !== undefined && type2 !== type ? type2 : undefined;
      if (!this.useGgmlBlk(type, t2)) return;
      const pk = probeK(type, K, true);
      const o16 = mode === 'swiglu' ? out16 : false;
      const key = `${type}:${t2 ?? type}:${mode}:${o16 ? 1 : 0}:${pk}`;
      if (blkSeen.has(key)) return;
      blkSeen.add(key);
      blkSpecs.push({ type, type2: t2, mode, K: pk, ...(mode === 'swiglu' ? { out16: o16 } : {}) });
    };
    // q2McGroups splits C > 6 into groups of <= 6 (C = 7 -> 4+3, C = 16 -> 6+5+5). Probing C in {1..6} plus grouped C = 7 (col0 = 4 > 0, reusing the C = 4 and C = 3 pipelines) covers every k1 / kMc width and col0 > 0.
    // Also track the model's longest row K per fast decode type so one C = 1 check always runs at full model K (P2-1).
    const maxKByType = new Map<number, { mode: GgmlMode; K: number }>();
    const trackMaxK = (type: number, mode: GgmlMode, K: number) => {
      if (this.reduce !== 'subgroup') return;
      if (type === GGML.Q4_0 && !allowQ4) return;
      if (type !== GGML.Q4_0 && !isKMcGpuType(type)) return;
      const cur = maxKByType.get(type);
      if (!cur || K > cur.K) maxKByType.set(type, { mode, K });
    };
    const addMode = (type: number, mode: GgmlMode, K: number) => {
      trackMaxK(type, mode, K);
      if (type === GGML.Q4_0) { add(type, mode, 1, K); return; }
      for (const C of [1, 2, 3, 4, 5, 6]) add(type, mode, C, K);
      add(type, mode, 7, K, true);
    };
    const maxQ2Fc1 = new Map<number, { mode: 'store' | 'add'; K: number }>();
    const addQ2 = (type: number, mode: 'store' | 'add', rows: number, K: number) => {
      if (allowF32 && type === GGML.F32) {
        const pk = K <= 512 ? K : 512;
        const kf = `f32f:${mode}:${pk}`;
        if (!seen.has(kf)) { seen.add(kf); specs.push({ type, mode, C: 1, K: pk, fastF32: true }); }
        const cur = maxKByType.get(type);
        if (!cur || K > cur.K) maxKByType.set(type, { mode, K });
        return;
      }
      if (!allowQ2 || !isTwoBitGpuType(type)) return;
      if (rows <= 2560 && K >= 2560) {
        const pk = K <= 1024 ? K : 1024;
        const k1 = `q2sk:${type}:${mode}:${pk}`;
        if (!seen.has(k1)) { seen.add(k1); specs.push({ type, mode, C: 1, K: pk, q2SplitK: true }); }
        const cur = maxKByType.get(type);
        if (!cur || K > cur.K) maxKByType.set(type, { mode, K });
      } else if (rows > 2560) {
        const pk = probeK(type, K, false);
        const k2 = `q2fc1:${type}:${mode}:${pk}`;
        if (!seen.has(k2)) { seen.add(k2); specs.push({ type, mode, C: 1, K: pk, q2FastC1: true }); }
        const cur = maxQ2Fc1.get(type);
        if (!cur || K > cur.K) maxQ2Fc1.set(type, { mode, K });
      }
    };
    for (const g of this.ggml.values()) {
      if (g.kind === 'mat') {
        const modes: ('store' | 'add')[] = g.mode ? [g.mode] : ['store', 'add'];
        for (const mode of modes) {
          addMode(g.m.type, mode, g.m.K);
          addQ2(g.m.type, mode, g.m.rows, g.m.K);
          if (!g.noBlk) addBlk(g.m.type, mode, g.m.K);
        }
      } else if (g.kind === 'qkv3') {
        for (const p of g.parts) {
          addMode(p.type, 'store', p.K);
          addQ2(p.type, 'store', p.rows, p.K);
          addBlk(p.type, 'store', p.K);
        }
      } else {
        if (g.gate.type === g.up.type) addMode(g.gate.type, 'swiglu', g.gate.K);
        addBlk(g.gate.type, 'swiglu', g.gate.K, g.up.type, true);
        if (!this.cfg?.hybrid) addBlk(g.gate.type, 'swiglu', g.gate.K, g.up.type, false);
      }
    }
    for (const [type, { mode, K }] of maxKByType) {
      if (type === GGML.F32) {
        if (K > 512) specs.push({ type, mode, C: 1, K, fastF32: true });
      } else if (isTwoBitGpuType(type)) {
        if (K > 1024) specs.push({ type, mode, C: 1, K, q2SplitK: true });
      } else if (K > probeK(type, K, false)) {
        specs.push({ type, mode, C: 1, K });
      }
    }
    for (const [type, { mode, K }] of maxQ2Fc1) {
      if (K > probeK(type, K, false)) specs.push({ type, mode, C: 1, K, q2FastC1: true });
    }
    if (!specs.length && !blkSpecs.length && !checkWhtSg && !checkNormSg) return;
    const res = await runFastGgmlSelfTest(this.device, specs, {
      pipe: (n, c) => this.pipe(n, c),
      pipeAsync: (n, c) => this.pipeAsync(n, c),
      blkCases: blkSpecs,
      checkWhtSg,
      checkNormSg,
    });
    this.adapterInfo.fastLoadProbeMs = res.ms.toFixed(1);
    if (specs.some((s) => s.type === GGML.Q4_0)) {
      if (!res.q4Ok) { this.fastQ4 = false; this.adapterInfo.fastQ4 = `fallback: ${res.q4Reason}`; }
      else this.adapterInfo.fastQ4 = 'verified';
    }
    if (specs.some((s) => s.q2SplitK || s.q2FastC1)) {
      if (!res.q2Ok) { this.fastQ2 = false; this.adapterInfo.fastQ2 = `fallback: ${res.q2Reason}`; }
      else this.adapterInfo.fastQ2 = 'verified';
    }
    if (specs.some((s) => s.fastF32)) {
      if (!res.f32Ok) { this.fastF32 = false; this.adapterInfo.fastF32 = `fallback: ${res.f32Reason}`; }
      else this.adapterInfo.fastF32 = 'verified';
    }
    if (specs.some((s) => isKMcGpuType(s.type))) {
      if (!res.kOk) { this.fastK = false; this.vmax = undefined; this.adapterInfo.fastK = `fallback: ${res.kReason}`; }
      else this.adapterInfo.fastK = 'verified';
    }
    if (blkSpecs.length) {
      if (!res.blkOk) { this.fastBlk = false; this.adapterInfo.fastBlk = `fallback: ${res.blkReason}`; }
      else this.adapterInfo.fastBlk = 'verified';
    }
    if (checkWhtSg) {
      if (!res.whtSgOk) { this.fastWhtSg = false; this.adapterInfo.fastWhtSg = `fallback: ${res.whtSgReason}`; }
      else this.adapterInfo.fastWhtSg = 'verified';
    }
    if (checkNormSg) {
      if (!res.normSgOk) { this.fastNormSg = false; this.pipes.delete('cast-f16-norm'); this.adapterInfo.fastNormSg = `fallback: ${res.normSgReason}`; }
      else this.adapterInfo.fastNormSg = 'verified';
    }
  }

  /**
   * Qwen3.5 (`qwen35`) layers from GGUF tensors (llama.cpp's names; the layouts match the purrview-g32 export, see scripts/export-qwen35-g32.py):
   *   DeltaNet:  proj = attn_qkv (q | k | v) | attn_gate (z) | ssm_beta (b) | ssm_alpha (a), as four GGML matrices read in one store GEMV / GEMM
   *              (they may be different GGML types); conv_w = ssm_conv1d [6144, 4]; dn_gp = A_log | dt_bias with A_log = ln(-ssm_a) (llama.cpp
   *              stores ssm_a = -exp(A_log)); dn_norm = ssm_norm (plain); o = ssm_out.
   *   attention: qkv = attn_q ([q | gate] per head) | attn_k | attn_v; q_norm / k_norm / every layer norm are already (1 + w) in the GGUF (the converter adds the 1).
   *   both:      inNorm = attn_norm, postNorm = post_attention_norm, gate | up | down as in the dense layers.
   */
  private async loadGgufHybridLayers(m: GgufModel, h: {
    mat: (name: string, rows: number, K: number, permHeads?: number) => Promise<GgmlMat>;
    vec: (name: string, n: number) => Promise<GPUBuffer>;
    upload: (label: string, bytes: Uint8Array) => GPUBuffer;
    pair: (g: GgmlEntry, key: GPUBuffer) => [GPUBuffer, GPUBuffer];
  }): Promise<void> {
    const c = this.cfg, hy = c.hybrid!, H = hy.deltaHeads, HD = H * 128, CH = deltaConvCh(H, hy.keyHeads);
    const qd = c.heads * c.headDim, kvd = c.kvHeads * c.headDim;
    const { state, conv } = deltaLayerStateBytes(c), kvB = c.kvHeads * this.maxContext * c.headDim * 2;
    const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    for (let i = 0; i < c.layers; i++) {
      const p = `blk.${i}.`;
      const gate = await h.mat(p + 'ffn_gate.weight', c.intermediate, c.hidden), up = await h.mat(p + 'ffn_up.weight', c.intermediate, c.hidden);
      const gateUp = h.pair({ kind: 'gu2', gate, up, gateRow0: 0, upRow0: 0 }, gate.buf);
      const dn = await h.mat(p + 'ffn_down.weight', c.hidden, c.intermediate);
      const down = h.pair({ kind: 'mat', m: dn, mode: 'add' }, dn.buf);
      const inNorm = await h.vec(p + 'attn_norm.weight', c.hidden), postNorm = await h.vec(p + 'post_attention_norm.weight', c.hidden);
      if (hy.layerTypes[i] === 'delta') {
        const parts = [await h.mat(p + 'attn_qkv.weight', CH, c.hidden), await h.mat(p + 'attn_gate.weight', HD, c.hidden),
          await h.mat(p + 'ssm_beta.weight', H, c.hidden), await h.mat(p + 'ssm_alpha.weight', H, c.hidden)];
        const proj = h.pair({ kind: 'qkv3', parts }, parts[0].buf);
        const o = await h.mat(p + 'ssm_out.weight', c.hidden, HD);
        const convW = await h.vec(p + 'ssm_conv1d.weight', CH * 4);
        const ssmA = await m.readF32(p + 'ssm_a'), dtb = await m.readF32(p + 'ssm_dt.bias'), gnw = await h.vec(p + 'ssm_norm.weight', 128);
        if (ssmA.length !== H || dtb.length !== H) throw Error(`gguf: ${p}ssm_a / ssm_dt.bias have ${ssmA.length} / ${dtb.length} values, the layer has ${H} heads`);
        const gp = new Float32Array(2 * H);
        for (let k = 0; k < H; k++) { if (!(ssmA[k] < 0)) throw Error(`gguf: ${p}ssm_a[${k}] = ${ssmA[k]} is not negative (expected -exp(A_log))`); gp[k] = Math.fround(Math.log(-ssmA[k])); gp[H + k] = dtb[k]; }
        this.hl.push({ kind: 'delta', o: h.pair({ kind: 'mat', m: o, mode: 'add' }, o.buf), gateUp, down, inNorm, postNorm, proj, convW, gp: h.upload(p + 'dn_gp', new Uint8Array(gp.buffer)), gnw,
          S: this.buf('kv', { label: p + 'dn_state', size: state, usage: SU }),
          conv: [this.buf('kv', { label: p + 'dn_conv0', size: conv, usage: SU }), this.buf('kv', { label: p + 'dn_conv1', size: conv, usage: SU })] });
      } else {
        const q = await h.mat(p + 'attn_q.weight', 2 * qd, c.hidden), k = await h.mat(p + 'attn_k.weight', kvd, c.hidden), v = await h.mat(p + 'attn_v.weight', kvd, c.hidden);
        const qkv = h.pair({ kind: 'qkv3', parts: [q, k, v] }, q.buf);
        const o = await h.mat(p + 'attn_output.weight', c.hidden, qd);
        const qn = await m.readF32(p + 'attn_q_norm.weight'), kn = await m.readF32(p + 'attn_k_norm.weight');
        if (qn.length !== c.headDim || kn.length !== c.headDim) throw Error(`gguf: ${p}attn_q_norm / attn_k_norm are not head_dim ${c.headDim} long`);
        const both = new Float32Array(2 * c.headDim); both.set(qn, 0); both.set(kn, c.headDim);
        const qkNorm = this.buf('weight', { label: `layers.${i}.qk_norm`, size: 2 * c.headDim * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this.device.queue.writeBuffer(qkNorm, 0, both);
        this.hl.push({ kind: 'attn', o: h.pair({ kind: 'mat', m: o, mode: 'add' }, o.buf), gateUp, down, inNorm, postNorm, qkv, qkNorm,
          k: this.buf('kv', { label: p + 'k', size: kvB, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }),
          v: this.buf('kv', { label: p + 'v', size: kvB, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }) });
      }
    }
  }

  /**
   * Wave 2B: the native MTP layer a GGUF stores after its trunk (blk.{layers}: nextn.eh_proj / enorm / hnorm / shared_head_norm plus one gated
   * full-attention block; plain Q8_0 in Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf, outside prism.hadamard.weight_names) as the drafter of drafter
   * 'mtp'. The forward is the attachMtp() head's: fc([enorm(embed(x_{t+1})), hnorm(H_t)]) (embedding first, H_t the trunk's final-norm row),
   * one attention layer with its own KV cache, shared_head_norm, then the tied output table. Its matrices stream through the loader's scratch
   * like the trunk's and run through the same GGML GEMV kernels; the embedding gather and the head are the trunk's own (row slices included).
   */
  private async loadGgufMtp(m: GgufTensorReader, h: {
    mat: (name: string, rows: number, K: number, permHeads?: number) => Promise<GgmlMat>;
    vec: (name: string, n: number) => Promise<GPUBuffer>;
    upload: (label: string, bytes: Uint8Array) => GPUBuffer;
    pair: (g: GgmlEntry, key: GPUBuffer) => [GPUBuffer, GPUBuffer];
  }, emb: GgmlMat): Promise<void> {
    const c = this.cfg, H = c.hidden, qd = c.heads * c.headDim, kvd = c.kvHeads * c.headDim, p = `blk.${c.layers}.`, T = m.file.tensors;
    const nextn = 'info' in m && 'nextnLayers' in (m as GgufModel).info ? (m as GgufModel).info.nextnLayers : 1; // a side-load holds exactly one (checkMtpSideLoadFile)
    if (nextn !== 1) throw Error(`gguf: the file has ${nextn} nextn (MTP) layers; the engine drafts with exactly one`);
    if (!c.hybrid) throw Error('gguf: nextn (MTP) layers are wired for the qwen35 hybrid only');
    if (!T.has(p + 'nextn.eh_proj.weight')) throw Error(`gguf: nextn_predict_layers is 1 but ${p}nextn.eh_proj.weight is missing`);
    if (H % 64 !== 0 || c.headDim !== 256 || a256QkvRows(c.heads, c.kvHeads) !== 2 * qd + 2 * kvd) throw Error('gguf: the MTP layer needs hidden % 64 == 0 and 256 wide gated attention heads');
    let fileBytes = 0;
    for (const t of T.values()) if (t.name.startsWith(p)) fileBytes += Math.max(0, t.byteLength);
    const keys: GPUBuffer[] = [];
    const reg = (g: GgmlEntry, mats: GgmlMat[]): [GPUBuffer, GPUBuffer] => { for (const x of mats) keys.push(x.buf); return h.pair(g, mats[0].buf); };
    const one = async (name: string, rows: number, K: number) => { const x = await h.mat(p + name, rows, K); return reg({ kind: 'mat', m: x }, [x]); };
    const fc = await one('nextn.eh_proj.weight', H, 2 * H);
    const q = await h.mat(p + 'attn_q.weight', 2 * qd, H), k = await h.mat(p + 'attn_k.weight', kvd, H), v = await h.mat(p + 'attn_v.weight', kvd, H);
    const qkv = reg({ kind: 'qkv3', parts: [q, k, v] }, [q, k, v]);
    const o = await one('attn_output.weight', H, qd);
    const gate = await h.mat(p + 'ffn_gate.weight', c.intermediate, H), up = await h.mat(p + 'ffn_up.weight', c.intermediate, H);
    const gateUp = reg({ kind: 'gu2', gate, up, gateRow0: 0, upRow0: 0 }, [gate, up]);
    const down = await one('ffn_down.weight', H, c.intermediate);
    for (const x of [fc, qkv, o, gateUp, down]) { const g = this.ggml.get(x[0])!; for (const mm of g.kind === 'mat' ? [g.m] : g.kind === 'qkv3' ? g.parts : [g.gate, g.up]) { if (mm.rot) throw Error('gguf: a Hadamard-folded MTP matrix is not wired'); mm.drafter = true; } }
    const vk = async (name: string) => { const b = await h.vec(p + name, H); keys.push(b); return b; };
    const inNorm = await vk('attn_norm.weight'), postNorm = await vk('post_attention_norm.weight'), norm = await vk('nextn.shared_head_norm.weight');
    const ne = await vk('nextn.enorm.weight'), nh = await vk('nextn.hnorm.weight');
    const qn = await m.readF32(p + 'attn_q_norm.weight'), kn = await m.readF32(p + 'attn_k_norm.weight');
    if (qn.length !== c.headDim || kn.length !== c.headDim) throw Error(`gguf: ${p}attn_q_norm / attn_k_norm are not head_dim ${c.headDim} long`);
    const both = new Float32Array(2 * c.headDim); both.set(qn, 0); both.set(kn, c.headDim);
    const qkNorm = h.upload(p + 'qk_norm', new Uint8Array(both.buffer)); keys.push(qkNorm);
    // The draft head: the tied output table, whole (headGemv, row slices included) or hotN of its rows in one GEMV: rows the trunk's logits pick every round
    // ('guided', through the hot_rows map; the table must be one buffer), or the first hotN (inside the first slice).
    const embQ = gpuQuant(emb.type), heavy = (embQ.gpuWords * 4) / embQ.blockElems >= 0.5;
    const wantGuided = (this.opts.ggufMtpRows ?? (heavy ? 'guided' : 'prefix')) === 'guided' && !emb.slices;
    const hotN = this.opts.ggufMtpHot ?? Math.min(c.vocab, wantGuided ? GGUF_MTP_GUIDED : heavy ? GGUF_MTP_HOT_HEAVY : GGUF_MTP_HOT);
    if (!Number.isInteger(hotN) || hotN < 256 || hotN > c.vocab || (hotN !== c.vocab && hotN % 256 !== 0)) throw Error(`gguf: ggufMtpHot ${hotN} is not a multiple of 256 in 256..${c.vocab}`);
    let head: 'full' | GgmlEntry = 'full';
    if (hotN < c.vocab) {
      const base = emb.slices ? emb.slices[0].m : emb;
      if (hotN > base.rows) throw Error(`gguf: ggufMtpHot ${hotN} is larger than the first ${base.rows} row slice of the output table`);
      head = { kind: 'mat', m: { buf: base.buf, type: base.type, rows: hotN, K: base.K, rot: emb.rot, latent: emb.latent }, mode: 'store', noBlk: true };
    }
    const owned: MtpState['owned'] = [];
    const mk = (label: string, size: number, cat: DecoderVramCategory = 'activation') => {
      const sz = Math.max(16, Math.ceil(size / 16) * 16);
      const b = this.buf(cat, { label, size: sz, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      owned.push({ b, cat, size: sz });
      return b;
    };
    const hotRows = mk('mtp.hot_rows', hotN * 4, 'weight');
    this.device.queue.writeBuffer(hotRows, 0, Int32Array.from({ length: hotN }, (_, i) => i));
    let guide: MtpState['guide'];
    if (wantGuided && hotN <= c.vocab - 4) { // room for the end ids (at most 4), which are never drafted
      const sz = draftRowsScratch({ vocab: c.vocab, rows: hotN, core: 0, eos: [] });
      guide = { core: Math.min(GGUF_MTP_CORE, Math.floor(hotN / 3)), hist: mk('mtp.rows_hist', sz.hist), plan: mk('mtp.rows_plan', sz.plan) };
    }
    let weightBytes = 0;
    for (const b of keys) weightBytes += b.size;
    this.mtp = {
      fc, qkv, o, gateUp, down, inNorm, postNorm, qkNorm, norm, ne, nh,
      hot: this.head, hotRows, hotN, ...this.mtpBuffers(mk, hotN),
      owned, weightBytes, fileBytes, gguf: { head, keys }, guide,
    };
    this.mtpDrafter = this.makeMtpDrafter();
    if (!this.featBuf) this.featBuf = this.buf('activation', { label: 'eagle-features', size: PREFILL_GEMV_COLS * H * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  }

  /** The MTP head's own KV cache and per-column scratch (attachMtp and the GGUF MTP layer). */
  private mtpBuffers(mk: (label: string, size: number, cat: DecoderVramCategory) => GPUBuffer, hotN: number) {
    const c = this.cfg, H = c.hidden, A: DecoderVramCategory = 'activation', kvB = c.kvHeads * this.maxContext * c.headDim * 2;
    return {
      k: mk('mtp.k', kvB, 'kv'), v: mk('mtp.v', kvB, 'kv'),
      tok: mk('mtp.tok', 64, A), draft: mk('mtp.draft', 64, A), idx: mk('mtp.idx', 64, A),
      e: mk('mtp.e', PREFILL_GEMV_COLS * H * 4, A), hid: mk('mtp.hid', PREFILL_GEMV_COLS * H * 4, A), fuse: mk('mtp.fuse', PREFILL_GEMV_COLS * 2 * H * (this.hasF16 ? 2 : 4), A),
      z: mk('mtp.z', PREFILL_GEMV_COLS * H * 4, A), logits: mk('mtp.logits', hotN * 4, A),
      promptH: mk('mtp.promptH', this.maxCols * H * 4, A), promptTok: mk('mtp.promptTok', this.maxContext * 4, A), boundH: mk('mtp.boundH', H * 4, A),
    };
  }

  /**
   * Guided draft rows: rewrite mtp.hot_rows from the trunk's logits at the last kept column (the verify pass of the round before, or the prefill's column
   * that generateIds copied there). Three dispatches at the start of every round (kernels/draftRows.ts).
   */
  private encodeDraftRows(g: GresState) {
    const m = this.mtp!, q = m.guide!, l = this.vfy!.logits, c: DraftRowsConfig = { vocab: this.cfg.vocab, rows: m.hotN, core: q.core, eos: g.cfg.eos };
    const tag = `v${c.vocab}-n${c.rows}-c${c.core}-e${c.eos.join('.')}`, n = draftRowsChunks(c);
    this.dispatch(null, this.pipe(`draft-rows-hist-${tag}`, () => draftRowsHistWgsl(c, SPEC.FEAT, SPEC.LAST)), [l, g.spec, q.hist], [n, 1, 1]);
    this.dispatch(null, this.pipe(`draft-rows-cut-${tag}`, () => draftRowsCutWgsl(c)), [q.hist, q.plan], [1, 1, 1]);
    this.dispatch(null, this.pipe(`draft-rows-write-${tag}`, () => draftRowsWriteWgsl(c, SPEC.FEAT, SPEC.LAST)), [l, g.spec, q.plan, m.hotRows], [n, 1, 1]);
  }

  /** The MTP draft head over x16 (one column) into mtp.logits: the attachMtp() hot head, or the GGUF layer's tied table (whole, guided rows or its prefix). */
  private encodeMtpDraftHead(pass: GPUComputePassEncoder | null) {
    const m = this.mtp!, gg = m.gguf, H = this.cfg.hidden;
    if (!gg) this.gemv(pass, 'head', 'store', m.hot, { buffer: this.bufs.x16 }, { buffer: m.logits }, m.hotN, H, 1);
    else if (gg.head === 'full') this.headGemv(pass, m.logits, 1);
    else this.gemvGgml(pass, gg.head, 'store', { buffer: this.bufs.x16 }, { buffer: m.logits }, m.hotN, H, 1, false, undefined, undefined, undefined, m.guide && m.hotRows);
  }

  /** Rotate the T rows of K activations of `x` into the `xrot` scratch (sign vector, GDN head permutation, blockwise Walsh-Hadamard) for a folded weight. */
  private rotateInput(pass: GPUComputePassEncoder | null, x: GPUBufferBinding, K: number, T: number, rot: NonNullable<GgmlMat['rot']>): GPUBufferBinding {
    const hd = this.hdmd;
    if (!hd || !this.bufs.xrot) throw Error('decoder: a Hadamard-folded weight needs the Hadamard metadata and the xrot scratch');
    const o: HadamardKernelOpts = { block: hd.meta.blockSize, xf16: this.hasF16, perm: !!rot.perm, sg: this.reduce === 'subgroup' && this.fastWhtSg };
    this.wht(pass, o, x, this.bufs.xrot, this.uniform(hadamardParams({ K, T, xStride: K, dstStride: K, signOff: rot.signOff, perm: rot.perm })), K, T);
    return { buffer: this.bufs.xrot };
  }

  /** One blockwise Walsh-Hadamard transform: one dispatch up to a 512 block, stage 'a' then stage 'b' through the xwht f32 scratch above (same uniform for both). */
  private wht(pass: GPUComputePassEncoder | null, o: HadamardKernelOpts, src: GPUBuffer | GPUBufferBinding, dst: GPUBuffer, u: GPUBuffer, K: number, T: number) {
    const signs = this.hdmd!.signs;
    if (hadamardStages(o.block) === 1) { this.dispatch(pass, this.pipe(hadamardName(o), () => hadamardWgsl(o)), [src, signs, dst, u], hadamardGrid(K, T, o.block)); return; }
    const scratch = this.bufs.xwht;
    if (!scratch) throw Error(`decoder: a ${o.block} wide Hadamard block needs the xwht scratch`);
    const a: HadamardKernelOpts = { ...o, stage: 'a' }, b: HadamardKernelOpts = { ...o, stage: 'b' };
    this.dispatch(pass, this.pipe(hadamardName(a), () => hadamardWgsl(a)), [src, signs, scratch, u], hadamardGrid(K, T, o.block, 'a'));
    this.dispatch(pass, this.pipe(hadamardName(b), () => hadamardWgsl(b)), [scratch, signs, dst, u], hadamardGrid(K, T, o.block, 'b'));
  }

  /** Shared GgmlGemvOpts builder so gemvGgml(), precompile(), and kernelBuildHash() always select identical kernels. */
  private ggmlGemvOpts(type: number, mode: GgmlMode, C: number, out16: boolean, type2?: number): GgmlGemvOpts {
    return {
      type, type2, C, mode, xf16: this.hasF16, out16: out16 && this.hasF16,
      reduce: this.reduce === 'subgroup' ? 'subgroup' : 'workgroup',
      fastQ4: this.fastQ4, fastK: this.fastK,
    };
  }

  /** Discrete-GPU Q2_0 C = 1 selector and coalesced F32 C = 1 selector (DeltaNet ssm_beta / ssm_alpha). */
  private applyFastQ2(o: GgmlGemvOpts, type: number, mode: GgmlMode, rows: number, K: number, C: number, lora?: LoraGpuSite): void {
    if (C !== 1 || mode === 'swiglu' || lora) return;
    if (this.fastF32 && type === GGML.F32) { o.fastF32 = true; return; }
    if (!this.fastQ2 || !isTwoBitGpuType(type)) return;
    if (rows <= 2560 && K >= 2560) o.q2SplitK = true;
    else if (rows > 2560) o.q2FastC1 = true;
  }

  /** One GEMV over GGUF weights (gguf/wgsl.ts): the same roles and modes as the g32 `gemv`. */
  private gemvGgml(pass: GPUComputePassEncoder | null, g: GgmlEntry, mode: GemvMode, x: GPUBufferBinding, dst: GPUBufferBinding, rows: number, K: number, C: number, out16: boolean, part?: 'gate' | 'up', dstStride?: number,
    lora?: LoraGpuSite, rowMap?: GPUBuffer) {
    // `lora`: the active adapter's site of this matrix; its h (A x) is already in the LoRA scratch, and every dispatch below adds B h in its epilogue (GgmlGemvOpts.lora).
    // `rowMap`: the matrix row of every output row (GgmlGemvOpts.rowMap; one matrix, store, C = 1).
    const base = (type: number, m: GgmlMode, o16: boolean, type2?: number): GgmlGemvOpts => ({ ...this.ggmlGemvOpts(type, m, C, o16, type2), ...(lora ? { lora: { nd: m === 'swiglu' ? 2 : 1 } as const } : {}) });
    // Hadamard-folded weights read the rotated activations; one rotation serves every folded matrix of this call (an unfolded part reads `x`).
    let xr: GPUBufferBinding | null = null;
    const run = (m: GgmlMat, mode2: GgmlMode, rowsN: number, dstOff: number, o16: boolean, up?: { m: GgmlMat; r0: number; r1: number }, r0 = 0) => {
      // gate and up may be stored in different GGML types (a Q4_K gate with a Q6_K or F16 up); the up matrix then has its own row stride.
      const o = base(m.type, mode2, o16, up && up.m.type !== m.type ? up.m.type : undefined);
      this.applyFastQ2(o, m.type, mode2, rowsN, m.K, C, lora);
      if (rowMap) { o.rowMap = true; o.q2SplitK = o.fastF32 = undefined; }
      if (up && !m.rot !== !up.m.rot) throw Error('decoder: a gate | up pair is either both Hadamard-folded or neither');
      const xin = m.rot ? (xr ??= this.rotateInput(pass, x, K, C, m.rot)) : x;
      const u = this.uniform(ggmlGemvParams({ rows: rowsN, K: m.K, type: m.type, type2: o.type2, xStride: K, dstStride: dstStride ?? rows, dstOff, rowOff0: up ? up.r0 : r0, rowOff1: up ? up.r1 : 0 }));
      if (C > 1 && (q2McEligible(o) || kMcEligible(o))) {
        // multi-column fast kernels (word-fold 2-bit and coalesced K-quant): one dispatch per column group (one group up to Q2_MC_GROUP columns)
        for (const [col0, cols] of q2McGroups(C)) {
          const go = { ...o, C: cols }, gu = col0 === 0 ? u : this.uniform(ggmlGemvParams({ rows: rowsN, K: m.K, type: m.type, xStride: K, dstStride: dstStride ?? rows, dstOff, rowOff0: up ? up.r0 : r0, rowOff1: up ? up.r1 : 0, col0 }));
          const ge: (GPUBuffer | GPUBufferBinding)[] = up ? [m.buf, up.m.buf, xin, dst, gu] : [m.buf, xin, dst, gu];
          if (lora) ge.push(lora.B, this.loraScratch!.h, lora.ltab);
          this.dispatch(pass, this.pipe(ggmlGemvName(go), () => ggmlGemvWgsl(go)), ge, ggmlGemvGrid(Math.ceil(rowsN / ggmlGemvRowTile(go))));
        }
        return;
      }
      if (m.drafter && m.type === GGML.Q4_0 && C > 1 && !up && mode2 !== 'swiglu' && !lora && this.reduce === 'subgroup' && this.hasF16) {
        this.dispatch(pass, this.pipe(`ggml-Q4_0-q4mc-${mode2}-c${C}`, () => ggmlQ4McWgsl({ C, mode: mode2 })), [m.buf, xin, dst, u], ggmlGemvGrid(Math.ceil(rowsN / ((Q4_MC.wg / Q4_MC.KL) * Q4_MC.R))));
        return;
      }
      const ent: (GPUBuffer | GPUBufferBinding)[] = up ? [m.buf, up.m.buf, xin, dst, u] : [m.buf, xin, dst, u];
      if (lora) ent.push(lora.B, this.loraScratch!.h, lora.ltab);
      if (rowMap) ent.push(rowMap);
      this.dispatch(pass, this.pipe(ggmlGemvName(o), () => ggmlGemvWgsl(o)), ent, ggmlGemvGrid(Math.ceil(rowsN / ggmlGemvRowTile(o))));
    };
    if (g.kind === 'mat') {
      if (mode === 'swiglu' || g.m.K !== K || g.m.rows !== rows) throw Error(`decoder: GGUF matrix ${g.m.rows}x${g.m.K} does not match the ${mode} GEMV ${rows}x${K}`);
      run(g.m, mode, rows, 0, false);
    } else if (g.kind === 'qkv3') {
      if (mode !== 'store') throw Error('decoder: the split q | k | v matrices are a store GEMV');
      let off = 0;
      for (const m of g.parts) { run(m, 'store', m.rows, off, false); off += m.rows; }
      if (off !== rows) throw Error(`decoder: q | k | v rows ${off} do not match ${rows}`);
    } else if (part) {
      // LoRA split path: one of gate | up as a plain store GEMV (its delta is added before the activation, see gateUpSplit).
      if (g.gate.K !== K) throw Error('decoder: the gate | up matrices do not match the GEMV input');
      if (part === 'gate') run(g.gate, 'store', rows, 0, false, undefined, g.gateRow0); else run(g.up, 'store', rows, 0, false, undefined, g.upRow0);
    } else {
      if (mode !== 'swiglu' || g.gate.K !== K) throw Error('decoder: the gate | up matrices are the swiglu GEMV');
      run(g.gate, 'swiglu', rows, 0, out16, { m: g.up, r0: g.gateRow0, r1: g.upRow0 });
    }
  }

  /** Embedding gather of `T` token ids into f32 rows of `out`. */
  private encodeEmbed(pass: GPUComputePassEncoder | null, ids: GPUBuffer, out: GPUBuffer, T: number) {
    const c = this.cfg, g = this.ggml.get(this.embed[0]);
    if (g && g.kind === 'mat') {
      const m = g.m;
      // One gather dispatch per row slice (one for a table that fits a binding): each writes the columns whose id is in its [rowStart, rowEnd).
      const gather = (dst: GPUBuffer) => {
        const p = this.pipe(`ggml-embed-${gpuQuant(m.type).name}`, () => ggmlEmbedWgsl(m.type));
        for (const sl of m.slices ?? [{ row0: 0, m }]) {
          this.dispatch(pass, p, [sl.m.buf, ids, dst, this.uniform(ggmlEmbedParams(c.hidden, T, m.K, m.type, sl.row0, sl.row0 + sl.m.rows))], [Math.ceil((T * c.hidden) / 4 / 64), 1, 1]);
        }
      };
      if (m.latent && this.hdmd && this.bufs.xrot) {
        // A latent (Hadamard-rotated) table: gather the stored rows into the xrot scratch (f32), then h = s * (H z) per block into `out`. A version 1 file
        // (untied output, Ternary-Bonsai-2-9B) lists token_embd only as an inverse weight, so it has no `rot`: its signs are the hidden width's vector.
        const o: HadamardKernelOpts = { block: this.hdmd.meta.blockSize, xf16: this.hasF16, inverse: true, inF32: true, outF32: true, sg: this.reduce === 'subgroup' && this.fastWhtSg };
        const signOff = m.rot?.signOff ?? signOffset(this.hdmd.meta, c.hidden);
        gather(this.bufs.xrot);
        this.wht(pass, o, this.bufs.xrot, out, this.uniform(hadamardParams({ K: c.hidden, T, xStride: c.hidden, dstStride: c.hidden, signOff })), c.hidden, T);
        return;
      }
      gather(out);
      return;
    }
    this.dispatch(pass, this.pipe('embed', () => EMBED_WGSL), [this.embed[0], this.embed[1], ids, out, this.uniform(new Uint32Array([c.hidden, T, 0, 0]).buffer)],
      [Math.ceil((T * c.hidden) / 4 / 64), 1, 1]);
  }

  /** createBuffer with limit check and allocation recorded for vramReport(). */
  private buf(category: DecoderVramCategory, desc: GPUBufferDescriptor): GPUBuffer {
    const L = this.device.limits;
    if (L) {
      if (desc.size > L.maxBufferSize) throw bufferLimitError(desc.size, L.maxBufferSize, desc.label);
      if ((desc.usage & GPUBufferUsage.STORAGE) !== 0 && desc.size > L.maxStorageBufferBindingSize) {
        throw bufferLimitError(desc.size, L.maxStorageBufferBindingSize, desc.label);
      }
    }
    const b = this.device.createBuffer(desc);
    this.vram.add(category, desc.size);
    return b;
  }

  private initPrefixCache(): void {
    const options = resolvePrefixCacheOptions(this.opts.prefixCache);
    if (!options) return;
    if (this.hy) { this.initHybridPrefixCache(options); return; }
    const layout = decoderPrefixLayout(this.cfg, this.maxContext, this.kvQuant, this.kvQuantGroup || KV_Q8_GROUP, this.kvQuantF16Layers);
    const backend = createDecoderPrefixCopyBackend<GPUBuffer>(
      this.device as unknown as PrefixGpuDevice<GPUBuffer>,
      layout,
      (layer) => ({ k: this.layers[layer].k, v: this.layers[layer].v }),
      { add: (n) => this.vram.add('prefix', n), sub: (n) => this.vram.sub('prefix', n) },
      this.cfg.kvHeads,
    );
    // Decoder prefill must always run at least one token to produce logits for the first output token.
    this.prefixCache = new PrefixKvCache<GPUBuffer>(layout, backend, {
      ...options,
      leaveTokens: Math.max(1, options.leaveTokens ?? 1),
    });
  }

  // ------------------------------------------------------------------------------------ weights
  private async loadWeights(url: string): Promise<void> {
    const d = this.device;
    const fetch = this.opts.fetch ?? globalThis.fetch.bind(globalThis);
    const headLen = await fetch(url, { headers: { Range: 'bytes=0-7' } }).then(r => r.arrayBuffer()).then(b => Number(new DataView(b).getBigUint64(0, true)));
    const header = JSON.parse(await fetch(url, { headers: { Range: `bytes=8-${8 + headLen - 1}` } }).then(r => r.text())) as Record<string, Tensor>;
    const meta = (header as any).__metadata__ ?? {};
    if (meta.format !== 'purrview-g32') throw Error('weights: not a purrview-g32 export: ' + JSON.stringify(meta));
    if (this.cfg.hybrid && meta.arch !== 'qwen3_5_text') throw Error('weights: a qwen3_5_text config needs a qwen3_5_text export (scripts/export-qwen35-g32.py): ' + JSON.stringify(meta));
    delete (header as any).__metadata__;
    const bodyStart = 8 + headLen;
    const names = Object.keys(header).sort((a, b) => header[a].data_offsets[0] - header[b].data_offsets[0]);
    const bufs = new Map<string, GPUBuffer>();
    const c = this.cfg;
    const qkNormBufs: GPUBuffer[] = [];
    for (const n of names) {
      const t = header[n];
      const size = t.data_offsets[1] - t.data_offsets[0];
      if (/q_norm|k_norm/.test(n)) continue;
      bufs.set(n, this.buf('weight', { label: n, size: Math.ceil(size / 4) * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
    }
    for (let i = 0; i < c.layers; i++) {
      const b = this.buf('weight', { label: `layers.${i}.qk_norm`, size: 2 * c.headDim * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      qkNormBufs.push(b);
      if (!c.qkNorm) d.queue.writeBuffer(b, 0, new Float32Array(2 * c.headDim).fill(1));
    }
    const total = header[names[names.length - 1]].data_offsets[1];
    const res = await fetch(url, { headers: { Range: `bytes=${bodyStart}-${bodyStart + total - 1}` } });
    if (!res.ok || !res.body) throw Error('weights: fetch failed ' + res.status);
    const reader = res.body.getReader();
    let pending: Uint8Array[] = []; let pendingLen = 0; let offset = 0; let ti = 0;
    const take = (n: number): Uint8Array => {
      const out = new Uint8Array(n); let w = 0;
      while (w < n) {
        const head = pending[0]; const k = Math.min(n - w, head.length);
        out.set(head.subarray(0, k), w); w += k;
        if (k === head.length) pending.shift(); else pending[0] = head.subarray(k);
      }
      pendingLen -= n; return out;
    };
    while (ti < names.length) {
      const t = header[names[ti]];
      const [s, e] = t.data_offsets;
      if (offset < s) { // gap
        if (pendingLen >= s - offset) { take(s - offset); offset = s; continue; }
      } else if (pendingLen >= e - s) {
        const bytes = take(e - s); offset = e;
        const n = names[ti++];
        const m = /^layers\.(\d+)\.(q_norm|k_norm)$/.exec(n);
        if (m) this.device.queue.writeBuffer(qkNormBufs[+m[1]], m[2] === 'q_norm' ? 0 : c.headDim * 4, bytes);
        else {
          const padded = bytes.length % 4 ? (() => { const p = new Uint8Array(Math.ceil(bytes.length / 4) * 4); p.set(bytes); return p; })() : bytes;
          this.device.queue.writeBuffer(bufs.get(n)!, 0, padded);
        }
        this.opts.onProgress?.({ phase: 'weights', loaded: offset, total });
        continue;
      }
      const { done, value } = await reader.read();
      if (done) throw Error('weights: file ended early');
      pending.push(value); pendingLen += value.length;
    }
    reader.cancel().catch(() => {});
    this.bytesLoaded = total;
    const get = (n: string) => { const b = bufs.get(n); if (!b) throw Error('weights: missing ' + n); return b; };
    const pair = (n: string): [GPUBuffer, GPUBuffer] => [get(n + '.qweight'), get(n + '.scales')];
    // Mixed precision (Wave 8): meta down_bits '8' stores every down projection as signed bytes (scripts/export-qwen35-g32.py --down-bits 8). Sizes are checked
    // against the layout (K bytes per row, K / 32 f16 scales) so a 4-bit file cannot be read as 8-bit or the reverse.
    const down8 = meta.down_bits === '8';
    if (meta.down_bits !== undefined && meta.down_bits !== '8' && meta.down_bits !== '4') throw Error('weights: down_bits ' + meta.down_bits);
    const downPair = (n: string): [GPUBuffer, GPUBuffer] => {
      const r = pair(n);
      // Checked only when the file declares down_bits; older exports (and the small synthetic ones in the tests) carry no such key.
      const q = header[n + '.qweight'].data_offsets; if (meta.down_bits === undefined) { return r; }
      const want = down8 ? c.hidden * c.intermediate : (c.hidden * c.intermediate) / 2;
      if (q[1] - q[0] !== want) throw Error(`weights: ${n}.qweight is ${q[1] - q[0]} bytes, ${down8 ? '8' : '4'} bit g32 needs ${want}`);
      if (down8) this.w8.add(r[0]);
      return r;
    };
    if (meta.embed_bits !== undefined && meta.embed_bits !== '4') throw Error(`weights: embed_bits ${meta.embed_bits} is not supported, g32 embeddings are 4 bit`);
    const wantEmbedBytes = (c.vocab * c.hidden) / 2;
    const eqOff = header['embed.qweight']?.data_offsets;
    if (eqOff && (eqOff[1] - eqOff[0] > wantEmbedBytes || (meta.embed_bits !== undefined && eqOff[1] - eqOff[0] !== wantEmbedBytes))) {
      throw Error(`weights: embed.qweight is ${eqOff[1] - eqOff[0]} bytes, 4 bit g32 needs ${wantEmbedBytes}`);
    }
    if (!c.tied) {
      const hqOff = header['lm_head.qweight']?.data_offsets;
      if (hqOff && (hqOff[1] - hqOff[0] > wantEmbedBytes || (meta.embed_bits !== undefined && hqOff[1] - hqOff[0] !== wantEmbedBytes))) {
        throw Error(`weights: lm_head.qweight is ${hqOff[1] - hqOff[0]} bytes, 4 bit g32 needs ${wantEmbedBytes}`);
      }
    }
    this.embed = pair('embed');
    this.head = c.tied ? this.embed : pair('lm_head');
    this.finalNorm = get('final_norm');
    const kvBytesOf = (l: number) => c.kvHeads * this.maxContext * decoderKvHeadRowBytes(c.headDim, this.layerKv[l] ? 'q8_0' : 'f16', this.layerKv[l] || KV_Q8_GROUP);
    // The prefix cache copies to and from the live K and V buffers, so they need COPY usage when it is on.
    // A hybrid model's full-attention K/V can also be compacted by a pruned prefill (Wave 9A), which copies rows through a scratch buffer.
    const kvUsage = GPUBufferUsage.STORAGE | (resolvePrefixCacheOptions(this.opts.prefixCache) || this.cfg.hybrid ? GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST : 0);
    if (c.hybrid) {
      const { state, conv } = deltaLayerStateBytes(c), kvB = c.kvHeads * this.maxContext * c.headDim * 2;
      const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      for (let i = 0; i < c.layers; i++) {
        const p = `layers.${i}.`;
        const base = { o: pair(p + 'o'), gateUp: pair(p + 'gate_up'), down: downPair(p + 'down'), inNorm: get(p + 'input_norm'), postNorm: get(p + 'post_norm') };
        if (c.hybrid.layerTypes[i] === 'delta') {
          this.hl.push({ kind: 'delta', ...base, proj: pair(p + 'proj'), convW: get(p + 'conv_w'), gp: get(p + 'dn_gp'), gnw: get(p + 'dn_norm'),
            S: this.buf('kv', { label: p + 'dn_state', size: state, usage: SU }),
            conv: [this.buf('kv', { label: p + 'dn_conv0', size: conv, usage: SU }), this.buf('kv', { label: p + 'dn_conv1', size: conv, usage: SU })] });
        } else {
          this.hl.push({ kind: 'attn', ...base, qkv: pair(p + 'qkv'), qkNorm: qkNormBufs[i],
            k: this.buf('kv', { label: p + 'k', size: kvB, usage: kvUsage }), v: this.buf('kv', { label: p + 'v', size: kvB, usage: kvUsage }) });
        }
      }
      return;
    }
    for (let i = 0; i < c.layers; i++) {
      const p = `layers.${i}.`;
      this.layers.push({ qkv: pair(p + 'qkv'), o: pair(p + 'o'), gateUp: pair(p + 'gate_up'), down: downPair(p + 'down'),
        inNorm: get(p + 'input_norm'), postNorm: get(p + 'post_norm'), qkNorm: qkNormBufs[i],
        k: this.buf('kv', { label: p + 'k', size: kvBytesOf(i), usage: kvUsage }),
        v: this.buf('kv', { label: p + 'v', size: kvBytesOf(i), usage: kvUsage }) });
    }
  }

  private allocate(): void {
    const d = this.device, c = this.cfg;
    for (const [name, size] of Object.entries(decoderScratchBytes(c, this.maxContext, this.maxCols, this.attnChunk, this.hasF16 ? 2 : 4))) {
      this.bufs[name] = this.buf('activation', { label: name, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    }
    if (this.opts.repetitionControl) {
      if (!this.hy) throw Error('decoder: repetitionControl is only wired into the hybrid (Qwen3.5) decode step');
      const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
      this.bufs.repRing = this.buf('activation', { label: 'rep-ring', size: (1 + REP_RING) * 4, usage: st });
      this.bufs.repCfg = this.buf('activation', { label: 'rep-cfg', size: 16, usage: st });
      this.setRepetition(1, 0);
    }
    // RoPE table: [maxContext][rotaryDim / 2] (cos, sin), angle in f32 as transformers computes it, from
    // the config's inverse frequencies (rope_scaling applied there) and times longrope's factor.
    const half = c.rotaryDim / 2, tab = new Float32Array(this.maxContext * half * 2);
    const f = Math.fround, inv = c.invFreq, sc = c.ropeScale;
    for (let p = 0; p < this.maxContext; p++) for (let i = 0; i < half; i++) {
      const a = f(f(p) * inv[i]);
      tab[(p * half + i) * 2] = sc === 1 ? Math.cos(a) : f(f(Math.cos(a)) * sc);
      tab[(p * half + i) * 2 + 1] = sc === 1 ? Math.sin(a) : f(f(Math.sin(a)) * sc);
    }
    this.rope = this.buf('activation', { label: 'rope', size: tab.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    d.queue.writeBuffer(this.rope, 0, tab);
    this.nextIdsRead = this.buf('activation', { size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.logitsRead = this.buf('activation', { size: c.vocab * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  // ---------------------------------------------------------------------------------- pipelines
  /** True when the tiled prefill attention fits this device's compute limits under the active reduce policy. */
  private tileFits(G: number): boolean {
    if (!this.hasF16) return false; // the tiled kernel stages f16 tiles; the f32 tier takes the general kernel (packed u32 K tile, same bytes)
    const L = this.device.limits;
    return 256 <= L.maxComputeInvocationsPerWorkgroup && 256 <= L.maxComputeWorkgroupSizeX
      && attnTileStorageBytes(this.cfg.headDim, G, this.reduce) <= L.maxComputeWorkgroupStorageSize;
  }

  /** Query tokens per workgroup of the general prefill attention: `want` when its block fits the device's
   * workgroup memory, else the largest smaller BQ (BQ * G a multiple of 4) that does. */
  private prefillBq(G: number, want: number): number {
    const L = this.device.limits, D = this.cfg.headDim;
    for (let bq = want; bq >= 1; bq--) {
      if ((bq * G) % 4) continue;
      if (128 <= L.maxComputeInvocationsPerWorkgroup && attnPrefillStorageBytes(D, G, bq, ATTN_PREFILL_DEFAULT.BK, this.reduce) <= L.maxComputeWorkgroupStorageSize) return bq;
    }
    throw Error(`decoder: no prefill attention block fits maxComputeWorkgroupStorageSize ${L.maxComputeWorkgroupStorageSize} (reduce ${this.reduce}, head_dim ${D}, G ${G})`);
  }

  /** Pipeline name suffix of the q8_0 KV kernel builds of a layer with scale group `g`; empty for an f16 layer, so every f16 pipeline keeps its name. */
  private kvq8Name(g: number): string { return g ? `-kq8g${g}` : ''; }

  /** The decode attention pipeline for a layer whose KV scale group is `g` (0 = f16). */
  private decodeAttnPipe(g: number): GPUComputePipeline {
    const c = this.cfg, G = c.heads / c.kvHeads, U = this.opts.attnUnroll ?? 4;
    return this.pipe(`attn-g${G}-u${U}-d${c.headDim}${this.kvq8Name(g)}`, () => attnDecodeWgsl(c.headDim, G, U, this.reduce, g, this.hasF16));
  }

  /** The attention prologue of every layer (RoPE or NoPE, partial rotary from the config). */
  private prologues(): GPUComputePipeline[] {
    const c = this.cfg;
    return c.ropeLayers.map((r, li) => {
      const g = this.layerKv[li] ?? 0;
      return this.pipe(`prologue-r${r ? c.rotaryDim : 0}-d${c.headDim}${this.kvq8Name(g)}`, () => prologueWgsl(c.headDim, c.qkNorm, c.rotaryDim, r, this.reduce, g, this.hasF16));
    });
  }

  /** Head-dim 256 prefill tile geometry (BQ, BK) that fits the device's workgroup storage limit. */
  private attn256PrefillGeom(): { BQ: number; BK: number } {
    const lim = this.device.limits?.maxComputeWorkgroupStorageSize ?? 16384;
    for (const [BQ, BK] of [[8, 32], [8, 16], [4, 16]] as [number, number][]) {
      if (attn256PrefillStorageBytes(BK, this.reduce, BQ) <= lim) return { BQ, BK };
    }
    throw Error(`decoder: attn256 prefill exceeds maxComputeWorkgroupStorageSize ${lim} (reduce ${this.reduce})`);
  }

  /** Final-norm feature copy pipeline: unpack f16 pairs to f32, or copy f32 pairs directly on the f32 tier. */
  private featPipe(): GPUComputePipeline {
    return this.pipe('eagle-feat', () => (this.hasF16 ? FEAT_F16_TO_F32_WGSL : FEAT_F32_COPY_WGSL));
  }

  private pipe(name: string, code: () => string): GPUComputePipeline {
    // The workgroup policy and f32 precision are part of the key (and label), so distinct builds never share an entry.
    const key = `${name}${this.reduce === 'workgroup' ? '-wg' : ''}${this.hasF16 ? '' : '-f32'}`;
    let p = this.pipes.get(key);
    if (!p) {
      p = this.device.createComputePipeline({ label: key, layout: 'auto', compute: { module: this.device.createShaderModule({ label: key, code: code() }), entryPoint: 'main' } });
      this.pipes.set(key, p);
    }
    return p;
  }

  private pipeAsync(name: string, code: () => string): Promise<GPUComputePipeline> {
    const key = `${name}${this.reduce === 'workgroup' ? '-wg' : ''}${this.hasF16 ? '' : '-f32'}`;
    const hit = this.pipes.get(key);
    if (hit) return Promise.resolve(hit);
    if (typeof this.device.createComputePipelineAsync !== 'function') return Promise.resolve(this.pipe(name, code));
    const mod = this.device.createShaderModule({ label: key, code: code() });
    return this.device.createComputePipelineAsync({ label: key, layout: 'auto', compute: { module: mod, entryPoint: 'main' } }).then((p) => {
      this.pipes.set(key, p);
      return p;
    });
  }

  /**
   * Precompile core decode and prefill WGSL pipelines in parallel via createComputePipelineAsync().
   * Cuts first-load main-thread stalls on browsers with parallel background shader compilers (Dawn/Tint, wgpu, WebKit).
   */
  async precompile(): Promise<{ compiled: number; ms: number }> {
    const t0 = performance.now();
    if (typeof this.device.createComputePipelineAsync !== 'function') return { compiled: 0, ms: 0 };
    const sfx = `${this.reduce === 'workgroup' ? '-wg' : ''}${this.hasF16 ? '' : '-f32'}`;
    const specs: Array<[string, () => string]> = [
      ['argmax-partial', () => ARGMAX_PARTIAL_WGSL],
      ['argmax-final', () => ARGMAX_FINAL_WGSL],
      ['cast-f16-norm', () => CAST_F16_WGSL(true, this.hasF16, this.reduce === 'subgroup' && this.fastNormSg)],
      ['cast-f16', () => CAST_F16_WGSL(false, this.hasF16)],
    ];
    if (this.hy) {
      const U = this.opts.attnUnroll ?? 4;
      specs.push(
        ['delta-prep', () => deltaPrepWgsl(false)],
        ['delta-rec', () => deltaRecWgsl(false, false, this.reduce)],
        ['delta-gnorm', () => deltaGnormWgsl(this.hasF16)],
        ['a256-prologue', () => attn256PrologueWgsl(false, this.hasF16)],
        [`a256-decode-u${U}`, () => attn256DecodeWgsl(U, this.reduce, this.hasF16)],
        ['a256-merge', () => attn256MergeWgsl(this.hasF16)],
      );
      const { BQ, BK } = this.attn256PrefillGeom();
      specs.push([`a256-prefill-bq${BQ}${BK !== 32 ? '-bk' + BK : ''}`, () => attn256PrefillWgsl(BQ, this.reduce, this.hasF16, BK)]);
    } else {
      const c = this.cfg, G = c.heads / c.kvHeads, U = this.opts.attnUnroll ?? 4;
      specs.push([`attn-g${G}-u${U}-d${c.headDim}`, () => attnDecodeWgsl(c.headDim, G, U, this.reduce, 0, this.hasF16)]);
      const mrgKey = `attn-merge-16-d${c.headDim}${this.opts.mergeUnroll && this.opts.mergeUnroll > 1 ? '-u' + this.opts.mergeUnroll : ''}`;
      specs.push([mrgKey, () => ATTN_MERGE_WGSL(this.hasF16, c.headDim, this.opts.mergeUnroll ?? 1)]);
    }
    if (this.ggml.size) {
      const types = new Set<number>();
      const mixedPairs = new Map<string, [number, number]>();
      for (const g of this.ggml.values()) {
        if (g.kind === 'mat') types.add(g.m.type);
        else if (g.kind === 'qkv3') for (const p of g.parts) types.add(p.type);
        else if (g.kind === 'gu2') {
          types.add(g.gate.type); types.add(g.up.type);
          if (g.gate.type !== g.up.type) mixedPairs.set(`${g.gate.type}:${g.up.type}`, [g.gate.type, g.up.type]);
        }
      }
      for (const t of types) {
        for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
          const go = this.ggmlGemvOpts(t, mode, 1, mode === 'swiglu');
          specs.push([ggmlGemvName(go), () => ggmlGemvWgsl(go)]);
          if (this.useGgmlBlk(t)) {
            for (const geom of [GGML_BLK_FULL, GGML_BLK_SHORT]) {
              const bo: GgmlBlkOpts = { ...geom, type: t, mode, xf16: true, out16: mode === 'swiglu' };
              specs.push([ggmlBlkName(bo), () => ggmlBlkWgsl(bo)]);
            }
          } else {
            const mo: GgmlGemmOpts = { type: t, mode, xf16: this.hasF16, out16: mode === 'swiglu' && this.hasF16 };
            specs.push([ggmlGemmName(mo), () => ggmlGemmWgsl(mo)]);
          }
        }
      }
      for (const [t1, t2] of mixedPairs.values()) {
        const go = this.ggmlGemvOpts(t1, 'swiglu', 1, true, t2);
        specs.push([ggmlGemvName(go), () => ggmlGemvWgsl(go)]);
        if (this.useGgmlBlk(t1, t2)) {
          for (const geom of [GGML_BLK_FULL, GGML_BLK_SHORT]) {
            const bo: GgmlBlkOpts = { ...geom, type: t1, type2: t2, mode: 'swiglu', xf16: true, out16: true };
            specs.push([ggmlBlkName(bo), () => ggmlBlkWgsl(bo)]);
          }
        } else {
          const mo: GgmlGemmOpts = { type: t1, type2: t2, mode: 'swiglu', xf16: this.hasF16, out16: this.hasF16 };
          specs.push([ggmlGemmName(mo), () => ggmlGemmWgsl(mo)]);
        }
      }
    } else {
      for (const mode of ['store', 'add', 'swiglu'] as GemvMode[]) {
        const o: GemmOpts = { ...this.gemmBase, mode, norm: false, out16: mode === 'swiglu', w8: false };
        specs.push([gemmName(o), () => gemmWgsl(o, this.hasF16)]);
      }
      for (const [role, mode, out16] of [['qkv', 'store', false], ['o', 'add', false], ['gateUp', 'swiglu', true], ['down', 'add', false], ['head', 'store', false]] as const) {
        const wo: WordOpts = { ...wordGeom(role, 1), ...(this.opts.gemv?.[role] ?? {}), C: 1, mode, out16 };
        specs.push([wordName(wo), () => wordWgsl(wo, this.reduce, this.hasF16)]);
      }
    }
    const jobs: Promise<void>[] = [];
    const seen = new Set<string>();
    for (const [name, codeFn] of specs) {
      const key = `${name}${sfx}`;
      if (this.pipes.has(key) || seen.has(key)) continue;
      seen.add(key);
      jobs.push(
        this.device.createComputePipelineAsync({
          label: key,
          layout: 'auto',
          compute: { module: this.device.createShaderModule({ label: key, code: codeFn() }), entryPoint: 'main' },
        }).then((p) => { this.pipes.set(key, p); }),
      );
    }
    await Promise.all(jobs);
    return { compiled: jobs.length, ms: performance.now() - t0 };
  }

  /** A uniform from the per-encode arena (reset at the start of every encode). */
  private uniform(data: ArrayBuffer): GPUBuffer {
    if (this.rec) {
      const b = this.buf('activation', { size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(b, 0, data);
      this.recUni?.push(b);
      return b;
    }
    let b = this.uni[this.uniUsed];
    if (!b) { b = this.buf('activation', { size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }); this.uni.push(b); }
    this.uniUsed++;
    this.device.queue.writeBuffer(b, 0, data);
    return b;
  }

  private dispatch(pass: GPUComputePassEncoder | null, p: GPUComputePipeline, entries: (GPUBuffer | GPUBufferBinding)[], grid: [number, number, number]) {
    const bg = this.device.createBindGroup({ layout: p.getBindGroupLayout(0),
      entries: entries.map((e, i) => ({ binding: i, resource: e instanceof GPUBuffer ? { buffer: e } : e })) });
    if (this.rec) { this.rec.push({ p, bg, grid }); return; }
    pass!.setPipeline(p); pass!.setBindGroup(0, bg); pass!.dispatchWorkgroups(...grid);
  }

  /**
   * y[c] (+)= W x16[c] for C columns, f16 activations; `rows` of swiglu = intermediate. out16 writes
   * f16 (the swiglu output, which only feeds the next GEMV).
   */
  private gemv(pass: GPUComputePassEncoder | null, role: 'qkv' | 'o' | 'gateUp' | 'down' | 'head', mode: GemvMode, w: [GPUBuffer, GPUBuffer],
    x: GPUBufferBinding, dst: GPUBufferBinding, rows: number, K: number, C: number, out16 = false) {
    // LoRA off (the default): the call goes straight to the base GEMV, no extra kernel and no extra branch beyond this null test.
    const site = this.activeLora !== null ? this.loraSites.get(w[0]) : undefined;
    if (!site) { this.gemvBase(pass, role, mode, w, x, dst, rows, K, C, out16); return; }
    const ad = this.loras.get(this.activeLora!)!;
    // Decode runs the two-pass adapter path on every trunk, GGUF included: the A pass, then the B pass into the GEMV output. Lane B's fused GGUF epilogue
    // (GgmlGemvOpts.lora, one dispatch fewer per module) stays built and tested, but in-page A/B on the M1 measured it slower (r8 13.51% -> 14.43%,
    // r32 17.72% -> 21.99% overhead, LANE_B_LORA_FUSED_RECEIPT.md), so decode does not route to it.
    if (mode === 'swiglu' && site.kind === 'gateUp' && ad.gateUpLayers.has(site.layer)) { this.gateUpSplit(pass, ad, site, w, x, dst, rows, K, C, out16, false); return; }
    this.gemvBase(pass, role, mode, w, x, dst, rows, K, C, out16);
    this.loraAdd(pass, ad, site, x, dst, rows, K, C);
  }

  private gemvBase(pass: GPUComputePassEncoder | null, role: 'qkv' | 'o' | 'gateUp' | 'down' | 'head', mode: GemvMode, w: [GPUBuffer, GPUBuffer],
    x: GPUBufferBinding, dst: GPUBufferBinding, rows: number, K: number, C: number, out16 = false) {
    const gg = this.ggml.size ? this.ggml.get(w[0]) : undefined;
    if (gg) { this.gemvGgml(pass, gg, mode, x, dst, rows, K, C, out16); return; }
    const u = this.uniform(gemvParams(rows, K, this.cfg.eps, rows, K));
    if (this.w8.has(w[0])) {
      if (mode === 'swiglu' || out16) throw Error('decoder: an 8 bit matrix is only used by the down projection (store / add)');
      const o8: Word8Opts = { ...wordGeom(role, C), ...(this.opts.gemv?.[role] ?? {}), C, mode };
      this.dispatch(pass, this.pipe(word8Name(o8), () => word8Wgsl(o8, this.reduce, this.hasF16)), [w[0], w[1], x, dst, u], word8Dispatch(o8, rows));
      return;
    }
    const o: WordOpts = { ...wordGeom(role, C), ...(this.opts.gemv?.[role] ?? {}), C, mode, out16 };
    const p = this.pipe(wordName(o), () => wordWgsl(o, this.reduce, this.hasF16));
    this.dispatch(pass, p, [w[0], w[1], x, dst, u], multiDispatch(o as any, rows));
  }

  /** x16[c] = f16/f32(rmsnorm(x[c]) * w) for C rows of K (or a plain cast without w). */
  private castNorm(pass: GPUComputePassEncoder | null, x: GPUBufferBinding, K: number, C: number, normW?: GPUBuffer) {
    const sg = !!normW && this.reduce === 'subgroup' && this.fastNormSg;
    const cast = this.pipe(`cast-f16${normW ? '-norm' : ''}`, () => CAST_F16_WGSL(!!normW, this.hasF16, sg));
    const cu = new ArrayBuffer(32); { const u = new Uint32Array(cu), f = new Float32Array(cu); u[0] = K; u[1] = C; f[2] = this.cfg.eps; }
    const u = this.uniform(cu);
    this.dispatch(pass, cast, normW ? [x, this.bufs.x16, u, normW] : [x, this.bufs.x16, u], [C, 1, 1]);
  }

  // ------------------------------------------------------------------------------------ forward
  /**
   * Encode C columns (tokens already in `ids[0..C)`) at positions pos0.. through every layer,
   * GEMV path. When `head`, also the logits of the last column and the argmax into ids[0].
   */
  private encodeGemvColumns(enc: GPUCommandEncoder | null, C: number, pos0: number, head: boolean, allHeads = false,
    xo: { layers?: [number, number]; skipEmbed?: boolean } = {}) {
    const c = this.cfg, d = this.device, B = this.bufs;
    const qd = c.heads * c.headDim, kvd = c.kvHeads * c.headDim, qkvRows = qd + 2 * kvd;
    const [l0, l1] = xo.layers ?? [0, this.layers.length];
    const pass = this.rec ? null : enc!.beginComputePass();
    if (!xo.skipEmbed) this.encodeEmbed(pass, B.ids, B.x, C);
    const pros = this.prologues();
    const proU = new ArrayBuffer(32); { const u = new Uint32Array(proU), f = new Float32Array(proU); u[0] = c.heads; u[1] = c.kvHeads; u[2] = pos0; u[3] = this.maxContext; f[4] = c.eps; u[5] = qkvRows; u[6] = c.rotaryDim; }
    const proUni = this.uniform(proU);
    const att = (li: number) => this.decodeAttnPipe(this.layerKv[li] ?? 0);
    const mrg = this.pipe(`attn-merge-16-d${c.headDim}${this.opts.mergeUnroll && this.opts.mergeUnroll > 1 ? '-u' + this.opts.mergeUnroll : ''}`, () => ATTN_MERGE_WGSL(this.hasF16, c.headDim, this.opts.mergeUnroll ?? 1));
    const attU = new ArrayBuffer(32); { const u = new Uint32Array(attU), f = new Float32Array(attU); u[0] = c.heads; u[1] = this.maxContext; u[2] = pos0; u[3] = this.attnChunk; u[4] = this.maxChunks; f[5] = 1 / Math.sqrt(c.headDim); }
    const attUni = this.uniform(attU);
    const attGrid: [number, number, number] = [Math.ceil((pos0 + C) / this.attnChunk), c.kvHeads, C];
    if (this.rec) this.decodeDyn = { proU: proUni, pro: proU, attU: attUni, att: attU, grid: attGrid };
    for (let li = l0; li < l1; li++) {
      const L = this.layers[li];
      this.castNorm(pass, { buffer: B.x }, c.hidden, C, L.inNorm);
      this.gemv(pass, 'qkv', 'store', L.qkv, { buffer: B.x16 }, { buffer: B.qkv }, qkvRows, c.hidden, C);
      this.addQkvBias(pass, L, qkvRows, C);
      this.dispatch(pass, pros[li], [B.qkv, B.q, L.k, L.v, this.rope, L.qkNorm, proUni], [c.heads + 2 * c.kvHeads, C, 1]);
      this.dispatch(pass, att(li), [B.q, L.k, L.v, B.part, attUni], attGrid);
      this.dispatch(pass, mrg, [B.part, B.a16, attUni], [c.heads, C, 1]);
      this.gemv(pass, 'o', 'add', L.o, { buffer: B.a16 }, { buffer: B.x }, c.hidden, qd, C);
      this.castNorm(pass, { buffer: B.x }, c.hidden, C, L.postNorm);
      this.gemv(pass, 'gateUp', 'swiglu', L.gateUp, { buffer: B.x16 }, { buffer: B.h16 }, c.intermediate, c.hidden, C, true);
      this.gemv(pass, 'down', 'add', L.down, { buffer: B.h16 }, { buffer: B.x }, c.hidden, c.intermediate, C);
    }
    if (head && allHeads) this.encodeHeadAll(pass, C);
    else if (head) this.encodeHead(pass, C - 1);
    pass?.end();
  }

  /**
   * logits[c * vocab + r] = head row r . x16[c] for C columns. A head that fits one binding is the plain 'head' GEMV, as before. A row-sliced
   * head (gguf/rowSplit.ts) runs the same GGML GEMV once per slice, its destination bound at the slice's first row (row0 * 4 B, 256 B aligned
   * since row0 is a multiple of 64) and its column stride the whole vocabulary, so the logits are the same values in the same places.
   */
  private headGemv(pass: GPUComputePassEncoder | null, logits: GPUBuffer, C: number) {
    const c = this.cfg, g = this.ggml.size ? this.ggml.get(this.head[0]) : undefined;
    if (!g || g.kind !== 'mat' || !g.m.slices) { this.gemv(pass, 'head', 'store', this.head, { buffer: this.bufs.x16 }, { buffer: logits }, c.vocab, c.hidden, C); return; }
    for (const sl of g.m.slices) {
      this.gemvGgml(pass, { kind: 'mat', m: sl.m }, 'store', { buffer: this.bufs.x16 }, { buffer: logits, offset: sl.row0 * 4 }, sl.m.rows, c.hidden, C, false, undefined, c.vocab);
    }
  }

  /** Logits and argmax of every column (verify passes): ids[c] = argmax of column c. */
  private encodeHeadAll(pass: GPUComputePassEncoder | null, C: number, logits: GPUBuffer = this.bufs.logits) {
    const c = this.cfg, B = this.bufs;
    this.castNorm(pass, { buffer: B.x }, c.hidden, C, this.finalNorm);
    this.headGemv(pass, logits, C);
    const parts = Math.ceil(c.vocab / (256 * ARGMAX_PER));
    const au = this.uniform(new Uint32Array([c.vocab, C, c.vocab, parts]).buffer);
    this.dispatch(pass, this.pipe('argmax-partial', () => ARGMAX_PARTIAL_WGSL), [logits, B.argPart, au], [parts, C, 1]);
    this.dispatch(pass, this.pipe('argmax-final', () => ARGMAX_FINAL_WGSL), [B.argPart, B.ids, au], [C, 1, 1]);
  }

  /** Reset the repetition window and set the penalty for the next reply (penalty <= 1 or window 0 = off). */
  private setRepetition(penalty: number, window: number) {
    const cfg = new ArrayBuffer(16);
    new Float32Array(cfg)[0] = penalty; new Uint32Array(cfg)[1] = window;
    this.device.queue.writeBuffer(this.bufs.repCfg, 0, cfg);
    this.device.queue.writeBuffer(this.bufs.repRing, 0, new Uint32Array(1 + REP_RING));
  }

  private encodeHead(pass: GPUComputePassEncoder | null, col: number, penalize = false) {
    const c = this.cfg, B = this.bufs;
    this.castNorm(pass, { buffer: B.x, offset: col * c.hidden * 4, size: c.hidden * 4 }, c.hidden, 1, this.finalNorm);
    this.headGemv(pass, B.logits, 1);
    if (penalize && this.rec && this.opts.repetitionControl) {
      this.dispatch(pass, this.pipe('rep-penalty', () => REP_PENALTY_WGSL), [B.logits, B.ids, B.repRing, B.repCfg], [1, 1, 1]);
    }
    if (this.maskEos && this.maskCfg) this.dispatch(pass, this.pipe('logit-mask', () => LOGIT_MASK_WGSL), [B.logits, this.maskCfg], [1, 1, 1]);
    const parts = Math.ceil(c.vocab / (256 * ARGMAX_PER));
    const au = this.uniform(new Uint32Array([c.vocab, 1, c.vocab, parts]).buffer);
    this.dispatch(pass, this.pipe('argmax-partial', () => ARGMAX_PARTIAL_WGSL), [B.logits, B.argPart, au], [parts, 1, 1]);
    this.dispatch(pass, this.pipe('argmax-final', () => ARGMAX_FINAL_WGSL), [B.argPart, B.ids, au], [1, 1, 1]);
  }

  /** Per-chunk token id staging buffers (mappedAtCreation, COPY_SRC) of a command encoder that is not submitted yet; releaseStaging destroys them right after
   *  that encoder's queue.submit(). A buffer used by submitted work may be destroyed at once (WebGPU frees it when the work is done); destroying it before the
   *  submit would invalidate the submit, so nothing here runs earlier. An encoder that is never submitted takes its list with it (WeakMap). Created on first use, so an engine
   *  built without its constructor (the node tests' prototype mocks) stages ids too. */
  private staged?: WeakMap<GPUCommandEncoder, GPUBuffer[]>;
  /** Copy `ids` into `dst` at offset 0, ordered within `enc` after everything already encoded, through a staging buffer owned by `enc`. */
  private stageIds(enc: GPUCommandEncoder, ids: ArrayLike<number>, dst: GPUBuffer): void {
    const staging = this.device.createBuffer({ size: Math.max(16, ids.length * 4), usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
    new Uint32Array(staging.getMappedRange()).set(ids); staging.unmap();
    enc.copyBufferToBuffer(staging, 0, dst, 0, ids.length * 4);
    const m = (this.staged ??= new WeakMap()), l = m.get(enc);
    if (l) l.push(staging); else m.set(enc, [staging]);
  }
  /** Destroy the staging buffers of `enc`; call only after `enc` was submitted. */
  private releaseStaging(enc: GPUCommandEncoder): void {
    const l = this.staged?.get(enc);
    if (!l) return;
    this.staged!.delete(enc);
    for (const b of l) b.destroy?.();   // a GPUBuffer always has destroy(); the node tests' mock buffers do not
  }

  /** Prefill `ids` from the current position; leaves the argmax of the last token in ids[0]. Returns the active encoder. */
  private encodePrefill(enc: GPUCommandEncoder, ids: number[], snap: { at: number; buf: GPUBuffer } | null = null): GPUCommandEncoder {
    const step = this.opts.prefillChunk ? this.opts.prefillChunk : PREFILL_GEMV_COLS;
    if (this.hy) return this.encodePrefillHybrid(enc, ids, step, snap);
    // Windows WDDM kills a queue submit that runs past about 2 s (TDR). Once timed by warmup(), dense prefills are cut between
    // layers by submitBudget on every tier; before warmup(), the fast tier uses a conservative layer-only budget (UNTIMED_FAST_SUBMIT_BUDGET)
    // and portable tiers send one submit per <= portablePrefillSubmitChunk tokens.
    const NL = this.layers?.length || 1;
    const maxSubMs = this.opts.maxSubmitMs ?? DEFAULT_MAX_SUBMIT_MS;
    const budget = this.submitBudget < Infinity ? this.submitBudget : (!this.isPortableTier && maxSubMs > 0 && Number.isFinite(maxSubMs) ? UNTIMED_FAST_SUBMIT_BUDGET : Infinity);
    const timed = budget < Infinity;
    const perChunk = this.isPortableTier && !(this.submitBudget < Infinity);
    const cap = this.isPortableTier ? this.portableSubmitChunk() : Infinity;
    const capped = this.isPortableTier && (!(this.submitBudget < Infinity) || this.opts.portablePrefillSubmitChunk !== undefined) ? Math.min(step, cap) : step;
    const plan = planPrefillSubmits(capped, NL, budget);
    let used = 0, sinceSubmit = 0;
    const flush = () => {
      this.device.queue.submit([enc.finish()]);
      this.releaseStaging(enc);
      this.uniUsed = 0;
      enc = this.device.createCommandEncoder();
      used = 0;
      sinceSubmit = 0;
    };
    for (let s = 0; s < ids.length;) {
      let e = Math.min(s + plan.tokens, ids.length);
      // Do not open a new 64-column GEMM tile for 1 leftover token: trim to the 64-token boundary so the tail takes the fast GEMV path.
      const rem64 = (e - s) % 64;
      if (e - s > 64 && rem64 === 1) e -= 1;
      const part = ids.slice(s, e), T = part.length;
      const last = e >= ids.length;
      const group = timed ? Math.max(1, Math.min(NL, Math.floor(budget / T))) : NL;
      const useGemm = !!(this.opts.prefillChunk && T > PREFILL_GEMV_COLS);
      for (let l0 = 0; l0 < NL; l0 += group) {
        const l1 = Math.min(l0 + group, NL);
        if (timed && used > 0 && used + (l1 - l0) * T > budget) flush();
        if (l0 === 0) this.stageIds(enc, part, this.bufs.ids);
        const sliceOpt = l0 > 0 || l1 < NL ? { layers: [l0, l1] as [number, number], skipEmbed: l0 > 0 } : {};
        if (useGemm) this.encodeGemmColumns(enc, T, this.pos, last && l1 === NL, sliceOpt);
        else this.encodeGemvColumns(enc, T, this.pos, last && l1 === NL, false, sliceOpt);
        used += (l1 - l0) * T;
      }
      this.pos += T;
      sinceSubmit += T;
      if (perChunk && !last && sinceSubmit >= cap) flush();
      s = e;
    }
    return enc;
  }

  // ------------------------------------------------------------------------------------ Qwen3.5 (hybrid)
  /**
   * One pass of the hybrid model over T columns (tokens in ids[0..T)) at positions pos0 .. pos0 + T - 1. T = 1 is the decode step (word GEMVs, the
   * flash-decode attention and its merge); T > 1 is a prefill chunk (f16 GEMMs, the general head_dim 256 prefill attention). Per layer:
   *   DeltaNet:  x16 = norm(x); proj = W_proj x16 (q | k | v | z | b | a rows); conv + silu + L2 norm + gates; the sequential recurrence;
   *              gated RMSNorm to f16; x += W_o a16
   *   attention: x16 = norm(x); proj = W_qkv x16 ([q | gate] per head, k, v); QK-norm + partial RoPE + f16 K / V store; GQA attention with the
   *              output gate folded in (f16); x += W_o a16
   *   both:      x += W_down (silu(W_gate n) * W_up n), n = norm(x)
   * When recording (decode), the conv ring's ping-pong is fixed by `convPar` at record time and the caller flips it after every run.
   */
  /**
   * Wave 9A options (all off by default, the pass is then exactly as before):
   *   cols     T in 2..8 runs the GEMV path for T columns (each column's attention is the decode kernel at its own row): a multi-token decode
   *            advance, the same arithmetic per column as T single steps. Used by the JSON teleport.
   *   layers   run only layers [from, to) (a pruned prefill's two halves); the caller owns the conv ring parity across the halves.
   *   skipEmbed  the columns are already in x (the second half of a pruned prefill).
   *   posIdx   RoPE position of column t is posIdx[posOff + t] (compacted columns at their original positions).
   * Residual taps (off by default):
   *   taps     after layer `after - 1` (the residual after `after` layers, no final norm), copy the LAST column of x into row `row` of the tap
   *            buffer. A tap at the last layer also makes a pruned last layer compute its last column when there is no head.
   */
  private encodeHybrid(enc: GPUCommandEncoder | null, T: number, pos0: number, head: boolean,
    xo: { cols?: boolean; layers?: [number, number]; skipEmbed?: boolean; posIdx?: GPUBuffer; posOff?: number; taps?: { after: number; row: number }[]; verify?: boolean } = {}) {
    const c = this.cfg, B = this.bufs, H = c.hybrid!.deltaHeads, Hk = c.hybrid!.keyHeads ?? H;
    const vf = xo.verify === true ? this.vfy : null;
    if (xo.verify && (!vf || xo.cols !== true || T < 2 || !head)) throw Error('decoder: a verify pass is a multi-column GEMV pass with a head, after ensureVerifyBufs()');
    const qd = c.heads * c.headDim, qkvRows = a256QkvRows(c.heads, c.kvHeads), projRows = deltaProjStride(H, Hk);
    const cols = xo.cols === true && T > 1;
    if (cols && T > this.verifyCols) throw Error(`decoder: a multi-column GEMV pass takes at most ${this.verifyCols} columns, got ${T}`);
    const gemmPath = T > 1 && !cols;
    const C = T; // columns of the GEMV path (1 for a decode step, T for a teleport pass)
    const [l0, l1] = xo.layers ?? [0, this.hl.length];
    const pass = this.rec ? null : enc!.beginComputePass();
    if (!xo.skipEmbed) this.encodeEmbed(pass, B.ids, B.x, T);
    const proU = new ArrayBuffer(32); { const u = new Uint32Array(proU), f = new Float32Array(proU); u[0] = c.heads; u[1] = c.kvHeads; u[2] = pos0; u[3] = this.maxContext; f[4] = c.eps; u[5] = qkvRows; u[6] = this.ropeOff; u[7] = xo.posOff ?? 0; }
    const proUni = this.gresRec ? this.gresSlot(0, proU) : this.uniform(proU);
    const { BQ, BK } = this.attn256PrefillGeom();
    const actB = this.hasF16 ? 2 : 4;
    const attU = new ArrayBuffer(32); {
      const u = new Uint32Array(attU), f = new Float32Array(attU);
      u[0] = c.heads; u[1] = this.maxContext; u[2] = pos0; f[5] = 1 / Math.sqrt(c.headDim);
      if (gemmPath) u[3] = T; else { u[3] = this.attnChunk; u[4] = this.maxChunks; }
    }
    const attUni = this.uniform(attU);
    const attGrid: [number, number, number] = gemmPath ? [Math.ceil(T / BQ), c.kvHeads, 1] : [Math.ceil((pos0 + 1) / this.attnChunk), c.kvHeads, 1];
    if (this.rec && !this.gresRec) this.decodeDyn = { proU: proUni as GPUBuffer, pro: proU, attU: attUni, att: attU, grid: attGrid };
    const prep = this.gresRec ? this.pipe('delta-prep-guard', () => deltaPrepWgsl(true)) : this.pipe('delta-prep', deltaPrepWgsl), rec = this.pipe('delta-rec', () => deltaRecWgsl(false, false, this.reduce)), gnorm = this.pipe('delta-gnorm', () => deltaGnormWgsl(this.hasF16));
    const prol = xo.posIdx ? this.pipe('a256-prologue-pos', () => attn256PrologueWgsl(true, this.hasF16)) : this.pipe('a256-prologue', () => attn256PrologueWgsl(false, this.hasF16));
    const dec = this.pipe(`a256-decode-u${this.opts.attnUnroll ?? 4}`, () => attn256DecodeWgsl(this.opts.attnUnroll ?? 4, this.reduce, this.hasF16)), mrg = this.pipe('a256-merge', () => attn256MergeWgsl(this.hasF16));
    const pre = this.pipe(`a256-prefill-bq${BQ}${BK !== 32 ? '-bk' + BK : ''}`, () => attn256PrefillWgsl(BQ, this.reduce, this.hasF16, BK));
    // x16 = norm(x) then a GEMV, or the GEMM that casts (with the norm) itself.
    const proj = (w: [GPUBuffer, GPUBuffer], norm: GPUBuffer, rows: number) => {
      if (gemmPath) this.gemm(pass, 'store', w, B.x, B.proj, rows, c.hidden, T, norm);
      else { this.castNorm(pass, { buffer: B.x }, c.hidden, C, norm); this.gemv(pass, 'qkv', 'store', w, { buffer: B.x16 }, { buffer: B.proj }, rows, c.hidden, C); }
    };
    const outProj = (w: [GPUBuffer, GPUBuffer], K: number) => {
      if (gemmPath) this.gemm(pass, 'add', w, B.a16, B.x, c.hidden, K, T, undefined, true);
      else this.gemv(pass, 'o', 'add', w, { buffer: B.a16 }, { buffer: B.x }, c.hidden, K, C);
    };
    // Last layer pruning (Wave 8, the dense path's rule): when the last layer is a full-attention layer, its output is only read by the head for
    // the prompt's final token. Every chunk still stores that layer's K and V (the prologue); a non-final chunk stops there, and the final
    // chunk runs the decode attention, o and the MLP for its last column only. A DeltaNet last layer keeps its recurrent state, so it is never pruned.
    const prune = gemmPath && this.opts.pruneLastLayer !== false && this.hl[this.hl.length - 1].kind !== 'delta';
    const tapRow = new Map((xo.taps ?? []).map((t) => [t.after, t.row]));
    const tap = (li: number) => {
      const row = tapRow.get(li + 1);
      if (row === undefined) return;
      this.dispatch(pass, this.pipe('tap-copy', () => COPY_ROW_WGSL), [B.x, this.tapBufs!.taps, this.uniform(new Uint32Array([c.hidden, (T - 1) * c.hidden, row * c.hidden, 0]).buffer)],
        [Math.ceil(c.hidden / 64), 1, 1]);
    };
    let di = 0; // DeltaNet layer index (verify: its slot in projSave)
    for (const [li, L] of this.hl.entries()) {
      if (li < l0 || li >= l1) { if (L.kind === 'delta') di++; continue; }
      if (L.kind === 'delta') {
        const [cin, cout] = this.convPar === 0 ? [L.conv[0], L.conv[1]] : [L.conv[1], L.conv[0]];
        // Wave 10C verify: the in-projection rows go to this layer's slot of projSave (same GEMV, other destination), so a partial accept can
        // replay the conv and the recurrence for the accepted columns without any matmul.
        const pj: GPUBufferBinding = vf ? { buffer: vf.projSave, offset: di * vf.projStride, size: T * projRows * 4 } : { buffer: B.proj };
        if (vf) { this.castNorm(pass, { buffer: B.x }, c.hidden, C, L.inNorm); this.gemv(pass, 'qkv', 'store', L.proj, { buffer: B.x16 }, pj, projRows, c.hidden, C); }
        else proj(L.proj, L.inNorm, projRows);
        const prepUni = this.gresRec ? this.gresSlot(specSlots(C).VPREP, deltaPrepParams(T, H, Hk)) : this.uniform(deltaPrepParams(T, H, Hk));
        this.dispatch(pass, prep, [pj, cin, L.convW, cout, B.cv, B.gb, L.gp, prepUni], [H, T, 1]);
        if (vf) {
          const { state } = deltaLayerStateBytes(c);
          this.dispatch(pass, this.pipe('delta-rec-split', () => deltaRecWgsl(true, false, this.reduce)), [B.cv, B.gb, L.S, B.oraw, this.uniform(deltaRecParams(T, H)), { buffer: vf.sOut, offset: di * state, size: state }], [4, H, 1]);
        } else this.dispatch(pass, rec, [B.cv, B.gb, L.S, B.oraw, this.uniform(deltaRecParams(T, H))], [4, H, 1]);
        this.dispatch(pass, gnorm, [B.oraw, pj, L.gnw, B.a16, this.uniform(deltaGnormParams(T, H, Hk))], [H, T, 1]);
        outProj(L.o, H * 128);
        di++;
      } else {
        proj(L.qkv, L.inNorm, qkvRows);
        this.dispatch(pass, prol, xo.posIdx ? [B.proj, B.q, B.gate, L.k, L.v, this.rope, L.qkNorm, proUni, xo.posIdx] : [B.proj, B.q, B.gate, L.k, L.v, this.rope, L.qkNorm, proUni], [c.heads + 2 * c.kvHeads, T, 1]);
        if (prune && li === this.hl.length - 1) {
          if (!head && !tapRow.has(li + 1)) continue;
          const col = T - 1, p1 = pos0 + col;
          const dU = new ArrayBuffer(32); { const u = new Uint32Array(dU), f = new Float32Array(dU); u[0] = c.heads; u[1] = this.maxContext; u[2] = p1; u[3] = this.attnChunk; u[4] = this.maxChunks; f[5] = 1 / Math.sqrt(c.headDim); }
          const dUni = this.uniform(dU);
          const xCol: GPUBufferBinding = { buffer: B.x, offset: col * c.hidden * 4, size: c.hidden * 4 };
          this.dispatch(pass, dec, [{ buffer: B.q, offset: col * qd * 4, size: qd * 4 }, L.k, L.v, B.part, dUni], [Math.ceil((p1 + 1) / this.attnChunk), c.kvHeads, 1]);
          this.dispatch(pass, mrg, [B.part, { buffer: B.gate, offset: col * qd * 4, size: qd * 4 }, B.a16, dUni], [c.heads, 1, 1]);
          this.gemv(pass, 'o', 'add', L.o, { buffer: B.a16 }, xCol, c.hidden, qd, 1);
          this.castNorm(pass, xCol, c.hidden, 1, L.postNorm);
          this.gemv(pass, 'gateUp', 'swiglu', L.gateUp, { buffer: B.x16 }, { buffer: B.h16 }, c.intermediate, c.hidden, 1, true);
          this.gemv(pass, 'down', 'add', L.down, { buffer: B.h16 }, xCol, c.hidden, c.intermediate, 1);
          tap(li);
          continue;
        }
        if (gemmPath) this.dispatch(pass, pre, [B.q, L.k, L.v, B.gate, B.a16, attUni], attGrid);
        else if (!cols) {
          this.dispatch(pass, dec, [B.q, L.k, L.v, B.part, attUni], attGrid);
          this.dispatch(pass, mrg, [B.part, B.gate, B.a16, attUni], [c.heads, 1, 1]);
        } else {
          // Teleport columns: column t is a decode query at row pos0 + t over rows 0..pos0 + t (the prologue stored all T rows first).
          for (let t = 0; t < T; t++) {
            const p1 = pos0 + t;
            const dU = new ArrayBuffer(32); { const u = new Uint32Array(dU), f = new Float32Array(dU); u[0] = c.heads; u[1] = this.maxContext; u[2] = p1; u[3] = this.attnChunk; u[4] = this.maxChunks; f[5] = 1 / Math.sqrt(c.headDim); }
            // Wave 14A recording: column t's uniform is the same for every layer, one GPU-written slot; its grid becomes indirect.
            const dUni = this.gresRec ? this.gresSlot(1 + t, dU) : this.uniform(dU);
            const g: [number, number, number] = [Math.ceil((p1 + 1) / this.attnChunk), c.kvHeads, 1];
            if (this.gresRec) this.gresRec.cols.push({ grid: g, t });
            else if (this.rec) this.colDyn.push({ u: dUni as GPUBuffer, a: dU, t, grid: g });
            this.dispatch(pass, dec, [{ buffer: B.q, offset: t * qd * 4, size: qd * 4 }, L.k, L.v, B.part, dUni], g);
            this.dispatch(pass, mrg, [B.part, { buffer: B.gate, offset: t * qd * 4, size: qd * 4 }, { buffer: B.a16, offset: t * qd * actB, size: qd * actB }, dUni], [c.heads, 1, 1]);
          }
        }
        outProj(L.o, qd);
      }
      if (gemmPath) {
        this.gemm(pass, 'swiglu', L.gateUp, B.x, B.h16, c.intermediate, c.hidden, T, L.postNorm, false, true);
        this.gemm(pass, 'add', L.down, B.h16, B.x, c.hidden, c.intermediate, T, undefined, true);
      } else {
        this.castNorm(pass, { buffer: B.x }, c.hidden, C, L.postNorm);
        this.gemv(pass, 'gateUp', 'swiglu', L.gateUp, { buffer: B.x16 }, { buffer: B.h16 }, c.intermediate, c.hidden, C, true);
        this.gemv(pass, 'down', 'add', L.down, { buffer: B.h16 }, { buffer: B.x }, c.hidden, c.intermediate, C);
      }
      tap(li);
    }
    if (vf) this.encodeHeadAll(pass, T, vf.logits);
    else if (head) this.encodeHead(pass, T - 1, T === 1);
    pass?.end();
    if (!this.rec) { this.convPar ^= 1; this.deltaPos = pos0 + T; this.deltaZero = false; }
  }

  /** The hybrid prefill loop: chunks of `step`, cut at `snap.at` (so the recurrent state exists at exactly that position) where the snapshot copy is encoded.
   *  The work is cut into submits that stay well under Windows WDDM's 2 second limit: by the budget warmup() timed (EngineOptions.maxSubmitMs), between
   *  layers, on every tier; before that, one submit per `portablePrefillSubmitChunk` tokens on the portable tiers and one for the prompt on the fast tier.
   *  Tap `xo` (absent = as before): chunks from position `fullTo` on run only layers [0, stopAt); the last chunk carries `taps`. */
  private encodePrefillHybrid(enc: GPUCommandEncoder, ids: number[], step: number, snap: { at: number; buf: GPUBuffer } | null, withHead = true,
    xo: { stopAt?: number; fullTo?: number; taps?: { after: number; row: number }[] } = {}): GPUCommandEncoder {
    const NL = this.hl.length;
    const maxSubMs = this.opts.maxSubmitMs ?? DEFAULT_MAX_SUBMIT_MS;
    const budget = this.submitBudget < Infinity ? this.submitBudget : (!this.isPortableTier && maxSubMs > 0 && Number.isFinite(maxSubMs) ? UNTIMED_FAST_SUBMIT_BUDGET : Infinity);
    const timed = budget < Infinity;
    const perChunk = this.isPortableTier && !(this.submitBudget < Infinity);
    const capped = this.isPortableTier && (!(this.submitBudget < Infinity) || this.opts.portablePrefillSubmitChunk !== undefined) ? Math.min(step, this.portableSubmitChunk()) : step;
    const plan = planPrefillSubmits(capped, NL, budget);
    let used = 0;
    const flush = () => {
      this.device.queue.submit([enc.finish()]);
      this.releaseStaging(enc);
      this.uniUsed = 0;
      enc = this.device.createCommandEncoder();
      used = 0;
    };
    for (let s = 0; s < ids.length;) {
      let e = Math.min(s + plan.tokens, ids.length);
      if (snap && this.pos < snap.at && this.pos + (e - s) > snap.at) e = s + (snap.at - this.pos);
      // Do not open a new 64-column GEMM tile for 1 leftover token: trim uniformly for both plain and MTP prefills
      // so T = 1 runs the exact 1-column GEMV path (bit-identical between MTP and plain, and bit-identical to 0.4.0).
      const rem64 = (e - s) % 64;
      if (e - s > 64 && rem64 === 1) e -= 1;
      const part = ids.slice(s, e), T = part.length;
      const shallow = xo.stopAt !== undefined && this.pos >= (xo.fullTo ?? 0);
      const last = e >= ids.length, end = shallow ? xo.stopAt! : NL;
      const group = timed ? Math.max(1, Math.min(end, Math.floor(budget / T))) : end;
      const parity = this.convPar;
      for (let l0 = 0; l0 < end; l0 += group) {
        const l1 = Math.min(l0 + group, end);
        if (timed && used > 0 && used + (l1 - l0) * T > budget) flush();
        if (l0 === 0) this.stageIds(enc, part, this.bufs.ids);
        this.convPar = parity;
        this.encodeHybrid(enc, T, this.pos, withHead && last && l1 === NL, { ...(l0 > 0 || l1 < NL ? { layers: [l0, l1] as [number, number], skipEmbed: l0 > 0 } : {}), ...(last && xo.taps ? { taps: xo.taps } : {}) });
        used += (l1 - l0) * T;
      }
      this.pos += T;
      // Native MTP drafting: every chunk but the last fills its MTP rows now, before the next chunk reuses the scratch (encodeMtpChunk).
      if (this.mtpFill && withHead && xo.stopAt === undefined && !xo.taps) {
        if (last) this.mtpFill.last = { pos0: this.pos - T, T };
        else this.encodeMtpChunk(enc, this.pos - T, T, false);
      }
      if (snap && this.pos === snap.at) this.encodeDeltaCopy(enc, snap.buf, false);
      if (perChunk && !last) flush();
      s = e;
    }
    return enc;
  }

  /**
   * Time this GPU once its kernels are compiled: starts small (16 prompt tokens under the cold-start budget so even a very slow GPU cannot hit
   * Windows' 2 s TDR reset), sets a preliminary submit budget, then refines on 16 and (when fast enough) 64 prompt tokens and plain decode steps.
   * Works on both dense (Llama/Qwen3/SmolLM2) and hybrid (Qwen3.5/fit-0.8b) models.
   */
  private async timeSubmits(ids: number[]): Promise<void> {
    const limit = this.opts.maxSubmitMs ?? DEFAULT_MAX_SUBMIT_MS;
    if (this.opts.maxSubmitMs === 0) return;
    if (!(limit > 0)) throw Error(`decoder: maxSubmitMs must be 0 (off) or a positive number of ms, got ${String(this.opts.maxSubmitMs)}`);
    const NL = this.hy ? this.hl.length : this.layers.length;
    if (NL === 0) return;
    const long: number[] = [];
    while (long.length < 64) long.push(...ids);
    const run = async (T: number) => {
      this.reset();
      const t0 = performance.now();
      await this.prefill(long.slice(0, T));
      return (performance.now() - t0) / T;
    };
    const best = async (time: () => Promise<number>) => {
      const until = performance.now() + TIMING_MS;
      let ms = await time();
      for (let n = 1; n < 8 && performance.now() < until; n++) ms = Math.min(ms, await time());
      return ms;
    };
    // Start small: keep the cold-start budget active for the first 16-token probe so a slow iGPU never submits all layers at once.
    if (!(this.submitBudget < Infinity)) this.submitBudget = COLD_SUBMIT_BUDGET;
    const probe16 = await run(16);
    if (probe16 > 0) this.submitBudget = Math.max(8, Math.floor((limit * NL) / probe16));
    let perToken = await best(() => run(16));
    if (perToken > 0) this.submitBudget = Math.max(8, Math.floor((limit * NL) / perToken));
    // Grow to 64 tokens (with submitBudget already active so 64 tokens still splits between layers on slow chips).
    if (perToken * 64 <= limit * 4) {
      await run(64);
      perToken = await best(() => run(64));
      if (perToken > 0) this.submitBudget = Math.max(8, Math.floor((limit * NL) / perToken));
    }
    let id = await this.step();
    const stepMs = await best(async () => {
      const t0 = performance.now();
      id = await this.step(id);
      return performance.now() - t0;
    });
    this.speed = { promptMsPerToken: perToken, stepMs };
    this.adapterInfo.promptMsPerToken = perToken.toFixed(3);
    this.adapterInfo.stepMs = stepMs.toFixed(2);
    this.adapterInfo.submitTokenLayers = String(this.submitBudget);
  }

  // ------------------------------------------------------------------------------------ Wave 9A: pruned prefill
  private ensurePruneBufs() {
    if (this.pruneBufs) return this.pruneBufs;
    const c = this.cfg, M = this.maxContext, st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    this.pruneBufs = {
      stash: this.buf('activation', { label: 'prune-stash', size: M * c.hidden * 4, usage: st }),
      kvTmp: this.buf('activation', { label: 'prune-kv-tmp', size: c.kvHeads * M * c.headDim * 2, usage: st }),
      score: this.buf('activation', { label: 'prune-score', size: PRUNE_MAX_QUERIES * c.heads * M * 4, usage: st }),
      scoreRead: this.buf('activation', { label: 'prune-score-read', size: PRUNE_MAX_QUERIES * c.heads * M * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      pos: this.buf('activation', { label: 'prune-pos', size: M * 4, usage: st }),
      idx: this.buf('activation', { label: 'prune-idx', size: M * 4, usage: st }),
    };
    return this.pruneBufs;
  }

  /**
   * The pruned prefill of `ids` from the current position (see `prefillPrune`). Positions up to the snapshot point are prefilled normally (with
   * the snapshot copy), the rest runs layers 0..layer, one GPU readback scores the eligible positions, then the kept columns run the remaining
   * layers. Resolves with the encoder of the last pass (not yet submitted; the caller submits it with its read) and the count of leading rows
   * that are still the prompt's own positions (null when it fell back to a normal prefill).
   * Tap `xo` (absent = as before): the kept columns stop at layer `stopAt` and the last chunk carries `taps` instead of the head.
   */
  private async prefillPruned(ids: number[], P: NonNullable<DecoderGenerateOptions['prefillPrune']>, snap: { at: number; buf: GPUBuffer } | null,
    xo: { stopAt?: number; taps?: { after: number; row: number }[] } = {}): Promise<{ enc: GPUCommandEncoder; known: number | null }> {
    const c = this.cfg, N = ids.length, start0 = this.pos, step = this.opts.prefillChunk || 512, d = this.device;
    const attnLayers = this.hl.flatMap((L, i) => (L.kind === 'attn' ? [i] : []));
    const layer = P.afterLayer ?? attnLayers[0];
    if (this.hl[layer]?.kind !== 'attn' || layer >= this.hl.length - 1) throw Error(`decoder: prefillPrune.afterLayer ${layer} is not a full-attention layer before the last`);
    const stopAt = xo.stopAt ?? this.hl.length;
    if (stopAt <= layer + 1) throw Error(`decoder: stopAtLayer ${stopAt} must be past the prune layer ${layer}`);
    const P0 = snap && snap.at > start0 ? snap.at : start0;
    const e0 = Math.max(P0, Math.floor(P.protectHeadTo ?? 0));
    const e1 = N - Math.max(1, Math.floor(P.protectTail ?? 32));
    const Qn = Math.max(1, Math.min(PRUNE_MAX_QUERIES, Math.floor(P.queries ?? 16), N - P0, step));
    const keep = Math.max(0, Math.min(1, P.keep));
    if (e1 - e0 < 64) {
      this.lastPruneStats = { region: N - P0, eligible: Math.max(0, e1 - e0), dropped: 0, kept: N - P0, layer, queries: Qn, fallback: true };
      let enc = d.createCommandEncoder();
      this.uniUsed = 0;
      if (xo.taps) enc = this.encodePrefillHybrid(enc, ids.slice(this.pos), this.opts.prefillChunk ? this.opts.prefillChunk : PREFILL_GEMV_COLS, snap, false, { stopAt, fullTo: snap?.at, taps: xo.taps });
      else enc = this.encodePrefill(enc, ids.slice(this.pos), snap);
      this.markPos();
      this.cached = ids.slice();
      return { enc, known: null };
    }
    const pb = this.ensurePruneBufs(), B = this.bufs, hid = c.hidden;
    const gather = this.pipe('prune-gather', gatherRowsWgsl);
    // Phase 0 + A: the shared part normally, then layers 0..layer over [P0, N), stashing each chunk's hidden states. Chunks are aligned to the
    // end so the last one (whose layer-`layer` queries score the keys) is a full chunk.
    let enc = d.createCommandEncoder();
    this.uniUsed = 0;
    if (P0 > this.pos) enc = this.encodePrefillHybrid(enc, ids.slice(this.pos, P0), step, snap, false);
    const M = N - P0, par0 = this.convPar;
    let lastT = 0;
    for (let s = 0; s < M;) {
      const T = s === 0 ? (M % step || step) : step;
      this.stageIds(enc, ids.slice(P0 + s, P0 + s + T), B.ids);
      this.encodeHybrid(enc, T, P0 + s, false, { layers: [0, layer + 1] });
      enc.copyBufferToBuffer(B.x, 0, pb.stash, s * hid * 4, T * hid * 4);
      s += T; lastT = T;
    }
    const parA = this.convPar;
    this.convPar = par0;
    const LA = this.hl[layer] as AttnLayerW;
    const iu = new ArrayBuffer(32); { const u = new Uint32Array(iu), f = new Float32Array(iu); u[0] = c.heads; u[1] = this.maxContext; u[2] = lastT - Qn; u[3] = N - Qn; u[4] = N; u[5] = N; f[6] = 1 / Math.sqrt(c.headDim); u[7] = c.heads / c.kvHeads; }
    {
      const pass = enc.beginComputePass();
      this.dispatch(pass, this.pipe('prune-importance', () => attnImportanceWgsl(this.hasF16)), [B.q, LA.k, pb.score, this.uniform(iu)], [c.heads, Qn, 1]);
      pass.end();
    }
    const scoreBytes = Qn * c.heads * N * 4;
    enc.copyBufferToBuffer(pb.score, 0, pb.scoreRead, 0, scoreBytes);
    d.queue.submit([enc.finish()]);
    this.releaseStaging(enc);
    this.uniUsed = 0;
    await pb.scoreRead.mapAsync(GPUMapMode.READ, 0, scoreBytes);
    const sc = new Float32Array(pb.scoreRead.getMappedRange(0, scoreBytes).slice(0));
    pb.scoreRead.unmap();
    const recv = new Float64Array(N);
    for (let r = 0; r < Qn * c.heads; r++) for (let j = e0; j < e1; j++) recv[j] += sc[r * N + j];
    const kept = choosePrunedPositions(P0, N, e0, e1, (p) => recv[p], keep);
    const K = kept.length;
    // Phase B: compact the K/V rows of the full-attention layers already run, then the kept columns through the remaining layers at their
    // original RoPE positions.
    d.queue.writeBuffer(pb.pos, 0, new Uint32Array(kept));
    d.queue.writeBuffer(pb.idx, 0, new Uint32Array(kept.map((p) => p - P0)));
    const enc2 = d.createCommandEncoder();
    const rowBytes = c.headDim * 2, rowWords = rowBytes / 4, planeWords = this.maxContext * rowWords;
    for (const li of attnLayers) {
      if (li > layer) break;
      const L = this.hl[li] as AttnLayerW;
      for (const kv of [L.k, L.v]) {
        for (let h = 0; h < c.kvHeads; h++) enc2.copyBufferToBuffer(kv, (h * this.maxContext + P0) * rowBytes, pb.kvTmp, h * this.maxContext * rowBytes, M * rowBytes);
        const pass = enc2.beginComputePass();
        this.dispatch(pass, gather, [pb.kvTmp, kv, pb.idx, this.uniform(gatherParams(K, rowWords, planeWords, planeWords, 0, P0, 0))], [Math.ceil(rowWords / 64), K, c.kvHeads]);
        pass.end();
      }
    }
    for (let s = 0; s < K;) {
      const T = s === 0 ? (K % step || step) : step;
      const pass = enc2.beginComputePass();
      this.dispatch(pass, gather, [pb.stash, B.x, pb.idx, this.uniform(gatherParams(T, hid, 0, 0, 0, 0, s))], [Math.ceil(hid / 64), T, 1]);
      pass.end();
      const lastB = s + T >= K;
      this.encodeHybrid(enc2, T, P0 + s, lastB && !xo.taps, { layers: [layer + 1, stopAt], skipEmbed: true, posIdx: pb.pos, posOff: s, ...(lastB && xo.taps ? { taps: xo.taps } : {}) });
      s += T;
    }
    // The layers of phase A advanced their conv rings once per phase A chunk, the rest once per phase B chunk: give them one parity.
    const parB = this.convPar;
    if (parA !== parB) {
      const { conv } = deltaLayerStateBytes(c);
      for (let li = 0; li <= layer; li++) { const L = this.hl[li]; if (L.kind === 'delta') enc2.copyBufferToBuffer(L.conv[parA], 0, L.conv[parB], 0, conv); }
    }
    this.pos = P0 + K;
    this.ropeOff = N - this.pos;
    this.deltaPos = this.pos; this.deltaZero = false;
    this.cached = ids.slice(0, P0);
    this.markPos();
    this.lastPruneStats = { region: M, eligible: e1 - e0, dropped: N - P0 - K, kept: K, layer, queries: Qn, fallback: false };
    return { enc: enc2, known: P0 };
  }

  /** Copy every DeltaNet layer's state and CURRENT conv ring into (toLive false) or out of (toLive true) a snapshot buffer; ring slot 0 of the live pair on restore. */
  private encodeDeltaCopy(enc: GPUCommandEncoder, buf: GPUBuffer, toLive: boolean) {
    const { state, conv } = deltaLayerStateBytes(this.cfg);
    let off = 0;
    for (const L of this.hl) {
      if (L.kind !== 'delta') continue;
      const ring = toLive ? L.conv[0] : L.conv[this.convPar];
      if (toLive) { enc.copyBufferToBuffer(buf, off, L.S, 0, state); enc.copyBufferToBuffer(buf, off + state, ring, 0, conv); }
      else { enc.copyBufferToBuffer(L.S, 0, buf, off, state); enc.copyBufferToBuffer(ring, 0, buf, off + state, conv); }
      off += state + conv;
    }
  }

  /** Zero every DeltaNet state and conv ring (a new sequence from position 0). A no-op while they already are zero. */
  private resetDeltaState() {
    if (!this.deltaZero) {
      const enc = this.device.createCommandEncoder({ label: 'delta-state reset' });
      for (const L of this.hl) if (L.kind === 'delta') { enc.clearBuffer(L.S); enc.clearBuffer(L.conv[0]); enc.clearBuffer(L.conv[1]); }
      this.device.queue.submit([enc.finish()]);
    }
    this.convPar = 0; this.deltaPos = 0; this.deltaZero = true;
  }

  private restoreDeltaState(slotId: number) {
    const buf = this.deltaSnaps.get(slotId);
    if (!buf) throw Error(`decoder: prefix slot ${slotId} has no DeltaNet state`);
    const enc = this.device.createCommandEncoder({ label: 'delta-state restore' });
    this.encodeDeltaCopy(enc, buf, true);
    this.device.queue.submit([enc.finish()]);
    this.convPar = 0; this.deltaZero = false;
  }

  /** Hybrid prefix cache: the KV of the full-attention layers goes through the shared cache (exact slots only), the recurrent halves through `deltaSnaps`. */
  private initHybridPrefixCache(options: PrefixKvCacheOptions) {
    const c = this.cfg, kvLayers = kvLayersOf(c);
    const layout = createPrefixKvLayout(this.maxContext, kvLayers.map(() => decoderKvRowBytes(c, 'f16')));
    const backend = createDecoderPrefixCopyBackend<GPUBuffer>(
      this.device as unknown as PrefixGpuDevice<GPUBuffer>, layout,
      (i) => { const L = this.hl[kvLayers[i]] as AttnLayerW; return { k: L.k, v: L.v }; },
      { add: (n) => this.vram.add('prefix', n), sub: (n) => this.vram.sub('prefix', n) }, c.kvHeads);
    // The recurrent halves are not in the cache's byte count; hold back their worst case so the user's maxBytes stays an upper bound on both.
    const askedSlots = options.maxSlots ?? 4, userMax = options.maxBytes ?? 256 * 1024 * 1024;
    // Wave 10E: a budget whose recurrent reserve (slots x the DeltaNet state, about 20 MB a slot on Qwen3.5-2B) left no room for any KV rows
    // made every save fail as 'too-large', so prefix reuse silently never happened (e.g. { maxSlots: 8, maxBytes: 128 MB }). Such a budget now
    // keeps fewer slots, as many as leave at least a quarter of maxBytes for KV rows (at least one slot), and says so once. Budgets that already
    // left that much (the defaults among them) are unchanged.
    const stateBytes = hybridSnapshotStateBytes(c);
    let slots = askedSlots;
    while (slots > 1 && userMax - slots * stateBytes < userMax / 4) slots--;
    if (slots !== askedSlots) console.warn(`decoder: prefix cache maxBytes ${userMax} holds the recurrent state of ${slots} of the ${askedSlots} requested slots (${stateBytes} B each) with room left for KV rows; using maxSlots ${slots}`);
    this.prefixSlotsEffective = slots;
    this.prefixUserMaxBytes = userMax;
    this.prefixMinTokens = options.minPrefixTokens ?? DEFAULT_PREFIX_MIN_TOKENS;
    this.prefixCache = new PrefixKvCache<GPUBuffer>(layout, backend, {
      ...options, maxSlots: slots, maxBytes: Math.max(1, userMax - slots * stateBytes), leaveTokens: Math.max(1, options.leaveTokens ?? 1), exactSlots: true, canCutAt: undefined,
    });
  }

  /** Build PrefixSaveOptions from a request, honoring cache-level defaultAdmit ('always' plain LRU by default, or opt-in 'reuse') while explicit operations always admit. */
  private promptSaveOptions(o: DecoderPrefixRequest, meta?: { explicit?: boolean; warmed?: boolean }): PrefixSaveOptions {
    const tag = o.prefixCacheTag ?? o.tag;
    const pinned = o.pinPrefix ?? o.pinned;
    const explicit = meta?.explicit === true || o.savePrefix === true || o.savePrefixTokens !== undefined || pinned === true || tag !== undefined;
    const cacheDefault = this.prefixCache?.defaultAdmit ?? 'always';
    return {
      tag,
      pinned,
      admit: explicit ? 'always' : cacheDefault,
      ...(meta?.warmed ? { warmed: true } : {}),
      ...(this.activeLora !== null ? { scope: this.activeLora } : {}),
    };
  }

  /** Before a hybrid prefill: decide whether this prompt's snapshot is taken, and at which position (savePrefixTokens, else the whole prompt). */
  private planDeltaSnap(ids: readonly number[], o: DecoderPrefixRequest, meta?: { explicit?: boolean; warmed?: boolean }): { at: number; buf: GPUBuffer } | null {
    this.discardPendingDelta();
    if (!this.prefixCache || o.savePrefix === false) return null;
    const n = o.savePrefixTokens !== undefined ? Math.min(ids.length, Math.max(0, Math.floor(o.savePrefixTokens))) : ids.length;
    // The state at position n exists only if prefill passes through it: n must be ahead of the position this prefill starts from.
    if (n < this.prefixMinTokens || n <= this.pos) return null;
    const target = n === ids.length ? ids : ids.slice(0, n);
    const saveOpts = this.promptSaveOptions(o, meta);
    if (typeof this.prefixCache.canSave === 'function') {
      const check = this.prefixCache.canSave(target, saveOpts);
      if (!check.canSave) {
        if (check.reason === 'scan-protected' && typeof this.prefixCache.recordCandidate === 'function') {
          this.prefixCache.recordCandidate(target, saveOpts.scope);
        }
        return null;
      }
    }
    const bytes = hybridSnapshotStateBytes(this.cfg);
    const buf = this.buf('prefix', { label: 'delta-snapshot', size: bytes, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.pendingDelta = { at: n, buf };
    // An MTP request's snapshot also keeps its MTP rows and boundary row, so a later MTP request that restores it drafts with exact rows.
    if (this.mtpFill && this.mtp) this.pendingMtp = this.allocMtpSnap(n);
    return this.pendingDelta;
  }

  private discardPendingDelta() {
    this.discardPendingMtp();
    const p = this.pendingDelta; this.pendingDelta = null;
    if (p) { this.vram.sub('prefix', hybridSnapshotStateBytes(this.cfg)); p.buf.destroy(); }
  }

  /** Free the recurrent halves of every slot the cache no longer holds (evicted, superseded, invalidated, cleared). */
  private reconcileDeltaSnaps() {
    if (this.deltaSnaps.size === 0 && this.mtpSnaps.size === 0) return;
    const live = new Set(this.prefixCache?.slotInfo().map((s) => s.slotId) ?? []);
    for (const [id, s] of [...this.mtpSnaps]) if (!live.has(id)) { this.mtpSnaps.delete(id); s.kv.destroy(); s.h.destroy(); this.vram.sub('prefix', s.bytes); }
    for (const [id, buf] of [...this.deltaSnaps]) if (!live.has(id)) { this.deltaSnaps.delete(id); this.vram.sub('prefix', hybridSnapshotStateBytes(this.cfg)); buf.destroy(); }
  }

  /** After a hybrid snapshot's KV was offered to the cache: keep its recurrent half when the slot was saved at exactly the planned position. */
  private finishDeltaSnap(res: PrefixSaveResult | null) {
    const p = this.pendingDelta;
    if (!p) { this.discardPendingMtp(); return; }
    if (res && res.saved && res.tokens === p.at) {
      this.pendingDelta = null; this.deltaSnaps.set(res.slotId, p.buf);
      const m = this.pendingMtp;
      if (m && m.at === p.at) {
        this.pendingMtp = null;
        const old = this.mtpSnaps.get(res.slotId);
        if (old) { old.kv.destroy(); old.h.destroy(); this.vram.sub('prefix', old.bytes); }
        this.mtpSnaps.set(res.slotId, m);
      }
    } else this.discardPendingDelta();
    this.discardPendingMtp();
    this.reconcileDeltaSnaps();
  }

  /** The best whole-slot snapshot for `ids` (longest, leaving at least one token to prefill), restored into the live KV and state; 0 when none. */
  private restoreBestSnapshot(ids: readonly number[], floor: number): number {
    const pc = this.prefixCache;
    if (!pc || ids.length <= 1) return 0;
    const peek = pc.matchPrefix(ids, { peek: true, leaveTokens: 1, scope: this.activeLora ?? undefined });
    if (!peek || peek.reuseTokens <= floor || !this.deltaSnaps.has(peek.slotId)) return 0;
    const hit = pc.matchPrefix(ids, { leaveTokens: 1, scope: this.activeLora ?? undefined });
    if (!hit || hit.reuseTokens <= floor) return 0;
    const restored = pc.restorePrefix(hit.slotId, undefined, hit.reuseTokens);
    this.restoreDeltaState(hit.slotId);
    this.restoreMtpSnap(hit.slotId, restored.restored, restored.tokens);
    this.pos = restored.restored; this.deltaPos = restored.restored; this.cached = restored.tokens;
    return restored.restored;
  }

  // GEMM prefill path, filled in kernels/gemm.ts and kernels/attnPrefill.ts.
  private encodeGemmColumns(enc: GPUCommandEncoder | null, T: number, pos0: number, head: boolean,
    xo: { layers?: [number, number]; skipEmbed?: boolean } = {}) {
    const c = this.cfg, B = this.bufs;
    const qd = c.heads * c.headDim, kvd = c.kvHeads * c.headDim, qkvRows = qd + 2 * kvd;
    const [l0, l1] = xo.layers ?? [0, this.layers.length];
    const pass = this.rec ? null : enc!.beginComputePass();
    if (!xo.skipEmbed) this.encodeEmbed(pass, B.ids, B.x, T);
    const pros = this.prologues();
    const proU = new ArrayBuffer(32); { const u = new Uint32Array(proU), f = new Float32Array(proU); u[0] = c.heads; u[1] = c.kvHeads; u[2] = pos0; u[3] = this.maxContext; f[4] = c.eps; u[5] = qkvRows; u[6] = c.rotaryDim; }
    const proUni = this.uniform(proU);
    const ao = { ...ATTN_PREFILL_DEFAULT };
    const G = c.heads / c.kvHeads;
    // The tiled kernel (kernels/attnTile.ts) takes head_dim 64 or 128 and G up to 16, and 256 invocations
    // and attnTileStorageBytes of workgroup memory (31,488 B at head_dim 128: more than the 16,384 B the
    // specification guarantees, so a floor-limit device cannot take it); anything else uses the general
    // kernel, whose block is sized to the device.
    const tiled = (c.headDim === 128 || c.headDim === 64) && G <= 16 && this.opts.attnTile !== false && this.tileFits(G);
    if (!tiled) ao.BQ = this.prefillBq(G, ao.BQ);
    // One prefill attention pipeline per KV precision in use (a uniform cache has exactly one, as before).
    const att = (li: number) => {
      const kq8 = this.layerKv[li] ?? 0;
      return tiled ? this.pipe(`attn-tile-g${G}-d${c.headDim}-o16${this.kvq8Name(kq8)}`, () => attnTileWgsl(c.headDim, G, true, this.reduce, kq8))
        : this.pipe(`attn-prefill-g${G}-${ao.BQ}-${ao.BK}-${ao.qGlobal}-${ao.vGlobal}-d${c.headDim}${this.kvq8Name(kq8)}`, () => attnPrefillWgsl(c.headDim, G, ao.BQ, ao.BK, ao.qGlobal, ao.vGlobal, this.reduce, kq8, this.hasF16));
    };
    const attGroups = tiled ? Math.ceil(T / attnTileTokens(G)) : Math.ceil(T / ao.BQ);
    const attU = new ArrayBuffer(32); { const u = new Uint32Array(attU), f = new Float32Array(attU); u[0] = c.heads; u[1] = this.maxContext; u[2] = pos0; u[3] = T; f[5] = 1 / Math.sqrt(c.headDim); }
    const attUni = this.uniform(attU);
    // The last layer's output is only ever read by the head, for the prompt's final token. Every
    // chunk still stores that layer's K and V (above); a non-final chunk stops there, and the final
    // chunk runs attention, o and the MLP for its last column only.
    const prune = this.opts.pruneLastLayer !== false;
    for (let li = l0; li < l1; li++) {
      const L = this.layers[li];
      this.gemm(pass, 'store', L.qkv, B.x, B.qkv, qkvRows, c.hidden, T, L.inNorm);
      this.addQkvBias(pass, L, qkvRows, T);
      this.dispatch(pass, pros[li], [B.qkv, B.q, L.k, L.v, this.rope, L.qkNorm, proUni], [c.heads + 2 * c.kvHeads, T, 1]);
      if (prune && li === this.layers.length - 1) {
        if (!head) continue;
        const col = T - 1, p1 = pos0 + col;
        const dAtt = this.decodeAttnPipe(this.layerKv[li] ?? 0);
        const dU = new ArrayBuffer(32); { const u = new Uint32Array(dU), f = new Float32Array(dU); u[0] = c.heads; u[1] = this.maxContext; u[2] = p1; u[3] = this.attnChunk; u[4] = this.maxChunks; f[5] = 1 / Math.sqrt(c.headDim); }
        const dUni = this.uniform(dU);
        const xCol: GPUBufferBinding = { buffer: B.x, offset: col * c.hidden * 4, size: c.hidden * 4 };
        this.dispatch(pass, dAtt, [{ buffer: B.q, offset: col * qd * 4, size: qd * 4 }, L.k, L.v, B.part, dUni], [Math.ceil((p1 + 1) / this.attnChunk), c.kvHeads, 1]);
        this.dispatch(pass, this.pipe(`attn-merge-16-d${c.headDim}${this.opts.mergeUnroll && this.opts.mergeUnroll > 1 ? '-u' + this.opts.mergeUnroll : ''}`, () => ATTN_MERGE_WGSL(this.hasF16, c.headDim, this.opts.mergeUnroll ?? 1)), [B.part, B.a16, dUni], [c.heads, 1, 1]);
        this.gemv(pass, 'o', 'add', L.o, { buffer: B.a16 }, xCol, c.hidden, qd, 1);
        this.castNorm(pass, xCol, c.hidden, 1, L.postNorm);
        this.gemv(pass, 'gateUp', 'swiglu', L.gateUp, { buffer: B.x16 }, { buffer: B.h16 }, c.intermediate, c.hidden, 1, true);
        this.gemv(pass, 'down', 'add', L.down, { buffer: B.h16 }, xCol, c.hidden, c.intermediate, 1);
        continue;
      }
      if (tiled) {
        // f16 straight out of attention and out of the SwiGLU GEMM: no cast pass before o or down.
        this.dispatch(pass, att(li), [B.q, L.k, L.v, B.a16, attUni], [attGroups, c.heads / G, 1]);
        this.gemm(pass, 'add', L.o, B.a16, B.x, c.hidden, qd, T, undefined, true);
        this.gemm(pass, 'swiglu', L.gateUp, B.x, B.h16, c.intermediate, c.hidden, T, L.postNorm, false, true);
        this.gemm(pass, 'add', L.down, B.h16, B.x, c.hidden, c.intermediate, T, undefined, true);
        continue;
      }
      this.dispatch(pass, att(li), [B.q, L.k, L.v, B.attn, attUni], [attGroups, c.heads / G, 1]);
      this.gemm(pass, 'add', L.o, B.attn, B.x, c.hidden, qd, T);
      this.gemm(pass, 'swiglu', L.gateUp, B.x, B.h, c.intermediate, c.hidden, T, L.postNorm);
      this.gemm(pass, 'add', L.down, B.h, B.x, c.hidden, c.intermediate, T);
    }
    if (head) this.encodeHead(pass, T - 1);
    pass?.end();
  }

  /** x is f32 (cast to f16 first, through RMSNorm when normW) or, with xIs16, already f16. */
  private gemm(pass: GPUComputePassEncoder | null, mode: GemvMode, w: [GPUBuffer, GPUBuffer], x: GPUBuffer, dst: GPUBuffer, rows: number, K: number, T: number,
    normW?: GPUBuffer, xIs16 = false, out16 = false) {
    const gg = this.ggml.size ? this.ggml.get(w[0]) : undefined;
    const o: GemmOpts = { ...this.gemmBase, mode, norm: !!normW, out16, w8: this.w8.has(w[0]) };
    let xin = x;
    if (!xIs16) {
      const sg = !!normW && this.reduce === 'subgroup' && this.fastNormSg;
    const cast = this.pipe(`cast-f16${normW ? '-norm' : ''}`, () => CAST_F16_WGSL(!!normW, this.hasF16, sg));
      const cu = new ArrayBuffer(32); { const u = new Uint32Array(cu), f = new Float32Array(cu); u[0] = K; u[1] = T; f[2] = this.cfg.eps; }
      this.dispatch(pass, cast, normW ? [x, this.bufs.x16, this.uniform(cu), normW] : [x, this.bufs.x16, this.uniform(cu)], [T, 1, 1]);
      xin = this.bufs.x16;
    }
    const site = this.activeLora !== null ? this.loraSites.get(w[0]) : undefined;
    const ad = site ? this.loras.get(this.activeLora!)! : null;
    if (site && ad && mode === 'swiglu' && site.kind === 'gateUp' && ad.gateUpLayers.has(site.layer)) { this.gateUpSplit(pass, ad, site, w, { buffer: xin }, { buffer: dst }, rows, K, T, out16, true); return; }
    if (gg) this.gemmGgml(pass, gg, mode, xin, dst, rows, K, T, out16);
    else {
      if (o.w8 && !o.blk) throw Error('decoder: 8 bit weights need the blocked GEMM (gemm.blk)');
      const p = this.pipe(gemmName(o), () => gemmWgsl(o, this.hasF16));
      this.dispatch(pass, p, [w[0], w[1], xin, dst, this.uniform(gemmParams(rows, K, T))], gemmDispatch(o, rows, T));
    }
    if (site && ad) this.loraAdd(pass, ad, site, { buffer: xin }, { buffer: dst }, rows, K, T);
  }

  /** qkv[t, r] += bias[r] for a layer that has a q | k | v bias (qwen2 GGUF); a no-op otherwise. */
  private addQkvBias(pass: GPUComputePassEncoder | null, L: LayerW, rows: number, T: number) {
    if (!L.qkvBias) return;
    this.dispatch(pass, this.pipe('ggml-qkv-bias', ggmlBiasWgsl), [this.bufs.qkv, L.qkvBias, this.uniform(new Uint32Array([rows, T, 0, 0]).buffer)], [Math.ceil((rows * T) / 256), 1, 1]);
  }

  /** Whether Qwen3Engine routes this GGML type (and optional swiglu pair) through the register-blocked prefill GEMM (gemmBlk.ts).
   *  Measured on Apple M1 (Q4_0 stays on gemm.ts; K-quants and 2-bit ternary cut TTFT on Qwen3.5-4B-Q4_K_M and Bonsai 4B).
   *  Skipped on NVIDIA where gemm.ts measured lower TTFT on RTX 5070 Qwen3.5-4B-Q4_K_M, and disabled automatically if the load-time check fails. */
  private useGgmlBlk(type: number, type2?: number): boolean {
    if (!this.hasF16 || !this.fastBlk) return false;
    if (isNvidiaAdapter(this.adapterInfo.vendor, this.adapterInfo.device)) return false;
    const ok = (t: number) => t === GGML.Q4_K || t === GGML.Q5_K || t === GGML.Q6_K || t === GGML.Q2_0 || t === GGML.PQ2_0 || t === GGML.PTQ1_0;
    if (!ok(type)) return false;
    if (type2 !== undefined && !ok(type2)) return false;
    return ggmlBlkSharedBytes({ ...GGML_BLK_FULL, type: 0, mode: 'swiglu', xf16: true }) <= (this.device.limits?.maxComputeWorkgroupStorageSize ?? 16384);
  }

  /** Prefill GEMM over GGUF weights (gguf/gemmBlk.ts for Q4_0 and Q6_K on f16 tiers, gguf/gemm.ts otherwise): `x16` holds T rows of K activations (f16, or f32 on the f32 tier). */
  private gemmGgml(pass: GPUComputePassEncoder | null, g: GgmlEntry, mode: GemvMode, x16: GPUBuffer, dst: GPUBuffer, rows: number, K: number, T: number, out16: boolean, part?: 'gate' | 'up') {
    let xr: GPUBufferBinding | null = null;
    const run = (m: GgmlMat, mode2: GgmlMode, rowsN: number, dstOff: number, o16: boolean, up?: { m: GgmlMat; r0: number; r1: number }, r0 = 0) => {
      if (up && !m.rot !== !up.m.rot) throw Error('decoder: a gate | up pair is either both Hadamard-folded or neither');
      const xin = m.rot ? (xr ??= this.rotateInput(pass, { buffer: x16 }, K, T, m.rot)) : x16;
      const type2 = up && up.m.type !== m.type ? up.m.type : undefined;
      if (this.useGgmlBlk(m.type, up?.m.type)) {
        const parts = this.forkTiles
          ? [{ geom: this.forkTiles.short ? GGML_BLK_SHORT : GGML_BLK_FULL, tok0: 0, T }]
          : ggmlBlkPlan(T);
        for (const pt of parts) {
          const bo: GgmlBlkOpts = { ...pt.geom, type: m.type, type2, mode: mode2, xf16: true, out16: o16 };
          const p = ggmlGemvParams({ rows: rowsN, K: m.K, type: m.type, type2, xStride: K, dstStride: rows, dstOff, rowOff0: up ? up.r0 : r0, rowOff1: up ? up.r1 : 0, T: pt.tok0 + pt.T });
          new Uint32Array(p)[10] = pt.tok0;
          const u = this.uniform(p);
          this.dispatch(pass, this.pipe(ggmlBlkName(bo), () => ggmlBlkWgsl(bo)), up ? [m.buf, up.m.buf, xin, dst, u] : [m.buf, xin, dst, u], ggmlBlkGrid(bo, rowsN, pt.T));
        }
        return;
      }
      // a chunk of <= 32 tokens on an f16 tier takes the 32 x 64 tile (gemm.ts GGML_GEMM_SHORT_T); longer chunks and the f32 tier keep their tiles
      const short = this.forkTiles ? this.forkTiles.short && this.hasF16 : ggmlGemmShort(this.hasF16, T);
      const o: GgmlGemmOpts = { type: m.type, type2, mode: mode2, xf16: this.hasF16, out16: o16 && this.hasF16, ...(short ? { short } : {}) };
      const u = this.uniform(ggmlGemvParams({ rows: rowsN, K: m.K, type: m.type, type2: o.type2, xStride: K, dstStride: rows, dstOff, rowOff0: up ? up.r0 : r0, rowOff1: up ? up.r1 : 0, T }));
      this.dispatch(pass, this.pipe(ggmlGemmName(o), () => ggmlGemmWgsl(o)), up ? [m.buf, up.m.buf, xin, dst, u] : [m.buf, xin, dst, u], ggmlGemmGrid(rowsN, T, this.hasF16, mode2, undefined, short));
    };
    if (g.kind === 'mat') {
      if (mode === 'swiglu' || g.m.K !== K || g.m.rows !== rows) throw Error(`decoder: GGUF matrix ${g.m.rows}x${g.m.K} does not match the ${mode} GEMM ${rows}x${K}`);
      run(g.m, mode, rows, 0, false);
    } else if (g.kind === 'qkv3') {
      if (mode !== 'store') throw Error('decoder: the split q | k | v matrices are a store GEMM');
      let off = 0;
      for (const m of g.parts) { run(m, 'store', m.rows, off, false); off += m.rows; }
      if (off !== rows) throw Error(`decoder: q | k | v rows ${off} do not match ${rows}`);
    } else if (part) {
      if (g.gate.K !== K) throw Error('decoder: the gate | up matrices do not match the GEMM input');
      if (part === 'gate') run(g.gate, 'store', rows, 0, false, undefined, g.gateRow0); else run(g.up, 'store', rows, 0, false, undefined, g.upRow0);
    } else {
      if (mode !== 'swiglu' || g.gate.K !== K) throw Error('decoder: the gate | up matrices are the swiglu GEMM');
      run(g.gate, 'swiglu', rows, 0, out16, { m: g.up, r0: g.gateRow0, r1: g.upRow0 });
    }
  }

  // -------------------------------------------------------------------------------- unmerged LoRA hot-swap (lora.ts)
  /** Map every LoRA-targetable weight matrix (by its GPU buffer) to its layer and the modules inside it. Built once, on the first adapter load. */
  private buildLoraSites(): void {
    if (this.loraSites.size) return;
    const c = this.cfg, qd = c.heads * c.headDim, kvd = c.kvHeads * c.headDim;
    if (this.hy) {
      const H = c.hybrid!.deltaHeads, Hk = c.hybrid!.keyHeads ?? H, CH = (2 * Hk + H) * 128, HD = H * 128;
      for (const [li, L] of this.hl.entries()) {
        if (L.kind === 'delta') {
          this.loraSites.set(L.proj[0], { layer: li, kind: 'proj', mods: [{ mod: 'in_proj_qkv', off: 0, rows: CH }, { mod: 'in_proj_z', off: CH, rows: HD }] });
          this.loraSites.set(L.o[0], { layer: li, kind: 'o', mods: [{ mod: 'out_proj', off: 0, rows: c.hidden }] });
        } else {
          const q = c.hybrid!.attnOutputGate ? 2 * qd : qd;
          this.loraSites.set(L.qkv[0], { layer: li, kind: 'qkv', mods: [{ mod: 'q_proj', off: 0, rows: q }, { mod: 'k_proj', off: q, rows: kvd }, { mod: 'v_proj', off: q + kvd, rows: kvd }] });
          this.loraSites.set(L.o[0], { layer: li, kind: 'o', mods: [{ mod: 'o_proj', off: 0, rows: c.hidden }] });
        }
        this.loraSites.set(L.gateUp[0], { layer: li, kind: 'gateUp', mods: [{ mod: 'gate_proj', off: 0, rows: c.intermediate }, { mod: 'up_proj', off: 0, rows: c.intermediate }] });
        this.loraSites.set(L.down[0], { layer: li, kind: 'down', mods: [{ mod: 'down_proj', off: 0, rows: c.hidden }] });
      }
    } else {
      for (const [li, L] of this.layers.entries()) {
        this.loraSites.set(L.qkv[0], { layer: li, kind: 'qkv', mods: [{ mod: 'q_proj', off: 0, rows: qd }, { mod: 'k_proj', off: qd, rows: kvd }, { mod: 'v_proj', off: qd + kvd, rows: kvd }] });
        this.loraSites.set(L.o[0], { layer: li, kind: 'o', mods: [{ mod: 'o_proj', off: 0, rows: c.hidden }] });
        this.loraSites.set(L.gateUp[0], { layer: li, kind: 'gateUp', mods: [{ mod: 'gate_proj', off: 0, rows: c.intermediate }, { mod: 'up_proj', off: 0, rows: c.intermediate }] });
        this.loraSites.set(L.down[0], { layer: li, kind: 'down', mods: [{ mod: 'down_proj', off: 0, rows: c.hidden }] });
      }
    }
  }

  /** y[t, off + o] += scale * B (A x[t]) for every module of `site` the active adapter has, in two dispatches for the whole site (stacked A pass, then the B pass over the module table).
   *  `x` is the matmul's own (unrotated) input, `dst` the matmul's output rows of `dstStride`; `dst2` is the second destination of the split gate / up site. */
  private loraAdd(pass: GPUComputePassEncoder | null, ad: LoraGpu, site: LoraSite, x: GPUBufferBinding, dst: GPUBufferBinding, dstStride: number, K: number, T: number, dst2?: GPUBufferBinding) {
    const gs = ad.sites.get(`${site.layer}.${site.kind}`);
    if (!gs) return;
    if (gs.nd === 2 && !dst2) throw Error('decoder: the gate / up LoRA needs both destinations');
    const f16 = this.hasF16, h = this.loraScratch!.h, tm = this.forkTiles?.tm ?? loraTm(T);
    this.loraDown(pass, gs, site, ad.id, x, K, T);
    this.dispatch(pass, this.pipe(loraName('up', f16, tm, gs.nd), () => loraUpWgsl({ f16, tm, nd: gs.nd })),
      gs.nd === 2 ? [gs.B, h, dst, dst2!, gs.tab, this.uniform(loraUpParams(T, dstStride, gs.nm, gs.R))] : [gs.B, h, dst, gs.tab, this.uniform(loraUpParams(T, dstStride, gs.nm, gs.R))], loraUpGrid(gs.totalRows, T, tm));
  }

  /** The A pass of one site: h[t, 0..R) = A x[t] for every module of the site (stacked A), into the LoRA scratch. */
  private loraDown(pass: GPUComputePassEncoder | null, gs: LoraGpuSite, site: LoraSite, id: string, x: GPUBufferBinding, K: number, T: number) {
    if (gs.K !== K) throw Error(`decoder: LoRA ${id} layer ${site.layer} ${site.kind} reads ${gs.K} inputs, the matmul has ${K}`);
    const f16 = this.hasF16, tm = this.forkTiles?.tm ?? loraTm(T), rj = loraRj(T);
    this.dispatch(pass, this.pipe(loraName('down', f16, tm), () => loraDownWgsl({ f16, tm, rj })), [gs.A, x, this.loraScratch!.h, this.uniform(loraDownParams(K, gs.R, T, K))], loraDownGrid(gs.R, T, tm, rj));
  }

  /** The LoRA SwiGLU: when an active adapter targets gate_proj or up_proj of this layer, the delta has to land BEFORE silu(gate) * up, which the fused swiglu GEMV cannot do. gate and up each run as a
   *  store matmul into f32 scratch, take their deltas, then one silu-mul kernel writes the same f16 (or f32) activation the fused kernel would have. Layers the adapter leaves alone keep the fused kernel. */
  private gateUpSplit(pass: GPUComputePassEncoder | null, ad: LoraGpu, site: LoraSite, w: [GPUBuffer, GPUBuffer], x: GPUBufferBinding, dst: GPUBufferBinding, I: number, K: number, T: number, out16: boolean, gemm: boolean) {
    const gg = this.ggml.get(w[0]), sc = this.loraScratch;
    if (!gg || gg.kind !== 'gu2' || !sc || !sc.g || !sc.u) throw Error('decoder: a LoRA on gate_proj or up_proj needs a GGUF trunk (the split SwiGLU reads the gate and up matrices separately)');
    for (const [part, buf] of [['gate', sc.g], ['up', sc.u]] as const) {
      if (gemm) this.gemmGgml(pass, gg, 'store', x.buffer, buf, I, K, T, false, part);
      else this.gemvGgml(pass, gg, 'store', x, { buffer: buf }, I, K, T, false, part);
    }
    this.loraAdd(pass, ad, site, x, { buffer: sc.g }, I, K, T, { buffer: sc.u });
    const o16 = out16 && this.hasF16;
    this.dispatch(pass, this.pipe(loraName('silumul', o16), () => loraSiluMulWgsl(o16)), [sc.g, sc.u, dst, this.uniform(new Uint32Array([T * I, 0, 0, 0]).buffer)], [Math.ceil((T * I) / 256), 1, 1]);
  }

  /**
   * Upload an unmerged LoRA adapter next to the frozen trunk. `source` is parsed PEFT data, in-memory adapter_config.json + adapter_model.safetensors, or URLs of both; weights go to the GPU as f16
   * (f32 on portable-wg-f32). The trunk is not touched and nothing is recompiled; the adapter becomes active only through setActiveLora(id).
   * Targets: q/k/v/o/gate/up/down_proj on dense and attention layers; in_proj_qkv, in_proj_z, out_proj on Gated DeltaNet layers. A gate_proj / up_proj target needs a GGUF trunk.
   */
  async loadLoraAdapter(id: string, source: LoraSource): Promise<{ id: string; r: number; modules: number; params: number; gpuBytes: number; scaleExample: number }> {
    if (this.disposed) throw Error('decoder: engine is disposed');
    if (typeof id !== 'string' || id === '') throw Error('decoder: a LoRA adapter id is a non-empty string');
    if (this.loras.has(id)) throw Error(`decoder: LoRA adapter '${id}' is already loaded; unloadLoraAdapter('${id}') first`);
    if (this.generating) throw Error('decoder: loadLoraAdapter() cannot run while generate() is active');
    const data: LoraAdapterData = await resolveLoraSource(source, this.cfg);
    const c = this.cfg;
    if (data.modules.size === 0) throw Error('decoder: the LoRA adapter has no modules');
    let gateUpLayers = new Set<number>();
    for (const [key, p] of data.modules) {
      const li = Number(key.slice(0, key.indexOf('.'))), mod = key.slice(key.indexOf('.') + 1);
      const d = loraModuleDims(c, li, mod);
      if (!d) throw Error(`decoder: LoRA module ${key} does not exist in this model`);
      if (p.inDim !== d.inDim || p.outDim !== d.outDim) throw Error(`decoder: LoRA ${key} is ${p.inDim} -> ${p.outDim}, the model's ${mod} is ${d.inDim} -> ${d.outDim}`);
      if (p.inDim % 2) throw Error(`decoder: LoRA ${key} has an odd input width ${p.inDim}`);
      if (mod === 'gate_proj' || mod === 'up_proj') {
        if (!this.ggml.size) throw Error(`decoder: LoRA ${key} targets the MLP gate / up projection, which needs a GGUF trunk (the g32 fused SwiGLU GEMV cannot take a pre-activation delta)`);
        gateUpLayers.add(li);
      }
    }
    this.buildLoraSites();
    const f16 = this.hasF16, st = loraStats(data, f16), usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const sites = new Map<string, LoraGpuSite>();
    const owned: GPUBuffer[] = [];
    const up = (label: string, bytes: Uint8Array, use = usage): GPUBuffer => {
      const size = Math.max(16, Math.ceil(bytes.length / 4) * 4);
      const b = this.buf('weight', { label, size, usage: use });
      owned.push(b);
      const padded = new Uint8Array(size); padded.set(bytes);
      this.device.queue.writeBuffer(b, 0, padded);
      return b;
    };
    // Per site (one matmul input): PEFT value head order (grouped) -> engine order (tiled) on unequal head DeltaNets, the modules fused into one stacked A, one packed transposed B and a module table.
    let rMaxSite = 0;
    for (const site of new Set(this.loraSites.values())) {
      const pairs: { p: LoraPair; dstOff: number; sel: number }[] = [];
      for (const m of site.mods) {
        const p0 = data.modules.get(loraKey(site.layer, m.mod));
        if (p0) pairs.push({ p: loraToEngineOrder(c, site.layer, m.mod, p0), dstOff: m.off, sel: m.mod === 'up_proj' ? 1 : 0 });
      }
      if (!pairs.length) continue;
      const pk = buildLoraSitePack(pairs), key = `${site.layer}.${site.kind}`;
      sites.set(key, { A: up(`lora.${id}.${key}.A`, packLoraWeights(pk.A, f16)), B: up(`lora.${id}.${key}.B`, packLoraWeights(pk.Bt, f16)), tab: up(`lora.${id}.${key}.tab`, new Uint8Array(pk.table.buffer)),
        ltab: up(`lora.${id}.${key}.ltab`, new Uint8Array(ggmlLoraTable(pk.R, pk.nm, pk.table)), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), K: pk.K, R: pk.R, totalRows: pk.totalRows, nm: pk.nm, nd: site.kind === 'gateUp' ? 2 : 1 });
      if (pk.R > rMaxSite) rMaxSite = pk.R;
    }
    let placed = 0; for (const g of sites.values()) placed += g.nm;
    if (placed !== data.modules.size) { for (const b of owned) b.destroy(); throw Error(`decoder: ${data.modules.size - placed} LoRA modules match no weight matrix of this model`); }
    // Shared scratch: h [maxCols, r] (grown when a wider adapter arrives) and, for gate / up adapters, the f32 gate and up rows.
    const needH = Math.max(16, this.maxCols * rMaxSite * 4), needGU = gateUpLayers.size ? this.maxCols * c.intermediate * 4 : 0;
    const sc = this.loraScratch;
    if (!sc || sc.h.size < needH || (needGU && !sc.g)) {
      const grow = !sc || sc.h.size < needH;
      const sto = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
      const h = grow ? this.buf('activation', { label: 'lora-h', size: needH, usage: sto }) : sc!.h;
      const g = sc?.g ?? (needGU ? this.buf('activation', { label: 'lora-gate', size: needGU, usage: sto }) : null);
      const u = sc?.u ?? (needGU ? this.buf('activation', { label: 'lora-up', size: needGU, usage: sto }) : null);
      if (grow && sc) { this.vram.sub('activation', sc.h.size); sc.h.destroy(); this.invalidateLoraRecordings(); }
      this.loraScratch = { h, g, u };
    }
    let bytes = 0; for (const b of owned) bytes += b.size;
    this.loras.set(id, { id, sites, nMods: data.modules.size, bytes, params: st.params, gateUpLayers, r: data.r });
    const first = data.modules.values().next().value!;
    return { id, r: data.r, modules: data.modules.size, params: st.params, gpuBytes: bytes, scaleExample: first.scale };
  }

  /** Recorded decode passes bake bind groups that point at the scratch buffers; drop every parked recording (only needed when a scratch buffer is replaced). */
  private invalidateLoraRecordings(): void {
    this.passes = new Map(); this.rollOps = new Map(); this.passColDyn = new Map(); this.loraParked.clear(); this.dropBatchRecordings();
    this.releaseGres(); this.mtpChain = null;
  }

  /**
   * Make adapter `id` the active one (null: the plain trunk, bit-exact with an engine that never loaded an adapter). A pointer swap plus the live-state reset: the first decode step per
   * (adapter, pass shape) records its dispatches once, then they are parked and restored by later swaps. The live KV / recurrent state belongs to the previous adapter, so it is dropped here
   * (a hybrid's DeltaNet state is zeroed lazily by the next generate / reset), and prefix snapshots carry their adapter id, so they never cross adapters.
   */
  setActiveLora(id: string | null): void {
    if (this.disposed) throw Error('decoder: engine is disposed');
    if (id !== null && !this.loras.has(id)) throw Error(`decoder: LoRA adapter '${id}' is not loaded`);
    if (id === this.activeLora) return;
    if (this.generating) throw Error('decoder: setActiveLora() cannot run while generate() is active');
    this.swapLora(id);
  }
  /** The adapter swap itself (setActiveLora without its checks): generateMany switches adapters between the prefix forks of its streams. */
  private swapLora(id: string | null): void {
    if (id === this.activeLora) return;
    this.loraParked.set(this.activeLora ?? '', { passes: this.passes, rollOps: this.rollOps, passColDyn: this.passColDyn });
    const next = this.loraParked.get(id ?? '');
    this.loraParked.delete(id ?? '');
    this.passes = next?.passes ?? new Map(); this.rollOps = next?.rollOps ?? new Map(); this.passColDyn = next?.passColDyn ?? new Map();
    this.activeLora = id;
    this.releaseGres(); this.mtpChain = null; this.mtpTrack.invalidate();
    this.pos = 0; this.cached.length = 0; this.ropeOff = 0;
    this.discardPendingDelta();
  }
  getActiveLora(): string | null { return this.activeLora; }
  listLoraAdapters(): string[] { return [...this.loras.keys()]; }
  /** Adapter ids with their rank, module count, parameters and GPU bytes. */
  loraAdapterInfo(): { id: string; r: number; modules: number; params: number; gpuBytes: number }[] {
    return [...this.loras.values()].map((l) => ({ id: l.id, r: l.r, modules: l.nMods, params: l.params, gpuBytes: l.bytes }));
  }
  unloadLoraAdapter(id: string): boolean {
    const l = this.loras.get(id);
    if (!l) return false;
    if (this.generating) throw Error('decoder: unloadLoraAdapter() cannot run while generate() is active');
    if (this.activeLora === id) this.setActiveLora(null);
    this.loraParked.delete(id);
    this.dropBatchRecordings(); // recorded batched steps bind this adapter's buffers
    for (const g of l.sites.values()) { this.vram.sub('weight', g.A.size + g.B.size + g.tab.size + g.ltab.size); g.A.destroy(); g.B.destroy(); g.tab.destroy(); g.ltab.destroy(); }
    this.loras.delete(id);
    // Prefix snapshots taken under this adapter can never match again: free them.
    this.prefixCache?.invalidateByScope(id);
    this.reconcileDeltaSnaps();
    return true;
  }

  private async submitAndReadId(enc: GPUCommandEncoder, workTokens = 1): Promise<number> {
    enc.copyBufferToBuffer(this.bufs.ids, 0, this.nextIdsRead, 0, 4);
    this.device.queue.submit([enc.finish()]);
    this.releaseStaging(enc);
    this.uniUsed = 0;
    await this.mapReadGuarded(this.nextIdsRead, 'prefill', undefined, undefined, workTokens);
    const id = new Uint32Array(this.nextIdsRead.getMappedRange().slice(0))[0];
    this.nextIdsRead.unmap();
    if (id === ARGMAX_NAN_SENTINEL) {
      throw nanOutputError('prefill', `argmax detected NaN logits (sentinel 0x${id.toString(16)})`);
    }
    return id;
  }

  // -------------------------------------------------------------------------------- public API
  reset() {
    this.pos = 0; this.cached.length = 0; this.ropeOff = 0;
    this.discardPendingDelta();
    this.mtpTrack.invalidate();
    if (this.hy) this.resetDeltaState();
  }
  /** Keep `cached` the same length as the write position: new positions are unknown (-1) until a caller names them. */
  private markPos(): void {
    const c = this.cached;
    if (c.length > this.pos) c.length = this.pos;
    while (c.length < this.pos) c.push(-1);
  }
  /** The token ids whose K/V is live at positions 0..n-1, up to the first position whose id is not known. */
  private liveTokens(): number[] {
    const n = Math.min(this.pos, this.cached.length);
    let k = 0;
    while (k < n && this.cached[k] >= 0) k++;
    return this.cached.slice(0, k);
  }
  /** KV positions written so far (the prompt and the tokens fed back since the last reset). */
  get position(): number { return this.pos; }
  /** Move the write position back to `position` (0 <= position <= current). Later K/V rows are
   * overwritten before they are read, as the drafting verify already relies on. */
  rewind(position: number): void {
    if (!Number.isInteger(position) || position < 0 || position > this.pos) throw Error(`rewind: ${position} outside 0..${this.pos}`);
    if (this.hy && position !== this.pos) throw Error('rewind: a Gated DeltaNet state cannot be cut back; reset() and prefill again, or restore a prefix snapshot taken at that position');
    this.pos = position;
    this.markPos();
  }
  encodePrompt(messages: ChatMessage[]): number[] { return this.tok.encodeChat(messages); }

  /** Prefill the ids from the current position and return the greedy next id. */
  async prefill(ids: number[], snap: { at: number; buf: GPUBuffer } | null = null): Promise<number> {
    if (this.pos + ids.length >= this.maxContext) throw Error(`context ${this.pos + ids.length} exceeds ${this.maxContext}`);
    if (this.hy && this.deltaPos !== this.pos) throw Error(`decoder: the DeltaNet state holds ${this.deltaPos} tokens but the write position is ${this.pos}; reset() first`);
    this.markPos();
    const start = this.pos;
    let enc = this.device.createCommandEncoder();
    this.uniUsed = 0;
    enc = this.encodePrefill(enc, ids, snap);
    this.markPos();
    for (let i = 0; i < ids.length; i++) this.cached[start + i] = ids[i];
    return this.submitAndReadId(enc, ids.length);
  }

  /**
   * Prefill a whole prompt when the KV cache already holds the first `position` ids of it (the caller's
   * promise, as with the step backend's own reuse). With the prefix cache on, a saved prefix longer than
   * `position` is copied in GPU to GPU first and only the rest is prefilled; afterwards the whole prompt
   * is snapshotted unless `savePrefix` is false. Resolves to the greedy next id, like `prefill`.
   * Submits its GPU work before returning, so it may stand in for `prefill` in a step loop.
   */
  prefillPrompt(prompt: readonly number[], o: DecoderPrefixRequest = {}): Promise<number> {
    if (this.generating) throw Error('decoder: prefillPrompt() cannot run while generate() is active');
    if (prompt.length === 0) throw Error('decoder: prefillPrompt() needs at least one token');
    if (prompt.length >= this.maxContext) throw Error(`context ${prompt.length} exceeds ${this.maxContext}`);
    if (this.hy) return this.prefillPromptHybrid(prompt, o);
    this.markPos();
    const live = Math.min(this.pos, prompt.length - 1);
    this.pos = live;
    this.markPos();
    for (let i = 0; i < live; i++) this.cached[i] = prompt[i] ?? -1;
    const pc = this.prefixCache;
    if (pc && prompt.length > 1 && live < prompt.length - 1) {
      const peek = pc.matchPrefix(prompt, { peek: true, leaveTokens: 1, scope: this.activeLora ?? undefined });
      if (peek && peek.reuseTokens > live) {
        const hit = pc.matchPrefix(prompt, { leaveTokens: 1, scope: this.activeLora ?? undefined });
        if (hit && hit.reuseTokens > live) {
          const restored = pc.restorePrefix(hit.slotId, undefined, hit.reuseTokens);
          this.pos = restored.restored;
          this.cached = restored.tokens;
        }
      }
    }
    this.lastReusedTokens = this.pos;
    const p = this.prefill(prompt.slice(this.pos) as number[]);
    this.savePromptPrefix(prompt, o);
    return p;
  }

  private prefillPromptHybrid(prompt: readonly number[], o: DecoderPrefixRequest, meta?: { explicit?: boolean; warmed?: boolean }): Promise<number> {
    this.markPos();
    if (this.ropeOff !== 0) { this.reset(); }
    // The caller promises the cache holds the first `position` ids; a recurrent state can only honour that when it sits exactly there.
    let live = Math.min(this.pos, prompt.length - 1);
    if (live > 0 && this.deltaPos !== live) live = 0;
    this.pos = live;
    this.markPos();
    for (let i = 0; i < live; i++) this.cached[i] = prompt[i] ?? -1;
    if (live === 0) this.resetDeltaState();
    this.restoreBestSnapshot(prompt, live);
    this.lastReusedTokens = this.pos;
    const snap = this.planDeltaSnap(prompt, o, meta);
    const p = this.prefill(prompt.slice(this.pos) as number[], snap);
    this.savePromptPrefix(prompt, o, meta);
    return p;
  }

  /** Snapshot `ids` (valid at KV positions 0..n-1 and submitted) into the prefix cache, with an out-of-memory
   * error scope: a slot whose allocation failed asynchronously is dropped. Null when there is no cache. */
  private saveTokens(ids: readonly number[], options: PrefixSaveOptions): PrefixSaveResult | null {
    const pc = this.prefixCache;
    if (!pc || ids.length === 0) return null;
    const d = this.device;
    const scoped = typeof d.pushErrorScope === 'function';
    if (scoped) d.pushErrorScope('out-of-memory');
    let result: PrefixSaveResult;
    try { result = pc.savePrefix(ids, undefined, this.activeLora === null ? options : { ...options, scope: this.activeLora }); } catch (e) { if (scoped) d.popErrorScope().catch(() => {}); throw e; }
    if (scoped) {
      d.popErrorScope().then((oom) => {
        if (oom && result.saved && this.prefixCache === pc) { try { pc.invalidate(result.slotId); } catch { /* disposed meanwhile */ } }
      }, () => {});
    }
    return result;
  }

  private savePromptPrefix(ids: readonly number[], o: DecoderPrefixRequest, meta?: { explicit?: boolean; warmed?: boolean }): PrefixSaveResult | null {
    if (o.savePrefix === false) return null;
    const saveOpts = this.promptSaveOptions(o, meta);
    if (this.hy) {
      // Only the position the prefill passed through (planDeltaSnap) has a recurrent state to go with it.
      const p = this.pendingDelta;
      if (!p) return null;
      const res = this.saveTokens(p.at === ids.length ? ids : ids.slice(0, p.at), saveOpts);
      this.finishDeltaSnap(res);
      return res;
    }
    // savePrefixTokens: only the leading N ids go into the snapshot (the live rows 0..N-1 are all written, as the
    // prompt's prefill has been submitted), so a shared system prompt is stored once, not with every tail.
    const n = o.savePrefixTokens !== undefined ? Math.min(ids.length, Math.max(0, Math.floor(o.savePrefixTokens))) : ids.length;
    if (!(n > 0)) return null; // 0 (or NaN) saves nothing, as Gemma4Mobile's savePrefixTokens does
    return this.saveTokens(n === ids.length ? ids : ids.slice(0, n), saveOpts);
  }

  /** Before generateIds' prefill: the longest of the live cache's and the prefix cache's reuse of `ids`
   * (always leaving one id to prefill). Sets the write position and token list; returns the reused count. */
  private reusePrompt(ids: readonly number[]): number {
    const pc = this.prefixCache!;
    this.ropeOff = 0; // every reuse below lands on rows that are positions (a pruned tail is never reused)
    const live = this.liveTokens();
    if (this.hy) {
      // The live state is reusable only if it sits exactly at the end of the live tokens that match the prompt.
      let liveReuse = 0;
      const lim = Math.min(live.length, ids.length - 1);
      while (liveReuse < lim && live[liveReuse] === ids[liveReuse]) liveReuse++;
      if (liveReuse !== this.deltaPos) liveReuse = 0;
      const restored = this.restoreBestSnapshot(ids, liveReuse);
      if (restored > 0) return restored;
      this.pos = liveReuse; this.cached = live.slice(0, liveReuse);
      if (liveReuse === 0) this.resetDeltaState();
      return liveReuse;
    }
    let liveReuse = 0;
    const lim = Math.min(live.length, ids.length - 1);
    while (liveReuse < lim && live[liveReuse] === ids[liveReuse]) liveReuse++;
    if (ids.length > 1) {
      const peek = pc.matchPrefix(ids, { peek: true, leaveTokens: 1, scope: this.activeLora ?? undefined });
      if (peek && peek.reuseTokens > liveReuse) {
        const hit = pc.matchPrefix(ids, { leaveTokens: 1, scope: this.activeLora ?? undefined });
        if (hit && hit.reuseTokens > liveReuse) {
          const restored = pc.restorePrefix(hit.slotId, undefined, hit.reuseTokens);
          this.pos = restored.restored;
          this.cached = restored.tokens;
          return restored.restored;
        }
      }
    }
    this.pos = liveReuse;
    this.cached = live.slice(0, liveReuse);
    return liveReuse;
  }

  /** Encode one recorded pass of C columns (tokens in ids[0..C)) at the current position. C = 1 is the
   * decode step (argmax of its column into ids[0]); C > 1 a verify pass (argmax of every column). */
  private encodePass(enc: GPUCommandEncoder, C = 1) {
    // A hybrid pass of C > 1 columns is the Wave 10C rewindable verify: the caller (verifyDraftTokens) owns the snapshot and the rollback.
    if (this.hy && C !== 1 && (!this.vfy || this.maskEos)) throw Error('decoder: a Gated DeltaNet verify pass runs through verifyDraftTokens()');
    const key = this.hy ? C + 1000 * this.convPar + (this.maskEos ? 10000 : 0) : C;
    let rp = this.passes.get(key);
    if (!rp) {
      this.rec = []; this.colDyn = [];
      if (this.hy) this.encodeHybrid(null, C, 0, true, C > 1 ? { cols: true, verify: true } : {}); else this.encodeGemvColumns(null, C, 0, true, C > 1);
      rp = { ops: this.rec, dyn: this.decodeDyn! }; this.rec = null;
      this.passes.set(key, rp);
      if (this.colDyn.length) this.passColDyn.set(key, this.colDyn);
      this.colDyn = [];
    }
    const d = rp.dyn;
    new Uint32Array(d.pro)[2] = this.pos; new Uint32Array(d.att)[2] = this.pos;
    if (this.hy) new Uint32Array(d.pro)[6] = this.ropeOff;
    this.device.queue.writeBuffer(d.proU, 0, d.pro); this.device.queue.writeBuffer(d.attU, 0, d.att);
    d.grid[0] = Math.ceil((this.pos + C) / this.attnChunk);
    for (const cd of this.passColDyn.get(key) ?? []) {
      const p1 = this.pos + cd.t;
      new Uint32Array(cd.a)[2] = p1; this.device.queue.writeBuffer(cd.u, 0, cd.a);
      cd.grid[0] = Math.ceil((p1 + 1) / this.attnChunk);
    }
    const pass = enc.beginComputePass();
    for (const o of rp.ops) { pass.setPipeline(o.p); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid); }
    pass.end();
    this.pos += C;
    this.markPos();
    if (this.hy) { this.convPar ^= 1; this.deltaPos = this.pos; this.deltaZero = false; }
  }
  private encodeStep(enc: GPUCommandEncoder) { this.encodePass(enc, 1); }

  /** Run one pass over `tokens` (C = tokens.length) synchronously; returns the C argmax ids. */
  private async runPass(tokens: number[]): Promise<Uint32Array> {
    this.device.queue.writeBuffer(this.bufs.ids, 0, new Uint32Array(tokens));
    const enc = this.device.createCommandEncoder();
    this.encodePass(enc, tokens.length);
    const rb = this.device.createBuffer({ size: 4 * GGML_GEMV_MAX_C, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.copyBufferToBuffer(this.bufs.ids, 0, rb, 0, Math.min(4 * GGML_GEMV_MAX_C, this.bufs.ids.size));
    this.device.queue.submit([enc.finish()]);
    await this.mapReadGuarded(rb, 'multi-column pass', undefined, undefined, tokens.length);
    const out = new Uint32Array(rb.getMappedRange().slice(0, tokens.length * 4)); rb.unmap(); rb.destroy();
    for (let i = 0; i < out.length; i++) {
      if (out[i] === ARGMAX_NAN_SENTINEL) throw nanOutputError('multi-column pass', `argmax detected NaN logits at column ${i} (sentinel 0x${out[i].toString(16)})`);
    }
    return out;
  }

  // ------------------------------------------------------------------------------------ Wave 10C: rewindable DeltaNet verify
  /** Allocate the verify side buffers of a hybrid model once (about 25 MB on Qwen3.5-2B): projSave, the state snapshot, the C-column logits. */
  private ensureVerifyBufs() {
    if (this.vfy || !this.hy) return;
    const c = this.cfg, H = c.hybrid!.deltaHeads, Hk = c.hybrid!.keyHeads ?? H, nd = c.hybrid!.layerTypes.filter((t) => t === 'delta').length;
    const align = Math.max(256, this.device.limits.minStorageBufferOffsetAlignment);
    const projStride = Math.ceil((this.verifyCols * deltaProjStride(H, Hk) * 4) / align) * align;
    const { state } = deltaLayerStateBytes(c);
    const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    this.vfy = {
      projSave: this.buf('activation', { label: 'verify-proj', size: nd * projStride, usage: SU }), projStride,
      sOut: this.buf('activation', { label: 'verify-state-out', size: nd * state, usage: SU }),
      logits: this.buf('activation', { label: 'verify-logits', size: this.verifyCols * c.vocab * 4, usage: SU }),
    };
  }

  /** Commit a fully accepted verify pass: copy every DeltaNet layer's state after the pass (sOut) into the live state. */
  private encodeStateCommit(enc: GPUCommandEncoder) {
    const { state } = deltaLayerStateBytes(this.cfg);
    let di = 0;
    for (const L of this.hl) {
      if (L.kind !== 'delta') continue;
      enc.copyBufferToBuffer(this.vfy!.sOut, di * state, L.S, 0, state);
      di++;
    }
  }

  /**
   * Advance every DeltaNet layer by the k kept columns of a verify pass: the live state is still the state before the pass (the verify recurrence
   * wrote sOut), so this replays the conv and the recurrence for the first k columns from the saved in-projection rows, in place. `par` is the
   * conv parity the verify pass ran with: its input ring was never written by the pass, so the replay reads it again and rewrites the other ring
   * (the parity after the pass stays correct). No matmul, no attention, no state copy. Same kernels, same per-token arithmetic as the pass
   * itself, so the state is bit-identical to k single decode steps.
   */
  private encodeDeltaReplay(enc: GPUCommandEncoder, k: number, par: number) {
    const c = this.cfg, H = c.hybrid!.deltaHeads, Hk = c.hybrid!.keyHeads ?? H, B = this.bufs, vf = this.vfy!, projRows = deltaProjStride(H, Hk);
    const key = k + 16 * par;
    let ops = this.rollOps.get(key);
    if (!ops) {
      this.rec = [];
      const prep = this.pipe('delta-prep', deltaPrepWgsl), rec = this.pipe('delta-rec', () => deltaRecWgsl(false, false, this.reduce));
      let di = 0;
      for (const L of this.hl) {
        if (L.kind !== 'delta') continue;
        const [cin, cout] = par === 0 ? [L.conv[0], L.conv[1]] : [L.conv[1], L.conv[0]];
        const pj: GPUBufferBinding = { buffer: vf.projSave, offset: di * vf.projStride, size: k * projRows * 4 };
        this.dispatch(null, prep, [pj, cin, L.convW, cout, B.cv, B.gb, L.gp, this.uniform(deltaPrepParams(k, H, Hk))], [H, k, 1]);
        this.dispatch(null, rec, [B.cv, B.gb, L.S, B.oraw, this.uniform(deltaRecParams(k, H))], [4, H, 1]);
        di++;
      }
      ops = this.rec; this.rec = null;
      this.rollOps.set(key, ops);
    }
    const pass = enc.beginComputePass({ label: 'delta-replay' });
    for (const o of ops) { pass.setPipeline(o.p); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid); }
    pass.end();
  }

  // ------------------------------------------------------------------------------------ Wave 11A: neural (EAGL1) drafter
  /**
   * Attach an EAGL1 drafter trained on this model (Wave 10D: Qwen3.5-2B, hidden 2048). Its draft_to_target table holds ids of the full tokenizer;
   * on a trimmed vocabulary they are mapped to the engine's ids here, and a hot token the trim dropped maps to `vocab` (one past the last row),
   * which the drafting loop treats as the end of the draft (the target can never pick it). Runs on this engine's GPUDevice. Returns the drafter's
   * weight bytes. Attaching again replaces the previous drafter. Nothing changes for a generate() that does not ask for drafter 'eagle' / 'hybrid'.
   */
  attachEagle(model: EagleModel, options: NeuralDrafterOptions = {}): number {
    if (model.config.hiddenSize !== this.cfg.hidden) throw Error(`decoder: the drafter is for hidden ${model.config.hiddenSize}, the model has ${this.cfg.hidden}`);
    const keep = this.tok.trimmed ? Uint32Array.from({ length: this.tok.vocabSize }, (_, i) => this.tok.originalId(i)) : null;
    const m = remapEagleVocab(model, this.cfg.vocab, keep);
    this.releaseGres();
    this.eagle?.dispose();
    this.eagle = createNeuralDrafter(this.device, m, options);
    if (!this.featBuf) this.featBuf = this.buf('activation', { label: 'eagle-features', size: PREFILL_GEMV_COLS * this.cfg.hidden * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    return this.eagle.vramBytes;
  }
  detachEagle(): void { this.releaseGres(); this.eagle?.dispose(); this.eagle = null; }
  get eagleDrafter(): GpuNeuralDrafter | null { return this.eagle; }

  // ------------------------------------------------------------------------------------ native MTP head drafter
  /**
   * Attach Qwen3.5's native MTP head (tools/export_mtp_head.py: a qwen3_5_mtp safetensors file, given as a URL or its bytes) as the drafter for
   * `drafter: 'mtp'`. Its hot head is the first `hotN` rows of the file's hot ranking, gathered on the GPU from the engine's own tied 4-bit table
   * (no extra download). The head runs through the engine's own GEMV and attention kernels as one more full-attention layer with its own f16 KV
   * cache. Hybrid models only. Attaching again replaces the previous head. Nothing changes for a generate() that does not ask for drafter 'mtp'.
   */
  async attachMtp(source: string | ArrayBuffer | Uint8Array, hotN = MTP_DEFAULT_HOT): Promise<{ fileBytes: number; weightBytes: number; vramBytes: number; hotN: number }> {
    if (!this.hy) throw Error('mtp: the native MTP head drafts for hybrid (Qwen3.5) models only');
    if (this.generating) throw Error('mtp: attachMtp() cannot run while generate() is active');
    if (this.ggml.size) throw Error('mtp: attachMtp() takes a g32 head file; a GGUF engine drafts with the MTP layer of its own file (loadGguf, ggufMtp)');
    const d = this.device, c = this.cfg, H = c.hidden, qd = c.heads * c.headDim;
    let bytes: Uint8Array;
    if (typeof source === 'string') {
      const fetchFn = this.opts.fetch ?? globalThis.fetch.bind(globalThis);
      const r = await fetchFn(source);
      if (!r.ok) throw Error(`mtp: HTTP ${r.status} for ${source}`);
      bytes = new Uint8Array(await r.arrayBuffer());
    } else bytes = source instanceof Uint8Array ? source : new Uint8Array(source);
    const model = decodeMtpModel(bytes, { hidden: H, intermediate: c.intermediate, qkvRows: a256QkvRows(c.heads, c.kvHeads), attnDim: qd, headDim: c.headDim, vocab: c.vocab });
    if (!Number.isInteger(hotN) || hotN < 1 || hotN > model.hotRows.length) throw Error(`mtp: hotN ${hotN} outside 1..${model.hotRows.length}`);
    if (H % 64 !== 0) throw Error(`mtp: hidden ${H} is not a multiple of 64`);
    this.detachMtp();
    const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const owned: MtpState['owned'] = [];
    let weightBytes = 0;
    const mk = (label: string, size: number, cat: DecoderVramCategory = 'weight', usage = SU) => {
      const s = Math.max(16, Math.ceil(size / 16) * 16);
      const b = this.buf(cat, { label, size: s, usage });
      owned.push({ b, cat, size: s });
      if (cat === 'weight') weightBytes += s;
      return b;
    };
    const up = (n: string) => { const b = model.tensor(n); const g = mk(n, b.byteLength); d.queue.writeBuffer(g, 0, b); return g; };
    const pair = (n: string): [GPUBuffer, GPUBuffer] => [up(n + '.qweight'), up(n + '.scales')];
    const qn = model.tensor('mtp.q_norm'), kn = model.tensor('mtp.k_norm');
    const qkNorm = mk('mtp.qk_norm', qn.byteLength + kn.byteLength);
    d.queue.writeBuffer(qkNorm, 0, qn); d.queue.writeBuffer(qkNorm, qn.byteLength, kn);
    const hotRows = mk('mtp.hot_rows', hotN * 4); d.queue.writeBuffer(hotRows, 0, model.hotRows.slice(0, hotN));
    const Wq = H / 8, Ws = H / 64; // u32 words per row: 4-bit codes, f16 scales (one per 32)
    const hotQ = mk('mtp.hot.qweight', hotN * Wq * 4), hotS = mk('mtp.hot.scales', hotN * Ws * 4);
    {
      const enc = d.createCommandEncoder({ label: 'mtp-hot-gather' }), pass = enc.beginComputePass({ label: 'mtp-hot-gather' });
      const g = this.pipe('mtp-gather', () => MTP_GATHER_WGSL);
      for (const [src, dst, W] of [[this.embed[0], hotQ, Wq], [this.embed[1], hotS, Ws]] as [GPUBuffer, GPUBuffer, number][]) {
        const groups = Math.min(65535, Math.ceil((W * hotN) / 256));
        this.dispatch(pass, g, [src, hotRows, dst, this.uniform(new Uint32Array([W, hotN, groups * 256, 0]).buffer)], [groups, 1, 1]);
      }
      pass.end(); d.queue.submit([enc.finish()]); this.uniUsed = 0;
    }
    this.mtp = {
      fc: pair('mtp.fc'), qkv: pair('mtp.qkv'), o: pair('mtp.o'), gateUp: pair('mtp.gate_up'), down: pair('mtp.down'),
      inNorm: up('mtp.input_norm'), postNorm: up('mtp.post_norm'), qkNorm, norm: up('mtp.norm'), ne: up('mtp.ne'), nh: up('mtp.nh'),
      hot: [hotQ, hotS], hotRows, hotN, ...this.mtpBuffers(mk, hotN),
      owned, weightBytes: 0, fileBytes: bytes.byteLength,
    };
    this.mtp.weightBytes = weightBytes;
    this.mtpDrafter = this.makeMtpDrafter();
    if (!this.featBuf) this.featBuf = this.buf('activation', { label: 'eagle-features', size: PREFILL_GEMV_COLS * c.hidden * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    await d.queue.onSubmittedWorkDone();
    return { fileBytes: bytes.byteLength, weightBytes, vramBytes: owned.reduce((a, o) => a + o.size, 0), hotN };
  }

  /** Free the MTP head, its KV cache and the MTP halves of every prefix snapshot. generate() with drafter 'mtp' then throws until attachMtp() again. */
  detachMtp(): void {
    if (this.gres && this.gres.drafter === this.mtpDrafter) this.releaseGres();
    this.discardPendingMtp();
    for (const s of this.mtpSnaps.values()) { s.kv.destroy(); s.h.destroy(); this.vram.sub('prefix', s.bytes); }
    this.mtpSnaps.clear();
    if (this.mtp) for (const o of this.mtp.owned) { o.b.destroy(); this.vram.sub(o.cat, o.size); }
    if (this.mtp?.gguf) for (const b of this.mtp.gguf.keys) { this.ggml.delete(b); this.vram.sub('weight', b.size); b.destroy(); }
    this.mtp = null; this.mtpDrafter = null; this.mtpChain = null; this.mtpFill = null;
    this.mtpTrack.invalidate();
  }

  /**
   * Drafts per round a request with drafter 'mtp' and no `draft` starts with, for a GGUF MTP layer (null otherwise: an attachMtp() head keeps needing an
   * explicit draft). From there the count follows live acceptance within the device profile's range (1 to 3 on Apple M1 and general GPUs, 1 to 2 on NVIDIA until live calibration); an explicit `draft` (1 to 4) stays fixed.
   */
  get mtpDefaultDraft(): number | null { return this.mtp?.gguf ? mtpDeviceProfile(this.adapterInfo.vendor, this.adapterInfo.device).defaultDraft : null; }

  /** The draft profile of this engine: the device, and whether the trunk's matrices are K-quants or IQ4_XS (a verify column costs less next to a plain step). */
  private mtpProfile() {
    const down = this.hl[0]?.down, g = down && this.ggml.get(down[0]);
    return mtpDeviceProfile(this.adapterInfo.vendor, this.adapterInfo.device, g?.kind === 'mat' && isKMcGpuType(g.m.type));
  }

  /** The attached MTP head: how many rows it scores and how they are picked ('hot': the ranking of an attachMtp() file), and its bytes (null when none is attached). */
  get mtpHead(): { hotN: number; rows: 'guided' | 'prefix' | 'full' | 'hot'; fileBytes: number; weightBytes: number; source: 'gguf' | 'file' } | null {
    const m = this.mtp;
    return m ? { hotN: m.hotN, rows: !m.gguf ? 'hot' : m.gguf.head === 'full' ? 'full' : m.guide ? 'guided' : 'prefix', fileBytes: m.fileBytes, weightBytes: m.weightBytes, source: m.gguf ? 'gguf' : 'file' } : null;
  }

  /** The GPU-resident face of the MTP head: what ensureGres / encodeGresRound call on a drafter (the Wave 14A loop, unchanged). */
  private makeMtpDrafter(): GpuNeuralDrafter {
    const m = this.mtp!;
    const self = this;
    const d = {
      ready: Promise.resolve(), vramBytes: 0,
      embedRowTable: (vocab: number) => new Uint32Array(vocab),
      // spec-begin copies featBuf[FEAT] (H_{pos-1}) into `hidden` at the start of every round: that is the boundary row the next request needs.
      gpuResidentIO: () => ({ hidden: m.boundH, tok: m.idx, out: m.draft }),
      setTargetFeature: () => {}, onOutcome: () => {}, dispose: () => {},
      propose: async () => { throw Error('mtp: the native MTP drafter runs GPU-resident only'); },
      encodeChain: (pass: GPUComputePassEncoder, K: number) => {
        const ch = self.mtpChain;
        if (!ch || ch.K !== K || ch.spec !== self.gres?.spec) throw Error('mtp: chain not built for this GPU-resident state');
        for (const o of ch.ops) { pass.setPipeline(o.p); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid); }
      },
    };
    return d as unknown as GpuNeuralDrafter;
  }

  /**
   * Record the GPU-resident MTP chain for K drafts against the GPU-resident state `g` (called from ensureGres). A one-thread kernel writes the
   * MTP uniform slots from SpecState (POS, FEAT = k - 1). The sync pass runs K + 1 columns over rows pos-k..pos-k+K: its first k columns are the
   * last verify's kept columns (their final-norm rows in featBuf and the argmax that followed each in ids), which writes their true MTP rows and
   * gives draft 1 from column k - 1; columns past k - 1 write rows that later passes overwrite before any read. Steps 2..K feed mtp.norm(y) and
   * their own draft back in at rows pos, pos + 1, and so on. Its attention grids join g.attnGrids (sized per batch by the host).
   */
  private buildMtpChain(g: GresState) {
    const m = this.mtp!, c = this.cfg, B = this.bufs, H = c.hidden, qd = c.heads * c.headDim, qkvRows = a256QkvRows(c.heads, c.kvHeads), K = g.K, CS = g.sync;
    const pickOnly = !!m.gguf;
    const nSlots = CS + 1 + 2 * (K - 1), W = 64;
    const dyn = this.buf('activation', { label: 'mtp-dyn-uniforms', size: nSlots * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    g.owned.push({ b: dyn, size: nSlots * 256 });
    const data = new ArrayBuffer(nSlots * 256), u = new Uint32Array(data), f = new Float32Array(data);
    const pro = (sl: number) => { u[sl * W] = c.heads; u[sl * W + 1] = c.kvHeads; u[sl * W + 3] = this.maxContext; f[sl * W + 4] = c.eps; u[sl * W + 5] = qkvRows; };
    const att = (sl: number) => { u[sl * W] = c.heads; u[sl * W + 1] = this.maxContext; u[sl * W + 3] = this.attnChunk; u[sl * W + 4] = this.maxChunks; f[sl * W + 5] = 1 / Math.sqrt(c.headDim); };
    pro(0); for (let t = 0; t < CS; t++) att(1 + t);
    for (let s = 1; s < K; s++) { pro(CS + 2 * s - 1); att(CS + 2 * s); }
    this.device.queue.writeBuffer(dyn, 0, data);
    const slot = (i: number): GPUBufferBinding => ({ buffer: dyn, offset: i * 256, size: 32 });
    const zLast = this.buf('activation', { label: 'mtp-zlast', size: H * 4, usage: GPUBufferUsage.STORAGE });
    g.owned.push({ b: zLast, size: H * 4 });
    const actB = this.hasF16 ? 2 : 4;
    const prol = this.pipe('a256-prologue', () => attn256PrologueWgsl(false, this.hasF16));
    const dec = this.pipe(`a256-decode-u${this.opts.attnUnroll ?? 4}`, () => attn256DecodeWgsl(this.opts.attnUnroll ?? 4, this.reduce, this.hasF16)), mrg = this.pipe('a256-merge', () => attn256MergeWgsl(this.hasF16));
    const layer = (C: number, tok: GPUBufferBinding, hid: GPUBufferBinding, proSlot: number, attSlot0: number, pick: boolean, draftSlot: number) => {
      this.encodeEmbed(null, tok.buffer, m.e, C);
      const fu = new ArrayBuffer(16); { const uu = new Uint32Array(fu), ff = new Float32Array(fu); uu[0] = H; uu[1] = C; ff[2] = c.eps; }
      this.dispatch(null, this.pipe('mtp-fuse', () => mtpFuseWgsl(this.hasF16)), [m.e, hid, m.ne, m.nh, m.fuse, this.uniform(fu)], [C, 2, 1]);
      this.gemv(null, 'qkv', 'store', m.fc, { buffer: m.fuse }, { buffer: m.z }, H, 2 * H, C);
      this.castNorm(null, { buffer: m.z }, H, C, m.inNorm);
      this.gemv(null, 'qkv', 'store', m.qkv, { buffer: B.x16 }, { buffer: B.proj }, qkvRows, H, C);
      this.dispatch(null, prol, [B.proj, B.q, B.gate, m.k, m.v, this.rope, m.qkNorm, slot(proSlot)], [c.heads + 2 * c.kvHeads, C, 1]);
      // Wave 2B (GGUF MTP layer): the sync pass runs attention, o and the MLP for the kept column alone (mtpPickColWgsl moves it to column 0,
      // mtpPosWgsl puts its row pos - 1 in slot attSlot0); the other columns only needed the K / V rows the prologue just stored.
      const one = pick && pickOnly, CA = one ? 1 : C, zz: GPUBufferBinding = { buffer: one ? zLast : m.z };
      if (one) this.dispatch(null, this.pipe(`mtp-pickcol-h${H}-q${qd}`, () => mtpPickColWgsl(H, qd, SPEC.FEAT)), [g.spec, m.z, zLast, B.q, B.gate], [Math.ceil(Math.max(H, qd) / 256), 1, 1]);
      for (let t = 0; t < CA; t++) {
        const grid: [number, number, number] = [this.maxChunks, c.kvHeads, 1];
        g.attnGrids.push(grid);
        this.dispatch(null, dec, [{ buffer: B.q, offset: t * qd * 4, size: qd * 4 }, m.k, m.v, B.part, slot(attSlot0 + t)], grid);
        this.dispatch(null, mrg, [B.part, { buffer: B.gate, offset: t * qd * 4, size: qd * 4 }, { buffer: B.a16, offset: t * qd * actB, size: qd * actB }, slot(attSlot0 + t)], [c.heads, 1, 1]);
      }
      this.gemv(null, 'o', 'add', m.o, { buffer: B.a16 }, zz, H, qd, CA);
      this.castNorm(null, zz, H, CA, m.postNorm);
      this.gemv(null, 'gateUp', 'swiglu', m.gateUp, { buffer: B.x16 }, { buffer: B.h16 }, c.intermediate, H, CA, true);
      this.gemv(null, 'down', 'add', m.down, { buffer: B.h16 }, zz, H, c.intermediate, CA);
      if (one) this.castNorm(null, { buffer: zLast }, H, 1, m.norm);
      else if (pick) {
        this.dispatch(null, this.pipe(`mtp-pick-h${H}`, () => mtpPickWgsl(H, SPEC.FEAT)), [g.spec, m.z, zLast], [Math.ceil(H / 256), 1, 1]);
        this.castNorm(null, { buffer: zLast }, H, 1, m.norm);
      } else this.castNorm(null, { buffer: m.z, offset: 0, size: H * 4 }, H, 1, m.norm);
      this.dispatch(null, this.featPipe(), [B.x16, m.hid, this.uniform(new Uint32Array([H / 2, 0, 0, 0]).buffer)], [Math.ceil(H / 2 / 64), 1, 1]);
      this.encodeMtpDraftHead(null);
      const parts = Math.ceil(m.hotN / (256 * ARGMAX_PER));
      const au = this.uniform(new Uint32Array([m.hotN, 1, m.hotN, parts]).buffer);
      this.dispatch(null, this.pipe('argmax-partial', () => ARGMAX_PARTIAL_WGSL), [m.logits, B.argPart, au], [parts, 1, 1]);
      this.dispatch(null, this.pipe('argmax-final', () => ARGMAX_FINAL_WGSL), [B.argPart, m.idx, au], [1, 1, 1]);
      this.dispatch(null, this.pipe('mtp-map', () => MTP_MAP_WGSL), [m.idx, m.hotRows, m.draft, m.tok, this.uniform(new Uint32Array([draftSlot, 0, 0, 0]).buffer)], [1, 1, 1]);
    };
    const saved = this.rec;
    this.rec = [];
    try {
      if (m.guide) this.encodeDraftRows(g);
      this.dispatch(null, this.pipe(`mtp-pos-k${K}${CS === K + 1 ? '' : `s${CS}`}${pickOnly ? '-p1' : ''}`, () => mtpPosWgsl(K, SPEC.POS, SPEC.FEAT, pickOnly, CS)), [g.spec, dyn], [1, 1, 1]);
      // Sync pass: tokens = the last verify's argmaxes (B.ids), hiddens = its final-norm rows (featBuf); only the first k = FEAT + 1 columns are real.
      layer(CS, { buffer: B.ids }, { buffer: this.featBuf! }, 0, 1, true, 0);
      const syncOps = this.rec.length;
      for (let s = 1; s < K; s++) layer(1, { buffer: m.tok }, { buffer: m.hid }, CS + 2 * s - 1, CS + 2 * s, false, s);
      this.mtpChain = g.chain = { spec: g.spec, K, ops: this.rec, syncOps };
    } finally { this.rec = saved; }
  }

  /**
   * After a GPU-resident MTP generate whose last round was live: run that round's successor's first part (spec-begin and the MTP sync pass) so
   * the MTP rows of the last kept tokens are written and the boundary buffer holds H_{pos-1}. A round after an end token already did both.
   */
  private mtpFinalSync(g: GresState) {
    this.useGres(g);
    const ch = this.mtpChain;
    if (!ch || ch.spec !== g.spec) throw Error('mtp: no chain for this GPU-resident state');
    const e = this.device.createCommandEncoder({ label: 'mtp-final-sync' }), pass = e.beginComputePass({ label: 'mtp-final-sync' });
    const run = (o: RecOp) => { pass.setPipeline(o.p); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid); };
    run(g.begin);
    for (let i = 0; i < ch.syncOps; i++) run(ch.ops[i]);
    pass.end();
    this.device.queue.submit([e.finish()]);
  }

  /**
   * The K / V half of one MTP layer pass over C (<= 8) columns at MTP rows p0..p0+C-1: column c reads the token in mtp.tok[c] (embedded from the
   * engine's table) and row c of `hid` (target final-norm rows, f32), and the prologue stores its K / V rows. Prompt and boundary rows need no more.
   */
  private encodeMtpLayer(pass: GPUComputePassEncoder, C: number, p0: number, hid: GPUBufferBinding) {
    const m = this.mtp!, c = this.cfg, B = this.bufs, H = c.hidden, qd = c.heads * c.headDim, qkvRows = a256QkvRows(c.heads, c.kvHeads);
    this.encodeEmbed(pass, m.tok, m.e, C);
    const fu = new ArrayBuffer(16); { const u = new Uint32Array(fu), f = new Float32Array(fu); u[0] = H; u[1] = C; f[2] = c.eps; }
    this.dispatch(pass, this.pipe('mtp-fuse', () => mtpFuseWgsl(this.hasF16)), [m.e, hid, m.ne, m.nh, m.fuse, this.uniform(fu)], [C, 2, 1]);
    this.gemv(pass, 'qkv', 'store', m.fc, { buffer: m.fuse }, { buffer: m.z }, H, 2 * H, C);
    this.castNorm(pass, { buffer: m.z }, H, C, m.inNorm);
    this.gemv(pass, 'qkv', 'store', m.qkv, { buffer: B.x16 }, { buffer: B.proj }, qkvRows, H, C);
    const proU = new ArrayBuffer(32); { const u = new Uint32Array(proU), f = new Float32Array(proU); u[0] = c.heads; u[1] = c.kvHeads; u[2] = p0; u[3] = this.maxContext; f[4] = c.eps; u[5] = qkvRows; u[6] = 0; u[7] = 0; }
    this.dispatch(pass, this.pipe('a256-prologue', () => attn256PrologueWgsl(false, this.hasF16)), [B.proj, B.q, B.gate, m.k, m.v, this.rope, m.qkNorm, this.uniform(proU)], [c.heads + 2 * c.kvHeads, C, 1]);
    // A row's K / V depend on its own input only (the prologue writes them); its attention, o and MLP only feed the head, so prompt rows stop here.
  }

  /**
   * The last layer's attention, o and MLP over all T columns of a prefill chunk whose last layer was pruned (only its K / V and q were computed):
   * the arithmetic of the unpruned GEMM chunk, run after the chunk so the trunk's own kernels and results are untouched. Column T - 1 of the final
   * chunk was already finished by the pruned path, so it ends up with garbage here; it is never read (its hidden row comes from the feature copy).
   */
  private encodeLastLayerTail(pass: GPUComputePassEncoder, T: number, pos0: number) {
    const c = this.cfg, B = this.bufs, L = this.hl[this.hl.length - 1] as AttnLayerW, qd = c.heads * c.headDim;
    const { BQ, BK } = this.attn256PrefillGeom();
    const attU = new ArrayBuffer(32); { const u = new Uint32Array(attU), f = new Float32Array(attU); u[0] = c.heads; u[1] = this.maxContext; u[2] = pos0; u[3] = T; f[5] = 1 / Math.sqrt(c.headDim); }
    this.dispatch(pass, this.pipe(`a256-prefill-bq${BQ}${BK !== 32 ? '-bk' + BK : ''}`, () => attn256PrefillWgsl(BQ, this.reduce, this.hasF16, BK)), [B.q, L.k, L.v, B.gate, B.a16, this.uniform(attU)], [Math.ceil(T / BQ), c.kvHeads, 1]);
    this.gemm(pass, 'add', L.o, B.a16, B.x, c.hidden, qd, T, undefined, true);
    this.gemm(pass, 'swiglu', L.gateUp, B.x, B.h16, c.intermediate, c.hidden, T, L.postNorm, false, true);
    this.gemm(pass, 'add', L.down, B.h16, B.x, c.hidden, c.intermediate, T, undefined, true);
  }

  /**
   * MTP rows of one prefill chunk at positions [pos0, pos0 + T) (encodePrefillHybrid calls this after every non-final chunk; the final chunk is
   * filled by encodeMtpPromptEnd after the feature copy). Finishes the pruned last layer over the chunk (encodeLastLayerTail), takes every column's
   * final-norm row, keeps the snapshot boundary row when the chunk ends at a pending snapshot, then runs the MTP layer over rows
   * [pos0, min(pos0 + T, P - 1)) in passes of 8 columns. Row t reads the prompt id at t + 1.
   */
  private encodeMtpChunk(enc: GPUCommandEncoder, pos0: number, T: number, final: boolean) {
    const m = this.mtp!, f = this.mtpFill!, B = this.bufs, H = this.cfg.hidden;
    const [from, to] = mtpChunkRows(pos0, T, f.ids.length);
    const snap = !final && this.pendingMtp && this.pendingMtp.at === pos0 + T ? this.pendingMtp : null;
    if (to <= from && !snap) return;
    const pass = enc.beginComputePass({ label: 'mtp-prompt-h' });
    if (mtpTailNeeded(T, this.opts.pruneLastLayer, this.hl[this.hl.length - 1].kind !== 'delta')) this.encodeLastLayerTail(pass, T, pos0);
    this.castNorm(pass, { buffer: B.x }, H, T, this.finalNorm);
    const words = (T * H) / 2;
    this.dispatch(pass, this.featPipe(), [B.x16, m.promptH, this.uniform(new Uint32Array([words, 0, 0, 0]).buffer)], [Math.ceil(words / 64), 1, 1]);
    pass.end();
    if (snap) enc.copyBufferToBuffer(m.promptH, (T - 1) * H * 4, snap.h, 0, H * 4);
    const N = to - from, actB = this.hasF16 ? 2 : 4;
    const fcGg = this.ggml.get(m.fc[0]);
    const fcRotNeed = fcGg?.kind === 'mat' && fcGg.m.rot ? N * 2 * H * actB : 0;
    const canGemm = N > PREFILL_GEMV_COLS
      && B.proj.size >= N * 2 * H * actB
      && B.ids.size >= N * 4
      && (!fcRotNeed || (B.xrot?.size ?? 0) >= fcRotNeed)
      && ((!this.w8.has(m.fc[0]) && !this.w8.has(m.qkv[0])) || this.gemmBase.blk);
    if (canGemm) {
      // Single-pass GEMM for prompt MTP K/V rows (reuses idle trunk scratch after the chunk finishes):
      // avoids re-reading m.fc and m.qkv in 8-column GEMV loops across the prompt.
      const c = this.cfg, qkvRows = a256QkvRows(c.heads, c.kvHeads);
      enc.copyBufferToBuffer(m.promptTok, (from + 1) * 4, B.ids, 0, N * 4);
      const pp = enc.beginComputePass({ label: 'mtp-prompt-kv-gemm' });
      this.encodeEmbed(pp, B.ids, B.x, N);
      const fu = new ArrayBuffer(16); { const u = new Uint32Array(fu), f = new Float32Array(fu); u[0] = H; u[1] = N; f[2] = c.eps; }
      this.dispatch(pp, this.pipe('mtp-fuse', () => mtpFuseWgsl(this.hasF16)),
        [B.x, { buffer: m.promptH, offset: (from - pos0) * H * 4, size: N * H * 4 }, m.ne, m.nh, B.proj, this.uniform(fu)], [N, 2, 1]);
      this.gemm(pp, 'store', m.fc, B.proj, B.x, H, 2 * H, N, undefined, true);
      this.gemm(pp, 'store', m.qkv, B.x, B.proj, qkvRows, H, N, m.inNorm);
      const proU = new ArrayBuffer(32); { const u = new Uint32Array(proU), f = new Float32Array(proU); u[0] = c.heads; u[1] = c.kvHeads; u[2] = from; u[3] = this.maxContext; f[4] = c.eps; u[5] = qkvRows; u[6] = 0; u[7] = 0; }
      this.dispatch(pp, this.pipe('a256-prologue', () => attn256PrologueWgsl(false, this.hasF16)),
        [B.proj, B.q, B.gate, m.k, m.v, this.rope, m.qkNorm, this.uniform(proU)], [c.heads + 2 * c.kvHeads, N, 1]);
      pp.end();
      return;
    }
    for (const { p0, C } of mtpRowPasses(from, to, PREFILL_GEMV_COLS)) {
      enc.copyBufferToBuffer(m.promptTok, (p0 + 1) * 4, m.tok, 0, C * 4);
      const pp = enc.beginComputePass({ label: 'mtp-prompt-kv' });
      this.encodeMtpLayer(pp, C, p0, { buffer: m.promptH, offset: (p0 - pos0) * H * 4, size: C * H * 4 });
      pp.end();
    }
  }

  /** After the prefill's feature copy (featBuf row 0 = H_{P-1}): the final chunk's MTP rows, the boundary row, and a pending snapshot's MTP half. */
  private encodeMtpPromptEnd(enc: GPUCommandEncoder) {
    const f = this.mtpFill!, m = this.mtp!, H = this.cfg.hidden, P = f.ids.length;
    if (f.last) this.encodeMtpChunk(enc, f.last.pos0, f.last.T, true);
    enc.copyBufferToBuffer(this.featBuf!, 0, m.boundH, 0, H * 4);
    const s = this.pendingMtp;
    if (s) {
      if (s.at === P) enc.copyBufferToBuffer(this.featBuf!, 0, s.h, 0, H * 4);
      this.encodeMtpSnapCopy(enc, s, false);
    }
    this.mtpFill = null;
  }

  /** Copy MTP K / V rows 0..at-1 between the live MTP cache and a snapshot (head-major, K half then V half). */
  private encodeMtpSnapCopy(enc: GPUCommandEncoder, s: MtpSnap, toLive: boolean) {
    const m = this.mtp!, c = this.cfg, rowH = c.headDim * 2, n = s.at;
    for (let h = 0; h < c.kvHeads; h++) for (const [live, half] of [[m.k, 0], [m.v, 1]] as [GPUBuffer, number][]) {
      const liveOff = h * this.maxContext * rowH, snapOff = (half * c.kvHeads + h) * n * rowH;
      if (toLive) enc.copyBufferToBuffer(s.kv, snapOff, live, liveOff, n * rowH);
      else enc.copyBufferToBuffer(live, liveOff, s.kv, snapOff, n * rowH);
    }
  }

  private allocMtpSnap(at: number): MtpSnap {
    const c = this.cfg, kvBytes = 2 * c.kvHeads * at * c.headDim * 2, hBytes = c.hidden * 4, U = GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const kv = this.buf('prefix', { label: 'mtp-snapshot-kv', size: Math.max(16, kvBytes), usage: U });
    const h = this.buf('prefix', { label: 'mtp-snapshot-h', size: hBytes, usage: U });
    return { at, kv, h, bytes: Math.max(16, kvBytes) + hBytes };
  }

  private discardPendingMtp() {
    const s = this.pendingMtp; this.pendingMtp = null;
    if (s) { s.kv.destroy(); s.h.destroy(); this.vram.sub('prefix', s.bytes); }
  }

  /** After a snapshot restore of n tokens: its MTP half (when it has one) goes back into the live MTP cache and the boundary buffer. */
  private restoreMtpSnap(slotId: number, n: number, tokens: readonly number[]) {
    const s = this.mtpSnaps.get(slotId), m = this.mtp;
    if (!s || !m || s.at !== n || tokens.length < n) return;
    const enc = this.device.createCommandEncoder({ label: 'mtp-snapshot restore' });
    this.encodeMtpSnapCopy(enc, s, true);
    enc.copyBufferToBuffer(s.h, 0, m.boundH, 0, this.cfg.hidden * 4);
    this.device.queue.submit([enc.finish()]);
    this.mtpTrack.exactTo(tokens.slice(0, n));
  }

  /** After a GPU-resident MTP generate (drained): sync the last kept rows when needed and record which MTP rows are exact. */
  private mtpDecodeEnd(g: GresState, noopRounds: number, promptIds: readonly number[]) {
    try {
      if (this.deltaPos === this.pos && this.pos > 0 && this.cached.length >= this.pos) {
        if (noopRounds === 0) this.mtpFinalSync(g);
        const toks = this.cached.slice(0, this.pos);
        if (toks.some((t) => t < 0)) { this.mtpTrack.decodeLost(promptIds); return; }
        this.mtpTrack.exactTo(toks);
      } else this.mtpTrack.decodeLost(promptIds);
    } catch { this.mtpTrack.invalidate(); }
  }

  /** featBuf[0..C) = f32 of the C final-norm rows the head just read (x16, f16): the target features a neural drafter starts from. */
  private encodeFeatureCopy(enc: GPUCommandEncoder, C: number) {
    const words = (C * this.cfg.hidden) / 2;
    const pass = enc.beginComputePass({ label: 'eagle-feature-copy' });
    this.dispatch(pass, this.featPipe(), [this.bufs.x16, this.featBuf!, this.uniform(new Uint32Array([words, 0, 0, 0]).buffer)],
      [Math.ceil(words / 64), 1, 1]);
    pass.end();
  }

  /**
   * Most columns of a prompt-lookup verify pass (1 + drafts). 16 on a hybrid GGUF engine on the fast-sg32-f16 tier whose matmul weights are (at least 95% of
   * the bytes) covered by the fast multi-column kernels (ggmlQ2McWgsl for Q2_0/PQ2_0/PTQ1_0, or ggmlKMcWgsl for Q4_K/Q5_K/Q6_K/IQ4_XS); 8 everywhere else.
   */
  get verifyCols(): number {
    if (this.vmax === undefined) {
      let two = 0, all = 0;
      if (this.hy && this.ggml.size && this.reduce === 'subgroup' && this.hasF16) {
        const seen = new Set<GgmlMat>();
        const add = (m: GgmlMat) => { if (seen.has(m)) return; seen.add(m); const b = m.rows * m.K; all += b; if (isTwoBitGpuType(m.type) || (this.fastK && isKMcGpuType(m.type))) two += b; };
        for (const g of this.ggml.values()) {
          if (g.kind === 'mat') add(g.m); else if (g.kind === 'qkv3') g.parts.forEach(add); else { add(g.gate); add(g.up); }
        }
      }
      this.vmax = all > 0 && two / all >= 0.95 ? Math.min(GGML_GEMV_MAX_C, this.maxCols) : PREFILL_GEMV_COLS;
    }
    return this.vmax;
  }

  /**
   * Wave 2A: measure what a verify pass costs on this GGUF engine's real layers (about 4 s on Apple M1, once; the first prompt-lookup request calls it):
   * verifyDraftTokens at C = 2, 4, 8, 16 (those up to verifyCols), one warm-up pass then 4 timed passes each, every timed pass right after a burst of pipelined
   * plain decode steps (the loop generate() runs); cost[C] is the median pass / step ratio, other C are interpolated. The engine is reset() before and after, so the live prefix (not the prefix cache snapshots) is dropped.
   * Throws while a generate() is running.
   */
  async calibrateVerify(force = false): Promise<NonNullable<Qwen3Engine['verifyCalibration']>> {
    if (this.verifyCalibration && !force) return this.verifyCalibration;
    if (this.generating) throw Error('decoder: calibrateVerify() while generate() is running');
    if (this.disposed) throw Error('decoder: engine is disposed');
    const t0 = performance.now(), V = this.verifyCols;
    const ids = this.tok.encodeRawPrompt('The quick brown fox jumps over the lazy dog, and the five boxing wizards jump quickly.');
    const tk = (i: number) => ids[i % ids.length];
    const med = (a: number[]) => { const b = [...a].sort((x, y) => x - y); return b.length % 2 ? b[(b.length - 1) / 2] : (b[b.length / 2 - 1] + b[b.length / 2]) / 2; };
    this.generating = true;
    try {
      this.reset();
      // pipelined plain decode, two steps in flight (the generate() loop): the interval between reads is the step
      const stepFrom = (id?: number): Promise<number> => {
        const e = this.device.createCommandEncoder();
        if (id !== undefined) this.device.queue.writeBuffer(this.bufs.ids, 0, new Uint32Array([id]));
        this.encodeStep(e);
        return this.submitWithRead(e);
      };
      // Each timed pass is paired with a burst of 6 pipelined plain steps run just before it from the same position; the cost of C is the median of the
      // pass / step ratios, so contention that drifts during the calibration lands on both sides of every ratio. A burst's step is its throughput over the
      // last 4 reads (single read gaps of a 2 deep pipeline are bimodal: reads land in pairs).
      let last = tk(0);
      const burst = async (): Promise<number> => {
        if (this.pos + 8 + V >= this.maxContext) { this.reset(); last = tk(0); }
        let inflight: Promise<number> | null = stepFrom(last);
        const reads: number[] = [];
        for (let i = 0; i < 6; i++) { const next = i < 5 ? stepFrom(undefined) : null; last = await inflight!; reads.push(performance.now()); inflight = next; }
        return (reads[5] - reads[1]) / 4;
      };
      const passMs: number[] = new Array(V + 1).fill(0), ratio: number[] = new Array(V + 1).fill(0), steps: number[] = [];
      let k = 1;
      for (const C of VERIFY_CAL_COLS.filter((c) => c <= V)) {
        const t: number[] = [], q: number[] = [];
        for (let rep = 0; rep < 5; rep++) {
          const s = rep ? await burst() : 0; // rep 0 warms the C column pipelines
          if (this.pos + C + 1 >= this.maxContext) { this.reset(); last = tk(0); }
          const d = Array.from({ length: C - 1 }, () => tk(k++));
          const s0 = performance.now();
          const v = await this.verifyDraftTokens(last, d);
          const ms = performance.now() - s0;
          if (rep) { t.push(ms); q.push(ms / s); steps.push(s); }
          last = v.tokens[v.tokens.length - 1];
        }
        passMs[C] = med(t); ratio[C] = med(q);
      }
      const stepMs = med(steps);
      const cost: number[] = new Array(V + 1).fill(0);
      cost[1] = 1;
      const pts = [[1, 1], ...VERIFY_CAL_COLS.filter((c) => c <= V).map((c) => [c, ratio[c]])];
      for (let C = 2; C <= V; C++) {
        let a = pts[0], b = pts[pts.length - 1];
        for (let q = 1; q < pts.length; q++) if (pts[q][0] >= C) { a = pts[q - 1]; b = pts[q]; break; }
        cost[C] = b[0] === a[0] ? b[1] : a[1] + ((C - a[0]) * (b[1] - a[1])) / (b[0] - a[0]);
      }
      this.verifyCalibration = { stepMs, passMs, cost, gated: !(cost[2] <= VERIFY_GATE_C2), ms: performance.now() - t0, cols: V };
      return this.verifyCalibration;
    } finally {
      this.reset();
      this.generating = false;
    }
  }

  /**
   * Exact greedy verify of draft tokens (prompt lookup today; a neural drafter plugs in here). Feeds [last, ...draft] at the current position in
   * one pass of C = 1 + draft.length columns (at most 8) and returns the greedy tokens it proves: preds[0..j], where draft[0..j) matched (j accepted
   * drafts plus the model's own next token). The write position ends after the fed tokens that were kept (last and the j accepted drafts).
   * Dense models rewind by moving the position (rejected K/V rows are overwritten before they are read). A hybrid (Gated DeltaNet) model also
   * snapshots its recurrent states before the pass and, when j < draft.length, restores them and replays the conv and recurrence for the j + 1
   * kept columns (encodeDeltaReplay); a full accept needs no rollback. Every column's argmax is bit-identical to a single decode step at that
   * position, so the tokens equal plain greedy decoding.
   */
  async verifyDraftTokens(last: number, draft: readonly number[]): Promise<{ tokens: number[]; accepted: number; rolledBack: boolean }> {
    const C = 1 + draft.length;
    if (C > this.verifyCols) throw Error(`decoder: a verify pass takes at most ${this.verifyCols - 1} draft tokens, got ${draft.length}`);
    if (this.pos + C >= this.maxContext) throw Error('context full');
    if (this.hy && this.deltaPos !== this.pos) throw Error(`decoder: the DeltaNet state holds ${this.deltaPos} tokens but the write position is ${this.pos}`);
    const base = this.pos, par = this.convPar;
    if (this.hy && C > 1) this.ensureVerifyBufs();
    this.device.queue.writeBuffer(this.bufs.ids, 0, new Uint32Array([last, ...draft]));
    const enc = this.device.createCommandEncoder();
    this.encodePass(enc, C);
    if (this.featOn) this.encodeFeatureCopy(enc, C);
    if (!this.verifyRead) this.verifyRead = this.buf('activation', { size: 4 * GGML_GEMV_MAX_C, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.copyBufferToBuffer(this.bufs.ids, 0, this.verifyRead, 0, Math.min(4 * GGML_GEMV_MAX_C, this.bufs.ids.size));
    this.device.queue.submit([enc.finish()]);
    this.uniUsed = 0;
    await this.mapReadGuarded(this.verifyRead, 'draft verify', undefined, undefined, C);
    const preds = new Uint32Array(this.verifyRead.getMappedRange().slice(0, C * 4)); this.verifyRead.unmap();
    let j = 0;
    while (j < draft.length && draft[j] === preds[j]) j++;
    const k = j + 1;
    for (let i = 0; i < k; i++) {
      if (preds[i] === ARGMAX_NAN_SENTINEL) throw nanOutputError('draft verify', `argmax detected NaN logits at column ${i} (sentinel 0x${preds[i].toString(16)})`);
    }
    this.cached[base] = last;
    for (let i = 0; i < j; i++) this.cached[base + 1 + i] = draft[i];
    let rolledBack = false;
    if (k < C) {
      this.pos = base + k;
      this.markPos();
      if (this.hy) {
        const e = this.device.createCommandEncoder({ label: 'delta-rollback' });
        this.encodeDeltaReplay(e, k, par);
        this.device.queue.submit([e.finish()]);
        this.deltaPos = this.pos; // the conv parity after the pass (par ^ 1) is the replay's output ring
        rolledBack = true;
      }
    } else if (this.hy && C > 1) {
      const e = this.device.createCommandEncoder({ label: 'delta-commit' });
      this.encodeStateCommit(e);
      this.device.queue.submit([e.finish()]);
    }
    // The next pass reads ids[0] as its input only through a fresh write, so the id buffer can hold the column argmaxes.
    return { tokens: Array.from(preds.subarray(0, k)), accepted: j, rolledBack };
  }

  // ------------------------------------------------------------------------------------ Wave 14A: GPU-resident speculation
  /** While recording the GPU-resident verify pass: put a position uniform in slot `i` of the GPU-written uniform buffer. */
  private gresSlot(i: number, data: ArrayBuffer): GPUBufferBinding {
    const r = this.gresRec!, off = (r.slot0 + i) * SPEC_SLOT_BYTES;
    this.device.queue.writeBuffer(r.dyn, off, data);
    return { buffer: r.dyn, offset: off, size: 32 };
  }

  private releaseGres() {
    for (const g of this.gresPool.values()) for (const o of g.owned) { o.b.destroy(); this.vram.sub('activation', o.size); }
    this.gresPool.clear(); this.gres = null;
  }
  /** Make `g` the state encodeChain and the final sync work on. */
  private useGres(g: GresState) { this.gres = g; this.mtpChain = g.chain; }

  /**
   * Build (once per drafter and K) the GPU-resident round: the control block, the GPU-written uniform slots, the target to embed-row table,
   * and the recorded dispatches. The verify pass is the Wave 10C pass recorded again (same kernels, same weights, same scratch); only its
   * position uniforms are slots spec-begin writes, and its per-column attention grids are sized per batch. The commit is a copy kernel per
   * DeltaNet layer gated by a flag slot (a copyBufferToBuffer cannot be skipped on the GPU); the replay is encodeDeltaReplay's dispatches over
   * C - 1 columns, gated by T (= k, or 0) in a slot. All plain dispatches.
   */
  private ensureGres(drafter: GpuNeuralDrafter, K: number, sync = K + 1): GresState {
    const key = `${K}:${sync}`, have = this.gresPool.get(key);
    if (have && have.drafter === drafter) { this.useGres(have); return have; }
    if ([...this.gresPool.values()].some((g) => g.drafter !== drafter)) this.releaseGres(); // states are kept per K (small: uniforms and the control block)
    this.ensureVerifyBufs();
    const c = this.cfg, Hd = c.hybrid!.deltaHeads, Hkd = c.hybrid!.keyHeads ?? Hd, C = K + 1, vf = this.vfy!, B = this.bufs, projRows = deltaProjStride(Hd, Hkd);
    const { state } = deltaLayerStateBytes(c);
    const vec4s = state / 16;
    const eos = this.tok.eosIds.slice(0, 4);
    const cfg: SpecConfig = { C, K, vocab: c.vocab, eos, hidden: c.hidden };
    const owned: { b: GPUBuffer; size: number }[] = [];
    const mk = (label: string, size: number, usage: number) => { const b = this.buf('activation', { label, size, usage }); owned.push({ b, size }); return b; };
    const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const sl = specSlots(C);
    const spec = mk('spec-state', SPEC.WORDS * 4, SU);
    const dyn = mk('spec-dyn-uniforms', sl.COUNT * SPEC_SLOT_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const t2dData = drafter.embedRowTable(c.vocab);
    const t2d = mk('spec-t2d', t2dData.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.device.queue.writeBuffer(t2d, 0, t2dData);
    const reads = [0, 1, 2].map((i) => mk(`spec-read-${i}`, SPEC.WORDS * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST));
    // The replay's params, the commit flag, and verify delta-prep's T slot: spec-begin sets VPREP.T = C while live and 0 after EOS.
    this.device.queue.writeBuffer(dyn, sl.PREP * SPEC_SLOT_BYTES, deltaPrepParams(0, Hd, Hkd));
    this.device.queue.writeBuffer(dyn, sl.REC * SPEC_SLOT_BYTES, deltaRecParams(0, Hd));
    this.device.queue.writeBuffer(dyn, sl.COMMIT * SPEC_SLOT_BYTES, new Uint32Array(4));
    this.device.queue.writeBuffer(dyn, sl.VPREP * SPEC_SLOT_BYTES, deltaPrepParams(C, Hd, Hkd));
    const io = drafter.gpuResidentIO();
    const op = (p: GPUComputePipeline, entries: (GPUBuffer | GPUBufferBinding)[], grid: [number, number, number]): RecOp => {
      const bg = this.device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: entries.map((e, i) => ({ binding: i, resource: e instanceof GPUBuffer ? { buffer: e } : e })) });
      return { p, bg, grid };
    };
    const tag = `c${C}-v${c.vocab}-e${eos.join('.')}-h${c.hidden}`;
    const begin = op(this.pipe(`spec-begin-${tag}`, () => specBeginWgsl(cfg)), [spec, this.featBuf!, io.hidden, io.tok, t2d, dyn], [Math.ceil(c.hidden / 256), 1, 1]);
    const ids = op(this.pipe(`spec-ids-${tag}`, () => specIdsWgsl(cfg)), [spec, io.out, B.ids], [1, 1, 1]);
    const accept = op(this.pipe(`spec-accept-${tag}`, () => specAcceptWgsl(cfg)), [spec, B.ids, dyn], [1, 1, 1]);
    // Recorded with dedicated uniforms (rec mode), like every recorded pass.
    this.rec = [];
    const words = (C * c.hidden) / 2;
    this.dispatch(null, this.featPipe(), [B.x16, this.featBuf!, this.uniform(new Uint32Array([words, 0, 0, 0]).buffer)], [Math.ceil(words / 64), 1, 1]);
    const feat = this.rec[0]; this.rec = null;
    const par0 = this.convPar;
    const verify: [RecOp[], RecOp[]] = [[], []], replay: [RecOp[], RecOp[]] = [[], []];
    const attnGrids: [number, number, number][] = [];
    try {
      for (const par of [0, 1]) {
        this.convPar = par;
        this.rec = []; this.gresRec = { dyn, slot0: 0, cols: [] };
        this.encodeHybrid(null, C, 0, true, { cols: true, verify: true });
        const cols = this.gresRec.cols;
        verify[par] = this.rec;
        if (cols.length !== C * this.hl.filter((L) => L.kind !== 'delta').length || !cols.every((x) => this.rec!.some((o) => o.grid === x.grid))) throw Error('decoder: GPU-resident verify recording lost an attention dispatch');
        attnGrids.push(...cols.map((x) => x.grid));
        this.rec = null; this.gresRec = null;
        const prep = this.pipe('delta-prep-guard', () => deltaPrepWgsl(true)), rec = this.pipe('delta-rec-guard', () => deltaRecWgsl(false, true, this.reduce));
        let di = 0;
        for (const L of this.hl) {
          if (L.kind !== 'delta') continue;
          const [cin, cout] = par === 0 ? [L.conv[0], L.conv[1]] : [L.conv[1], L.conv[0]];
          const pj: GPUBufferBinding = { buffer: vf.projSave, offset: di * vf.projStride, size: C * projRows * 4 };
          replay[par].push(op(prep, [pj, cin, L.convW, cout, B.cv, B.gb, L.gp, { buffer: dyn, offset: sl.PREP * SPEC_SLOT_BYTES, size: 32 }], [Hd, C - 1, 1]));
          replay[par].push(op(rec, [B.cv, B.gb, L.S, B.oraw, { buffer: dyn, offset: sl.REC * SPEC_SLOT_BYTES, size: 32 }], [4, Hd, 1]));
          di++;
        }
      }
    } finally {
      this.convPar = par0; this.rec = null; this.gresRec = null;
    }
    const cp = this.pipe(`spec-commit-${vec4s}`, () => specCommitWgsl(vec4s));
    const commit: RecOp[] = [];
    let di = 0;
    for (const L of this.hl) {
      if (L.kind !== 'delta') continue;
      commit.push(op(cp, [{ buffer: vf.sOut, offset: di * state, size: state }, L.S, { buffer: dyn, offset: sl.COMMIT * SPEC_SLOT_BYTES, size: 16 }], [Math.ceil(vec4s / 256), 1, 1]));
      di++;
    }
    this.gres = { drafter, K, cfg, spec, dyn, t2d, reads, readNext: 0, owned, begin, ids, accept, feat, verify, replay, commit, attnGrids, sync, chain: null };
    this.gresPool.set(key, this.gres);
    if (drafter === this.mtpDrafter) this.buildMtpChain(this.gres);
    return this.gres;
  }

  /** Encode one GPU-resident round (conv parity `par`) into `pass`. */
  private encodeGresRound(pass: GPUComputePassEncoder, g: GresState, par: number) {
    if (this.gres !== g) this.useGres(g);
    const run = (o: RecOp) => { pass.setPipeline(o.p); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid); };
    run(g.begin);
    g.drafter.encodeChain(pass, g.K);
    run(g.ids);
    for (const o of g.verify[par]) run(o);
    run(g.feat);
    run(g.accept);
    for (const o of g.commit) run(o);
    for (const o of g.replay[par]) run(o);
  }

  /**
   * Dev (Wave 14A): GPU time of each stage of `rounds` GPU-resident rounds, continuing from the control block a GPU-resident generate left
   * (load with timestamps: true). Each stage gets its own compute pass with timestamps. The engine's live state is not reusable afterwards.
   * Also times the Wave 11A host path's pieces on the same device: a C column verify pass, the copyBufferToBuffer commit, a k = 1 replay.
   */
  async profileGres(rounds = 8): Promise<Record<string, number>> {
    const g = this.gres;
    if (!g || !this.device.features.has('timestamp-query')) throw Error('profileGres: load with timestamps: true and run a GPU-resident generate first');
    const stages = ['draft', 'verify', 'accept', 'commit', 'replay', 'hostVerify', 'hostCommit', 'hostReplay'];
    const n = 2 * stages.length * rounds;
    const qs = this.device.createQuerySet({ type: 'timestamp', count: n });
    const res = this.device.createBuffer({ size: n * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rd = this.device.createBuffer({ size: n * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    let q = 0;
    const seg = (fn: (p: GPUComputePassEncoder) => void) => { const p = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: q, endOfPassWriteIndex: q + 1 } }); q += 2; fn(p); p.end(); };
    const run = (p: GPUComputePassEncoder, o: RecOp) => { p.setPipeline(o.p); p.setBindGroup(0, o.bg); p.dispatchWorkgroups(...o.grid); };
    const C = g.K + 1;
    for (const gr of g.attnGrids) gr[0] = Math.ceil((this.pos + rounds * C) / this.attnChunk);
    this.device.queue.writeBuffer(g.spec, SPEC.OUTN * 4, new Uint32Array([0, 0, 0]));
    const host = this.passes.get(C + 1000 * 0);
    for (let r = 0; r < rounds; r++) {
      const par = (this.convPar ^ r) & 1;
      seg((p) => { run(p, g.begin); g.drafter.encodeChain(p, g.K); run(p, g.ids); });
      seg((p) => { for (const o of g.verify[par]) run(p, o); });
      seg((p) => { run(p, g.feat); run(p, g.accept); });
      seg((p) => { for (const o of g.commit) run(p, o); });
      seg((p) => { for (const o of g.replay[par]) run(p, o); });
      // Host-path pieces (their effect on the state does not matter here).
      seg((p) => { if (host) for (const o of host.ops) run(p, o); });
      { const p = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: q, endOfPassWriteIndex: q + 1 } }); q += 2; p.end(); this.encodeStateCommit(enc); }
      { const p = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: q, endOfPassWriteIndex: q + 1 } }); q += 2; for (const o of g.replay[par]) run(p, o); p.end(); }
    }
    enc.resolveQuerySet(qs, 0, n, res, 0); enc.copyBufferToBuffer(res, 0, rd, 0, n * 8);
    this.device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const t = new BigUint64Array(rd.getMappedRange().slice(0)); rd.unmap(); rd.destroy(); res.destroy(); qs.destroy();
    const out: Record<string, number> = {};
    stages.forEach((s, i) => { let sum = 0; for (let r = 0; r < rounds; r++) { const k = (r * stages.length + i) * 2; sum += Number(t[k + 1] - t[k]) / 1e6; } out[s] = +(sum / rounds).toFixed(3); });
    // The commit copy ran between two empty timestamped passes: its time is the gap between them.
    let gap = 0; for (let r = 0; r < rounds; r++) { const a = (r * stages.length + 6) * 2, b = (r * stages.length + 7) * 2; gap += Number(t[b] - t[a + 1]) / 1e6; }
    out.hostCommit = +(gap / rounds).toFixed(3);
    out.hostVerifyRecorded = host ? 1 : 0;
    this.deltaPos = -1;
    return out;
  }

  /** Prompt lookup: the most recent earlier match of the last n tokens (n = 3, 2, 1) proposes the
   * tokens that followed it; up to `max` of them for n >= 2, one for n = 1 (a 2-column pass costs
   * about one step, a 4-column pass about 1.35). */
  private lookup(h: number[], max: number): number[] { return this.lookupN(h, max, 3).d; }
  /** lookup() from the longest match of up to `nMax` tokens down; also returns the match length n (0 = no match). */
  private lookupN(h: number[], max: number, nMax: number): { d: number[]; n: number } {
    for (let n = nMax; n >= 1; n--) {
      if (h.length <= n) continue;
      const end = h.length - n;
      for (let j = end - 1; j >= 0; j--) {
        let ok = true;
        for (let t = 0; t < n; t++) if (h[j + t] !== h[end + t]) { ok = false; break; }
        if (!ok) continue;
        const k = n >= 2 ? max : 1;
        const d = h.slice(j + n, j + n + k);
        if (d.length) return { d, n };
      }
    }
    return { d: [], n: 0 };
  }

  /** Await a buffer mapAsync raced against device.lost and gpuTimeoutMs so a lost or hung GPU never hangs forever. When gpuTimeoutMs is unset, scales above 60 s by workTokens so long prefills on slow GPUs finish cleanly. */
  private async mapReadGuarded(buf: GPUBuffer, where: string, offset?: number, size?: number, workTokens = 1): Promise<void> {
    if (this.lost) throw deviceLostError(this.lost);
    const timeoutMs = this.opts.gpuTimeoutMs !== undefined
      ? this.opts.gpuTimeoutMs
      : 60_000 + Math.max(0, workTokens - 1) * (this.isPortableTier ? 1_000 : 150);
    const racers: Promise<unknown>[] = [buf.mapAsync(GPUMapMode.READ, offset, size)];
    if (this.device.lost) {
      racers.push(this.device.lost.then((i) => { throw deviceLostError(i?.message || i?.reason || 'lost'); }));
    }
    let timer: ReturnType<typeof setTimeout> | null = null;
    if (timeoutMs > 0) {
      racers.push(new Promise<never>((_, rej) => { timer = setTimeout(() => rej(gpuTimeoutError(timeoutMs, where)), timeoutMs); }));
    }
    try {
      await Promise.race(racers);
    } catch (err) {
      if (err instanceof EngineError) throw err;
      if (this.lost) throw deviceLostError(this.lost);
      throw err;
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  }

  /** Submit the encoder with a copy of ids[0] into a fresh readback slot; resolves to that id. */
  private submitWithRead(enc: GPUCommandEncoder, workTokens = 1, afterCopy?: () => void): Promise<number> {
    if (this.readRing.length < 8) for (let i = this.readRing.length; i < 8; i++) this.readRing.push(this.buf('activation', { size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
    const rb = this.readRing[this.readNext++ % this.readRing.length];
    enc.copyBufferToBuffer(this.bufs.ids, 0, rb, 0, 4);
    afterCopy?.(); // work in the same submission that may overwrite ids[0]
    this.device.queue.submit([enc.finish()]);
    this.releaseStaging(enc);
    this.uniUsed = 0;
    // mapAsync before any later submit, so it waits only for this submission.
    return this.mapReadGuarded(rb, workTokens > 1 ? 'prefill' : 'token generation', undefined, undefined, workTokens).then(() => {
      const id = new Uint32Array(rb.getMappedRange())[0];
      rb.unmap();
      if (id === ARGMAX_NAN_SENTINEL) {
        throw nanOutputError('token generation', `argmax detected NaN logits (sentinel 0x${id.toString(16)})`);
      }
      return id;
    });
  }

  /** One decode step feeding `id` (or the previous argmax, which is already in ids[0]). */
  async step(id?: number): Promise<number> {
    if (this.pos + 1 >= this.maxContext) throw Error('context full');
    if (id !== undefined) this.device.queue.writeBuffer(this.bufs.ids, 0, new Uint32Array([id]));
    const enc = this.device.createCommandEncoder();
    this.encodeStep(enc);
    if (id !== undefined) this.cached[this.pos - 1] = id;
    return this.submitWithRead(enc);
  }

  /**
   * Dev: GPU time of the recorded decode step. mode 'pass' times the whole pass n times;
   * mode 'each' gives every dispatch its own pass with timestamps (per-kernel attribution).
   */
  async profileStep(n = 8, mode: 'pass' | 'each' = 'pass'): Promise<any> {
    if (!this.device.features.has('timestamp-query')) throw Error('load with timestamps: true');
    if (!this.decodeOps) { const e = this.device.createCommandEncoder(); this.encodeStep(e); this.device.queue.submit([e.finish()]); this.pos -= 1; }
    if (!this.decodeOps) throw Error('no decode pass');
    const ops = this.decodeOps!;
    const count = mode === 'pass' ? 2 * n : 2 * ops.length;
    const qs = this.device.createQuerySet({ type: 'timestamp', count });
    const res = this.device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rd = this.device.createBuffer({ size: count * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    const t0 = performance.now();
    if (mode === 'pass') {
      for (let i = 0; i < n; i++) {
        const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
        for (const o of ops) { pass.setPipeline(o.p); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid); }
        pass.end();
      }
    } else {
      ops.forEach((o, i) => {
        const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
        pass.setPipeline(o.p); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid); pass.end();
      });
    }
    enc.resolveQuerySet(qs, 0, count, res, 0); enc.copyBufferToBuffer(res, 0, rd, 0, count * 8);
    this.device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const wall = performance.now() - t0;
    const t = new BigUint64Array(rd.getMappedRange().slice(0)); rd.unmap();
    const ms = (i: number) => Number(t[2 * i + 1] - t[2 * i]) / 1e6;
    if (mode === 'pass') return { passMs: Array.from({ length: n }, (_, i) => ms(i)), wallMs: wall, dispatches: ops.length };
    const by: Record<string, number> = {};
    ops.forEach((o, i) => { by[o.p.label] = (by[o.p.label] ?? 0) + ms(i); });
    return { byKernel: by, totalMs: Object.values(by).reduce((a, b) => a + b, 0), wallMs: wall, dispatches: ops.length };
  }

  /** Dev: per-kernel GPU time of one prefill chunk of T tokens at pos0 (each dispatch its own pass). */
  async profilePrefill(T: number, pos0: number): Promise<any> {
    this.rec = [];
    if (this.hy) this.encodeHybrid(null, T, pos0, true); else this.encodeGemmColumns(null, T, pos0, true);
    const ops = this.rec; this.rec = null;
    const count = 2 * ops.length;
    const qs = this.device.createQuerySet({ type: 'timestamp', count });
    const res = this.device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const rd = this.device.createBuffer({ size: count * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    ops.forEach((o, i) => {
      const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
      pass.setPipeline(o.p); pass.setBindGroup(0, o.bg); pass.dispatchWorkgroups(...o.grid); pass.end();
    });
    enc.resolveQuerySet(qs, 0, count, res, 0); enc.copyBufferToBuffer(res, 0, rd, 0, count * 8);
    this.device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const t = new BigUint64Array(rd.getMappedRange().slice(0)); rd.unmap();
    const by: Record<string, number> = {};
    ops.forEach((o, i) => { by[o.p.label] = (by[o.p.label] ?? 0) + Number(t[2 * i + 1] - t[2 * i]) / 1e6; });
    return { T, pos0, byKernel: by, totalMs: Object.values(by).reduce((a, b) => a + b, 0), dispatches: ops.length };
  }

  /** Dev: logits of the last prefilled/stepped token. */
  async readLogits(): Promise<Float32Array> {
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.logits, 0, this.logitsRead, 0, this.cfg.vocab * 4);
    this.device.queue.submit([enc.finish()]);
    await this.mapReadGuarded(this.logitsRead, 'reading logits');
    const out = new Float32Array(this.logitsRead.getMappedRange().slice(0));
    this.logitsRead.unmap();
    assertFiniteFloat32(out, 'logits');
    return out;
  }

  async *generate(messages: ChatMessage[], o: DecoderGenerateOptions = {}): AsyncGenerator<{ token: number; text: string }> {
    yield* this.generateIds(this.encodePrompt(messages), o);
  }

  async *generateIds(ids: number[], o: DecoderGenerateOptions = {}): AsyncGenerator<{ token: number; text: string }> {
    // Without a prefix cache every request starts from position 0, as it always did. With one, the live cache
    // and the saved snapshots compete: the longest reusable prefix of `ids` wins and only the rest is prefilled.
    if (this.disposed) throw new EngineError('DISPOSED', 'This engine has already been disposed.', 'Create a new engine before generating.');
    if (this.lost) throw deviceLostError(this.lost);
    if (this.generating) throw Error('decoder: generate() is already running on this engine');
    if (!this.prefixCache) this.reset();
    const n = o.maxNewTokens ?? 256;
    // Wave 9A options (hybrid only): the teleport's open span joins the prompt; the end-token mask; the pruned prefill.
    const tp = this.hy && o.teleport ? o.teleport : null;
    const openToks = tp?.open ?? [];
    if (tp) for (const sp of tp.afterComma ?? []) if (sp && sp.length > PREFILL_GEMV_COLS) throw Error(`decoder: a teleport span has ${sp.length} tokens, at most ${PREFILL_GEMV_COLS}`);
    const maskOn = this.hy && (o.suppressEosInJson === true || tp !== null);
    const prune = this.hy && o.prefillPrune && o.prefillPrune.keep < 1 ? o.prefillPrune : null;
    // Drafting (exact greedy verify). Wave 10C: a hybrid (Gated DeltaNet) model drafts too, through the rewindable verify; it stays off with
    // the options that change its decode step (the end-token mask, the teleport, the repetition penalty) and with a pruned prefill.
    const hyNoDraft = this.hy && (maskOn || tp !== null || prune !== null || (o.repetitionPenalty ?? 1) > 1);
    // Prompt lookup (no drafter, or 'lookup') verifies up to verifyCols - 1 drafts (15 on a ternary GGUF on the fast tier); the neural drafters keep 7.
    const lookupOnly = o.drafter === undefined || o.drafter === 'lookup';
    // Wave 2B: drafter 'mtp' with no draft count on a GGUF MTP layer drafts mtpDefaultDraft tokens a round, unless the engine was loaded with a
    // draft count above 0 (loadGguf's own default is draft 0, drafting off, which a request naming drafter 'mtp' overrides).
    // (v0.5: the count then adapts per batch within the device profile's auto range: 1..3 on Apple M1/general GPUs, 1..2 on NVIDIA until calibrated.)
    const mtpK = o.drafter === 'mtp' && !((this.opts.draft ?? 0) > 0) ? this.mtpDefaultDraft : null;
    const draftAsked = o.draft ?? mtpK ?? this.opts.draft ?? 0;
    let draft = hyNoDraft ? 0 : Math.min((lookupOnly ? this.verifyCols : PREFILL_GEMV_COLS) - 1, draftAsked);
    // Wave 2A: no request reports the previous request's drafting statistics (Fable W5); a drafting loop below sets them again.
    this.lastStats = null;
    // Wave 2A: a GGUF engine prices its verify passes on its own layers once, and runs draft > 0 as plain decoding when a 2-column pass costs more than
    // 1.5 plain steps (a quant type without a fast multi-column kernel), so asking for drafts never slows it down.
    if (draft > 0 && lookupOnly && this.ggml.size) {
      const cal = await this.calibrateVerify();
      if (cal.gated) draft = 0;
    }
    // Wave 2B: a GGUF MTP layer drafts only where the word-fold multi-column verify kernels run (verifyCols 16: fast tier, ternary 2-bit trunk, also at the
    // WebGPU floor). Anywhere else (the portable tiers, other weight types) drafter 'mtp' decodes plain (lastMtpGated): in development runs calibrateVerify
    // priced a 2-column verify on portable-wg-f16 at about 1.5 plain steps, about break-even for K = 1, and single runs went both ways. On the word-fold path the acceptance gate
    // (GGUF_MTP_MIN_ACC) turns drafting off for an adapter whose drafts stop landing.
    this.lastMtpGated = false;
    const mtpAuto = mtpK !== null && o.draft === undefined;
    const mtpGateKey = `${this.activeLora ?? ''}|${mtpAuto ? 'auto' : Math.min(draft, 4)}`;
    if (draft > 0 && o.drafter === 'mtp' && this.mtp?.gguf) {
      const g = this.mtpAccGate.get(mtpGateKey);
      if (this.verifyCols <= PREFILL_GEMV_COLS) { draft = 0; this.lastMtpGated = true; }
      else if (g && g.rate < (this.opts.ggufMtpMinAcc ?? this.mtpProfile().minAcc ?? GGUF_MTP_MIN_ACC)) {
        if (g.gated < GGUF_MTP_REPROBE) { g.gated++; draft = 0; this.lastMtpGated = true; } else g.gated = 0;
      }
    }
    const promptIds = openToks.length ? ids.concat(openToks) : ids;
    // Native MTP drafting (drafter 'mtp', needs attachMtp): always GPU-resident, on the same Wave 14A loop as EAGL1.
    const useMtp = o.drafter === 'mtp' && draft > 0;
    if (useMtp && (!this.hy || !this.mtpDrafter)) throw Error("decoder: drafter 'mtp' needs attachMtp() first (hybrid models only)");
    // Wave 11A: neural drafting (opt-in per request, needs attachEagle); 'lookup' or absent keeps the loops below exactly as they were.
    let neural = useMtp ? this.mtpDrafter : draft > 0 && (o.drafter === 'eagle' || o.drafter === 'hybrid') ? this.eagle : null;
    if ((o.drafter === 'eagle' || o.drafter === 'hybrid') && draft > 0 && !this.eagle) throw Error(`decoder: drafter '${o.drafter}' needs attachEagle() first`);
    const lookupMax = neural && o.drafter === 'hybrid' ? Math.max(1, Math.min(PREFILL_GEMV_COLS - 1, o.lookupDraft ?? 7)) : 0;
    // Wave 14A: GPU-resident rounds (eagle drafter, hybrid model only; anything else keeps the loops below). MTP: at least 1, default 2.
    let gB = neural && this.hy && o.drafter === 'eagle' ? Math.max(0, Math.min(SPEC.MAX_ROUNDS, Math.floor(o.gpuResident ?? 0)))
      : useMtp ? Math.max(1, Math.min(SPEC.MAX_ROUNDS, Math.floor(o.gpuResident || 2))) : 0;
    if (promptIds.length + n + Math.max(draft, lookupMax) + 2 >= this.maxContext) throw contextExceededError(promptIds.length + n, this.maxContext);
    const out: number[] = [];
    let knownPrefix: number | null = null; // a pruned prefill: rows past this are compacted, their ids unknown
    this.lastTeleportStats = null; this.lastPruneStats = null;
    let prefilled = false;
    let gresCached = false;
    const jsonMode = o.jsonMode === true;
    const jsonStop = o.stopOnJsonComplete === true || jsonMode ? new CumulativeJsonStop() : null;
    const loopStop = o.stopOnLoop === true || jsonMode;
    if (o.repetitionPenalty !== undefined && o.repetitionPenalty > 1 && !this.opts.repetitionControl) throw Error('decoder: repetitionPenalty needs the engine loaded with repetitionControl: true');
    if (this.opts.repetitionControl) {
      const pen = o.repetitionPenalty ?? 1;
      this.setRepetition(pen, pen > 1 ? Math.max(1, Math.min(REP_RING, Math.floor(o.repetitionWindow ?? 64))) : 0);
    }
    // The chunk for the token just appended to `out`: its cumulative text, cut after the object's closing brace when that token closed it.
    let jsonClosed = false;
    const arrayCap = jsonMode && (o.jsonMaxArrayItems ?? 12) > 0 ? new ArrayItemCap(o.jsonMaxArrayItems ?? 12) : null;
    let loopCut = 0; // tokens of the repeated tail that were cut from the text (0 = no loop seen)
    let lastRaw = '';
    const textOf = (): string => {
      let text = this.tok.decode(out);
      lastRaw = text;
      if (jsonStop) {
        jsonClosed = jsonStop.update(text);
        if (jsonClosed) text = jsonStop.trim(text);
      }
      if (loopStop && !jsonClosed && !loopCut) {
        const p = findTailCycle(out);
        if (p > 0) {
          // keep one copy of the cycle: drop the later ones, then close what is open
          loopCut = Math.max(1, tailCycleExtent(out, p));
          text = this.tok.decode(out.slice(0, out.length - loopCut));
          if (jsonMode) text = repairTruncatedJson(text) ?? text;
        }
      }
      if (arrayCap && !jsonClosed && !loopCut && arrayCap.update(text)) {
        loopCut = 1;
        text = text.slice(0, arrayCap.cutAt);
        text = repairTruncatedJson(text) ?? text;
      }
      return jsonMode ? stripLeadingFence(text) : text;
    };
    this.lastStopReason = 'aborted';
    this.generating = true;
    let maskState = -1;
    const setMask = (on: boolean) => {
      const v = on ? 1 : 0;
      if (!maskOn || v === maskState) return;
      maskState = v;
      this.device.queue.writeBuffer(this.maskCfg!, 0, new Uint32Array([v]));
    };
    if (maskOn) {
      if (!this.maskCfg) {
        this.maskCfg = this.buf('activation', { label: 'logit-mask', size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const e = this.tok.eosIds.slice(0, 6);
        this.device.queue.writeBuffer(this.maskCfg, 0, new Uint32Array([0, e.length, ...e, ...new Array(6 - e.length).fill(0)]));
      }
      this.maskEos = true;
      setMask(true); // until the root object closes (jsonMode stops there anyway)
    }
    try {
      this.lastReusedTokens = this.prefixCache ? this.reusePrompt(promptIds) : 0;
      let enc = this.device.createCommandEncoder();
      this.uniUsed = 0;
      if (useMtp) {
        // The MTP rows this request reads must be exact: rows 0..R-2 of a reused prefix from earlier MTP work, row R-1 recomputed here from the
        // boundary row H_{R-1} and this prompt's id at R, the rest filled by the prefill. If the reused rows are not known exact, decode plain.
        const R = this.lastReusedTokens, m = this.mtp!;
        const ok = this.mtpTrack.canReuse(promptIds, R);
        this.lastMtpInfo = { reusedTokens: R, boundaryRow: ok && R > 0, promptRows: ok ? Math.max(0, promptIds.length - 1 - Math.max(0, R - 1)) : 0,
          fallback: ok ? null : `the MTP rows of the ${R} reused prompt tokens are not known exact for this prompt; decoded plain` };
        this.mtpTrack.invalidate(); // rewritten below; set again once the prefill is read back
        if (!ok) { neural = null; draft = 0; gB = 0; }
        else {
          this.mtpFill = { ids: promptIds, last: null };
          this.device.queue.writeBuffer(m.promptTok, 0, new Uint32Array(promptIds));
          if (R > 0) {
            enc.copyBufferToBuffer(m.promptTok, R * 4, m.tok, 0, 4);
            const pass = enc.beginComputePass({ label: 'mtp-boundary' });
            this.encodeMtpLayer(pass, 1, R - 1, { buffer: m.boundH, offset: 0, size: this.cfg.hidden * 4 });
            pass.end();
          }
        }
      }
      const prefillWork = Math.max(1, promptIds.length - this.lastReusedTokens);
      let firstRead: Promise<number> | null = null;
      if (prune) {
        const r = await this.prefillPruned(promptIds, prune, this.planDeltaSnap(promptIds, o));
        firstRead = this.submitWithRead(r.enc, prefillWork); knownPrefix = r.known;
      } else {
        enc = this.encodePrefill(enc, promptIds.slice(this.pos), this.hy ? this.planDeltaSnap(promptIds, o) : null);
        this.markPos();
        this.cached = promptIds.slice();
      }
      if (neural) {
        // Wave 11A: neural drafting. Every pass is a verify of [last, d1..dk] (the Wave 10C rewindable verify on a hybrid model); the drafter reads
        // the final-norm feature of the column that produced `last` (copied to featBuf by each pass) plus last's embedding, and drafts k tokens.
        const K = Math.min(draft, 4);
        const hid = this.cfg.hidden, V = this.cfg.vocab;
        const st: NonNullable<Qwen3Engine['lastEagleStats']> = { eaglePasses: 0, lookupPasses: 0, eagleDrafted: 0, eagleAccepted: 0, lookupDrafted: 0, lookupAccepted: 0, draftMs: 0, verifyMs: 0, passes: 0, tokens: 0,
          byC: new Array(PREFILL_GEMV_COLS + 1).fill(0), accByC: new Array(PREFILL_GEMV_COLS + 1).fill(0) };
        this.lastEagleStats = st;
        this.lastStats = null;
        this.featOn = true;
        // Defer the final chunk's MTP KV fill until after token 0 is yielded (unless a prefix snapshot needs the MTP half now)
        // so MTP drafting does not delay first-token latency. If the caller stops at token 0 (break, return, jsonClosed,
        // loopCut, EOS, or maxNewTokens: 1), the finally block still completes the fill so live reuse and saveCurrentPrefix stay exact.
        const deferMtp = useMtp && !this.pendingMtp;
        let token0Ok = false;
        let neuralErr = false;
        const flushDeferredMtp = () => {
          if (!deferMtp || !this.mtpFill || this.lost) return;
          if (this.pos !== promptIds.length || (this.hy && this.deltaPos !== this.pos)) return;
          const encMtp = this.device.createCommandEncoder({ label: 'mtp-prompt-end' });
          this.uniUsed = 0;
          this.encodeMtpPromptEnd(encMtp);
          this.device.queue.submit([encMtp.finish()]);
          this.uniUsed = 0;
          this.mtpTrack.promptFilled(promptIds);
        };
        try {
          this.encodeFeatureCopy(enc, 1); // the prefill's head left the last prompt column's final-norm row in x16[0]
          // The prompt's MTP rows load prompt ids into bufs.ids (encodeMtpChunk), so token 0 is copied out first.
          const first = this.submitWithRead(enc, prefillWork, useMtp && !deferMtp ? () => this.encodeMtpPromptEnd(enc) : undefined);
          prefilled = true;
          this.savePromptPrefix(ids, o);
          let last = await first;
          token0Ok = true;
          if (useMtp && !deferMtp) this.mtpTrack.promptFilled(promptIds);
          neural.setTargetFeature(this.featBuf!, 0);
          out.push(last); st.tokens++;
          yield { token: last, text: textOf() };
          if (jsonClosed) { this.lastStopReason = 'json'; return; }
          if (loopCut) { this.lastStopReason = 'loop'; return; }
          if (this.tok.eosIds.includes(last)) { this.lastStopReason = 'eos'; return; }
          if (out.length >= n) { this.lastStopReason = 'length'; return; }
          flushDeferredMtp();
          if (gB > 0) {
            gresCached = true;
            // Wave 14A: B rounds of draft -> verify -> accept -> commit / replay per submit, decided on the GPU (kernels/specResident.ts);
            // one readback per batch. Every round drafts K tokens and verifies C = K + 1 columns; tokens past maxNewTokens are exact greedy
            // tokens too, they are only not returned. Rounds after an end token do nothing to the state (their gates are off).
            // Depth 2 queues the next batch before reading the current one, so the GPU never waits for the host; a batch queued past the
            // end token or past maxNewTokens is drained after the last token is returned.
            // mtpAuto: one recorded round per draft count 1..autoMax (per-device profile: 1..3 on Apple M1/general GPUs, 1..2 on NVIDIA until calibrated), all with the widest sync pass; each batch runs the K live acceptance favours.
            const mtpProf = mtpAuto ? this.mtpProfile() : null;
            const auto = mtpProf ? new MtpAutoDraft(mtpProf.roundCost, 0.92, 4, mtpProf.defaultDraft) : null, autoMax = mtpProf ? mtpProf.maxAuto : 0, wide = auto ? autoMax + 1 : K + 1;
            const gs = auto ? Array.from({ length: autoMax }, (_, i) => this.ensureGres(neural!, i + 1, wide)) : [this.ensureGres(neural, K)];
            let g = auto ? gs[auto.next() - 1] : gs[0];
            await neural.ready;
            const depth = Math.max(1, Math.min(2, Math.floor(o.gpuResidentDepth ?? (useMtp ? 2 : 1))));
            if (useMtp) this.mtpTrack.decodeLost(promptIds); // the rounds rewrite the boundary buffer; mtpDecodeEnd records the end state
            st.gpuResident = gB; st.gpuResidentDepth = depth; st.batches = 0; st.noopRounds = 0; st.overshootTokens = 0; st.kHist = new Array(wide + 1).fill(0); if (auto) st.autoK = new Array(autoMax + 1).fill(0);
            st.encodeMs = 0; st.waitMs = 0; st.drainMs = 0;
            const init = new Uint32Array(16);
            init[SPEC.POS] = this.pos; init[SPEC.PAR] = this.convPar; init[SPEC.LAST] = last; init[SPEC.FEAT] = 0; // featBuf row 0: the prefill's last column
            this.device.queue.writeBuffer(g.spec, 0, init);
            for (const x of gs) this.device.queue.writeBuffer(x.dyn, 6 * 4, new Uint32Array([this.ropeOff])); // proU word 6 (slot 0); word 2 is spec-begin's
            if (this.deltaPos !== this.pos) throw Error(`decoder: the DeltaNet state holds ${this.deltaPos} tokens but the write position is ${this.pos}`);
            type Batch = { g: GresState; R: number; rb: GPUBuffer; read: Promise<void>; expect: number };
            const pending: Batch[] = [];
            const parGen = this.convPar;
            let posUpper = this.pos, parNext = this.convPar, expectTok = 0, liveRounds = 0, liveTotal = 0, noopTotal = 0;
            const perRound = () => (liveRounds ? Math.max(1, st.tokens / liveRounds) : 1.5);
            // Guided draft rows read the logits of the last kept column (FEAT); before the first round that is the prefill's last column.
            let seedRows = useMtp && !!this.mtp!.guide;
            const submit = (R: number) => {
              const t0 = performance.now(), prev = g;
              if (auto) g = gs[auto.next() - 1];
              const C = g.K + 1;
              if (posUpper + R * C + 2 >= this.maxContext) throw Error('context full');
              // Column t of a round at position p reads rows 0..p + t; the furthest row this batch can reach is posUpper + R * C - 1.
              const chunks = Math.ceil((posUpper + R * C) / this.attnChunk);
              for (const gr of g.attnGrids) gr[0] = chunks;
              // Out count and round counter only: the end flag carries over, so a batch queued behind an end token does nothing.
              this.device.queue.writeBuffer(g.spec, SPEC.OUTN * 4, new Uint32Array([0]));
              this.device.queue.writeBuffer(g.spec, SPEC.ROUND * 4, new Uint32Array([0]));
              const e = this.device.createCommandEncoder({ label: 'spec-batch' });
              // another K continues from the last batch's control block (all but the out count and round counter, written above)
              if (prev !== g) { e.copyBufferToBuffer(prev.spec, 0, g.spec, 0, SPEC.OUTN * 4); e.copyBufferToBuffer(prev.spec, SPEC.EOS * 4, g.spec, SPEC.EOS * 4, 4); }
              if (seedRows) { e.copyBufferToBuffer(this.bufs.logits, 0, this.vfy!.logits, 0, this.cfg.vocab * 4); seedRows = false; }
              const pass = e.beginComputePass({ label: 'spec-batch' });
              for (let r = 0; r < R; r++) this.encodeGresRound(pass, g, parNext ^ (r & 1));
              pass.end();
              const rb = g.reads[g.readNext++ % g.reads.length];
              e.copyBufferToBuffer(g.spec, 0, rb, 0, SPEC.WORDS * 4);
              this.device.queue.submit([e.finish()]);
              this.uniUsed = 0;
              const expect = R * perRound();
              pending.push({ g, R, rb, read: this.mapReadGuarded(rb, 'speculative decode', undefined, undefined, R * C), expect });
              posUpper += R * C; parNext ^= R & 1; expectTok += expect;
              st.encodeMs! += performance.now() - t0;
            };
            /** Read the oldest batch and move the engine to the state it left: position, the ids at the positions it fed, the conv parity. */
            const take = async () => {
              const b = pending.shift()!;
              const t0 = performance.now();
              await b.read;
              const w = new Uint32Array(b.rb.getMappedRange().slice(0)); b.rb.unmap();
              st.waitMs! += performance.now() - t0;
              expectTok -= b.expect;
              const r = specReadBatch(b.g.cfg, w, b.R), K = b.g.K, C = K + 1;
              const pos0 = this.pos;
              if (r.pos - pos0 !== r.all.length) throw Error(`decoder: GPU-resident batch moved ${r.pos - pos0} positions for ${r.all.length} tokens`);
              // Reclaim unused upper-bound budget from rejected drafts and empty rounds so posUpper tracks real position plus queued batches.
              posUpper -= b.R * C - (r.pos - pos0);
              for (const t of r.all) {
                if (t === ARGMAX_NAN_SENTINEL) throw nanOutputError('speculative decode', `argmax detected NaN logits (sentinel 0x${t.toString(16)})`);
              }
              // Every round fed [lastTok, accepted drafts]: k tokens at the next k positions, i.e. [last, ...all] without its final token.
              const seq = [last, ...r.all];
              this.pos = r.pos; this.markPos();
              for (let i = 0; i < r.pos - pos0; i++) this.cached[pos0 + i] = seq[i];
              if (r.all.length) last = r.all[r.all.length - 1];
              liveTotal += r.live; noopTotal += r.noop;
              this.convPar = parGen ^ (liveTotal & 1); this.deltaPos = this.pos; this.deltaZero = false;
              // Empty rounds after EOS set VPREP.T = 0 in spec-begin, so delta-prep-guard skips writing cout and leaves the live conv ring intact.
              st.batches!++; st.noopRounds! += r.noop;
              for (const k of r.roundK) {
                if (k === 0) continue;
                st.passes++; st.eaglePasses++; st.eagleDrafted += K; st.eagleAccepted += k - 1; st.byC[C]++; st.accByC[C] += k - 1; st.kHist![k]++; if (auto) { auto.record(K, k - 1); st.autoK![K]++; }
                neural!.onOutcome(K, k - 1);
              }
              return r;
            };
            const nextR = () => Math.max(1, Math.min(gB, Math.ceil((n - out.length - expectTok) / perRound())));
            let loopErr = false;
            try {
              submit(nextR());
              let done = false;
              while (pending.length && !done) {
                if (depth === 2 && pending.length < 2 && n - out.length - expectTok > 0 && posUpper + gB * wide + 2 < this.maxContext) submit(nextR());
                const r = await take();
                liveRounds += r.live;
                for (const t of r.tokens) {
                  if (out.length >= n) { st.overshootTokens!++; continue; }
                  out.push(t); st.tokens++;
                  yield { token: t, text: textOf() };
                  if (jsonClosed) { this.lastStopReason = 'json'; done = true; break; }
                  if (loopCut) { this.lastStopReason = 'loop'; done = true; break; }
                }
                if (done) break;
                if (r.eos || out.length >= n) { done = true; break; }
                if (!pending.length) submit(nextR());
              }
              if (!done) throw Error('decoder: GPU-resident loop ended without a stop');
              if (!jsonClosed && !loopCut) this.lastStopReason = this.tok.eosIds.includes(out[out.length - 1]) ? 'eos' : 'length';
            } catch (err) {
              loopErr = true;
              throw err;
            } finally {
              if (loopErr) {
                // Unmap queued readbacks quietly so cleanup never replaces the real error (e.g. NAN_OUTPUT, DEVICE_LOST, GPU_TIMEOUT).
                for (const b of pending) await b.read.then(() => { try { b.rb.unmap(); } catch {} }).catch(() => {});
                this.deltaPos = -1;
                if (useMtp) this.mtpTrack.invalidate();
              } else {
                // Drain what is still queued (past the end token: no-op rounds; past maxNewTokens: real greedy rounds) so the state is consistent.
                const t0 = performance.now();
                while (pending.length) { const r = await take(); liveRounds += r.live; st.overshootTokens! += r.all.length; }
                st.drainMs! += performance.now() - t0;
                if (useMtp) this.mtpDecodeEnd(g, noopTotal, promptIds);
              }
            }
            return;
          }
          const hist = ids.slice(); hist.push(last);
          while (out.length < n && !this.tok.eosIds.includes(last)) {
            const room = n - out.length - 1;
            let d: number[] = [], fromLookup = false;
            if (lookupMax > 0 && room > 0) { const lk = this.lookupN(hist, lookupMax, 6); if (lk.n >= 2 && lk.d.length) { d = lk.d; fromLookup = true; } }
            if (!fromLookup && room > 0) {
              const t0 = performance.now();
              d = await neural.propose(hist, Math.min(K, room));
              st.draftMs += performance.now() - t0;
              const cut = d.findIndex((t) => t >= V);
              if (cut >= 0) d = d.slice(0, cut);
            }
            d = d.slice(0, room);
            const t1 = performance.now();
            const v = await this.verifyDraftTokens(last, d);
            st.verifyMs += performance.now() - t1;
            st.passes++; st.byC[d.length + 1]++; st.accByC[d.length + 1] += v.accepted;
            if (fromLookup) { st.lookupPasses++; st.lookupDrafted += d.length; st.lookupAccepted += v.accepted; }
            else { st.eaglePasses++; st.eagleDrafted += d.length; st.eagleAccepted += v.accepted; if (d.length) neural.onOutcome(d.length, v.accepted); }
            neural.setTargetFeature(this.featBuf!, (v.tokens.length - 1) * hid * 4);
            for (const t of v.tokens) {
              last = t;
              out.push(last); hist.push(last); st.tokens++;
              yield { token: last, text: textOf() };
              if (jsonClosed) { this.lastStopReason = 'json'; return; }
              if (loopCut) { this.lastStopReason = 'loop'; return; }
              if (this.tok.eosIds.includes(last) || out.length >= n) break;
            }
          }
          this.lastStopReason = this.tok.eosIds.includes(last) ? 'eos' : 'length';
          return;
        } catch (err) {
          neuralErr = true;
          throw err;
        } finally {
          if (token0Ok && !neuralErr && prefilled && deferMtp && this.mtpFill) {
            try { flushDeferredMtp(); } catch { this.mtpTrack.invalidate(); this.mtpFill = null; }
          }
          this.featOn = false;
          if (useMtp && this.mtp?.gguf && st.eagleDrafted >= GGUF_MTP_GATE_MIN_DRAFTS) {
            const g = this.mtpAccGate.get(mtpGateKey);
            if (g) g.rate = st.eagleAccepted / st.eagleDrafted; else this.mtpAccGate.set(mtpGateKey, { rate: st.eagleAccepted / st.eagleDrafted, gated: 0 });
          }
        }
      }
      if (draft > 0) {
        // Prompt-lookup drafting with exact greedy verify. Each pass feeds [last, d1..dk]; column i's
        // argmax is the greedy token after its input, bit-identical to a single decode step at that
        // position (kernels/gemvMulti.ts), so d_i is accepted iff it equals column i-1's argmax and the
        // output equals plain greedy. K/V of rejected positions is overwritten before it is ever read;
        // a DeltaNet state is rewound by verifyDraftTokens (snapshot, then replay of the kept columns).
        const st = { passes: 0, drafted: 0, accepted: 0, tokens: 0, rollbacks: 0, plain: 0, restarts: 0, verifyMs: 0, byC: new Array(draft + 2).fill(0), accByC: new Array(draft + 2).fill(0) };
        this.lastStats = st;
        const first = this.submitWithRead(enc, prefillWork);
        prefilled = true;
        this.savePromptPrefix(ids, o); // after the prefill's submit, before any decode row is written
        let last = await first;
        out.push(last); st.tokens++;
        yield { token: last, text: textOf() };
        if (jsonClosed) { this.lastStopReason = 'json'; return; }
        if (loopCut) { this.lastStopReason = 'loop'; return; }
        const hist = ids.slice();
        hist.push(last);
        // Wave 10C (hybrid only): a lookup miss, or a draft the cost model says will not pay, runs the normal two-deep pipelined decode instead
        // of a synchronous one-column pass (the circuit breaker). The cost model is self-calibrating: expected kept tokens of a C-column pass
        // (geometric acceptance p, from decayed accept / reject counts) over its wall time relative to a pipelined step (measured; before two passes of a
        // C are seen, a GGUF engine uses its own calibrateVerify costs and any other engine the M1 Qwen3.5-2B table). Dense g32 models keep the original
        // loop (every pass is a verify, misses included); dense GGUF models take the adaptive loop too (Wave 2A).
        const adaptive = this.hy || this.ggml.size > 0;
        const cal = this.ggml.size ? this.verifyCalibration : null;
        const prior = (C: number) => (cal ? cal.cost[C] : G32_VERIFY_PRIOR[C]);
        const passMs = new Float64Array(draft + 2), passSeen = new Uint32Array(draft + 2);
        let stepMs = 0;
        // acceptance evidence per match length bucket (n = 1, n = 2, n >= 3), Beta priors: a one-token match is weak evidence of a copy
        const accN = [0, 0, 0], rejN = [0, 0, 0], priorA = [1, 1, 2], priorR = [3, 1, 1];
        const bucket = (n: number) => (n >= 3 ? 2 : Math.max(0, n - 1));
        const look = (): { d: number[]; n: number } => (adaptive ? this.lookupN(hist, draft, 6) : { d: this.lookup(hist, draft), n: 3 });
        // Wave 2A, GGUF: a C not yet seen twice is priced at its calibrated cost times the decayed ratio of measured to calibrated cost over the passes run so
        // far (clamped to 1..3; a C's first pass is left out, it can carry a one off stall), so live passes that cost more than calibration (contention,
        // replays of kept columns) stop the loop from trying every untried C before it trusts its measurements.
        let kNum = 0, kDen = 0, kN = 0;
        const kCorr = () => (cal && kN >= 2 ? Math.min(3, Math.max(1, kNum / kDen)) : 1);
        const rel = (C: number) => (stepMs > 0 && passSeen[C] >= 2 ? passMs[C] / stepMs : prior(C) * kCorr());
        const pickC = (dLen: number, n: number): number => {
          if (!adaptive) return dLen + 1;
          const b = bucket(n);
          const p = Math.min(0.98, (accN[b] + priorA[b]) / (accN[b] + rejN[b] + priorA[b] + priorR[b]));
          let best = 1, bestScore = 1; // a pipelined step: one token per step time
          for (let C = 2; C <= dLen + 1; C++) {
            const score = (1 - p ** C) / (1 - p) / rel(C);
            if (score > bestScore) { best = C; bestScore = score; }
          }
          return best;
        };
        let inflight: Promise<number> | null = null;
        let lastRead = 0;
        const stepFrom = (id: number | undefined): Promise<number> => {
          const e = this.device.createCommandEncoder();
          if (id !== undefined) { this.device.queue.writeBuffer(this.bufs.ids, 0, new Uint32Array([id])); }
          this.encodeStep(e);
          if (id !== undefined) this.cached[this.pos - 1] = id;
          return this.submitWithRead(e);
        };
        try {
          while (out.length < n && !this.tok.eosIds.includes(last)) {
            let fresh: number[] = [];
            if (!inflight) {
              const lk = look(), d0 = lk.d.slice(0, n - out.length - 1);
              const C = pickC(d0.length, lk.n);
              if (C > 1 || !adaptive) {
                const d = d0.slice(0, C - 1);
                const t0 = performance.now();
                const v = await this.verifyDraftTokens(last, d);
                const ms = performance.now() - t0;
                if (cal && passSeen[C] > 0) { kNum = 0.8 * kNum + ms / Math.max(1e-6, cal.stepMs); kDen = 0.8 * kDen + cal.cost[C]; kN++; }
                passMs[C] = passSeen[C] ? 0.8 * passMs[C] + 0.2 * ms : ms; passSeen[C]++;
                st.verifyMs += ms; st.byC[C]++; st.accByC[C] += v.accepted;
                st.passes++; st.drafted += d.length;
                st.accepted += v.accepted; if (v.rolledBack) st.rollbacks++;
                const b = bucket(lk.n);
                accN[b] += v.accepted; if (v.accepted < d.length) rejN[b] += 1;
                fresh = v.tokens;
              } else {
                // circuit breaker: plain pipelined decode from `last` until a draft is worth a verify pass again
                inflight = stepFrom(last); lastRead = 0; st.plain++; st.restarts++;
              }
            }
            if (inflight) {
              const next: Promise<number> | null = out.length + 1 < n ? stepFrom(undefined) : null;
              if (next) st.plain++;
              const tok = await inflight;
              const now = performance.now();
              if (lastRead) stepMs = stepMs ? 0.8 * stepMs + 0.2 * (now - lastRead) : now - lastRead;
              lastRead = now;
              inflight = next;
              fresh = [tok];
            }
            for (const t of fresh) {
              last = t;
              out.push(last); hist.push(last); st.tokens++;
              for (let b = 0; b < 3; b++) { accN[b] *= 0.98; rejN[b] *= 0.98; }
              yield { token: last, text: textOf() };
              if (jsonClosed) { this.lastStopReason = 'json'; return; }
              if (loopCut) { this.lastStopReason = 'loop'; return; }
              if (this.tok.eosIds.includes(last) || out.length >= n) break;
            }
            // Leave the pipeline when a draft would pay: the step in flight is a real greedy step, so it is drained (its token kept) first.
            if (inflight && adaptive && !this.tok.eosIds.includes(last) && out.length < n && (() => { const lk = look(); return pickC(lk.d.length, lk.n) > 1; })()) {
              const tok = await inflight; inflight = null;
              last = tok; out.push(last); hist.push(last); st.tokens++;
              yield { token: last, text: textOf() };
              if (jsonClosed) { this.lastStopReason = 'json'; return; }
              if (loopCut) { this.lastStopReason = 'loop'; return; }
            }
          }
        } finally {
          if (inflight) await inflight.catch(() => 0);
        }
        this.lastStopReason = this.tok.eosIds.includes(last) ? 'eos' : 'length';
        return;
      }
      // Two steps in flight: step i+1 is submitted (its input token comes from step i's argmax on the
      // GPU) before step i's id is read back. Stop checks run before submitting the next step, so an early stop costs at most depth - 1 wasted steps.
      // NVIDIA lane: opts.decodeDepth steps in flight (default 2, the shipped loop).
      if (tp) {
        // Teleport loop: at most one step in flight past the token being read, so a span can replace the token after a top-level comma
        // (the step in flight consumed the comma itself; its argmax, the model's guess at the span's first token, is dropped).
        const st = { spans: 0, forced: 0, openTokens: openToks.length, firstTokenAgree: 0 };
        this.lastTeleportStats = st;
        let pendingRead: Promise<number> = firstRead ?? this.submitWithRead(enc, prefillWork);
        prefilled = true;
        this.savePromptPrefix(promptIds, o); // after the prefill's submit, before any decode row is written
        const stepRead = () => { const e = this.device.createCommandEncoder(); this.encodeStep(e); return this.submitWithRead(e); };
        let inflight: Promise<number> | null = openToks.length + 1 < n ? stepRead() : null;
        const used = new Set<number>();
        let firstTok = true;
        try {
          for (;;) {
            const id = await pendingRead;
            if (firstTok) { firstTok = false; for (const t of openToks) { out.push(t); yield { token: t, text: textOf() }; } }
            out.push(id);
            yield { token: id, text: textOf() };
            if (jsonClosed) { this.lastStopReason = 'json'; break; }
            if (loopCut) { this.lastStopReason = 'loop'; break; }
            if (this.tok.eosIds.includes(id)) { this.lastStopReason = 'eos'; break; }
            if (out.length >= n) { this.lastStopReason = 'length'; break; }
            const js = jsonReplyState(lastRaw);
            setMask(!(js.started && js.depth <= 0));
            const k = js.topCommas - 1;
            const span = !js.inString && js.depth === 1 && k >= 0 && !used.has(k) && lastRaw.endsWith(',') ? tp.afterComma?.[k] ?? null : null;
            if (span && span.length > 0 && out.length + span.length < n && inflight) {
              used.add(k);
              const guess = await inflight;
              inflight = null;
              if (guess === span[0]) st.firstTokenAgree++;
              this.device.queue.writeBuffer(this.bufs.ids, 0, new Uint32Array(span));
              const e = this.device.createCommandEncoder();
              this.uniUsed = 0;
              this.encodeHybrid(e, span.length, this.pos, true, { cols: span.length > 1 });
              this.pos += span.length;
              this.markPos();
              pendingRead = this.submitWithRead(e);
              st.spans++; st.forced += span.length;
              for (const t of span) { out.push(t); yield { token: t, text: textOf() }; }
              inflight = out.length + 1 < n ? stepRead() : null;
              continue;
            }
            if (!inflight) { this.lastStopReason = 'length'; break; }
            pendingRead = inflight;
            inflight = out.length + 1 < n ? stepRead() : null;
          }
        } finally {
          if (inflight) await inflight.catch(() => 0);
        }
        return;
      }
      const defaultDepth = !maskOn && isNvidiaAdapter(this.adapterInfo.vendor, this.adapterInfo.device) ? 3 : 2;
      const depth = Math.max(2, Math.min(4, this.opts.decodeDepth ?? defaultDepth));
      const pending: Promise<number>[] = [firstRead ?? this.submitWithRead(enc, prefillWork)];
      prefilled = true;
      this.savePromptPrefix(promptIds, o); // after the prefill's submit, before any decode row is written
      const submitStep = () => { const e = this.device.createCommandEncoder(); this.encodeStep(e); pending.push(this.submitWithRead(e)); };
      for (let k = 1; k < Math.min(depth, n); k++) submitStep();
      try {
        for (let i = 0; i < n; i++) {
          const id = await pending.shift()!;
          out.push(id);
          yield { token: id, text: textOf() };
          if (jsonClosed) { this.lastStopReason = 'json'; break; }
          if (loopCut) { this.lastStopReason = 'loop'; break; }
          if (this.tok.eosIds.includes(id)) { this.lastStopReason = 'eos'; break; }
          if (i === n - 1) { this.lastStopReason = 'length'; break; }
          if (maskOn) { const js = jsonReplyState(lastRaw); setMask(!(js.started && js.depth <= 0)); }
          if (i + depth < n) submitStep();
        }
      } finally {
        await Promise.all(pending.map((p) => p.catch(() => 0)));
      }
    } catch (e) {
      this.cached.length = 0;
      prefilled = false;
      if (useMtp) this.mtpTrack.invalidate();
      throw e;
    } finally {
      this.generating = false;
      this.maskEos = false;
      this.mtpFill = null;
      // Positions 0..ids.length + out.length - 2 hold the prompt and every reply token that was fed back;
      // the last reply token never was. Rows past that (a stop token's wasted step) are not claimed.
      // A pruned prefill compacted the rows after `knownPrefix`: only that prefix is known.
      if (prefilled) {
        if (knownPrefix !== null) { this.cached = promptIds.slice(0, knownPrefix); this.markPos(); }
        else if (!(gresCached && this.cached.length === this.pos && this.pos >= promptIds.length + Math.max(0, out.length - 1))) {
          this.cached = promptIds.concat(out.slice(openToks.length, -1));
          if (!this.hy && this.pos > this.cached.length) this.pos = this.cached.length;
        }
      }
    }
  }

  /**
   * Residual taps, hybrid (Qwen3.5) only. Prefill `ids` without decoding and read back the last prompt token's residual stream after each layer
   * count in `taps` (1..layers; 16 is the state after layers 0..15, before any final norm). Layers from `stopAtLayer` on (default: the largest
   * tap) are skipped for the part of the prompt after the planned snapshot point, so a 16 layer tap costs about 16/24 of a prefill. Prefix
   * reuse, `savePrefixTokens` snapshots and `prefillPrune` work as in generateIds; the part up to a planned snapshot runs every layer so the
   * snapshot stays whole. The live state is left unusable (deeper layers stopped early): the next request restores a snapshot or starts at 0.
   */
  async prefillHidden(ids: number[], o: DecoderPrefixRequest & { taps: number[]; stopAtLayer?: number; prefillPrune?: DecoderGenerateOptions['prefillPrune'] }): Promise<Float32Array[]> {
    if (!this.hy) throw Error('decoder: prefillHidden is wired into the hybrid (Qwen3.5) prefill only');
    if (this.disposed) throw new EngineError('DISPOSED', 'This engine has already been disposed.', 'Create a new engine before generating.');
    if (this.lost) throw deviceLostError(this.lost);
    if (this.generating) throw Error('decoder: generate() is already running on this engine');
    const NL = this.hl.length, hid = this.cfg.hidden, MAX_TAPS = 8;
    const taps = o.taps.map((t) => Math.floor(t));
    if (taps.length === 0 || taps.length > MAX_TAPS || taps.some((t) => !(t >= 1 && t <= NL))) throw Error(`decoder: taps must be 1 to ${MAX_TAPS} layer counts in 1..${NL}`);
    const stopAt = Math.floor(o.stopAtLayer ?? Math.max(...taps));
    if (!(stopAt >= Math.max(...taps) && stopAt <= NL)) throw Error(`decoder: stopAtLayer ${stopAt} must be in max(taps)..${NL}`);
    if (ids.length + 2 >= this.maxContext) throw Error(`context ${ids.length} exceeds ${this.maxContext}`);
    if (!this.tapBufs) {
      const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      this.tapBufs = { taps: this.buf('activation', { label: 'hidden-taps', size: MAX_TAPS * hid * 4, usage: st }), read: this.buf('activation', { label: 'hidden-taps-read', size: MAX_TAPS * hid * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }) };
    }
    const tb = this.tapBufs;
    const tapRows = taps.map((after, row) => ({ after, row }));
    if (!this.prefixCache) this.reset();
    this.lastTeleportStats = null; this.lastPruneStats = null; this.lastStats = null;
    const prune = o.prefillPrune && o.prefillPrune.keep < 1 ? o.prefillPrune : null;
    this.generating = true;
    let submitted = false;
    try {
      this.lastReusedTokens = this.prefixCache ? this.reusePrompt(ids) : 0;
      const prefillWork = Math.max(1, ids.length - this.lastReusedTokens);
      const snap = this.planDeltaSnap(ids, o);
      let enc: GPUCommandEncoder;
      if (prune) enc = (await this.prefillPruned(ids, prune, snap, { stopAt, taps: tapRows })).enc;
      else {
        enc = this.device.createCommandEncoder();
        this.uniUsed = 0;
        enc = this.encodePrefillHybrid(enc, ids.slice(this.pos), this.opts.prefillChunk ? this.opts.prefillChunk : PREFILL_GEMV_COLS, snap, false, { stopAt, fullTo: snap?.at, taps: tapRows });
      }
      const bytes = taps.length * hid * 4;
      enc.copyBufferToBuffer(tb.taps, 0, tb.read, 0, bytes);
      this.device.queue.submit([enc.finish()]);
      this.releaseStaging(enc);
      this.uniUsed = 0;
      submitted = true;
      // The rows before the snapshot point ran every layer, so the snapshot (KV rows below it, the DeltaNet state at it) is whole.
      this.savePromptPrefix(ids, o);
      await this.mapReadGuarded(tb.read, 'prefillHidden', 0, bytes, prefillWork);
      const all = new Float32Array(tb.read.getMappedRange(0, bytes).slice(0));
      tb.read.unmap();
      assertFiniteFloat32(all, 'hidden state scoring');
      return taps.map((_, i) => all.slice(i * hid, (i + 1) * hid));
    } finally {
      this.generating = false;
      if (!submitted) this.discardPendingDelta();
      // Layers past stopAt did not see the uncached part: no live position is reusable. A snapshot restore or a reset comes next.
      this.pos = 0; this.cached.length = 0; this.ropeOff = 0; this.deltaPos = -1; this.deltaZero = false;
      this.mtpTrack.invalidate();
    }
  }

  /** Hybrid (Qwen3.5) models only: score `ids` with a linear or 1-hidden-layer MLP head on one or more layers' last-token residual state, zero decode steps. */
  async scoreHead(ids: number[], head: LinearScoreHead, o: DecoderPrefixRequest & { stopAtLayer?: number; prefillPrune?: DecoderGenerateOptions['prefillPrune'] } = {}): Promise<Record<string, number>> {
    const taps = head.layers ?? [head.layer];
    if (head.dim !== this.cfg.hidden * taps.length) throw Error(`decoder: the score head is for hidden ${head.dim / taps.length}, the model has ${this.cfg.hidden}`);
    const hs = await this.prefillHidden(ids, { ...o, taps, stopAtLayer: o.stopAtLayer ?? head.layer });
    if (hs.length === 1) return applyScoreHead(head, hs[0]);
    const h = new Float32Array(head.dim);
    hs.forEach((x, i) => h.set(x, i * this.cfg.hidden));
    return applyScoreHead(head, h);
  }

  /** Compile every pipeline a real request uses: the GEMM prefill path (> 8 tokens), the GEMV
   * remainder path, and the recorded decode step. */
  // ------------------------------------------------------------------------------------ v0.4: persistent prefix state
  /** The model identity a prefix state is stamped with: EngineOptions.modelFingerprint, else the SHA-256 of the loaded model's header (see ggufFingerprintSource). */
  async modelFingerprint(): Promise<string> {
    if (this.opts.modelFingerprint) return this.opts.modelFingerprint;
    if (!this.modelFpHash) this.modelFpHash = hex(await sha256(new TextEncoder().encode(this.modelFpSrc || `cfg|${JSON.stringify(this.cfg)}`)));
    return this.modelFpHash;
  }

  /** The device tier a prefix state is stamped with: the tier, the adapter's vendor / architecture / device / description and the limits mode. */
  get tierName(): string {
    const a = this.adapterInfo;
    return [a.tier ?? '', a.vendor ?? '', a.architecture ?? '', a.device ?? '', a.description ?? '', `limits=${a.deviceLimits ?? 'adapter'}`].join('|');
  }

  /**
   * SHA-256 over every kernel and option that decides the bits of a prefill on this engine: the WGSL of the DeltaNet, attention, norm, argmax, embed,
   * Hadamard and GGML GEMV / GEMM kernels for this tier and these weight types, plus the chunk and unroll options. A state made by another build is refused.
   */
  async kernelBuildHash(): Promise<string> {
    if (this.kernelHash) return this.kernelHash;
    const f16 = this.hasF16, red = this.reduce;
    const parts: string[] = ['youxai-engine-state/1', JSON.stringify({ tier: this.adapterInfo.tier ?? '', reduce: red, f16, prefillChunk: this.opts.prefillChunk ?? 0,
      attnChunk: this.attnChunk, attnUnroll: this.opts.attnUnroll ?? 4, mergeUnroll: this.opts.mergeUnroll ?? 1, pruneLastLayer: this.opts.pruneLastLayer !== false, gemm: this.gemmBase,
      fastQ2: this.fastQ2, fastF32: this.fastF32, fastWhtSg: this.fastWhtSg, fastNormSg: this.fastNormSg })];
    const add = (name: string, f: () => string) => { try { parts.push(`${name}\n${f()}`); } catch (e) { parts.push(`${name}!${(e as Error).message}`); } };
    if (this.hy) {
      add('delta-prep', () => deltaPrepWgsl()); add('delta-rec', () => deltaRecWgsl(false, false, red)); add('delta-gnorm', () => deltaGnormWgsl(f16));
      add('a256-prologue', () => attn256PrologueWgsl(false, f16)); add('a256-decode', () => attn256DecodeWgsl(this.opts.attnUnroll ?? 4, red, f16)); add('a256-merge', () => attn256MergeWgsl(f16));
      const { BQ, BK } = this.attn256PrefillGeom();
      add(`a256-prefill-${BQ}-${BK}`, () => attn256PrefillWgsl(BQ, red, f16, BK));
    }
    add('cast-norm', () => CAST_F16_WGSL(true, f16, red === 'subgroup' && this.fastNormSg)); add('argmax', () => ARGMAX_PARTIAL_WGSL + ARGMAX_FINAL_WGSL);
    const types = new Set<number>();
    const mixedPairs = new Map<string, [number, number]>();
    for (const g of this.ggml.values()) {
      if (g.kind === 'mat') types.add(g.m.type);
      else if (g.kind === 'qkv3') g.parts.forEach((m) => types.add(m.type));
      else {
        types.add(g.gate.type); types.add(g.up.type);
        if (g.gate.type !== g.up.type) mixedPairs.set(`${g.gate.type}:${g.up.type}`, [g.gate.type, g.up.type]);
      }
    }
    for (const t of [...types].sort((a, b) => a - b)) {
      add(`embed-${t}`, () => ggmlEmbedWgsl(t));
      for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
        const o = this.ggmlGemvOpts(t, mode, 1, mode === 'swiglu');
        add(`gemv-${t}-${mode}`, () => ggmlGemvWgsl(o));
        if (mode !== 'swiglu' && this.fastF32 && t === GGML.F32) add(`gemv-${t}-${mode}-f32f`, () => ggmlGemvWgsl({ ...o, fastF32: true }));
        if (mode !== 'swiglu' && this.fastQ2 && isTwoBitGpuType(t)) {
          add(`gemv-${t}-${mode}-q2sk`, () => ggmlGemvWgsl({ ...o, q2SplitK: true }));
          add(`gemv-${t}-${mode}-q2fc1`, () => ggmlGemvWgsl({ ...o, q2FastC1: true }));
        }
        if (this.useGgmlBlk(t)) {
          add(`gemm-blk-full-${t}-${mode}`, () => ggmlBlkWgsl({ ...GGML_BLK_FULL, type: t, mode, xf16: true, out16: mode === 'swiglu' }));
          add(`gemm-blk-short-${t}-${mode}`, () => ggmlBlkWgsl({ ...GGML_BLK_SHORT, type: t, mode, xf16: true, out16: mode === 'swiglu' }));
        } else {
          add(`gemm-${t}-${mode}`, () => ggmlGemmWgsl({ type: t, mode, xf16: f16, out16: mode === 'swiglu' && f16 }));
          const short = ggmlGemmShort(f16, 32);
          if (short) add(`gemm-short-${t}-${mode}`, () => ggmlGemmWgsl({ type: t, mode, xf16: f16, out16: mode === 'swiglu' && f16, short }));
        }
      }
    }
    for (const key of [...mixedPairs.keys()].sort()) {
      const [t1, t2] = mixedPairs.get(key)!;
      add(`gemv-${t1}+${t2}-swiglu`, () => ggmlGemvWgsl(this.ggmlGemvOpts(t1, 'swiglu', 1, true, t2)));
      if (this.useGgmlBlk(t1, t2)) {
        add(`gemm-blk-full-${t1}+${t2}-swiglu`, () => ggmlBlkWgsl({ ...GGML_BLK_FULL, type: t1, type2: t2, mode: 'swiglu', xf16: true, out16: true }));
        add(`gemm-blk-short-${t1}+${t2}-swiglu`, () => ggmlBlkWgsl({ ...GGML_BLK_SHORT, type: t1, type2: t2, mode: 'swiglu', xf16: true, out16: true }));
      } else {
        add(`gemm-${t1}+${t2}-swiglu`, () => ggmlGemmWgsl({ type: t1, type2: t2, mode: 'swiglu', xf16: f16, out16: f16 }));
        const short = ggmlGemmShort(f16, 32);
        if (short) add(`gemm-short-${t1}+${t2}-swiglu`, () => ggmlGemmWgsl({ type: t1, type2: t2, mode: 'swiglu', xf16: f16, out16: f16, short }));
      }
    }
    if (this.hdmd) add('hadamard', () => hadamardWgsl({ block: this.hdmd!.meta.blockSize, xf16: f16, perm: false, sg: red === 'subgroup' && this.fastWhtSg }));
    this.kernelHash = hex(await sha256(new TextEncoder().encode(parts.join('\n\u0000\n'))));
    return this.kernelHash;
  }

  /** The payload layout of this engine's prefix states (hybrid models only): its full-attention and DeltaNet layers and their row and state sizes. */
  prefixStateLayout(): PrefixStateLayout {
    if (!this.hy) throw new PrefixStateError('UNSUPPORTED', 'prefix states are wired for the hybrid (Qwen3.5) engine only');
    const c = this.cfg, { state, conv } = deltaLayerStateBytes(c);
    return { attnLayers: kvLayersOf(c), deltaLayers: c.hybrid!.layerTypes.flatMap((t, i) => (t === 'delta' ? [i] : [])), kvHeads: c.kvHeads, headDim: c.headDim, kvElemBytes: 2, stateBytes: state, convBytes: conv };
  }

  /** Throws unless a prefix state / batched operation can start now (a live hybrid engine, nothing generating). */
  private assertStateOp(what: string): void {
    if (this.disposed) throw new EngineError('DISPOSED', 'This engine has already been disposed.', 'Create a new engine before generating.');
    if (this.lost) throw deviceLostError(this.lost);
    if (this.generating) throw Error(`decoder: ${what}() cannot run while generate() is active`);
    if (!this.hy) throw new PrefixStateError('UNSUPPORTED', `${what}() is wired for the hybrid (Qwen3.5) engine only`);
  }

  /** The prefix cache slot that holds exactly `ids` under the active adapter with its recurrent half, or null. */
  private exactSlot(ids: readonly number[]): number | null {
    const pc = this.prefixCache;
    if (!pc || !ids.length) return null;
    const m = pc.matchPrefix(ids, { peek: true, leaveTokens: 0, minPrefixTokens: 1, scope: this.activeLora ?? undefined });
    return m && m.wholeSlot && m.reuseTokens === ids.length && this.deltaSnaps.has(m.slotId) ? m.slotId : null;
  }

  /**
   * Make the live state hold exactly `ids` (rows 0..n-1, the DeltaNet state after them) under the active adapter: already there ('live'), restored from an
   * exact prefix slot ('slot'), or prefilled ('prefill', which also saves the slot unless savePrefix is false). Submits its GPU work; never decodes.
   */
  private async ensureLive(ids: readonly number[], o: DecoderPrefixRequest, meta?: { explicit?: boolean; warmed?: boolean }): Promise<'live' | 'slot' | 'prefill'> {
    const n = ids.length;
    if (n === 0) throw Error('decoder: an empty prefix');
    if (n >= this.maxContext) throw Error(`context ${n} exceeds ${this.maxContext}`);
    const live = this.liveTokens();
    let k = 0;
    while (k < live.length && k < n && live[k] === ids[k]) k++;
    if (k === n && this.pos === n && this.deltaPos === n && this.ropeOff === 0) return 'live';
    const slot = this.exactSlot(ids), pc = this.prefixCache;
    if (slot !== null && pc) {
      pc.matchPrefix(ids, { leaveTokens: 0, minPrefixTokens: 1, scope: this.activeLora ?? undefined }); // counts the hit, refreshes recency
      const r = pc.restorePrefix(slot, undefined, n);
      this.restoreDeltaState(slot);
      this.discardPendingDelta(); this.mtpTrack.invalidate();
      this.ropeOff = 0; this.pos = r.restored; this.deltaPos = r.restored; this.cached = r.tokens.slice();
      return 'slot';
    }
    // The hybrid prompt prefill trusts the live rows it keeps: keep them only when they are this prefix's and the recurrent state sits right there.
    if (!(k === this.pos && this.deltaPos === this.pos && this.ropeOff === 0 && k < n)) this.reset();
    await this.prefillPromptHybrid(ids, o, meta);
    this.mtpTrack.invalidate();
    return 'prefill';
  }

  /** Save the live state (exactly `ids`) as a prefix slot of the active adapter, unless one already holds it. Returns the slot id or null. */
  private saveLiveSlot(ids: readonly number[], o: DecoderPrefixRequest, meta?: { explicit?: boolean; warmed?: boolean }): number | null {
    if (!this.prefixCache || o.savePrefix === false) return null;
    const have = this.exactSlot(ids);
    const tag = o.prefixCacheTag ?? o.tag;
    const pinned = o.pinPrefix ?? o.pinned;
    if (have !== null) {
      if ((pinned !== undefined || tag !== undefined || meta?.warmed) && typeof this.prefixCache.updateSlot === 'function') {
        this.prefixCache.updateSlot(have, {
          ...(pinned !== undefined ? { pinned } : {}),
          ...(tag !== undefined ? { tag } : {}),
          ...(meta?.warmed ? { warmed: true } : {}),
        });
      }
      return have;
    }
    const n = ids.length;
    if (n !== this.deltaPos || n !== this.pos || n < this.prefixMinTokens) return null;
    this.discardPendingDelta();
    // saveLiveSlot is called by explicit state operations (warm, importPrefix, exportPrefix): always admit when space or unpinned LRU exists.
    const saveOpts = this.promptSaveOptions(o, { ...meta, explicit: true });
    if (typeof this.prefixCache.canSave === 'function') {
      const check = this.prefixCache.canSave(ids, saveOpts);
      if (!check.canSave) return this.exactSlot(ids);
    }
    const buf = this.buf('prefix', { label: 'delta-snapshot', size: hybridSnapshotStateBytes(this.cfg), usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder({ label: 'delta-state save' });
    this.encodeDeltaCopy(enc, buf, false);
    this.device.queue.submit([enc.finish()]);
    this.pendingDelta = { at: n, buf };
    const res = this.saveTokens(ids, saveOpts);
    this.finishDeltaSnap(res);
    return res && res.saved ? res.slotId : this.exactSlot(ids);
  }

  /**
   * Prefill `input` (token ids, or text encoded as is) once and keep it: the live state holds it afterwards and, with the prefix cache on, an exact slot of the
   * active adapter does too (pinned with pinPrefix), so generate / generateMany / exportPrefix reuse it without prefilling again.
   */
  async warm(input: readonly number[] | string, o: DecoderPrefixRequest = {}): Promise<{ tokens: number; ids: number[]; slotId: number | null; source: 'live' | 'slot' | 'prefill'; ms: number }> {
    this.assertStateOp('warm');
    const ids = typeof input === 'string' ? this.tok.encode(input) : Array.from(input);
    const t0 = performance.now();
    this.generating = true;
    try {
      const warmMeta = { explicit: true, warmed: true };
      const source = await this.ensureLive(ids, o, warmMeta);
      const slotId = source === 'prefill' ? this.exactSlot(ids) ?? this.saveLiveSlot(ids, o, warmMeta) : this.saveLiveSlot(ids, o, warmMeta);
      await this.device.queue.onSubmittedWorkDone();
      return { tokens: ids.length, ids, slotId, source, ms: performance.now() - t0 };
    } catch (e) { this.cached.length = 0; throw e; } finally { this.generating = false; }
  }

  /** Where one payload part lives in the live state. Conv rings: the current one (`conv[convPar]`). */
  private livePart(p: { kind: 'k' | 'v' | 'state' | 'conv'; layer: number; head: number }): { buf: GPUBuffer; off: number } {
    const L = this.hl[p.layer];
    if (p.kind === 'k' || p.kind === 'v') {
      if (L.kind !== 'attn') throw new PrefixStateError('LAYOUT_MISMATCH', `layer ${p.layer} is not a full-attention layer`);
      return { buf: p.kind === 'k' ? L.k : L.v, off: p.head * this.maxContext * this.cfg.headDim * 2 };
    }
    if (L.kind !== 'delta') throw new PrefixStateError('LAYOUT_MISMATCH', `layer ${p.layer} is not a DeltaNet layer`);
    return p.kind === 'state' ? { buf: L.S, off: 0 } : { buf: L.conv[this.convPar], off: 0 };
  }

  /**
   * Export a prefix's exact sequence state: the K / V rows 0..n-1 of every full-attention layer, every DeltaNet recurrent state and conv ring, read back from
   * the GPU into a self-describing blob (prefixState.ts) stamped with SHA-256(model, tier, kernel build, token ids, adapter). `slotOrIds`: a prefix slot id,
   * the prefix's token ids or text (made live first, prefilled if no slot holds it), or nothing for the live state as it is.
   */
  async exportPrefix(slotOrIds?: number | readonly number[] | string, o: DecoderPrefixRequest = {}): Promise<Uint8Array> {
    this.assertStateOp('exportPrefix');
    this.generating = true;
    try {
      let ids: number[];
      if (slotOrIds === undefined) {
        ids = this.liveTokens();
        if (!ids.length || ids.length !== this.pos || this.deltaPos !== this.pos || this.ropeOff !== 0) throw new PrefixStateError('UNSUPPORTED', 'the live state is not a whole known prefix; pass the prefix ids or a slot id');
      } else if (typeof slotOrIds === 'number') {
        const toks = this.prefixCache?.slotTokens(slotOrIds);
        if (!toks) throw new PrefixStateError('UNSUPPORTED', `no prefix slot ${slotOrIds}`);
        ids = toks.slice();
        if (this.exactSlot(ids) !== slotOrIds) throw new PrefixStateError('ADAPTER_MISMATCH', `prefix slot ${slotOrIds} belongs to another adapter or has no recurrent state`);
        await this.ensureLive(ids, { ...o, savePrefix: false });
      } else {
        ids = typeof slotOrIds === 'string' ? this.tok.encode(slotOrIds) : Array.from(slotOrIds);
        await this.ensureLive(ids, o);
      }
      const layout = this.prefixStateLayout(), n = ids.length;
      const payload = new Uint8Array(prefixPayloadBytes(layout, n));
      const parts = prefixPayloadParts(layout, n);
      const CH = Math.min(64 << 20, this.device.limits.maxBufferSize);
      for (let i = 0; i < parts.length;) {
        const batch: { buf: GPUBuffer; src: number; at: number; off: number; bytes: number }[] = [];
        let size = 0;
        while (i < parts.length && (batch.length === 0 || size + parts[i].bytes <= CH)) {
          const p = parts[i++], lp = this.livePart(p);
          batch.push({ buf: lp.buf, src: lp.off, at: size, off: p.off, bytes: p.bytes }); size += p.bytes;
        }
        const st = this.device.createBuffer({ label: 'prefix-export', size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        try {
          const enc = this.device.createCommandEncoder({ label: 'prefix-export' });
          for (const b of batch) enc.copyBufferToBuffer(b.buf, b.src, st, b.at, b.bytes);
          this.device.queue.submit([enc.finish()]);
          await st.mapAsync(GPUMapMode.READ);
          const m = new Uint8Array(st.getMappedRange());
          for (const b of batch) payload.set(m.subarray(b.at, b.at + b.bytes), b.off);
          st.unmap();
        } finally { st.destroy(); }
      }
      return await encodePrefixState({ modelFingerprint: await this.modelFingerprint(), tier: this.tierName, kernelBuildHash: await this.kernelBuildHash(), loraId: this.activeLora, layout, createdAt: new Date().toISOString() }, ids, payload);
    } finally { this.generating = false; }
  }

  /**
   * Load a blob made by exportPrefix into the live state: framing, bounds, model, tier, kernel build, adapter, layout, fingerprint and payload SHA-256 are
   * checked first (a PrefixStateError names the mismatch and nothing is written), then every part goes straight to its GPU buffer with queue.writeBuffer.
   * The prefix is then live (a following generate / generateMany prefills only what comes after it) and, unless savePrefix is false, an exact slot.
   */
  async importPrefix(blob: Uint8Array, o: DecoderPrefixRequest & { verifyPayload?: boolean } = {}): Promise<{ tokens: number; ids: number[]; slotId: number | null; ms: number; bytes: number }> {
    this.assertStateOp('importPrefix');
    const t0 = performance.now();
    const d = decodePrefixState(blob);
    const layout = this.prefixStateLayout();
    await validatePrefixState(d, { modelFingerprint: await this.modelFingerprint(), tier: this.tierName, kernelBuildHash: await this.kernelBuildHash(), loraId: this.activeLora, layout, maxContext: this.maxContext },
      { checkPayloadHash: o.verifyPayload !== false });
    for (const id of d.ids) if (!(id < this.cfg.vocab)) throw new PrefixStateError('BOUNDS', `token id ${id} is outside the vocabulary (${this.cfg.vocab})`);
    this.generating = true;
    try {
      this.discardPendingDelta(); this.mtpTrack.invalidate();
      this.convPar = 0;
      for (const p of prefixPayloadParts(layout, d.ids.length)) {
        const lp = this.livePart(p);
        this.device.queue.writeBuffer(lp.buf, lp.off, d.payload, p.off, p.bytes);
      }
      const n = d.ids.length;
      this.pos = n; this.deltaPos = n; this.deltaZero = false; this.ropeOff = 0; this.cached = d.ids.slice();
      const slotId = this.saveLiveSlot(d.ids, o);
      await this.device.queue.onSubmittedWorkDone();
      return { tokens: n, ids: d.ids, slotId, ms: performance.now() - t0, bytes: blob.length };
    } catch (e) { this.cached.length = 0; this.pos = 0; this.deltaPos = 0; throw e; } finally { this.generating = false; }
  }

  // ------------------------------------------------------------------------------------ v0.4: generateMany (multi-stream batched decode)
  /** Free the stream slots and the batched step recordings (generateMany allocates them again on demand). */
  releaseStreams(): void {
    const g = this.gm;
    this.gmRec.clear();
    if (!g) return;
    this.gm = null;
    for (const b of g.owned) { this.vram.sub(b.cat, b.b.size); b.b.destroy(); }
    for (const b of g.uni) { this.vram.sub('activation', b.size); b.destroy(); }
  }
  private dropBatchRecordings(): void {
    this.gmRec.clear();
    const g = this.gm;
    if (g) { for (const b of g.uni) { this.vram.sub('activation', b.size); b.destroy(); } g.uni.length = 0; }
  }

  /** Stream slots for `n` streams of up to `ctx` positions (kept and grown, never shrunk, until releaseStreams). */
  private ensureStreams(n: number, ctx: number): StreamSet {
    ctx = Math.ceil(ctx / this.attnChunk) * this.attnChunk;
    const g = this.gm;
    if (g && g.n >= n && g.ctx >= ctx) return g;
    n = Math.max(n, g?.n ?? 0); ctx = Math.max(ctx, g?.ctx ?? 0);
    this.releaseStreams();
    const c = this.cfg, plan = generateManyBufferPlan(c, n, ctx, this.attnChunk, this.hasF16 ? 2 : 4);
    const L = this.device.limits, maxBind = Math.min(L.maxStorageBufferBindingSize, L.maxBufferSize);
    const { chunks, psPad } = plan;
    if (n * Math.max(psPad, a256QkvRows(c.heads, c.kvHeads)) * 4 > this.bufs.proj.size || n > this.maxCols) throw Error(`decoder: generateMany needs ${n} columns of projection scratch; this engine holds ${this.maxCols}`);
    const owned: StreamSet['owned'] = [];
    const SU = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const mk = (label: string, size: number, cat: DecoderVramCategory = 'kv', usage = SU) => {
      if (size > maxBind) throw Error(`decoder: generateMany ${label} needs ${size} B, over this device's ${maxBind} B binding limit; use fewer streams or shorter replies`);
      const b = this.buf(cat, { label, size: Math.max(16, Math.ceil(size / 16) * 16), usage });
      owned.push({ b, cat });
      return b;
    };
    const S: GPUBuffer[] = [], ring: [GPUBuffer, GPUBuffer][] = [], K: GPUBuffer[] = [], V: GPUBuffer[] = [], pl = plan.perLayer, sh = plan.shared;
    for (const [li, Lw] of this.hl.entries()) {
      if (Lw.kind === 'delta') { S.push(mk(`gm-S-${li}`, pl.deltaState)); ring.push([mk(`gm-ring0-${li}`, pl.deltaRing), mk(`gm-ring1-${li}`, pl.deltaRing)]); }
      else { K.push(mk(`gm-K-${li}`, pl.attnK)); V.push(mk(`gm-V-${li}`, pl.attnV)); }
    }
    const ss: StreamSet = {
      n, ctx, chunks, psPad, S, ring, K, V,
      part: mk('gm-part', sh.part, 'activation'),
      logits: mk('gm-logits', sh.logits, 'activation'),
      cmap: mk('gm-cmap', sh.cmap, 'activation'),
      fork: mk('gm-fork', sh.fork, 'activation'),
      first: mk('gm-first', sh.first, 'activation'),
      reads: Array.from({ length: 8 }, (_, i) => mk(`gm-read-${i}`, 4 * MS_MAX_COLS, 'activation', GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)),
      readNext: 0, owned, uni: [], bytes: 0,
    };
    for (const o of owned) ss.bytes += o.b.size;
    this.gm = ss;
    return ss;
  }

  /** Columns per trunk GEMV dispatch of the batched step (generateMany colGroup). */
  private gmGroup = 4;
  /** v0.4 Wave 2 batched fork, forkTile 'solo': while set, every prefill GEMM takes this tile class (and the LoRA passes this token tile) whatever its T: the
   *  class a solo n-token suffix prefill takes, so a column of a T-column fork pass runs the same kernel text as its solo prefill. */
  private forkTiles: { short: boolean; tm: number } | null = null;

  /** The batched fork plan of one adapter's streams (null cap: this engine forks one stream at a time). */
  private forkPlan(order: readonly number[], lens: readonly number[], on: boolean, soloTiles = false): { packs: ForkPack[]; solo: number[] } {
    const c = this.cfg, step = this.opts.prefillChunk;
    if (!on || !step || !c.hybrid || this.hl[this.hl.length - 1] === undefined) return { packs: [], solo: order.slice() };
    const H = c.hybrid.deltaHeads, Hk = c.hybrid.keyHeads ?? H, qd = c.heads * c.headDim, actB = this.hasF16 ? 2 : 4;
    const al = this.device.limits.minStorageBufferOffsetAlignment ?? 256;
    // The last column of every stream is read at any column (the pruned last layer and the head), so these strides must be aligned at every column.
    if ((c.hidden * 4) % al || (qd * 4) % al) return { packs: [], solo: order.slice() };
    const align = forkColumnAlign([deltaProjStride(H, Hk) * 4, a256QkvRows(c.heads, c.kvHeads) * 4, H * 128 * actB, qd * actB, qd * 4], al);
    let cap = Math.min(step, this.maxCols);
    if (this.isPortableTier) cap = Math.min(cap, this.portableSubmitChunk());
    return planForkPacks(order, lens, { cap, align, classOf: soloTiles ? (n) => `${ggmlGemmShort(this.hasF16, n) ? 's' : 'l'}${loraTm(n)}` : () => '' });
  }

  /**
   * v0.4 Wave 2 batched fork: ONE prefill pass over the suffixes of several streams of the active adapter, laid side by side as the columns of one chunk
   * (stream j at columns [col_j, col_j + n_j)). Every trunk matmul is one GEMM over all T columns. Each GEMM output is one f32 chain over K in the same order
   * whatever the tile height (gguf/gemm.ts: a column only adds which tokens a workgroup owns), so a column gives its solo prefill's bits with the T-column
   * tile too (measured on Apple M1, full limits and floor); `soloTiles` (generateMany forkTile 'solo') forces the tile class a solo n_j-token prefill
   * takes instead, so every column also runs the very same kernel text. The DeltaNet conv / recurrence / gated norm and the attention run per
   * stream over its own columns with the single-stream prefill kernels: they read the live prefix state (conv ring, K / V rows 0..P-1 copied into the slot
   * first, the recurrent state copied into the slot first) and write straight into the stream's slot (its conv ring, its state, its K / V rows from P on).
   * The live state is never written, so the streams need no restore copy between them. Then, per stream, the pruned last layer and the head on its last
   * column (exactly the solo prefill's pruned final chunk) and its first reply token into ss.first.
   */
  private encodeForkPack(enc: GPUCommandEncoder, ss: StreamSet, P: number, pk: ForkPack, suffix: (s: number) => readonly number[], slotOf: readonly number[], soloTiles = false): GPUCommandEncoder {
    const c = this.cfg, B = this.bufs, H = c.hybrid!.deltaHeads, Hk = c.hybrid!.keyHeads ?? H, T = pk.T;
    const qd = c.heads * c.headDim, qkvRows = a256QkvRows(c.heads, c.kvHeads), projRows = deltaProjStride(H, Hk), actB = this.hasF16 ? 2 : 4;
    const row = c.headDim * 2, { state, conv } = deltaLayerStateBytes(c), kvSlot = c.kvHeads * ss.ctx * row;
    const nAttn = this.hl.filter((L) => L.kind === 'attn').length;
    // 1. every slot starts from the live prefix: K / V rows 0..P-1 of each attention layer and each DeltaNet state (the prep kernel reads the live conv ring).
    for (const it of pk.items) {
      const slot = slotOf[it.stream];
      let ai = 0, di = 0;
      for (const L of this.hl) {
        if (L.kind === 'attn') {
          if (P > 0) for (let h = 0; h < c.kvHeads; h++) {
            const src = h * this.maxContext * row, dst = (slot * c.kvHeads + h) * ss.ctx * row;
            enc.copyBufferToBuffer(L.k, src, ss.K[ai], dst, P * row);
            enc.copyBufferToBuffer(L.v, src, ss.V[ai], dst, P * row);
          }
          ai++;
        } else { enc.copyBufferToBuffer(L.S, 0, ss.S[di], slot * state, state); di++; }
      }
    }
    const tok = new Array<number>(T).fill(0);
    for (const it of pk.items) { const sx = suffix(it.stream); for (let k = 0; k < it.n; k++) tok[it.col + k] = sx[k]; }
    this.stageIds(enc, tok, B.ids);
    const cb = (buf: GPUBuffer, col: number, n: number, rowBytes: number): GPUBufferBinding => ({ buffer: buf, offset: col * rowBytes, size: n * rowBytes });
    const slotKV = (ai: number, slot: number): [GPUBufferBinding, GPUBufferBinding] => [{ buffer: ss.K[ai], offset: slot * kvSlot, size: kvSlot }, { buffer: ss.V[ai], offset: slot * kvSlot, size: kvSlot }];
    const proU = new ArrayBuffer(32); { const u = new Uint32Array(proU), f = new Float32Array(proU); u[0] = c.heads; u[1] = c.kvHeads; u[2] = P; u[3] = ss.ctx; f[4] = c.eps; u[5] = qkvRows; u[6] = this.ropeOff; u[7] = 0; }
    const { BQ, BK } = this.attn256PrefillGeom();
    const prep = this.pipe('delta-prep', deltaPrepWgsl), rec = this.pipe('delta-rec', () => deltaRecWgsl(false, false, this.reduce)), gnorm = this.pipe('delta-gnorm', () => deltaGnormWgsl(this.hasF16));
    const prol = this.pipe('a256-prologue', () => attn256PrologueWgsl(false, this.hasF16));
    const dec = this.pipe(`a256-decode-u${this.opts.attnUnroll ?? 4}`, () => attn256DecodeWgsl(this.opts.attnUnroll ?? 4, this.reduce, this.hasF16)), mrg = this.pipe('a256-merge', () => attn256MergeWgsl(this.hasF16));
    const pre = this.pipe(`a256-prefill-bq${BQ}${BK !== 32 ? '-bk' + BK : ''}`, () => attn256PrefillWgsl(BQ, this.reduce, this.hasF16, BK));
    const prune = this.opts.pruneLastLayer !== false && this.hl[this.hl.length - 1].kind !== 'delta';
    const n0 = pk.items[0].n;
    let pass = enc.beginComputePass();
    this.forkTiles = soloTiles ? { short: ggmlGemmShort(this.hasF16, n0), tm: loraTm(n0) } : null;
    try {
      this.encodeEmbed(pass, B.ids, B.x, T);
      const proUni = this.uniform(proU);
      let di = 0, ai = 0;
      for (const [li, L] of this.hl.entries()) {
        const lastPruned = prune && li === this.hl.length - 1;
        if (L.kind === 'delta') {
          this.gemm(pass, 'store', L.proj, B.x, B.proj, projRows, c.hidden, T, L.inNorm);
          const cin = this.convPar === 0 ? L.conv[0] : L.conv[1];
          for (const it of pk.items) {
            const slot = slotOf[it.stream], pj = cb(B.proj, it.col, it.n, projRows * 4);
            this.dispatch(pass, prep, [pj, cin, L.convW, { buffer: ss.ring[di][0], offset: slot * conv, size: conv }, B.cv, B.gb, L.gp, this.uniform(deltaPrepParams(it.n, H, Hk))], [H, it.n, 1]);
            this.dispatch(pass, rec, [B.cv, B.gb, { buffer: ss.S[di], offset: slot * state, size: state }, B.oraw, this.uniform(deltaRecParams(it.n, H))], [4, H, 1]);
            this.dispatch(pass, gnorm, [B.oraw, pj, L.gnw, cb(B.a16, it.col, it.n, H * 128 * actB), this.uniform(deltaGnormParams(it.n, H, Hk))], [H, it.n, 1]);
          }
          this.gemm(pass, 'add', L.o, B.a16, B.x, c.hidden, H * 128, T, undefined, true);
          di++;
        } else {
          this.gemm(pass, 'store', L.qkv, B.x, B.proj, qkvRows, c.hidden, T, L.inNorm);
          for (const it of pk.items) {
            const [K, V] = slotKV(ai, slotOf[it.stream]), q = cb(B.q, it.col, it.n, qd * 4), g = cb(B.gate, it.col, it.n, qd * 4);
            this.dispatch(pass, prol, [cb(B.proj, it.col, it.n, qkvRows * 4), q, g, K, V, this.rope, L.qkNorm, proUni], [c.heads + 2 * c.kvHeads, it.n, 1]);
            if (lastPruned) continue;
            const attU = new ArrayBuffer(32); { const u = new Uint32Array(attU), f = new Float32Array(attU); u[0] = c.heads; u[1] = ss.ctx; u[2] = P; u[3] = it.n; f[5] = 1 / Math.sqrt(c.headDim); }
            this.dispatch(pass, pre, [q, K, V, g, cb(B.a16, it.col, it.n, qd * actB), this.uniform(attU)], [Math.ceil(it.n / BQ), c.kvHeads, 1]);
          }
          if (!lastPruned) this.gemm(pass, 'add', L.o, B.a16, B.x, c.hidden, qd, T, undefined, true);
          ai++;
        }
        if (lastPruned) continue;
        this.gemm(pass, 'swiglu', L.gateUp, B.x, B.h16, c.intermediate, c.hidden, T, L.postNorm, false, true);
        this.gemm(pass, 'add', L.down, B.h16, B.x, c.hidden, c.intermediate, T, undefined, true);
      }
    } finally { this.forkTiles = null; }
    // 2. per stream: the pruned last layer on its last column (decode attention over its slot rows, o, MLP; the solo prefill's final chunk does the same), the head, its first token.
    for (const [k, it] of pk.items.entries()) {
      const slot = slotOf[it.stream], col = it.col + it.n - 1;
      if (prune) {
        const L = this.hl[this.hl.length - 1] as AttnLayerW, p1 = P + it.n - 1, [K, V] = slotKV(nAttn - 1, slot);
        const dU = new ArrayBuffer(32); { const u = new Uint32Array(dU), f = new Float32Array(dU); u[0] = c.heads; u[1] = ss.ctx; u[2] = p1; u[3] = this.attnChunk; u[4] = this.maxChunks; f[5] = 1 / Math.sqrt(c.headDim); }
        const dUni = this.uniform(dU);
        const xCol: GPUBufferBinding = { buffer: B.x, offset: col * c.hidden * 4, size: c.hidden * 4 };
        this.dispatch(pass, dec, [{ buffer: B.q, offset: col * qd * 4, size: qd * 4 }, K, V, B.part, dUni], [Math.ceil((p1 + 1) / this.attnChunk), c.kvHeads, 1]);
        this.dispatch(pass, mrg, [B.part, { buffer: B.gate, offset: col * qd * 4, size: qd * 4 }, B.a16, dUni], [c.heads, 1, 1]);
        this.gemv(pass, 'o', 'add', L.o, { buffer: B.a16 }, xCol, c.hidden, qd, 1);
        this.castNorm(pass, xCol, c.hidden, 1, L.postNorm);
        this.gemv(pass, 'gateUp', 'swiglu', L.gateUp, { buffer: B.x16 }, { buffer: B.h16 }, c.intermediate, c.hidden, 1, true);
        this.gemv(pass, 'down', 'add', L.down, { buffer: B.h16 }, xCol, c.hidden, c.intermediate, 1);
      }
      this.encodeHead(pass, col, false);
      pass.end();
      enc.copyBufferToBuffer(B.ids, 0, ss.first, slot * 4, 4);
      if (k < pk.items.length - 1) pass = enc.beginComputePass();
    }
    return enc;
  }
  /** Columns [c0, c1) cut into dispatch groups of at most gmGroup columns, as even as possible. The word-fold multi-column GEMV keeps one FMA chain per
   *  (row, column), so a column's result is the same bits in any group; on the Apple M1 two C = 4 dispatches cost less than one C = 8 (wave2a_q2mc_kernel_sweep_m1.json:
   *  the tied 248,320 x 2,048 head 22.7 ms at C = 8 against 5.6 ms at C = 4). */
  private gmSplit(c0: number, c1: number): [number, number][] {
    const n = c1 - c0, k = Math.max(1, Math.ceil(n / this.gmGroup)), out: [number, number][] = [];
    for (let i = 0, a = c0; i < k; i++) { const b = a + Math.floor(n / k) + (i < n % k ? 1 : 0); out.push([a, b]); a = b; }
    return out;
  }

  /** A binding of columns [c0, c0 + n) of a buffer whose column rows are `rowBytes` long (a column range of one batched matmul). */
  private colBind(buffer: GPUBuffer, c0: number, n: number, rowBytes: number): GPUBufferBinding {
    const off = c0 * rowBytes, al = this.device.limits.minStorageBufferOffsetAlignment ?? 256;
    if (off % al) throw Error(`decoder: generateMany column offset ${off} B (row ${rowBytes} B) is not ${al} B aligned on this model`);
    return { buffer, offset: off, size: n * rowBytes };
  }

  /** One batched matmul: the GGML GEMV over all N columns (one trunk read), then each adapter's A and B passes over its own column range. */
  private batchMat(w: [GPUBuffer, GPUBuffer], mode: GemvMode, x: GPUBuffer, xRow: number, dst: GPUBuffer, rows: number, K: number, N: number, dstStride: number,
    groups: readonly { id: string | null; c0: number; c1: number }[]) {
    const gg = this.ggml.get(w[0]);
    if (!gg) throw Error('decoder: generateMany runs on GGUF weights');
    for (const [a, b] of this.gmSplit(0, N)) this.gemvGgml(null, gg, mode, this.colBind(x, a, b - a, xRow), this.colBind(dst, a, b - a, dstStride * 4), rows, K, b - a, false, undefined, dstStride);
    const site = this.loraSites.get(w[0]);
    if (!site) return;
    for (const g of groups) {
      if (g.id === null) continue;
      const n = g.c1 - g.c0;
      this.loraAdd(null, this.loras.get(g.id)!, site, this.colBind(x, g.c0, n, xRow), this.colBind(dst, g.c0, n, dstStride * 4), dstStride, K, n);
    }
  }

  /** The batched SwiGLU: columns whose adapter has no gate / up delta in this layer take the fused swiglu GEMV (as their single stream step does); the
   *  others run the split path (gate and up store GEMVs over those columns, each adapter's deltas, one silu-mul), as gateUpSplit does for one stream. */
  private batchGateUp(layer: number, w: [GPUBuffer, GPUBuffer], groups: readonly { id: string | null; c0: number; c1: number }[]) {
    const c = this.cfg, B = this.bufs, I = c.intermediate, actB = this.hasF16 ? 2 : 4, gg = this.ggml.get(w[0])!;
    const split = (id: string | null) => id !== null && this.loras.get(id)!.gateUpLayers.has(layer);
    const runs: { split: boolean; c0: number; c1: number; gs: typeof groups[number][] }[] = [];
    for (const g of groups) {
      const r = runs[runs.length - 1], sp = split(g.id);
      if (r && r.split === sp) { r.c1 = g.c1; r.gs.push(g); } else runs.push({ split: sp, c0: g.c0, c1: g.c1, gs: [g] });
    }
    for (const r of runs) {
      const n = r.c1 - r.c0, h = this.colBind(B.h16, r.c0, n, I * actB);
      if (!r.split) {
        for (const [a, b] of this.gmSplit(r.c0, r.c1)) this.gemvGgml(null, gg, 'swiglu', this.colBind(B.x16, a, b - a, c.hidden * actB), this.colBind(B.h16, a, b - a, I * actB), I, c.hidden, b - a, true);
        continue;
      }
      const sc = this.loraScratch, site = this.loraSites.get(w[0]);
      if (!sc || !sc.g || !sc.u || !site || gg.kind !== 'gu2') throw Error('decoder: a gate / up adapter column needs the LoRA gate / up scratch');
      for (const [a, b] of this.gmSplit(r.c0, r.c1)) {
        const xa = this.colBind(B.x16, a, b - a, c.hidden * actB);
        this.gemvGgml(null, gg, 'store', xa, this.colBind(sc.g, a - r.c0, b - a, I * 4), I, c.hidden, b - a, false, 'gate');
        this.gemvGgml(null, gg, 'store', xa, this.colBind(sc.u, a - r.c0, b - a, I * 4), I, c.hidden, b - a, false, 'up');
      }
      for (const g of r.gs) {
        const m = g.c1 - g.c0;
        this.loraAdd(null, this.loras.get(g.id!)!, site, this.colBind(B.x16, g.c0, m, c.hidden * actB), this.colBind(sc.g, g.c0 - r.c0, m, I * 4), I, c.hidden, m, this.colBind(sc.u, g.c0 - r.c0, m, I * 4));
      }
      const o16 = this.hasF16;
      this.dispatch(null, this.pipe(loraName('silumul', o16), () => loraSiluMulWgsl(o16)), [sc.g, sc.u, h, this.uniform(new Uint32Array([n * I, 0, 0, 0]).buffer)], [Math.ceil((n * I) / 256), 1, 1]);
    }
  }

  /**
   * Record one batched decode step of N streams (column c: the stream in slot cmap[c] at position cmap[16 + c], token ids[c]). Every trunk matrix is read
   * once for all N columns (the word-fold multi-column GEMV on a ternary trunk); DeltaNet and attention run the multi-stream kernels over the stream slots;
   * the head writes the argmax of every column back to ids[0..N), which the next step embeds. Returns the ops and the shared attention grid.
   */
  private batchStep(N: number, par: number, cols: readonly (string | null)[]): { ops: RecOp[]; grid: [number, number, number] } {
    const key = `${N}|${par}|g${this.gmGroup}|${cols.map((a) => (a === null ? '' : `L${a}`)).join('\u0001')}`;
    const hit = this.gmRec.get(key);
    if (hit) return hit;
    const ss = this.gm!, c = this.cfg, B = this.bufs, H = c.hybrid!.deltaHeads, Hk = c.hybrid!.keyHeads ?? H;
    const qd = c.heads * c.headDim, qkvRows = a256QkvRows(c.heads, c.kvHeads), projRows = deltaProjStride(H, Hk), ps = ss.psPad, actB = this.hasF16 ? 2 : 4;
    const groups: { id: string | null; c0: number; c1: number }[] = [];
    cols.forEach((a, i) => { const g = groups[groups.length - 1]; if (g && g.id === a) g.c1 = i + 1; else groups.push({ id: a, c0: i, c1: i + 1 }); });
    const grid: [number, number, number] = [1, c.kvHeads, N];
    this.rec = []; this.recUni = ss.uni;
    try {
      this.encodeEmbed(null, B.ids, B.x, N);
      const prep = this.pipe('delta-prep-ms', () => deltaPrepWgsl(false, true)), rec = this.pipe('delta-rec-ms', () => deltaRecWgsl(false, false, this.reduce, true));
      const gnorm = this.pipe('delta-gnorm', () => deltaGnormWgsl(this.hasF16));
      const U = this.opts.attnUnroll ?? 4;
      const prol = this.pipe('a256-prologue-ms', () => attn256PrologueWgsl(false, this.hasF16, true));
      const dec = this.pipe(`a256-decode-u${U}-ms`, () => attn256DecodeWgsl(U, this.reduce, this.hasF16, true)), mrg = this.pipe('a256-merge-ms', () => attn256MergeWgsl(this.hasF16, true));
      const proU = new ArrayBuffer(32); { const u = new Uint32Array(proU), f = new Float32Array(proU); u[0] = c.heads; u[1] = c.kvHeads; u[2] = 0; u[3] = ss.ctx; f[4] = c.eps; u[5] = qkvRows; u[6] = 0; u[7] = 0; }
      const attU = new ArrayBuffer(32); { const u = new Uint32Array(attU), f = new Float32Array(attU); u[0] = c.heads; u[1] = ss.ctx; u[2] = 0; u[3] = this.attnChunk; u[4] = ss.chunks; f[5] = 1 / Math.sqrt(c.headDim); u[6] = c.kvHeads; }
      const proUni = this.uniform(proU), attUni = this.uniform(attU);
      const pu = deltaPrepParams(N, H, Hk); new Uint32Array(pu)[2] = ps;
      const gu = deltaGnormParams(N, H, Hk); new Uint32Array(gu)[2] = ps;
      const prepUni = this.uniform(pu), recUni = this.uniform(deltaRecParams(N, H)), gnUni = this.uniform(gu);
      let di = 0, ai = 0;
      for (const [li, L] of this.hl.entries()) {
        this.castNorm(null, { buffer: B.x }, c.hidden, N, L.inNorm);
        if (L.kind === 'delta') {
          this.batchMat(L.proj, 'store', B.x16, c.hidden * actB, B.proj, projRows, c.hidden, N, ps, groups);
          const [cin, cout] = par === 0 ? ss.ring[di] : [ss.ring[di][1], ss.ring[di][0]];
          this.dispatch(null, prep, [B.proj, cin, L.convW, cout, B.cv, B.gb, L.gp, prepUni, ss.cmap], [H, N, 1]);
          this.dispatch(null, rec, [B.cv, B.gb, ss.S[di], B.oraw, recUni, ss.cmap], [4, H, N]);
          this.dispatch(null, gnorm, [B.oraw, B.proj, L.gnw, B.a16, gnUni], [H, N, 1]);
          this.batchMat(L.o, 'add', B.a16, H * 128 * actB, B.x, c.hidden, H * 128, N, c.hidden, groups);
          di++;
        } else {
          this.batchMat(L.qkv, 'store', B.x16, c.hidden * actB, B.proj, qkvRows, c.hidden, N, qkvRows, groups);
          this.dispatch(null, prol, [B.proj, B.q, B.gate, ss.K[ai], ss.V[ai], this.rope, L.qkNorm, proUni, ss.cmap], [c.heads + 2 * c.kvHeads, N, 1]);
          this.dispatch(null, dec, [B.q, ss.K[ai], ss.V[ai], ss.part, attUni, ss.cmap], grid);
          this.dispatch(null, mrg, [ss.part, B.gate, B.a16, attUni, ss.cmap], [c.heads, N, 1]);
          this.batchMat(L.o, 'add', B.a16, qd * actB, B.x, c.hidden, qd, N, c.hidden, groups);
          ai++;
        }
        this.castNorm(null, { buffer: B.x }, c.hidden, N, L.postNorm);
        this.batchGateUp(li, L.gateUp, groups);
        this.batchMat(L.down, 'add', B.h16, c.intermediate * actB, B.x, c.hidden, c.intermediate, N, c.hidden, groups);
      }
      // Head: the final norm of every column, the tied / output head GEMV per column group, the argmax of every column into ids[0..N).
      this.castNorm(null, { buffer: B.x }, c.hidden, N, this.finalNorm);
      const hg = this.ggml.get(this.head[0]);
      if (!hg || hg.kind !== 'mat') throw Error('decoder: generateMany needs a GGUF head matrix');
      for (const [a, b] of this.gmSplit(0, N)) {
        const xh = this.colBind(B.x16, a, b - a, c.hidden * actB);
        for (const sl of hg.m.slices ?? [{ row0: 0, m: hg.m }]) {
          const off = a * c.vocab * 4 + sl.row0 * 4;
          this.gemvGgml(null, { kind: 'mat', m: sl.m }, 'store', xh, { buffer: ss.logits, offset: off, size: ((b - a - 1) * c.vocab + sl.m.rows) * 4 }, sl.m.rows, c.hidden, b - a, false, undefined, c.vocab);
        }
      }
      const parts = Math.ceil(c.vocab / (256 * ARGMAX_PER));
      const au = this.uniform(new Uint32Array([c.vocab, N, c.vocab, parts]).buffer);
      this.dispatch(null, this.pipe('argmax-partial', () => ARGMAX_PARTIAL_WGSL), [ss.logits, B.argPart, au], [parts, N, 1]);
      this.dispatch(null, this.pipe('argmax-final', () => ARGMAX_FINAL_WGSL), [B.argPart, B.ids, au], [N, 1, 1]);
      const r = { ops: this.rec, grid };
      this.gmRec.set(key, r);
      return r;
    } finally { this.rec = null; this.recUni = null; }
  }

  /** Copy the live state of one forked stream (rows 0..n-1 of every attention layer, every DeltaNet state and current conv ring) into stream slot `slot`. */
  private encodeStreamSave(enc: GPUCommandEncoder, ss: StreamSet, slot: number, n: number) {
    const c = this.cfg, row = c.headDim * 2, { state, conv } = deltaLayerStateBytes(c);
    let ai = 0, di = 0;
    for (const L of this.hl) {
      if (L.kind === 'attn') {
        for (let h = 0; h < c.kvHeads; h++) {
          const src = h * this.maxContext * row, dst = (slot * c.kvHeads + h) * ss.ctx * row;
          enc.copyBufferToBuffer(L.k, src, ss.K[ai], dst, n * row);
          enc.copyBufferToBuffer(L.v, src, ss.V[ai], dst, n * row);
        }
        ai++;
      } else {
        enc.copyBufferToBuffer(L.S, 0, ss.S[di], slot * state, state);
        enc.copyBufferToBuffer(L.conv[this.convPar], 0, ss.ring[di][0], slot * conv, conv);
        di++;
      }
    }
  }

  /**
   * v0.4: N greedy streams from one shared prefix, decoded together. The prefix is made live once per adapter (already live, a prefix slot, an
   * importPrefix'ed state, or one prefill); every stream then prefills only its own suffix from a copy of that state and keeps its sequence state in its own
   * slot. Each decode step is ONE batched trunk pass over all active streams (per-stream positions; per-column adapters: the trunk GEMVs run once over all
   * columns, each adapter's LoRA passes over its own columns). A stream stops on an end token, its stop strings or its token cap; finished streams are
   * dropped from the batch. Every stream's ids are its single-stream greedy ids (same kernels per column). GGUF hybrid (qwen35) models, 1..16 streams.
   */
  async generateMany(prefix: readonly number[], streams: readonly GenerateManyStream[], o: GenerateManyOptions = {}): Promise<GenerateManyResult> {
    this.assertStateOp('generateMany');
    if (!this.ggml.size) throw Error('decoder: generateMany runs on GGUF hybrid (qwen35) models');
    const N = streams.length;
    if (!(N >= 1 && N <= MS_MAX_COLS)) throw Error(`decoder: generateMany takes 1..${MS_MAX_COLS} streams, got ${N}`);
    const V = this.cfg.vocab;
    for (const t of prefix) if (!(Number.isInteger(t) && t >= 0 && t < V)) throw Error(`decoder: prefix token ${t} is not a vocabulary id`);
    streams.forEach((s, i) => {
      if (!s || !Array.isArray(s.suffix) || s.suffix.length === 0) throw Error(`decoder: generateMany stream ${i} needs at least one suffix token`);
      for (const t of s.suffix) if (!(Number.isInteger(t) && t >= 0 && t < V)) throw Error(`decoder: stream ${i} token ${t} is not a vocabulary id`);
      if (s.loraId != null && !this.loras.has(s.loraId)) throw Error(`decoder: stream ${i} names LoRA adapter '${s.loraId}', which is not loaded`);
    });
    const loras = streams.map((s) => s.loraId ?? null);
    const caps = streams.map((s) => Math.max(1, Math.floor(s.maxNewTokens ?? o.maxNewTokens ?? 64)));
    const plens = streams.map((s) => prefix.length + s.suffix.length);
    const depth = Math.max(1, Math.min(4, Math.floor(o.depth ?? 2)));
    this.gmGroup = Math.max(1, Math.min(MS_MAX_COLS, Math.floor(o.colGroup ?? 4)));
    const ctxNeed = Math.max(...plens.map((p, i) => p + caps[i])) + depth + 2;
    if (ctxNeed >= this.maxContext) throw Error(`context ${ctxNeed} exceeds ${this.maxContext}`);
    const plan = planLoraColumnGroups(loras);
    const prev = this.activeLora;
    const t0 = performance.now();
    this.generating = true;
    try {
      const ss = this.ensureStreams(N, ctxNeed);
      const slotOf = new Array<number>(N);
      plan.order.forEach((s, c) => { slotOf[s] = c; });
      // The adapter that was active goes last, so the engine ends with its prefix live.
      const ads = plan.adapters.filter((a) => loras.includes(a)).sort((a, b) => (a === prev ? 1 : 0) - (b === prev ? 1 : 0));
      const prefixSource: Record<string, 'live' | 'slot' | 'prefill'> = {};
      let prefixMs = 0, forkMs = 0, forkPacks = 0, forkPacked = 0, forkSolo = 0;
      const P = prefix.length;
      for (const a of ads) {
        this.swapLora(a);
        const tp = performance.now();
        if (P === 0) { this.reset(); prefixSource[a ?? ''] = 'live'; }
        else prefixSource[a ?? ''] = await this.ensureLive(prefix, { prefixCacheTag: o.prefixCacheTag, pinPrefix: o.pinPrefix, savePrefix: o.savePrefix });
        prefixMs += performance.now() - tp;
        const tf = performance.now();
        // v0.4 Wave 2: the streams of this adapter fork in batched prefill passes (encodeForkPack: the live prefix is only read); the rest one at a time.
        const mine = plan.order.filter((s) => loras[s] === a);
        const soloTiles = o.forkTile === 'solo';
        const fp = this.forkPlan(mine, streams.map((s) => s.suffix.length), o.batchFork !== false, soloTiles);
        for (const pk of fp.packs) {
          let enc = this.device.createCommandEncoder({ label: 'gm-fork-pack' });
          this.uniUsed = 0;
          enc = this.encodeForkPack(enc, ss, P, pk, (s) => streams[s].suffix, slotOf, soloTiles);
          this.device.queue.submit([enc.finish()]);
          this.releaseStaging(enc);
          this.uniUsed = 0;
          forkPacks++; forkPacked += pk.items.length;
        }
        if (!fp.solo.length) { forkMs += performance.now() - tf; continue; }
        forkSolo += fp.solo.length;
        let enc = this.device.createCommandEncoder({ label: 'gm-fork-save' });
        this.encodeDeltaCopy(enc, ss.fork, false);
        this.device.queue.submit([enc.finish()]);
        for (const s of fp.solo) {
          enc = this.device.createCommandEncoder({ label: 'gm-fork' });
          this.uniUsed = 0;
          enc = this.encodePrefill(enc, streams[s].suffix.slice(), null);
          this.encodeStreamSave(enc, ss, slotOf[s], plens[s]);
          enc.copyBufferToBuffer(this.bufs.ids, 0, ss.first, slotOf[s] * 4, 4);
          this.encodeDeltaCopy(enc, ss.fork, true); // the live state goes back to the prefix for the next stream
          this.device.queue.submit([enc.finish()]);
          this.releaseStaging(enc);
          this.uniUsed = 0;
          this.convPar = 0; this.pos = P; this.deltaPos = P; this.deltaZero = false; this.ropeOff = 0;
          this.markPos();
        }
        forkMs += performance.now() - tf;
      }
      const tr = performance.now();
      const fr = this.device.createBuffer({ size: 4 * MS_MAX_COLS, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      let firstBySlot: Uint32Array;
      const forkWork = Math.max(1, streams.reduce((a, s) => a + s.suffix.length, 0));
      try {
        { const e = this.device.createCommandEncoder(); e.copyBufferToBuffer(ss.first, 0, fr, 0, 4 * MS_MAX_COLS); this.device.queue.submit([e.finish()]); }
        await this.mapReadGuarded(fr, 'generateMany fork', undefined, undefined, forkWork);
        firstBySlot = new Uint32Array(fr.getMappedRange().slice(0));
        fr.unmap();
      } finally { fr.destroy(); }
      forkMs += performance.now() - tr;

      const tokens: number[][] = streams.map(() => []), texts = streams.map(() => ''), finish: (GenerateManyFinish | null)[] = streams.map(() => null);
      const take = (s: number, t: number) => {
        if (finish[s]) return;
        if (t === ARGMAX_NAN_SENTINEL) throw nanOutputError('generateMany', `argmax detected NaN logits on stream ${s} (sentinel 0x${t.toString(16)})`);
        tokens[s].push(t);
        o.onToken?.(s, t);
        const text = this.tok.decode(tokens[s]);
        if (this.tok.eosIds.includes(t)) { finish[s] = 'eos'; texts[s] = text; return; }
        const at = findStop(text, streams[s].stop);
        if (at >= 0) { finish[s] = 'stop'; texts[s] = text.slice(0, at); return; }
        texts[s] = text;
        if (tokens[s].length >= caps[s]) finish[s] = 'length';
      };
      for (const s of plan.order) take(s, firstBySlot[slotOf[s]]);
      const nextPos = plens.slice();
      let steps = 0, colSteps = 0, compactions = 0, par = 0;
      const td = performance.now();
      let cols = plan.order.filter((s) => !finish[s]);
      if (cols.length) {
        this.device.queue.writeBuffer(this.bufs.ids, 0, new Uint32Array(cols.map((s) => tokens[s][tokens[s].length - 1])));
        const pending: { p: Promise<Uint32Array>; cols: number[] }[] = [];
        const cmap = new Uint32Array(2 * MS_MAX_COLS);
        const submit = () => {
          const n = cols.length;
          cmap.fill(0);
          let maxPos = 0;
          cols.forEach((s, c) => {
            if (nextPos[s] >= ss.ctx) throw Error(`decoder: generateMany stream ${s} ran past its ${ss.ctx} slot positions`);
            cmap[c] = slotOf[s]; cmap[MS_MAX_COLS + c] = nextPos[s]; maxPos = Math.max(maxPos, nextPos[s]); nextPos[s]++;
          });
          this.device.queue.writeBuffer(ss.cmap, 0, cmap);
          const r = this.batchStep(n, par, cols.map((s) => loras[s]));
          r.grid[0] = Math.ceil((maxPos + 1) / this.attnChunk);
          const enc = this.device.createCommandEncoder({ label: 'gm-step' });
          const pass = enc.beginComputePass();
          for (const op of r.ops) { pass.setPipeline(op.p); pass.setBindGroup(0, op.bg); pass.dispatchWorkgroups(...op.grid); }
          pass.end();
          const rb = ss.reads[ss.readNext++ % ss.reads.length];
          enc.copyBufferToBuffer(this.bufs.ids, 0, rb, 0, n * 4);
          this.device.queue.submit([enc.finish()]);
          const p = this.mapReadGuarded(rb, 'generateMany decode', undefined, undefined, n).then(() => { const v = new Uint32Array(rb.getMappedRange(0, n * 4).slice(0)); rb.unmap(); return v; });
          pending.push({ p, cols: cols.slice() });
          par ^= 1; steps++; colSteps += n;
        };
        const wants = () => cols.some((s) => !finish[s] && tokens[s].length + pending.length < caps[s]);
        let dirty = false;
        try {
          for (;;) {
            while (!dirty && pending.length < depth && cols.length && wants()) submit();
            if (!pending.length) {
              if (!dirty) break;
              // Compaction: the steps in flight are all read, so every remaining stream's last token is known; the batch continues without the finished ones.
              dirty = false;
              cols = cols.filter((s) => !finish[s]);
              if (!cols.length) break;
              compactions++;
              this.device.queue.writeBuffer(this.bufs.ids, 0, new Uint32Array(cols.map((s) => tokens[s][tokens[s].length - 1])));
              continue;
            }
            const { p, cols: sc } = pending.shift()!;
            const v = await p;
            sc.forEach((s, c) => { if (!finish[s]) { take(s, v[c]); if (finish[s]) dirty = true; } });
          }
        } finally { await Promise.all(pending.map((x) => x.p.catch(() => null))); }
      }
      const decodeMs = performance.now() - td;
      if (this.activeLora !== prev) this.swapLora(prev);
      const results: GenerateManyStreamResult[] = streams.map((_, s) => ({ tokens: tokens[s], text: texts[s], finishReason: finish[s] ?? 'length', loraId: loras[s], promptTokens: plens[s] }));
      const totalMs = performance.now() - t0, totalTokens = tokens.reduce((n, t) => n + t.length, 0);
      const metrics: GenerateManyMetrics = {
        streams: N, prefixTokens: P, prefixSource, prefixMs, forkMs, forkPacks, forkPackedStreams: forkPacked, forkSoloStreams: forkSolo, decodeMs, totalMs, steps, columnSteps: colSteps, compactions, totalTokens,
        aggregateTokPerSec: totalMs > 0 ? (totalTokens / totalMs) * 1000 : 0, decodeTokPerSec: decodeMs > 0 ? (colSteps > 0 ? ((totalTokens - N) / decodeMs) * 1000 : 0) : 0, streamBytes: ss.bytes,
      };
      return { streams: results, metrics };
    } catch (e) {
      this.cached.length = 0; this.pos = 0; this.deltaPos = 0; this.deltaZero = false;
      if (this.activeLora !== prev) this.swapLora(prev);
      throw e;
    } finally { this.generating = false; }
  }

  /** The prompts generateFields builds for `fields` (one chat prompt per field: the shared context, then the field's question) and their shared prefix. */
  planFields(context: { system?: string; user: string } | readonly ChatMessage[], fields: readonly FieldSpec[], o: { chat?: ChatOptions } = {}): { prefix: number[]; suffixes: number[][]; prompts: number[][] } {
    checkFields(fields);
    const base: ChatMessage[] = Array.isArray(context) ? (context as ChatMessage[]).slice()
      : [...((context as { system?: string }).system ? [{ role: 'system' as const, content: (context as { system: string }).system }] : []), { role: 'user' as const, content: (context as { user: string }).user }];
    const last = base[base.length - 1];
    if (!last || last.role !== 'user') throw Error('generateFields: the context must end with a user message');
    const prompts = fields.map((f) => this.tok.encodeChat([...base.slice(0, -1), { role: 'user', content: `${last.content}\n\n${fieldQuestion(f)}` }], o.chat));
    const { prefix, suffixes } = splitSharedPrefix(prompts);
    return { prefix, suffixes, prompts };
  }

  /**
   * Field-parallel JSON: one short greedy stream per field of a flat object, all forked from the shared context and decoded together by generateMany,
   * then parsed to each field's type and assembled. `loraId` is the default adapter of every field (a field's own loraId wins).
   */
  async generateFields(context: { system?: string; user: string } | readonly ChatMessage[], fields: readonly FieldSpec[], o: GenerateManyOptions & { loraId?: string | null; chat?: ChatOptions } = {}): Promise<GenerateFieldsResult> {
    const { prefix, suffixes } = this.planFields(context, fields, o);
    const r = await this.generateMany(prefix, fields.map((f, i) => ({ suffix: suffixes[i], loraId: f.loraId !== undefined ? f.loraId : (o.loraId ?? null), maxNewTokens: f.maxTokens ?? 24, stop: fieldStops(f) })), o);
    return { ...assembleFields(fields, r.streams.map((s) => s.text), r.streams.map((s) => s.tokens.length)), metrics: r.metrics };
  }

  async warmup() {
    const ids = this.tok.encode('Warm up the kernels with a sentence long enough to take the GEMM prefill path through every layer.');
    this.reset();
    // Compile shaders off the GPU command queue first, and start with a small submit budget so the very first
    // cold pass never hits Windows' 2 s TDR limit on a slow integrated GPU before timeSubmits() measures the chip.
    if (this.opts.maxSubmitMs !== 0) {
      await this.precompile().catch(() => {});
      if (!(this.submitBudget < Infinity)) this.submitBudget = COLD_SUBMIT_BUDGET;
    }
    await this.prefill(ids.slice(0, 20));
    await this.prefill(ids.slice(20, 23));
    const id = await this.step(); const id2 = await this.step(id);
    if (this.opts.draft && this.hy) {
      // Wave 10C: compile the verify passes and the DeltaNet replays (the made-up drafts below are rejected, so a replay runs too).
      let last = id2;
      for (const C of [2, Math.min(8, this.opts.draft + 1)]) last = (await this.verifyDraftTokens(last, ids.slice(0, C - 1))).tokens.at(-1)!;
    } else if (this.opts.draft) for (const C of [2, Math.min(8, this.opts.draft + 1)]) await this.runPass(ids.slice(0, C));
    await this.timeSubmits(ids);
    this.reset();
  }

  bufferStats() { return { weightBytes: this.bytesLoaded, kvBytes: this.hy ? this.hybridLiveBytes() : decoderKvBytes({ layers: this.layers.length, kvHeads: this.cfg.kvHeads, headDim: this.cfg.headDim }, this.maxContext, this.kvQuant, this.kvQuantGroup || KV_Q8_GROUP, this.kvQuantF16Layers), kvQuant: this.kvQuant, kvQuantGroup: this.kvQuantGroup, kvQuantF16Layers: this.kvQuantF16Layers.slice() }; }
  /** Live bytes of a hybrid model's sequence state: the attention layers' f16 K / V plus every DeltaNet layer's state and conv ring. */
  private hybridLiveBytes(): number {
    const c = this.cfg, { state, conv } = deltaLayerStateBytes(c);
    const attn = kvLayersOf(c).length, delta = c.layers - attn;
    return attn * 2 * c.kvHeads * this.maxContext * c.headDim * 2 + delta * (state + 2 * conv);
  }
  deviceInfo() { return { ...this.adapterInfo, config: this.cfg }; }
  reducePolicy(): ReduceMode { return this.reduce; }
  deviceErrors() { return { lostReason: this.lost, errors: this.errors.slice() }; }
  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.discardPendingDelta();
    this.eagle?.dispose(); this.eagle = null;
    this.detachMtp();
    this.prefixCache?.dispose();
    this.prefixCache = null;
    for (const b of this.deltaSnaps.values()) b.destroy();
    this.deltaSnaps.clear();
    this.releaseStreams();
    this.cached.length = 0;
    this.vram.reset();
    this.device.destroy();
  }

  /** Exact GPU bytes by purpose, with live and peak totals. All zero after dispose(). */
  vramReport(): DecoderVramReport { return this.vram.report(); }

  /** Prefix cache counters and byte use, or null when the cache is off (or the engine disposed). */
  prefixCacheStats(): PrefixCacheStats | null {
    const st = this.prefixCache?.stats() ?? null;
    // A hybrid slot's recurrent half is outside the cache's own count: report it, against the user's budget.
    if (st && this.hy) return { ...st, bytesUsed: st.bytesUsed + this.deltaSnaps.size * hybridSnapshotStateBytes(this.cfg), maxBytes: this.prefixUserMaxBytes, maxSlots: this.prefixSlotsEffective };
    return st;
  }

  /**
   * Snapshot the leading known token ids of the live KV cache (the first `tokens` of them when given) as a
   * named or pinned slot. Null with no cache or nothing known; throws while generate() runs.
   */
  saveCurrentPrefix(options: PrefixSaveOptions & { tokens?: number } = {}): PrefixSaveResult | null {
    if (this.generating) throw Error('decoder: saveCurrentPrefix() cannot run while generate() is active');
    if (!this.prefixCache) return null;
    const live = this.liveTokens();
    const n = options.tokens !== undefined ? Math.min(live.length, Math.max(0, Math.floor(options.tokens))) : live.length;
    if (n === 0) return null;
    if (this.hy) {
      // A recurrent state exists only at the position it is at: a cut anywhere else cannot be snapshotted.
      if (n !== this.deltaPos || n < this.prefixMinTokens) return null;
      this.discardPendingDelta();
      const buf = this.buf('prefix', { label: 'delta-snapshot', size: hybridSnapshotStateBytes(this.cfg), usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      const enc = this.device.createCommandEncoder({ label: 'delta-state save' });
      this.encodeDeltaCopy(enc, buf, false);
      // With exact MTP rows for these n tokens, the snapshot keeps its MTP half too (rows 0..n-1 and the boundary H_{n-1}).
      if (this.mtp && this.mtpTrack.canReuse(live, n)) {
        this.pendingMtp = this.allocMtpSnap(n);
        this.encodeMtpSnapCopy(enc, this.pendingMtp, false);
        enc.copyBufferToBuffer(this.mtp.boundH, 0, this.pendingMtp.h, 0, this.cfg.hidden * 4);
      }
      this.device.queue.submit([enc.finish()]);
      this.pendingDelta = { at: n, buf };
      const res = this.saveTokens(live.slice(0, n), options);
      this.finishDeltaSnap(res);
      return res;
    }
    return this.saveTokens(live.slice(0, n), options);
  }

  invalidatePrefix(slotId: number): boolean { const r = this.prefixCache ? this.prefixCache.invalidate(slotId) : false; this.reconcileDeltaSnaps(); return r; }
  invalidatePrefixTag(tag: string): number { const r = this.prefixCache ? this.prefixCache.invalidateByTag(tag) : 0; this.reconcileDeltaSnaps(); return r; }
  clearPrefixCache(): void { this.prefixCache?.clear(); this.reconcileDeltaSnaps(); }
  get kvLayout() { return { totalBytes: this.bufferStats().kvBytes, maxContext: this.maxContext }; }
}

export { f16ToF32 };
