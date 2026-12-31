// SPDX-License-Identifier: Apache-2.0
// Public surface of the decoder family engine: Llama 3.2, Qwen3, Phi-4-mini and SmolLM3 over
// purrview-g32 weights (tools/export_g32.py), or straight from a standard .gguf (loadGguf). The model comes from the served
// config.json, or from the GGUF's own metadata.
import { Qwen3Engine, type EngineOptions } from './engine';
export {
  Qwen3Engine, Qwen3Engine as DecoderEngine, type EngineOptions as DecoderEngineOptions, isSubgroupSizeSupported, runSubgroupSelfTest, runTierSelfTest,
  DEFAULT_MAX_SUBMIT_MS, planPrefillSubmits,
  DecoderVramTracker, decoderKvBytes, decoderKvRowBytes, decoderPrefixLayout, decoderScratchBytes, decoderActivationBytes,
  resolvePrefixCacheOptions, resolveGemmOptions, createDecoderPrefixCopyBackend, ggufFingerprintSource, generateManyBufferPlan,
  type DecoderVramReport, type DecoderVramCategory, type DecoderLiveKv, type DecoderPrefixRequest, type DecoderGenerateOptions,
} from './engine';
export {
  EngineError, classifyEngineError, assertFiniteFloat32,
  noWebGpuError, noAdapterError, deviceLostError, outOfMemoryError, bufferLimitError, workgroupLimitError,
  selfTestFailedError, nanOutputError, gpuTimeoutError, contextExceededError, unsupportedModelError, unsupportedQuantError, storageQuotaError,
  type EngineErrorCode,
} from './errors';
export { ARGMAX_NAN_SENTINEL } from './kernels/misc';
export {
  resolveKvQuant, resolveKvQuantGroup, resolveKvQuantF16Layers, normalizeKvQuantF16Layers, decoderLayerKvGroups, decoderKvHeadRowBytes, kvQ8RowWords, kvQ8ScaleWords, quantizeKvRow, dequantizeKvRow, KV_Q8_GROUP, type DecoderKvQuant, type DecoderKvQuantGroup,
} from './kvQuant';
export type { PrefixKvCacheOptions as DecoderPrefixCacheOptions, PrefixCacheStats as DecoderPrefixCacheStats, PrefixSaveOptions as DecoderPrefixSaveOptions, PrefixSaveResult as DecoderPrefixSaveResult } from '../prefixCache';
export type { ChatMessage as DecoderMessage } from './tokenizer';
export { JsonCompleteTracker, CumulativeJsonStop, trimToJson } from '../jsonStop';
export { findTailCycle, tailCycleExtent, repairTruncatedJson, stripLeadingFence } from '../jsonLoop';
export { buildJsonTeleport, jsonReplyState, choosePrunedPositions } from './kernels/prune';
export { readConfig, type ModelConfig as DecoderConfig } from './config';
export { DEFAULT_MAX_CONTEXT as DECODER_DEFAULT_MAX_CONTEXT } from './kv';

/** Production defaults: GEMM prefill in 512-token chunks, drafting off. Without `prefillChunk` the
 * engine prefills through the GEMV reference path in 8-token steps. 512 rather than 256 (Wave 6, M1, Qwen3-1.7B):
 * 2.3 to 2.7% lower time to first token at 1K, 1.4K and 4K prompt tokens with bit-identical logits and ids (a wider
 * chunk fills the GEMM's workgroup grid better), for 23 MB more scratch; 768 and 1024 measured 3 to 4% for 46 and 69 MB. */
export const DECODER_DEFAULTS: EngineOptions = { prefillChunk: 512, draft: 0 };

/** Load with the production defaults; any option may be overridden. */
export function loadDecoder(root: string, opts: EngineOptions = {}): Promise<Qwen3Engine> {
  return Qwen3Engine.load(root, { ...DECODER_DEFAULTS, ...opts });
}

// EAGL1 neural drafter (src/neuralDraft.ts): decode a file, attach it with Qwen3Engine.attachEagle(), check GPU parity.
export {
  decodeEagleModel, encodeEagleModel, validateEagleModel, isEagleBinary, verifyEagleGpuParity, eagleForwardCpu, EAGLE_MAGIC, EAGLE_MAX_BYTES,
  type EagleModel, type EagleConfig, type NeuralDrafterOptions, type GpuNeuralDrafter,
} from '../neuralDraft';

// Native Qwen3.5 MTP head (src/decoder/mtpModel.ts): validate a file, attach it with Qwen3Engine.attachMtp(), generate with drafter 'mtp'.
export {
  decodeMtpModel, isMtpSafetensors, mtpExpectedTensors, mtpChunkRows, mtpRowPasses, mtpTailNeeded, MtpRowTracker,
  MtpAutoDraft, mtpDeviceProfile, isNvidiaAdapter, isAppleAdapter, MTP_AUTO_MAX, MTP_ROUND_COST, MTP_ROUND_COST_APPLE_K, MTP_AUTO_MAX_NVIDIA, MTP_ROUND_COST_NVIDIA,
  MTP_ARCH, MTP_FORMAT, MTP_DEFAULT_HOT,
  type MtpModel, type MtpShape, type MtpTensorInfo, type MtpDeviceProfile,
} from './mtpModel';

// Zero-decode linear and MLP scoring heads (src/decoder/scoreHead.ts): parse a head JSON, score via Qwen3Engine.scoreHead().
export {
  parseScoreHead, applyScoreHead, f16ToF32,
  type LinearScoreHead,
} from './scoreHead';

// Unmerged LoRA hot-swap (src/decoder/lora.ts): Qwen3Engine.loadLoraAdapter / setActiveLora / unloadLoraAdapter / getActiveLora / listLoraAdapters over PEFT adapters.
export {
  parsePeftAdapter, createSyntheticLoraAdapter, exportPeftAdapter, readSafetensors, writeSafetensors, tensorToF32, loraModuleDims, loraLayerModules, loraScale, loraKey, loraStats, packLoraWeights, resolveLoraSource,
  loraApplyRef, swigluLoraRef, loraDownWgsl, loraUpWgsl, loraSiluMulWgsl, loraDownParams, loraUpParams, loraDownGrid, loraUpGrid, loraName, loraTm, loraRj, transposeLoraB, buildLoraSitePack, LORA_SITE_MODS_MAX, loraToEngineOrder, deltaHeadSource, LORA_RJ_MAX, LORA_TM_MAX, LORA_WORKGROUP_BYTES, LORA_DENSE_MODULES, LORA_DELTA_MODULES,
  type LoraSource, type LoraAdapterData, type LoraPair, type LoraKernelOpts, type LoraModuleName,
} from './lora';
export { verifyLoraKernels, type LoraSelfTestRow } from './gguf/loraSelftest';

// v0.4 persistent prefix state (src/decoder/prefixState.ts, prefixOpfs.ts): Qwen3Engine.warm / exportPrefix / importPrefix, blobs kept in the browser's OPFS.
export {
  PREFIX_STATE_MAGIC, PREFIX_STATE_VERSION, PrefixStateError, prefixPayloadBytes, prefixPayloadParts, prefixFingerprint, encodePrefixState, decodePrefixState, validatePrefixState,
  type PrefixStateLayout, type PrefixStateHeader, type PrefixStateErrorCode, type PrefixPayloadPart, type DecodedPrefixState, type PrefixStateExpect,
} from './prefixState';
export { hasOpfs, savePrefixToOpfs, loadPrefixFromOpfs, deletePrefixFromOpfs, listPrefixesInOpfs, prefixOpfsFileName, PREFIX_OPFS_DIR } from './prefixOpfs';

// v0.4 generateMany (src/decoder/generateMany.ts): Qwen3Engine.generateMany (N streams, one batched trunk pass a step, per-column LoRA) and generateFields.
export {
  findStop, splitSharedPrefix, fieldQuestion, fieldStops, parseFieldValue, assembleFields, checkFields,
  type GenerateManyStream, type GenerateManyOptions, type GenerateManyFinish, type GenerateManyStreamResult, type GenerateManyMetrics, type GenerateManyResult,
  type FieldType, type FieldSpec, type FieldResult, type GenerateFieldsResult,
} from './generateMany';
export { planLoraColumnGroups, type LoraColumnGroup, type LoraColumnPlan } from './lora';
export { MS_MAX_COLS } from './kernels/deltanet';

// Direct GGUF loading (src/decoder/gguf): standard Hugging Face `.gguf` files with no export step; the weights stay in GGML blocks on the GPU.
import type { GgufSource } from './gguf/reader';
import type { GgufLoadOptions } from './gguf/load';
export {
  parseGguf, toByteSource, bytesSource, blobSource, httpRangeSource, GGML, GGML_TYPES, ggmlTypeName, rowBytes, type GgufSource, type GgufFile, type GgufTensorInfo, type ByteSource,
} from './gguf/reader';
export { ggufToConfig, GGUF_DENSE_ARCHS, GGUF_HYBRID_ARCHS, type GgufModelInfo } from './gguf/config';
export { ggufTokenizer, preTokenizerFor } from './gguf/tokenizer';
export { loadGgufModel, loadGgufMtpSideLoad, openGgufSource, checkMtpSideLoadFile, checkMtpSideLoadFits, MTP_SIDELOAD_MATCH_KEYS, unpermuteRopeRows, type GgufModel, type GgufLoadOptions, type GgufMtpSideLoad } from './gguf/load';
export {
  OPFS_CACHE_DIR, listCachedModels, deleteCachedModel, requestPersistentStorage, openOpfsCachedSource,
  cacheEntryId, canonicalCacheUrl, normalizeCacheOption, resolveMtpCacheOption, IncrementalSha256, sha256Hex,
  mergeRanges, missingRanges, isRangeCovered, coveredBytes, setOpfsCacheBackendForTest,
  type OpfsCacheOptions, type GgufCacheOption, type CachedModelInfo, type CacheMeta, type ByteRange, type OpfsCacheBackend, type OpfsFileHandleLike,
} from './gguf/opfsCache';
export { dequantTensor, repackForGpu, gpuQuant, GPU_QUANTS, SUPPORTED_GGML_TYPES, f16ToF32 as ggufF16ToF32, f32ToF16 as ggufF32ToF16 } from './gguf/dequant';
export { ggmlGemvWgsl, ggmlGemvGenericWgsl, ggmlQ1GemvWgsl, ggmlQ2GemvWgsl, ggmlQ2McWgsl, ggmlQ4FastWgsl, ggmlK1Wgsl, ggmlKMcWgsl, q2McGeom, q2McGroups, Q2_MC_GROUP, q2McEligible, Q2_MC_KL, Q4_FAST_GEOM, q4FastEligible, K1_GEOM, k1Eligible, kMcGeom, kMcEligible, isKMcGpuType, GGML_GEMV_MAX_C, Q2_FAST, ggmlGemvRowTile, ggmlGemvGrid, ggmlGemvParams, ggmlEmbedWgsl, ggmlGemvName, type GgmlGemvOpts, type Q1FastVariant, type Q2FastVariant, type Q2McGeom } from './gguf/wgsl';
export { ggmlGemmWgsl, ggmlGemmName, ggmlGemmGrid, ggmlGemmTile, ggmlGemmShort, GGML_GEMM_SHORT_T, type GgmlGemmOpts } from './gguf/gemm';
export { ggmlBlkWgsl, ggmlBlkName, ggmlBlkGrid, ggmlBlkPlan, GGML_BLK_FULL, GGML_BLK_SHORT, ggmlBlkTile, ggmlBlkSharedBytes, type GgmlBlkOpts, type GgmlBlkGeom } from './gguf/gemmBlk';
export { verifyGgmlKernels, verifyDraftRows, runFastGgmlSelfTest, randomBlocks, type SelfTestRow, type FastGgmlCase, type FastGgmlBlkCase, type FastGgmlSelfTestResult } from './gguf/selftest';
export { readHadamardMeta, hadamardWgsl, hadamardParams, hadamardGrid, hadamardName, hadamardStages, HADAMARD_MAX_BLOCK, HADAMARD_STAGE_BLOCK, hadamardForwardRef, hadamardInverseRef, whtBlocksInPlace, signOffset, gdnPermSource, type HadamardMeta, type GdnPerm } from './gguf/hadamard';

// Liquid LFM3 (src/decoder/lfm3): LFM3-Omni's text trunk and the d1 decision model, from their GGUFs.
export { Lfm3Engine, type Lfm3Options, type Lfm3Checkpoint } from './lfm3/engine';
export { readLfm3Config, type Lfm3Config } from './lfm3/config';
export { decisionPrompt, decisionAnswer, type Lfm3Question, type Lfm3Answer } from './lfm3/decision';

/** Load a standard `.gguf` (URL, ArrayBuffer, Blob / File) directly: no export step, no WASM. Defaults match `loadDecoder` (drafting off); GGUF prefill runs the tiled GGML GEMM in 256 token chunks. */
export function loadGguf(source: GgufSource, opts: EngineOptions & GgufLoadOptions = {}): Promise<Qwen3Engine> {
  return Qwen3Engine.loadGguf(source, { draft: 0, ...opts });
}
