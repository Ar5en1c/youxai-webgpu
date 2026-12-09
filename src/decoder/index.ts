// SPDX-License-Identifier: Apache-2.0
// Public surface of the decoder family engine: Llama 3.2, Qwen3, Phi-4-mini and SmolLM3 over
// purrview-g32 weights (tools/export_g32.py). The model comes from the served config.json.
import { Qwen3Engine, type EngineOptions } from './engine';
export {
  Qwen3Engine, Qwen3Engine as DecoderEngine, type EngineOptions as DecoderEngineOptions, isSubgroupSizeSupported,
  DecoderVramTracker, decoderKvBytes, decoderKvRowBytes, decoderPrefixLayout, decoderScratchBytes, decoderActivationBytes,
  resolvePrefixCacheOptions, resolveGemmOptions, createDecoderPrefixCopyBackend,
  type DecoderVramReport, type DecoderVramCategory, type DecoderLiveKv, type DecoderPrefixRequest, type DecoderGenerateOptions,
} from './engine';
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
  decodeMtpModel, isMtpSafetensors, mtpExpectedTensors, mtpChunkRows, mtpRowPasses, mtpTailNeeded, MtpRowTracker, MTP_ARCH, MTP_FORMAT, MTP_DEFAULT_HOT,
  type MtpModel, type MtpShape, type MtpTensorInfo,
} from './mtpModel';

// Zero-decode linear and MLP scoring heads (src/decoder/scoreHead.ts): parse a head JSON, score via Qwen3Engine.scoreHead().
export {
  parseScoreHead, applyScoreHead, f16ToF32,
  type LinearScoreHead,
} from './scoreHead';
