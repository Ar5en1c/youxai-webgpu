// SPDX-License-Identifier: Apache-2.0
// The weights the page ships, in one place. The hero key, the launch bay, the facts registry and the card all read
// their sizes from here, so a new export changes one object.
//
// Default weights: the zero-LoRA clean base export `qwen3.5-2b-g32-d8-v140k-broad` (GPTQ 4-bit g32 on a broad public
// corpus, int8 down_proj, 140,189 of Qwen3.5's 248,320 vocabulary rows). ?model= points the page at another copy.
// Default drafter: `mtp-q4-hot16k.safetensors`, Qwen3.5-2B's own 1-layer MTP head exported to the engine's 4-bit g32
// layout (tools/export_mtp_head.py), with no training. Its 16K hot vocabulary head is gathered on the GPU from the tied
// embedding table the weights already hold, so only the layer itself and the hot ranking are downloaded. It sits in the
// model repo next to the weights.
// The trained EAGL1 drafter, `qwen35-2b-w19a-bal-v8k.eagl1` (Lane 19A, the drafter of the Wave 0 receipts), still loads
// with ?drafter= and stays in its own repo. The page tells the two formats apart by their bytes.
export const MODEL_CONFIG = {
  repo: 'Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU',
  weightsName: 'qwen3.5-2b-g32-d8-v140k-broad',
  weightsSha256: 'b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535',
  weightsBytes: 1_086_869_400,
  tokenizerBytes: 12_807_982,
  drafterRepo: 'Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU',
  drafterFile: 'mtp-q4-hot16k.safetensors',
  drafterSha256: '034563b4ec7dfcc89040cf872722b9231e0f74e39f2b31791c93feb1ff8e6590',
  drafterBytes: 34_516_792,
  drafterKind: 'mtp',
  /** Rows of the MTP head's hot vocabulary head, gathered from the tied embedding table at load. */
  mtpHot: 16_384,
  eagleRepo: 'Ar5en1c/YouxAI-Qwen3.5-2B-Drafter-EAGL1',
  eagleFile: 'qwen35-2b-w19a-bal-v8k.eagl1',
  eagleSha256: 'a06293c2b03649ee64e758351d952243117b16e9a10f31195751877a33aec624',
  eagleBytes: 27_190_992,
  vocabKept: 140_189,
  vocabFull: 248_320,
  K: 2,
} as const;

export type DrafterKind = 'mtp' | 'eagle';

export const DEFAULT_MODEL = `https://huggingface.co/${MODEL_CONFIG.repo}/resolve/main`;
export const DEFAULT_DRAFTER = `https://huggingface.co/${MODEL_CONFIG.drafterRepo}/resolve/main/${MODEL_CONFIG.drafterFile}`;
/** The trained EAGL1 drafter, for ?drafter= (with its own ?sha=). */
export const EAGLE_DRAFTER = `https://huggingface.co/${MODEL_CONFIG.eagleRepo}/resolve/main/${MODEL_CONFIG.eagleFile}`;

/** Bytes a first visit downloads: weights, tokenizer and drafter. */
export const downloadBytes = (): number => MODEL_CONFIG.weightsBytes + MODEL_CONFIG.tokenizerBytes + MODEL_CONFIG.drafterBytes;

/** Decimal units, as the receipts and the README print them: 1.13 GB, 27.2 MB, 253 KB. */
export function bytes(b: number): string {
  if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(b >= 1e8 ? 0 : 1)} MB`;
  if (b >= 1e3) return `${Math.floor(b / 1e3)} KB`;
  return `${b} B`;
}
