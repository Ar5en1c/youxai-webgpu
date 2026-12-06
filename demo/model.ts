// SPDX-License-Identifier: Apache-2.0
// The weights the page ships, in one place. The hero key, the launch bay, the facts registry and the card all read
// their sizes from here, so a new export changes one object.
//
// Default weights: the zero-LoRA clean base export `qwen3.5-2b-g32-d8-v140k-broad` (GPTQ 4-bit g32 on a broad public
// corpus, int8 down_proj, 140,189 of Qwen3.5's 248,320 vocabulary rows). The Hugging Face repo is uploaded right before
// the public push; until then, point ?model= at a local copy of the folder. The drafter repo will be renamed from
// `Ar5en1c/qwen35-2b-eagle-w12a-v8k` (same file, same SHA-256) right before the public push, so Hugging Face redirects
// the old name.
export const MODEL_CONFIG = {
  repo: 'Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU',
  weightsName: 'qwen3.5-2b-g32-d8-v140k-broad',
  weightsSha256: 'b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535',
  weightsBytes: 1_086_869_400,
  tokenizerBytes: 12_807_982,
  drafterRepo: 'Ar5en1c/YouxAI-Qwen3.5-2B-Drafter-EAGL1',
  drafterFile: 'qwen35-2b-eagle-w12a-v8k.eagl1',
  drafterSha256: '81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3',
  drafterBytes: 27_190_992,
  vocabKept: 140_189,
  vocabFull: 248_320,
  K: 2,
} as const;

export const DEFAULT_MODEL = `https://huggingface.co/${MODEL_CONFIG.repo}/resolve/main`;
export const DEFAULT_DRAFTER = `https://huggingface.co/${MODEL_CONFIG.drafterRepo}/resolve/main/${MODEL_CONFIG.drafterFile}`;

/** Bytes a first visit downloads: weights, tokenizer and drafter. */
export const downloadBytes = (): number => MODEL_CONFIG.weightsBytes + MODEL_CONFIG.tokenizerBytes + MODEL_CONFIG.drafterBytes;

/** Decimal units, as the receipts and the README print them: 1.13 GB, 27.2 MB, 253 KB. */
export function bytes(b: number): string {
  if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(b >= 1e8 ? 0 : 1)} MB`;
  if (b >= 1e3) return `${Math.floor(b / 1e3)} KB`;
  return `${b} B`;
}
