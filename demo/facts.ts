// SPDX-License-Identifier: Apache-2.0
// Numbers for the rewind and quant-drift explainers. Each one is copied from a receipt in
// research/quant-drift/receipts (file named next to it) or from the repo README.

// qwen35-2b-w14a-m1-stage-profile.json, profile block, Apple M1, Chrome 158.
export const STAGE = {
  draftMs: 0.885, // one K=2 drafter call
  verifyMs: 21.856, // one 3-column verify pass
  commitMs: 0.71, // full accept (README)
  replayMs: 1.01, // partial accept, low end (README: 1.01 to 1.41 ms)
  replayMsHigh: 1.41,
  sideBufferMB: 18.9,
  projBufferMB: 4.7,
} as const;

export type DriftBar = { label: string; detail: string; cos: number; argmax: number; tone: 'ref' | 'ptq' | 'cliff' };

export const DRIFT: Record<'qwen' | 'gemma', {
  name: string; arch: string; positions: string; source: string; bars: DriftBar[]; note: string;
}> = {
  // qwen35-2b-sim4-vs-fp32-confound.json
  qwen: {
    name: 'Qwen3.5-2B',
    arch: 'hybrid Gated DeltaNet + attention',
    positions: '5,128 identical-prefix positions, 30 prompts, CPU fp32 reference',
    source: 'research/quant-drift/receipts/qwen35-2b-sim4-vs-fp32-confound.json',
    bars: [
      { label: 'bf16', detail: 'bf16 vs fp32', cos: 0.9997, argmax: 98.81, tone: 'ref' },
      { label: '4-bit PTQ', detail: 'GPTQ 4-bit g32, the engine weights', cos: 0.8667, argmax: 75.99, tone: 'ptq' },
    ],
    note: 'bf16 barely moves the hidden states. The 4-bit weights the browser actually runs move them a lot, so the EAGL1 drafter was retrained on the 4-bit engine’s own features.',
  },
  // gemma4-e2b-drift.json
  gemma: {
    name: 'Gemma 4 E2B',
    arch: 'Transformer with per-layer embeddings',
    positions: '6,797 positions, 33 prompts, TF32 off',
    source: 'research/quant-drift/receipts/gemma4-e2b-drift.json',
    bars: [
      { label: 'bf16', detail: 'bf16 vs fp32', cos: 0.9998, argmax: 99.21, tone: 'ref' },
      { label: '4-bit PTQ', detail: 'plain 4-bit g32 PTQ', cos: 0.9008, argmax: 82.42, tone: 'ptq' },
      { label: 'qat_mobile', detail: 'Google’s shipped 2/4/8-bit QAT checkpoint', cos: 0.4896, argmax: 78.28, tone: 'cliff' },
    ],
    note: 'The QAT checkpoint keeps most argmax decisions (78.28%) but turns the final-norm feature space a long way. A drafter trained on bf16 features falls off that cliff.',
  },
};

// gemma4-e2b-w13b-train-v8k.json, offline replay on 8 held-out domains.
export const RECOVERY = {
  before: { label: 'bf16-trained drafter', tau: 1.252, alpha1: 0.2002 },
  after: { label: 'qat-trained v8k drafter', tau: 2.048, alpha1: 0.5738 },
  domainsUp: '8 of 8',
  liveExact: '84/84',
  source: 'research/quant-drift/receipts/gemma4-e2b-w13b-train-v8k.json',
} as const;
