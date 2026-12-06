---
license: apache-2.0
base_model: google/gemma-4-E2B-it-qat-mobile-transformers
tags:
  - speculative-decoding
  - eagle
  - webgpu
  - research
  - youxai-labs
---

# Gemma 4 E2B EAGLE drafter (research only, slower than plain decode on WebGPU today)

Don't use this file for speed. On an Apple M1 in Chrome 158 it ran at 0.39x to 0.80x of plain decode. The drafter accepts well and the engine stays exact with it, but on the current Gemma WebGPU verify path a 2-column verify pass costs about 2.06x a plain step and a 4-column pass about 3.47x, so even a mean accepted length of 2.472 tokens can't pay for it. It's here for research and for a future cheaper verify kernel. Built by YouxAI Labs.

It was trained on the final-norm hidden states of Google's QAT mobile checkpoint (`google/gemma-4-E2B-it-qat-mobile-transformers`, commit `dd693ff40353f057ca5f07e945ad867f4afbf2ec`), which is the checkpoint the WebGPU engine reads.

- Engine source (Apache-2.0): https://github.com/Ar5en1c/youxai-webgpu
- Live demo: https://ar5en1c.github.io/youxai-webgpu/demo/
- Benchmark receipts: https://ar5en1c.github.io/ai-receipts/
- YouxAI: https://youxai.app
- Write-up: https://github.com/Ar5en1c/youxai-webgpu/blob/main/research/quant-drift/README.md

| file | bytes | SHA-256 |
|---|---:|---|
| `gemma4-e2b-eagle-w13b-v8k.eagl1` | 22,171,328 (21.14 MiB) | `db684b5ff2c3ade37d987a1823946822f38df39695cc286a5674ee3c96becf25` |

    shasum -a 256 gemma4-e2b-eagle-w13b-v8k.eagl1
    # db684b5ff2c3ade37d987a1823946822f38df39695cc286a5674ee3c96becf25

## Format

EAGL1 (see `src/neuralDraft.ts`). Hidden 1536, intermediate 2048, 8,192 draft rows over the 262,144-token target vocabulary, row 0 reserved for out-of-vocabulary tokens (maps to `<unk>`, id 3), up to 4 draft steps, group-32 4-bit weights with f16 scales. VRAM after upload on M1: 24,627,200 bytes.

## What it does measure well

Offline greedy replay on 8 held-out domains against the QAT target, next to an older drafter trained on bf16 features:

| drafter | alpha1 | tau at K=4 |
|---|---:|---:|
| older bf16-trained (16K vocabulary, 31.79 MiB) | 0.2002 | 1.252 |
| this drafter (21.14 MiB) | 0.5738 | 2.048 |

tau went up in all 8 domains (json 2.887, code_gen 2.451, tools 2.183, markdown 1.926, math 1.841, code_edit 1.706, prose 1.661, qa 1.548).

Live on Apple M1, Chrome 158: 84 of 84 runs matched plain greedy decoding by SHA-256 of the token ids, with 0 WebGPU errors. WGSL vs CPU parity held on 12 of 12 chains (max relative hidden error 3.00e-6).

## Training

Self-distilled from the QAT target on 2,016 public prompts (442,650 tokens) across 8 domains, K=1..4 rollout loss (softcapped KL + 0.5 CE + 0.3 cosine), 41,616 steps on one A100, group-32 4-bit export. No private or user data.

License: Apache-2.0, same as the Gemma 4 E2B base model.
