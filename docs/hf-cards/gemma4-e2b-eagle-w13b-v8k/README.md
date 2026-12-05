---
license: apache-2.0
base_model: google/gemma-4-E2B-it-qat-mobile-transformers
tags:
  - speculative-decoding
  - eagle
  - webgpu
library_name: gemma4-webgpu-engine
---

# Gemma 4 E2B EAGLE drafter, v8k, 4-bit (EAGL1)

A small EAGLE-style draft head for Gemma 4 E2B, trained on the final-norm hidden states of Google's shipped QAT mobile checkpoint (`google/gemma-4-E2B-it-qat-mobile-transformers`, commit `dd693ff40353f057ca5f07e945ad867f4afbf2ec`). That is the checkpoint the WebGPU engine reads.

| file | bytes | SHA-256 |
|---|---:|---|
| `gemma4-e2b-eagle-w13b-v8k.eagl1` | 22,171,328 (21.14 MiB) | `db684b5ff2c3ade37d987a1823946822f38df39695cc286a5674ee3c96becf25` |

```bash
shasum -a 256 gemma4-e2b-eagle-w13b-v8k.eagl1
# db684b5ff2c3ade37d987a1823946822f38df39695cc286a5674ee3c96becf25
```

## Read this first: no wall-clock speedup yet

This drafter accepts well, and the engine stays exact with it, but on the current Gemma WebGPU verify path it makes decoding slower, not faster. On an Apple M1 in Chrome 158 it ran at 0.39x to 0.80x of plain decode. The verify pass for 2 columns costs about 2.06x a plain step, and for 4 columns about 3.47x, so even a tau of 2.472 can't pay for it. The file is published for research and for a future cheaper verify kernel. Details: `research/quant-drift/README.md`.

## Format

EAGL1 (see `src/neuralDraft.ts`). Config: hidden 1536, intermediate 2048, draft vocabulary 8,192 rows over the 262,144 token target vocabulary, row 0 reserved for out-of-vocabulary tokens (maps to `<unk>`, id 3), max 4 draft steps, group size 32, f16 scales, SiLU. VRAM after upload on M1: 24,627,200 bytes.

## Measured

Offline greedy replay on 8 held-out domains against the QAT target, compared with an older drafter trained on bf16 features:

| drafter | alpha1 | tau at K=4 |
|---|---:|---:|
| older bf16-trained (16K vocabulary, 31.79 MiB) | 0.2002 | 1.252 |
| this v8k drafter (21.14 MiB) | 0.5738 | 2.048 |

tau improved in all 8 domains (json 2.887, code_gen 2.451, tools 2.183, markdown 1.926, math 1.841, code_edit 1.706, prose 1.661, qa 1.548).

Live on Apple M1, Chrome 158: 84/84 runs matched plain greedy decode by SHA-256 of the token ids, 0 WebGPU errors, 0 device losses. WGSL vs CPU parity 12/12 chains, max relative hidden error 3.00e-6. CPU probe parity 12/12 exact 4-step chains.

## Training

Self-distilled from the QAT target on 2,016 public prompts (442,650 tokens) across 8 domains, K=1..4 rollout loss (softcapped KL + 0.5 CE + 0.3 cosine), 41,616 steps (20 minutes on one A100), group-32 4-bit export. No private or user data.

Source and license: Apache-2.0, https://github.com/Ar5en1c/gemma4-webgpu-engine. Gemma model use is subject to Google's Gemma terms.
