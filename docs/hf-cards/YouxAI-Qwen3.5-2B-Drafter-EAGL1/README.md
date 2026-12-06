---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - speculative-decoding
  - eagle
  - webgpu
  - gated-deltanet
  - youxai-labs
---

# Qwen3.5-2B EAGLE drafter, 8K draft vocabulary, 4-bit (EAGL1)

A small EAGLE-style draft head that speeds up Qwen3.5-2B in the browser. It was trained on the hidden states of the 4-bit weights the WebGPU engine runs, not on bf16 features. Built by YouxAI Labs.

- Engine source (Apache-2.0): https://github.com/Ar5en1c/youxai-webgpu
- Live demo: https://ar5en1c.github.io/youxai-webgpu/demo/
- Benchmark receipts: https://ar5en1c.github.io/ai-receipts/
- YouxAI: https://youxai.app
- Target weights: https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU

| file | bytes | SHA-256 |
|---|---:|---|
| `qwen35-2b-w19a-bal-v8k.eagl1` (default) | 27,190,992 (25.93 MiB) | `a06293c2b03649ee64e758351d952243117b16e9a10f31195751877a33aec624` |
| `qwen35-2b-eagle-w12a-v8k.eagl1` (earlier) | 27,190,992 (25.93 MiB) | `81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3` |

    shasum -a 256 qwen35-2b-w19a-bal-v8k.eagl1
    # a06293c2b03649ee64e758351d952243117b16e9a10f31195751877a33aec624

The demo and the engine README use `qwen35-2b-w19a-bal-v8k.eagl1`. The earlier `qwen35-2b-eagle-w12a-v8k.eagl1` stays in this repo unchanged, so old links and pinned SHA-256 checks keep working. This repo used to be `Ar5en1c/qwen35-2b-eagle-w12a-v8k`, and the old URL redirects here.

## Format

EAGL1: a 12-byte header (`EAGL1\0\0\0` plus a u32 JSON length), a JSON header, then a 16-byte aligned payload. Reader and writer: `decodeEagleModel` / `encodeEagleModel` in `src/neuralDraft.ts`. Hidden 2048, intermediate 1024, 8,192 hot draft tokens, up to 4 draft steps, group-32 4-bit weights with f16 scales. Both files have the same shape and size.

The draft-to-target map uses Qwen3.5's original 248,320-token ids, so either file works with the 140K vocabulary weights in `Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU` without a remap.

## Measured (Apple M1, Chrome 158, K=2, greedy)

Wave 0 same-session shootout with `qwen3.5-2b-g32-d8-v140k-broad` and GPU-resident rounds (`gpuResident: 2, gpuResidentDepth: 2`), four demo prompts, 3 rounds, on battery with Low Power Mode off:

| prompt | plain tok/s | with `w19a-bal` tok/s | speedup | tau |
|---|---:|---:|---:|---:|
| JSON | 46.83 | 86.63 | 1.85x | 2.18 |
| Math | 46.81 | 95.32 | 2.04x | 2.38 |
| Code | 48.37 | 83.84 | 1.73x | 2.11 |
| Prose | 48.32 | 57.15 | 1.18x | 1.43 |
| mean | 47.58 | 80.73 | 1.70x | |

Every drafter run had the same SHA-256 as plain greedy decode (12 of 12 pairs). Receipt: https://github.com/Ar5en1c/youxai-webgpu/blob/main/demo/public/receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json

The earlier `w12a` file measured 76.05 tok/s mean (47.71 plain, 1.59x) on the same weights in a separate session on AC power, also 12 of 12 exact. Receipt: https://github.com/Ar5en1c/youxai-webgpu/blob/main/demo/public/receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json

The gain depends on the text. Structured and copy-heavy output accepts more drafts than open-ended prose. K=3 was slower than K=2 on the M1 with the earlier file.

## Training

Lineage, stated plainly: `w19a-bal` was warm-started from `w12a_v8k`, which was first trained in Wave 12A against an earlier fine-tuned target (`v64k-w8e`). For `w19a-bal`, the 6,399 hot ids shared with `w12a_v8k` started from its rows, and the drafter was then trained on 1,914,476 tokens of self-distilled transcripts from the zero-LoRA `v140k-broad` target (all 8,100 training prompts, no time cap), with a domain-balanced hot list and equal sampling across JSON, math, code and prose.

Loss: K=1..4 rollout loss (KL + 0.5 CE + 0.3 cosine feature loss), then group-32 4-bit export. Teacher features came from the dequantized engine weights in fp32. The checkpoint was picked by macro mean tau on a held-out test split, chosen before the M1 run and never on the bench prompts. Training prompts were synthetic and public prompts across 8 domains, with no user data.

## Use

    import { loadDecoder, decodeEagleModel } from 'youxai-webgpu';
    const engine = await loadDecoder('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main', { maxContext: 4096 });
    const url = 'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-Drafter-EAGL1/resolve/main/qwen35-2b-w19a-bal-v8k.eagl1';
    const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
    engine.attachEagle(decodeEagleModel(bytes), { initialK: 2, minK: 2, maxK: 2, missCooldownThreshold: 1e9, cooldownSteps: 0, reuseHidden: true });
    for await (const chunk of engine.generate(messages, { maxNewTokens: 256, draft: 2, drafter: 'eagle', gpuResident: 2, gpuResidentDepth: 2 })) {
      console.log(chunk.text);
    }

License: Apache-2.0.
