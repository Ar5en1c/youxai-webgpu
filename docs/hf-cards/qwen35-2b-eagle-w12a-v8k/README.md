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
| `qwen35-2b-eagle-w12a-v8k.eagl1` | 27,190,992 (25.93 MiB) | `81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3` |

    shasum -a 256 qwen35-2b-eagle-w12a-v8k.eagl1
    # 81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3

This repo used to be `Ar5en1c/qwen35-2b-eagle-w12a-v8k`. The file and its SHA-256 didn't change, and the old URL redirects here.

## Format

EAGL1: a 12-byte header (`EAGL1\0\0\0` plus a u32 JSON length), a JSON header, then a 16-byte aligned payload. Reader and writer: `decodeEagleModel` / `encodeEagleModel` in `src/neuralDraft.ts`. Hidden 2048, intermediate 1024, 8,192 hot draft tokens, up to 4 draft steps, group-32 4-bit weights with f16 scales. VRAM after upload: 30,203,904 bytes.

The draft-to-target map uses Qwen3.5's original 248,320-token ids, so the same file works with the 140K vocabulary weights in `Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU` without a remap.

## Measured (Apple M1, Chrome 158, AC power, K=2, greedy)

Lane 17A same-session shootout with `qwen3.5-2b-g32-d8-v140k-broad` and GPU-resident rounds (`gpuResident: 2, gpuResidentDepth: 2`), four demo prompts, 3 rounds:

| prompt | plain tok/s | with drafter tok/s | speedup |
|---|---:|---:|---:|
| JSON | 47.28 | 86.21 | 1.82x |
| Math | 47.91 | 84.80 | 1.77x |
| Code | 47.83 | 78.65 | 1.64x |
| Prose | 47.82 | 54.52 | 1.14x |
| mean | 47.71 | 76.05 | 1.59x |

Every drafter run had the same SHA-256 as plain greedy decode (12 of 12 pairs). Receipt: https://github.com/Ar5en1c/youxai-webgpu/blob/main/demo/public/receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json

The gain depends on the text. Structured and copy-heavy output accepts more drafts than open-ended prose.

## Why this file is still the default

We tested two replacements on the earlier 64K vocabulary weights, a wider drafter trained with exact-grid quantization-aware training and a single-pass parallel drafter (P-EAGLE). Neither beat this file on a live M1, so it stays. K=3 was slower than K=2 on the M1.

## Training

Self-distilled transcripts from the quantized target, K=1..4 rollout loss (KL + 0.5 CE + 0.3 cosine feature loss), group-32 4-bit export. Training prompts were synthetic and public prompts across 8 domains, with no user data.

## Use

    import { loadDecoder, decodeEagleModel } from 'youxai-webgpu';
    const engine = await loadDecoder('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main', { maxContext: 4096 });
    const bytes = new Uint8Array(await (await fetch(DRAFTER_URL)).arrayBuffer());
    engine.attachEagle(decodeEagleModel(bytes), { initialK: 2, minK: 2, maxK: 2 });
    for await (const chunk of engine.generate(messages, { maxNewTokens: 256, draft: 2, drafter: 'eagle', gpuResident: 2, gpuResidentDepth: 2 })) {
      console.log(chunk.text);
    }

License: Apache-2.0.
