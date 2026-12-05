---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
tags:
  - speculative-decoding
  - eagle
  - webgpu
  - gated-deltanet
library_name: gemma4-webgpu-engine
---

# Qwen3.5-2B EAGLE drafter, v8k, 4-bit (EAGL1)

A small EAGLE-style draft head for speculative decoding of Qwen3.5-2B in the browser. It was trained on the hidden states of the 4-bit engine weights the WebGPU engine actually runs, not on bf16 features.

| file | bytes | SHA-256 |
|---|---:|---|
| `qwen35-2b-eagle-w12a-v8k.eagl1` | 27,190,992 (25.93 MiB) | `81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3` |

Check the download before you use it:

```bash
shasum -a 256 qwen35-2b-eagle-w12a-v8k.eagl1
# 81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3
```

## Format

EAGL1 is a 12-byte header (`EAGL1\0\0\0` + u32 JSON length), a JSON header and a 16-byte aligned payload. The reader and writer are `decodeEagleModel` / `encodeEagleModel` in `src/neuralDraft.ts` and `read_eagl1` / `write_eagl1` in `research/quant-drift/w12a_common.py`.

Config: hidden 2048, intermediate 1024, draft vocabulary 8,192 hot tokens mapped onto the 248,320 token target vocabulary, max 4 draft steps, group size 32, f16 scales, SiLU, fc fusion of hidden state and token embedding. VRAM after upload: 30,203,904 bytes (30.2 MB).

## Target

It drafts for `qwen3.5-2b-g32-d8-v64k-w8e`, the engine's export of Qwen/Qwen3.5-2B (GPTQ 4-bit g32, int8 `down_proj`, 64K vocabulary trim). Build it with `scripts/export-qwen35-g32.py` and `scripts/trim-vocab-g32.py`. Against other weights the drafter still runs, and outputs stay exact, but acceptance will be lower.

## Measured (Apple M1, Chrome 158, AC power, K=2, greedy)

| prompt | plain tok/s | with drafter tok/s | speedup |
|---|---:|---:|---:|
| json_autofill | 50.44 | 97.47 | 1.93x |
| cold_math | 53.00 | 93.22 | 1.76x |
| code_edit | 52.77 | 79.31 | 1.50x |
| cover_letter | 49.47 | 75.50 | 1.53x |
| essay | 52.98 | 66.73 | 1.26x |
| cold_general | 50.32 | 62.94 | 1.25x |
| mean | 51.50 | 79.20 | 1.54x |

- Median drafter call at K=2: 1.5 ms.
- 72/72 runs produced the same token ids as plain greedy decode.
- WGSL vs CPU parity 8/8 chains, max relative hidden error 2.7e-6.

These are 6 prompts on one machine. Your speedup depends on the text: copy-heavy and structured output accept more drafts than open-ended prose.

## Training

Self-distilled transcripts from the sim4 target (the dequantized engine weights inside the Hugging Face model), K=1..4 rollout loss (KL + 0.5 CE + 0.3 cosine feature loss), group-32 4-bit export. Scripts: `research/quant-drift/w12a_gen.py` and `w12a_train.py`. Training prompts were synthetic and public prompts across 8 domains; no user data.

## Use

```ts
import { loadDecoder, decodeEagleModel } from './src/decoder';

const engine = await loadDecoder(MODEL_BASE_URL, { maxContext: 4096 });
const bytes = new Uint8Array(await (await fetch(DRAFTER_URL)).arrayBuffer());
engine.attachEagle(decodeEagleModel(bytes), { initialK: 2, minK: 2, maxK: 2 });
for await (const chunk of engine.generate(messages, { maxNewTokens: 256, draft: 2, drafter: 'eagle' })) {
  console.log(chunk.text);
}
```

`MODEL_BASE_URL` serves `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab_keep.json` and `model.safetensors` (999,099,472 bytes, SHA-256 `95359260b3f2aa6c3d2e639953fdbad5d3a9b689c1535b9c1f374e6ad67f794c` for our export).

Source and license: Apache-2.0, https://github.com/Ar5en1c/gemma4-webgpu-engine
