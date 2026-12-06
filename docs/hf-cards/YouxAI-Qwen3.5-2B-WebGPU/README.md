---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - webgpu
  - wgsl
  - speculative-decoding
  - gated-deltanet
  - gptq
  - 4-bit
  - youxai-labs
---

# Qwen3.5-2B for WebGPU (GPTQ 4-bit g32, 140K vocabulary)

Qwen3.5-2B weights packed for YouxAI WebGPU, a zero-dependency TypeScript and WGSL runtime that runs the model in a browser tab. This is the plain base model. GPTQ was calibrated on a broad public text corpus, and no LoRA or fine-tune is merged in. Built by YouxAI Labs.

- Engine source (Apache-2.0): https://github.com/Ar5en1c/youxai-webgpu
- Live demo: https://ar5en1c.github.io/youxai-webgpu/demo/
- Benchmark receipts: https://ar5en1c.github.io/ai-receipts/
- YouxAI: https://youxai.app
- Paired drafter: https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-Drafter-EAGL1

## Files

Export name: `qwen3.5-2b-g32-d8-v140k-broad`.

| file | bytes | SHA-256 |
|---|---:|---|
| `model.safetensors` | 1,086,869,400 | `b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535` |
| `tokenizer.json` (full, what the engine reads) | 12,807,982 | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| `tokenizer.compact.json` (140K list) | 3,948,245 | `5ed25717abd26af9c1e15f60ee30635648431f921aa20c07bc3c968b3e9b6c60` |
| `vocab_keep.json` | 876,343 | `4f2e577eea9ee21f84b812297a85ca5819f9917ea0b502fa16ca7aceb7f037b3` |
| `trim.json` | 257 | `79c2d005bf88f692206920302ca4dcbb1d64b2cf01aa444f0e66fe5b64446b32` |
| `config.json` | 1,939 | `954731508dd5c4a439df2942ac4b275bc6ed70e98cafb343a4a13884d07238fb` |
| `tokenizer_config.json` | 16,709 | `49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c` |
| `chat_template.jinja` | 7,755 | `273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80` |

    shasum -a 256 model.safetensors
    # b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535

## Format

- Linear layers are GPTQ 4-bit in groups of 32 with f16 scales. The FFN `down_proj` is int8.
- The embedding and the LM head are one tied matrix, stored 4-bit g32 like the other layers (`embed.qweight` is `U32 [140189, 256]`).
- The vocabulary keeps 140,189 of Qwen3.5's 248,320 tokens (English, code and Latin script). The trim takes the file from 1,211,436,224 to 1,086,869,400 bytes.
- `tokenizer.compact.json` keeps the kept tokens plus the merge-tree ancestors BPE needs to build them. Checked against `tokenizer.json` with `scripts/verify-compact-tokenizer.mjs` in the engine repo: 0 mismatches, all 140,189 kept ids decode to the same bytes, and every test prompt round-trips.

## Speed and output checks (Apple M1, Chrome 158)

Same-session shootout (Wave 0): one Apple M1, macOS 27.0.1, Chrome 158.0.8127.108, on battery with Low Power Mode off. Four demo prompts rendered to the same chat template string for every engine, greedy decode, 3 rounds per engine, a fresh Chrome profile per round. Weights came from a local server, so no number includes network time. Turbo uses the `qwen35-2b-w19a-bal-v8k.eagl1` drafter.

| engine | mean tok/s | vs Transformers.js | vs WebLLM | Chrome RAM peak | runtime JS + WASM |
|---|---:|---:|---:|---:|---:|
| YouxAI WebGPU plain, this repo | 47.58 | 2.01x | 3.23x | 2.54 GB | 249 KB, 0 B WASM |
| YouxAI WebGPU Turbo, this repo + EAGL1 drafter at K=2 | 80.73 | 3.40x | 5.47x | 2.54 GB | 249 KB, 0 B WASM |
| Transformers.js 4.3.2 (q4f16) | 23.72 | 1.00x | 1.61x | 5.59 GB | 27.6 MB |
| WebLLM 0.2.89 (q4f16_1) | 14.75 | 0.62x | 1.00x | 3.60 GB | 13.5 MB |

Turbo per prompt: JSON 86.63, Math 95.32, Code 83.84, Prose 57.15 tok/s. Turbo output had the same SHA-256 as plain greedy decode on 12 of 12 pairs.

Output checks on the same runs: JSON extraction got 4 of 4 people exactly. The code refactor matched the original function on 7 of 7 inputs (Transformers.js 7/7, WebLLM 3/7). Math stops at the 200 token cap on every engine.

Receipt: https://github.com/Ar5en1c/youxai-webgpu/blob/main/demo/public/receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json

Caveats. Each engine runs its own 4-bit build, so outputs differ. The other two engines use the full vocabulary, and a smaller vocabulary makes the output layer cheaper. By byte arithmetic the 108,131 dropped rows would add 124.6 MB of head reads per token, about 2.35 ms per step on the M1, so a full-vocabulary build would plain decode at about 42.8 tok/s, about 1.80x Transformers.js and 2.90x WebLLM. An earlier same-session M1 run with a full 248K-vocabulary export (round-to-nearest head, older drafter) was 9.1% slower plain and 8.2% slower with the drafter than the 140K build, in line with that ~10% byte-arithmetic bound. Memory is the Chrome process footprint, not GPU memory. It's one Mac and four prompts.

## Known limits

- The engine's hybrid kernels need WebGPU subgroups exactly 32 lanes wide plus `shader-f16`. Today that means Apple Silicon or NVIDIA in desktop Chrome or Edge. Intel, 64-wide AMD, Safari and iOS don't run it yet.
- The model can't emit the 108,131 dropped tokens. On the test prompts the 140K list takes 2.85% more tokens than the full vocabulary.

## Use

    import { loadDecoder, decodeEagleModel } from 'youxai-webgpu';
    const engine = await loadDecoder('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main', { maxContext: 4096 });
    const url = 'https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-Drafter-EAGL1/resolve/main/qwen35-2b-w19a-bal-v8k.eagl1';
    engine.attachEagle(decodeEagleModel(new Uint8Array(await (await fetch(url)).arrayBuffer())), { initialK: 2, minK: 2, maxK: 2, missCooldownThreshold: 1e9, cooldownSteps: 0, reuseHidden: true });
    for await (const chunk of engine.generate(messages, { maxNewTokens: 256, drafter: 'eagle', draft: 2, gpuResident: 2, gpuResidentDepth: 2 })) {
      console.log(chunk.text);
    }

## Earlier build

This repo replaces `Ar5en1c/qwen3.5-2b-g32-d8-v64k-w8e`, a 64K vocabulary build with a job-scoring fine-tune merged in. That repo stays up and is marked archived.

License: Apache-2.0, same as `Qwen/Qwen3.5-2B` (see `LICENSE`).
