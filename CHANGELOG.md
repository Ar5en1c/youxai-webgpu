# Changelog

## Unreleased

Added
- Unmerged LoRA hot-swap on the decoder engine: `loadLoraAdapter`, `setActiveLora`, `unloadLoraAdapter`, `getActiveLora`, `listLoraAdapters`. Reads PEFT adapters (F32, F16, BF16), targets q, k, v, o, gate, up and down projections plus `in_proj_qkv`, `in_proj_z` and `out_proj` on DeltaNet layers. With no adapter active no extra kernel runs. Prefix snapshots are scoped to the adapter that made them.
- Live Chrome run on `Ternary-Bonsai-2-2B-Q2_0.gguf` with the adapters swapped in under 1 ms. Receipt: `LIVE_LORA_HOTSWAP_AND_BONSAI2_2B_RECEIPT.md`.
- LoRA kernels reworked: token and rank tiled A pass, transposed and token tiled B pass, and one dispatch pair per matmul input instead of per module. Fast tier decode overhead on Ternary-Bonsai-2-2B went from 17.6% to 13.8% (r8) and from 27.8% to 17.4% (r32); a cold 1,630 token r32 prefill went from 8.85 s to 5.08 s (plain 4.50 s).
- LoRA on DeltaNet layers of models with fewer key than value heads (Qwen3.5-4B, 16 and 32): the adapter's value head blocks are re-ordered from the PEFT grouped order to the engine's tiled order at load.

Known limits
- gate and up adapters need a GGUF trunk. An active adapter costs decode speed (13.8% with r8, 17.4% with r32 on the fast tier in the receipt run).
- The unequal head DeltaNet LoRA path has no live run on a real 4B model yet, only a CPU reference test.

## 0.2.0

Added
- Direct GGUF v3 loader (`loadGguf`, `Qwen3Engine.loadGguf`) with no WASM. Weight types Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F16, F32, plus Q1_0 and Q2_0. Architectures: Qwen3, Llama 3.x, SmolLM2, Qwen2 with attention bias, Qwen3.5 hybrid DeltaNet. Receipt: `UNIVERSAL_GGUF_ENGINE_RECEIPT.md`, `SMALL_MODEL_BENCHMARK_MATRIX.md`.
- Tiled prefill GEMM on all three tiers. Qwen3-0.6B 141 token TTFT went from 1496 ms to 205 ms on the Apple M1 fast tier.
- 1-bit `Bonsai-8B` (`GGML_TYPE_Q1_0`) with a Q1_0 decode kernel and static YaRN RoPE. 31.7 tok/s on Apple M1 and 112.2 tok/s on RTX 5070, text equal to llama.cpp on 5 of 5 prompts, kernel test 136 of 136. Receipt: `BONSAI_8B_WEBGPU_Q1_0_RECEIPT.md`.
- `Ternary-Bonsai-2-4B` (`Q2_0`, `PQ2_0`, 512 point Walsh-Hadamard, DeltaNet with unequal key and value head counts). 28.26 tok/s plain decode on Apple M1, 12 of 12 prompts token exact against llama-server, kernel test 173 of 173. Cold TTFT for 1,630 tokens is 11.04 s and cached prefix TTFT is 1.76 s. The receipt's own speed gate is a KILL. Receipt: `BONSAI_2_4B_WEBGPU_GATE05_RECEIPT.md`.
- Three tier kernel router (`fast-sg32-f16`, `portable-wg-f16`, `portable-wg-f32`) selected from the adapter. Verified on Apple M1 Metal, Windows 11 D3D12 on an RTX 5070 and the SwiftShader CPU adapter. Receipt: `PORTABLE_WGSL_TIER_RECEIPT.md`.
- Prefill on the portable tiers is split into submits of at most 64 tokens (`portablePrefillSubmitChunk`) to stay under the Windows 2 s WDDM timeout. The fast tier keeps a single submit.
- `npm run build:pkg` builds an ESM bundle with `.d.ts` files into `dist/pkg`, exposed as `youxai-webgpu/pkg` and `youxai-webgpu/pkg/decoder`.

Changed
- Dense models no longer throw on adapters without subgroups or `shader-f16`.
- `loadGguf` honors `tokenizer.ggml.add_bos_token` and falls back to ChatML for an unknown chat template.

Not supported
- Q2_K, Q3_K, Q4_1, Q5_1, IQ4_NL, BF16 weight matrices, SentencePiece vocabularies, `PTQ1_0` on the GPU. The prefix cache and the drafters are not available on the GGUF path.

Not yet verified
- Real Intel or AMD GPUs, Safari, and long context with YaRN.
- v0.2.0 is not published on npm. Install from GitHub or build the package locally.

## 0.1.0

First public alpha: Qwen3.5-2B and Gemma 4 E2B on WebGPU, native MTP and EAGL1 exact speculative drafters.
