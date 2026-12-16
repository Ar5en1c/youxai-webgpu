# Universal small-model engine receipt

Branch `feat/universal-gguf-small-models` (from `feat/portable-wgsl-tier` at 4393eb3). Local only: nothing pushed, nothing published.
Hardware: Apple M1, Google Chrome (WebGPU, `shader-f16` and fixed 32-lane `subgroups` available), 0.00 Colab CUs.

## What changed

1. Dense models (Qwen3, Llama 3.x, SmolLM2 / SmolLM3, Phi-3 / Phi-4-mini) now run on all three tiers. The hybrid-only throw in `Qwen3Engine.load` is gone.
   - `fast-sg32-f16` is untouched: the f16 kernel text is byte identical to 4393eb3 (168 kernel builds hashed before and after).
   - `portable-wg-f16`: no `subgroup*` tokens in any dense kernel.
   - `portable-wg-f32`: no `enable f16`, no `f16` type, no `subgroup*`. The KV cache is the same f16 values stored as packed u32 pairs (`pack2x16float` on store, `unpack2x16float` on read), so the bytes per position do not change. The prefill K tile is a packed `vec2<u32>`, the same 8 bytes per vec4 as the f16 tile, so workgroup memory stays inside 16,384 B.
   - Dense prefill on the portable tiers is cut into `portablePrefillSubmitChunk` token submits (default 64, minimum 8), one `device.queue.submit()` each, same as the hybrid path. `fast-sg32-f16` keeps one encoder.
2. Direct GGUF v3 loader in `src/decoder/gguf/` (no dependencies, no WASM): header, tokenizer, `ModelConfig` and weights come from an unmodified `.gguf` given as a URL (HTTP Range), `ArrayBuffer` / typed array, or `Blob` / `File`.
   - API: `loadGguf(source, opts)` and `Qwen3Engine.loadGguf(source, opts)`, exported from `src/decoder/index.ts` and re-exported by `src/index.ts`.
   - Weights stay in GGML blocks on the GPU. Q4_0 (18 to 20 B), Q8_0 (34 to 36 B) and Q6_K (210 to 212 B) blocks are padded to whole words at upload (a copy, bit exact); Q4_K, Q5_K, F16 and F32 are used as stored.
   - Kernels: `src/decoder/gguf/wgsl.ts` (GEMV store / add / swiglu for C = 1..8 columns, embedding gather) on all three tiers.

Backward compatibility: `loadDecoder`, `Qwen3Engine.load`, `scoreHead` and every existing export are unchanged in signature. One existing test case encoded the removed throw (a dense model on an adapter without shader-f16 must fail) and was updated to the new behaviour in `demo-security-hardware.node.ts`.

## Supported

| Area | Supported |
|---|---|
| Architectures (weights run) | `llama` (Llama 3.x, SmolLM2), `qwen3`, `qwen2` without attention bias, `phi3` (Phi-4-mini), `smollm3` |
| Architectures (metadata only) | `qwen35` maps to `ModelConfig.hybrid`; its SSM tensors are not wired, `loadGguf` refuses it with a clear error |
| GGML weight types | Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, F16, F32 |
| Tokenizers | byte-level BPE (`tokenizer.ggml.model` = gpt2) with pre-tokenizers qwen2, qwen35, llama-bpe, gpt-4o, smollm, gpt-2 |
| Chat templates | read from the file's `chat_template`: Qwen3, Qwen3.5, ChatML, Llama 3, Phi, SmolLM3 styles |
| Tiers | fast-sg32-f16, portable-wg-f16, portable-wg-f32 |

Not supported: Q2_0 (not implemented), Q2_K, Q3_K, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, BF16 weight matrices; SentencePiece vocabularies (Phi-3-mini, Llama 2); head_dim other than 64 or 128 (Phi-3-mini is 96); attention bias (Qwen2.5); yarn rope scaling; hybrid qwen35 tensors; prefix cache, `kvQuant: 'q8_0'` on the f32 tier, and the neural / MTP drafters on the GGUF path. Q4_K_M files of models whose hidden size is not a multiple of 256 (SmolLM2-360M, hidden 960) contain fallback types (Q5_0, Q4_0, IQ4_NL) that are not all supported; the SmolLM2 run below uses its Q8_0 file.

## Offline gates

- `npm run typecheck`: 0 errors.
- `npm test`: all 12 existing suites plus the new `universal-gguf-small-models` suite pass (16 checks): dense kernel token sweeps per tier, workgroup memory under 16,384 B, per-chunk submit counts (mock device), synthetic GGUF v3 round trip from bytes, a Blob and HTTP Range (Q4_K, Q6_K, Q8_0, F16, F32), CPU dequantizer against hand computed blocks and against a mirror of the kernels' index math on the GPU layout, `ModelConfig` mapping for Llama 3.2 1B, SmolLM2 360M, Qwen3 0.6B, SmolLM3 3B and Phi-4-mini, tokenizer round trip and chat templates, RoPE row un-permutation, GGML WGSL token checks per tier.

## Live Apple M1 Chrome, real GGUF, 3 tiers

Model 1: unsloth/Qwen3-0.6B-GGUF `Qwen3-0.6B-Q4_K_M.gguf` (396,705,472 B; 168 Q4_K and 29 Q6_K matrices). 40 greedy new tokens per prompt, raw prompts, `maxContext` 1024. Receipt data: `research/receipts/universal_gguf_m1_receipt.json`.

| Tier | Mean decode tok/s (3 prompts) | Mean TTFT ms | 141 token prompt TTFT ms | Self test | Dawn errors | Console errors | Page errors | WASM calls | Device lost |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| fast-sg32-f16 | 105.7 | 91 | 1496 | 49/49 | 0 | 0 | 0 | 0 | no |
| portable-wg-f16 | 96.7 | 104 | 1526 | 49/49 | 0 | 0 | 0 | 0 | no |
| portable-wg-f32 | 87.9 | 129 | 1678 | 49/49 | 0 | 0 | 0 | 0 | no |

| Tier | Load ms | Prompt | Prompt tok | New tok | TTFT ms | Decode tok/s |
|---|---:|---|---:|---:|---:|---:|
| fast-sg32-f16 | 1597 | "The capital of France is" | 5 | 40 | 66 | 105.6 |
| fast-sg32-f16 | 1597 | "def fibonacci(n):" | 4 | 40 | 52 | 106.2 |
| fast-sg32-f16 | 1597 | "Once upon a time, in a small" | 13 | 40 | 154 | 105.2 |
| portable-wg-f16 | 1473 | "The capital of France is" | 5 | 40 | 77 | 97.0 |
| portable-wg-f16 | 1473 | "def fibonacci(n):" | 4 | 40 | 61 | 97.1 |
| portable-wg-f16 | 1473 | "Once upon a time, in a small" | 13 | 40 | 174 | 95.8 |
| portable-wg-f32 | 1515 | "The capital of France is" | 5 | 40 | 97 | 88.7 |
| portable-wg-f32 | 1515 | "def fibonacci(n):" | 4 | 40 | 82 | 88.1 |
| portable-wg-f32 | 1515 | "Once upon a time, in a small" | 13 | 40 | 207 | 86.9 |

Token parity and llama.cpp (`llama-completion` build 12774, Metal, greedy, 40 tokens, text compared character by character; each reference is one character longer than ours because of a trailing newline, so 218/219 is a full match):

| Prompt | fast vs wg-f16 | fast vs wg-f32 | wg-f16 vs wg-f32 | llama.cpp Metal match (3 tiers) |
|---|---|---|---|---|
| "The capital of France is" | identical 40 tokens | identical 40 tokens | identical 40 tokens | 218/219 chars, 218/219 chars, 218/219 chars |
| "def fibonacci(n):" | identical 40 tokens | identical 40 tokens | identical 40 tokens | 139/140 chars, 139/140 chars, 139/140 chars |
| "Once upon a time, in a small" | identical 40 tokens | identical 40 tokens | identical 40 tokens | 231/232 chars, 231/232 chars, 231/232 chars |

Model 2: bartowski/SmolLM2-360M-Instruct-GGUF `SmolLM2-360M-Instruct-Q8_0.gguf` (386,405,280 B; 225 Q8_0 matrices, `llama` arch, so the RoPE row un-permutation runs, head_dim 64, hidden 960). Receipt data: `research/receipts/universal_gguf_m1_smollm2_receipt.json`.

| Tier | Mean decode tok/s (3 prompts) | Mean TTFT ms | 141 token prompt TTFT ms | Self test | Dawn errors | Console errors | Page errors | WASM calls | Device lost |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| fast-sg32-f16 | 119.7 | 166 | 1118 | 49/49 | 0 | 0 | 0 | 0 | no |
| portable-wg-f16 | 105.4 | 223 | 1113 | 49/49 | 0 | 0 | 0 | 0 | no |
| portable-wg-f32 | 101.2 | 235 | 1220 | 49/49 | 0 | 0 | 0 | 0 | no |

| Prompt | fast vs wg-f16 | fast vs wg-f32 | wg-f16 vs wg-f32 | llama.cpp Metal match (3 tiers) |
|---|---|---|---|---|
| "The capital of France is" | identical 40 tokens | identical 40 tokens | identical 40 tokens | 165/166 chars, 165/166 chars, 165/166 chars |
| "def fibonacci(n):" | identical 40 tokens | identical 40 tokens | identical 40 tokens | 138/139 chars, 138/139 chars, 138/139 chars |
| "Once upon a time, in a small" | identical 40 tokens | identical 40 tokens | identical 40 tokens | 241/242 chars, 241/242 chars, 241/242 chars |

GGML kernel known answer test (run on a fresh device per tier, 49 cases each: 7 types x C = 1 and 4 x store / add / swiglu, plus an embedding gather per type): 49/49 pass on all three tiers. Largest relative error against an f64 CPU reference: 3.63e-04 on the two f16 tiers (f16 activations), 3.83e-07 on portable-wg-f32.

## Live check of the dense g32 path (existing export, all 3 tiers)

Model: Qwen3-1.7B g32 export (`apex-qwen3-1.7b-v2.1-g32`, read only), GEMM prefill (`prefillChunk` 512), chat prompts, `research/receipts/universal_dense_g32_m1_receipt.json`. The 322 token prompt is cut into 64 token submits on the two portable tiers.

| Tier | Mean decode tok/s | Mean TTFT ms (3 short) | 322 token prompt TTFT ms | Dawn | Console | Page |
|---|---:|---:|---:|---:|---:|---:|
| fast-sg32-f16 | 54.4 | 178 | 803 | 0 | 0 | 0 |
| portable-wg-f16 | 51.5 | 177 | 818 | 0 | 0 | 0 |
| portable-wg-f32 | 51.8 | 239 | 1133 | 0 | 0 | 0 |
| baseline build (HEAD 4393eb3), fast-sg32-f16 | 56.1 | 166 | 802 | n/a | n/a | n/a |

Greedy ids are identical across the three tiers and identical to the baseline build on all four prompts.

## Honest caveats

- GGUF prefill goes through the GEMV columns (8 tokens per pass), not a GEMM. A 141 token prompt takes 1.1 to 1.7 s to first token on the M1; short prompts are fast. A GGML GEMM prefill kernel is the obvious next step.
- The GGML GEMV is one 32-lane workgroup per output row and is not tuned. Decode speeds above are what it does today, not a ceiling.
- llama.cpp's CPU backend (quantized activations) diverged from every tier on one prompt (Qwen3 "Once upon a time", token 14, a near tie between "lived" and "was"). llama.cpp's Metal backend and all three tiers here agree on that prompt. Everything in the tables above is compared against the Metal reference.
- f16 activations on the two f16 tiers and f32 activations on portable-wg-f32 produced identical ids on all 6 prompts here, but a near tie can still split them on other text.
- Verified live with real files: `qwen3` (Q4_K, Q6_K) and `llama` (Q8_0). Not verified with a real file: `phi3` / Phi-4-mini (fused qkv, fused gate_up, longrope short factors, gpt-4o regex), `smollm3` (NoPE layers), Llama 3.2 `rope_freqs`, `qwen2`. They are covered by synthetic metadata and tensor-table unit tests only.
- The Windows WDDM 2 s TDR split is verified by a mock device test (submit counts and chunk sizes) and by clean live runs on the M1; no Windows machine was used in this session.
- `loadGguf` rejects `prefixCache`; GGUF models do not use drafters.
- The Chrome harnesses use the Playwright install under `localqa` (outside this repo, read only).

## Reproduce

```
npm run typecheck && npm test
node scripts/bench-universal-gguf-chrome.mjs <model.gguf> [dir with llama.cpp ref_1.out .. ref_3.out]
node scripts/bench-dense-g32-tiers-chrome.mjs <g32 model dir> [baseline decoder index.ts]
```
