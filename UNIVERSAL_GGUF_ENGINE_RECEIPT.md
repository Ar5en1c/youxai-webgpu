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
   - Weights stay in GGML blocks on the GPU. Q1_0 (18 to 20 B, 128 weights), Q4_0 (18 to 20 B), Q5_0 (22 to 24 B), Q8_0 (34 to 36 B) and Q6_K (210 to 212 B) blocks are padded to whole words at upload (a copy, bit exact); Q4_K, Q5_K, IQ4_XS, F16 and F32 are used as stored.
   - Kernels: `src/decoder/gguf/wgsl.ts` (GEMV store / add / swiglu for C = 1..8 columns, embedding gather, QKV bias add) and `src/decoder/gguf/gemm.ts` (tiled prefill GEMM) on all three tiers.

3. Follow-up commit on the same branch (this receipt's second half):
   - Tiled GGML prefill GEMM on all three tiers (`src/decoder/gguf/gemm.ts`): 256 invocations, 64x64 tiles on the f16 tiers and 32x32 on f32, 13,824 B of workgroup memory, 64 token chunks. `ggmlPrefillGemm: false` restores the old GEMV columns.
   - New weight types Q5_0 and IQ4_XS. Qwen2 attention bias (`attn_{q,k,v}.bias` or fused `attn_qkv.bias`). Hybrid `qwen35` GGUF wiring (DeltaNet and attention layers, mixed quant types per part).
   - BOS handling: `tokenizer.ggml.add_bos_token` is honored through `encodeRawPrompt`, which Llama 3.x needs to match llama.cpp.
   - Audit fixes from ce281d87: mixed `ffn_gate` / `ffn_up` types (own decoder and row stride for up), `readRaw` short Range reads loop until all bytes arrive, `verifyGgmlKernels` frees its buffers in a finally block, and an unknown `chat_template` falls back to ChatML at load time instead of throwing.
   - `npm run build:pkg` builds an ESM bundle plus `.d.ts` files into `dist/pkg` (exports `./pkg` and `./pkg/decoder`). The bundle has 0 bare imports and 0 WASM, and `package.json` still has zero runtime dependencies.

Backward compatibility: `loadDecoder`, `Qwen3Engine.load`, `scoreHead` and every existing export are unchanged in signature. One existing test case encoded the removed throw (a dense model on an adapter without shader-f16 must fail) and was updated to the new behaviour in `demo-security-hardware.node.ts`.

## Supported

| Area | Supported |
|---|---|
| Architectures (weights run) | `llama` (Llama 3.x, SmolLM2), `qwen3`, `qwen2` (with or without attention bias), `phi3` (Phi-4-mini), `smollm3`, `qwen35` hybrid (DeltaNet needs equal key and value head counts, head_dim 128, conv kernel 4) |
| GGML weight types | Q1_0 (PrismML 1-bit, g128), Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F16, F32 |
| Tokenizers | byte-level BPE (`tokenizer.ggml.model` = gpt2) with pre-tokenizers qwen2, qwen35, llama-bpe, gpt-4o, smollm, gpt-2 |
| Chat templates | read from the file's `chat_template`: Qwen3, Qwen3.5, ChatML, Llama 3, Phi, SmolLM3 styles |
| Tiers | fast-sg32-f16, portable-wg-f16, portable-wg-f32 |

Not supported: Q2_0, Q2_K, Q3_K, Q4_1, Q5_1, IQ4_NL, BF16 weight matrices; SentencePiece vocabularies (Phi-3-mini, Llama 2); head_dim other than 64 or 128 (Phi-3-mini is 96), and for hybrid models anything other than head_dim 128; yarn rope scaling; prefix cache, `kvQuant: 'q8_0'` on the f32 tier, and the neural / MTP drafters on the GGUF path.

## Offline gates

- `npm run typecheck`: 0 errors.
- `npm test`: all existing suites pass, plus `universal-gguf-small-models` (16 checks) and the new `ggml-gemm-bias-qwen35` (14 checks: GEMM text and shared memory per tier, mixed gate/up, Q5_0 and IQ4_XS blocks, short reads, ChatML fallback, buffer cleanup, BOS, chunking, Qwen2 bias, qwen35 wiring through a mock device). The first suite covers: dense kernel token sweeps per tier, workgroup memory under 16,384 B, per-chunk submit counts (mock device), synthetic GGUF v3 round trip from bytes, a Blob and HTTP Range (Q4_K, Q6_K, Q8_0, F16, F32), CPU dequantizer against hand computed blocks and against a mirror of the kernels' index math on the GPU layout, `ModelConfig` mapping for Llama 3.2 1B, SmolLM2 360M, Qwen3 0.6B, SmolLM3 3B and Phi-4-mini, tokenizer round trip and chat templates, RoPE row un-permutation, GGML WGSL token checks per tier.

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

## Second round: GEMM prefill and 5 models live

Full tables are in `SMALL_MODEL_BENCHMARK_MATRIX.md`. Short version, Apple M1 Chrome, 141 token prompt, median of 3, greedy ids equal between GEMV and GEMM in every pair:

| Model | fast-sg32-f16 before / after ms | portable-wg-f16 | portable-wg-f32 |
|---|---:|---:|---:|
| Qwen3-0.6B | 1496 / 205 | 1526 / 200 | 1678 / 236 |

The "before" values are the committed ce281d87 receipt above. In the second round's same-session A/B the GEMV column read 1471 / 1507 / 1665 ms. The other four models (Qwen3.5-0.8B, Llama-3.2-1B, SmolLM2-360M Q4_K_M, Qwen2.5-0.5B) went from 1.0 to 3.4 s down to 149 to 465 ms, with Qwen3.5 as a new capability rather than a speedup (it did not load before).

Live kernel known answer test on a fresh device per tier: 111/111 on each tier (including `[Q5_0, Q6_K]` and `[F16, Q4_K]` 32-elem gate + 256-elem up mixes), worst relative error 5.11e-4 (f16 tiers) and 6.38e-7 (f32). All five models ran on all three tiers with 0 Dawn, console, page and WASM errors. Exact match with llama.cpp Metal on all 3 prompts for Qwen3-0.6B, Qwen3.5-0.8B, Llama-3.2-1B and SmolLM2-360M, and on 2 of 3 for Qwen2.5-0.5B (the third is a 0.012 logprob near tie). Receipts: `research/receipts/small_model_*_m1_receipt.json`, `research/receipts/small_model_matrix_vs_rivals_m1.json`, `research/receipts/ggml_kernel_kat_m1_receipt.json`.

## Q1_0 and Bonsai-8B (third round)

`GGML_TYPE_Q1_0` (id 41, 128 sign bits plus one f16 scale per block) runs in the same WGSL kernels on all three tiers, and `prism-ml/Bonsai-8B.gguf` (8.19B parameters, 1.16 GB) loads and generates correctly in Apple M1 Chrome and in Windows 11 D3D12 Chrome on an RTX 5070. The loader also gained llama.cpp's static YaRN rope scaling, which that file needs. The live kernel known answer test is now 136 cases per tier, all passing on both machines. Full numbers, tests and caveats: `BONSAI_8B_WEBGPU_Q1_0_RECEIPT.md`; data in `research/receipts/bonsai_8b_q1_0_m1_receipt.json` and `research/receipts/universal_gguf_rtx5070_receipt.json`. The RTX 5070 receipt also holds Qwen3-0.6B Q4_K_M and Qwen3.5-0.8B Q4_K_M on D3D12 (tokens equal to the M1 on every tier).

## Honest caveats

- The GEMM prefill is tiled for CUDA-core style ALU work. It is not tuned further and subgroup matrix is unavailable in stable Chrome here, so there is likely more headroom.
- The GGML GEMV is one 32-lane workgroup per output row and is not tuned. Decode speeds above are what it does today, not a ceiling.
- llama.cpp's CPU backend (quantized activations) diverged from every tier on one prompt (Qwen3 "Once upon a time", token 14, a near tie between "lived" and "was"). llama.cpp's Metal backend and all three tiers here agree on that prompt. Everything in the tables above is compared against the Metal reference.
- f16 activations on the two f16 tiers and f32 activations on portable-wg-f32 produced identical ids on all 6 prompts here, but a near tie can still split them on other text.
- Verified live with real files: `qwen3` (Q4_K, Q6_K), `llama` (Q8_0 and Q4_K_M, Llama 3.2 and SmolLM2), `qwen2` with attention bias (Q5_0, Q8_0, Q6_K, Q4_K), and `qwen35` hybrid (Q4_K, Q5_K, Q6_K, Q8_0, F32). Not verified with a real file: `phi3` / Phi-4-mini (fused qkv, fused gate_up, longrope short factors, gpt-4o regex), `smollm3` (NoPE layers), IQ4_XS (covered by the live kernel known answer test and hand computed blocks, but no real IQ4_XS model file was run). They are covered by synthetic metadata and tensor-table unit tests only.
- Rival engines (`@mlc-ai/web-llm`, `@huggingface/transformers`) were compared on four models in `SMALL_MODEL_BENCHMARK_MATRIX.md`. WebLLM is ahead of us on TTFT for three of the four.
- The Windows WDDM 2 s TDR split is verified by a mock device test (submit counts and chunk sizes) and by clean live runs on the M1; no Windows machine was used in this session.
- `loadGguf` rejects `prefixCache`; GGUF models do not use drafters.
- The Chrome harnesses use the Playwright install under `localqa` (outside this repo, read only).

## Reproduce

```
npm run typecheck && npm test
node scripts/bench-universal-gguf-chrome.mjs <model.gguf> [dir with llama.cpp ref_1.out .. ref_3.out]
node scripts/bench-dense-g32-tiers-chrome.mjs <g32 model dir> [baseline decoder index.ts]
node scripts/selftest-ggml-chrome.mjs
npm run build:pkg && npm pack --dry-run
```
