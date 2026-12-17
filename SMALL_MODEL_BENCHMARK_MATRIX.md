# Small model benchmark matrix

Branch `feat/universal-gguf-small-models`. Local only, nothing pushed or published.
Machine: Apple M1, Chrome with WebGPU (headed, `--enable-unsafe-webgpu`), same machine and same session type for every row. 0.00 Colab CUs.

Two questions here. Does our direct GGUF engine run real small models correctly on all three tiers, and how does it compare with the two browser engines people actually use today, `@mlc-ai/web-llm` 0.2.89 and `@huggingface/transformers` 4.3.2.

## 1. Our engine, 5 GGUF files, 3 tiers

All files are unmodified Q4_K_M downloads. Raw prompts, 40 greedy new tokens on 3 short prompts, plus one 141 token prompt for TTFT. Every run: 0 Dawn errors, 0 console errors, 0 page errors, 0 WASM calls, device never lost, kernel self test 111/111 (the self test has since grown to 136 cases with Q1_0, see `BONSAI_8B_WEBGPU_Q1_0_RECEIPT.md`).

| Model | File | Bytes | Quant mix (matrices) |
|---|---|---:|---|
| Qwen3-0.6B | unsloth Qwen3-0.6B-Q4_K_M | 396,705,472 | Q4_K 168, Q6_K 29 |
| Qwen3.5-0.8B (hybrid DeltaNet) | Qwen3.5-0.8B Q4_K_M | 532,517,120 | Q4_K 98, Q5_K 36, Q8_0 36, Q6_K 17, F32 18 |
| Llama-3.2-1B | Llama-3.2-1B-Instruct Q4_K_M | 807,694,368 | Q4_K 96, Q6_K 17 |
| SmolLM2-360M | SmolLM2-360M-Instruct Q4_K_M | 270,590,560 | Q5_0 176, Q8_0 17, Q6_K 16, Q4_K 16 |
| Qwen2.5-0.5B (attention bias) | Qwen/Qwen2.5-0.5B-Instruct-GGUF Q4_K_M | 491,400,032 | Q5_0 133, Q8_0 13, Q6_K 12, Q4_K 12 |

Decode tok/s is the mean over the 3 short prompts. TTFT is the median of 3 trials on the 141 token prompt (142 tokens for Llama, which adds a BOS).

| Model | Tier | Load ms | 141 token TTFT ms | Decode tok/s |
|---|---|---:|---:|---:|
| Qwen3-0.6B | fast-sg32-f16 | 1616 | 205 | 104.5 |
| Qwen3-0.6B | portable-wg-f16 | 1605 | 200 | 96.1 |
| Qwen3-0.6B | portable-wg-f32 | 1618 | 236 | 86.5 |
| Qwen3.5-0.8B | fast-sg32-f16 | 2194 | 248 | 74.1 |
| Qwen3.5-0.8B | portable-wg-f16 | 2182 | 240 | 70.9 |
| Qwen3.5-0.8B | portable-wg-f32 | 2042 | 287 | 66.2 |
| Llama-3.2-1B | fast-sg32-f16 | 2476 | 378 | 63.0 |
| Llama-3.2-1B | portable-wg-f16 | 2449 | 376 | 60.2 |
| Llama-3.2-1B | portable-wg-f32 | 2506 | 465 | 54.7 |
| SmolLM2-360M | fast-sg32-f16 | 1410 | 149 | 142.5 |
| SmolLM2-360M | portable-wg-f16 | 1354 | 153 | 120.0 |
| SmolLM2-360M | portable-wg-f32 | 1329 | 177 | 112.7 |
| Qwen2.5-0.5B | fast-sg32-f16 | 2311 | 174 | 111.6 |
| Qwen2.5-0.5B | portable-wg-f16 | 2307 | 169 | 91.0 |
| Qwen2.5-0.5B | portable-wg-f32 | 2264 | 196 | 87.7 |

### Parity with llama.cpp Metal

`llama-completion` build 12774, Metal, greedy, 40 tokens, compared character by character. Our three tiers produced identical ids to each other on every prompt.

| Model | Prompts matching llama.cpp exactly |
|---|---|
| Qwen3-0.6B | 3 of 3 |
| Qwen3.5-0.8B | 3 of 3 |
| Llama-3.2-1B | 3 of 3 (needs the BOS the GGUF asks for, now added from `tokenizer.ggml.add_bos_token`) |
| SmolLM2-360M | 3 of 3 |
| Qwen2.5-0.5B | 2 of 3 |

The Qwen2.5-0.5B miss is a near tie, not a kernel bug. On prompt 3 we and llama.cpp split at character 94. I asked llama-server for the logprobs: " good" is -2.700 and " kind" is -2.712, a gap of 0.012. llama.cpp's own CPU backend also picks differently there.

## 2. Prefill GEMM, 141 token prompt TTFT before and after

Same session, same loaded engine, `prefillChunk = 0` (the old GEMV columns) against the default 64 token GEMM chunks. Median ms of 3 trials. Greedy ids were equal in every pair.

| Model | fast-sg32-f16 GEMV / GEMM | portable-wg-f16 GEMV / GEMM | portable-wg-f32 GEMV / GEMM |
|---|---:|---:|---:|
| Qwen3-0.6B | 1471 / 205 | 1507 / 200 | 1665 / 236 |
| Qwen3.5-0.8B (see note) | 1332 / 248 | 1250 / 240 | 972 / 287 |
| Llama-3.2-1B | 3199 / 378 | 3252 / 376 | 3397 / 465 |
| SmolLM2-360M | 1045 / 149 | 1056 / 153 | 1137 / 177 |
| Qwen2.5-0.5B | 1131 / 174 | 1170 / 169 | 1284 / 196 |

The committed receipt from `ce281d87` had Qwen3-0.6B at 1496 / 1526 / 1678 ms on the three tiers. The target was under 350 ms with 0 token diff. Qwen3-0.6B now lands at 205 / 200 / 236 ms.

Note on Qwen3.5: the hybrid model did not load at all before this branch, so there is no real before. Its "GEMV" column is the hybrid path taking 8 token chunks, which it always does for more than one token. Treat that row as a new capability, not a speedup.

## 3. Head to head against browser rivals, same machine

Prompt: "The quick brown fox jumps over the lazy dog. " repeated 14 times. 64 new tokens, greedy, 3 trials, medians. Every rival run finished with 0 console and 0 page errors.

Load ms for the rivals is given as warm / cold. Warm means the browser cache was already primed, cold is the first download from Hugging Face and is bound by the network. Ours reads the file from a local server, so only one number applies.

| Model | Engine | File MB | Load ms (warm / cold) | Prompt tok | TTFT ms | Decode tok/s | WASM |
|---|---|---:|---|---:|---:|---:|---|
| Qwen3-0.6B | ours (Q4_K_M) | 397 | 1609 | 141 | 207 | 102.4 | 0 calls |
| Qwen3-0.6B | WebLLM q4f16_1 | 347 | 1055 / 12957 | 141 | 199 | 52.8 | 2 calls, 10.04 MB |
| Qwen3-0.6B | Transformers.js q4f16 | 613 | 2690 / 21447 | 141 | 361 | 34.5 | 1 call, 26.86 MB |
| Llama-3.2-1B | ours (Q4_K_M) | 808 | 2421 | 142 | 379 | 61.8 | 0 calls |
| Llama-3.2-1B | WebLLM q4f16_1 | 704 | 1284 / 23539 | 141 | 349 | 48.0 | 9.77 MB |
| Llama-3.2-1B | Transformers.js q4f16 | 1101 | 3710 / 37834 | 142 | 474 | 22.9 | 26.86 MB |
| SmolLM2-360M | ours (Q4_K_M) | 271 | 1479 | 141 | 160 | 136.0 | 0 calls |
| SmolLM2-360M | WebLLM q4f16_1 | 206 | 469 / 8904 | 141 | 139 | 76.7 | 10.09 MB |
| SmolLM2-360M | Transformers.js q4f16 | 275 | 837 / 10271 | 141 | 182 | 59.8 | 26.86 MB |
| Qwen3.5-0.8B | ours (Q4_K_M) | 533 | 2218 | 141 | 245 | 73.3 | 0 calls |
| Qwen3.5-0.8B | WebLLM q4f16_1 | 437 | 1293 / 15536 | 141 | 484 | 21.3 | 10.84 MB |
| Qwen3.5-0.8B | Transformers.js q4f16 | 489 | 1279 / 17218 | 141 | 276 | 40.9 | 26.86 MB |

Rival model ids: `Qwen3-0.6B-q4f16_1-MLC`, `Llama-3.2-1B-Instruct-q4f16_1-MLC`, `SmolLM2-360M-Instruct-q4f16_1-MLC`, `Qwen3.5-0.8B-q4f16_1-MLC` for WebLLM. For Transformers.js: `onnx-community/Qwen3-0.6B-ONNX`, `onnx-community/Llama-3.2-1B-Instruct-ONNX`, `HuggingFaceTB/SmolLM2-360M-Instruct`, `onnx-community/Qwen3.5-0.8B-Text-ONNX`.

What the table says: we decode 1.3x to 2x faster than WebLLM on three models and 3.4x faster on Qwen3.5-0.8B, and we have no WASM. WebLLM is faster than us to first token on Qwen3-0.6B (199 vs 207 ms), Llama (349 vs 379) and SmolLM2 (139 vs 160). On Qwen3.5-0.8B we are ahead on both (245 vs 484 ms for WebLLM, 276 for Transformers.js).

## 4. Bonsai-8B (1-bit Q1_0), and the same files on a Windows RTX 5070

Details in `BONSAI_8B_WEBGPU_Q1_0_RECEIPT.md`. Apple M1, 40 greedy tokens, 141 token TTFT is the median of 3, 0 Dawn, console, page and WASM errors, kernel self test 136/136, tokens identical on all tiers and equal to mainline llama.cpp text on 5 prompts.

| Model | Tier | Load ms | 141 token TTFT ms | Decode tok/s |
|---|---|---:|---:|---:|
| Bonsai-8B (1.16 GB, 8.19B params) | fast-sg32-f16 | 5586 | 2236 | 17.2 |
| Bonsai-8B | portable-wg-f16 | 5727 | 2249 | 16.5 |
| Bonsai-8B | portable-wg-f32 | 5886 | 2962 | 12.8 |

Windows 11 Chrome D3D12 on an RTX 5070, same code and same prompts (`research/receipts/universal_gguf_rtx5070_receipt.json`), tokens equal to the M1 on every tier:

| Model | fast-sg32-f16 decode tok/s | portable-wg-f16 | portable-wg-f32 | 141 token TTFT ms (fast / wg-f16 / wg-f32) |
|---|---:|---:|---:|---|
| Bonsai-8B | 43.5 | 41.8 | 21.8 | 335 / 333 / 317 |
| Qwen3-0.6B Q4_K_M | 338.8 | 299.5 | 186.8 | 60 / 59 / 41 |
| Qwen3.5-0.8B Q4_K_M | 278.8 | 255.1 | 148.4 | 68 / 64 / 47 |

## Caveats

- The quants are not the same. Ours is Q4_K_M, a mix of 4 to 8 bit K-quant blocks. The rivals use 4-bit group-32 q4f16 files. File sizes differ for that reason and speed is not a like for like quality comparison. I did not measure output quality for the rival engines against llama.cpp. Only a head snippet of their text was recorded.
- Load times are not comparable across the cold column. Rivals fetch from the Hugging Face network, we read a local file. The warm column is the fairer one, and even that has the browser cache doing work for them.
- Cross origin resource timing returned 0 bytes, so the rival file sizes come from the Hugging Face API, not from what the page downloaded.
- WASM bytes come from hooking `WebAssembly.compile`, `instantiate` and `Module` in the page. They count the binaries the rival runtimes load. Our engine makes no WASM calls.
- Prompt token counts differ by one for Llama because our path adds the BOS the file asks for.
- SmolLM2 output heads differ between engines by a leading newline.
- Single machine, single run of 3 trials, Chrome headed with `--enable-unsafe-webgpu`. Other GPUs and a Windows adapter were not tested.
- The Qwen3.5 pre-GEMM column is not a true baseline (see section 2).
- Raw data: `research/receipts/small_model_*_m1_receipt.json` (one per model, 3 tiers each), `research/receipts/small_model_matrix_vs_rivals_m1.json` (head to head), `research/receipts/ggml_kernel_kat_m1_receipt.json` (kernel known answer test, 111/111 per tier).

## Reproduce

```
npm run typecheck && npm test
node scripts/selftest-ggml-chrome.mjs
node scripts/bench-universal-gguf-chrome.mjs <model.gguf> [dir with llama.cpp ref_1.out .. ref_3.out]
node scripts/bench-vs-rivals-chrome.mjs   # needs the two rival packages installed outside this repo
```

The rival packages are not dependencies of this repo. `package.json` still has zero runtime dependencies.
