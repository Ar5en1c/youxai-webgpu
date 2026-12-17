# Ternary-Bonsai-2-4B in pure WebGPU: Gate 0.5 receipt

Measured 2026-12-17T05:32:16.511Z on an Apple M1 in stable Chrome (Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36). Machine-readable twin: `research/receipts/bonsai_2_4b_webgpu_m1_receipt.json`; every number below is copied from it.

## Verdict

- Correctness: **PASS**. The real GGUF runs straight from the file in WGSL, with no conversion and 0 WebAssembly calls.
- Speed: decode **KILL**, cold TTFT **KILL**, cached-prefix TTFT **TUNE**.
- Gate 0.5 overall: **KILL**.

| Metric | Measured | PASS | TUNE | Band |
| --- | --- | --- | --- | --- |
| Plain decode, tok/s (median of 3 runs of 192 tokens) | 28.26 | at least 38 | 32 to 38 | KILL |
| Cold TTFT, 1630 token prompt, seconds (median of 3) | 11.04 | at most 6 | 6 to 8 | KILL |
| Cached-prefix TTFT, 1400 reused + 230 new tokens, seconds (median of 3) | 1.76 | at most 1.5 | 1.5 to 3 | TUNE |

Raw trials. Decode tok/s: 28.23, 28.29, 28.26. Cold TTFT ms: 11044.6, 11044.7, 11040.5. Cached TTFT ms: 1768.5, 1748.1, 1760.5. The cached first token equals the uncached run's first token: true.

## What ran

- Model file: `Ternary-Bonsai-2-4B-Q2_0.gguf`, 1212103520 bytes. Q2_0 (GGML type 42), blockwise Hadamard 512, qwen35 hybrid 24 DeltaNet + 8 attention layers; the output head is tied to the embedding.
- Adapter: apple metal-3, subgroup size 32. Weights on the GPU: 1332406272 bytes; peak live 1889664016 bytes.
- Reference: llama-server (Homebrew build 12774) /completion, temperature 0, top_k 1, 64 new tokens, Metal.

## Correctness on all three tiers

| Tier | GPU KAT | Hadamard KAT cases | Parity vs llama.cpp | Dawn errors | Console errors | Page errors | WASM calls | Load ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | 173 of 173 | 5 | 12 of 12 | 0 | 0 | 0 | 0 | 6079.8 |
| portable-wg-f16 | 173 of 173 | 5 | 12 of 12 | 0 | 0 | 0 | 0 | 6258.9 |
| portable-wg-f32 | 173 of 173 | 5 | 12 of 12 | 0 | 0 | 0 | 0 | 6158.7 |

The 12 prompts are 6 raw continuations and 6 chat prompts with thinking off (plain text, code, JSON, arithmetic, translation). Each prompt was run for up to 64 greedy tokens. The prompt token ids match llama.cpp on every prompt, and the generated ids match on every prompt on every tier (identical ids across tiers: true).

| Prompt kind | Prompt tokens | Reference tokens | Exact on all tiers |
| --- | --- | --- | --- |
| raw | 5 | 64 | true |
| raw | 4 | 64 | true |
| raw | 13 | 64 | true |
| raw | 10 | 64 | true |
| raw | 19 | 64 | true |
| raw | 20 | 64 | true |
| chat | 23 | 61 | true |
| chat | 25 | 64 | true |
| chat | 35 | 20 | true |
| chat | 27 | 64 | true |
| chat | 20 | 64 | true |
| chat | 26 | 14 | true |

Unit suite `sdk/tests/bonsai2-ternary.node.ts`: 14 of 14 cases pass (Q2_0 and PQ2_0 decode, Hadamard math and folding, metadata validation, DeltaNet with 16 key heads and 32 value heads, tier hygiene of the new kernels: no subgroup op on the workgroup tiers, no f16 on portable-wg-f32, at most 16384 bytes of workgroup memory).

## Where the time goes

- Decode: the generic kernels gave 25.4 tok/s. The multi-row Q2 GEMV took it to 28.4 tok/s; the final median is 28.26. For scale, stock llama.cpp on Metal decoded this file at roughly 25 tok/s on the same machine in a one-off check.
- Per token (ablations, ms): Walsh-Hadamard transforms 0.7, everything except GEMVs 3, head GEMV 4.1, gate and up 10.9, down 5.8. In place, the GEMVs read about 39 GB/s; the isolated microbench reaches about 45 GB/s and the read roofline is 57.6 GB/s.
- Prefill: about 1.15 TFLOPS in the tiled GEMM, which is 10100 ms of the cold prompt.
- The GPU layout pads each Q2_0 block from 18 to 20 bytes, so decode reads about 11.1 percent more weight bytes than the file holds.
- Tried and dropped: register blocked GEMM (0.57 to 0.80 TFLOPS vs 1.14 to 1.23 generic) and f32 workgroup tiles (0.51 TFLOPS vs 1.21).

## Not done

- skipped, Ternary-Bonsai-2-2B was not downloaded; the 4B file and the 2B file share this codepath.
- PTQ1_0 (type 143, the smaller 0.95 GB file) is not decoded on the GPU. The type is listed in the reader only.
