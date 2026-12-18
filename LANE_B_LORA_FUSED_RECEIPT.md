# Lane B receipt: fused LoRA epilogue, prefill chunk 256, 10 module 4B GDN LoRA, staging buffer release

Branch `feat/ggml-split-swiglu-prefill-speedup`, base `5488eaa`. Every number below is copied from `research/receipts/lora_fused_bonsai2_2b_m1_receipt.json` and `research/receipts/lora_10mod_bonsai2_4b_m1_receipt.json`. The raw sweep and A/B files sit next to them: `prefill_chunk_sweep_bonsai2_2b_m1_interleaved_1.json`, `prefill_chunk_sweep_bonsai2_2b_m1_interleaved_2.json`, `prefill_chunk_sweep_bonsai2_4b_m1_interleaved.json` and `lora_fused_inpage_ab_{1,2,3}.json`.

Machine: Apple M1 16 GB, Chrome 159.0.0.0, metal-3. "Before" is a `git archive` of `5488eaa` run by the same scripts. llama-server was stopped for every Chrome run.

The M1 was shared the whole time with another session's `run_dev.py` / `zbp_` MPS jobs (one or two Python processes at 230 to 330% CPU, coming and going). They are why null decode on the fast tier swung between 56 and 28 tok/s inside a single run. Speed comparisons therefore use paired designs (both sides or all chunks in one page, alternating every round). Separate-run numbers are kept only as context.

## Verdicts

| Gate | Result |
| --- | --- |
| 1. Null path unchanged | PASS. 12/12 llama.cpp parity on all 3 tiers. Null logits SHA equal before and after: fast `e1926649d23b19d4a57f78cd333dc2d5a3169cdec4caa6d9bcf7f7ffb9f53c93`, portable-wg-f16 `a549df4499d42095ff3d4fcfe8d3ac3ec80db97d85c07f5b341d5a358a12d068`, portable-wg-f32 `89b64602b7825a9a8503368932c9f0a5e865bbd88d507a40155cf9514d93f213`. Null decode pipelines identical (385 dispatches per token). |
| 2. Adapter on, after vs before | PASS. r8, r32 and the real PEFT adapter (`bonsai2_2b_apply_r32`): max abs logit diff 0, 0 token diffs, logits SHA equal, on all 3 tiers. |
| 3. r8 overhead <= 10%, r32 toward 11% | FAIL. In-page pooled A/B: r8 14.43% after vs 13.51% before, r32 21.99% after vs 17.72% before. Dispatches per token with an adapter: +96 after vs +264 before. |
| 4. 0 errors, 0 WASM, llama-server off | PASS. Dawn 0, validation 0, console 0, page 0, WASM calls 0 in every run listed here. |
| 5. Full suite | PASS. See the last section. |
| Phase 0 chunk | ADOPTED. `GGML_PREFILL_CHUNK` 64 to 256. |
| 10 module 4B GDN LoRA | PASS. Already indexed right. Fused output equals the pre-change engine on 22 of 22 prompts. |

## What changed

* `src/decoder/gguf/wgsl.ts`: `GgmlGemvOpts.lora?: { nd: 1 | 2 }`. The generic, Q1_0 and Q2_0 GEMV generators emit a variant that binds packed Bt, the LoRA h row and a 112 B uniform module table (`ggmlLoraTable`). Its epilogue adds `scale * dot(Bt[row, :], h)` in f32, with the separate B pass's op order (a = a + b * h over j ascending, then y = y + scale * a). Swiglu adds the gate and up deltas before silu. Without `lora` every generator emits byte-identical text and names (10560 builds checked against `5488eaa`). The rank loop runs 8 steps per loop trip with the 8 loads first and the same serial adds.
* `src/decoder/engine.ts`: `gemv()` keeps the null test as it was. With an active adapter on a GGUF site it runs one A pass (`loraDown`), then the fused GEMV. The old `loraAdd` and `gateUpSplit` paths stay for non-GGUF weights, and prefill `gemm()` keeps the two-pass path. Each adapter site gets a `ltab` uniform buffer (counted and destroyed on unload).
* Staging buffers: the 3 per-chunk `mappedAtCreation` token id buffers go through `stageIds(enc, ...)` and are destroyed by `releaseStaging(enc)` right after each of the 6 `queue.submit()` sites. They used to leak until GC.
* `GGML_PREFILL_CHUNK` 64 to 256. The portable tiers still split each chunk into `portableSubmitChunk()` submits (64 by default).
* `src/decoder/gguf/loraSelftest.ts`: a fused epilogue GPU KAT. Covers Q2_0, PQ2_0, Q1_0, Q4_0 and Q4_K, C 1 and 3, store, add and swiglu, a two module site, GEMV dstOff 6. It compares fused against the two-pass path on the same GPU and against f64.
* Tests: new `sdk/tests/lora-fused.node.ts` (7 checks, added to `AJV_FREE`). `device-floor` now also builds the fused variant of every GGUF GEMV case.
* Scripts: `bench-lora-bonsai2-chrome.mjs` gained `PREFILL_CHUNK`, `SKIP_LORA`, `REAL_ADAPTER`, `LOGITS_DIR` and `CHUNK_SWEEP` / `CHUNK_ROUNDS`. It also resets the active adapter before the after-swap parity, which the real adapter run needed. New: `bench-lora-fused-ab-chrome.mjs` (in-page before / after decode A/B) and `verify-lora-10mod-4b-chrome.mjs`.

## Phase 0: prefill chunk sweep

Model Ternary-Bonsai-2-2B-Q2_0.gguf (SHA-256 `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`), fast-sg32-f16, cold TTFT of a 1630 token prompt.

Interleaved, one engine per chunk in one page, chunks alternating inside every round:

| File | Rounds | Load avg | Chunk 64 parity / cold median ms | Chunk 128 | Chunk 256 |
| --- | --- | --- | --- | --- | --- |
| interleaved_1 | 7 | 3.74 3.9 3.57 | 12/12, 6845.2 | 12/12, 6279.6 | 12/12, 5193.2 |
| interleaved_2 | 9 | 4.72 4.5 3.92 | 12/12, 6781.3 | 12/12, 5749.1 | 12/12, 5743.9 |

Paired ratio against chunk 64, same round, 16 rounds: chunk 128 median 0.9291 (11 of 16 below 0.95), chunk 256 median 0.8423 (12 of 16 below 0.95).

Separate runs (one chunk per run, median of 3). Only runs whose null decode median was at least 50 tok/s count as clean: chunk 64 4548 ms, chunk 128 4189.2 ms (7.89% faster), chunk 256 4065.1 ms (10.62% faster). The contended runs (decode 28.93 to 45.32 tok/s) are in the JSON.

Ternary-Bonsai-2-4B-Q2_0.gguf (SHA-256 `64a5183b44921bdb5ac4a6f5f92007821d6ebe5c66997d3c147fd214ab9433d4`, llama.cpp refs from llama-server on the same file), 6 interleaved rounds, load avg 1.9 3.13 3.55:

| Chunk | Parity | Cold TTFT median ms | Decode probe median tok/s |
| --- | --- | --- | --- |
| 64 | 12/12 | 20490.7 | 15.6 |
| 256 | 12/12 | 13837.6 | 16.8 |

Paired ratio 256 / 64: median 0.6753, rounds 0.683 0.6536 0.6753 0.6435 0.8242 0.6172.

Chunk 256 is at least 5% faster on both models, with 12/12 parity, so it is the new default. All sweep runs: 0 device errors, 0 console, 0 page, 0 WASM.

## Phase 1: fused epilogue

### Correctness, full three tier runs (before chunk 64, after chunk 64)

| Tier | KAT | LoRA KAT before / after | Fused KAT | max abs fused vs two-pass | max rel vs f64 | Parity | After-swap parity | Null restored bit exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | 286/286 | 14/14, 44/44 | 30/30 | 0 | 0.00039422452318085436 | 12/12 | 12/12 | tokens true, logits true |
| portable-wg-f16 | 286/286 | 14/14, 44/44 | 30/30 | 0 | 0.00039422452318085436 | 12/12 | 12/12 | tokens true, logits true |
| portable-wg-f32 | 286/286 | 14/14, 44/44 | 30/30 | 0 | 1.9001132544122662e-7 | 12/12 | 12/12 | tokens true, logits true |

Adapter on, after against before (64 tokens each, raw f32 logits of the prompt prefill): null, r8, r32, null again and real all give 0 token diffs and max abs logit diff 0 on every tier.

Dispatches per decode token on all tiers: null 385 before and after. r8, r32 and real: 649 (+264) before, 481 (+96) after. Before ran 96 lora-down, 72 lora-up, 24 lora-up nd2 and 24 silu-mul. Its split SwiGLU also swapped the 24 fused swiglu GEMVs for 48 store GEMVs and added 24 WHT passes. After runs the 96 lora-down only, and its GEMVs carry the `-lora1` / `-lora2` suffix.

### Speed

In-page A/B (`scripts/bench-lora-fused-ab-chrome.mjs`). Before and after engines sit in one page with the same synthetic r8 and r32 adapters. Each round decodes 128 tokens per mode on both, side order flipped every round, 3 runs of 4 rounds:

| Run | Load avg | Before null / r8 / r32 tok/s | Before overhead r8 / r32 % | After null / r8 / r32 tok/s | After overhead r8 / r32 % | Same 16 tokens |
| --- | --- | --- | --- | --- | --- | --- |
| ab_1 | 6.54 5.02 4.1 | 33.53 / 27.16 / 26.13 | 19 / 22.08 | 32.76 / 26.49 / 26.36 | 19.14 / 19.52 | yes |
| ab_2 | 3.42 4.6 4.09 | 31.27 / 27.35 / 26.31 | 12.55 / 15.87 | 31.35 / 27.42 / 24.85 | 12.52 / 20.72 | yes |
| ab_3 | 2.75 3.67 3.78 | 37.76 / 32.42 / 31.43 | 14.12 / 16.76 | 37.13 / 32.41 / 27.21 | 12.7 / 26.71 | yes |
| pooled, 12 per mode | | 33.73 / 29.17 / 27.75 | 13.51 / 17.72 | 33.54 / 28.7 / 26.16 | 14.43 / 21.99 | |

Full three tier runs, one pass each (fast tier 3 runs of 192 tokens per mode, portable tiers 1 run of 64):

| Tier | Before null / r8 / r32 / real | Before overhead r8 / r32 / real % | After null / r8 / r32 / real | After overhead r8 / r32 / real % |
| --- | --- | --- | --- | --- |
| fast-sg32-f16 | 30.15 / 26.26 / 26.38 / 24.94 | 12.9 / 12.5 / 17.28 | 29.36 / 26.15 / 25.93 / 25.41 | 10.94 / 11.68 / 13.46 |
| portable-wg-f16 | 25.3 / 22.23 / 21.51 / 22.19 | 12.13 / 15 / 12.31 | 36.67 / 32.67 / 30.84 / 32.23 | 10.91 / 15.9 / 12.11 |
| portable-wg-f32 | 19.95 / 18.83 / 17.7 / 17.45 | 5.62 / 11.28 / 12.51 | 32.86 / 21.23 / 30.69 / 30.19 | 35.4 / 6.6 / 8.11 |

The fast tier null runs of the before pass were 56.5, 27.75 and 30.15 tok/s, so the MPS job started during that run. These single-pass rows don't settle anything at this noise level, and the in-page pooled numbers are the ones gate 3 is judged on.

Epilogue variants tried, one in-page run each (3 or 4 rounds), overhead after / before in %:

| Variant | r8 | r32 | Kept |
| --- | --- | --- | --- |
| v0, one load per rank step | 10.18 / 14.7 | 21.34 / 12.96 | no |
| v1, 8 rank steps per loop trip, same add order | 11.61 / 16.3 | 13.84 / 17.54 | yes |
| v2, Bt and h tile loaded into workgroup memory by all 32 lanes, 2 barriers per tile | 27.39 / 12.5 | 34.97 / 17.42 | no, reverted |
| h1, v1 with the rank loop skipped (diagnostic, outputs wrong on purpose) | 8.14 / 22.37 | 16.75 / 13.71 | not a variant |

The epilogue removes 168 dispatches per token and stays bit-exact, but it doesn't buy decode speed on M1. With the dot skipped entirely, the overhead is still 8.14% (r8) and 16.75% (r32) in that run, so most of what is left is the 96 serialized A passes, not the B side. Beating gate 3 needs the A pass folded into fewer dispatches, which is the next lead. Rolling the fused path back means deleting the `gs && gg` line in `gemv()` (engine.ts line 1442) and the line above it.

## 10 module Bonsai-2-4B GDN LoRA (Hk 16, Hv 32)

The engine already mapped value heads from HF grouped order to its tiled order (`loraToEngineOrder`, `deltaHeadSource`), so nothing was mis-indexed. The node test checks every site of a 10 module r32 adapter on a 16 key / 32 value head model. Engine order trunk plus fused delta equals the HF merged weights to 5.18e-9 relative. Without the re-order the error is 9.78e-2, so the test does catch a mapping bug.

Live run: `scripts/verify-lora-10mod-4b-chrome.mjs` on Ternary-Bonsai-2-4B-Q2_0.gguf, adapter `bonsai2_4b_apply_10mod_r32` (SHA-256 `664483d484ecbec22e2f212ad9c00512d40a9caac8e1a5eee8e8523037443e84`, r 32, alpha 64, 200 modules), fast-sg32-f16, 22 locked v1 bench prompts graded by `scripts/grade-youxai-bench.py`, compared with the PyTorch generations of the same adapter:

| Arm | Graded | YouxAI | First 32 chars equal PyTorch | Median common prefix chars | Pass/fail agrees with PyTorch | Decode tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| null | 13/22 | 9/18 | 13/22 | 16 | 13/22 | 13.08 |
| ten | 18/22 | 15/18 | 22/22 | 256 | 22/22 | 12.71 |
| tenNoOrder (head map skipped) | 15/22 | 11/18 | 22/22 | 191 | 17/22 | 13.27 |

The pre-change engine on the `ten` arm gives the same token SHA on 22 of 22 prompts. Errors: WASM 0, Dawn 0, device 0, console 0, page 0.

## Test suite

`npm run typecheck && npm test && node sdk/tests/run-node.mjs device-floor && node sdk/tests/run-node.mjs universal-quants && node sdk/tests/run-node.mjs ptq1-repack && node sdk/tests/run-node.mjs lora-fused && node sdk/tests/run-node.mjs live-lora-hotswap` exits 0. device-floor 8 passed (the fused variants included; across the 10560 fused builds lora-fused measures at most 6 storage buffers and 6144 B of workgroup memory, no subgroup op on the workgroup tiers and no f16 on portable-wg-f32), universal-quants 9 passed, ptq1-repack 4 passed, lora-fused 7 passed, live-lora-hotswap 14 passed, universal-gguf-small-models 16 passed. `npm test` has 0 failures.

The first suite run failed one check in `universal-gguf-small-models`. That test builds an engine with `Object.create(Qwen3Engine.prototype)`, which skips class fields, and its mock buffers have no `destroy()`. The staging map is now created on first use and the release calls `destroy?.()`. That change came after the GPU runs above, so the committed tree was run once more with `SKIP_LORA=1` at the default chunk 256 (`postStagingRecheck` in the JSON, load avg 3.37 3.46 3.44). On all 3 tiers: KAT 286/286, LoRA KAT 44/44, parity 12/12 with the same token ids as before, null logits SHA equal to the before run, 385 null dispatches, Dawn 0, validation 0, console 0, page 0, WASM 0. That run's fast tier decoded at 30.57 tok/s, so the MPS job was active, and its cold TTFT (4978.7 ms) is not a chunk measurement.
