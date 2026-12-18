# Wave 2B receipt: native GGUF MTP drafting on Ternary-Bonsai-2-4B

Branch `feat/ggml-split-swiglu-prefill-speedup`, base `1ad3881`. Apple M1, Chrome 159.0.8154.108. Every number below comes from `research/receipts/wave2b_4b_mtp_m1_receipt.json`, written by `scripts/bench-wave2b-mtp-chrome.mjs` in one page and one run, rounded here to two or three decimals (the JSON keeps full precision). The head size sweep is `research/receipts/wave2b_4b_mtp_head_sweep_m1.json`.

The machine was not quiet. An MPS Python job (`run_p2_dev.py`) kept running the whole time, and the load average went from 4.25 4.32 3.86 at the start to 3.46 4.63 5.38 at the end. `llama-server` was stopped. Plain decode on the same prompt moved between runs, so every speed number is an in-page interleaved A/B: per prompt, 3 rounds of MTP OFF and MTP ON on one engine, the order flipped every round, and the speedup is the median of the paired ON / OFF ratios. Absolute tok/s here is lower than on an idle M1 (the v0.3.0 Wave 2A receipt has 37.62 tok/s plain for the 4B `PTQ1_0` with no outside load).

## The file

`Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf` (1,274,642,176 bytes, SHA-256 `0acf517de1dc3d85c403a60df6b8b07a4878ac174f368d4390be98406a4d6c0d`) is the `PQ2_0` Ternary-Bonsai-2-4B trunk plus Qwen3.5's own next token (nextn) layer. Its header differs from `Ternary-Bonsai-2-4B-PQ2_0.gguf` (1,146,465,120 bytes) in two keys only: `qwen35.block_count` is 33 instead of 32 and `qwen35.nextn_predict_layers` is 1. All 426 trunk tensors are byte identical (SHA-256) to the plain file. The MTP layer is `blk.32`: 15 tensors, `Q8_0` matrices and `F32` norms, 128,176,128 bytes in the file. It is not in the Hadamard metadata's `weight_names`, so it is plain unrotated `Q8_0`. Its norms are stored as 1 + w, like the trunk's.

The layer computes `fc([enorm(embed(x[t+1])), hnorm(h[t])])`, with the embedding first and `h[t]` the trunk's final norm row, then one gated attention layer with its own KV cache, `shared_head_norm` and the tied output head.

## What changed

1. `ggufToConfig` reads `nextn_predict_layers` and subtracts it from `block_count`, so the trunk is 32 layers. It refuses a count that does not fit and refuses nextn layers on any architecture but `qwen35`.
2. `loadGgufWeights` streams `blk.32` through the same 16 MiB scratch loader as the trunk (`loadGgufMtp`): `eh_proj` as the fusion matrix, q, k and v as one `qkv3` entry, gate and up as one `gu2` entry, `attn_output` and `ffn_down`, the five norms and `[q_norm | k_norm]`. It throws if any of these matrices is Hadamard rotated. `ggufMtp: false` skips the layer and its bytes.
3. The draft head is the first 65,536 rows of the tied `token_embd` (`ggufMtpHot`, a multiple of 256 or the whole vocabulary). BPE token ids roughly follow merge order, so low ids are the common tokens and the prefix works as a hot list. On a row split embedding (the WebGPU floor) the prefix has to fit in the first slice, and the loader checks that. The head reads the embedding buffer in place, with its latent inverse transform, instead of copying rows.
4. Drafting runs on the Wave 14A GPU resident loop, the same one the g32 MTP head file uses. The embedding gather goes through `encodeEmbed` (row slices and the latent inverse transform), and the head through `headGemv` or the prefix GEMV.
5. The sync pass after a verify runs the MTP layer on one column for a GGUF head (`mtpPickColWgsl`, `mtpPosWgsl` with `pickOnly`). It copies the accepted column's row, q and gate before attention, instead of running the whole layer on K + 1 columns. The generic `Q8_0` GEMV has no multi-column kernel, so the full K + 1 column sync pass grew with K and made K = 3 and 4 slow. Drafts are unchanged: the same tokens and the same acceptance.
6. `drafter: 'mtp'` with no draft count drafts K = 1 a round on a GGUF MTP layer (`mtpDefaultDraft`). `loadGguf` sets `draft: 0` on the engine, so the request's `drafter: 'mtp'` takes `mtpDefaultDraft` unless the engine was loaded with a draft count above 0. A GGUF engine refuses `attachMtp()`.
7. Gates. A GGUF MTP layer drafts only where the word-fold multi-column verify kernels run (`verifyCols` 16: the fast tier with a ternary 2-bit trunk, at full limits and at the floor). Elsewhere `drafter: 'mtp'` decodes plain and sets `lastMtpGated`. On the word-fold path an acceptance gate keeps, per adapter and K, the accepted share of drafts of the last request that drafted at least 16 tokens. Under 0.4 (`ggufMtpMinAcc`), the next 8 requests on that adapter and K decode plain and the one after re-probes. Dividing 1 + acceptance by each prompt's K = 1 speedup in the K A/B below puts a round at 1.20 to 1.45 plain steps, mean 1.38, so drafting loses under a share of about 0.38.

`calibrateVerify` was tried first as the gate, and dropped for this path. It times the host round trip `verifyDraftTokens`, not the GPU resident MTP round, and in a development run it priced a 2-column pass at 2.36 plain steps at the floor, where the interleaved A/B shows MTP faster.

## Gates

| Gate | Result |
|---|---|
| `trunkExactVsPq2` | true |
| `trunkExactVsPtq1` | true |
| `mtpExactAllRuns` | true |
| `floorExact` | true |
| `loraExact` | true |
| `portableExact` | true |
| `fastTierDrafts` | true |
| `floorDrafts` | true |
| `acceptanceGate` | true |
| `portablePlain` | true |
| `deviceErrors` | 0 |
| `consoleErrors` | 0 |
| `pageErrors` | 0 |
| `wasmCalls` | 0 |

`fastTierDrafts` and `floorDrafts` say no request in the A/B and floor phases was gated. `portablePlain` says drafter `'mtp'` decoded plain on both portable tiers. `acceptanceGate` is the live gate test below.

## Trunk exactness, MTP OFF

The 12 prompt suite (code, JSON, job application, RAG, prose and math, two each), greedy, 128 new tokens at most, on three engines in the same page: the MTP file with the layer loaded, the plain `PQ2_0` file and the `Ternary-Bonsai-2-4B-PTQ1_0.gguf` file (949,549,920 bytes). 12 of 12 token SHA-256 equal on both comparisons. Loading the MTP layer does not change a single trunk token.

## Acceptance per K

Accepted drafts per verify pass, 65,536 row head, every run SHA-256 equal to MTP OFF:

| Prompt | K = 1 | K = 2 | K = 3 | K = 4 |
|---|---|---|---|---|
| code-py | 0.843 | 1.529 | 2.175 | 2.256 |
| code-ts | 0.767 | 1.304 | 1.529 | 1.633 |
| json-resume | 0.984 | 1.867 | 2.765 | 3.448 |
| json-job | 0.982 | 1.974 | 2.645 | 3.520 |
| apply-form | 0.917 | 1.788 | 2.407 | 2.680 |
| apply-cover | 0.764 | 1.169 | 1.327 | 1.415 |
| rag-quote | 0.887 | 1.703 | 2.125 | 2.571 |
| rag-job | 0.872 | 1.704 | 2.650 | 3.294 |
| prose-tech | 0.707 | 1.048 | 1.203 | 1.281 |
| prose-story | 0.640 | 1.016 | 1.085 | 1.158 |
| math-word | 0.969 | 1.826 | 2.447 | 3.129 |
| math-algebra | 0.910 | 1.633 | 2.000 | 2.375 |
| mean accepted / pass | 0.854 | 1.547 | 2.030 | 2.397 |
| mean tokens / pass | 1.862 | 2.546 | 3.027 | 3.393 |

Head size sweep (same 12 prompts, mean accepted per pass, 192 runs, all exact):

| Head rows | K = 1 | K = 2 | K = 3 | K = 4 |
|---|---|---|---|---|
| 16,384 | 0.762 | 1.289 | 1.659 | 1.893 |
| 32,768 | 0.819 | 1.429 | 1.870 | 2.173 |
| 65,536 | 0.854 | 1.547 | 2.030 | 2.397 |
| full (248,320) | 0.882 | 1.592 | 2.119 | 2.519 |

The full 248,320 row head accepts 3% to 5% more, but a GEMV over the whole vocabulary was the largest part of the draft step in the development profile. 65,536 rows keeps most of the acceptance.

## Interleaved A/B, MTP OFF vs MTP ON (default K = 1)

| Prompt | Category | OFF tok/s (median) | ON tok/s (median) | paired ratio (median) | paired ratios | tokens / pass | same tokens |
|---|---|---|---|---|---|---|---|
| code-py | code | 21.55 | 29.09 | 1.350 | 1.404, 1.214, 1.350 | 1.83 | yes |
| code-ts | code | 19.83 | 28.32 | 1.346 | 1.346, 1.514, 1.264 | 1.75 | yes |
| json-resume | json | 20.76 | 29.80 | 1.389 | 1.389, 1.442, 1.360 | 2.00 | yes |
| json-job | json | 17.79 | 24.18 | 1.374 | 1.249, 1.374, 1.448 | 2.00 | yes |
| apply-form | apply | 17.82 | 21.90 | 1.234 | 1.234, 1.229, 1.577 | 1.94 | yes |
| apply-cover | apply | 18.18 | 23.65 | 1.262 | 1.262, 1.301, 1.163 | 1.78 | yes |
| rag-quote | rag | 16.91 | 20.50 | 1.213 | 1.187, 1.213, 1.252 | 1.91 | yes |
| rag-job | rag | 16.41 | 18.96 | 1.151 | 1.100, 1.151, 1.272 | 1.90 | yes |
| prose-tech | prose | 17.53 | 21.10 | 1.204 | 1.251, 1.188, 1.204 | 1.71 | yes |
| prose-story | prose | 17.65 | 35.56 | 2.015 | 1.712, 2.032, 2.015 | 1.65 | yes |
| math-word | math | 21.00 | 39.42 | 1.820 | 1.344, 2.172, 1.820 | 1.97 | yes |
| math-algebra | math | 18.03 | 33.17 | 1.712 | 1.702, 1.712, 1.840 | 1.91 | yes |

By category (tok/s columns are means of the per prompt medians; the ratio is the median of all paired ratios in the category):

| Category | OFF tok/s (median) | ON tok/s (median) | paired ratio (median) | tokens / pass |
|---|---|---|---|---|
| code | 20.69 | 28.70 | 1.348 | 1.79 |
| json | 19.27 | 26.99 | 1.382 | 2.00 |
| apply | 18.00 | 22.77 | 1.248 | 1.86 |
| rag | 16.66 | 19.73 | 1.200 | 1.90 |
| prose | 17.59 | 28.33 | 1.482 | 1.68 |
| math | 19.51 | 36.29 | 1.766 | 1.94 |

Overall: OFF 18.62 tok/s, ON 27.14 tok/s (means of the per prompt medians), median paired ratio 1.345, geometric mean of the per prompt medians 1.401. All 72 runs have the same tokens as MTP OFF.

## Where the time goes

Recorded GPU resident ops replayed back to back on code-py, interleaved per rep, in ms and in plain steps of the same rep:

| K | plain step ms | verify pass ms | verify in steps | sync pass ms | draft chain ms | draft ms per drafted token | draft chain in steps |
|---|---|---|---|---|---|---|---|
| 1 | 37.66 | 63.99 | 1.699 | 5.65 | 4.93 | 4.93 | 0.131 |
| 2 | 36.24 | 44.48 | 1.227 | 5.44 | 11.53 | 5.77 | 0.318 |
| 3 | 45.24 | 64.15 | 1.418 | 7.69 | 22.08 | 7.36 | 0.488 |
| 4 | 43.50 | 119.08 | 2.737 | 10.60 | 26.21 | 6.55 | 0.602 |

This replay is the weakest table here. Each op set runs in its own submit, so outside load lands on the parts unevenly. In this run it put the 2-column verify of K = 1 at 1.70 plain steps and the 3-column verify of K = 2 at 1.23, and both can't be right on the same kernels. Use it for the draft side only: the K step draft chain costs 0.13 to 0.60 plain steps, 4.93 to 7.36 ms per drafted token.

The default K comes from a separate interleaved A/B of plain, K = 1, 2 and 3 on six prompts, 3 rounds, arm order rotated every round (`research/receipts/wave2b_4b_mtp_k_ab_dev_m1.json`, a development run on the same drafting path, before the gates existed). Median paired ratio against plain:

| Prompt | K = 1 | K = 2 | K = 3 |
|---|---|---|---|
| code-py | 1.537 | 1.508 | 1.396 |
| json-resume | 1.386 | 1.492 | 1.867 |
| apply-form | 1.347 | 1.337 | 1.273 |
| rag-quote | 1.301 | 1.286 | 1.207 |
| prose-tech | 1.204 | 1.033 | 0.848 |
| math-word | 1.471 | 1.422 | 1.490 |
| mean | 1.374 | 1.346 | 1.347 |

K = 1 has the best mean and never falls below 1.204. K = 3 wins big on json-resume but drops to 0.848 on prose-tech, because its verify pass costs more and prose rejects most of the extra drafts.

## WebGPU floor (`deviceLimits: 'floor'`)

A second engine on the WebGPU 1.0 default limits (134,217,728 B per storage binding, 268,435,456 B per buffer, 8 storage buffers, 16,384 B of workgroup memory). The embedding splits into row slices and the 65,536 row head lives in the first slice. `loadGguf` JS heap: base 36.7 MB, peak 137.8 MB, 101.1 MB above base, load 7796 ms. Interleaved A/B on 4 prompts:

| Prompt | OFF tok/s (median) | ON tok/s (median) | paired ratio (median) | paired ratios | accepted / pass | same tokens as fast tier OFF |
|---|---|---|---|---|---|---|
| code-py | 18.60 | 22.12 | 1.194 | 1.194, 1.172, 1.257 | 0.843 | yes |
| json-resume | 18.90 | 24.07 | 1.274 | 1.274, 1.542, 1.155 | 0.984 | yes |
| rag-quote | 17.78 | 23.72 | 1.370 | 1.137, 1.370, 1.370 | 0.887 | yes |
| prose-tech | 17.80 | 20.41 | 1.164 | 1.170, 1.050, 1.164 | 0.707 | yes |

Overall median paired ratio 1.183, OFF 18.27 and ON 22.58 tok/s. Every token stream equals the full limits engine's MTP OFF stream. The device-floor test (`sdk/tests/device-floor.node.ts`) builds the two new kernels at K 1 to 7 and four shapes: at most 8 storage buffers and 16,384 B of workgroup memory.

## LoRA plus MTP

`bonsai2_4b_apply_10mod_r32` (r 32, 200 modules, 60,948,480 parameters, 121,923,584 bytes on the GPU) mounted on the MTP engine. The adapter's 200 modules are all trunk modules (24 DeltaNet layers x 6 and 8 attention layers x 7), so MTP drafts from a hidden state the adapter changed, through an MTP layer it didn't touch.

| Prompt | output vs base | K = 1 accepted / pass | K = 2 accepted / pass | OFF tok/s (median) | ON tok/s (median) | paired ratio (median) | paired ratios |
|---|---|---|---|---|---|---|---|
| json-resume | same | 0.984 | 1.867 | 15.37 | 22.31 | 1.471 | 1.471, 1.515, 1.372 |
| json-job | same | 0.982 | 1.825 | 20.99 | 29.09 | 1.448 | 1.448, 1.498, 1.264 |
| apply-form | differs | 0.922 | 1.882 | 18.06 | 21.95 | 1.175 | 1.419, 1.142, 1.175 |
| apply-cover | differs | 0.753 | 1.098 | 18.47 | 20.52 | 1.308 | 1.482, 1.308, 0.887 |

Overall median paired ratio 1.396, OFF 18.23 and ON 23.47 tok/s. With the adapter, MTP ON equals MTP OFF on every run, and after unmounting the base output equals the pre-adapter run. On the two JSON prompts the adapter does not change the output; on the two apply prompts it does, and acceptance stays close to the base model's (apply-form 0.922 against 0.917, apply-cover 0.753 against 0.764).

## Acceptance gate, live

`ggufMtpMinAcc` forced to 0.99 on prose-story, ten requests in a row on the base model:

| Request | drafted | tokens | accepted / pass | decoded |
|---|---|---|---|---|
| 1 | 29 | 48 | 0.690 | MTP |
| 2 | 0 | 124 |  | plain (gated) |
| 3 | 0 | 48 |  | plain (gated) |
| 4 | 0 | 48 |  | plain (gated) |
| 5 | 0 | 48 |  | plain (gated) |
| 6 | 0 | 48 |  | plain (gated) |
| 7 | 0 | 48 |  | plain (gated) |
| 8 | 0 | 48 |  | plain (gated) |
| 9 | 0 | 48 |  | plain (gated) |
| 10 | 29 | 48 | 0.690 | MTP |

The first request drafts and records its share, the next eight decode plain, the tenth drafts again. Request 2 ran the full 128 tokens and equals MTP OFF.

## Portable tiers

| Tier | Prompt | OFF tok/s | drafter mtp tok/s | drafting | same tokens as fast tier |
|---|---|---|---|---|---|
| portable-wg-f16 | code-py | 9.62 | 8.81 | gated, plain decode | yes |
| portable-wg-f16 | json-job | 8.68 | 8.42 | gated, plain decode | yes |
| portable-wg-f32 | code-py | 16.92 | 10.90 | gated, plain decode | yes |
| portable-wg-f32 | json-job | 12.64 | 16.01 | gated, plain decode | yes |

Both portable tiers decode plain when asked for `drafter: 'mtp'`, with the same tokens as the fast tier. The OFF and drafter columns are both plain decode, so their gap is the run to run noise on this machine. In development runs before this gate, single MTP runs on `portable-wg-f16` came out slower on one prompt and faster on the other, and `calibrateVerify` priced a 2-column verify there at about 1.5 plain steps, about break-even for K = 1. Those runs are not committed. This table shows only that the gate holds and the tokens match.

## Regression check: Ternary-Bonsai-2-2B `Q2_0` against llama.cpp

No adapter, no drafter, on the final code: `scripts/bench-lora-bonsai2-chrome.mjs` with `SKIP_LORA=1` (`research/receipts/wave2b_parity_bonsai2_2b_q2_3tier_m1.json`, load average 3.03 4.13 5.1 at the start). 12 of 12 prompts give the same tokens as llama.cpp on fast-sg32-f16, portable-wg-f16 and portable-wg-f32. The GGML and Hadamard GPU known answer tests pass 348 of 348 on the fast tier and 339 of 339 on each portable tier. 0 Dawn or validation errors, 0 console or page errors, 0 WASM calls.

## Engine

Fast tier `fast-sg32-f16`, load 8192 ms, JS heap peak 143.3 MB (116.7 MB above base). The MTP layer holds 135,712,768 bytes of GPU weights. Live VRAM 1,530,770,256 bytes in total. 0 Dawn or validation errors, 0 console errors, 0 page errors, 0 WASM calls.

## Limits

- One M1 under outside load. Single paired ratios range from 1.100 to 2.172; the medians above are the claim, not any one run. Nothing was run on RTX, Intel or AMD hardware for this wave.
- MTP does not draft on the portable tiers or on GGUF trunks that are not ternary 2-bit.
- K above 1 accepts more per pass but did not beat K = 1 on average. The `Q8_0` MTP layer runs on the generic GEMV, which has no multi-column kernel.
- The acceptance gate's 0.4 bar is sized for K = 1.
