# Live LoRA hot-swap and Ternary-Bonsai-2-2B on Apple M1 Chrome

Measured 2026-12-17T06:55:47.215Z on branch `feat/live-lora-hotswap-and-bonsai2-2b` (from `a777659 (v0.2.0)`). Colab compute units used: 0. Megatron used: no. Pushed: no. Published to npm: no.
Raw numbers: `research/receipts/live_lora_hotswap_bonsai2_2b_m1_receipt.json` (every number below is read from it).

## Verdict

Correctness: **PASS on fast-sg32-f16 and portable-wg-f16; portable-wg-f32 is limited by the trunk run to run noise of that tier**. portable-wg-f32 is not run to run bit exact with no adapter at all: four identical prefills on a trunk that never saw an adapter gave different logits hashes, and the same happens on an unmodified main at a777659 (checked in a detached worktree). Its restored-null difference is the same size as that noise, so the bit exact claim is made for the two f16 tiers only. One frozen Ternary-Bonsai-2-2B trunk (546689504 bytes, qwen35, 24 layers, Q2_0 with 512 point Hadamard) carried two unmerged PEFT style adapters (rank 8 and rank 32) in the same live Chrome session. Switching between them, and back to no adapter, took at most 0.1 ms per call (0.0003 ms mean over 3000 swaps) with zero trunk reloads. After the round trip null, r8, r32, null on the fast tier the plain trunk reproduced the first run bit for bit (the portable-wg-f16 tier did the same; portable-wg-f32 did not, see the note above): tokens equal and the SHA-256 of the raw logits equal.

The adapters are not free at run time. Plain decode is 31.32 tok/s, 25.33 with r8 active (19.1% slower) and 21.78 with r32 active (30.5% slower). With no adapter active the engine takes the base path with no extra kernel (the first statement of the hook is a null test, checked in the Node suite).

## Ternary-Bonsai-2-2B on the fast tier (no adapter)

| Metric | Value |
| --- | --- |
| Plain decode tok/s, median of 3 runs of 192 tokens | 30.29 |
| Cold TTFT, 1630 token prompt, median of 3 | 6.76 s |
| Cached prefix TTFT, 1400 reused + 230 new tokens, median of 3 | 1.04 s |
| Weights on the GPU (trunk only) | 594476288 bytes |
| Peak live GPU bytes (trunk only) | 811538704 bytes |
| Weights on the GPU with both adapters | 672627968 bytes |
| Peak live GPU bytes with both adapters | 901437520 bytes |
| Load ms (fast tier) | 4254.7 |

Raw trials. Decode tok/s: 31.18, 29.86, 30.29. Cold TTFT ms: 6789.5, 6755.4, 6567.5. Cached TTFT ms: 1044.5, 1090.7, 1041.4. The cached first token equals the uncached run's first token: true.

## What ran

- Model file: `Ternary-Bonsai-2-2B-Q2_0.gguf`, 546689504 bytes, SHA-256 `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`. Types: Q2_0 x 151, F32 x 54. The output head is tied to the embedding.
- Adapter: apple metal-3, subgroup size 32. Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36
- Reference: llama-server (Homebrew build 12774) /completion, temperature 0, top_k 1, 64 new tokens, Metal.
- M1 load average before the run: 2.25, 2.29, 2.4. Another local agent's llama-server (a Qwen3.5-2B Q4_K_M model, port 18124) was loaded and idle-ish on this Mac for the whole run; no llama-completion was running. A background ANECompilerService also held a core. Decode tok/s moved between 30.3 and 36.2 across three runs of the same build on this shared machine (see Run history), so treat absolute speeds as a range, not a point.

## Correctness on all three tiers

| Tier | GPU KAT | LoRA KAT | Parity vs llama.cpp | Parity after the swaps | Dawn errors | Validation errors | Console errors | Page errors | WASM calls | Load ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | 173 of 173 | 10 of 10 | 12 of 12 | 12 of 12 | 0 | 0 | 0 | 0 | 0 | 4254.7 |
| portable-wg-f16 | 173 of 173 | 10 of 10 | 12 of 12 | 12 of 12 | 0 | 0 | 0 | 0 | 0 | 4040.8 |
| portable-wg-f32 | 173 of 173 | 10 of 10 | 12 of 12 | 12 of 12 | 0 | 0 | 0 | 0 | 0 | 3757.6 |

The 12 prompts are 6 raw continuations and 6 chat prompts with thinking off. Each ran up to 64 greedy tokens. Prompt token ids match llama.cpp on every prompt, and the generated ids match on every prompt on every tier (identical ids across tiers: true). The same 12 prompts were run again after the adapter swaps with no adapter active; the ids equal the pre-adapter run on every tier: true.

| Prompt kind | Prompt tokens | Reference tokens | Exact on all tiers |
| --- | --- | --- | --- |
| raw | 5 | 64 | true |
| raw | 4 | 64 | true |
| raw | 15 | 64 | true |
| raw | 8 | 64 | true |
| raw | 20 | 64 | true |
| raw | 18 | 64 | true |
| chat | 19 | 24 | true |
| chat | 28 | 16 | true |
| chat | 22 | 8 | true |
| chat | 22 | 64 | true |
| chat | 32 | 20 | true |
| chat | 22 | 64 | true |

## The adapters

| Adapter | Rank | Source | Modules | Parameters | GPU bytes | Load ms |
| --- | --- | --- | --- | --- | --- | --- |
| r8 | 8 | PEFT adapter_config.json + adapter_model.safetensors (F16) | 150 | 7815168 | 15630336 | 93.8 |
| r32 | 32 | in-memory createSyntheticLoraAdapter | 150 | 31260672 | 62521344 | 351.5 |

Targets: every q/k/v/o/gate/up/down module of the 6 full attention layers and every in_proj_qkv/in_proj_z/out_proj/gate/up/down module of the 18 Gated DeltaNet layers. The rank 8 adapter went through the PEFT parser as an F16 `adapter_model.safetensors` of 15670024 bytes. The adapters are synthetic (random A, small random B); they test the machinery, not any trained behavior.

## Hot-swap latency (fast tier, 1000 round trips of 3 swaps)

| Swap | Calls | Median ms | p99 ms | Max ms | Mean ms |
| --- | --- | --- | --- | --- | --- |
| to null | 1000 | 0 | 0.1 | 0.1 | 0.0013 |
| to r8 | 1000 | 0 | 0.1 | 0.1 | 0.0014 |
| to r32 | 1000 | 0 | 0.1 | 0.1 | 0.0013 |

performance.now() in Chrome is quantised to 0.1 ms, so the per call median reads 0; the batched mean is the sub-resolution figure. Batched: 0.9 ms for 3000 swaps, 0.0003 ms each. Largest single call 0.1 ms, under 1 ms: true.
The first generate after the first ever activation of an adapter records that adapter's decode passes once (8 token generate, ms: no adapter 455.5, r8 541.6, r32 602); the recording is parked per adapter and every later swap restores it with no rebuild.

## Decode and prefill cost of an active adapter (fast tier)

| Active adapter | Decode tok/s runs | Median tok/s | Overhead vs none | Cold TTFT, 1630 tokens, median |
| --- | --- | --- | --- | --- |
| none | 31.74, 30.78, 31.32 | 31.32 | 0 | 6.58 s |
| r8 | 25.33, 24.85, 25.99 | 25.33 | 19.1% | 6.45 s |
| r32 | 21.12, 21.78, 21.86 | 21.78 | 30.5% | 14.29 s |

Cold TTFT trials ms: none 6541.8, 6583.1, 6668.3; r8 6452.3, 6468.8, 6174.1; r32 14277.5, 14454.6, 14291.9. The r8 prefill measured no slower than no adapter and I did not isolate why (an adapter on gate_proj and up_proj also swaps the fused SwiGLU GEMM for two plain GEMMs and a silu-mul kernel). The rank 32 prefill costs more than twice as much, because the A kernel launches rank x tokens small reduction workgroups per module call. Neither kernel was tuned.

## Zero forgetting proof (same live engine, no reload)

Prompt: "The three most important things to know about WebGPU are", 64 greedy tokens, then the raw f32 logits of a one prompt prefill.

| Step | Active adapter | Tokens | SHA-256 of token ids | SHA-256 of logits |
| --- | --- | --- | --- | --- |
| 1 | null | 64 | `baa5c0722cb8a40a76ba0b0811f6d579b72a6659180c4f6618bab65fae304897` | `e1926649d23b19d4a57f78cd333dc2d5a3169cdec4caa6d9bcf7f7ffb9f53c93` |
| 2 | r8 | 64 | `54e9c6dcf31c4f124bd0bcbc16ef7421cff294f12a94105983a53baf481d4ab6` | `ca2d20db66daff7bde433acd3050b1606d943c864dfa564d1e708d1961eed017` |
| 3 | r32 | 64 | `694f4a4dc1b7acdaef136bfd400779c8290f1ae2add30ce20c96849441cd46ae` | `f420ae043a77469afa8d10f5fcde2f206c849bd39d2a56a0ba87ffb6cf80fd73` |
| 4 | null | 64 | `baa5c0722cb8a40a76ba0b0811f6d579b72a6659180c4f6618bab65fae304897` | `e1926649d23b19d4a57f78cd333dc2d5a3169cdec4caa6d9bcf7f7ffb9f53c93` |

- r8 changes the tokens: true (first difference at token 8).
- r32 differs from both: true (first difference vs none at token 4, vs r8 at token 4). Both adapters change the logits: true.
- Back on null: tokens bit exact true, logits bit exact true, trunk reloads 0.

Per tier:

| Tier | r8 changes tokens | r32 changes tokens | None restored, tokens | None restored, logits | Max abs logit diff after restore | Trunk run to run bit exact (control) | Control max abs logit spread | Swap max ms | Decode tok/s none / r8 / r32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | true | true | true | true | 0 | true | 0 | 0.1 | 31.32 / 25.33 / 21.78 |
| portable-wg-f16 | true | true | true | true | 0 | true | 0 | 0.1 | 20.51 / 18.83 / 17.59 |
| portable-wg-f32 | true | true | false | false | 0.00559 | false | 0.00562 | 0.1 | 25.23 / 21.17 / 19.31 |

## Plumbing identities (fast tier)

- Zero B adapter (every module present, B = 0, so the split SwiGLU path runs): max absolute logit difference vs no adapter 0, same argmax true, 64 tokens equal true. Per tier tokens equal: fast-sg32-f16 true, portable-wg-f16 true, portable-wg-f32 true.
- Rank duplication (r16 built as [A; A] and [B B] with alpha 8, scale 0.5, against r8 with alpha 8, scale 1; the same delta): max absolute logit difference 0.00845 against a logit range of 15.702, adapter vs none 0.9821, same argmax true, 64 tokens equal true, tokens differ from none true. Per tier tokens equal: fast-sg32-f16 true, portable-wg-f16 true, portable-wg-f32 true.
- Prefix cache isolation: a 400 token prefix saved under r8; reused tokens when asked under r8 400, under none 0, under r32 0. Isolated: true.

## Tests and checks

- Node suite `sdk/tests/live-lora-hotswap.node.ts`: 13 of 13 cases pass (PEFT F32, F16 and BF16 parsing, dense and hybrid target mapping, exact Float64 LoRA math for T = 1 and T = 16, SwiGLU pre-activation, Hadamard input invariance, prefix scope isolation, three tier kernel text).
- GPU kernel test of the LoRA kernels (`src/decoder/gguf/loraSelftest.ts`): fast-sg32-f16 10 of 10, portable-wg-f16 10 of 10, portable-wg-f32 10 of 10.
- npm run typecheck: pass
- npm test: all 17 suites pass (live-lora-hotswap 13 of 13, bonsai2-ternary 14 of 14, q1-0-bonsai 12 of 12, portable-wgsl-tier 6 of 6)
- npm run check:facts: ok (79/79 facts, 6/6 drift dots)
- npm run build: ok
- npm run build:pkg: ok (3 JS files, 81 declaration files, 0 bare imports, 0 WASM)
- npm pack --dry-run: ok (172 files, 935.9 kB)

## Run history

- This receipt is the third run of the same engine build. The first was a fast tier only trial: plain decode 36.16 tok/s, cold TTFT 8.44 s, cached TTFT 1.26 s, adapters none / r8 / r32 36.26 / 27.33 / 23.98 tok/s, largest swap call 0.2 ms.
- The second was a full three tier run: fast tier plain decode 36.03 tok/s, cold TTFT 8.58 s, cached TTFT 1.38 s, adapters none / r8 / r32 36.18 / 27.32 / 23.99 tok/s. On portable-wg-f32 it got parity 11 of 12 (the boiling point raw prompt stopped at 54 tokens against 64) and its restored none run was not bit exact. That is what led to the determinism control added for this run.
- The final run (this receipt) measured slower decode and faster prefill on the same build on the same shared machine. I report it unchanged rather than picking the fastest run. Decode on the fast tier therefore ranges 30.29 to 36.16 tok/s across the three runs.
- No code was changed between the second and third run except the determinism control in the benchmark script.
- portable-wg-f32 was 12 of 12 in this run and 11 of 12 in the previous one with the same build: its trunk is not run to run deterministic (see the f32 note above).

## Limits

- The LoRA input is the matmul's own unrotated activation, so a PEFT adapter trained on unpacked weights applies identically on the Hadamard rotated Bonsai-2 trunk and on an unrotated trunk. This is proved in the Node suite on the math and live only on this one Q2_0 Hadamard model; no second trunk was run.
- gate_proj and up_proj adapters need a GGUF trunk. On a g32 export the fused SwiGLU GEMV cannot take a pre-activation delta and `loadLoraAdapter` throws.
- DeltaNet adapters on a model with fewer key heads than value heads (Qwen3.5-4B) are rejected, because the GGUF reorders those rows.
- Adapters are synthetic. No trained adapter quality claim is made, and there is no comparison with merged weights because the trunk is quantized.
- Speculative drafters (MTP, EAGL1) were not run with an adapter; their GPU resident rounds are released on every swap.
