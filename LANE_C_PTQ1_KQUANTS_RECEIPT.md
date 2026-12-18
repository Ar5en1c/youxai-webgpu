# Lane C receipt: PTQ1_0 repack, TQ1_0 / TQ2_0 repack, K-quant and legacy kernels

Branch `feat/ggml-split-swiglu-prefill-speedup`, base `fe584e7`. Every number below is copied from the JSON receipts in `research/receipts/`: `ptq1_bonsai2_4b_m1_receipt.json`, `ptq1_bonsai2_9b_m1_smoke.json`, `q3km_qwen3_1_7b_m1_receipt.json`. Machine: Apple M1, Chrome 159.0.0.0, 8 cores. llama-server was stopped for every Chrome run (llamaServerRunning false). The user's own Chrome stayed open (other Chrome main processes before launch: 1); each script launches its own Chrome.

## What was added

* PTQ1_0 (type 143): a lossless load-time CPU repack into the PQ2_0 GPU block. Every kernel then reads it with the PQ2_0 decoder, and the Q2 fast decode kernel serves it.
* TQ1_0 (34) and TQ2_0 (35): each 256 weight block repacks into two PQ2_0 GPU blocks with the f16 scale written to both (18 words per block). They take the generic kernel.
* Q3_K (padded 110 to 112 B), Q2_K, IQ4_NL, Q4_1, Q5_1: CPU dequant, repack and WGSL decoders in the existing unit contract. Q2_K returns finished weights from its code function because each 16 weight sub-block has its own min.
* `src/decoder/engine.ts`: 0 lines changed.

## Gate 1: PTQ1_0 repack is byte identical to the PQ2_0 twin

`scripts/verify-ptq1-repack.mjs` on Ternary-Bonsai-2-4B-PTQ1_0.gguf (949549920 B) and Ternary-Bonsai-2-4B-PQ2_0.gguf (1146465120 B):

| Check | Result |
| --- | --- |
| PTQ1_0 tensors with equal GPU bytes (SHA-256) | 201 of 201 |
| PTQ1_0 tensors that differ | 0 |
| Other tensors with identical raw bytes | 225 equal, 0 differ |
| Missing tensors | 0 |
| Blocks compared | 32819200 (4200857600 weights) |
| GPU bytes of the 201 tensors | 1181491200 |
| Repack only, Node | 4757 ms |

## Gate 2: Ternary-Bonsai-2-4B, PTQ1_0 against PQ2_0 in Chrome

Greedy 48 tokens from "The capital of France is", raw f32 logits read after prefill and after the last decode step. Token SHA-256 (all tiers): `9234f23b674a6004efaddb9d3f297693320bbcf5db7257d655a350aa30351278`.

| Tier | KAT cases failed | Tokens equal | Logits equal (prefill / decode) | Load ms PTQ1_0 / PQ2_0 | Repack ms PTQ1_0 / PQ2_0 | Decode tok/s PTQ1_0 / PQ2_0 | Load avg before | Dawn + validation | Console | Page | WASM calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | 0 of 286 | true | true / true | 6108 / 4908 | 3017 / 1244 | 28.2 / 28.2 | 1.55 1.96 2.14 | 0 | 0 | 0 | 0 |
| portable-wg-f16 | 0 of 286 | true | true / true | 6307 / 4775 | 3037 / 1234 | 20.3 / 19.8 | 1.95 2.06 2.16 | 0 | 0 | 0 | 0 |
| portable-wg-f32 | 0 of 286 | true | true / true | 6985 / 5690 | 3049 / 1286 | 17.3 / 19.5 | 3.12 2.37 2.27 | 0 | 0 | 0 | 0 |

GPU weight bytes after engine load: PTQ1_0 1201129472, PQ2_0 1201129472. File sizes: 949549920 B against 1146465120 B. Standalone repack kill gate (6000 ms on the 4B) is met in all three tiers.

The first f32 pass decoded PTQ1_0 at 17.3 tok/s against 19.5 for PQ2_0, at a load average of 3.12. A rerun of that tier alone (load average 4.08) gave 19.5 against 19.6 tok/s, tokens equal true, logits equal true / true. Both runs stay in their JSON.

## Gate 3: Ternary-Bonsai-2-9B PTQ1_0 smoke (fast tier): BLOCKED, not passed

The engine refused the file before any GPU work: `gguf: unsupported prism.hadamard.block_size 4096 (a power of two up to 512)`. This is the Hadamard block of the model (4096), a limit in `hadamard.ts` that is not part of this lane. What did run in Chrome is the standalone repack of the weight tensors of Ternary-Bonsai-2-9B-PTQ1_0.gguf (1997486976 B):

| Measure | Value |
| --- | --- |
| Weight tensors repacked | 274 |
| Repack ms | 7810 |
| Read ms | 4559 |
| GPU layout bytes | 2544500736 (2544.5 MB) |
| Engine load, decode tok/s, coherent output | not measured |
| Console / page errors, WASM calls | 0 / 0, 0 |

## Gate 4: Qwen3-1.7B Q3_K_M against llama.cpp: 12 of 12 NOT met on two tiers

Model Qwen3-1.7B-Q3_K_M.gguf (939539008 B, SHA-256 `8070f21b9763ef653289e20252592d0aab6680948f36eb5b4362d403fef09170`). References: llama-server (Homebrew build 12774, Metal, -ngl 99), scripts/make-llama-refs.mjs, 12 prompts x 64 greedy tokens, stopped before every Chrome run.

| Tier | KAT cases failed | Parity exact | Load ms | Repack ms | Decode tok/s | Load avg before | Dawn + validation | Console | Page | WASM calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fast-sg32-f16 | 0 of 286 | 11 of 12 | 2784 | 221 | 38.1 | 2.05 2.17 2.31 | 0 | 0 | 0 | 0 |
| portable-wg-f16 | 0 of 286 | 12 of 12 | 2806 | 225 | 36.4 | 1.37 2 2.24 | 0 | 0 | 0 | 0 |
| portable-wg-f32 | 0 of 286 | 11 of 12 | 2839 | 225 | 33.1 | 1.46 1.94 2.21 | 0 | 0 | 0 | 0 |

The one prompt that differs is index 4 ("In 1969, humans first walked on the Moon. The mission that achieved this was"), first differing token 25, on fast-sg32-f16 and portable-wg-f32. Diagnosis from `divergenceDiagnosis` in the receipt: At token 25 the top two candidates are 0.0058 nats apart in llama.cpp Metal and 0 nats apart in this engine on the f32 tier (a tie). Over positions 24 to 26 the largest log-probability difference to llama.cpp Metal on a shared top-4 token is {"portable-wg-f32":0.0118,"portable-wg-f16":0.013,"fast-sg32-f16":0.0095} nats. llama.cpp CPU backend diverges from llama.cpp Metal on the same prompt at token 6.

Per the kill gate, Q3_K is marked experimental: it ships with the kernel known-answer tests, and the owner decides whether a near tie flip is acceptable.

## Gate 5: CPU dequant against gguf-py, 10,000 random blocks per type

Reference: gguf-py gguf.quants.dequantize from vendor/prism-llama.cpp/gguf-py (numpy 1.26.4), random blocks with finite random f16 scales, seed 20261217, 10000 blocks per type. Comparison: bit equality of the float32 results against dequantTensor in src/decoder/gguf/dequant.ts.

| Type | ggml id | Blocks | Weights | Bit mismatches |
| --- | --- | --- | --- | --- |
| Q4_1 | 3 | 10000 | 320000 | 0 |
| Q5_1 | 7 | 10000 | 320000 | 0 |
| IQ4_NL | 20 | 10000 | 320000 | 0 |
| Q2_K | 10 | 10000 | 2560000 | 0 |
| Q3_K | 11 | 10000 | 2560000 | 0 |
| TQ1_0 | 34 | 10000 | 2560000 | 0 |
| TQ2_0 | 35 | 10000 | 2560000 | 0 |

PTQ1_0 has no gguf-py decoder; its reference is the PQ2_0 twin file (Gate 1), and TQ1_0 / TQ2_0 repacks are checked in `universal-quants` by decoding the two PQ2_0 blocks and comparing with the gguf-py exact dequant.

## GPU known-answer test on all three tiers

`verifyGgmlKernels` now covers PTQ1_0, TQ1_0, TQ2_0, Q4_1, Q5_1, IQ4_NL, Q2_K and Q3_K in GEMV (C 1 and 4, store, add, swiglu), prefill GEMM, embed and mixed gate | up pairs. Worst relative error per new type, fast-sg32-f16 tier (limit 2e-3 on f16 tiers, 5e-5 on f32):

| Type | fast-sg32-f16 | portable-wg-f32 |
| --- | --- | --- |
| PTQ1_0 | 2.65e-4 | 5.34e-7 |
| TQ1_0 | 3.03e-4 | 4.52e-7 |
| TQ2_0 | 2.49e-4 | 5.65e-7 |
| Q4_1 | 2.71e-4 | 3.09e-7 |
| Q5_1 | 4.67e-4 | 7.68e-7 |
| IQ4_NL | 3.26e-4 | 4.56e-7 |
| Q2_K | 4.18e-4 | 4.19e-7 |
| Q3_K | 5.58e-4 | 4.09e-7 |

KAT cases: fast-sg32-f16 286 of 286 pass, portable-wg-f16 286 of 286 pass, portable-wg-f32 286 of 286 pass (4B run); fast-sg32-f16 286 of 286, portable-wg-f16 286 of 286, portable-wg-f32 286 of 286 (Q3_K_M run).

## Local checks

* npm run typecheck exit 0
* npm test exit 0 with AJV_PATH set (the new suites are not in the run-node.mjs AJV_FREE list)
* node sdk/tests/run-node.mjs universal-quants: 9 passed, 0 failed (KQUANT_ORACLE_DIR set)
* node sdk/tests/run-node.mjs ptq1-repack: 4 passed, 0 failed

## Edits outside the file list, and open items

* `src/decoder/gguf/wgsl.ts`: one validation line in `ggmlQ2GemvWgsl` now calls the shared `isTwoBitGpuType` helper. The old literal check threw for type 143, so `q2FastEligible` alone could not route PTQ1_0 to the fast decode kernel. Lane B edits that function body; expect a one line merge touch.
* `sdk/tests/universal-gguf-small-models.node.ts`: the "unsupported type" assertion used Q2_K, which is now supported; it uses Q8_K (15).
* `sdk/tests/run-node.mjs` is not in this lane. The two new suites need adding to its AJV_FREE set, otherwise they ask for Ajv.
* 9B Ternary-Bonsai needs a 4096 wide Hadamard transform in the engine before it can load.
