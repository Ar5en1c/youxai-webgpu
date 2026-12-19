# v0.4.0 Wave 1 receipt: persistent prefix state (OPFS) and generateMany on GGUF with per-column LoRA

Branch `feat/v040-opfs-prefix-and-generatemany`, base `9836809` (v0.3.0). Every number below is copied from a JSON file in `research/receipts/`. The file is named next to each table. All Chrome runs used `scripts/bench-v040-chrome.mjs`. The Gate 2 pooling comes from `scripts/pool-v040-gate2.mjs`.

Machine: Apple M1 16 GB, Chrome 159, metal-3, tier `fast-sg32-f16` unless a row says otherwise. llama-server was stopped for every run (`llamaServer: []` at the start and end of each receipt).

Another session's Fable Phase 3 jobs (`run_p3_dev_fast.py`, then `run_p3_locked.py`, MPS) were on the same M1 for most of this work. They are recorded per run in `hostStart.otherGpuJobs` / `hostEnd.otherGpuJobs`, along with `loadavg`, swap and free memory. All speed comparisons are in-page and interleaved. The two arms alternate order every round, and the receipts report the median of the paired per-round ratios.

Models:

* `Ternary-Bonsai-2-2B-Q2_0.gguf`, 546689504 B, SHA-256 `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`
* `Ternary-Bonsai-2-4B-PTQ1_0.gguf`, 949549920 B, SHA-256 `56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60`
* `bonsai2_4b_apply_10mod_r32`, safetensors SHA-256 `664483d484ecbec22e2f212ad9c00512d40a9caac8e1a5eee8e8523037443e84`
* `bonsai2_4b_dom_pi_10mod_r32`, safetensors SHA-256 `9b3e9fbb260641b4d45850feceb455e0af949ee2453fb26c53b9a6d7729bc1f0`

The prompt is a fictional resume with a job description and a system prompt, followed by 12 questions. The shared prefix is 1401 tokens and the question suffixes are 18 to 29 tokens.

## Verdicts

| Gate | Result |
| --- | --- |
| A1. importPrefix < 300 ms vs cold prefill | PASS. Import median 117.5 ms vs cold prefill median 10844.1 ms (92.29x). Blob 98.605 MB. |
| A2. First 64 tokens SHA-256 identical after export, OPFS, import into a fresh engine, 12 prompts | PASS. 12/12 (cold prefill from position 0 also 12/12). Re-export of the imported state is payload identical. |
| A3. Guard refuses tampered, wrong tier, wrong adapter, wrong model | PASS. All 9 guard cases refused with the right code. |
| A4. FLOOR=1 (`deviceLimits: 'floor'`) | PASS. 12/12 parity, generateMany N=4 4/4 exact, 0 errors, max binding 134217728. |
| B1. Every stream equals its solo run, N = 2, 4, 8, 2B and 4B | PASS. 2/2, 4/4, 8/8 SHA-256 equal in every round of every run (6 runs, 28 rounds per N). |
| B2. N=8 aggregate >= 1.8x sequential | 2B PASS, 4B MISS. Pooled paired median at N=8: 2B 1.851 (13 rounds), 4B 1.715 (15 rounds). Best single run 4B 1.858, worst 1.553. See the Gate 2 section. |
| B3. Mixed LoRA batch (Base, Apply, DOM-PI) in one trunk pass | PASS. 3/3 streams equal their solo runs in all 5 rounds. The 3 adapters give 3 different outputs on the same suffix. |
| B4. End-to-end Apply demo | PASS on the import gate (median 236.2 ms). Wall clock median 6560.6 ms new vs 20092.4 ms old one-JSON cold (3.063x) and 94786.1 ms old per-field cold (14.448x). 6/6 field streams exact. JSON valid. |
| 0 errors, 0 WASM | PASS. Dawn/device 0, console 0, page 0, WASM calls 0 in every receipt below. One prefix run aborted on a Chrome `InvalidStateError` (see Part A). |
| Offline suite | PASS. See the last section. |

## What changed

* `src/decoder/prefixState.ts` (new): the `YXPF` blob format. A header with the token ids, the layout, tier, kernel build hash, model fingerprint and adapter id, then the payload. The payload holds the K and V rows `0..n` of each attention layer, then the recurrent state and conv ring of each Gated DeltaNet layer. The fingerprint is SHA-256 over the domain tag, model fingerprint, tier name, kernel build hash, token ids and adapter id. There is also a payload SHA-256. `PrefixStateError` codes: `BAD_MAGIC`, `BAD_VERSION`, `BAD_HEADER`, `BOUNDS`, `TAMPERED`, `FINGERPRINT_MISMATCH`, `MODEL_MISMATCH`, `TIER_MISMATCH`, `KERNEL_MISMATCH`, `ADAPTER_MISMATCH`, `LAYOUT_MISMATCH`, `CONTEXT`, `UNSUPPORTED`.
* `src/decoder/prefixOpfs.ts` (new): `savePrefixToOpfs`, `loadPrefixFromOpfs`, `deletePrefixFromOpfs`, `listPrefixesInOpfs`, `hasOpfs`. Without OPFS (Node, older browsers) save and delete return false and load returns null.
* `src/decoder/engine.ts`: `warm(ids | text)`, `exportPrefix(slot | ids)` (chunked MAP_READ readback), `importPrefix(blob)` (validate, then `queue.writeBuffer` into the live state, optional slot save), `modelFingerprint()`, `kernelBuildHash()`, `tierName`. `EngineOptions.modelFingerprint` overrides the default GGUF fingerprint (sorted metadata and the tensor table).
* `generateMany(prefix, streams, opts)`: forks N streams from one prefilled or imported prefix. Per adapter the prefix comes from the live state or an exact slot. Each stream's suffix is prefilled once and its K/V, DeltaNet state and conv ring are copied into the stream slot. Then every active stream decodes in one batched forward pass per step, with finished streams dropped from the column map. It handles per-stream positions, EOS, stop strings and `maxNewTokens`. Trunk matmuls and the head run the Lane 47C word-fold multi-column GEMV in column groups of at most 4 (`colGroup`, default 4).
* Per-column LoRA: each stream may name a loaded `loraId` or `null`. `planLoraColumnGroups` (lora.ts) orders columns base first, then each adapter in first-appearance order. The shared trunk GEMV runs once over all columns and each adapter group adds its delta over its own column range.
* `generateFields(context, fields)` / `planFields`: one short stream per JSON field, typed parsing (string, number, integer, boolean, enum), assembly and validation.
* Kernels: multi-stream (`ms`) forms of the DeltaNet prep and recurrence and of the head_dim 256 attention prologue, decode and merge. They read a per-column slot and position map. The non-ms WGSL text is byte-identical to `9836809`.
* Tests: new `sdk/tests/opfs-prefix.node.ts` (9 checks) and `sdk/tests/generatemany-gguf.node.ts` (7 checks), both in `AJV_FREE` and in `npm test`. `device-floor` sweeps the ms kernels. Two structural assertions were updated for the new call sites: `live-lora-hotswap` now requires every `matchPrefix` call to be scoped (the exact-slot lookup adds a fourth peek and hit pair), and `lora-fused` counts 7 submit-then-release sites (the fork prefill is the seventh).

## Part A: persistent prefix state (4B PTQ1_0)

`v040_prefix_state_4b_m1.json`. Load avg 2.85 4.42 5.28 at start, 2.62 3.71 4.58 at end. `run_p3_locked.py` at 19.9% CPU at start. Wall 553 s. 7 interleaved rounds, the first 2 untimed.

| Step | Median ms |
| --- | --- |
| Cold prefill, 1401 tokens | 10844.1 |
| exportPrefix | 163.6 |
| OPFS write | 193.9 |
| OPFS read | 43.4 |
| importPrefix (payload SHA check, no slot save) | 117.5 |
| importPrefix with slot save | 129.2 |
| importPrefix without payload SHA check | 50.5 |
| OPFS read + importPrefix | 160.9 |

Blob 98605264 B (98.605 MB). Payload 98598912 B, payload SHA-256 `81aafeab0e674f1e204d402a4535697d49163fcf37598c49e36c6b786547d1fb`. Model fingerprint `a75e7fa327a9e990e79183ef9a47158f5588cadd8cbc06e8a95327b659cdd300`, kernel build hash `817b429f018881694ed6b774df503adcaa2441af884939fbaa501ae6e90f8927`. `importSpeedupVsColdPrefill` 92.29.

Parity: engine A prefilled the prefix live. Engine B is a second, freshly loaded engine that only imported the blob read back from OPFS. Both answered all 12 questions for 64 new tokens (question 11, 0-indexed `parity[10]`, stops at 48 on EOS on both). `parityCount` 12/12, `coldParityCount` 12/12, both reused 1401 prefix tokens on every prompt, `reexportPayloadIdentical` true.

Guards, all refused with the expected code (`guardsAllRefused` true):

| Case | Code |
| --- | --- |
| one payload byte flipped | TAMPERED |
| last token id edited | FINGERPRINT_MISMATCH |
| truncated by 4 B | BOUNDS |
| base blob into an engine with Apply active | ADAPTER_MISMATCH |
| Apply blob into the base engine | ADAPTER_MISMATCH |
| floor-tier blob into the adapter-limits engine | TIER_MISMATCH |
| adapter-limits blob into the floor engine | TIER_MISMATCH |
| portable-wg-f16 blob into the fast engine | TIER_MISMATCH |
| 4B blob into the 2B engine | MODEL_MISMATCH |

The floor tier name is `fast-sg32-f16|apple|metal-3|||limits=floor` and the portable one is `portable-wg-f16|apple|metal-3|||limits=adapter`.

Earlier prefix runs, kept for the record:

* `v040_prefix_state_4b_m1_run1_contended.json` (load 5.24 3.76 3.37 at start, memory free 13%): cold 19339.4, export 140.6, OPFS write 157.5, OPFS read 56.9, import 114.6, OPFS + import 175.4 ms, 12/12 and 12/12, all guards refused.
* `v040_prefix_state_4b_m1_run2_failed.json`: load 13.34 7.84 6.86 at start, swap 5839.81M used of 7168.00M, memory free 22%. Timing rounds and 12/12 parity were logged to the console, then the page threw `InvalidStateError: An operation that depends on state cached in an interface object was made but the state had changed since it was read from disk.` in the guard section, which loads three more engines and an adapter. The receipt holds only the failure. The next run (above) in a calmer window passed end to end. The cause is not pinned down. It looks like Chrome's disk-backed blob storage under memory pressure, not the prefix code.

### FLOOR=1

`v040_floor_4b_m1.json`, `deviceLimits: 'floor'`, tier name `fast-sg32-f16|apple|metal-3|||limits=floor`, max binding 134217728. Load avg 5.66 6.68 6.18 at start. Cold prefill 9105.3 ms, export 737.9 ms, OPFS write 538.2 ms, OPFS read 49.5 ms, import 217.7 ms, blob 98.605 MB. Parity 12/12. generateMany N=4 on the imported prefix: 4/4 streams equal their solo runs, stream state 479789760 B. Errors 0, WASM 0.

## Part B: generateMany

`v040_smoke_2b_m1.json`: 2B, N=1, 2, 4 at 24 tokens, 7/7 streams equal their solo runs, errors 0.

### Gate 1 and Gate 2, in-page interleaved A/B

Sequential arm: N solo `generateIds` runs, one after another, each reusing the warm 1401-token prefix slot. Batch arm: one `generateMany` over the same N suffixes. 64 new tokens per stream. Aggregate tok/s counts every generated token over the arm's whole wall time, so the batch time includes the fork (each stream's suffix prefill and state copy).

Final runs:

`v040_generatemany_2b_m1.json` (5 rounds, load 4.7 5.49 5.79 at start, `run_p3_dev_fast.py` at 225.5% CPU at start):

| N | Seq tok/s median | Batch tok/s median | Speedup median | Exact |
| --- | --- | --- | --- | --- |
| 2 | 63.457 | 96.589 | 1.522 | 2/2 every round |
| 4 | 57.013 | 112.711 | 1.977 | 4/4 every round |
| 8 | 49.207 | 73.602 | 1.724 | 8/8 every round |

`v040_generatemany_4b_m1.json` (5 rounds, load 4.07 4.93 5.78 at start, memory free 77%, no other job listed at start; `run_p3_dev_fast.py e1` started before end):

| N | Seq tok/s median | Batch tok/s median | Speedup median | Exact |
| --- | --- | --- | --- | --- |
| 2 | 20.367 | 30.763 | 1.536 | 2/2 every round |
| 4 | 21.502 | 37.603 | 1.776 | 4/4 every round |
| 8 | 20.568 | 38.148 | 1.858 | 8/8 every round |

Every kept run, N=8 speedup median (`v040_gate2_pooled.json`):

| Model | File | Rounds | Load avg at start | N=8 median |
| --- | --- | --- | --- | --- |
| 2B | v040_generatemany_2b_m1_run1.json | 3 | 2.76 3.11 3.15 | 1.904 |
| 2B | v040_generatemany_2b_m1_run2_contended.json | 5 | 7.36 7.13 6.59 | 1.851 |
| 2B | v040_generatemany_2b_m1.json | 5 | 4.7 5.49 5.79 | 1.724 |
| 4B | v040_generatemany_4b_m1_run1_contended.json | 5 | 15.49 8.6 6.01 | 1.781 |
| 4B | v040_generatemany_4b_m1_run2_contended.json | 5 | 5.54 7.2 6.83 | 1.553 |
| 4B | v040_generatemany_4b_m1.json | 5 | 4.07 4.93 5.78 | 1.858 |

Pooled over every paired round:

| Model | N | Rounds | Pooled median | Min | Max | Rounds >= 1.8 |
| --- | --- | --- | --- | --- | --- | --- |
| 2B | 2 | 13 | 1.525 | 0.647 | 2.393 | 1 |
| 2B | 4 | 13 | 1.9 | 1.371 | 2.658 | 10 |
| 2B | 8 | 13 | 1.851 | 1.174 | 2.106 | 8 |
| 4B | 2 | 15 | 1.582 | 1.313 | 1.924 | 3 |
| 4B | 4 | 15 | 1.771 | 1.414 | 1.96 | 6 |
| 4B | 8 | 15 | 1.715 | 1.369 | 2.225 | 6 |

Gate 2 reading: the 2B clears 1.8x at N=8 pooled and in 2 of 3 runs. The 4B reaches it in 1 of 3 runs (1.858, the calmest start) and misses pooled at 1.715. Per-round data in `v040_generatemany_4b_m1.json` shows where the time goes at N=8. The batch arm takes 13002.8 to 16477.7 ms for 512 tokens: 63 decode steps in 9466.9 to 12125.9 ms plus a fork of 2635.4 to 4351.4 ms (eight suffix prefills of 18 to 29 tokens). The sequential arm takes 24248 to 29862.9 ms for the same 512 tokens. Batching those suffix prefills across streams is the next lever. It is not in this wave.

An earlier 3-round 4B run, taken during the heaviest contention of the session, was written to a scratch folder, overwritten by the next run and is not counted here.

Column groups: one C=8 GEMV per matmul against two C=4 GEMVs, N=8 batch only, interleaved, both exact in every round. Step median ms, C=4 vs C=8: 2B 80.929 vs 85.279, 4B 184.167 vs 227.946 (final runs). The first 2B run gave 75.951 vs 81.654. C=4 is the default.

### Gate 3: mixed adapters in one trunk pass

`v040_lora_mixed_4b_m1.json`, 4B PTQ1_0, 5 rounds, load 6.32 7.67 6.97 at start. Both adapters are r 32, 200 modules, 60948480 params, 121923584 B on the GPU. Each adapter's 1401-token prefix was warmed into its own slot. Stream 0 = Base (`null`), stream 1 = `bonsai2_4b_apply_10mod_r32`, stream 2 = `bonsai2_4b_dom_pi_10mod_r32`, one `generateMany` call, 64 tokens each.

| Stream | Solo SHA-256 (64 tokens) |
| --- | --- |
| 0 Base | `1e8d434325d9732ecc2c392021b6fadcb9918145bbff3f1d9cb830b3ea29f493` |
| 1 Apply | `4b75882a40f1a4b8f06e4b2bd197446432c434fb6fc5ff73174fb3353a56c8c3` |
| 2 DOM-PI | `2db09a52f4ba672a3545912690a7537f9a1585d5e75a0ccd5e80f830699ea030` |

`exactStreams` 3/3 and `exactAllRounds` true: the batch gave these three hashes in all 5 rounds. The same suffix under Base, Apply and DOM-PI gives `1e8d4343...`, `7329bc0b...`, `f4ddd157...` (`adaptersDiffer` true), so each column really ran its own adapter. Speedup against three sequential solo runs: rounds 1.319, 1.819, 1.003, 1.038, 1.528, median 1.319. Errors 0, WASM 0.

### Gate 4: end-to-end Apply demo

`v040_e2e_apply_4b_m1.json`, 4B PTQ1_0 with `bonsai2_4b_apply_10mod_r32` active, 5 rounds, arm order rotated each round. Load avg 5.5 6.89 6.78 at start, 7.44 6.21 6.22 at end, with `run_p3_dev_fast.py` at 160% CPU at the end. Model load is outside every arm.

* Old per field: 6 cold prompts (1401-token prefix plus field question), each prefilled from position 0 and decoded alone, one after another.
* Old one JSON: one cold prompt asking for the whole form as one JSON object (77 tokens).
* New: OPFS read, `importPrefix` into a reset engine, `generateFields` with 6 field streams batched.

| Arm | Median ms |
| --- | --- |
| Old per field | 94786.1 |
| Old one JSON | 20092.4 |
| New total | 6560.6 |
| of which OPFS read | 448.1 |
| of which importPrefix | 236.2 |
| of which generateFields | 5801 |

`speedupVsPerField` 14.448, `speedupVsOneJson` 3.063. Per-round import ms: 192.5, 123.6, 645.1, 398.8, 236.2. The median meets the 300 ms gate, two contended rounds do not. Field suffixes are 28, 27, 27, 24, 28 and 30 tokens. Result in every round: `{"full_name": "Priya Raman", "email": "priya.raman@example.com", "phone": "312-555-0147", "years_experience": 9, "requires_sponsorship": false, "current_title": "Lead Data Engineer"}`, `fieldsValid` true. Each field stream's ids equal the first ids of its solo run on the imported prefix: `fieldStreamExactCount` 6/6.

## Offline suite

`npm run typecheck && env -u AJV_PATH npm test && npm run check:facts && npm run build`: exit 0.

* typecheck: clean.
* npm test: all 25 suites pass. Among them: wave7a-deltanet 11/11, wave7b-qwen35-engine 15/15, mtp-native 18, portable-wgsl-tier 7, universal-gguf-small-models 16, ggml-gemm-bias-qwen35 14, q1-0-bonsai 12, bonsai2-ternary 14, live-lora-hotswap 14, device-floor 8, universal-quants 9, ptq1-repack 4, lora-fused 7, wave2a-hmagic 6, gguf-mtp-bonsai4b 6, opfs-prefix 9, generatemany-gguf 7, all with 0 failed.
* device-floor: 29992 WGSL builds over 3 tiers and 20 GGML types fit the WebGPU 1.0 floor, max storage buffers 8, max workgroup bytes 15616, and every generator engine.ts uses is in the sweep.
* generatemany-gguf buffer plan: 2B N=8 ctx 1536 needs 336.6 MiB of stream state, largest buffer 19.3 MiB. 4B N=8 needs 864.9 MiB, largest buffer 50.3 MiB. Every column range binds 256 B aligned.
* opfs-prefix: the 4B payload for 1401 tokens is 98598912 B, matching the live blob.
* check:facts: `ok (79/79 facts, 6/6 drift dots, recovery, receipts agree, no typed numbers)`.
* build: vite, 92 modules.
