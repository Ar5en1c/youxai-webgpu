# v0.4.0 Wave 2 receipt: standalone MTP side-load (Q8_0 and Q4_0) on the PTQ1_0 trunk, and the batched generateMany fork

Branch `feat/v040-opfs-prefix-and-generatemany`, on top of `826f714`. Every number below is copied from a JSON file in `research/receipts/`, named next to each table. All Chrome runs used `scripts/bench-v040-wave2-chrome.mjs`.

Machine: Apple M1 16 GB, Chrome 159, metal-3, tier `fast-sg32-f16` unless a row says otherwise. llama-server was not running for any run (`llamaServer: []` at the start and end of every receipt). Another session's `run_p3_timing.py` job was on the M1 during the development smoke runs. It had finished before the committed runs, so `otherGpuJobs` is empty at the start of all of them. Load average at the start of each committed run was between 1.32 and 3.3. Every speed comparison is interleaved inside one page with the arm order rotated each round, and the tables give the median of the paired per-round ratios.

Files:

* `Ternary-Bonsai-2-4B-PTQ1_0.gguf`, 949,549,920 B, SHA-256 `56711263ec9a9ffeaa74a3a0e58dece8127cf9268404746c721113ca76994d60` (the trunk, no MTP layer)
* `Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf`, 1,274,642,176 B, SHA-256 `0acf517de1dc3d85c403a60df6b8b07a4878ac174f368d4390be98406a4d6c0d` (the source of the MTP layer, from `prism-ml/Ternary-Bonsai-2-4B-gguf`)
* `Ternary-Bonsai-2-4B-MTP-Q8_0.sideload.gguf`, 128,178,368 B, SHA-256 `752a20e3b3b787fdb2995688385d9db6184419bd509eab5f794b437e1becb06b` (made by `tools/extract_mtp.py --quant q8_0`, not in git)
* `Ternary-Bonsai-2-4B-MTP-Q4_0.sideload.gguf`, 67,885,248 B, SHA-256 `a05b9b9c28051d249d18ca7c7c166f3b25247b75b1a32d85edb8bb154f48cf74` (made by `tools/extract_mtp.py --quant q4_0`, not in git)
* `Ternary-Bonsai-2-2B-Q2_0.gguf`, 546,689,504 B, SHA-256 `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`
* `bonsai2_4b_apply_10mod_r32`, safetensors SHA-256 `664483d484ecbec22e2f212ad9c00512d40a9caac8e1a5eee8e8523037443e84`
* `bonsai2_4b_dom_pi_10mod_r32`, safetensors SHA-256 `9b3e9fbb260641b4d45850feceb455e0af949ee2453fb26c53b9a6d7729bc1f0`

## Verdicts

| Gate | Result |
| --- | --- |
| Side-load loads on the PTQ1_0 trunk, Q8_0 and Q4_0 | PASS. Both attach as drafter `'mtp'` (`mtpHead.source` `gguf`, hot head 65,536 rows, K = 1). |
| Every side-load run SHA-256 equal to the plain trunk | PASS. 12 of 12 prompts, 3 rounds, OFF, Q8_0 and Q4_0 arms, plus the Apply LoRA prompts, the FLOOR engines and both portable tiers. No request gated on the fast tier or at the floor. |
| Q4_0 vs Q8_0, 12 prompt suite | Q4_0 accepted 0.845 tokens per pass vs 0.854 for Q8_0. Paired speedup over OFF 1.318 vs 1.286. Q4_0 over Q8_0 paired 1.017. Q4_0 accepts less on 2 of 12 prompts and the same on the other 10. |
| Q4_0 at FLOOR=1 | PASS. Exact on 4 of 4 prompts, drafts on all of them, paired speedup 1.317 (Q8_0 1.279), same acceptance 0.855. |
| Download | Trunk plus Q8_0 1,077,728,288 B, trunk plus Q4_0 1,017,435,168 B. Q4_0 saves 60,293,120 B (47.0% of the side-load). |
| Batched fork exact, N = 2, 4, 8, 2B and 4B | PASS. 2/2, 4/4, 8/8 SHA-256 equal to solo `generateIds` in all 5 rounds, both arms. Ragged suffixes (29 down to 2 tokens) 8/8 on both models. |
| Mixed Base, Apply, DOM-PI | PASS. 3/3 and 6/6 in all 5 rounds. |
| FLOOR=1 batched fork | PASS. 4B N = 4 and 2B N = 8 exact with natural tiles, solo tiles and the Wave 1 fork. |
| 4B N = 8 at or above 1.85x | PASS at the low end of the 1.85x to 2.1x target. Median 1.871x (rounds 1.845 to 1.884, 2 of 5 rounds below 1.85). The Wave 1 fork in the same runs gave 1.744x. |
| End to end Apply `generateFields` | 2,252.4 ms median, from 2,526.9 ms with the Wave 1 fork in the same page (274.5 ms less, 1.122x). The Wave 1 receipt's 6,560.6 ms was taken under heavy load. Details in Part B. |
| 0 errors, 0 WASM | PASS. Dawn/device 0, console 0, page 0, WASM calls 0 in every committed receipt. |
| Offline suite | PASS. See the last section. |

## What changed

* `tools/extract_mtp.py` (new, needs numpy): reads a qwen35 GGUF with `nextn_predict_layers` 1 and writes a GGUF v3 with only the 15 tensors of `blk.{L}.*`, every `qwen35.*` key of the source, `general.architecture`, `general.name` and `youxai.mtp.*` keys (quant, source name, source SHA-256, source bytes, trunk layers, tool). `--quant q8_0` copies the tensors byte for byte. `--quant q4_0` dequantizes the Q8_0 matrices (exact in f32) and re-encodes them exactly as ggml's `quantize_row_q4_0_ref`. Norms stay F32. `--report` writes the per-tensor error, `--fixture` writes the Node test fixture.
* `src/decoder/gguf/load.ts`: the reader closures became `GgufTensorReader` / `tensorReader(src, file)`. New `loadGgufMtpSideLoad`, `checkMtpSideLoadFile` and `checkMtpSideLoadFits`. The file check requires arch `qwen35`, `nextn_predict_layers` 1, every tensor under `blk.{block_count}.` and all 15 MTP tensors. The fit check refuses a trunk that already holds an MTP layer, a trunk depth other than the side-load's `block_count`, and any difference in 11 hyperparameters (`MTP_SIDELOAD_MATCH_KEYS`).
* `src/decoder/engine.ts`: `EngineOptions.ggufMtpSource`. `loadGguf` opens and checks the side-load before any weight upload. `loadGgufWeights(trunk, side)` reads the MTP tensors from the side-load and never applies the trunk's Hadamard rotation to them. A trunk with its own MTP layer wins. `ggufMtp: false` skips the side-load. `ggufMtpSideInfo` reports what was attached.
* Batched fork in `generateMany`: per adapter, the streams' suffixes go into one prefill pass (`planForkPacks`, `encodeForkPack`). Every trunk matmul runs once over all suffix columns. The Gated DeltaNet recurrence, the conv ring and the attention prologue and prefill run per stream, reading the live prefix state and writing straight into that stream's slot through binding offsets. The live state is only read, so no restore copies are needed. The last layer runs on each stream's last column only, then the head. Column ranges are padded to 256 B binding alignment: 1 column on the 4B, 2 on the 2B, whose DeltaNet projection row is 32,896 B. A suffix of 1 token, or one longer than the prefill chunk, takes the Wave 1 per-stream path.
* `GenerateManyOptions.batchFork` (default true) and `forkTile` (`'natural'` default, `'solo'` forces each stream's solo GEMM and LoRA tile). The GEMM and LoRA tile height does not change the per-element accumulation order. Natural tiles were exact in every live run here, and so were solo tiles. `GenerateManyMetrics` gains `forkPacks`, `forkPackedStreams` and `forkSoloStreams`.
* No new WGSL. The batched fork dispatches the same kernels as the solo prefill.
* `scripts/bench-v040-wave2-chrome.mjs` (new): the phases below, plus `mtpportable`. It finds llama-server by exact process name (`pgrep -x`), because a `pgrep -f` match on command lines once caught a shell whose text only mentioned it. That happened at the end of the first full side-load run. No llama-server was running, but the side-load phase was run again with the fixed check, and its JSON is the one committed. Acceptance was identical in both runs.

## Part A: MTP side-load

### Extraction

`v040_wave2_extract_mtp_q8_0.json` and `v040_wave2_extract_mtp_q4_0.json`. The Q8_0 side-load holds 128,176,128 B of tensor data, the same bytes as `blk.32.*` in the source file. A second Q4_0 run wrote the same SHA-256.

| Q4_0 tensor | rel RMSE vs Q8_0 | max abs error |
| --- | --- | --- |
| attn_k | 0.0884 | 0.0136 |
| attn_q | 0.0868 | 0.0221 |
| attn_output | 0.0965 | 0.0501 |

The other five matrices (attn_v, ffn_gate, ffn_up, ffn_down, eh_proj) are in the JSON. All eight matrices fall between 0.086 and 0.098 rel RMSE.

### Live A/B on the 12 prompt suite

`v040_wave2_mtp_sideload_4b_m1.json`, 3 rounds, 128 tokens. One page holds the plain trunk reference, then two engines: trunk + Q8_0 and trunk + Q4_0. Each round runs OFF, Q8_0 and Q4_0 on the same prompt, order rotated. OFF on the Q4_0 engine is also checked against the plain trunk.

| Arm | Mean tok/s | Paired speedup median | Geo mean | Accepted per pass | Tokens per pass |
| --- | --- | --- | --- | --- | --- |
| OFF | 37.61 | | | | |
| Q8_0 side-load | 48.53 | 1.286 | 1.288 | 0.854 | 1.862 |
| Q4_0 side-load | 49.31 | 1.318 | 1.304 | 0.845 | 1.852 |

Q4_0 over Q8_0, median of paired ratios: 1.017. Per prompt the Q4_0/Q8_0 ratio ran from 0.990 to 1.037.

Acceptance is identical on 10 of 12 prompts. The two that differ:

| Prompt | Q8_0 | Q4_0 |
| --- | --- | --- |
| apply-cover | 0.764 | 0.730 |
| prose-story | 0.640 | 0.577 |

Q4_0 reads 60.3 MB less weight per draft step (GPU weight bytes 75,419,648 vs 135,712,768), which is the likely reason it is not slower despite the lower acceptance on those two prompts. With K = 1 a draft step is a small part of a verify round, so both side-loads land close together. The Wave 2B bundled file gave 0.854 accepted per pass and 1.345 paired on this suite under MPS load (`WAVE2B_4B_MTP_RECEIPT.md`). The Q8_0 side-load reproduces that acceptance.

Load and memory (JS heap, sampled every 2 ms during `loadGguf`):

| Engine | Load ms | Peak heap above base MB | Weight bytes on GPU for MTP |
| --- | --- | --- | --- |
| Plain trunk | 5,812.3 | 135.36 | 0 |
| Trunk + Q8_0 | 5,989.5 | 109.05 | 135,712,768 |
| Trunk + Q4_0 | 5,786.7 | 110.20 | 75,419,648 |

The heap samples are noisy at this size; the side-load streams through the same 16 MiB scratch as the trunk.

### Apply LoRA mounted

Same JSON, `lora`. `bonsai2_4b_apply_10mod_r32` active on both engines, prompts apply-form and apply-cover. Both outputs differ from the base model's. All runs exact against the adapter's own plain run.

| Arm | Mean tok/s | Paired speedup median | Accepted per pass |
| --- | --- | --- | --- |
| OFF | 31.56 | | |
| Q8_0 | 40.16 | 1.272 | 0.837 |
| Q4_0 | 41.73 | 1.292 | 0.850 |

Here Q4_0 accepted more on apply-cover (0.778 vs 0.753), the reverse of the base model.

### FLOOR=1

Same JSON, `floor`. `deviceLimits: 'floor'` (max binding 134,217,728), verifyCols 16, 4 prompts, 3 rounds OFF/ON, every stream against the fast tier plain reference.

| Side-load | Exact | Drafted | Paired speedup median | Accepted per pass | Peak heap above base MB |
| --- | --- | --- | --- | --- | --- |
| Q8_0 | 4/4 | yes | 1.279 | 0.855 | 131.22 |
| Q4_0 | 4/4 | yes | 1.317 | 0.855 | 124.40 |

### Portable tiers

`v040_wave2_mtp_sideload_portable_4b_m1.json`, 2 prompts, 128 tokens. Both side-loads load on `portable-wg-f16` and `portable-wg-f32`. There, drafter `'mtp'` decodes plain, as the Wave 2B gate intends (verifyCols 8 has no word-fold verify kernel). OFF and drafter runs are SHA-256 equal to the fast tier plain trunk in all 8 tier and quant pairs. Plain decode there ran at 18.5 to 19.8 tok/s.

## Part B: batched fork in generateMany

Prompt: the fictional resume and job description of Wave 1, shared prefix 1401 tokens, 12 question suffixes of 18 to 29 tokens. 64 tokens per stream, 5 rounds. Each round runs N sequential solo `generateIds` calls, `generateMany` with the Wave 1 fork (`batchFork: false`) and `generateMany` with the batched fork, order rotated.

### 2B (`v040_wave2_fork_2b_m1.json`)

| N | Sequential tok/s | Wave 1 fork speedup | Batched fork speedup | Fork ms, Wave 1 | Fork ms, batched | Exact |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 65.22 | 1.546 | 1.571 | 228.6 | 204.2 | 2/2 all rounds |
| 4 | 65.80 | 1.846 | 1.932 | 441.9 | 371.5 | 4/4 all rounds |
| 8 | 66.17 | 1.912 | 2.020 | 865.4 | 592.6 | 8/8 all rounds |

### 4B PTQ1_0 (`v040_wave2_fork_4b_m1.json`)

| N | Sequential tok/s | Wave 1 fork speedup | Batched fork speedup | Fork ms, Wave 1 | Fork ms, batched | Exact |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 32.28 | 1.493 | 1.503 | 528.9 | 475.9 | 2/2 all rounds |
| 4 | 31.99 | 1.727 | 1.797 | 1044.9 | 892.0 | 4/4 all rounds |
| 8 | 32.18 | 1.744 | 1.871 | 2093.9 | 1395.1 | 8/8 all rounds |

Per round 4B N = 8 batched: 1.871, 1.884, 1.845, 1.872, 1.848. Wave 1 fork in the same rounds: 1.775, 1.744, 1.672, 1.755, 1.710. The median per-round fork ratio at N = 8 is 1.505 on the 4B and 1.469 on the 2B. Each N used one fork pass for all streams (`forkPacks` 1, `forkSoloStreams` 0).

The 1.85x to 2.1x target is met only at its low end on the 4B. After the batched fork, the 4B N = 8 run spends 1395.1 ms forking and the rest of its 8447.3 ms decoding. The per-stream parts of the fork stay per stream: each stream copies its 1401 prefix rows of K and V, and its attention reads them. More fork work would move the total little.

Ragged suffixes (29, 15, 17, 11, 11, 8, 6, 2 tokens) in one 8 stream call: 8/8 exact on both models, one fork pass.

### Mixed adapters (`v040_wave2_fork_mixed_lora_4b_m1.json`)

| Set | Streams | Fork passes | Fork ms, Wave 1 | Fork ms, batched | Exact |
| --- | --- | --- | --- | --- | --- |
| three | Base, Apply, DOM-PI | 3 | 814.1 | 805.1 | 3/3 all 5 rounds |
| six | two of each | 3 | 1621.1 | 1423.0 | 6/6 all 5 rounds |

One pass per adapter, so the three-stream set has nothing to batch and its fork time does not change.

### FLOOR=1 (`v040_wave2_fork_floor_m1.json`)

One run per mode, every stream against its solo run on the floor engine.

| Model | N | Natural tiles fork ms | Solo tiles fork ms | Wave 1 fork ms | Exact |
| --- | --- | --- | --- | --- | --- |
| 4B PTQ1_0 | 4 | 938.5 | 812.8 | 1077.0 | 4/4 in all three modes |
| 2B Q2_0 | 8 | 659.9 | 670.0 | 891.5 | 8/8 in all three modes |

### End to end Apply `generateFields` (`v040_wave2_e2e_apply_4b_m1.json`)

4B PTQ1_0 with `bonsai2_4b_apply_10mod_r32` active, 5 rounds. Each arm: OPFS read, `importPrefix`, `generateFields` with 6 field streams (suffixes 28, 27, 27, 24, 28, 30 tokens).

| Median ms | Wave 1 fork | Batched fork |
| --- | --- | --- |
| Total | 2,526.9 | 2,252.4 |
| OPFS read | 64.5 | 64.8 |
| importPrefix | 104.9 | 103.6 |
| generateFields | 2,356.7 | 2,087.1 |
| of which fork | 1,660.9 | 1,384.5 |
| of which decode | 683.0 | 692.4 |

Per round totals, Wave 1 fork then batched: 2510.6/2257.5, 2526.9/2239.1, 2523.4/2232.0, 2560.9/2252.4, 2537.1/2260.1. Same JSON object in every round, valid, and 6/6 field streams equal their solo runs.

About the 6,560.6 ms baseline: the Wave 1 receipt measured it with load average 5.5 to 7.4 and an MPS job at 160% CPU, and its `generateFields` alone took 5,801 ms. Today's Wave 1 arm runs the same code in a quiet window and takes 2,526.9 ms. Against the Wave 1 receipt the new total is 4,308.2 ms lower, but only 274.5 ms of that comes from the batched fork. The rest is the quieter machine.

## Offline suite

`npm run typecheck && env -u AJV_PATH npm test && npm run check:facts && npm run build`: exit 0.

* typecheck: clean.
* npm test: 26 suites, all with 0 failed. `wave14a-compact-tokenizer` skips its 1 check because the local `weights/qwen3.5-2b-g32-d8-v64k-w8e/tokenizer.compact.json` is not on this machine (unrelated to this change).
* New `v040-wave2` suite, 18 checks:
  * The Q4_0 encoder written in TypeScript reproduces the 54 block fixture from `tools/extract_mtp.py --fixture` byte for byte, including the all zero block (d = -0) and both tie orders.
  * Engine Q4_0 dequant equals (q - 8) * d exactly. Every weight not clamped at nibble 15 is within d / 2 of its Q8_0 value, plus the f16 rounding of d.
  * Side-load file and fit checks accept a good file and refuse a foreign tensor, nextn 2, a trunk with its own MTP layer, a wrong depth and a hyperparameter mismatch.
  * The side-load loader on a mock device: Q8_0 MTP buffers byte equal to the bundled layer, trunk buffers identical to a plain load, Q4_0 matrices equal to the re-encoded bundled bytes in GPU layout.
  * `planForkPacks` and `forkColumnAlign` cover ragged lengths, the cap, solo fallbacks and tile classes, and give 2 on the 2B and 1 on the 4B.
  * `encodeForkPack` replayed on a recording mock for the 2B and 4B shapes at N = 8 with a 1401 token prefix. Every binding is 256 B aligned, inside its buffer and within the 128 MiB floor binding. Each stream writes only its own slot. The live prefix state is only read.
  * The committed receipts' gates, including no llama-server at the start or end of any Chrome run.
* `lora-fused`: its structural count now expects 4 `stageIds` sites and 8 submit plus release pairs (the batched fork pass adds one of each).
* check:facts: 79/79 facts.
* build: ok.
