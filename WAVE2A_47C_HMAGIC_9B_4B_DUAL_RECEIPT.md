# Wave 2A receipt: 47C hmagic word-fold kernels, 32x64 short tile, verify calibration, 4096 wide FWHT (9B in Chrome), 4B PTQ1_0 dual adapter at the WebGPU floor

Branch `feat/ggml-split-swiglu-prefill-speedup`, base `c7de37a`. Apple M1, Chrome 159, every number below is taken from the JSON receipts in `research/receipts/` (rounded to two decimals here; the JSON keeps full precision). `llama-server` was stopped for every Chrome run, and no `run_dev` process was alive at the start or end of any A/B run (recorded in each receipt's `hostStart` / `hostEnd`).

## What changed

1. The fused LoRA decode trigger is rolled back: `gemv()` runs the two-pass LoRA path again (base GEMV, then `loraAdd`), as `LANE_B_LORA_FUSED_RECEIPT.md` asked. The Lane B wins stay: `GGML_PREFILL_CHUNK = 256`, the staging `.destroy()`, the 10 module 4B GDN LoRA tests and `loraSelftest.ts`. `lora-fused.node.ts` now asserts the rollback.
2. A word-fold multi-column kernel runs Q2_0, PQ2_0 and PTQ1_0 (`ggmlQ2McWgsl` in `gguf/wgsl.ts`) at C = 1..16, store / add / swiglu, fast-sg32-f16 only. It decodes four 2-bit codes per u32 with one OR into f16 `1024 + code` and one f16 subtract, then one f32 FMA per weight and column. KL is fixed at 32 lanes per row for every C, so the lane partition and the per (row, column) FMA order are the same at every C: column 0 at C > 1 is bit identical to C = 1. Geometry: R = 4 rows at C <= 4 and 2 above for store / add; swiglu R = 2 up to C = 6, then 1. Register budget 16 R + R C <= 80 holds for every C.
3. A 32x64 GEMM tile serves prefill chunks of at most 32 tokens on the two f16 tiers (`ggmlGemmShort`). Same k loop updates as the 64x64 tile, so the outputs are bit identical (checked on the GPU).
4. Verify passes are priced by calibration (`calibrateVerify`). On a GGUF engine the first prompt lookup request measures verify passes at C = 2, 4, 8, 16 on the real layers. Each timed pass is paired with a burst of 6 pipelined plain steps run just before it, and cost[C] is the median pass / step ratio. This replaces the g32 table prior on GGUF engines. Draft > 0 turns into plain decoding when cost[2] > 1.5 steps. The verify column limit is 16 on a hybrid GGUF engine on the fast tier whose matmul weights are at least 95% ternary 2-bit, 8 everywhere else. Adaptive verify now also runs for dense GGUF models. `lastStats` is reset at the start of every request.
5. The FWHT goes to 4096 wide blocks (`gguf/hadamard.ts`). Blocks above 512 run as stage 'a' (512 point butterflies in 2 KiB of workgroup memory, unscaled f32 to an `xwht` scratch) and stage 'b' (the strided N/512 point rest in registers, then the scale and the inverse's signs). Workgroup memory stays at 2 KiB on all three tiers. `readHadamardMeta` accepts block_size up to 4096.
6. Version 1 Hadamard files load correctly now. Ternary-Bonsai-2-9B lists `token_embd.weight` only as an inverse weight (untied output), so it never got a `rot` entry and the embedding was gathered without the inverse transform. The first live 9B run printed garbage. The embedding now takes the hidden width's sign vector from the metadata, and the 9B output is coherent. Version 2 files (2B, 4B) are unaffected: their `token_embd` carries `rot` and takes the same offset as before.

## Kernel correctness

| Check | Result | Receipt |
|---|---|---|
| GGML + Hadamard GPU KAT, fast-sg32-f16 | 348/348, 0 validation errors | `wave2a_ggml_selftest_3tier_m1.json` |
| GGML + Hadamard GPU KAT, portable-wg-f16 | 339/339, 0 validation errors | same |
| GGML + Hadamard GPU KAT, portable-wg-f32 | 339/339, 0 validation errors | same |
| Word-fold family C = 16 vs 16 single column runs (Q2_0, PQ2_0, PTQ1_0 x store / add / swiglu) | 9/9 bit identical | same |
| 32x64 tile vs f64 and bitwise vs 64x64 (Q2_0, PQ2_0, Q4_K, Q1_0 x 3 modes, T = 20) | 24/24 per tier | same |
| WHT 1024 / 2048 / 4096, inverse and f32 in / out | max error 0 on all three tiers | same |
| WHT 1024 / 2048 / 4096 forward with f16 output | max rel error 0.00037 (f16 output rounding) | same |
| Kernel sweep, 2B and 4B shapes, C 1, 2, 3, 4, 6, 8, 12, 16 | 280/280 bit identical to C = 1, max rel vs shipped kernel 0.00012, 0 device or console errors | `wave2a_q2mc_kernel_sweep_m1.json` |
| `device-floor` | 8/8; every new kernel <= 8 storage buffers, <= 16,384 B workgroup memory, no subgroup op off the fast tier, no f16 on portable-wg-f32 | test log |

## llama.cpp parity, Ternary-Bonsai-2-2B Q2_0 (M2B), final code

12/12 prompts exact on fast-sg32-f16, portable-wg-f16 and portable-wg-f32. Dawn 0, validation 0, console 0, page 0, WASM 0. Load average at start 4.25 4.08 3.54. Receipt: `wave2a_parity_bonsai2_2b_q2_3tier_m1.json`.

In the A/B run, the same 12 prompts at draft 0, 1, 3, 7 and 15 (the C = 2 gate forced open, so every draft count really runs the multi-column verify, up to 16 columns) were exact against llama.cpp at every draft count, 12/12, and every SHA-256 equals plain greedy.

## In-page interleaved A/B, before `c7de37a` vs after

One page, both engines loaded side by side, side order flipped every round. Receipts: `wave2a_ab_bonsai2_2b_q2_m1_interleaved.json` (load average 3.19 3.21 4.01 at start) and `wave2a_ab_bonsai2_4b_ptq1_m1_interleaved.json` (2.84 2.3 2.66).

These two runs used the final code except the version 1 embedding fix (item 6), which does not touch either model's path.

### Plain decode (C = 1), 6 rounds x 128 tokens

| Model | before tok/s | after tok/s | paired ratio (median) | same tokens |
|---|---|---|---|---|
| M2B Q2_0 | 55.36 | 73.83 | 1.333 | yes |
| B4 PTQ1_0 | 27.77 | 37.62 | 1.355 | yes |

### Verify pass cost in plain steps (median pass / step ratio)

| Model | Side | step ms | C = 2 | C = 4 | C = 8 | C = 16 |
|---|---|---|---|---|---|---|
| M2B | before | 17.95 | 1.95 | 6.58 | 21.55 | not supported |
| M2B | after | 13.41 | 1.46 | 2.12 | 4.28 | 7.79 |
| B4 PTQ1 | before | 35.93 | 2.09 | 7.35 | 23.78 | not supported |
| B4 PTQ1 | after | 26.29 | 1.37 | 2.10 | 4.62 | 8.42 |

The engine's own calibration in the same runs: M2B cost[2] 1.46, cost[4] 2.09, cost[8] 4.23, cost[16] 7.70, not gated, 2431 ms. B4 PTQ1 cost[2] 1.37, cost[4] 2.06, cost[8] 4.64, cost[16] 8.43, not gated, 4826 ms. M2B's C = 2 cost sits close to the 1.5 gate. An earlier version of the calibration (all steps first, then all passes) gated it on in one of three runs under outside GPU load, which is why each pass is now paired with its own step burst.

### Prompt lookup, tok/s and speedup over the same engine's plain run (median of 3 interleaved reps)

M2B Q2_0:

| Prompt | Side | draft 0 | draft 1 | draft 3 | draft 7 |
|---|---|---|---|---|---|
| JSON extraction | before | 55.39 | 54.87 (0.99x) | 51.37 (0.93x) | 33.49 (0.61x) |
| JSON extraction | after | 73.05 | 72.12 (0.99x) | 70.60 (0.97x) | 71.36 (0.98x) |
| typo fix | before | 54.61 | 52.30 (0.96x) | 30.64 (0.56x) | 20.58 (0.38x) |
| typo fix | after | 72.71 | 87.48 (1.20x) | 96.37 (1.33x) | 97.51 (1.34x) |
| RAG quote answer | before | 54.01 | 46.83 (0.87x) | 30.16 (0.56x) | 21.26 (0.39x) |
| RAG quote answer | after | 71.61 | 73.45 (1.03x) | 78.79 (1.10x) | 81.46 (1.14x) |
| free prose | before | 54.71 | 52.92 (0.97x) | 49.29 (0.90x) | 49.39 (0.90x) |
| free prose | after | 71.71 | 70.92 (0.99x) | 70.12 (0.98x) | 70.53 (0.98x) |

B4 PTQ1_0:

| Prompt | Side | draft 0 | draft 1 | draft 3 | draft 7 |
|---|---|---|---|---|---|
| JSON extraction | before | 27.70 | 27.41 (0.99x) | 25.41 (0.92x) | 15.98 (0.58x) |
| JSON extraction | after | 37.81 | 38.63 (1.02x) | 37.98 (1.00x) | 37.95 (1.00x) |
| typo fix | before | 27.26 | 23.45 (0.86x) | 13.34 (0.49x) | 11.25 (0.41x) |
| typo fix | after | 36.77 | 42.37 (1.15x) | 42.11 (1.15x) | 41.29 (1.12x) |
| RAG quote answer | before | 27.19 | 25.62 (0.94x) | 16.82 (0.62x) | 10.65 (0.39x) |
| RAG quote answer | after | 36.44 | 47.02 (1.29x) | 52.25 (1.43x) | 51.81 (1.42x) |
| free prose | before | 27.29 | 27.08 (0.99x) | 24.96 (0.91x) | 24.94 (0.91x) |
| free prose | after | 36.74 | 36.45 (0.99x) | 36.19 (0.98x) | 36.37 (0.99x) |

Every lookup run on both engines, every rep, produced the same token SHA-256 as that engine's plain greedy run, and the before and after plain runs match each other.

## 9B in Chrome: Ternary-Bonsai-2-9B PTQ1_0 (1,997.5 MB, Hadamard block 4096)

Receipt `wave2a_bonsai2_9b_m1_receipt.json`, fast-sg32-f16, load average 3.61 3.47 3.16 at start.

| Device limits | load ms | GPU weights | peak live GPU | decode tok/s (median of 3 x 128) | device errors |
|---|---|---|---|---|---|
| adapter | 10422 | 2,545,666,048 B (2427.7 MiB) | 2,746,599,696 B | 21.48 | 0 |
| floor (128 MiB binding, 256 MiB buffer) | 10285 | 2,545,666,048 B (2427.7 MiB) | 2,746,600,848 B | 21.44 | 0 |

Standalone repack of all 274 weight tensors: 6510.8 ms (reads excluded, 4175.0 ms), 1,985,347,584 B in the file to 2,544,500,736 B in the GPU layout. Peak JS heap (performance.memory, per phase): 111.9 MiB during the adapter-limits load, 128.0 MiB during the floor load, 96.3 and 81.9 MiB during the runs. The 1354.5 MiB page peak is the standalone repack measurement, which holds whole tensors and is not part of a load. WASM 0, console 0, page 0. Both limit sets print the same answer to "Explain in three short paragraphs why the sky is blue": "The sky appears blue primarily due to a phenomenon called Rayleigh scattering. When sunlight passes through the Earth's atmosphere, it collides with gas molecules like nitrogen and oxygen. These molecules are much smaller than the wavelength of visible light, causing them to scatter shorter waveleng..."

## 4B PTQ1_0 (949.5 MB) dual adapter hot swap at the WebGPU floor

Receipt `wave2a_4b_ptq1_dual_adapter_floor_m1_receipt.json`. One `deviceLimits: 'floor'` engine on fast-sg32-f16, granted maxStorageBufferBindingSize 134,217,728, maxBufferSize 268,435,456, 8 storage buffers, 16,384 B workgroup memory. Load 5762 ms, GPU weights 1,201,129,472 B (1145.5 MiB), peak live GPU 1,646,562,768 B (1570.3 MiB) with both adapters resident. Load average 4.45 3.8 3.32 at start.

Adapters, served from disk over HTTP and parsed by the PEFT loader: Apply `bonsai2_4b_apply_10mod_r32` (load 1010 ms) and DOM-PI `bonsai2_4b_dom_pi_10mod_r32` (load 885 ms), each r 32, 200 modules, 121,923,584 B on the GPU.

| Step | setActiveLora ms | swap to first token ms | decode tok/s |
|---|---|---|---|
| base (null) | | | 37.38 |
| Apply | 0.30 | 68.2 | 31.05 |
| DOM-PI | 0 | 53.8 | 31.05 |
| restore null | 0 | 39.0 | 36.77 |

Restore is bit exact: the 48 token SHA-256 `ca3c0bc3f2954a1529462fa01035ed10f57f2cab328402d1b49b3833bc3db16a` and the raw logits SHA-256 `8dceaa582993d1066eef277fe66fa33a976defed25d41d770c5c8d801efe5a31` are the same before the swaps and after the restore, and so are the three sample outputs. Peak JS heap 579.4 MiB, reached while the second adapter loaded; 127.5 MiB during the base run. Dawn 0, WASM 0, console 0, page 0.

Sample outputs on the DOM task (first bench item): base `{"thought":"User wants to rent a moving truck, not a car. Need to navigate to the moving truck section.","action":"click","target":"e7",...`, Apply `{"thought":"User wants to rent a moving truck, not a car. Need to navigate to the moving truck section first.","action":"click","target":"e7","value":null,"requires_approval":false}`, DOM-PI `{"thought":"Click Rent a Moving Truck to advance the task.","action":"click","target":"e7","value":"","requires_approval":false}`. The adapters decode at 31.05 tok/s against 37.38 for the base: that is the two-pass LoRA path after the rollback.

## Gates

| Gate | Result |
|---|---|
| 12/12 llama.cpp greedy parity on M2B, all 3 tiers | pass |
| Plain C = 1 speedup, 2B (expected +20 to 36%) | pass, 1.333 paired |
| Plain C = 1 speedup, 4B (expected +15 to 25%) | pass, 1.355 paired |
| M2B C = 4 <= 2.3 steps | pass, 2.12 |
| M2B C = 8 <= 4.5 steps | pass, 4.28 |
| Token SHA-256 equal to plain greedy, 12 parity + 4 lookup prompts at draft 0, 1, 3, 7 | pass (12 parity prompts also at draft 15) |
| Draft 7 never slower than plain | missed by up to 2.3%: M2B JSON 0.98x and prose 0.98x, B4 prose 0.99x; all other rows 1.00x to 1.42x. The loss is the probing passes: M2B JSON drafts at break even (37 passes for 29 accepted tokens in two of the three draft 7 reps), prose tries 2 passes on the 2B and 1 on the 4B and accepts nothing. A 10% expected-gain margin fixed JSON but stopped typo fix and RAG from drafting at all after two early misses, so it was reverted |
| 4096 FWHT KAT <= 1e-5 against the CPU reference, all 3 tiers | pass, 0 on the f32 paths |
| 9B live in Chrome, coherent, 0 errors, 0 WASM | pass, also at the WebGPU floor |
| 4B PTQ1_0 floor dual adapter, bit exact restore, 0 errors, 0 WASM | pass |

## Tests

`npm run typecheck`, `npm test` (every suite passes), `device-floor` 8/8, `universal-quants` 9/9, `ptq1-repack` 4/4, `lora-fused` 7/7, `live-lora-hotswap` 14/14, and the new offline suite `wave2a-hmagic` 6/6 (in `AJV_FREE`). `bonsai2-ternary` and `universal-quants` had two assertions that pinned the old limits (block_size 1024 refused, generic kernel at C > 1 on the fast tier); both now check the new behavior.

## Scripts

`scripts/bench-q2-mc-chrome.mjs` (kernel sweep and bit exactness), `scripts/bench-wave2a-ab-chrome.mjs` (the in-page A/B), `scripts/verify-wave2a-big-chrome.mjs` (9B smoke and the floor dual adapter run).
