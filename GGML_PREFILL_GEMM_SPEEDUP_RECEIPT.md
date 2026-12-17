# GGUF prefill GEMM: the "free 20%" was a cache artifact, one real f32 tier win

Branch `feat/ggml-split-swiglu-prefill-speedup` (from `1ea8bc0`). Apple M1, Chrome 159, adapter apple metal-3, subgroup size 32. Raw numbers: `research/receipts/ggml_prefill_gemm_speedup_m1_receipt.json`. No pushes, no Colab, no Megatron.

## Verdict

1. The 4.50 s to 3.73 s cold TTFT gap seen with the r8 LoRA in `9470153` is not a kernel effect. The LoRA isolation test saves a 400 token prefix of the same 1630 token prompt under `r8`, so the later r8 "cold" runs were partial cache hits. Re-run with `lastReusedTokens` recorded: null reused 0, r8 reused 400, r32 reused 0.
2. Splitting the fused SwiGLU GEMM into two store GEMMs plus a silu-mul is not faster. It is 2.2% to 3.0% slower on both f16 tiers and 15.8% slower on the f32 tier at the real 64 token chunk, and 0.8% to 0.9% slower end to end on the 2B model. The register spill premise does not hold on M1.
3. One real win: on the f32 tier the store and add GEMMs now use a 64 x 32 tile (13,824 B workgroup memory) instead of 32 x 32. Micro benchmark 15.6% to 17.2% faster, end to end cold TTFT 7.6% faster on the 2B and 7.9% faster on the 4B, same tokens.
4. The fast and portable-wg-f16 tiers are unchanged (64 x 64 is already the best tile of those tried). The 8.0 s KILL line and the 3.5 s target are not reached by this work: 4B cold stays at 11.06 s, 2B at 4.51 s.

## Same session before and after (1630 token cold TTFT, median of 3, ms)

| Model | Tier | Before | After | Change | Decode tok/s before / after |
| --- | --- | --- | --- | --- | --- |
| Bonsai-2-2B Q2_0 | fast-sg32-f16 | 4497.4 | 4513.4 | +0.4% (noise) | 56.75 / 56.71 |
| Bonsai-2-2B Q2_0 | portable-wg-f16 | 4444.8 | 4471.7 | +0.6% (noise) | 38.66 / 38.77 |
| Bonsai-2-2B Q2_0 | portable-wg-f32 | 6508 | 6012.4 | -7.6% | 37.53 / 37.62 |
| Bonsai-2-4B Q2_0 | fast-sg32-f16 | 11048.6 | 11060 | +0.1% (noise) | 28.21 / 28.23 |
| Bonsai-2-4B Q2_0 | portable-wg-f16 | 11080.2 | 11075.8 | 0.0% | 20.15 / 20.19 |
| Bonsai-2-4B Q2_0 | portable-wg-f32 | 16752.3 | 15435.7 | -7.9% | 19.51 / 19.47 |

Cached prefix TTFT (fast tier): 2B 732 before, 730.3 after; 4B 1759.2 before, 1758.1 after.

Correctness, all six runs: GPU KAT 173 of 173, llama-server parity 12 of 12, 0 Dawn errors, 0 validation errors, 0 console errors, 0 page errors, 0 WASM calls. "Before" is the same tree with `src/` stashed, run right before "after" with the same script (`PERF_ALL=1 node scripts/bench-bonsai2-gate05-chrome.mjs`).

## Micro benchmark, T = 64 (the prefill chunk), Bonsai-2-4B shapes, ms per dispatch

| Tier | Kernel | qkv store 8192x2560 | gate+up 9216x2560 | down add 2560x9216 |
| --- | --- | --- | --- | --- |
| fast-sg32-f16 | 64x64 (shipped) | 2.218 | 4.912 fused, 5.06 split | 2.636 |
| fast-sg32-f16 | 64x32 | 2.282 | 4.82 | 2.66 |
| fast-sg32-f16 | 32x64 | 2.421 | 5.816 | 2.844 |
| fast-sg32-f16 | 32x32 | 2.461 | 5.148 | 2.844 |
| fast-sg32-f16 | 64x16 | 2.704 | 5.416 | 3.132 |
| fast-sg32-f16 | 48x48 | 3.6 | 8.152 | 4.324 |
| portable-wg-f32 | 32x32 (old) | 3.864 | 7.564 fused, 8.76 split | 4.388 |
| portable-wg-f32 | 64x32 (new for store, add) | 3.2 | not valid (18,432 B) | 3.704 |
| portable-wg-f32 | 32x64 | 3.5 | not valid | 4.04 |
| portable-wg-f32 | 64x16 | 4.064 | 7.344 | 4.616 |

portable-wg-f16 matches fast-sg32-f16 within 1% (same shader text). The f16 tiers were not changed because no variant beat 64x64 by more than the 3% run to run spread. A `vec4<f16>` or Q2_0 decode change to the inner loop was not tried.

## What changed

- `src/decoder/gguf/gemm.ts`: `ggmlGemmTile(xf16, mode)` and `ggmlGemmGrid(..., mode, tile?)`; f32 store and add use 64 x 32; a benchmark only `tile` override on `GgmlGemmOpts`.
- `src/decoder/engine.ts`, `src/decoder/gguf/selftest.ts`: pass the mode to the grid.
- `scripts/bench-q2-gemm-chrome.mjs`: split SwiGLU kernel and `TILES=` sweep. `scripts/bench-bonsai2-gate05-chrome.mjs`: `PERF_ALL=1`. `scripts/bench-lora-bonsai2-chrome.mjs`: records reused tokens per cold run.

The earlier LoRA receipt row "r8 cold 3.73 s, faster than no adapter" should be read with this correction: r8 had 400 reused tokens.

## Not done

- Qwen3-0.6B Q4_K_M 141 token check: skipped (optional). Its tiles are unchanged.
- The split SwiGLU engine switch used for the A/B was removed again after the result; the micro benchmark keeps the comparison reproducible.
- Both GGUFs were downloaded to `/tmp` and deleted; `ls /tmp/*.gguf` is empty. SHA-256 of the 2B file matched the earlier receipt.
