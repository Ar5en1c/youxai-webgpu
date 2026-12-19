# Changelog

## [0.4.0] - 2026-12-18

Every number comes from a committed receipt (`V040_OPFS_PREFIX_AND_GENERATEMANY_RECEIPT.md`, `V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md`). Apple M1, Chrome 159, `llama-server` stopped. Every speed comparison ran interleaved in one page, and the ratios are medians of paired rounds.

Added
- Persistent prefix state. `exportPrefix` writes a prefilled prompt prefix (attention K and V rows, DeltaNet state and conv ring) into a versioned `YXPF` blob. `savePrefixToOpfs`, `loadPrefixFromOpfs`, `deletePrefixFromOpfs` and `listPrefixesInOpfs` keep it in the browser's private file system, and `importPrefix` puts it back into a fresh engine. On the 4B `PTQ1_0` a 1,401 token prefix imports in 117.5 ms against 10,844.1 ms for a cold prefill (92.29x faster). The blob is 98.605 MB. The first 64 tokens of 12 of 12 prompts are SHA-256 identical to a cold prefill, and all 9 guard cases (tampered payload, tampered token id, truncated blob, wrong adapter in both directions, wrong tier, wrong model) are refused with the right error code.
- `warm`, `modelFingerprint()`, `kernelBuildHash()` and `tierName` on the engine, and the `EngineOptions.modelFingerprint` override.
- `generateMany(prefix, streams, opts)` forks N streams from one prefix and decodes them in one batched pass per step. Each stream can name its own LoRA adapter (`loraId`), so one trunk pass can serve `Base + Apply + DOM-PI` with a per-column adapter delta. That mixed batch matched its three solo runs 3 of 3 in all 5 rounds, and the three adapters gave three different outputs.
- A batched fork: the suffixes of all streams of one adapter go through a single prefill pass (`batchFork`, default true, and `forkTile`). At N = 8 it ran 2.020x faster than sequential solo runs on the 2B and 1.871x on the 4B (the Wave 1 fork gave 1.912x and 1.744x in the same runs). Every stream was SHA-256 equal to its solo run in all rounds, at N = 2, 4 and 8, including ragged suffixes of 29 down to 2 tokens. No new WGSL.
- `generateFields` and `planFields` turn one prefix into one short stream per JSON field, with typed parsing and validation. With the Apply adapter, OPFS read, import and six fields took 2,252.4 ms end to end on the 4B (median), with valid JSON and 6 of 6 field streams equal to their solo runs.
- Standalone MTP side-load. `ggufMtpSource` attaches a separate GGUF that holds only the MTP layer to a trunk that has none, so the 949.5 MB `Ternary-Bonsai-2-4B-PTQ1_0.gguf` can draft with `drafter: 'mtp'`. `tools/extract_mtp.py` builds the side-load from the MTP GGUF, as `Q8_0` (128.2 MB) or `Q4_0` (67.9 MB). With `Q4_0` the whole download is 1.017 GB. Over the 12 prompt suite it ran 49.31 tok/s against 37.61 with drafting off, a median paired speedup of 1.318, and every output was SHA-256 equal to the plain trunk. At `deviceLimits: 'floor'` it was exact on 4 of 4 prompts (1.317 paired).
- The `opfs-prefix`, `generatemany-gguf` and `v040-wave2` offline suites in `npm test`, and the `scripts/bench-v040-chrome.mjs` and `scripts/bench-v040-wave2-chrome.mjs` Chrome benches.

Changed
- `loadGguf` opens and checks a side-load before it uploads any weight. A trunk with its own MTP layer wins over a side-load, and `ggufMtp: false` skips it.
- `GenerateManyMetrics` gains `forkPacks`, `forkPackedStreams` and `forkSoloStreams`.

Known limits
- The 4B at N = 8 reached 1.871x, the low end of the 1.85x to 2.1x target (rounds 1.845 to 1.884, 2 of 5 below 1.85). A stream's prefix K and V copy and its attention read stay per stream, so more fork work would move the total little.
- A batched fork has nothing to batch when each adapter has one stream. The `Base + Apply + DOM-PI` set gave 814.1 ms with the Wave 1 fork and 805.1 ms with the new one.
- `Q4_0` accepted 0.845 tokens per pass against 0.854 for `Q8_0` and was lower on 2 of 12 prompts (`apply-cover`, `prose-story`). It still ran faster, at 1.017x `Q8_0` paired, because it reads 60.3 MB less per draft step.
- MTP drafts on the fast tier and at the floor. On the portable tiers `drafter: 'mtp'` decodes plain, with output equal to the fast tier.
- Only M1 Chrome numbers exist. Nothing ran on RTX, Intel or AMD hardware. Another session's job was on the M1 during some development runs, and the committed runs started with no other GPU job.

## [0.3.0] - 2026-12-18

Every number comes from a committed receipt (`LANE_A_DEVICE_FLOOR_STREAMING_RECEIPT.md`, `LANE_B_LORA_FUSED_RECEIPT.md`, `LANE_C_PTQ1_KQUANTS_RECEIPT.md`, `WAVE2A_47C_HMAGIC_9B_4B_DUAL_RECEIPT.md`, `LIVE_LORA_HOTSWAP_AND_BONSAI2_2B_RECEIPT.md`, `WAVE2B_4B_MTP_RECEIPT.md`). Apple M1, Chrome 159.

Added
- Native MTP drafting from a GGUF that stores Qwen3.5's next token layer after its trunk (`qwen35.nextn_predict_layers`), first on `Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf`. `drafter: 'mtp'` works on it with no `attachMtp`. On an M1 with an MPS job running, the 12 prompt interleaved A/B gave a median paired speedup of 1.345 (geometric mean 1.401) with every output exact. It was 1.183 at the WebGPU floor and 1.396 with the `apply_10mod_r32` adapter mounted. The trunk is untouched: with drafting off, 12 of 12 prompts give the same tokens as the `PQ2_0` and `PTQ1_0` files.
- `ggufMtp` (default true), `ggufMtpHot` (draft head rows, default 65,536) and `ggufMtpMinAcc` (acceptance gate, default 0.4) engine options, plus `mtpDefaultDraft`, `lastMtpGated` and `mtpHead.source`.
- A one column MTP sync pass (`mtpPickColWgsl`, and `mtpPosWgsl` with `pickOnly`). Both kernels stay inside the WebGPU floor limits in the `device-floor` test.
- The `gguf-mtp-bonsai4b` offline suite and `scripts/bench-wave2b-mtp-chrome.mjs`.
- Word-fold multi-column kernels for `Q2_0`, `PQ2_0` and `PTQ1_0` (Lane 47C, `hmagic`), 1 to 16 columns, fast tier. Plain decode on Ternary-Bonsai-2-2B went from 55.36 to 73.83 tok/s (+33.3%, paired ratio 1.333) and on the 4B `PTQ1_0` from 27.77 to 37.62 tok/s (+35.5%). A C = 8 verify pass costs 4.28 plain steps instead of 21.55 on the 2B and 4.62 instead of 23.78 on the 4B, about 5x cheaper. Column 0 at C > 1 is bit identical to C = 1. 12 of 12 prompts match llama.cpp on all three tiers.
- Verify cost calibration on GGUF engines: the first prompt lookup request times verify passes at C = 2, 4, 8 and 16 on the real layers. A 32x64 GEMM tile serves prefill chunks of up to 32 tokens, and `lastStats` resets at the start of every request.
- `PTQ1_0` support through a lossless load-time repack into the `PQ2_0` GPU block. Ternary-Bonsai-2-4B `PTQ1_0` is 949.5 MB and the 2B is 429.2 MB. 201 of 201 tensors of the 4B file are SHA-256 identical to its `PQ2_0` twin on the GPU, with equal tokens and equal logits on all three tiers.
- `TQ1_0`, `TQ2_0`, `Q2_K`, `Q4_1`, `Q5_1`, `IQ4_NL` and `Q3_K` weights. All seven CPU dequantizers match `gguf-py` bit for bit on 10,000 random blocks each (0 mismatches), and the GPU known answer test passes on all three tiers. `Q3_K` is experimental: Qwen3-1.7B Q3_K_M matched llama.cpp on 12 of 12 prompts on one tier and 11 of 12 on the other two, a near tie flip at token 25 of one prompt.
- 4096 wide Walsh-Hadamard transform. It runs `Ternary-Bonsai-2-9B-PTQ1_0` (1,997.5 MB) in Chrome at 21.48 tok/s, and 21.44 tok/s at the WebGPU 1.0 floor, with a 111.9 MiB peak JS heap during load, 0 WASM calls and 0 device errors. Hadamard version 1 files now load correctly, because the embedding takes its sign vector from the metadata. The 9B has no llama.cpp reference run, because no Homebrew llama.cpp build with `PTQ1_0` support was available. Its check is a coherent answer, the byte identical `PTQ1_0` repack on the 4B, and the kernel tests.
- `deviceLimits: 'floor'` runs on the WebGPU 1.0 default limits (128 MiB storage binding, 256 MiB buffer, 8 storage buffers, 16,384 B workgroup memory). `token_embd.weight` and the output head split into whole row slices (`rowSplit`), up to 3 slices on Llama-3.2-3B. All five tested models load and decode with 0 Dawn errors; the old code logged 571 on the 2B `Q2_0` fast tier. Across 15,241 WGSL builds the `device-floor` test measures at most 8 storage buffers and 15,616 B of workgroup memory, with no subgroup op off the fast tier.
- Weights stream through a 16 MiB scratch (`ByteSource.readInto`, a BYOB stream reader on HTTP Range reads). Peak JS heap during `loadGguf` fell from 1,063.3 MB to 154.5 MB on the 2B `Q2_0` and from 864.4 MB to 137.2 MB on the 4B `PTQ1_0`.
- Live dual adapter proof at the floor on the 949.5 MB 4B `PTQ1_0`: base, Apply and DOM-PI swap in at most 0.30 ms per `setActiveLora` call, the base restore is bit exact (same token and raw logits SHA-256), and there are 0 errors.
- Six new offline suites in `npm test`: `device-floor`, `universal-quants`, `ptq1-repack`, `lora-fused`, `live-lora-hotswap` and `wave2a-hmagic`. None of them needs Ajv or external weights.
- Unmerged LoRA hot-swap on the decoder engine: `loadLoraAdapter`, `setActiveLora`, `unloadLoraAdapter`, `getActiveLora`, `listLoraAdapters`. Reads PEFT adapters (F32, F16, BF16), targets q, k, v, o, gate, up and down projections plus `in_proj_qkv`, `in_proj_z` and `out_proj` on DeltaNet layers. With no adapter active no extra kernel runs. Prefix snapshots are scoped to the adapter that made them.
- Live Chrome run on `Ternary-Bonsai-2-2B-Q2_0.gguf` with the adapters swapped in under 1 ms. Receipt: `LIVE_LORA_HOTSWAP_AND_BONSAI2_2B_RECEIPT.md`.
- LoRA kernels reworked: token and rank tiled A pass, transposed and token tiled B pass, and one dispatch pair per matmul input instead of per module. Fast tier decode overhead on Ternary-Bonsai-2-2B went from 17.6% to 13.8% (r8) and from 27.8% to 17.4% (r32); a cold 1,630 token r32 prefill went from 8.85 s to 5.08 s (plain 4.50 s).
- LoRA on DeltaNet layers of models with fewer key than value heads (Qwen3.5-4B, 16 and 32): the adapter's value head blocks are re-ordered from the PEFT grouped order to the engine's tiled order at load. On a live Ternary-Bonsai-2-4B run, a 10 module r32 adapter matched the first 32 characters of the PyTorch generations on 22 of 22 prompts.

Changed
- `attachMtp()` refuses a GGUF engine. A GGUF drafts with the MTP layer of its own file.
- GGUF prefill runs in 256 token chunks (`GGML_PREFILL_CHUNK`, was 64). Cold TTFT for a 1,630 token prompt fell by 32.5% on the 4B (paired median ratio 0.6753) and 15.8% on the 2B (0.8423), with 12 of 12 llama.cpp parity at both chunk sizes. The portable tiers still submit at most 64 tokens at a time.
- The per chunk token id staging buffers are destroyed right after each submit instead of waiting for garbage collection.
- Adaptive verify now also runs for dense GGUF models. The verify column limit is 16 on a hybrid GGUF engine on the fast tier whose matmul weights are at least 95% ternary 2 bit, and 8 everywhere else.

Known limits
- Draft 7 prompt lookup was up to 2.3% slower than plain decode on three of the eight 2B and 4B rows (2B JSON 0.98x, 2B prose 0.98x, 4B prose 0.99x). The other five rows run 1.00x to 1.42x. Probing passes cause the loss.
- At the floor, greedy tokens are identical on all five models, but raw logits differ on three of them (Ternary-Bonsai-2-2B `Q2_0`, Qwen3-1.7B and Llama-3.2-3B). 16,384 B of workgroup memory makes the attention kernel pick a smaller key block, which rounds differently. With the adapter's workgroup size put back, every hash matches. The streaming JS heap target of 80 MB was missed. The rest is header parsing and the tokenizer build.
- A fused LoRA epilogue was built and was bit exact, but it didn't beat the two pass path on M1 (r8 overhead 14.43% against 13.51%), so decode with an adapter still runs the two pass path. An active adapter costs decode speed: 31.05 tok/s against 37.38 for the base on the 4B `PTQ1_0`.
- gate and up adapters need a GGUF trunk. Only M1 Chrome numbers exist for this release, plus the v0.2.0 RTX 5070 runs. Nothing was tested on Intel or AMD hardware.
- GGUF MTP drafts only on the fast tier with a ternary 2-bit trunk, at full limits or at the floor. On the portable tiers and on other GGUF weight types `drafter: 'mtp'` decodes plain.
- K above 1 accepts more drafts per pass (2.397 at K = 4) but didn't beat K = 1 on average, because the `Q8_0` MTP layer runs on the generic GEMV with no multi-column kernel.
- Every Wave 2B number comes from one M1 with an MPS job running. Single paired ratios ranged from 1.100 to 2.172. Nothing ran on RTX, Intel or AMD hardware.

## 0.2.0

Added
- Direct GGUF v3 loader (`loadGguf`, `Qwen3Engine.loadGguf`) with no WASM. Weight types Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F16, F32, plus Q1_0 and Q2_0. Architectures: Qwen3, Llama 3.x, SmolLM2, Qwen2 with attention bias, Qwen3.5 hybrid DeltaNet. Receipt: `UNIVERSAL_GGUF_ENGINE_RECEIPT.md`, `SMALL_MODEL_BENCHMARK_MATRIX.md`.
- Tiled prefill GEMM on all three tiers. Qwen3-0.6B 141 token TTFT went from 1496 ms to 205 ms on the Apple M1 fast tier.
- 1-bit `Bonsai-8B` (`GGML_TYPE_Q1_0`) with a Q1_0 decode kernel and static YaRN RoPE. 31.7 tok/s on Apple M1 and 112.2 tok/s on RTX 5070, text equal to llama.cpp on 5 of 5 prompts, kernel test 136 of 136. Receipt: `BONSAI_8B_WEBGPU_Q1_0_RECEIPT.md`.
- `Ternary-Bonsai-2-4B` (`Q2_0`, `PQ2_0`, 512 point Walsh-Hadamard, DeltaNet with unequal key and value head counts). 28.26 tok/s plain decode on Apple M1, 12 of 12 prompts token exact against llama-server, kernel test 173 of 173. Cold TTFT for 1,630 tokens is 11.04 s and cached prefix TTFT is 1.76 s. The receipt's own speed gate is a KILL. Receipt: `BONSAI_2_4B_WEBGPU_GATE05_RECEIPT.md`.
- Three tier kernel router (`fast-sg32-f16`, `portable-wg-f16`, `portable-wg-f32`) selected from the adapter. Verified on Apple M1 Metal, Windows 11 D3D12 on an RTX 5070 and the SwiftShader CPU adapter. Receipt: `PORTABLE_WGSL_TIER_RECEIPT.md`.
- Prefill on the portable tiers is split into submits of at most 64 tokens (`portablePrefillSubmitChunk`) to stay under the Windows 2 s WDDM timeout. The fast tier keeps a single submit.
- `npm run build:pkg` builds an ESM bundle with `.d.ts` files into `dist/pkg`, exposed as `youxai-webgpu/pkg` and `youxai-webgpu/pkg/decoder`.

Changed
- Dense models no longer throw on adapters without subgroups or `shader-f16`.
- `loadGguf` honors `tokenizer.ggml.add_bos_token` and falls back to ChatML for an unknown chat template.

Not supported
- Q2_K, Q3_K, Q4_1, Q5_1, IQ4_NL, BF16 weight matrices, SentencePiece vocabularies, `PTQ1_0` on the GPU. The prefix cache and the drafters are not available on the GGUF path.

Not yet verified
- Real Intel or AMD GPUs, Safari, and long context with YaRN.

Published on npm on 2026-12-17 as `youxai-webgpu@0.2.0`.

## 0.1.0

First public alpha: Qwen3.5-2B and Gemma 4 E2B on WebGPU, native MTP and EAGL1 exact speculative drafters.
