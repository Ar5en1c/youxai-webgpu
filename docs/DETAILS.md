# YouxAI WebGPU: full details, tables, and receipts

This is the long version of the [README](../README.md) with every benchmark table, limit, option, and committed receipt.

A zero-dependency WebGPU inference runtime that runs quantized language models inside the browser. There's no server, no WASM runtime and no ONNX. It fetches 4-bit weights, caches them in IndexedDB and runs every kernel as a plain WGSL compute shader.

It runs Qwen3.5-2B (hybrid Gated DeltaNet + attention) with two exact speculative drafters, Qwen3.5's own 1-layer MTP head (the default, no training) and our trained EAGL1 drafter, and Gemma 4 E2B (first published as `gemma4-webgpu-engine`).

Status: alpha. With the drafter on ("Turbo"), every output is SHA-256 exact against plain greedy decode in the same browser: 12 of 12 pairs with the MTP head and 12 of 12 with EAGL1 in the runs below, 0 mismatches. Published on npm as `youxai-webgpu`. This tree is `v0.5.7`. The API will change.

Most of the engine and demo code was written with Claude Code, which also ran many of the benchmark jobs. Kuldeep Singh designed the architecture, the experiments and the checks, and verified every receipt.

## What's new in v0.5.7

`0.5.7` fixes one bug that's in `0.5.3` and `0.5.6`. A request that saved its prompt and drafted with MTP could open its reply with a token from the prompt, with no error. If you use `prefixCache` and `drafter: 'mtp'` together, please upgrade. The [changelog](../CHANGELOG.md) has the cause, who it affects and the tests.

## What's new in v0.5.6

`0.5.6` is the release after `0.5.3` on npm. `0.5.4` and `0.5.5` were local builds, so it includes their changes. The full list, with limits and credits, is in the [changelog](../CHANGELOG.md).

Measured on `OCC-4B-IQ4_XS` in Chrome 159 with `draft: 2`, over ten prompts in Hindi, Chinese, Japanese, Russian and Arabic:

| Machine | Plain tok/s | Drafting tok/s | Against plain | Drafts accepted |
|---|---:|---:|---:|---:|
| Apple M1 | 21.55 | 31.92 | 1.48x | 47.8% |
| RTX 5070 | 168.2 | 192.1 | 1.14x | 47.8% |

All 252 test replies on the M1 and all 468 on the RTX 5070 matched plain decoding by SHA-256. The two machines gave the same hash on 18 of 18 prompts. The receipt files for these runs aren't in this repo yet.

New options and calls:
- `ggufMtpRows: 'guided' | 'prefix'` on `loadGguf` picks the token ids the draft head scores. `'guided'` is the default for output tables of 4 bits per weight and up. `'prefix'` is the fixed list from `0.5.5`.
- `engine.mtpHead.rows` tells you which one is in use.
- `verifyDraftRows` runs the draft list shaders against a plain JavaScript version on your GPU.
- `pinned`, `tag` and `admit: 'reuse'` control the prefix cache for pages that change.

## What's new in v0.5.3

`0.5.3` is the release after `0.4.0` on npm (`0.5.0`, `0.5.1`, and `0.5.2` were local development builds and never went to npm, so `0.5.3` includes all of their changes).

Upgrading from `0.4.0`:
- Direct GGUF v3 loading now runs across a 3-tier portable WGSL router (`fast-sg32-f16`, `portable-wg-f16`, `portable-wg-f32`), adds faster `Q4_0`, `Q2_0`, `F32`, and K-quant decode kernels plus multi-column K-quant verify (`Q4_K_M` MTP drafting) and blocked GGUF prefill, probes every new fast kernel against a CPU reference at load time with automatic fallback, and streams weights in file-offset order through pooled 32 MiB Range windows with `AbortSignal` support and `cache: 'no-store'` on global `fetch`.
- Saved prompt prefixes from `0.4.0` will be refused on `importPrefix` because `kernelBuildHash()` now covers the new kernels; rebuild saved prefixes once after upgrading.
- Custom `ByteSource` implementations now receive up to 3 overlapping 32 MiB reads by default (pass `coalesce: false` if your source cannot serve parallel reads).
- Complete Gemma 4 E2B copies already saved by `0.4.0` open from IndexedDB online and offline with no re-download. An unfinished Gemma download from `0.4.0` starts over from byte 0 instead of resuming, because `0.4.0` did not store an `ETag` on each piece and only wrote the scope pin after a download finished; resuming those unlabelled pieces against a replaced file could mix two versions.

What `0.5.3` adds on top of the local `0.5.2` build:
- Opt-in OPFS model cache (`cache: 'opfs'` on `loadGguf`, off by default so gigabytes are never saved silently). On a first visit, HTTP Range reads stream into the GPU and tee into the browser's Origin Private File System at the same time. On return visits, the file opens from OPFS with zero network requests.
- Safe resume and file-change protection: partial downloads checkpoint progress after the first chunk and every 256 MiB, and resume only when the server proves it is the same file (matching normalized `ETag` ignoring `W/`, or matching `Last-Modified` when `ETag` is hidden; note `Last-Modified` only counts in whole seconds, so same-second overwrites without an `ETag` cannot be distinguished). Before marking a copy complete without a pinned `sha256`, `finalize()` sends a final `HEAD` check to catch mid-download changes when `GET` hides `ETag` and `Last-Modified`; if a server never exposes either header and no `sha256` is pinned, the unverifiable copy is not kept. If the file changes mid-download (during header parsing or weight streaming), the partial copy is discarded and `loadGguf` destroys its GPU device and restarts once cleanly (throwing `FILE_CHANGED` if the second attempt also changes, or continuing once over uncached HTTP when `fallbackOnError: true`). Short OPFS worker writes fail with `STORAGE_QUOTA` instead of being marked complete.
- Verification on save vs hit: an optional `sha256` is verified in full once before marking a download complete (pure-JS SHA-256, ~53 MB/s on M1 Chrome), and only when the file is actually saved (if storage is blocked and falls back to plain HTTP, `sha256` is not checked). Later cache hits check file size, the stored `sha256` metadata string, and three 64 KiB sample slices (first, middle, and last 64 KiB) rather than re-hashing the whole file; interior damage outside those three samples is not detected on a hit. A remote file change is not noticed on a cache hit unless `revalidate: true` is passed (checks size and normalized `ETag`, or `Last-Modified` when `ETag` is absent). Replacing an existing copy waits for the first HTTP response before clearing old metadata and truncating, so an offline start leaves the previous copy intact while a crash mid-download never leaves old metadata next to new bytes.
- Management, storage fallback, and MTP side-loads: `listCachedModels()` (including partial and orphan `.gguf` files), `deleteCachedModel()`, and opt-in `requestPersistentStorage()` (or `persist: true`; never forced). Blocked storage (such as `SecurityError` in a sandboxed iframe) falls back automatically to plain HTTP. Passing `fallbackOnError: true` (with optional `onCacheError`) also lets loads continue over HTTP if quota, OPFS write/finalize, or repeated `FILE_CHANGED` errors occur. When `ggufMtpSource` is used alongside `cache: { mode: 'opfs', sha256 }`, the trunk hash is stripped from the side file unless `ggufMtpCache` is passed. Concurrent tabs share one download through Web Locks.
- Gemma 4 E2B IndexedDB cache (`src/cache.ts`): each saved run now records its normalized `ETag` and rejects mid-download `ETag`/commit changes so an unfinished download on a floating revision (`main`) cannot mix old and new versions. Complete Gemma copies already saved by `0.4.0` (whose markers carry no per-run `etag` and whose scope pin may start with `W/`) still open from disk online and offline without re-downloading; complete copies saved from servers that hide `ETag` and `X-Repo-Commit` also open from disk. On a server without an `ETag`, a saved Gemma copy opens even after the file was replaced. Only unfinished copies need strict per-run version proof.
- Pooled BYOB reads for `Blob` and `File` (`blobSource.readInto()`), plus an inline Dedicated Worker `FileSystemSyncAccessHandle` path (`readMode: 'auto'`, falling back to pooled `getFile()` where unavailable) that ran 23% to 36% faster than `getFile()` on Apple M1 Chrome (`getFile` ran first in those runs).
- Capped tee write queue (`32 MiB` combined cap across in-flight writes and recycled buffers) and `cache: 'no-store'` default on global `fetch` Range and HEAD requests (caller `fetch` or explicit `cache`/`fetchCache` always wins).

Measured on Apple M1 and RTX 5070 (`research/receipts/v053/`, 0 console/page errors; `0.5.3` has identical compiled JS to `0.5.3-rc.5`: `dist/pkg/index.js` `c4515b51`, `dist/pkg/decoder/index.js` `c84c30f4`; Chrome for `rc.1` through `rc.5` and `0.5.3`, Safari 27 on earlier `feat/keep-model` build `9f0e6515` and on `rc.4` below; second-visit times below were measured minutes after saving in the same session unless noted as after a browser restart):
- Live Hugging Face README example on `0.5.3` ([`v053_m1_hf_readme_example.json`](../research/receipts/v053/v053_m1_hf_readme_example.json), `c4515b51` / `c84c30f4`, Hugging Face, one model `Qwen3-0.6B-Q4_K_M`, one Mac Apple M1 Chrome, 0 GPU/console/page errors): running the exact `README.md` snippet against `huggingface.co` (`396,705,472 B`, unmodified global `fetch` with `cache: 'no-store'` and `cache: 'opfs'`) loaded and saved in `13,625.4 ms` (`86.4 ms` first token, `16` HTTP requests: `2` HEAD + `14` GET, `0` duplicate ranges, `0` HTTP disk-cache hits, `396,782,604 B` over the wire). After closing and reopening Chrome, Visit 2 opened from OPFS in `363.3 ms` (`70.0 ms` first token, `0` requests, `0 B`), producing the identical 10-token reply (`"Hello! How can I assist you today?"`).
- Real Apple M1 Gemma 4 E2B parity check on `0.5.3-rc.5` (`rc5_m1_gemma_verify.json`, `dist/pkg/index.js` sha256 `c4515b51`, `dist/pkg/decoder/index.js` sha256 `c84c30f4`, 0 GPU/console/page errors): Visit 1 saved `model.safetensors` (2.3 GB local HTTP with `ETag`) in `7,661 ms` (`51/51` runs fetched); Visit 2 resumed `51/51` runs from IndexedDB in `3,995 ms` (`0` payload bytes fetched, `637 KB` manifest/tie guard), matching `0.5.2` final word for word (`28/28` tokens).
- Real Apple M1 hardware checks on `0.5.3-rc.4` (`rc4_m1_hardware_verify.json`, `dist/pkg/decoder/index.js` sha256 `c84c30f4`, unchanged in `0.5.3`; 4 of 4 passed, 0 GPU/console/page errors; parity checks only, not speed benchmarks):
  - Chrome Gemma 4 E2B (`model.safetensors`, 2.3 GB, local HTTP with `ETag`): Visit 1 saved in `8,298 ms` (`51/51` runs fetched); Visit 2 loaded in `3,414 ms` (`51/51` runs resumed from IndexedDB, `0` payload bytes fetched, `637 KB` manifest/tie guard), matching `0.5.2` final word for word (`28/28` tokens).
  - Chrome `LFM3-Omni-2B-Q4_K_M` (`1.10 GB`, `cache: 'opfs'`): Visit 1 saved in `2,630 ms` (`36` reqs), Visit 2 opened from OPFS in `543 ms` (`hit`, `0` network bytes, `32/32` exact token parity).
  - Chrome after a full browser restart (`SmolLM2-360M-Q4_0`, `cache: 'opfs'`): Browser Process 1 saved in `630 ms` and exited; fresh Browser Process 2 opened the saved copy in `236 ms` (`hit`, `0` network bytes, `32/32` exact token parity).
  - Safari 27 (`SmolLM2-360M-Q4_0`, `cache: 'opfs'`): Visit 1 saved in `427 ms`, Visit 2 opened from OPFS in `150 ms` (`hit`, `0` network bytes, `32/32` exact token parity vs Chrome); `AGXAccelerator` rose `+290.6 MiB` `In use` on load and returned to `-47.7 MiB` `In use` / `+53.9 MiB` `Alloc` at 30 s after tab close (`com.apple.WebKit.GPU` `22M / 0B CMPRS`).
- Windows 11 NVIDIA RTX 5070 Chrome default-load parity check on `0.5.3-rc.4` (`rc4_rtx5070_default_verify.json`, `c84c30f4`, unchanged in `0.5.3`, `cache: 'none'`, 0 GPU/console/page errors; `rc.4` ran first on a cold profile before `0.5.2` ran warm on the same page): `SmolLM2-360M-Q4_0` (`fastQ4` + `fastNormSg` verified) and `Qwen3.5-4B-Q4_K_M` (`fastF32` + `fastK` + `fastNormSg` verified) both matched `0.5.2` final (`1d8278d5`) across `32/32` greedy tokens.
- Headless Chrome OPFS and real `0.4.0` Gemma IndexedDB upgrade suite (`rc5_opfs_cache_browser_verify.json`, `c84c30f4`): 13 of 13 checks passed, covering all 4 server cases of same-file resume, mid-download file change (including HEAD-only `ETag` caught at `finalize()`), damaged middle sample vs unsampled interior, short worker write (`STORAGE_QUOTA`), real tab close mid-download + orphan `.gguf` + unknown size, real sandboxed iframe fallback, offline replacement preserving a good copy, `fallbackOnError`, oversized partial reset, resume `FILE_CHANGED` cleanup, `close()` write flush, and upgrading a real `v0.4.0` Gemma IndexedDB copy (11 of 11 runs from disk online, offline with `ETag`, offline without `ETag`, and on no-`ETag` servers, while refusing unfinished `0.4.0` partial copies including the interrupted-A -> interrupted-B -> B sequence).
- `Qwen3.5-4B-Q4_K_M` real save, abort, resume, and second visit on `0.5.3-rc.3` (Chrome only, `rc3_4b_resume_m1.json`, `3cb100c4`, 1 run each, paired against `0.5.2` final `1d8278d5`): aborting halfway saved `1,286,037,824 B` (`1,226.5 MiB`); resuming fetched `1,548,937,216 B` for `1,548,937,216 B` missing (`0` extra against saved bytes; `2,860,403,008 B` sent in total across abort + resume for a `2,834,975,040 B` file, so `25.4 MB` went over the wire twice; an abrupt tab close can lose up to ~256 MiB plus in-flight writes; `47` requests, `5,016 ms`, `594.7 MiB` peak RSS, `32/32` greedy tokens identical to `0.5.2`); the second-visit OPFS hit loaded in `1,209 ms` (`312 ms` first token, `549.7 MiB` peak RSS, `0` network bytes, `32/32` identical to `0.5.2`).
- `Qwen3.5-4B-Q4_K_M` on Chrome with `cache: 'no-store'` (`opfs_tee_peakmem_rc2_m1.json`, `7ac7df9b`, 1 unthrottled local HTTP round): `cache: 'none'` took `87` Range requests (`2,705.2 MiB`, `572.6 MiB` peak RSS, `14,115 ms` cold page cache), first-visit tee took `87` Range requests (`2,703.6 MiB`, `561.3 MiB` peak RSS, `11,389 ms`), and the second-visit OPFS hit loaded in `1,550 ms` (`442.2 MiB`, `0` network bytes).
- `Qwen3.5-4B-Q4_K_M` on `0.5.3-rc.1` (Chrome only, `opfs_tee_peakmem_m1.json`, `4f229f8d`, before `cache: 'no-store'`):
  - Throttled 300 Mbit/s + 20 ms RTT (1 paired run): `cache: 'none'` loaded in `28,336 ms` (`385.7 ms` first token, `562.8 MiB` peak RSS), first-visit `cache: 'opfs'` tee loaded in `28,368 ms` (`+31.6 ms` load, `1,170.2 ms` first token, so load + first token was `816 ms` slower; `562.6 MiB` peak RSS), and the second-visit OPFS hit loaded in `1,286 ms` (`523.7 MiB`, `0` network bytes).
  - Unthrottled local HTTP (2 alternating AB/BA rounds): peak renderer RSS was `587.3 MiB` median (`597.9, 576.6`) with first-visit tee vs `575.8 MiB` (`591.4, 560.1`) with `cache: 'none'` (`+11.5 MiB`, down from `+648.7 MiB` in a single run on an earlier build in `keep_model_m1_open_reruns.json`). Second-visit OPFS hit loaded in `1,316 ms` median (`479.5..515.1 MiB`, `0` network bytes). Cold first-token time right after an unthrottled first-visit tee was `1,005..1,050 ms` vs `360..604 ms` for `cache: 'none'`, dropping to `315..335 ms` on second-visit hits.
- `SmolLM2-360M-Q4_0` on Chrome (`0.5.3-rc.1`, 1 run each, unthrottled): `cache: 'none'` `926 ms` (`401.3 MiB`), first-visit tee `729 ms` (`468.2 MiB`), second-visit OPFS hit `213 ms` (`326.5 MiB`, `0` network bytes).
- Earlier `feat/keep-model` M1 runs (before the tee cap): Chrome two-tab Web Locks shared one download (`235.3 MB` sent for a `229.7 MB` file; `keep_model_m1_chrome.json`, `8c603cae`, repo copy omits the unaudited WebLLM section); Safari 27 loaded saved OPFS copies in `144..149 ms` (`SmolLM2-360M`) and `1,993..2,149 ms` (`Qwen3.5-4B`) with 32/32 exact token parity against Chrome (`keep_model_m1_open_reruns.json`, `9f0e6515`).

Limits and open items:
- Nobody has tested `0.5.3` saving on Windows, Firefox, Edge, or phones; a real model with an MTP side file and saving on; a really full disk; or a closed tab with a real model. Real CDN saving with `cache: 'no-store'` has only run against Hugging Face on one model (`Qwen3-0.6B-Q4_K_M`) on one Mac ([`v053_m1_hf_readme_example.json`](../research/receipts/v053/v053_m1_hf_readme_example.json)). Windows RTX 5070 ran the default uncached load check (`cache: 'none'`), and nothing in `0.5.x` has run on real Intel, AMD, Qualcomm, or ARM Mali GPUs yet.
- Earlier local load races (`0.5.2` and `0.5.3-rc.1`) ran without `cache: 'no-store'` on Chrome Range fetches, so Chrome's HTTP disk cache restarted concurrent Range requests against the local server (and some rivals may have hit the same behavior). Old numbers stay unchanged; future load races start clean with `0.5.3`.
- Two Safari GPU memory observations from December 24 to 26 remain open: (1) an idle `com.apple.WebKit.GPU` helper held 15 GB of compressed memory (`CMPRS`) on Dec 24 after several Safari runs, which none of our controlled `AGXAccelerator` tests reproduced; (2) in 1 of 6 runs that closed a Safari tab halfway through a `Qwen3.5-4B` load (`safari_agx_mem_check.json` and `safari_agx_pagehide_and_webllm.json`), about 1.3 GB stayed in `AGXAccelerator` `Alloc system memory` 30 s after tab close, while the other 5 runs returned to baseline within 5 s with or without a `pagehide` handler. See [`docs/OPFS_MODEL_CACHE_DESIGN.md`](OPFS_MODEL_CACHE_DESIGN.md).

## What's new in v0.5.2 (unpublished local build)

0.5.0, 0.5.1, and 0.5.2 never went to npm, so these numbers compare local builds on my own machines. The npm version before 0.5.3 was 0.4.0, and I haven't measured these builds against it.

`v0.5.2` cuts GGUF load latency with file-offset-ordered streaming, pooled BYOB prefetch windows (32 MiB x 3 by default, capped to 8 MiB x 1 when `navigator.deviceMemory <= 4` or `deviceLimits: 'floor'`), word-copy block repacking, synchronous buffered GGUF header parsing, and end-to-end `AbortSignal` cancellation. Safari and Firefox do not expose `navigator.deviceMemory`, so iPhones and Firefox get the large read window (up to 128 MiB of read buffers; never measured on a phone). It also adds discrete-GPU `Q2_0` Split-K and `wg=32 R=8` decode kernels, a coalesced `vec4<f32>` Split-K `F32` GEMV for DeltaNet projections, 1-barrier subgroup Walsh-Hadamard-512 and subgroup RMSNorm (`CAST_F16_WGSL`), NVIDIA default `decodeDepth = 3` (outside JSON mask mode) with early-stop readback draining, and g32 `embed_bits` validation.

Every new fast kernel (`Q4_0`, `Q2_0` Split-K/wide-row, `F32`, K-quants, blocked prefill `ggmlBlk`, `WHT512-sg`, and subgroup `CAST_F16_WGSL` across both `loadGguf()` and `load()`) is probed at load time against a CPU reference (`runFastGgmlSelfTest`) unless you set `skipSelfTest`, dropping back to its older kernel family on a mismatch, NaN, readback timeout, or GPU error. Saved prompt prefixes from older versions will be refused after updating because `kernelBuildHash()` now covers the new kernels, so build saved prefixes again after upgrading.

On my RTX 5070 (Windows, Chrome 159), youxai-webgpu 0.5.2 writes four small Q4_0 models 6 to 17% faster than 0.5.1. SmolLM2 360M, Qwen3 0.6B and Qwen3.5 0.8B run at 466 to 508 tokens a second, Llama 3.2 1B at 413 to 415. The text is the same on all 8 tests. Ternary-Bonsai-2-4B with drafting off went from about 210 to about 234 tokens a second. With drafting on, the 4B models barely moved.

On my Apple M1, 0.5.2 writes at the same speed as 0.5.1, give or take 2.5%.

Models load faster in 0.5.2. When the files come from a server on the same machine, four small Q4_0 models load 2.2 to 2.6 times as fast as in 0.5.1 on my M1, and 2.5 to 2.9 times on the RTX 5070. Ternary-Bonsai-2-4B loads about 3 times as fast on both. Qwen3.5-4B gains less, 1.3 to 1.4 times on the M1 and 1.8 on the RTX 5070. These are medians of four loads per version. On a real download your connection sets the pace, and I haven't timed 0.5.1 against 0.5.2 over the internet.

0.5.2 wrote the same text as 0.5.1 on all 32 tests on the M1 and all 24 on the RTX 5070, 128 tokens each. The two machines also agreed with each other on the 24 tests they share. (Small `Q4_K_M` files ran on the M1 only.)

On the RTX 5070 a development build of 0.5.2 loaded Qwen3 0.6B in 655 ms. wllama 4.1.0 took 879 ms and WebLLM 0.2.89 took 871 ms. Qwen3.5 0.8B took 811 ms against 1,061 and 1,090, and Llama 3.2 1B took 987 ms against 1,169 and 1,267. WebLLM loads SmolLM2 360M faster than we do, 517 ms against 578.

Those are medians of three loads, after a first one that filled the caches. youxai-webgpu and wllama read the same file from a server on the PC, with wllama's own cache turned off. WebLLM read its own model files from Chrome's cache. youxai-webgpu doesn't save a GGUF file for you, so your app has to store it if a second visit should skip the download.

On the M1 the same kind of race is closer. Counting load time plus the first token, a development build of 0.5.2 had the lowest median on all four small models, for example 502 ms against 581 for wllama and 691 for WebLLM on SmolLM2 360M. The runs overlap with wllama's on Qwen3 0.6B, and with both on Llama 3.2 1B.

Loading Qwen3.5-4B over HTTP on the M1 peaked at about 606 MiB in the tab's process. 0.5.1 needed about 812 MiB. That's two loads per version.

Each time a model loads, 0.5.2 checks its new kernels against a result from the CPU and goes back to the older ones if something is off. In my tests that took up to about 105 ms on an Apple M1 and up to about 165 ms on an RTX 5070. The full kernel tests pass in Chrome on both machines and in Safari on the M1. An earlier build of 0.5.2 ran four small models in Safari on the M1 and wrote the same text as Chrome. Nothing in 0.5.2 has run on a real Intel, AMD, Qualcomm or Mali GPU yet.

The races against other engines ran on 0.5.1-rc.3 on the M1 and 0.5.1-rc.2 on the RTX 5070. I kept those numbers and labels as they were. In my own tests against 0.5.1, 0.5.2 writes the same text, at the same speed on the M1 and at the same speed or faster on the RTX 5070.

Receipts and measurement scripts: [`research/receipts/v052/`](../research/receipts/v052/). Full details and limits: [`CHANGELOG.md`](../CHANGELOG.md).

## What's new in v0.5.1 (unpublished)

`v0.5.1` adds coalesced `Q4_0` and K-quant (`Q4_K`, `Q5_K`, `Q6_K`) decode kernels, multi-column K-quant verify (`verifyCols = 16`, turning on GPU-resident MTP drafting for `Q4_K_M` trunks), register-blocked GGUF prefill GEMM (`ggmlBlkWgsl`) on non-NVIDIA `f16` GPUs, RTX 5070 calibration for NVIDIA automatic MTP draft counts (`1..4`), and deferred MTP prompt-end fill.

Every new fast decode and blocked prefill kernel stays enabled only where a batched load-time known-answer check (`runFastGgmlSelfTest`) passes against the `f64` CPU reference on the loaded model's weight types, with short rows (including `C = 1..6`, grouped `col0 > 0`, and `f32`-output `swiglu` blocks), unless `skipSelfTest` is set on Apple or NVIDIA. The readback has a 5 s timeout (shader compilation itself is not timed). On a bad row, NaN, readback timeout, or WebGPU error, the engine drops that kernel family back to the `0.5.0` generic GEMV or `gemm.ts` kernels. Until a kernel has run on a GPU family (Intel, AMD, Qualcomm, or ARM Mali), it stays on only when that load-time check passes, and turns off if `skipSelfTest` is set on an untested vendor (in both `Qwen3Engine` and `Lfm3Engine`).

Across Qwen3.5-4B, Ternary-Bonsai-2-4B, and Llama-3.2-1B on Apple M1 and NVIDIA RTX 5070, all 258 generated shaders are byte-identical between `0.5.1-rc.2` and `0.5.1` (`research/receipts/v051/rc3_wgsl_parity_vs_rc2.json`).

### Changes from 0.5.0 (unpublished)

Neither 0.5.0 nor 0.5.1 went to npm, so these compare versions on my own machines. On the RTX 5070 the new kernels took Qwen3.5-4B (Q4_K_M) from 64 to about 145 tokens a second with drafting off, with the same text on all four prompts. Four small Q4_0 models got 6 to 77% faster there.

On the Apple M1 the same 4B model writes 12 to 13% faster and its first token comes 19 to 22% sooner. The small Q4_0 models run at the same speed as before on the M1.

Drafting now works on Q4_K_M files. In 0.5.0 it was switched off for them.

One thing got slower. Ternary-Bonsai-2-4B with drafting writes my JSON test 9% slower on the M1 than 0.5.0 did. Its first token comes 15% sooner, so the whole reply takes the same time.

### Races (December 24, 2026)

On December 24, 2026 I raced youxai-webgpu 0.5.1-rc.3 on my Apple M1 in Chrome 159, against wllama 4.1.0, WebLLM 0.2.89 and Transformers.js 4.3.2. The models were SmolLM2 360M, Qwen3 0.6B, Qwen3.5 0.8B and Llama 3.2 1B, each with a short and a long prompt. I timed the writing speed and the first token. youxai-webgpu was ahead in all 48 comparisons, and its slowest run beat the other engine's fastest run every time.

wllama loaded the same Q4_0 files and wrote the same text on all 8 tests. youxai-webgpu wrote 2.1 to 2.5 times as fast, and its first token came 2.9 to 3.6 times sooner.

WebLLM and Transformers.js use their own 4 bit builds of these models, so the model files differ. youxai-webgpu wrote 1.4 to 4.6 times as fast as WebLLM and 2.0 to 3.8 times as fast as Transformers.js. The first token came 1.2 to 3.4 times sooner than WebLLM's and 1.6 to 2.5 times sooner than Transformers.js'.

Limits: one Mac, drafting off, prompts of 121 to 123 and 944 to 996 tokens, 64 new tokens, three rounds of three runs. The 4.6 comes from Qwen3.5 0.8B with the long prompt, where WebLLM's own runs went from 18.0 to 21.6 tokens a second. The small models often repeat themselves on these prompts, and I saw that in every engine.

I ran the same four models on an NVIDIA RTX 5070 (Windows, Chrome 159) with youxai-webgpu 0.5.1-rc.2. It was ahead of wllama 4.1.0 and Transformers.js 4.3.2 in all 32 comparisons, and its slowest run beat their fastest run every time.

It wrote 387 to 443 tokens a second. wllama wrote 88 to 130 from the same Q4_0 files, so that's 3.0 to 5.0 times as fast, and the first token came 2.9 to 4.4 times sooner. Transformers.js has its own ONNX files and wrote 65 to 166. That's 2.4 to 6.8 times as fast, with the first token 1.9 to 2.7 times sooner.

Limits: one PC, drafting off, prompts of 121 to 123 and 944 to 996 tokens, 64 new tokens, three rounds of three runs. The 6.8 comes from Qwen3.5 0.8B. On the other three models it's 2.4 to 3.9. On this card wllama's text matched ours on 4 of 8 tests. On the other 4 the wording drifts apart at some point, and neither version is broken.

I've left WebLLM out of the RTX 5070 comparison for now.

On an Apple M1 with 16 GB, in Chrome 159, youxai-webgpu 0.5.1-rc.3 writes Qwen3.5-4B (Q4_K_M) at 18.5 to 18.6 tokens a second with drafting off. wllama 4.1.0 does 8.3 from the same file and writes the same text. That's 2.2 times as fast, and the first token comes 3.5 to 3.8 times sooner.

With drafting on, youxai-webgpu writes 25.9 to 30.0 tokens a second and the text doesn't change. That's 1.4 to 1.6 times its own plain speed and 3.1 to 3.6 times wllama's faster mode. wllama can draft from this file too. At its default settings that was slower on this Mac than leaving it off, 5.1 to 6.6 tokens a second.

On an NVIDIA RTX 5070 (Windows, Chrome 159), youxai-webgpu 0.5.1-rc.2 writes Qwen3.5-4B (Q4_K_M) at about 146 tokens a second with drafting off. wllama 4.1.0 does 63 to 64 from the same file. That's 2.3 times as fast, and the first token comes 2.9 to 3.7 times sooner.

With drafting on, youxai-webgpu writes 201 to 238 tokens a second and the text doesn't change. wllama's own drafting, at its default settings, gave 56 to 77. Taking wllama's faster mode on each prompt, youxai-webgpu was 3.1 to 3.5 times as fast. Both engines wrote the same text on three of the four prompts, and on the JSON one a few words differ.

Ternary-Bonsai-2-4B (Q2_0) runs at 36 to 37 tokens a second on my Apple M1 and at about 210 on an RTX 5070, both in Chrome 159 with drafting off. wllama 4.1.0 does about 9 and 43 from the same file, with the same text. So youxai-webgpu is 4.1 times as fast on the M1 and 4.8 to 4.9 times on the RTX 5070. The first token comes 3.5 to 3.8 and 3.6 to 4.4 times sooner.

With drafting on, youxai-webgpu wrote 55 to 67 tokens a second on the M1 and 245 to 274 on the RTX 5070, and the text didn't change. That needs a 67.9 MB draft file we packed ourselves. wllama supports drafting too, but it couldn't open our file because the file has no tokenizer, so I have no wllama drafting number for Bonsai.

Limits for the 4B models: one Mac and one PC, four prompts of 79 to 158 tokens, 128 new tokens, three rounds of three runs. wllama had every layer on the GPU and otherwise ran at its defaults. The prose prompt fell into a repeating loop on both models, in both engines.

youxai-webgpu 0.5.1 (rc.3 on my Apple M1, rc.2 on my RTX 5070) wrote the same text on both machines for 23 of 24 pairs of model file and prompt. The other one is Llama 3.2 1B (Q4_K_M) with the short prompt. Two words were almost equally likely there, and the PC picked the other one.

Receipts: [`research/receipts/v051/`](../research/receipts/v051/) (all 21 `rc2_*`, `rc3_*`, and `diag_*` receipts plus `m1_051rc3_big/race_big.json` and `rtx5070_051rc2_big/race_big.json`; the small-model race receipts aren't in this repo yet). Full tables and limits: [`CHANGELOG.md`](../CHANGELOG.md).

## What's new in v0.5.0

`v0.5.0` (code commit `3aaddf2`) brings cross-GPU tier self-tests, timed GPU submit splitting, row-by-row ternary verify kernels with adaptive MTP drafting, desktop macOS Safari support, and Liquid LFM3 (`Lfm3Engine`). Every `0.5.0` number below comes from committed M1 Chrome 159 and Safari 27.0.1 receipts with `llama-server` stopped. On December 23, 2026, `0.5.0` (and `0.5.0-rc.3`, which has the same engine code) also ran on one NVIDIA RTX 5070 PC (Windows, Chrome 159): the full 3-tier kernel self-test passed (`research/receipts/v050/rtx5070_v050_selftest_receipt.json`, 372/357/357 GGML and 44/44 LoRA per tier), and four small models plus two 4B models on `fast-sg32-f16` wrote the same text as on the M1 for all 24 pairs of model file and prompt. `0.5.0` kept its conservative K = 1..2 NVIDIA draft default, and nothing in `0.5.0` has run on real Intel, AMD, Qualcomm, or ARM Mali hardware.

- Row-by-row ternary verify and adaptive MTP drafting: `ggmlQ2McWgsl` decodes ternary weights row by row and applies the block scale once per 16-weight word, paired with a multi-column `Q4_0` drafter kernel (`ggmlQ4McWgsl`). When `drafter: 'mtp'` omits `draft`, the engine adapts K per batch from live acceptance (starting at K = 2, range 1 to 3 on Apple M1 and general GPUs; conservative K = 1, range 1 to 2 on NVIDIA until RTX 5070 calibration; explicit `draft` 1 to 4 stays fixed). On Apple M1 (`Ternary-Bonsai-2-4B-PTQ1_0` + `Q4_0` MTP side-load, 12 prompts x 3 rounds on `0d08462`, `research/receipts/v050/rc2_m1_part1.json` to `rc2_m1_part6.json`), automatic K averages 56.89 tok/s against 49.66 tok/s on `e9d56d4` K = 1 (1.165x median paired) and 36.97 tok/s on `0d08462` plain decode (1.551x median paired), with 12 of 12 SHA-256 exact outputs and 0 errors; re-verified 12 of 12 SHA-256 parity plus 65..130-token MTP vs plain logit equality on `3aaddf2` (`rc3_m1_mtp_parity12.json`, `v050_rc3_mtp_leftover_parity.json`).
- Cross-GPU tier checks and desktop Safari: startup requires exact 32-lane subgroups (`subgroupMinSize === 32 && subgroupMaxSize === 32`) plus a known-answer math self-test before trusting any tier, cascading `fast-sg32-f16 -> portable-wg-f16 -> portable-wg-f32`. Desktop macOS Safari 27.0.1 is enabled on `portable-wg-f16` / `portable-wg-f32` (357 of 357 kernel self-tests, 0 page errors, and 0 score diff on `fit-0.8b` in `v050_rc3_fit_ab.json`; 15 of 15 exact small-model parity on `0d08462` in `v050_final_ab.json`).
- Timed submit splitting, NaN guards, and tight-context / EOS fixes: dense and hybrid prefills split between layers to stay under `maxSubmitMs` (default 150 ms, plus a conservative untimed fast-tier cap before `warmup()`), and single leftover tokens past a 64-token tile trim uniformly for both plain and MTP prefills. NaN readback guards cover every decode, verify, prefill, and `generateMany` path. GPU-resident speculation reclaims rejected-draft context budget (`posUpper`) and preserves live DeltaNet and MTP chat state across empty rounds past EOS (`research/receipts/v050_mtp_eos_verify.json`).
- Browser speed test and LFM3: added a local-only speed test page (`demo/speedtest.html`) with an opt-in zero-server leaderboard, and exported `Lfm3Engine` for Liquid LFM3-Omni text and d1 decision GGUFs. See [`CHANGELOG.md`](../CHANGELOG.md) for the full `0.5.0` proven vs unproven chip list.

## What's new in v0.4.0

v0.4.0 adds three things to the GGUF path: a prompt prefix you can keep in the browser and restore in about a tenth of a second, one call that runs many questions against that prefix, and a 67.9 MB file that gives the 949.5 MB `PTQ1_0` trunk its MTP drafter. Every number is copied from a committed receipt, all on an Apple M1 in Chrome 159 with `llama-server` stopped. Speed ratios are medians of paired rounds interleaved in one page. Nothing was tested on RTX, Intel or AMD hardware.

### 1. Persistent prefix state in OPFS

`engine.exportPrefix(ids)` writes a prefilled prefix (attention K and V rows, DeltaNet state, conv ring) to a versioned blob. `savePrefixToOpfs` keeps it in the browser's private file system, and `importPrefix` restores it into a fresh engine.

```ts
const blob = await engine.exportPrefix(prefixIds);
await savePrefixToOpfs('resume-job', blob);
// next visit
await engine.importPrefix(await loadPrefixFromOpfs('resume-job'));
```

On the 4B `PTQ1_0`, a 1,401 token prefix imports in 117.5 ms. A cold prefill of the same tokens takes 10,844.1 ms, so the import is 92.29x faster. The blob is 98.605 MB. After export, OPFS and import into a fresh engine, the first 64 tokens match a cold prefill by SHA-256 on 12 of 12 prompts. The blob refuses to load when it is tampered with or truncated, or when the model, tier or adapter differs. All 9 of those guard cases were refused with the right error code. Receipt: [`V040_OPFS_PREFIX_AND_GENERATEMANY_RECEIPT.md`](../V040_OPFS_PREFIX_AND_GENERATEMANY_RECEIPT.md).

### 2. `generateMany` and `generateFields`

`generateMany(prefix, streams)` forks N streams from one prefix and decodes them in one batched pass per step. The suffixes of all streams that share an adapter go through a single prefill pass. Each stream can name its own LoRA adapter, so one trunk pass can serve `Base + Apply + DOM-PI` together.

| N = 8, 64 tokens each | Sequential tok/s | `generateMany` speedup |
|---|---:|---:|
| Ternary-Bonsai-2-2B `Q2_0` | 66.17 | 2.020x |
| Ternary-Bonsai-2-4B `PTQ1_0` | 32.18 | 1.871x |

Every stream was SHA-256 equal to its solo run at N = 2, 4 and 8, in every round, with ragged suffixes of 29 down to 2 tokens too. The mixed `Base + Apply + DOM-PI` batch matched its three solo runs 3 of 3 in all 5 rounds, and the three adapters gave three different outputs. The 4B result sits at the low end of my 1.85x to 2.1x target (rounds 1.845 to 1.884).

`generateFields(context, fields)` builds on this with one short stream per JSON field, typed parsing and validation. With the Apply adapter on the 4B, reading the prefix from OPFS, importing it and generating six fields took 2,252.4 ms end to end (median). The JSON was valid and 6 of 6 field streams matched their solo runs. Receipt: [`V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md`](../V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md).

### 3. Standalone `Q4_0` MTP side-load

The 949.5 MB `Ternary-Bonsai-2-4B-PTQ1_0.gguf` has no MTP layer of its own. `tools/extract_mtp.py` copies the MTP layer out of the MTP GGUF and writes it as a small side-load file, and `ggufMtpSource` attaches it.

```ts
const engine = await loadGguf(trunkUrl, { maxContext: 2048, ggufMtpSource: sideLoadUrl });
```

The `Q4_0` side-load is 67.9 MB, so trunk plus side-load is 1.017 GB. Over the 12 prompt suite it decoded at 49.31 tok/s against 37.61 with drafting off, a median paired speedup of 1.318, and every output was SHA-256 equal to the plain trunk. At `deviceLimits: 'floor'` it was exact on 4 of 4 prompts and ran 1.317 paired. The `Q8_0` side-load (128.2 MB) gave 1.286. `Q4_0` accepted a little less per pass (0.845 against 0.854, lower on 2 of 12 prompts) and still came out ahead, because it reads 60.3 MB less per draft step. On the portable tiers `drafter: 'mtp'` decodes plain. Receipt: [`V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md`](../V040_WAVE2_Q4MTP_BATCHED_FORK_RECEIPT.md).

## What's new in v0.3.0

v0.3.0 makes the GGUF path faster, smaller to load and able to run on the WebGPU 1.0 default limits. Every number is copied from a committed receipt, all on an Apple M1 in Chrome 159 with `llama-server` stopped, and nothing was tested on Intel or AMD hardware.

### 1. Word-fold multi-column kernels (Lane 47C, `hmagic`)

A multi-column kernel for `Q2_0`, `PQ2_0` and `PTQ1_0` decodes four 2-bit codes per u32 and runs 1 to 16 columns on the fast tier. Column 0 is bit identical at every column count, and 12 of 12 prompts still match llama.cpp on all three tiers. Interleaved in one page against v0.2.0:

| Model | Before tok/s | After tok/s | Gain | C = 8 verify pass, plain steps |
|---|---:|---:|---:|---:|
| Ternary-Bonsai-2-2B `Q2_0` | 55.36 | 73.83 | +33.3% | 21.55 to 4.28 |
| Ternary-Bonsai-2-4B `PTQ1_0` | 27.77 | 37.62 | +35.5% | 23.78 to 4.62 |

The first prompt lookup request now times verify passes on the real layers, so drafting switches off when a 2 column verify pass costs more than 1.5 plain steps. A 32x64 GEMM tile serves prefill chunks of up to 32 tokens. Prompt lookup with 3 drafts runs 1.33x plain on the 2B typo fix prompt and 1.43x on the 4B RAG prompt. Caveat: draft 7 ended up to 2.3% slower than plain on three of eight rows, because of probing passes. Receipt: [`WAVE2A_47C_HMAGIC_9B_4B_DUAL_RECEIPT.md`](../WAVE2A_47C_HMAGIC_9B_4B_DUAL_RECEIPT.md).

### 2. 256 token prefill chunks

`GGML_PREFILL_CHUNK` went from 64 to 256. Cold TTFT for a 1,630 token prompt fell 32.5% on the 4B and 15.8% on the 2B (paired medians 0.6753 and 0.8423), with 12 of 12 llama.cpp parity at both sizes. The per chunk staging buffers are now destroyed after each submit. A fused LoRA epilogue was built in the same lane and bit exact, but it didn't beat the two pass path on M1, so it isn't used. Receipt: [`LANE_B_LORA_FUSED_RECEIPT.md`](../LANE_B_LORA_FUSED_RECEIPT.md).

### 3. `PTQ1_0`, more GGML types and the 9B

`PTQ1_0` loads through a lossless repack into the `PQ2_0` GPU block. The 4B file is 949.5 MB (under 1 GB) and the 2B file is 429.2 MB. All 201 repacked tensors of the 4B are SHA-256 identical to its `PQ2_0` twin, and tokens and logits are equal on all three tiers. `TQ1_0`, `TQ2_0`, `Q2_K`, `Q4_1`, `Q5_1`, `IQ4_NL` and `Q3_K` also load. Their CPU dequantizers match `gguf-py` bit for bit on 10,000 random blocks each. `Q3_K` stays experimental: Qwen3-1.7B Q3_K_M matched llama.cpp on 11 of 12 prompts on two tiers because of a near tie at token 25. Receipt: [`LANE_C_PTQ1_KQUANTS_RECEIPT.md`](../LANE_C_PTQ1_KQUANTS_RECEIPT.md).

A 4096 wide Walsh-Hadamard transform lets `Ternary-Bonsai-2-9B-PTQ1_0` (1,997.5 MB) run in Chrome at 21.48 tok/s, and 21.44 tok/s at the WebGPU 1.0 floor. Peak JS heap was 111.9 MiB during load, with 0 WASM calls and 0 device errors. I don't have a llama.cpp reference for the 9B, because no Homebrew llama.cpp build with `PTQ1_0` was available. Its checks are a coherent answer, the 4B repack identity and the kernel tests.

### 4. WebGPU 1.0 device floor and streaming loader

```ts
const engine = await loadGguf(url, { deviceLimits: 'floor' });
```

`deviceLimits: 'floor'` requests no limits, so the device gets the spec defaults: 128 MiB per storage binding, 256 MiB per buffer, 8 storage buffers and 16,384 B of workgroup memory. The embedding and output head split into whole row slices (3 slices on Llama-3.2-3B). All five tested models load and decode with 0 Dawn errors, where the v0.2.0 code logged 571 on the 2B `Q2_0`. Across 15,241 WGSL builds the `device-floor` test measures at most 8 storage buffers and 15,616 B of workgroup memory.

Weights now stream through a 16 MiB scratch. Peak JS heap during `loadGguf` fell from 1,063.3 MB to 154.5 MB on the 2B and from 864.4 MB to 137.2 MB on the 4B. I missed my 80 MB target. The header parse and the tokenizer build account for the rest. Caveat: at the floor, greedy tokens match on every model but raw logits differ on three of the five, because 16,384 B of workgroup memory makes attention pick a smaller key block. With the adapter's workgroup size put back, every hash matches. Receipt: [`LANE_A_DEVICE_FLOOR_STREAMING_RECEIPT.md`](../LANE_A_DEVICE_FLOOR_STREAMING_RECEIPT.md).

### 5. Dual adapter hot swap at the floor

One `deviceLimits: 'floor'` engine held the 949.5 MB 4B `PTQ1_0` trunk with two r32 adapters resident (Apply and DOM-PI). Every `setActiveLora` call took at most 0.30 ms across base, Apply and DOM-PI. Restoring the base gave the same token and raw logits SHA-256 as before the swaps, with 0 errors and 0 WASM calls. Decode runs 31.05 tok/s with an adapter against 37.38 for the base, since an active adapter still takes the two pass path. Receipt: [`WAVE2A_47C_HMAGIC_9B_4B_DUAL_RECEIPT.md`](../WAVE2A_47C_HMAGIC_9B_4B_DUAL_RECEIPT.md).

### 6. Native MTP drafting straight from the GGUF (Wave 2B)

`Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf` (prism-ml) stores Qwen3.5's own next token layer after the trunk: `blk.32`, plain `Q8_0`, 128,176,128 bytes. `loadGguf` now loads that layer and `drafter: 'mtp'` drafts with it. You don't need `attachMtp` or a second file. Its 426 trunk tensors are byte identical to the plain `PQ2_0` file, and with drafting off its tokens match the `PQ2_0` and `PTQ1_0` files on 12 of 12 prompts.

```ts
const engine = await loadGguf('https://huggingface.co/prism-ml/Ternary-Bonsai-2-4B-gguf/resolve/main/Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf', { maxContext: 2048 });
for await (const chunk of engine.generate([{ role: 'user', content: 'Fill this form as JSON.' }], { drafter: 'mtp', maxNewTokens: 256 })) console.log(chunk.text);
```

An MPS Python job was running on the M1 the whole time, so every speed number is an in-page interleaved A/B. Over 12 prompts the median paired speedup was 1.345 (geometric mean 1.401), and every MTP output was SHA-256 equal to plain greedy. By category: math 1.766, prose 1.482, JSON 1.382, code 1.348, job application 1.248, RAG 1.200. In v0.3.0 the default drafted one token a round and 0.854 of those drafts landed (in v0.5.0, GGUF MTP adapts K per batch from live acceptance; see above). The draft head reads the first 65,536 rows of the tied embedding, which keeps 95% to 97% of the full vocabulary head's acceptance.

It drafts at the WebGPU floor too: 1.183 median paired, with a 101.1 MB peak JS heap above base during the load. With the 10 module r32 Apply adapter mounted it ran 1.396, still exact. On the portable tiers `drafter: 'mtp'` falls back to plain decode: they have no multi-column verify kernel, so a verify pass there costs about what the draft saves. An acceptance gate turns drafting off for any adapter whose drafts stop landing, then re-probes every 8 requests. Receipt: [`WAVE2B_4B_MTP_RECEIPT.md`](../WAVE2B_4B_MTP_RECEIPT.md).

## What's new in v0.2.0

v0.2.0 adds a direct GGUF path next to the Qwen3.5 g32 path from v0.1.0. Every number below is copied from a committed receipt, and each item lists what it doesn't show. Everything here ran on an Apple M1 in Chrome, plus one Windows RTX 5070 where noted. Nothing was tested on Intel or AMD hardware.

### 1. Direct GGUF v3 loader and tiled prefill GEMM

`Qwen3Engine.loadGguf` reads an unmodified `.gguf` from a URL (HTTP Range), a buffer or a `File`, with no WASM and no conversion step. Weight types: `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `F16`, `F32`. Architectures run live: Qwen3, Llama 3.2, SmolLM2, Qwen2 with attention bias, and Qwen3.5 hybrid DeltaNet. A tiled prefill GEMM cut the 141 token TTFT of Qwen3-0.6B from 1496 ms to 205 ms.

Same Apple M1, same Chrome session, measured in v0.2.0 (December 2026; 64 new greedy tokens, decode tok/s; ours is Q4_K_M, rivals use their own q4f16 files, and Transformers.js Qwen3-0.6B used an older ONNX build replaced in the v0.5.1 race above):

| Model | YouxAI (v0.2.0) | WebLLM 0.2.89 | Transformers.js 4.3.2 |
|---|---:|---:|---:|
| Qwen3-0.6B | 102.4 | 52.8 | 34.5 |
| Llama-3.2-1B | 61.8 | 48.0 | 22.9 |
| SmolLM2-360M | 136.0 | 76.7 | 59.8 |
| Qwen3.5-0.8B | 73.3 | 21.3 | 40.9 |

That is 1.29x to 3.44x WebLLM and 1.79x to 2.97x Transformers.js. On an RTX 5070 (Windows 11, D3D12) Qwen3-0.6B decodes at 338.8 tok/s with a 60 ms TTFT on a 141 token prompt, and Qwen3.5-0.8B at 278.8 tok/s with 68 ms. Text matches llama.cpp Metal on 3 of 3 prompts for four of the five models (Qwen2.5-0.5B matches on 2 of 3, a 0.012 logprob near tie).

Caveats: the quants differ, so this isn't a quality comparison. In v0.2.0, WebLLM reached the first token sooner on three of the four models (see the v0.5.1 race section above for current numbers). No real `IQ4_XS` model file was run, only kernel tests. Receipts: [`UNIVERSAL_GGUF_ENGINE_RECEIPT.md`](../UNIVERSAL_GGUF_ENGINE_RECEIPT.md) and [`SMALL_MODEL_BENCHMARK_MATRIX.md`](../SMALL_MODEL_BENCHMARK_MATRIX.md).

### 2. 1-bit Bonsai-8B (`GGML_TYPE_Q1_0`) and YaRN RoPE in pure WGSL

`Bonsai-8B` has 8.19B parameters in 1.16 GB and runs straight from its GGUF in Chrome with 0 WASM calls. The loader also gained llama.cpp's static YaRN rope scaling, which that file needs.

| Tier | Apple M1 tok/s | RTX 5070 tok/s |
|---|---:|---:|
| fast-sg32-f16 | 31.7 | 112.2 |
| portable-wg-f16 | 24.9 | 110.4 |
| portable-wg-f32 | 21.8 | 78.3 |

Text equals mainline `llama-completion` on 5 of 5 prompts on all three tiers, and the GPU known answer test passes 136 of 136 on both machines. Caveats: that is 40 token raw continuations, not logits, and context was 1024 tokens, so YaRN is unchecked at long positions. No rival engine was run on this model. Receipt: [`BONSAI_8B_WEBGPU_Q1_0_RECEIPT.md`](../BONSAI_8B_WEBGPU_Q1_0_RECEIPT.md).

### 3. Ternary-Bonsai-2-4B (`Q2_0` / `PQ2_0`, 512 point Walsh-Hadamard, unequal head DeltaNet)

The real `Ternary-Bonsai-2-4B-Q2_0.gguf` runs from the file in WGSL. Plain decode is 28.26 tok/s on an Apple M1 in Chrome, against roughly 25 tok/s for stock Metal llama.cpp in a one-off check on the same machine. Output is token exact against `llama-server` on 12 of 12 prompts on all three tiers, the GPU known answer test passes 173 of 173, and there are 0 WASM calls.

The receipt's own speed gate is a KILL, and I'm keeping that in. Decode missed its 38 tok/s pass line. Cold TTFT for a 1,630 token prompt is 11.04 s, and a cached prefix (1,400 reused tokens plus 230 new) takes 1.76 s. The `Q2_0` file was run live. `PQ2_0` decoding is covered by unit tests only, and the smaller `PTQ1_0` file wasn't decoded on the GPU in v0.2.0 (v0.3.0 below does). Receipt: [`BONSAI_2_4B_WEBGPU_GATE05_RECEIPT.md`](../BONSAI_2_4B_WEBGPU_GATE05_RECEIPT.md).

### 4. Three tier portable WGSL router and Windows prefill chunking

The engine picks a kernel tier from the adapter: `fast-sg32-f16` (32 lane subgroups and `shader-f16`, the v0.1.0 kernels, unchanged), `portable-wg-f16` (no subgroup operations at all) and `portable-wg-f32` (core WebGPU 1.0 WGSL, no `enable` lines). On the portable tiers prefill is split into submits of at most 64 tokens by default, so one submit stays well under the Windows 2 s WDDM timeout.

Verified live with no overrides on Apple M1 (Metal), Windows 11 on an RTX 5070 (D3D12) and the SwiftShader CPU adapter, which routed itself to `portable-wg-f32` and produced 6 of 6 tokens identical to the RTX run. Caveats: no real Intel or AMD GPU was available, and `portable-wg-f32` can diverge from the f16 tiers on a near tie (Apply-2B matched on 9 of 10 prompts in the first M1 run). Receipt: [`PORTABLE_WGSL_TIER_RECEIPT.md`](../PORTABLE_WGSL_TIER_RECEIPT.md).

### 5. Live LoRA hot-swap on one frozen trunk

`loadLoraAdapter(id, source)`, `setActiveLora(id | null)`, `unloadLoraAdapter(id)`, `getActiveLora()` and `listLoraAdapters()` keep one quantized trunk on the GPU and switch between small unmerged PEFT adapters (`adapter_config.json` plus `adapter_model.safetensors`, F32, F16 or BF16). The trunk never reloads. The adapter adds `scale * B (A x)` after each targeted matmul, reading the unrotated input, so an adapter trained on unpacked weights works on the Hadamard rotated Bonsai-2 files too.

I ran it live on `Ternary-Bonsai-2-2B-Q2_0.gguf` (546,689,504 bytes) in Chrome on an Apple M1 with llama-server stopped, with a rank 8 and a rank 32 synthetic adapter (15.6 MB and 62.5 MB on the GPU on the f16 tiers). The largest single swap call was 0.1 ms, which is the timer's resolution. After null, r8, r32, null the plain trunk gave the same tokens and the same SHA-256 of the raw logits as the first run on all three tiers, and four identical prefills on `portable-wg-f32` gave one logits hash (a missing workgroupBarrier in the f32 attn256 prologue caused the earlier run to run noise there). The 12 prompts still match `llama-server` token for token on all three tiers, with 0 WASM calls.

It still costs speed while an adapter is active, less than it did. On the fast tier plain decode was 56.89 tok/s, 49.06 with r8 (13.8% slower) and 46.96 with r32 (17.4% slower). The first version of the LoRA kernels measured 46.73 and 40.92 on the same quiet machine (17.6% and 27.8%). A cold 1,630 token prefill takes 4.50 s plain and 5.08 s with r32 (it was 8.85 s with the first kernels). The A and B kernels now tile tokens and ranks, B is stored transposed, and the modules of one matmul input share two dispatches. Adapters are synthetic, so this tests the machinery and says nothing about trained quality. Adapters on DeltaNet layers of a model with fewer key than value heads (Qwen3.5-4B geometry, 16 and 32) now load; that path is checked against a CPU reference in the Node suite, not on a live 4B model. Details and raw numbers: [`LIVE_LORA_HOTSWAP_AND_BONSAI2_2B_RECEIPT.md`](../LIVE_LORA_HOTSWAP_AND_BONSAI2_2B_RECEIPT.md).

Full list of changes: [`CHANGELOG.md`](../CHANGELOG.md).

## Native MTP drafter (Apple M1, Chrome 158)

Qwen3.5-2B ships with a 1-layer multi-token prediction (MTP) head. The engine runs it as the drafter with no training: the head's 15 `mtp.*` tensors are exported to the engine's 4-bit g32 layout in `mtp-q4-hot16k.safetensors` (34,516,792 bytes), and its 16,384-row hot vocabulary head is gathered on the GPU from the tied embedding table the weights already hold. It runs through the engine's own GEMV and attention kernels as one more attention layer with its own KV cache, inside the same GPU-resident draft, verify and accept loop as EAGL1. The verify pass is the shipped kernel, so every token is still a plain greedy argmax.

Same session, same 4 prompts, 3 rounds in fresh headed Chrome 158 profiles on an Apple M1, K=2, GPU-resident 2x2:

| mode | JSON | Math | Code | Prose | mean tok/s | tokens per round | TTFT | SHA-256 = plain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plain greedy | 43.13 | 45.16 | 45.33 | 45.20 | **44.71** | | 226 ms | |
| EAGL1 (trained) | 77.92 | 91.76 | 79.00 | 54.55 | **75.81** | 2.03 | 227 ms | 12 of 12 |
| native MTP, 16K hot head | 88.88 | 98.54 | 91.97 | 66.02 | **86.35** | 2.42 | 239 ms | 12 of 12 |

Native MTP is 1.14x EAGL1 and 1.93x plain here. All 4 plain streams match the Wave 0 hashes. The machine was busy during this run (load average 17.8 at the start and 19.8 at the end, from system indexing and Neural Engine compile jobs), and plain ran at 44.71 tok/s against 47.58 in Wave 0, so compare the rows with each other, not with the Wave 0 table. In the cleaner Lab 48B session the same head measured 91.20 tok/s against 81.07 for EAGL1.

The prompt's MTP KV rows are filled during prefill, chunk by chunk, so prompts of any length up to `maxContext` work. That adds about 6% to time to first token on the scoreboard prompts and about 8% on a 2,566-token prompt. A second live run checked 26 more streams against plain greedy, and all 26 matched by SHA-256:

- a 686-token prompt (2 prefill chunks) and a 2,566-token prompt (6 chunks): MTP 78.72 and 70.55 tok/s, plain 47.77 and 43.57
- a 3-turn Playground chat (prompts of 44, 585 and 1,128 tokens, up to 512 reply tokens each): MTP 70.08, 77.10 and 73.99 tok/s, plain about 44.6
- prefix reuse with `prefixCache` on: a 649-token shared system prompt restored from a snapshot, drafters mixed MTP, plain, MTP on one live state, and a `generateIds` continuation that reuses 768 live tokens

A reused prefix keeps its MTP rows, and the engine recomputes the one row that depends on the next prompt token from a saved boundary row. When it can't prove the reused MTP rows are exact (a snapshot saved by a plain request, for example), that request decodes plain and says why in `lastMtpInfo.fallback`. The output never changes, only the speed. Receipt: [`demo/public/receipts/lane50a-m1-native-mtp-16k.summary.json`](../demo/public/receipts/lane50a-m1-native-mtp-16k.summary.json). The same head on an RTX 5070 is in the section below.

## Same-session engine shootout (Apple M1, Chrome 158)

Qwen3.5-2B on three browser engines, in one session on one Apple M1 (macOS 27.0.1, Chrome 158.0.8127.108). The four prompts from the demo page were rendered to the same chat template string for every engine and checked byte for byte. Greedy decode, 3 rounds per engine, a fresh Chrome profile per round, alternating order. Weights came from a local server, so no number includes network time. The Mac was on battery with Low Power Mode off. Against an earlier same-weights run on AC power, plain YouxAI moved by 0.3%, Transformers.js by 1.1% and WebLLM by 1.9%.

YouxAI runs the zero-LoRA clean base export `qwen3.5-2b-g32-d8-v140k-broad` (GPTQ 4-bit g32 on a broad public corpus, int8 `down_proj`, 140,189 of 248,320 vocabulary rows) with the `qwen35-2b-w19a-bal-v8k.eagl1` drafter at K=2, GPU-resident 2x2. That drafter was warm-started from the older `w12a_v8k` drafter and trained on 1,914,476 tokens generated by the `v140k-broad` target.

| engine | JSON | Math | Code | Prose | mean tok/s | vs Transformers.js | vs WebLLM | TTFT | Chrome RAM peak | runtime JS + WASM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YouxAI WebGPU Turbo (EAGL1) | 86.63 | 95.32 | 83.84 | 57.15 | **80.73** | 3.40x | 5.47x | 224 ms | 2.54 GB | 249 KB |
| YouxAI WebGPU plain | 46.83 | 46.81 | 48.37 | 48.32 | **47.58** | 2.01x | 3.23x | 225 ms | 2.54 GB | 249 KB |
| Transformers.js 4.3.2 (q4f16) | 24.14 | 23.58 | 23.91 | 23.26 | **23.72** | 1.00x | 1.61x | 347 ms | 5.59 GB | 27.6 MB* |
| WebLLM 0.2.89 (q4f16_1) | 14.76 | 14.73 | 14.80 | 14.70 | **14.75** | 0.62x | 1.00x | 449 ms | 3.60 GB | 13.5 MB |

*As served over the network (JS + other runtime + WASM; `runtimeTotalBytes` in the receipt is 27.4 MB).

The 249 KB in the YouxAI rows is the build measured in this session. Bundled on its own at commit `e3c2f7e` (esbuild, minified), the Qwen engine entry `youxai-webgpu/decoder` is 279,793 bytes today, about 280 kB.

Read the two YouxAI rows separately:

- Plain vs plain is the engine comparison: 2.01x Transformers.js and 3.23x WebLLM, with no drafter anywhere.
- Turbo vs plain adds the EAGL1 drafter, which the other two engines don't run here: 1.70x over YouxAI plain, 3.40x Transformers.js, 5.47x WebLLM. The gain depends on the text. It's 2.04x on math and 1.18x on prose.

Output checks on the same runs (each engine's greedy output was identical across all 3 rounds, and every Turbo run had the same token ids as plain, 12 of 12 by SHA-256):

| check | YouxAI | Transformers.js | WebLLM |
|---|---|---|---|
| JSON: 4 people extracted exactly | 4/4 | 4/4 | 4/4 |
| Code: refactor matches the original on 7 inputs | 7/7 | 7/7 | 3/7 |

The code check strips TypeScript with esbuild and runs the refactored function on 7 inputs against the original. The older Wave 14E scorer only strips `: any`, so it scores YouxAI's `): string | null {` answer 0/7; both numbers are in the receipt. Math stops at the 200 token cap before the final sum on every engine.

Some caveats. Each engine runs a different 4-bit build, so outputs differ. Memory is the Chrome process footprint, not GPU memory. One Mac, four prompts.

### How much of the gap is the vocabulary trim

YouxAI keeps 140,189 of Qwen3.5's 248,320 tokens (English, code and Latin script), and the other two engines use the full vocabulary. A smaller vocabulary makes the output layer cheaper. An earlier same-session M1 run with a full 248K-vocabulary export (round-to-nearest head, older drafter) was 9.1% slower plain and 8.2% slower with the drafter than the 140K build, in line with the ~10% byte-arithmetic bound ([research/quant-drift/QUALITY_DIAGNOSIS_SUMMARY.md](../research/quant-drift/QUALITY_DIAGNOSIS_SUMMARY.md)). By byte arithmetic, the embedding and LM head are one tied 4-bit g32 matrix at 1,152 bytes per row (1,024 bytes of weights plus 128 bytes of f16 scales). The 108,131 dropped rows add 124.6 MB of head reads per token. At the roughly 53 GB/s the M1's GEMV kernels stream ([docs/VERIFY_BOTTLENECK_PROFILE.md](VERIFY_BOTTLENECK_PROFILE.md)) that's about 2.35 ms on a 21.0 ms plain step, which costs about 10% of plain decode speed.

| | measured, 140K vocabulary | estimated, full 248K vocabulary |
|---|---:|---:|
| YouxAI plain | 47.58 tok/s | about 42.8 tok/s |
| plain vs Transformers.js | 2.01x | about 1.80x |
| plain vs WebLLM | 3.23x | about 2.90x |
| YouxAI Turbo (2.35 ms added to each verify round) | 80.73 tok/s | about 73.8 tok/s |
| Turbo vs Transformers.js | 3.40x | about 3.11x |
| Turbo vs WebLLM | 5.47x | about 5.00x |

The right column keeps the conservative ~10% byte-arithmetic estimate applied to the Wave 0 run; the earlier same-session full-248K measurement was 9.1% slower plain (44.85 vs 49.35 tok/s) and 8.2% slower with the older drafter (72.91 vs 79.46 tok/s).

Receipt: [`demo/public/receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json`](../demo/public/receipts/wave0-m1-engine-shootout-v140k-broad-w19abal.summary.json). The earlier run with the `w12a_v8k` drafter (76.05 tok/s Turbo, 47.71 plain, AC power) stays at [`demo/public/receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json`](../demo/public/receipts/lane17a-m1-engine-shootout-v140k-broad.summary.json).

### RTX 5070 (Windows 11, Chrome 158)

The same shipped `v140k-broad` weights (zero LoRA) and `mtp-q4-hot16k.safetensors` head also ran on an NVIDIA GeForce RTX 5070 (Windows 11 Pro 10.0.26300, Chrome 158.0.8127.108). Same session, same 4 prompts, 3 rounds in fresh headed Chrome profiles, K=2, GPU-resident 2x2, greedy decode:

| mode | JSON | Math | Code | Prose | mean tok/s | tokens per round | TTFT | SHA-256 = plain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plain greedy | 365.76 | 368.61 | 366.87 | 365.61 | **366.71** | | 36 ms | |
| EAGL1 (trained) | 484.89 | 554.56 | 464.23 | 333.00 | **459.17** | 2.03 | 35 ms | 12 of 12 |
| native MTP, 16K hot head | 537.98 | 604.50 | 535.47 | 405.72 | **520.92** | 2.42 | 54 ms | 12 of 12 |

Native MTP is 1.13x EAGL1 and 1.42x plain on this card. EAGL1 is slower than plain on Prose (333.00 against 365.61 tok/s) and the MTP head is faster (405.72). All 4 plain streams match the Wave 0 hashes and the Apple M1 run above, so the output is the same on NVIDIA D3D12 and Apple Metal. The MTP time to first token is higher mostly because of Prose at 94 ms; the other three prompts took 32 to 45 ms. The same 26 extra streams as on the M1 (two long prompts, a 3-turn chat, prefix reuse) all matched plain by SHA-256. On the 686 and 2,566-token prompts MTP ran 466.15 and 426.17 tok/s, plain 363.01 and 360.01.

On the demo's 10 second GPU probe the RTX 5070 streamed **217.25 GB/s** (2,462 GFLOPS, 256 MiB buffer, 16 of 16 known-answer rows across 3/3 reps). Together with the Apple M1 (51.3 GB/s) that gives the demo two calibration points, so the probe on this card estimates about 521 tok/s Turbo and 367 plain.

Receipts: [`demo/public/receipts/lane50b-rtx5070-native-mtp-16k.summary.json`](../demo/public/receipts/lane50b-rtx5070-native-mtp-16k.summary.json) and [`demo/public/receipts/rtx5070_probe_receipt.json`](../demo/public/receipts/rtx5070_probe_receipt.json). The earlier Wave 0 run on this card with EAGL1 only (480.15 tok/s Turbo, 364.65 plain, NVIDIA driver 610.88, outputs matching the M1 character for character) stays at [`demo/public/receipts/wave0-rtx5070-v140k-broad-w19abal.summary.json`](../demo/public/receipts/wave0-rtx5070-v140k-broad-w19abal.summary.json).

## Multi-model matrix (Nov 15 to 18, plain decode)

The engine also ran 9 models from 5 families on two GPUs: Gemma 4 E2B and E4B, Qwen3 0.6B, 1.7B and 4B, Llama 3.2 1B and 3B, Phi-4-mini and SmolLM3-3B, on an Apple M1 and an RTX 5070, at 256, 1K, 4K and 8K prompt tokens. That's 72 cells. It's plain decode on every side with no drafter, against WebLLM, Transformers.js, wllama, LiteRT-LM and Chrome's Prompt API (Gemini Nano, a different closed model, listed for reference).

| | Apple M1 | RTX 5070 | total |
|---|---:|---:|---:|
| YouxAI fastest decode | 36 of 36 | 35 of 36 | 71 of 72 |
| YouxAI fastest first token | 36 of 36 | 27 of 36 | 63 of 72 |

Correction note (December 24, 2026): WebLLM's RTX 5070 speeds from this sweep are withdrawn.

A rival is faster in 10 places, all on the RTX 5070:

- LiteRT-LM gets the first token out 3.1x to 7.2x sooner on Gemma 4 E2B and E4B, at every length (8 cells). For example, E2B at 8K is 967.7 ms against 6,986.6 ms.
- LiteRT-LM also decodes faster on Gemma 4 E2B at 8K, 119.43 against 115.51 tok/s.
- Transformers.js has the faster first token on SmolLM3-3B at 256, 193.4 against 195.8 ms.

In LiteRT-LM's captured shaders every module runs f16 activations with f16 accumulation. This engine keeps f32 so its tokens stay identical to the transformers reference, so part of that first-token gap is my choice. YouxAI ran all 72 cells with 0 failures and the same token ids in all 6 of its sessions per cell. Rivals returned no number 26 times: Transformers.js 22 (on a dev build of onnxruntime-web), WebLLM 3 and wllama 1. The receipt gives the reason for each one.

Limits of this matrix:

- Builds differ by model. On the 7 decoder models every engine runs a 4-bit build. On Gemma 4, YouxAI runs Google's mixed-precision QAT checkpoints (the E2B mobile checkpoint mixes 2, 4 and 8 bit weights), LiteRT-LM runs Google's `.litertlm` web builds, and the other engines run their own 4-bit builds.
- The sweep ran on a pre-release multi-model branch of this engine (source tree `fb63f799`), before this single-model release split. Weights for 7 of the 9 models aren't hosted yet, so you can't rerun the matrix from this repo today. The Gemma checkpoints are Google's own public files.
- 3 public prompts per length and 32 new tokens per run. Each rival session sits between two YouxAI sessions, and values are medians.

Receipt: [`demo/public/receipts/nov18-multi-model-72cell.summary.json`](../demo/public/receipts/nov18-multi-model-72cell.summary.json).

## Hardware support

The fast tier (`fast-sg32-f16`) requires exact 32-lane WebGPU subgroups (`subgroupMinSize === 32 && subgroupMaxSize === 32`) plus `shader-f16`, verified by a known-answer test at load. Adapters without 32-lane subgroups or `shader-f16` automatically fall back to `portable-wg-f16` or `portable-wg-f32`, which run Qwen3.5 and dense models with no subgroup instructions. On top of the tier check, `v0.5.1` verifies every new coalesced decode (`ggmlQ4FastWgsl`, `ggmlK1Wgsl`, `ggmlKMcWgsl`) and blocked prefill (`ggmlBlkWgsl`) kernel against the `f64` CPU reference on the loaded model's weight types, with short rows at load time, dropping back to the `0.5.0` generic GEMV or `gemm.ts` kernels if any row disagrees. Verified live on Apple M1 (Chrome 159, Edge 159, and desktop macOS Safari 27.0.1) and Windows 11 RTX 5070 Chrome (`v0.5.0` and `v0.5.1`, including full 3-tier self-tests: 534/429/357 GGML and 44/44 LoRA per tier on Chrome, 429/357 GGML and 44/44 LoRA on Safari). Real Intel, AMD, Qualcomm, and ARM Mali GPUs have not been tested on hardware yet, and iOS remains blocked in the demo.

Gemma 4 E2B has subgroup and workgroup versions of every reduction kernel, so it runs on a wider set of adapters (see Requirements below).

## Demo

The [YouxAI Labs playground](https://ar5en1c.github.io/youxai-webgpu/demo/) opens with a 10 second, 0 MB GPU test that works in any WebGPU browser (no subgroups or `shader-f16` required). On supported GPUs it also runs a local Qwen3.5-2B chat and races plain greedy decode against Turbo, checking token-for-token parity with SHA-256 and generating a 2x shareable receipt card. Without a 32-lane subgroup GPU it still runs the 10 second probe and shows the recorded Apple M1 shootout and receipts.

First load is about 1.13 GB with the default MTP drafter, cached in IndexedDB afterwards:

| file | bytes |
|---|---:|
| `model.safetensors` (`qwen3.5-2b-g32-d8-v140k-broad`) | 1,086,869,400 (1.09 GB) |
| `tokenizer.json`, full | 12,807,982 (12.8 MB) |
| `tokenizer.compact.json`, 140K list | 3,948,245 (3.95 MB) |
| `mtp-q4-hot16k.safetensors` native MTP drafter (default) | 34,516,792 (34.5 MB) |
| `qwen35-2b-w19a-bal-v8k.eagl1` EAGL1 drafter (with `?drafter=`) | 27,190,992 (27.2 MB) |

The engine reads `tokenizer.json`; the compact file is exact on the 140K list and can ship under that name.

## How rewind works

The decoder in `src/decoder` targets Llama style and hybrid models such as Qwen3.5-2B, which mixes attention layers with Gated DeltaNet layers. Speculative decoding on a hybrid model needs a way to undo rejected draft tokens in the DeltaNet state, which is a running sum. This runtime leaves the live state untouched during a verify pass, writes candidate states to an 18.9 MB side buffer, and on a partial accept replays only the accepted tokens from a 4.7 MB projection buffer (0.71 ms to commit a full accept, 1.01 to 1.41 ms to replay a partial one on Apple M1; measured on the earlier 64K build, and the kernels are unchanged).

Prior art: rolling back linear-attention state by replaying saved inputs is known datacenter work in 2026, see ReplaySSM (arXiv:2610.13778), SpecLA (arXiv:2607.16673), HybridSpec (arXiv:2611.04055) and TreeWY (arXiv:2608.20961). For GPU-resident speculative decoding in browser WebGPU, Song et al. (arXiv:2610.39761) published prior work on standard Transformers. This repo applies the rewind pattern to a hybrid Gated DeltaNet model in WebGPU. It is not the first rewindable DeltaNet or the first WebGPU speculative decoder.

### GPU-resident rounds

The drafter loop can stay on the GPU. Draft, verify, accept and the DeltaNet commit or replay run as B rounds per submit with one readback per batch, and with depth 2 the next batch is queued before the current one is read. It's off by default:

```ts
engine.generate(messages, { drafter: 'eagle', draft: 2, gpuResident: 2, gpuResidentDepth: 2 });
```

On the earlier 64K vocabulary weights it was +23.6% over the host loop in the same session, and 636 of 636 Qwen3.5 runs with those weights (720 of 720 counting 84 Gemma 4 drafter runs) matched plain greedy decode token for token. The first version used `dispatchWorkgroupsIndirect` for the gated commit, replay and attention grids. It was exact but cost about 7 ms more per round, because Chrome validates every indirect dispatch. The shipped version uses plain dispatches gated by uniform flags. Details and receipts: [docs/GPU_RESIDENT_SPECULATION.md](GPU_RESIDENT_SPECULATION.md).

A per-kernel profile (measured on the earlier 64K build; the kernels are unchanged) puts 92% of each round in the K+1 verify pass. The two biggest pieces are the FFN gate and up GEMV (about 6.4 ms) and the int8 FFN down GEMV (about 5.9 ms), and both already stream weights at about 53 GB/s on a 68.25 GB/s chip. See [docs/VERIFY_BOTTLENECK_PROFILE.md](VERIFY_BOTTLENECK_PROFILE.md).

### Compact tokenizer

A trimmed model doesn't need the full 248K `tokenizer.json`. `scripts/compact-tokenizer-bpe-closure.py` keeps the kept tokens plus the merge-tree ancestors BPE needs to build them, and drops everything else. For the 140K list the file goes from 12,807,982 to 3,948,245 bytes, and `scripts/verify-compact-tokenizer.mjs` found 0 mismatches against the original (140,189 of 140,189 ids decode, 451 of 451 prompts round-trip).

### Why the drafter was retrained on 4-bit features

The drafter only works this well because it was trained on the hidden states of the 4-bit weights the engine actually runs. On CPU, over the same 2,021 positions from 24 public prompts, bf16 and fp32 hidden states agree at 0.9992 cosine and 98.17% argmax. The shipped 4-bit weights (`v140k-broad`) drop to 0.8463 cosine and 83.18% argmax against fp32. An earlier build with a fine-tune merged in (`v64k-w8e`) drops further, to 0.7967 and 77.24%. The 0.8667 figure this README used to quote came from that earlier fine-tuned build on a larger prompt set, not from the shipped weights. On the exact 30 prompts behind the old 0.8667 figure, the shipped weights give 0.9261 cosine and 86.60% argmax against fp32 ([Wave 22D receipt](../research/quant-drift/receipts/w22d-drift-v140k-broad-gpu.json)). On GSM8K (200 problems) and HumanEval (164 problems) in the same PyTorch 4-bit simulator, the shipped weights score 134/200 flex and 87/164 against 136/200 and 88/164 in fp32 ([Wave 22D benchmark receipt](../research/quant-drift/receipts/w22d-scores-gsm8k-humaneval-3way.json); full diagnosis in [research/quant-drift/QUALITY_DIAGNOSIS_SUMMARY.md](../research/quant-drift/QUALITY_DIAGNOSIS_SUMMARY.md)). The same check on Gemma 4 E2B gives 0.9008 cosine for plain 4-bit and 0.4896 for Google's QAT mobile checkpoint. A Gemma drafter trained this way raised offline tau at K=4 from 1.252 to 2.048, but it doesn't speed Gemma up yet: the Gemma verify pass costs about 2x to 3.5x a plain step, so wall clock went down to 0.39x to 0.80x. Scripts and receipts are in [research/quant-drift](../research/quant-drift/README.md).

The MTP head came after EAGL1. It reads the same 4-bit hidden states, but it comes from the Qwen team's full-precision checkpoint, and the engine uses it as exported with no retraining. On the Apple M1 it still drafts better than EAGL1: 2.42 tokens per verify round against 2.03, and 86.35 against 75.81 tok/s in the same session (see the native MTP table above).

| what | where |
|---|---|
| decoder engine, DeltaNet kernels, rewind | `src/decoder/`, `src/decoder/kernels/deltanet.ts` |
| native MTP drafter (file format, KV row tracking, GPU chain) | `src/decoder/mtpModel.ts`, `src/decoder/kernels/mtp.ts`, `src/decoder/engine.ts` (`attachMtp`) |
| live MTP checks in Chrome | `bench/mtp/` |
| EAGL1 format and WGSL drafter | `src/neuralDraft.ts`, `src/draft.ts` |
| weight export and vocabulary trim | `tools/export_g32.py`, `scripts/*.py`, see [tools/README.md](../tools/README.md) |
| drift reproducer and drafter training | `research/quant-drift/` |
| Hugging Face model cards | `docs/hf-cards/` |
| GPU-resident speculation | `src/decoder/kernels/specResident.ts`, `docs/GPU_RESIDENT_SPECULATION.md` |
| tokenizer compaction | `scripts/compact-tokenizer-bpe-closure.py`, `scripts/verify-compact-tokenizer.mjs` |
| offline tests (no GPU, no weights) | `npm test` |

Model files (on Hugging Face, not in git):

| file | bytes | SHA-256 |
|---|---:|---|
| `qwen3.5-2b-g32-d8-v140k-broad/model.safetensors` | 1,086,869,400 | `b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535` |
| `mtp-q4-hot16k.safetensors` (default drafter, native MTP head, model repo) | 34,516,792 | `034563b4ec7dfcc89040cf872722b9231e0f74e39f2b31791c93feb1ff8e6590` |
| `qwen35-2b-w19a-bal-v8k.eagl1` (EAGL1 drafter of the Wave 0 receipts) | 27,190,992 | `a06293c2b03649ee64e758351d952243117b16e9a10f31195751877a33aec624` |
| `qwen35-2b-eagle-w12a-v8k.eagl1` (earlier drafter, same repo) | 27,190,992 | `81eea10cc3c1f8ca9e61036d9536a5f447b57ecd83de2fa3aba085712dc3dca3` |
| `gemma4-e2b-eagle-w13b-v8k.eagl1` | 22,171,328 | `db684b5ff2c3ade37d987a1823946822f38df39695cc286a5674ee3c96becf25` |

## Use it

Install from npm:

```bash
npm install youxai-webgpu
```

Qwen3.5-2B with the native MTP drafter (same options as the MTP table above):

```ts
import { loadDecoder } from 'youxai-webgpu';

const engine = await loadDecoder('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main', { maxContext: 4096 });
await engine.attachMtp('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main/mtp-q4-hot16k.safetensors');
await engine.warmup();

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain cache invalidation in two sentences.' }],
  { maxNewTokens: 128, drafter: 'mtp', draft: 2 },
)) {
  console.log(chunk.text);
}
```

`attachMtp` also takes the file's bytes, so you can check its SHA-256 first. Drafter `'mtp'` always runs GPU-resident (`gpuResident` and `gpuResidentDepth` default to 2 for it).

With the trained EAGL1 drafter (same options as the shootout table below):

```ts
import { loadDecoder, decodeEagleModel } from 'youxai-webgpu';

const engine = await loadDecoder('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-WebGPU/resolve/main', { maxContext: 4096 });
const drafter = new Uint8Array(await (await fetch('https://huggingface.co/Ar5en1c/YouxAI-Qwen3.5-2B-Drafter-EAGL1/resolve/main/qwen35-2b-w19a-bal-v8k.eagl1')).arrayBuffer());
engine.attachEagle(decodeEagleModel(drafter), {
  initialK: 2,
  minK: 2,
  maxK: 2,
  missCooldownThreshold: 1e9,
  cooldownSteps: 0,
  reuseHidden: true,
});
await engine.eagleDrafter?.ready;
await engine.warmup();

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain cache invalidation in two sentences.' }],
  { maxNewTokens: 128, drafter: 'eagle', draft: 2, gpuResident: 2, gpuResidentDepth: 2 },
)) {
  console.log(chunk.text);
}
```

`loadDecoder` also takes a URL to a local copy of the weight folder, which is how the shootout above was served. The decoder API is importable on its own from `youxai-webgpu/decoder`.

Zero-decode scoring with a linear or MLP score head (`linear-score-head-v1` / `mlp-score-head-v1`), such as `YouxAI-Labs/youxai-fit-0.8b-webgpu-q4f16`:

```ts
import { loadDecoder, parseScoreHead } from 'youxai-webgpu';

const base = 'https://huggingface.co/YouxAI-Labs/youxai-fit-0.8b-webgpu-q4f16/resolve/main';
const engine = await loadDecoder(base, { maxContext: 4096, prefillPrecision: 'hmul' });
const head = parseScoreHead(await (await fetch(`${base}/score-head-w11a-B-ridge.json`)).json());
const messages = [
  { role: 'system', content: systemPrompt },
  { role: 'user', content: `Context:\n${candidateProfileAndJobDescription}` },
  { role: 'user', content: scoringPrompt },
];
const scores = await engine.scoreHead(engine.encodePrompt(messages), head, { stopAtLayer: 16 });
```

Gemma 4 E2B:

```ts
import { Gemma4Mobile } from 'youxai-webgpu';

const engine = await Gemma4Mobile.load(null, {
  onProgress: (p) => console.log(p.loaded, p.total),
});

for await (const chunk of engine.generate(
  [{ role: 'user', content: 'Explain cache invalidation in two sentences.' }],
  { maxNewTokens: 128 },
)) {
  console.log(chunk.delta);
}
```

`load(null, ...)` uses `google/gemma-4-E2B-it-qat-mobile-transformers`. Pass a repo id, or a URL, to point it somewhere else.

### Load a GGUF directly

Small dense models also load straight from a standard Hugging Face `.gguf`, no export step and no WASM. The weights stay in their GGML blocks on the GPU.

```ts
import { loadGguf } from 'youxai-webgpu';

const engine = await loadGguf('https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf', { maxContext: 2048 });
for await (const chunk of engine.generate([{ role: 'user', content: 'Say hello.' }], { maxNewTokens: 32 })) console.log(chunk.text);
```

`source` can be a URL (HTTP Range), an `ArrayBuffer`, or a `Blob` / `File`. Supported: dense `llama` (Llama 3.x, SmolLM2), `qwen3` (including YaRN rope scaling), `qwen2` (with attention bias), `phi3` and `smollm3` with byte-level BPE vocabularies, and the hybrid `qwen35`; Q1_0, Q4_0, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, F16 and F32 weights, plus Q2_0, PQ2_0, PTQ1_0, TQ1_0, TQ2_0, Q2_K, Q3_K (experimental), Q4_1, Q5_1 and IQ4_NL. All three kernel tiers run it. Prefill runs a tiled GEMM in 256 token chunks. Measured numbers and limits are in `UNIVERSAL_GGUF_ENGINE_RECEIPT.md`.

### LFM3 and the d1 decision model

`Lfm3Engine` loads Liquid AI's LFM3 2B GGUF files as they are. It covers the text side of LFM3-Omni and the d1 decision model. There's no audio or image input yet.

```ts
import { Lfm3Engine } from 'youxai-webgpu';

const chat = await Lfm3Engine.loadGguf(omniUrl, { maxContext: 4096 });
for await (const t of chat.generateIds(chat.tok.encodePrompt([{ role: 'user', content: 'Name three rivers in Peru.' }]))) console.log(t.text);

const d1 = await Lfm3Engine.loadGguf(d1Url);
const { choice, probabilities } = await d1.decide({
  state: { page: 'Checkout', 'the person said': 'pay with my card' },
  instructions: 'Which control does the person want to use first?',
  options: [{ key: 'e4', description: 'button "Pay with card"' }, { key: 'e5', description: 'link "Back to cart"' }],
});
```

d1 never writes text. It reads the question and the options once, then returns one option and a probability for each.

I checked both Q4_K_M files on an Apple M1 in Chrome 159 against llama.cpp b13598 on the same Mac. LFM3-Omni writes 44 tokens a second, where llama.cpp with Metal does 48. It reads a 537 token prompt in 1.29 s, about 416 tokens a second. llama.cpp is still well ahead there with 563 on a 512 token prompt. On both test prompts the first 48 greedy tokens match llama.cpp's, on all three tiers.

For d1 I used 48 browser commands. It picked the same option as llama.cpp on 47 of them, and the odd one was a near tie (0.347 against 0.350). Both were right on 34 of the 48. The median answer took 1.14 s here and 0.84 s in llama.cpp.

I've only run the 2B Q4_K_M files, and only on that M1. Receipts: [`lfm3_2b_q4km_m1_receipt.json`](../research/receipts/lfm3_2b_q4km_m1_receipt.json) and [`gguf_blocked_gemm_sweep_m1.json`](../research/receipts/gguf_blocked_gemm_sweep_m1.json).

## Gemma 4 E2B notes

The Gemma 4 E2B and E4B speeds in the multi-model matrix above come from the Nov 15 to 18 sweep on a pre-release branch, and LiteRT-LM leads first token on both on the RTX 5070. Older Gemma figures from before that sweep are withdrawn. To measure this build on your own hardware, open the [bench page](https://ar5en1c.github.io/youxai-webgpu/legacy-bench/) and choose **Profile this device**, then **Run benchmark**, and use **Copy result JSON** to save the build, GPU details, generated text and timings. It profiles your GPU first, with no download, and only fetches weights if you ask it to.

```bash
npm install
npm run dev
```

One optimization comes from the model's structure. Gemma 4 E2B computes its KV cache in 15 of its 35 layers and the other 20 only consume it, so during prefill every position except the last needs only the producer half, and the engine skips the rest. The generated tokens don't change. The time this saves hasn't been measured on the current build. vLLM and onnxruntime both ship a version of it.

The Gemma engine was first written inside a private product repository. The source revision it was synced from is recorded in [engine-source.json](../engine-source.json).

## Requirements

Qwen3.5-2B: WebGPU with `shader-f16` and 32-lane subgroups (see Hardware support), about 1.13 GB of download on first run, and about 1.2 GB of GPU memory.

Gemma 4 E2B:

- WebGPU with the `shader-f16` feature. Chrome 121+ or Edge on Windows and macOS; Safari 26+.
- A `maxBufferSize` of 128 MiB or more, which is the WebGPU specification floor, so every conformant adapter qualifies. The per layer embedding table is 1,174,405,120 bytes and no adapter holds that in one buffer: iOS grants exactly 1 GiB and the specification default is 256 MiB. The engine splits the table by vocabulary row and gathers once per slice, so the table's size stops being a limit on which devices can run it (`tableSplit.ts`). At iOS's 1 GiB that is two slices and one extra dispatch per gather. Adapters with room for the whole table allocate it whole and run the plan they always ran.
- About 2 GB of download on first run, cached afterwards, and roughly 3 GB of free memory.

## How it is built

TypeScript and WGSL source under `src/`, with no runtime dependencies. The notes below are about the Gemma engine.

- `plan.ts` builds a forward pass as a list of dispatches before anything touches the GPU, which is what makes the prefill exit a scheduling change rather than a kernel change.
- `kernels/` holds the WGSL. Every reduction kernel exists in a subgroup and a workgroup form, and the engine proves the subgroup path with a known answer self test at load rather than trusting the adapter's feature list.
- `quant.ts` and `safetensors.ts` read Google's `wNa8o8` mobile quantization directly, including the static activation scales, with ranged fetches so nothing downloads twice.

## Why it exists

It was written to replace a vendored third-party engine in a product that promises nothing leaves the machine. That promise is only worth what the code behind it is worth, so the engine was written from scratch, from the published model architectures rather than from anyone else's implementation. See [NOTICE](../NOTICE).

## Provenance

Written as an independent implementation from the published Gemma 4 and Qwen3.5 architectures and config files, the safetensors format, the Hugging Face `transformers` reference (Apache-2.0), and this project's own measurement record. It was written without copying code from any other inference engine.

## Licence

Apache-2.0, see [LICENSE](../LICENSE) and [NOTICE](../NOTICE). The Gemma 4 and Qwen3.5 weights are not in this repository; both are released under Apache-2.0 by their authors.
