# Changelog

## [0.5.7] - 2027-01-02

If you use `prefixCache` and `drafter: 'mtp'` together, please upgrade. In 0.5.3 and 0.5.6 that combination can get the first token of a reply wrong, and you won't see an error.

### Fixed

- A request that saves its prompt and drafts with MTP could open its reply with a token from your own prompt. The rest of the reply then carried on from there. 0.5.3 and 0.5.6 both do this with Qwen3.5 models. 0.4.0 doesn't.

### Who it affects

Saving is on by default once you turn on `prefixCache`, so you can run into this without asking for it. It can happen on the first question, and on later turns of a chat that add ten or more tokens.

Plain decoding is fine, and so is drafting with `savePrefix: false`. Use that if you can't upgrade yet.

### The fix

The first token sits in a small GPU buffer until it's copied out. Getting the draft layer ready for the prompt uses the same buffer. When a request saved its prompt, that step ran before the copy, so the copy picked up a prompt token instead.

0.5.7 does the copy first. It's four lines in `src/decoder/engine.ts`. The GPU runs the same commands as before, in a different order, and no shader changed.

Prompts saved with 0.5.6 still open. If you're coming from 0.5.3, the upgrade notes under 0.5.6 apply to you too.

### Tests

- There's a new Node test, `prefix-mtp-first-token`. It runs the real engine on a fake GPU and checks every reply against plain decoding, with the prompt cold or cached, drafting on or off, and saving on or off. It also tries every prompt length from 8 to 100 tokens, and a chat of four turns. Five of its six checks fail on 0.5.6, and all six pass now.
- I sent the same kinds of requests to 0.5.3 and 0.4.0 on that fake GPU. 0.5.3 has the bug and 0.4.0 doesn't.
- I also ran 0.4.0, 0.5.3, 0.5.6 and 0.5.7 in Chrome on an Apple M1, with Ternary-Bonsai-2-4B. Each got the same six prompts, three first questions and a chat of three turns, and I compared the first 24 tokens with plain decoding. 0.5.3 and 0.5.6 were wrong on all six. 0.4.0 and 0.5.7 matched every time.
- I haven't run 0.5.7 on the RTX 5070, or in Safari or Firefox.

Claude Opus 5.6 found the bug, wrote the fix and the test, and ran the checks.

## [0.5.6] - 2027-01-01

Speculative drafting now pays off in Hindi, Chinese, Japanese, Russian and Arabic, and Qwen3.5 GGUFs split Hindi and Thai text correctly.

0.5.4 and 0.5.5 never went to npm, so this is the upgrade from 0.5.3 and includes their changes.

### Speed

`OCC-4B-IQ4_XS` in Chrome 159, in tokens per second. 0.5.3 couldn't draft with this file at all.

| Suite | GPU | Plain | Drafting | Against plain |
|---|---|---:|---:|---:|
| Multilingual, 10 prompts | Apple M1, `draft: 2` | 21.55 | 31.92 | 1.48x |
| | RTX 5070, `draft: 2` | 168.2 | 192.1 | 1.14x |
| Hinglish, and Chinese with JS | Apple M1, `draft: 2` | 21.19 | 32.88 | 1.55x |
| | RTX 5070, `draft: 2` | 168.0 | 199.9 | 1.19x |
| English and code, 6 prompts | Apple M1, Auto | 20.95 | 37.89 | 1.81x |
| | RTX 5070, `draft: 2` | 167.6 | 227.5 | 1.36x |

Against 0.5.5, a local build, the multilingual suite is 55.8% faster on the M1 and 52.9% faster on the RTX 5070. All 252 test replies on the M1 and all 468 on the RTX 5070 matched plain decoding by SHA-256, and the two GPUs agreed on 18 of 18 prompts.

### New in 0.5.6

- The draft head scores 12,288 token ids that the GPU picks again every round from the main model's own scores. 0.5.5 always scored the first 32,768. This is the default for output tables of 4 bits per weight and up. `ggufMtpRows: 'prefix'` brings the fixed list back, and 2-bit models still use it.
- On Apple GPUs, K-quant and `IQ4_XS` models keep drafting down to 20% accepted. The old bar was 35%. In one session of 18 mixed prompts, 0.5.5 blocked drafting on 16 and 0.5.6 on none, on both GPUs.
- `mtpHead.rows` tells you which list is in use, and `verifyDraftRows` tests the new kernels on your GPU.

### From 0.5.5

- Faster kernels for K-quant and `IQ4_XS` weights, built after profiling every kernel against the M1's memory bandwidth.
- Each layer's Q, K and V weights run in one dispatch where their types match.
- All 576 kernel self-tests pass on the M1 and on the RTX 5070.

### From 0.5.4

- `IQ4_XS` GGUFs can use their built-in MTP draft layer.
- The prefix cache has `pinned`, `tag` and `admit: 'reuse'`, for pages that change. You have to opt in.
- `import('youxai-webgpu')` works from `node_modules` in Node 22.

### Fixed

- GGUFs with the `qwen35` tokenizer had Hindi and Thai words cut at every vowel sign, so Hindi took 1.53x as many tokens as it should. 0.5.3 has this bug. On 30 test texts checked against Hugging Face `tokenizers`, 0.5.5 matched 15 and 0.5.6 matches all 30.

### Upgrading

- On NVIDIA, pass `draft: 2`. Auto is slower for now (184.6 against 192.1 tok/s on the RTX 5070, multilingual suite), because its cost table is out of date.
- Saved prompts from 0.5.3 have to be made again for K-quant and `IQ4_XS` models, because their kernels changed. Saved Hindi or Thai prompts on Qwen3.5 models need it too, because the text now gets different token ids.

### Limits

- Tested in Chrome on one Apple M1 and one RTX 5070, with one model, one quantization and 18 prompts. 0.5.6 hasn't run on AMD or Intel, or in Safari or Firefox.
- The check that runs when a model loads doesn't cover the new draft list shaders. The main model still checks every draft, so a fault there costs speed and can't change the reply. `verifyDraftRows` tests them directly.
- One Japanese prompt only breaks even on the RTX 5070 (1.01x), and an 8-token English reply runs at 0.86x plain there.
- Once the gate trips, it still blocks drafting for the next eight requests.

### Credits

[NanoSpec](https://arxiv.org/abs/2605.26444), [SpecVocab](https://arxiv.org/abs/2602.13836) and [DynaSpec](https://arxiv.org/abs/2510.13847) chose draft vocabularies on the fly before this. OCC-4B is by [occ-ai](https://huggingface.co/occ-ai/OCC-4B-GGUF).

Claude Opus 5.6 wrote the code and ran the RTX 5070 tests, which haven't had a second audit. Gemini 4 Neon audited the M1 run.

## [0.5.4] - 2026-12-30

Faster `IQ4_XS` decoding, package imports that work under Node 22, and prefix cache controls for pages that change.

Speed
- `IQ4_XS` GGUFs can now use their bundled MTP draft layer. On `OCC-4B-IQ4_XS` in Apple M1 Chrome, total tokens over total decode time went from `11.89 tok/s` (`0.5.3`, plain decode) to `24.39 tok/s` with MTP on auto (`2.05x`) and `25.77 tok/s` at `draft: 2` (`2.17x`). Plain decode without MTP went to `14.44 tok/s` (`+21.5%`), so part of the gain is the new kernel. Greedy output matched `0.5.3` on `6/6` prompts.
- Limits on those numbers: one run per setting, one M1, and measured before the last prefix cache fixes, which did not change any kernel. Only the `0.5.4` engine had the prefix cache on. Median time to first token on plain decode went up, from `494.1` to `542.4 ms`.

Added
- A coalesced `IQ4_XS` multi-column kernel for `fast-sg32-f16`, with `verifyCols = 16` for `IQ4_XS` and K-quant hybrid GGUFs.
- `pinned: true` and `tag` on decoder prefix requests, and `PrefixKvCache.canSave()` and `updateSlot()`. A `warm()` that hits an existing slot now applies `pinned` and `tag`.
- `PrefixKvCacheOptions.admit: 'reuse'`, a scan-resistant admission policy.

`pinned: true` and `admit: 'reuse'` are for pages that change, such as scanning many pages against a fixed schema. You have to opt in. The default stays plain LRU, as in `0.5.3`, so unpinned warmed prompts can still be pushed out by many one-off pages. Don't use `admit: 'reuse'` for multi-turn chat: it loses most prompt reuse there.

Fixed
- `main`, `types` and `exports` now point to the built ESM and `.d.ts` files in `dist/pkg/`, so `import('youxai-webgpu')` and `import('youxai-webgpu/decoder')` work from `node_modules` under Node 22.
- In the dense prefix cache, a longer slot that replaces a warmed or reused one keeps its protection.

## [0.5.3] - 2026-12-26

Final release build on `release/0.5.3-final` from `0.5.3-rc.5` (`6b8e4f1`) with zero changes under `src/` (`dist/pkg/index.js` sha256 `c4515b51d432ee1dd8a11d189b783f8f6cb5cff569680e275870f7861e611968`, `dist/pkg/decoder/index.js` sha256 `c84c30f4151d3ecf038208b4c856347a73b434a8447c2504543c8140348ff162`, identical to `0.5.3-rc.5`).

`0.5.0`, `0.5.1`, and `0.5.2` were local development builds and never went to npm, so `0.5.3` is the direct npm upgrade from `0.4.0` and carries all of their changes.

Upgrading from `0.4.0`
- Portable 3-tier WebGPU router and load-time kernel checks: every GGUF model runs across `fast-sg32-f16`, `portable-wg-f16`, and `portable-wg-f32`, with faster `Q4_0`, `Q2_0`, `F32`, and K-quant decode kernels, multi-column K-quant verify (`Q4_K_M` MTP drafting), and blocked prefill GEMM. Every new fast kernel is checked against a CPU reference at load time (`runFastGgmlSelfTest`) and drops back to its older kernel family if anything disagrees, times out, or errors.
- Faster streaming loads and opt-in OPFS caching: GGUF loads stream tensors in file-offset order through pooled 32 MiB Range windows with end-to-end `AbortSignal` cancellation and `cache: 'no-store'` on global `fetch`. Passing `cache: 'opfs'` (off by default) tees downloads into OPFS while loading and opens saved copies with zero network requests on return visits, including after a full browser restart (`SmolLM2-360M` `235.7 ms`, `LFM3-Omni-2B` `543.0 ms`, `Qwen3.5-4B` `1,209 ms` in M1 Chrome; `SmolLM2-360M` `150.0 ms` in M1 Safari 27).
- Gemma 4 E2B IndexedDB cache (`src/cache.ts`): complete Gemma copies saved by `0.4.0` open from IndexedDB online and offline with zero payload bytes fetched (`51/51` runs resumed on Apple M1 Chrome in `3,995 ms`, `28/28` tokens matching `0.5.2`). An unfinished Gemma download from `0.4.0` starts over from byte 0 instead of resuming, because `0.4.0` did not record an `ETag` per run and only pinned the file after finishing; resuming those unlabelled pieces against a changed file could mix two versions. On a server without an `ETag`, a complete saved Gemma copy opens from disk even after the file is replaced.
- Behavior notes when coming from `0.4.0`: saved prompt prefixes from `0.4.0` are refused on `importPrefix` because `kernelBuildHash()` covers the new kernels (rebuild saved prefixes once); custom `ByteSource` implementations receive up to 3 overlapping 32 MiB reads unless `coalesce: false` is passed; and `src/cache.ts` checks mid-download `ETag`/commit changes even with caching off, so a server returning different `ETag` values per machine for the same file will fail instead of mixing responses.
- Live Hugging Face README example check (`research/receipts/v053/v053_m1_hf_readme_example.json`, Hugging Face, one model `Qwen3-0.6B-Q4_K_M`, one Mac Apple M1 Chrome, 0 GPU/console/page errors): Visit 1 downloaded `396,782,604 B` across `16` HTTP requests (`2` HEAD + `14` GET, `0` duplicate ranges, `0` HTTP disk-cache hits) in `13,625.4 ms` (`86.4 ms` first token) and saved `396,705,472 B` to OPFS; after closing and reopening Chrome, Visit 2 opened from OPFS in `363.3 ms` (`70.0 ms` first token, `0` requests, `0 B`), matching the 10-token reply (`"Hello! How can I assist you today?"`).
- Untested limits: saving on Windows, Firefox, Edge, or phones; a real model with an MTP side file and saving on; a really full disk; a closed tab with a real model; and Intel, AMD, Qualcomm, or ARM Mali GPUs. (Real CDN saving with `cache: 'no-store'` has only run against Hugging Face on one model on one Mac.)

## [0.5.3-rc.5] - 2026-12-26 (local candidate)

Local release candidate built on `feat/keep-model` from `0.5.3-rc.4` (`dbd2f12`), closing the `rc.4` Gemma `src/cache.ts` P1 plus P2-1, P2-2, and P2-4 while leaving `src/decoder/` completely unchanged (`dist/pkg/decoder/index.js` keeps exact sha256 `c84c30f4`).

Fixed
- P1 (`src/cache.ts`): when `savedPin === null` and `options.cache.getPin` is present, `loadWeights` now calls `clearScope()` before `ensureCommit()` writes the live pin, so unlabelled markers from an interrupted `0.4.0` download cannot later match a newer pin if the next download also drops partway through. Note: a complete copy that `0.4.0` itself already mixed on a changed third-party repo still opens as it did in `0.4.0` (that cannot happen on the default Google Gemma repo, whose last commit is from July 20, 2026).
- P2-1 & P2-2 (`src/cache.ts`): on servers that expose neither `ETag` nor `X-Repo-Commit`, if a complete saved copy (`wholeCopy`) has a missing or corrupted piece, `fetchPiece` now throws so the next load downloads fresh rather than mixing one new piece into an old copy; and when fetching fresh bytes from a server without `ETag`/commit, `fetchPiece` calls `clearScope()` once after the first new piece arrives so an interrupted download cannot leave a full set of mixed old and new markers behind.
- P2-4 (`README.md`): clarified that the `rc.4` Gemma and RTX 5070 checks are parity checks where `rc.4` ran first on a cold profile before `0.5.2` ran warm, and dropped the warm `0.5.2` times beside them.

Measured local verification (`research/receipts/v053/`, `dist/pkg/index.js` sha256 `c4515b51`, `dist/pkg/decoder/index.js` sha256 `c84c30f4` identical to `rc.4`)
- Offline verification: `typecheck` clean, `build:pkg` 0 bare imports / 0 WASM, 30 of 30 Node suites pass (23 of 23 in `opfs-model-cache`, adding G1, G2, and G4 regression cases), `check:facts` 79 of 79.
- Headless Chrome OPFS + real `v0.4.0` Gemma IndexedDB upgrade suite (`rc5_opfs_cache_browser_verify.json`): 13 of 13 checks pass, including the G1 sequence (real `v0.4.0` partial A -> `rc.5` partial B -> `rc.5` full B -> warm hit B).
- Apple M1 Chrome Gemma 4 E2B (`rc5_m1_gemma_verify.json`, 0 GPU/console/page errors): Visit 1 `7,660.9 ms` (`51/51` fetched), Visit 2 `3,994.9 ms` (`51/51` resumed from IndexedDB, `0` payload bytes fetched), `28/28` exact token and text parity vs `0.5.2` final.

## [0.5.3-rc.4] - 2026-12-26 (local candidate)

Local release candidate built on `feat/keep-model` from `0.5.3-rc.3` (`8884cea`), closing both P1s in `src/cache.ts` plus P2-1 through P2-12 and P2-14 from the `rc.3` cache re-check. `0.5.0`, `0.5.1`, and `0.5.2` were unpublished local builds.

Fixed
- P1-A & P1-B (`src/cache.ts`): added optional `getPin?(repo, revision)` to `WeightStore` (implemented on `WeightCache`), read the stored scope pin before calling `ensureCommit`, normalized `W/` prefixes before comparing pins, accepted legacy `0.4.0` run markers without per-run `etag` when the saved scope pin matches the live `ETag`, allowed complete saved copies (every piece present under one identity) to open when the server hides both `ETag` and `X-Repo-Commit`, and stopped calling `clearRun()` on identity refusal (`markRun` overwrites markers once replacement bytes land). Complete Gemma copies saved by `0.4.0` now open from disk online and offline without re-downloading, and hosts that hide `ETag` reuse saved copies, while unfinished copies still require strict version proof. Note: `src/cache.ts` now also checks mid-download `ETag`/commit drift even when caching is disabled, so a host that serves different `ETag` values per machine for the same file will fail instead of mixing responses.
- P2-1 (`src/decoder/gguf/opfsCache.ts`): `finalize()` now sends a final `HEAD` check before marking a copy complete without a pinned `sha256` (catching mid-download changes when `GET` hides `ETag` and `Last-Modified`), and declines to keep an unverifiable copy if the server never exposes either header and no `sha256` was pinned.
- P2-2, P2-3, P2-4, P2-5, P2-8, P2-9, P2-10 (`src/decoder/gguf/opfsCache.ts`): fresh downloads call `removeEntry(id)` before opening `<id>.gguf` so a crash mid-download cannot leave old metadata next to new bytes; dropped `&& !expectedSha` from the partial resume check; `close()` deletes the partial copy when a resume hits `FILE_CHANGED` on its first request; partial files longer than `meta.size` start over cleanly; `close()` waits for queued `writeChain` tasks before setting `closed = true` and clearing `writePool`; bumped `META_VERSION` to `2` so any mixed copy from `rc.2` cannot open as a hit; `readMeta()` validates `Array.isArray(parsed.ranges)`.
- P2-6 & P2-7 (`src/decoder/engine.ts`, `src/decoder/lfm3/engine.ts`): moved `loadGgufModel(...)` inside the retry `try` block in `Qwen3Engine.loadGguf` so a `FILE_CHANGED` during header parsing restarts cleanly; when `fallbackOnError: true` is set, a second `FILE_CHANGED` now invokes `onCacheError` and retries once with `cache: 'none'`.
- P2-12 (`src/decoder/gguf/load.ts`): `loadGgufModel` and `loadGgufMtpSideLoad` now close `src` on header parse error only when `src !== source`, leaving caller-owned `ByteSource` instances open.
- P2-11 & P2-14 (docs and code comments): updated `README.md`, `CHANGELOG.md`, `docs/OPFS_MODEL_CACHE_DESIGN.md`, `load.ts`, and `opfsCache.ts` with exact Chrome vs Safari build attributions, total wire bytes (`25.4 MB` sent twice across abort + resume) and abrupt-close loss bounds, `Last-Modified` 1-second precision, `sha256` fallback caveat, URL + `revision` cache key, in-place metadata wording, and interior-damage JSDoc notes.

Measured local verification (`research/receipts/v053/`, `dist/pkg/index.js` sha256 `08cc8758`, `dist/pkg/decoder/index.js` sha256 `c84c30f4`)
- Offline verification: `typecheck` clean, `build:pkg` 0 bare imports / 0 WASM, 30 of 30 Node suites pass (22 of 22 in `opfs-model-cache`), `check:facts` 79 of 79.
- Headless Chrome OPFS + real `v0.4.0` Gemma IndexedDB upgrade suite (`rc4_opfs_cache_browser_verify.json`): 13 of 13 checks pass, including saving with real `v0.4.0` package code and opening with `0.5.3-rc.4` online (11/11 from disk, 0 B), offline with `ETag` (11/11), offline without `ETag` (11/11), no-`ETag` server reuse (11/11), and refusing unfinished `0.4.0` partial copies (0 mixed bytes).
- Real Apple M1 hardware checks (`rc4_m1_hardware_verify.json`, 4 of 4 pass, 0 GPU/console/page errors):
  - Chrome Gemma 4 E2B (2.3 GB local HTTP): Visit 1 `8,298.2 ms` (`51/51` fetched), Visit 2 `3,414.2 ms` (`51/51` resumed from IndexedDB, `0` payload bytes fetched), `28/28` exact token and text parity vs `0.5.2` final (`3,255.4 ms`).
  - Chrome `LFM3-Omni-2B-Q4_K_M` (`1.10 GB`, `cache: 'opfs'`): Visit 1 `2,630.2 ms` (`36` reqs), Visit 2 `543.0 ms` (`hit`, `0 B`, `32/32` exact parity).
  - Chrome after full browser restart (`SmolLM2-360M-Q4_0`, `cache: 'opfs'`): Process 1 save `629.6 ms`, full browser exit, Process 2 `235.7 ms` (`hit`, `0 B`, `32/32` exact parity).
  - Safari 27 (`SmolLM2-360M-Q4_0`, `cache: 'opfs'`): Visit 1 `427.0 ms`, Visit 2 `150.0 ms` (`hit`, `0 B`, `32/32` exact parity vs Chrome); `AGXAccelerator` returned to baseline at 30 s (`-47.7 MiB` `In use`, `+53.9 MiB` `Alloc`, `com.apple.WebKit.GPU` `22M / 0B CMPRS`).
- Windows 11 NVIDIA RTX 5070 Chrome default-load check (`rc4_rtx5070_default_verify.json`, `cache: 'none'`, 0 GPU/console/page errors): `SmolLM2-360M-Q4_0` (`681.9 ms` cold) and `Qwen3.5-4B-Q4_K_M` (`3,475.4 ms` cold) both matched `0.5.2` final (`1d8278d5`) across `32/32` greedy tokens.

## [0.5.3-rc.3] - 2026-12-26 (local candidate)

Local release candidate built on `feat/keep-model` from `0.5.3-rc.2` (`ea355ac`), addressing all P0 and P1 findings plus P2-1, P2-2, P2-3, P2-7, P2-8, P2-9, and P2-10 from the Opus audit, and fixing the Gemma `WeightStore` ETag resume path in `src/cache.ts`. `0.5.0`, `0.5.1`, and `0.5.2` were unpublished local builds.

Fixed
- P0-1 (`src/decoder/gguf/opfsCache.ts`): partial OPFS entries now resume only when the server proves it is the same file (matching normalized `ETag` ignoring `W/`, or matching `Last-Modified` when `ETag` is hidden) or when the caller pinned `sha256`. Without proof, the download restarts from byte 0 so two same-size versions cannot be mixed.
- P1-1 (`src/decoder/gguf/reader.ts`, `opfsCache.ts`, `errors.ts`, `engine.ts`, `lfm3/engine.ts`): `httpRangeSource(..., { sameFile: true })` checks size, normalized `ETag` (ignoring `W/`), and `Last-Modified` (when `ETag` is absent) across every Range response, throwing `EngineError('FILE_CHANGED')` on drift. `opfsCache` refuses to commit mixed bytes and deletes the partial entry on `close()`; `Qwen3Engine.loadGguf` and `Lfm3Engine.loadGguf` destroy the `GPUDevice` (freeing already-uploaded GPU weights) and restart once cleanly before surfacing `FILE_CHANGED` on a second failure.
- P1-2, P1-7, P2-2, P2-7, P2-9, P2-10 (docs and comments): corrected `opfsCache.ts`, `README.md`, `CHANGELOG.md`, and `docs/OPFS_MODEL_CACHE_DESIGN.md` so cache-hit checks accurately state size + stored `sha256` metadata + three 64 KiB JS SHA-256 samples (not full re-hash), `300 Mbit/s` first-visit tee notes the `1,170.2 vs 385.7 ms` first token (`+816 ms` load + first token), dropped the broken `4.48 GB` counter figure and unpublished `39%` Safari claim, fixed the Safari halfway tab-close count from `1 of 4` to `1 of 6`, noted `revalidate: true` checks `Last-Modified`, noted `keep_model_m1_chrome.json` omits the unaudited WebLLM section, and noted second-visit times were measured minutes after saving in the same session.
- P1-3 (`opfsCache.ts`): worker `SyncAccessHandle.write()` now checks `written === m.byteLength` (and the main-thread wrapper checks `res.written === byteLength`), throwing `QuotaExceededError` / `STORAGE_QUOTA` on short writes so incomplete writes are never marked complete.
- P1-4 (`opfsCache.ts`): tee writes flush and checkpoint partial `<id>.meta.json` after the first chunk and every 256 MiB (capturing `chunkLen` before transferring the `ArrayBuffer` to the worker), `listCachedModels()` and `deleteCachedModel()` surface and delete orphan `.gguf` files with no metadata, and teeing disables itself when total file size is unknown (`HEAD` failed and `Content-Range` not exposed).
- P1-5 & P2-3 (`opfsCache.ts`): storage access blocks (such as `SecurityError` in sandboxed iframes or restricted private windows) fall back automatically to plain uncached HTTP (`cacheStatus: 'none'`). Added opt-in `fallbackOnError?: boolean` and `onCacheError?: (err: unknown) => void` on `OpfsCacheOptions` so quota or OPFS write/finalize errors can also clean up and finish loading over HTTP.
- P1-6 (`load.ts`, `opfsCache.ts`, `engine.ts`, `index.ts`): added `ggufMtpCache` and `resolveMtpCacheOption()`, stripping trunk `sha256` from `ggufMtpSource` unless `ggufMtpCache` is passed explicitly.
- P2-1 & P2-8 (`opfsCache.ts`, `engine.ts`, `lfm3/engine.ts`): fresh OPFS entries open and truncate `<id>.gguf` lazily on the first successful HTTP chunk so an offline or failed replacement leaves an existing complete cached copy intact; `loadGguf` skips `finalize()`/`close()` on caller-owned custom `ByteSource` instances.
- Gemma `WeightStore` (`src/cache.ts`): reproduced the partial-resume mix bug on floating `'main'` (3 runs of A + 8 runs of B pinned as B permanently); fixed in `0.5.3` by recording normalized `etag` in `RunMarker`, running `ensureCommit` before `fetchRuns`, refusing markers whose commit or ETag does not match the live file, and rejecting mid-download ETag/commit changes.

Measured local verification (`research/receipts/v053/`, `dist/pkg/decoder/index.js` sha256 `3cb100c4`, 0 console/page errors)
- Real Apple M1 Chrome `Qwen3.5-4B-Q4_K_M` save, abort, resume, and second visit (`rc3_4b_resume_m1.json`, paired against `0.5.2` final `1d8278d5`): partial abort saved `1,286,037,824 B` (`1,226.5 MiB`); resume fetched `1,548,937,216 B` for `1,548,937,216 B` missing (`0` extra bytes, `47` requests, `5,016.3 ms`, `594.7 MiB` peak RSS, `32/32` exact vs `0.5.2`); second-visit OPFS hit loaded in `1,209.1 ms` (`312.4 ms` first token, `549.7 MiB` peak RSS, `0` network bytes, `32/32` exact vs `0.5.2`).
- Headless Chrome OPFS browser suite (`scripts/verify-opfs-cache-browser.mjs`, `rc3_opfs_cache_browser_verify.json`): 11 of 11 checks pass across all 4 server cases of P0-1, P1-1 mid-download change, P1-2 damaged sample vs interior check, P1-3 short write, P1-4 real tab close + orphan `.gguf` + unknown size, P1-5 real sandboxed iframe `SecurityError` fallback, P2-1 offline preservation, and P2-3 `fallbackOnError`.
- Offline verification: `typecheck` clean, `build:pkg` 0 bare imports / 0 WASM, 30 of 30 Node suites pass (20 of 20 in `opfs-model-cache`, including `src/cache.ts` Gemma ETag resume regression), `check:facts` 79 of 79.

## [0.5.3-rc.2] - 2026-12-26 (local candidate)

Local release candidate built on `feat/keep-model` from `0.5.3-rc.1` (`7f1ded0`). `0.5.0`, `0.5.1`, and `0.5.2` were unpublished local builds.

Changed
- Default global `fetch` requests in `httpRangeSource` (both `read()` and `readInto()` in `src/decoder/gguf/reader.ts`) and `openOpfsCachedSource` (`HEAD` and Range requests in `src/decoder/gguf/opfsCache.ts`) to `cache: 'no-store'` so Chrome's HTTP disk cache does not restart concurrent 32 MiB Range requests on self-hosted or local servers. Added `cache?: RequestCache` to `httpRangeSource` and `fetchCache?: RequestCache` to `GgufLoadOptions` (forwarded through `Qwen3Engine.loadGguf` and `Lfm3Engine.loadGguf`); any caller-supplied `fetch` or explicit `cache`/`fetchCache` setting always wins.
- Added offline test 13 in `sdk/tests/opfs-model-cache.node.ts` verifying `cache: 'no-store'` on global `fetch` Range and OPFS requests and confirming caller `fetch` and explicit `cache`/`fetchCache` overrides win.
- Fixed `streamRange` in `scripts/bench-opfs-tee-peakmem.mjs` to destroy `fs.ReadStream` and stop counting `netBytes` when an HTTP response closes early.

Note on earlier local load races
- Earlier local load races (`0.5.2` and `0.5.3-rc.1`) ran without `cache: 'no-store'` on Chrome Range requests, causing Chrome's HTTP cache to issue duplicate Range requests against the local server (73 to 79 duplicate 32 MiB requests out of 85 on a 4B file; Hugging Face was unaffected). Some rival engines in those local races may have hit the same behavior. All earlier numbers and receipts stay unchanged; future load races will run clean on `0.5.3-rc.2`.

Measured local verification (`opfs_tee_peakmem_rc2_m1.json`, `dist/pkg/decoder/index.js` sha256 `7ac7df9b`, Apple M1 Chrome, 1 unthrottled round, 0 console/page errors, 32-token greedy output exact)
- `Qwen3.5-4B-Q4_K_M`: `cache: 'none'` sent `87` Range requests (`2,705.2 MiB`, down from `131..140` requests in `rc.1`; the `rc.1` byte total was inflated by an unclosed stream counter), `572.6 MiB` peak renderer RSS, `14,114.5 ms` cold-page-cache load (`910.6 ms` first token); first-visit `cache: 'opfs'` tee sent `87` Range requests (`2,703.6 MiB`, exact 1x file size), `561.3 MiB` peak renderer RSS (`-11.3 MiB` vs `none`), `11,388.8 ms` load (`1,021.5 ms` first token); second-visit OPFS hit loaded in `1,550.4 ms` (`442.2 MiB`, `347.6 ms` first token, `0` network bytes).
- Offline verification: `typecheck` clean, `build:pkg` 0 bare imports / 0 WASM, 30 of 30 Node suites pass (13 of 13 in `opfs-model-cache`), `check:facts` 79 of 79.

## [0.5.3-rc.1] - 2026-12-26 (local candidate)

Local release candidate built on `feat/keep-model` from `0.5.2` (`9a81cca`). `0.5.0`, `0.5.1`, and `0.5.2` were unpublished local builds.

Added
- Opt-in OPFS GGUF model cache (`src/decoder/gguf/opfsCache.ts`, off by default via `cache: 'none'`). Passing `cache: 'opfs'` or `OpfsCacheOptions` to `loadGguf()` (`Qwen3Engine` and `Lfm3Engine`, including `ggufMtpSource` URLs) tees HTTP Range reads to OPFS (`youxai-gguf-cache/<id>.gguf` and `<id>.meta.json`) during first load and serves subsequent visits from OPFS with zero network requests.
- Resumable interval tracking (`mergeRanges`, `missingRanges`, `isRangeCovered`, `coveredBytes`) with misaligned-window splitting so a resumed download fetches zero duplicate bytes, plus pre-use verification (size, 3 x 64 KiB SHA-256 structural fingerprint, optional full `sha256`, optional `ETag`/`Content-Length` `revalidate`), Web Locks two-tab coordination (`shared` for parallel hits, `exclusive` for downloads with `AbortSignal`), `STORAGE_QUOTA` `EngineError` checks, and exported helpers `listCachedModels()`, `deleteCachedModel()`, and `requestPersistentStorage()`.
- Inline Dedicated Worker `FileSystemSyncAccessHandle` OPFS read/write backend (`readMode: 'auto'` defaults to `'worker'`, falling back automatically to pooled `getFile()` / `createWritable()` when Workers or `SyncAccessHandle` are unavailable).
- Pooled BYOB `readInto()` support on `blobSource()` (`src/decoder/gguf/reader.ts`) so `Blob`, `File`, and OPFS `getFile()` reuse `coalescingReader`'s pooled buffers instead of allocating a new 32 MiB `ArrayBuffer` per window.
- Capped tee write queue (`teeMaxPendingBytes = 32 MiB`, `teeMaxWrites = 2`) with an inlined single-microtask backpressure loop and eviction of smaller pooled header buffers when larger streaming windows arrive.
- Offline Node test suite `sdk/tests/opfs-model-cache.node.ts` (12 tests covering SHA-256, range algebra, pooled `blobSource.readInto`, tee + 0-fetch hit, resume, misaligned resume, corruption/ETag/SHA-256, quota + `deleteCachedModel` + opt-in `persist`, two-tab Web Locks, Tab-1 failure resume, 1-buffer recycling under concurrent prefetch after small header reads, and abort during tee backpressure).
- Design document `docs/OPFS_MODEL_CACHE_DESIGN.md` and measurement scripts `scripts/bench-opfs-tee-peakmem.mjs`, `scripts/bench-safari-agx-mem.mjs`, and `scripts/bench-safari-gpu-mem.mjs`.

Measured local verification (`research/receipts/v053/`, Apple M1 only, 0 console/page errors)
- Capped tee peak memory and speed on Apple M1 Chrome (`opfs_tee_peakmem_m1.json`, `dist/pkg/decoder/index.js` sha256 `4f229f8d`, 32-token greedy output exact across all runs):
  - `Qwen3.5-4B-Q4_K_M`, unthrottled local HTTP (2 alternating AB/BA rounds): peak renderer RSS `587.3 MiB` median (`597.9, 576.6`) for first-visit tee vs `575.8 MiB` (`591.4, 560.1`) for `cache: 'none'` (`+11.5 MiB`, down from `+648.7 MiB` before the tee cap); median `loadMs` `11,872.8 ms` (`11,644.4, 12,101.3`) vs `12,123.3 ms` (`7,631.0, 16,615.6`); cold first-token time after unthrottled first-visit tee was `1,004.9..1,050.4 ms` vs `359.8..603.7 ms` for `cache: 'none'`; second-visit OPFS hit `1,316.2 ms` median (`479.5..515.1 MiB`, cold first token `314.9..335.3 ms`, 0 network bytes).
  - `Qwen3.5-4B-Q4_K_M`, throttled `300 Mbit/s + 20 ms RTT` (1 paired run): `cache: 'none'` `28,336.1 ms` (`385.7 ms` first token, `562.8 MiB`) vs first-visit tee `28,367.7 ms` (`+31.6 ms` load, `1,170.2 ms` first token, `+816 ms` load + first token; `562.6 MiB`, `-0.2 MiB`), second-visit OPFS hit `1,286.0 ms` (`523.7 MiB`, 0 network bytes).
  - `SmolLM2-360M-Q4_0`, unthrottled local HTTP (1 run each): `none` `926.0 ms` (`401.3 MiB`), tee `728.5 ms` (`468.2 MiB`), OPFS hit `213.0 ms` (`326.5 MiB`, 0 network bytes).
- Earlier `feat/keep-model` M1 runs (before the tee-queue cap):
  - Chrome (`keep_model_m1_chrome.json`, `8c603cae`, repo copy omits the unaudited WebLLM section): `SmolLM2-360M` OPFS hit `218.5 ms` (worker) vs `283.5 ms` (`getFile`, `getFile` ran first); `Qwen3.5-4B` OPFS hit `1,208.5 ms` (worker) vs `1,884.5 ms` (`getFile`); two concurrent tabs shared one download with exact token parity (`235.3 MB` sent for a `229.7 MB` file; note the abort-and-resume test in that older receipt predated `ed77dd0`'s misaligned-range fix and re-fetched `60.2 MB`, superseded by `rc3_4b_resume_m1.json` above with `0` extra bytes).
  - Safari 27 (`keep_model_m1_open_reruns.json`, `9f0e6515`): `SmolLM2-360M` OPFS worker hit `144..149 ms`, `Qwen3.5-4B` OPFS worker hit `1,993..2,149 ms`, 32/32 exact token parity vs Chrome on both models.
- Safari `AGXAccelerator` GPU memory audit (`safari_agx_mem_check.json`, `safari_agx_pagehide_and_webllm.json`): gauge proof passed (`+487.3 MiB` `In use` on `SmolLM2-360M`, `+2,710.1 MiB` on `Qwen3.5-4B`). Completed loads, mid-load aborts, and mid-load `STORAGE_QUOTA` errors returned to baseline after tab close.
- Open Safari items (not solved): (1) the Dec 24 idle 15 GB `CMPRS` spike in `com.apple.WebKit.GPU` remains unexplained because none of the controlled `AGXAccelerator` runs repeated it; (2) in 1 of 6 runs that closed a Safari tab halfway through a `Qwen3.5-4B` load, about 1.3 GB stayed in `AGXAccelerator` `Alloc system memory` 30 s after tab close (the other 5 returned to baseline within 5 s with or without `pagehide -> device.destroy()`).
- Offline verification: `typecheck` clean, `build:pkg` 0 bare imports / 0 WASM, 30 of 30 Node suites pass (including 12 of 12 in `opfs-model-cache`), `check:facts` 79 of 79.
- Not yet tested on Windows RTX 5070, Edge, Firefox, phones, or Intel/AMD/Qualcomm/Mali GPUs.

## [0.5.2] - 2026-12-24 (unpublished local build)

0.5.0, 0.5.1, and 0.5.2 never went to npm, so these numbers compare local builds on my own machines. The npm version before 0.5.3 was 0.4.0, and I haven't measured these builds against it. Built from `0.5.2-rc.2` (`af1bde4`) with zero changes under `src/` (`src/` git tree `6f209184c304283fe3379a76cb1c83c4b757b6b8`, `dist/pkg/decoder/index.js` sha256 `1d8278d5ce0e8f67f04b0d87c025089def6ae265a2d9e7a14d94e0328ff469a0`).

Added
- File-offset-ordered GGUF tensor streaming (`preloadSequential` in `Qwen3Engine` and offset-sorted `readView` streaming in `Lfm3Engine`) with pooled BYOB HTTP prefetch windows (`coalescingReader` using `prefetch + 1` reusable `Uint8Array` buffers via `src.readInto()`, defaulting to 32 MiB x 3 and capping to 8 MiB x 1 when `navigator.deviceMemory <= 4` or `deviceLimits: 'floor'`; note `blobSource` has no `readInto` so the pooled memory saving covers HTTP Range loads, and Safari/Firefox do not expose `navigator.deviceMemory`, so iPhones and Firefox get the default 32 MiB x 3 window up to 128 MiB; never measured on a phone). Reduces HTTP Range requests per small model from 163-336 down to 8-26 while dropping peak `Qwen3.5-4B` HTTP-load renderer RSS by 206.6 MiB below `0.5.1` (`812.2 -> 605.6 MiB`, 2 runs each).
- End-to-end `AbortSignal` propagation across `loadGguf` (`Qwen3Engine` and `Lfm3Engine`), `httpRangeSource`, `parseGguf`, and `coalescingReader`: aborting or calling `dispose()` cancels active and queued prefetch fetches immediately (including post-`await` re-checks for non-abortable `Blob`/OPFS reads), and a server answering `200 OK` without HTTP Range support has its response stream cancelled instead of downloading the file (`SmolLM2-360M` rejected in 2.2 ms after 64 KiB).
- Word-copy `Uint32Array`/`Uint16Array` block repacking loops in `repackInto` (`src/decoder/gguf/dequant.ts`) for 18->20 B (`Q4_0`, `Q1_0`, `Q2_0`, `IQ4_NL`), `Q5_0`, `Q8_0`, `PQ2_0`, `Q6_K`, and `Q3_K`, plus synchronous buffered GGUF header parsing with inline 1/2-byte UTF-8 decode and direct `Map` tokenizer setup.
- Longest-row `K` probe in `verifyFastGgmlKernels()` (`Qwen3Engine`; `Lfm3Engine` still checks short rows only): runs one `C = 1` known-answer check at the largest model `K` for each active fast decode kernel (`Q4_0`, `Q2_0` Split-K and wide-row, `F32`, and K-quants).
- Discrete-GPU `Q2_0`/`PQ2_0` `C = 1` decode kernels (`ggmlQ2SplitKWgsl` Split-K `wg=128 R=8` for `rows <= 2560, K >= 2560` and `ggmlQ2McWgsl` `q2FastC1` `wg=32 R=8` for `rows > 2560`) and coalesced `vec4<f32>` Split-K `GGML.F32` `C = 1` GEMV (`ggmlF32FastWgsl` for DeltaNet `ssm_beta`/`ssm_alpha`), plus 1-barrier subgroup-32 Walsh-Hadamard (`hadamard512SgWgsl` via `subgroupShuffleXor` for `block = 512`, `bitDiff = 0` vs the 10-barrier portable kernel) and 1-barrier `subgroupAdd` reduction in `CAST_F16_WGSL` on `fast-sg32-f16` (portable tiers keep their zero-subgroup paths unchanged). Every new fast kernel is probed at load time (`q4Ok`, `q2Ok`, `f32Ok`, `kOk`, `blkOk`, `whtSgOk`, `normSgOk` in `runFastGgmlSelfTest`, across both `loadGguf()` and g32 `load()`) unless you set `skipSelfTest: true` on Apple or NVIDIA, with per-family fallback flags (`fastQ4`, `fastQ2`, `fastF32`, `fastK`, `fastBlk`, `fastWhtSg`, `fastNormSg`) included in `kernelBuildHash()`.
- NVIDIA default `decodeDepth = 3` outside JSON mask mode (`engine.ts`), honoring `decodeDepth` 3 and 4 on the first `generateIds()` call.

Upgrade notes and behavior changes
- Saved prompt prefixes from older versions will be refused on `importPrefix` because `kernelBuildHash()` now covers the new kernel flags. Build saved prefixes again after upgrading.
- Custom `ByteSource` implementations now receive up to 3 overlapping 32 MiB reads by default. Pass `coalesce: false` if your custom `ByteSource` cannot handle parallel reads.
- JSON mode with `suppressEosInJson` can end one token earlier than `0.5.1`, because `submitStep()` now runs after `setMask()` once the JSON object closes.

Fixed
- Plain decode early-stop and `readRing` safety: expanded `readRing` to 8 slots (`>= 2 x maxDecodeDepth`), drained `pending` inside `try/finally` with per-promise `.catch(() => 0)` before clearing `this.generating = false`, moved `submitStep()` after `yield` and stop-condition checks (`jsonClosed`, `loopCut`, `eos`, `length`) so early stops submit at most `depth - 1` wasted steps (2 at `depth = 3`), and restored `this.pos = this.cached.length` on dense models in outer `finally`.
- `Lfm3Engine.loadWeights` now sorts tensors by ascending `absOffset` and streams with `readView` instead of reading in layer order, and `Lfm3Engine.loadGguf` checks `opts.signal` after `openDevice`, `loadWeights`, and `verifyFastGgmlKernels`.
- `Qwen3Engine.loadWeights` (g32 safetensors) now rejects unsupported `embed_bits !== '4'` and mismatched `embed.qweight` / untied `lm_head.qweight` byte sizes instead of failing silently.
- `preloadSequential` skips unsupported GGML types and destroys any unused preloaded weight buffers after load finishes; `coalescingReader.recycle` caps the buffer pool at `< prefetch + 1`.

Measured local verification (0 GPU errors in the paired tests; 0 page errors; committed receipts and scripts under `research/receipts/v052/`)
- Apple M1 Chrome and Safari (`dist/pkg/decoder/index.js` sha256 `1d8278d5`, local HTTP `127.0.0.1` server, 4 alternating rounds directly paired against `0.5.1`):
  - Full kernel self-tests (`rc2_052_m1_chrome_selftest.json`, `rc2_052_m1_safari_selftest.json`, `allPass = true`, 0 console/page errors): Chrome `534/429/357` GGML + `44/44` LoRA + `84/84` `fastLoadProbe` (`q4/q2/f32/k/blk/whtSg/normSg` all passing); Safari `429/357` GGML + `44/44` LoRA + `6/6` `fastLoadProbe`.
  - 32/32 exact token parity vs `0.5.1` (`128/128` tokens, `firstDiff = -1`, 0 GPU errors) and same writing speed as `0.5.1` give or take 2.5%:
    - 8 small models x 2 prompts (`rc2_052_m1_small_16pairs_ab.json`, includes `Q4_K_M` on M1 only): `Q4_0` load `2.24x to 2.60x` faster (`SmolLM2-360M` `1,246 -> 480 ms`, `Qwen3-0.6B` `1,878 -> 780 ms`, `Qwen3.5-0.8B` `2,442 -> 1,089 ms`, `Llama-3.2-1B` `2,965 -> 1,289 ms`), `Q4_K_M` load `1.50x to 2.06x` faster (`603..1,332 ms`), decode `-1.5%` to `+2.4%` (all 16 ranges overlap).
    - `Ternary-Bonsai-2-4B-Q2_0` (`rc2_052_m1_bonsai4b_plain_ab.json`, `rc2_052_m1_bonsai4b_mtp_ab.json`): plain load `5,296 -> 1,797 ms` (`2.95x`), TPS `36.0..36.2 -> 36.2..36.7` (`+0.5% to +1.8%`); MTP load `5,446 -> 1,877 ms` (`2.90x`), TPS `53.4..67.0 -> 54.0..67.1` (`+0.2% to +1.4%`), acceptance identical (`1.63 / 2.38 / 1.27 / 1.41`).
    - `Qwen3.5-4B-Q4_K_M` (`rc2_052_m1_qwen35_4b_plain_ab.json`, `rc2_052_m1_qwen35_4b_mtp_ab.json`): plain load `5,373 -> 3,774 ms` (`1.42x`), TPS `18.4..18.5 -> 18.5..18.6` (`+0.3% to +0.6%`); MTP load `5,351 -> 4,019 ms` (`1.33x`), TPS `24.4..30.0 -> 24.4..30.0` (`-0.1% to +0.3%`), acceptance identical (`1.61 / 1.91 / 1.36 / 1.77`).
  - `Qwen3.5-4B` peak HTTP-load memory (`rc2_052_m1_qwen35_4b_peakmem.json`, 2 runs each): `0.5.1` `812.2 MiB` renderer RSS (`8,861 ms`) -> `0.5.2` `32 MiB x 3` `605.6 MiB` (`-206.6 MiB`, `6,302 ms`) and `8 MiB x 1` `657.4 MiB` (`-154.8 MiB`, `7,467 ms`).
  - Live Chrome checks (`rc2_052_m1_extras.json`): early-stop (`break` after 1, 2, 3 tokens) immediate restart matched cold runs on `SmolLM2-360M` and `Qwen3.5-0.8B` at `decodeDepth` 2 and 3; `Lfm3Engine` loaded `LFM3-Omni-2B-Q4_K_M.gguf` (1.10 GB) in `1,563 ms` at `1.0039x` file bytes (36 HTTP requests); g32 `load()` rejected an `embed_bits: 8` checkpoint cleanly and loaded 4-bit `apex-qwen3-1.7b-v2.1-g32` in `1,638 ms` with `fastNormSg = verified` and exact token parity vs `0.5.1`.
- Windows 11 NVIDIA RTX 5070 Chrome (`dist/pkg/decoder/index.js` sha256 `1d8278d5`, local HTTP `127.0.0.1` server, 4 alternating rounds directly paired against `0.5.1`; 0 GPU errors and 0 page errors across all runs; custom local-server pages log 1 `/favicon.ico` 404 console error, selftest logs 0):
  - Full 3-tier self-test (`rc2_052_rtx5070_selftest.json`, `allPass = true`, 0 console/page errors): `534/429/357` GGML + `44/44` LoRA + `84/84` `fastLoadProbe` (`q4/q2/f32/k/blk/whtSg/normSg` all passing).
  - 24/24 exact token and text parity vs `0.5.1` (`128/128` tokens; also 24/24 identical to Apple M1 on the 24 shared tests; small `Q4_K_M` files did not run on the PC with `0.5.2`):
    - 4 small `Q4_0` models (`rc2_052_rtx5070_small_q4_ab.json`, `decodeDepth = 3` default with stop-before-submit vs `0.5.1` `decodeDepth = 2`, 4 rounds x 3 trials): `SmolLM2-360M` `410.9 -> 466.1` (`+13.4%`) / `405.2 -> 467.5` (`+15.4%`), load `1,265 -> 434 ms` (`2.92x`); `Qwen3-0.6B` `435.8 -> 501.4` (`+15.1%`) / `422.2 -> 494.0` (`+17.0%`), load `1,789 -> 689 ms` (`2.60x`); `Qwen3.5-0.8B` `443.8 -> 508.0` (`+14.5%`) / `431.8 -> 499.7` (`+15.7%`), load `2,276 -> 849 ms` (`2.68x`); `Llama-3.2-1B` `390.3 -> 415.0` (`+6.3%`) / `387.5 -> 413.0` (`+6.6%`), load `2,496 -> 1,016 ms` (`2.46x`).
    - `Ternary-Bonsai-2-4B-Q2_0` plain (`rc2_052_rtx5070_bonsai4b_plain_ab.json`): `210.3..210.9 -> 234.0..234.8 tok/s` (`+11.2% to +11.5%`), load `4,226 -> 1,353 ms` (`3.12x`).
    - `Ternary-Bonsai-2-4B-Q2_0` MTP (`rc2_052_rtx5070_bonsai4b_mtp_ab.json`): `241.0..274.4 -> 242.0..276.3 tok/s` (`+0.4% to +1.6%`), load `4,428 -> 1,462 ms` (`3.03x`).
    - `Qwen3.5-4B-Q4_K_M` plain (`rc2_052_rtx5070_qwen35_4b_plain_ab.json`): `145.7..146.6 -> 146.5..147.2 tok/s` (json base runs dipped to `141.4..146.3`), load `4,716 -> 2,673 ms` (`1.76x`).
    - `Qwen3.5-4B-Q4_K_M` MTP (`rc2_052_rtx5070_qwen35_4b_mtp_ab.json`): `187.8..237.7 -> 188.0..237.4 tok/s` (`-0.1% to +0.6%`), load `4,713 -> 2,654 ms` (`1.78x`).
  - Early-stop restart and warm load (`rc2_052_rtx5070_extras.json`): `allEarlyStopPass = true` (50 cycles each on `Qwen3.5-0.8B` hybrid at default/2/3/4 with 5/5 aborts, 50 cycles on `SmolLM2-360M` dense, 15 cycles on `Bonsai-4B` MTP, 0 mismatches, 0 GPU errors); warm load round `428.0 / 672.9 / 860.0 / 1,017.5 ms`.
- Development-build load races, network checks, and Safari small-model runs (note: in both load races `ours` and `wllama` read from a local HTTP server on the same machine with wllama's cache off, while `WebLLM` and `Transformers.js` read from Chrome's cache; `loadGguf` does not save GGUF files to disk; `Transformers.js` Qwen3 0.6B used an outdated ONNX repo and is excluded):
  - Apple M1 (`0413e41`, `loadfast_m1_4engine_load_race.json`, 6 rotated warm rounds): `ours` warm `loadMs` `478 / 793 / 1,023 / 1,312 ms` and `load + 1st token` `502 / 823 / 1,056 / 1,348 ms` (overlaps `wllama` on `qwen3-0.6b` and both `wllama` and `WebLLM` on `llama-3.2-1b`). Real-network checks (`loadfast_m1_real_network.json`, 1 run each, coalescing on vs off): `1.31x` on ~85 Mbit/s, `1.25x` on ~40 Mbit/s, live Hugging Face `SmolLM2-360M` in `7,744 ms` (8 HTTP 206 requests). Desktop Safari M1 (`loadfast_m1_safari_small.json`, `0413e41`): 4 small `Q4_0` models loaded in `318..1,053 ms`, 8/8 exact vs Chrome `0.5.1`.
  - RTX 5070 (`9072d3f`, `smollm2-360m` on `739438d`, `rtx5070_4engine_load_race.json`, 3 rotated warm rounds): `ours` warm `loadMs` `578 ms` (`smollm2-360m`, `WebLLM` faster at `517 ms`), `655 ms` (`qwen3-0.6b`, `wllama` `879 ms`, `WebLLM` `871 ms`), `811 ms` (`qwen3.5-0.8b`, `wllama` `1,061 ms`, `WebLLM` `1,090 ms`), `987 ms` (`llama-3.2-1b`, `wllama` `1,169 ms`, `WebLLM` `1,267 ms`).
- Nothing in `0.5.2` has run on real Intel, AMD, Qualcomm, or ARM Mali hardware yet.

## [0.5.1] - 2026-12-24 (local, awaiting approval)

Final local release build on `release/0.5.1-final` from `0.5.1-rc.3` (`bd3a71a`). Zero files under `src/` changed and `dist/pkg/` JavaScript is byte-identical to `0.5.1-rc.3` (`dist/pkg/decoder/index.js` `sha256: ed5c0a03fda89a2159cacb772aa7a6b1f5d92f6376f4ce23a2e0ad1a1a76a7d7`, chunk `chunk-BFOAFG3E.js`). Note that `0.5.0` was never published to npm (`latest` on npm is `0.4.0`), so all comparisons against `0.5.0` below compare two local builds.

- Committed all 21 `rc2_*`, `rc3_*`, and `diag_*` receipts plus the December 24 big-model race receipts (`m1_051rc3_big/race_big.json`, `rtx5070_051rc2_big/race_big.json`) under `research/receipts/v051/`, stripped of personal paths, usernames, hostnames, and LAN addresses.
- Updated `README.md` with the audited December 24 M1 and RTX 5070 race numbers and limits, short-row load-probe scope, readback-only 5 s timeout caveat, 258 generated shader parity count, `534/429/357` self-test counts, and `v0.2.0` table date and version label.

## [0.5.1-rc.3] - 2026-12-24 (local, not released)

Local release candidate built on `feat/051-rc3` from `0.5.1-rc.2` (`8a2fb12`). Zero generation-path WGSL kernels changed from `rc.2`: `scripts/verify-rc3-wgsl-parity.mjs` confirms all 258 generated shaders checked across `Qwen3.5-4B-Q4_K_M`, `Ternary-Bonsai-2-4B-Q2_0`, and `Llama-3.2-1B-Q4_K_M` on both Apple M1 and NVIDIA RTX 5070 profiles are byte-identical (`research/receipts/v051/rc3_wgsl_parity_vs_rc2.json`, 0 source diff bytes in `src/decoder/gguf/wgsl.ts`, `gemmBlk.ts`, `gemm.ts`, `hadamard.ts`, and `src/decoder/kernels/`), so all `rc.2` decode and TTFT speed numbers carry forward unchanged.

Changed
- Batched the load-time fast-kernel check (`runFastGgmlSelfTest`): pipelines compile in parallel via `createComputePipelineAsync`, shared per-`(type, K)` inputs and CPU references are built once, each active kernel family (`q4`, `k`, `blk`) submits one command buffer with its own error scope (1 to 2 submits on real models), and all families share one packed `mapAsync` readback. Redundant large-`K` duplicates and unused matrix modes (`store` vs `add`, `head` prefill `blk`) are skipped while keeping exact warp-tail (`Q4_0`) and super-block parity (`K`-quants).
- Expanded load-time fast-kernel probe coverage to include K-quant column widths `C = 3` and `C = 6`, grouped `col0 > 0` (`C = 7` via `q2McGroups`), and the `f32`-output `swiglu` blocked prefill variant (`out16 = false`, also added to `verifyGgmlKernels`).
- Added a 5,000 ms readback timeout (`timeoutMs`) to `runFastGgmlSelfTest` (covering readback only, not shader compilation) so a timed-out readback marks active families failed and drops them back to `0.5.0` kernels.
- Aligned `Lfm3Engine` with `Qwen3Engine`: `Lfm3Options` now accepts `skipSelfTest` (forwarded to `openDevice()` and disabling unverified fast kernels on untested vendors), and `Lfm3Engine.blk` guards `device.limits?.maxComputeWorkgroupStorageSize ?? 16384`.
- Recorded `adapterInfo.fastLoadProbeMs` on load and tightened `rc.2` doc wording below (`candEntrySha256` vs tarball hash stamping, and `prefill KL = 0` for step-0 logits only).

Measured local verification (`rc.3`, 4-round alternating `ABC/CBA` load time vs `0.5.0` and `rc.2`, 0 errors)
- Cold `loadMs` cost of the batched load-time probe (`rc3_m1_loadms.json`, `rc3_rtx5070_loadms.json`, `entrySha256: ed5c0a03`):
  - Apple M1 Chrome: `Qwen3.5-4B-Q4_K_M` dropped from `+866.9 ms` (`rc.2`) to `+58.3 ms` over `0.5.0` (`4,875.4 -> 4,933.6 ms`, `fastLoadProbeMs: 58.5 ms`); `Ternary-Bonsai-2-4B-Q2_0` `+297.2 -> +15.9 ms` (`probe: 18.9 ms`); `Llama-3.2-1B-Q4_K_M` `+641.4 -> +72.7 ms` (`probe: 56.5 ms`); `Qwen3.5-0.8B-Q4_0` `+152.4 -> -26.8 ms` (`probe: 24.3 ms`).
  - Windows 11 NVIDIA RTX 5070 Chrome: `Qwen3.5-4B-Q4_K_M` dropped from `+1,175.1 ms` (`rc.2`) to `+225.8 ms` over `0.5.0` (`4,585.4 -> 4,811.1 ms`, `fastLoadProbeMs: 117.1 ms`, saving `949.3 ms`); `Ternary-Bonsai-2-4B-Q2_0` `+16.7 -> -2.1 ms` (`probe: 0 ms`, blocked GEMM stays off on NVIDIA); `Llama-3.2-1B-Q4_K_M` `+757.6 -> +43.0 ms` (`probe: 86.8 ms`); `Qwen3.5-0.8B-Q4_0` `+636.1 -> +79.8 ms` (`probe: 67.9 ms`).
- Full kernel self-tests (`verify-selftest-tiers.mjs`, now including `out16 = false` `ggmlBlkWgsl` and `C = 3, 6, col0 > 0` `fastProbe`, 0 errors): Apple M1 Chrome `534/429/357` GGML + `44/44` LoRA (`rc3_m1_chrome_selftest.json`), Apple M1 Desktop Safari 27.0.1 `429/357` GGML + `44/44` LoRA (`rc3_m1_safari_selftest.json`), and Windows 11 RTX 5070 Chrome `534/429/357` GGML + `44/44` LoRA (`rc3_rtx5070_selftest.json`).
- Offline verification: 29 of 29 Node suites pass (including new batched submit/readback count, per-family error isolation, timeout fallback, `C = 3/6/col0 > 0`, `out16 = false`, and `Lfm3Engine` tests), `typecheck` clean, `build:pkg` 0 bare imports / 0 WASM, `check:facts` 79 of 79.

## [0.5.1-rc.2] - 2026-12-24 (local, not released)

Local release candidate built on `feat/051-rc2` from `release/0.5.1` (`ff5ce2c`). All benchmark numbers below come from balanced 4-round alternating (`AB, BA, AB, BA`) local runs directly paired against the packed `0.5.0` tarball (`sha256: 273b2b4c`), with 128 generated tokens per prompt, `llama-server` stopped on Apple M1, `basePkgSha256` (`273b2b4c`) plus `candPkgVersion` (`0.5.1-rc.2`) and `candEntrySha256` (`d9bef3a8`, while `candPkgSha256` was left `null` before packing) stamped in every receipt, and 0 GPU, console, or page errors. These are local measurements awaiting a second audit and final race runs before any public release.

Added
- Coalesced multi-column K-quant GEMV (`ggmlKMcWgsl` for `Q4_K`, `Q5_K`, `Q6_K`, `C = 2..16` split by `q2McGroups`, using `R = 1` for wide `swiglu` at `C > 6`) and `verifyCols = 16` GPU-resident MTP drafting on `Q4_K_M` trunks (previously gated to plain decode in `0.5.0`).
- Coalesced single-column decode kernels on `fast-sg32-f16`: `ggmlK1Wgsl` (16 lanes per block, 2 super-blocks per warp, `R = 2, wg = 128`) for `Q4_K` and `Q5_K`, `ggmlKMcWgsl` (`R = 2, wg = 128`) for `Q6_K`, and `ggmlQ4FastWgsl` (4 lanes per block, 8 blocks per warp, zero-point folded, `R = 4, wg = 64`) for `Q4_0` on non-Apple GPUs (Apple Silicon keeps the generic `Q4_0` kernel to avoid small-K tail losses on SmolLM2-360M).
- Register-blocked GGUF prefill GEMM (`ggmlBlkWgsl`) in `Qwen3Engine` and `Lfm3Engine` for K-quant and 2-bit blocks (`Q4_K`, `Q5_K`, `Q6_K`, `Q2_0`, `PQ2_0`, `PTQ1_0`) on non-NVIDIA `f16` GPUs (`Q4_0` and NVIDIA GPUs stay on `gemm.ts`).
- Load-time fast-kernel known-answer check (`runFastGgmlSelfTest`) wired into `Qwen3Engine.loadGguf()` and `Lfm3Engine.loadGguf()` across `fast-sg32-f16` and `portable-wg-f16`. Checks the exact fast decode (`Q4_0`, `Q4_K`/`Q5_K`/`Q6_K` at `C = 1, 2, 4, 5`) and blocked prefill (`ggmlBlkPlan(68)` covering full, short, `tok0 = 64` split, and mixed `swiglu` pairs) kernels the loaded model dispatches over 19 rows against the `f64` CPU reference, falling back automatically to the `0.5.0` generic GEMV (`fastQ4 = false`, `fastK = false`, `verifyCols = 8`) or `gemm.ts` (`fastBlk = false`) on any bad row, NaN, or GPU error. Untested GPU families (Intel, AMD, Qualcomm, ARM Mali) keep new fast kernels only when this load-time check passes, and turn them off if `skipSelfTest` is set.
- Expanded `verifyGgmlKernels` to test `ggmlBlkWgsl` (full, short, `tok0 > 0` split, and mixed pairs `Q4_K+Q6_K`, `Q4_K+Q5_K`, `Q2_0+PQ2_0`, `PTQ1_0+PQ2_0`) on both `f16` tiers and `ggmlKMcWgsl` at `C = 2, 3, 5, 6, 7, 8, 16` plus grouped `col0 > 0` on `fast-sg32-f16`.
- Live RTX 5070 calibration of `mtpDeviceProfile` for NVIDIA GPUs (`MTP_AUTO_MAX_NVIDIA = 4`, `defaultDraft = 2`, `MTP_ROUND_COST_NVIDIA = [1.54, 1.82, 2.02, 2.39]`, measured on `Qwen3.5-4B-Q4_K_M` against a 6.845 ms plain step), using regex adapter matching (`isNvidiaAdapter`, `isAppleAdapter`) across all vendor checks.

Fixed
- Deferred MTP prompt-end fill and early-stop lifecycle: `encodeMtpChunk` uses a single-pass GEMM over idle trunk scratch buffers, and `generateIds` defers `encodeMtpPromptEnd` past token 0 when no prefix snapshot is pending. If the caller stops at token 0 (`break`, `.return()`, `jsonClosed`, `loopCut`, EOS, or `maxNewTokens: 1`), the inner `finally` block completes `encodeMtpPromptEnd` and `mtpTrack.promptFilled(promptIds)` without submitting speculative batches, keeping live prefix reuse and `saveCurrentPrefix()` MTP snapshots valid. Aborts (`gen.throw()`) and prefill errors still skip the fill and invalidate `mtpTrack`. When `gB > 0` drains queued overshoot tokens on a token-1 stop, outer `finally` now preserves `cached` up to `pos` so live prefix reuse and `saveCurrentPrefix()` stay aligned. `reset()` and `prefillHidden()` (`scoreHead`) now invalidate `mtpTrack` cleanly. Verified in offline unit tests (all early-stop, abort, reuse, snapshot, `importPrefix`, `scoreHead`, and `generateMany` paths) and 10 of 10 checks live on M1 Chrome (`rc2_m1_defer_mtp_live.json`).
- Shared `ggmlGemvOpts()` across `gemvGgml()`, `precompile()`, and `kernelBuildHash()` so `fastQ4` and `fastK` match across all three paths (avoiding cold `Q4_0` pipeline misses on Apple Silicon), and added mixed `type + type2` `swiglu` pairs to `precompile()` and `kernelBuildHash()`.
- `loadGguf` KV buffer allocation with opt-in `kvQuant: 'q8_0'` now sizes each layer buffer for `q8_0` bytes instead of `f16` (`q8_0` KV stays opt-in and off by default).

Measured local verification and balanced 4-round A/B summary (128 generated tokens per prompt, `AB, BA, AB, BA`)
- Full kernel self-tests (`verify-selftest-tiers.mjs`, 0 errors on every browser):
  - Apple M1 Chrome (`rc2_m1_chrome_selftest.json`): `fast-sg32-f16` 524/524 GGML (`blk=62`, `kmcMC=103`, `maxRel=5.58e-4`), `portable-wg-f16` 419/419 (`blk=62`, `maxRel=5.58e-4`), `portable-wg-f32` 357/357 (`maxRel=7.68e-7`), plus 44/44 LoRA and passing `runFastGgmlSelfTest` (43/43 fast, 4/4 portable-f16) per tier.
  - Apple M1 Desktop Safari 27.0.1 (`rc2_m1_safari_selftest.json`): `portable-wg-f16` 419/419 GGML (`blk=62`, `maxRel=5.58e-4`), `portable-wg-f32` 357/357 (`maxRel=1.33e-6`), plus 44/44 LoRA and 4/4 `runFastGgmlSelfTest` on `portable-wg-f16`.
  - Windows 11 NVIDIA RTX 5070 Chrome (`rc2_rtx5070_selftest.json`): `fast-sg32-f16` 524/524 GGML (`maxRel=5.58e-4`), `portable-wg-f16` 419/419 (`maxRel=5.58e-4`), `portable-wg-f32` 357/357 (`maxRel=7.68e-7`), plus 44/44 LoRA and passing `runFastGgmlSelfTest` (43/43 fast, 4/4 portable-f16) per tier.
- RTX 5070 Chrome (`Qwen3.5-4B-Q4_K_M`, 4 prompts, directly paired vs `0.5.0`): plain decode `64.10..64.19 -> 144.08..145.64 tok/s` (`2.245x` to `2.272x`, TTFT `-0.6%` to `-3.0%`, 4/4 exact, `rc2_rtx5070_qwen35_4b_plain_ab.json`); MTP auto-K `1..4` directly paired vs `0.5.0` plain reached `188.00` (prose), `210.07` (reasoning), `228.97` (code), and `238.07` (json) tok/s (`2.933x` to `3.710x`, TTFT `-2.4%` to `+0.0%`, 4/4 exact, `rc2_rtx5070_qwen35_4b_mtp_vs_050_ab.json`).
- RTX 5070 Chrome (`Ternary-Bonsai-2-4B-Q2_0`, 4 prompts, `0.5.0` MTP vs `0.5.1-rc.2` MTP, `rc2_rtx5070_bonsai4b_mtp_vs_050_ab.json`): `227.03..272.94 -> 240.51..274.30 tok/s` (`+0.5%` json, `+2.6%` reasoning, `+3.7%` code, `+5.9%` prose; TTFT `-3.3%` to `-5.4%`, 4/4 exact).
- RTX 5070 Chrome (5 small models, `prompts.json` short and long, 128/128 tokens, step-0 logit quality recorded, `rc2_rtx5070_small_q4_ab.json`): `SmolLM2-360M` `Q4_0` `383.5 -> 410.7` (`+7.1%`) / `380.3 -> 403.0` (`+6.0%`), `Qwen3-0.6B` `Q4_0` `319.5 -> 440.5` (`+37.9%`) / `315.2 -> 430.3` (`+36.5%`), `Qwen3.5-0.8B` `Q4_0` `283.6 -> 447.3` (`+57.7%`) / `280.8 -> 438.5` (`+56.1%`), `Llama-3.2-1B` `Q4_0` `219.2 -> 389.1` (`+77.5%`) / `218.3 -> 384.6` (`+76.2%`), all 8 of 8 exact (`prefill KL = 0`, step-0 logits only). `Llama-3.2-1B-Q4_K_M`: `208.7 -> 376.6` (`+80.4%`) short and `208.3 -> 375.6` (`+80.3%`) long (`long` 128/128 exact, `prefill KL = 0` on step 0). On `short`, the coalesced K-quant `f32` reduction order (16/32 lanes per super-block vs 1 lane per 32-weight unit in `0.5.0`, which cannot match `0.5.0`'s strided reduction tree without giving back the `1.80x` to `2.27x` K-quant speedup) shifts logits by `RMSE = 0.001277` (`KL = 1.19e-6 nats`), flipping a `0.001266` tie at step 33 (`" light"` `17.4108` vs `" deep"` `17.4096`, `diag_rtx_llama1b_q4km.json`).
- Apple M1 Chrome (`Qwen3.5-4B-Q4_K_M`, 4 prompts, directly paired vs `0.5.0`): plain TTFT `-19.2%` to `-21.9%` (`884.5 -> 690.7 ms` code, `1307.7..1311.3 -> 1056.8..1059.7 ms` rest) and decode `16.35..16.48 -> 18.47..18.51 tok/s` (`+12.1%` to `+13.1%`, 4/4 exact, `rc2_m1_qwen35_4b_plain_ab.json`); MTP auto-K `1..3` directly paired vs `0.5.0` plain reached `24.37` (prose), `27.38` (code), `28.76` (reasoning), and `30.08` (json) tok/s (`1.482x` to `1.828x`, TTFT `-18.7%` to `-21.9%`, 4/4 exact, `rc2_m1_qwen35_4b_mtp_vs_050_ab.json`); MTP vs `0.5.1-rc.2` plain TTFT delta stayed between `-0.4%` and `+0.8%` (4/4 exact, `rc2_m1_qwen35_4b_mtp_vs_plain_ab.json`).
- Apple M1 Chrome (`Ternary-Bonsai-2-4B-Q2_0`, 4 prompts, `0.5.0` MTP vs `0.5.1-rc.2` MTP, `rc2_m1_bonsai4b_mtp_vs_050_ab.json`): TTFT `-14.8%` to `-18.3%` (`801.5 -> 655.1 ms` code, `1198.5..1205.6 -> 1012.1..1022.8 ms` rest), decode `58.36 -> 59.43` (`+1.8%` code), `55.93 -> 55.43` (`-0.9%` reasoning), `54.16 -> 53.58` (`-1.1%` prose), and `73.87 -> 67.09` (`-9.2%` json, where `f16` GEMM staging in `encodeMtpChunk` flipped 3 draft tokens from `2.76` to `2.38` accepted per pass; total wall time stayed flat at `2,915 ms` vs `2,925 ms`), 4/4 exact.
- Apple M1 Chrome (5 small models, `prompts.json` short and long, 128/128 tokens, `rc2_m1_small_q4_ab.json`): all 10 of 10 exact against `0.5.0` (including `Llama-3.2-1B-Q4_K_M` `short`, `diag_m1_llama1b_q4km.json`), `Q4_0` models within `-0.5%` to `+2.2%` of `0.5.0`, and `Llama-3.2-1B-Q4_K_M` TTFT `-8.6%` to `-9.9%` with decode `+1.6%` to `+3.0%`.
- Cross-GPU parity (`0.5.1-rc.2` M1 vs RTX 5070): 21 of 22 model/prompt pairs matched token-for-token (128 of 128); the 1 difference is the `Llama-3.2-1B-Q4_K_M` `short` step-33 tie (`0.001266` margin).
- Offline verification: 29 of 29 Node test suites pass, `typecheck` clean, `build:pkg` 0 bare imports / 0 WASM, `check:facts` 79 of 79. Nothing in `0.5.1-rc.2` has run on real Intel, AMD, Qualcomm, or ARM Mali hardware yet.

## [0.5.0] - 2026-12-23 (local, not released)

Every `0.5.0` number below comes from a committed receipt with `llama-server` stopped and clean working tree recorded inside the JSON (`src/` and `dist/` are byte-identical to `0.5.0-rc.3` at `3aaddf2`). Runs re-executed on code commit `3aaddf2`: `research/receipts/v050_rc3_mtp_leftover_parity.json` (65, 66, 67, 68, 129, and 130-token MTP vs plain and vs `0.4.0` parity), `research/receipts/v050_rc3_fit_ab.json` (3-round Chrome + Safari `fit-0.8b` A/B and full 372/357/357 self-tests, including Safari `pageErrors`), and `research/receipts/v050/rc3_m1_mtp_parity12.json` (12-prompt 4B MTP vs plain SHA-256 parity). No WGSL kernel and no normal decode path changed between `0d08462` (`rc.2`) and `3aaddf2` (`rc.3`) (only the MTP loop's error clean-up changed), so the 3-round 12-prompt MTP speed suite (`rc2_m1_part1.json` through `rc2_m1_part6.json`), the small-model decode parity A/B (`v050_final_ab.json`), and the live E1 tight-context + 11-noop EOS run (`v050_mtp_eos_verify.json`) carry forward from `0d08462` and are labelled as such below. Pre-merge `feat/any-gpu` browser/adapter checks are cited separately from `any_gpu_coverage_after.json`, `any_gpu_before_swiftshader.json`, and `any_gpu_linux_swiftshader.json`.

Added
- Liquid LFM3 support (`Lfm3Engine`, `readLfm3Config`, `decisionPrompt`, `decisionAnswer`, merged since `0.4.0`): runs LFM3-Omni text trunks and the d1 decision model from GGUF on WebGPU.
- Cross-GPU tier self-test cascade (`runTierSelfTest`, `isSubgroupSizeSupported`). On load, the engine requires exact 32-lane subgroups (`subgroupMinSize === 32 && subgroupMaxSize === 32`, rejecting variable-width ranges such as Intel `8..32` and AMD `32..64`) and runs a known-answer kernel check before trusting any tier, cascading `fast-sg32-f16 -> portable-wg-f16 -> portable-wg-f32`.
- Plain-sentence `EngineError` types (`src/decoder/errors.ts`) covering missing WebGPU, missing adapter, device loss, out of memory, buffer and workgroup limits, self-test failures, NaN outputs, GPU timeouts, context overflow, and unsupported models or quants.
- IEEE 754 NaN guards (`ARGMAX_NAN_SENTINEL`, `assertFiniteFloat32`) across plain decode, `prefill()`, `verifyDraftTokens` (prompt lookup and EAGLE), GPU-resident MTP and EAGLE batches (stopping the batch on sentinel in `specAcceptWgsl` and preserving `NAN_OUTPUT` in `finally` without masking it behind queued-batch cleanup), `runPass`, and `generateMany`.
- Per-step GPU readback timeout (`gpuTimeoutMs` in `EngineOptions`): defaults to 60,000 ms for a single step and scales automatically with prompt length on prefill, `prefillHidden`, and `scoreHead` (1,000 ms per extra token on portable tiers, 150 ms on fast tier) so long prefills on slow GPUs do not time out prematurely. Setting `gpuTimeoutMs: 0` disables the timeout.
- Timed GPU submit splitting (`DEFAULT_MAX_SUBMIT_MS = 150`, `maxSubmitMs`, `planPrefillSubmits`, `engine.speed`, `precompile()`) on both dense and hybrid (Qwen3.5) models across all three tiers, including `fast-sg32-f16`. Even before `warmup()` runs, the fast tier applies a conservative layer-only budget (`4,096` token-layers per submit) so un-warmed prefills stay under Windows' 2-second GPU reset limit. When a GPU clears one layer per full chunk, cuts land strictly between layers and outputs stay bit-identical; on a GPU too slow for one layer of a full chunk, `planPrefillSubmits` shrinks the chunk size (which can change floating-point rounding order). On M1 at `3aaddf2`, longest single submit across `fit-0.8b` stayed at or below 158.2 ms (Chrome) and 138 ms (Safari).
- Row-by-row ternary verify kernel (`ggmlQ2McWgsl` for `Q2_0`, `PQ2_0`, `PTQ1_0`) and multi-column `Q4_0` drafter kernel (`ggmlQ4McWgsl`). Scales apply once per 16-weight word and passes wider than 6 columns split into groups (`q2McGroups`). On Apple M1 (`Ternary-Bonsai-2-4B-PTQ1_0` + `Q4_0` MTP side-load, 12 prompts x 3 rounds, 128 tokens, `rc2_m1_part1.json` through `rc2_m1_part6.json` on `0d08462`), automatic K averages 56.89 tok/s against 49.66 tok/s on `e9d56d4` K = 1 (1.165x median paired) and 36.97 tok/s on `0d08462` plain decode (1.551x median paired; 1.617x against `e9d56d4` plain at 36.67 tok/s), 12 of 12 SHA-256 identical across all 8 arms and 3 rounds with 0 errors. Re-verified 12 of 12 SHA-256 parity on `3aaddf2` (`rc3_m1_mtp_parity12.json`, 1 round, 58.23 tok/s auto vs 38.40 tok/s plain, 0 console/page/WASM/device errors).
- Adaptive per-batch MTP draft count (`MtpAutoDraft`) and per-device draft profile (`mtpDeviceProfile`): defaults to K = 2 (auto range 1 to 3) on Apple M1 and general GPUs, and conservatively defaults to K = 1 (auto range 1 to 2) on NVIDIA GPUs until live RTX 5070 measurements calibrate higher K. Explicit `draft` (1 to 4) always stays fixed when requested. Acceptance gate drops to 0.35 (`GGUF_MTP_MIN_ACC`).
- Empty-round EOS state preservation (`specSlots.VPREP`, `delta-prep-guard`, and `EOS >= 2` guard on `spec-begin` and `mtpPosWgsl`). Verified live on M1 Chrome at `0d08462` (`v050_mtp_eos_verify.json`): after 11 empty rounds past EOS on turn 1, turn 2 reused 24 of 24 live prefix tokens with `boundaryRow: true`, `fallback: null`, 0 Dawn/console/page errors, and exact token parity against cold plain decode.
- Browser speed test page (`demo/speedtest.html`, `demo/speedtest.ts`), opt-in zero-server GitHub issue leaderboard (`demo/speedtest-leaderboard.json`, `.github/ISSUE_TEMPLATE/speedtest.yml`), upstream driver bug reproducers (`docs/driver-bugs/`), and reproducible `scripts/verify-v050-mtp-eos-chrome.mjs` and `scripts/verify-v050-mtp-leftover-parity.mjs`.
- Two new offline suites in `npm test`: `any-gpu-resilience` and `fast-verify-mtp` (29 of 29 Node suites pass on `3aaddf2`).

Fixed
- GPU-resident speculation context budget leak (`posUpper` in `take()`): rejected drafts and empty rounds now reclaim their unused upper-bound budget (`posUpper -= b.R * C - (r.pos - pos0)`), preventing `context full` errors mid-answer on requests that fit. Verified by offline regression tests covering all four tight-context cases and live on M1 Chrome at `0d08462` (`maxContext: 512`, 73 prompt tokens, 24 spare tokens: both automatic K and explicit K = 4 finished all 396 tokens cleanly on EOS with exact parity to plain decode).
- `precompile()` pipeline key mismatches (`cast-f16`, `cast-f16-norm`, `a256-decode-u*`, `a256-prefill-bq*`) so precompiled shaders are reused instead of compiled twice.
- 64-column GEMM tile single-leftover trim: chunks above 64 tokens with exactly 1 leftover token (`64k + 1`, such as 65 or 129) trim to the 64-token boundary uniformly for both plain and MTP prefills so the final token runs the 1-column GEMV path instead of opening a nearly empty 64-column GEMM tile. Lengths with 2 to 4 leftovers (`66`, `67`, `68`, `130`) stay single GEMM chunks in both modes, keeping MTP and plain prefills bit-identical by construction (`v050_rc3_mtp_leftover_parity.json` on `3aaddf2`: 6 of 6 exact logits with `maxAbsDiff: 0` and 6 of 6 exact token parity (up to 40 tokens; two rows ended on EOS after about 8 tokens) on real 4B MTP vs plain; 6 of 6 exact logits and tokens vs `0.4.0` on Qwen3.5-0.8B `portable-wg-f16` and `portable-wg-f32`; on `fast-sg32-f16` vs `0.4.0`, 6 of 6 exact tokens with 0.008 f16 rounding diff on raw logits at 65 and 129 where the single leftover moves from GEMM to GEMV).
- Removed personal filesystem paths from all scripts and receipts added since `origin/main`.

Changed
- Desktop macOS Safari (`27.0.1`) is enabled in `demo/hardware.ts` on `portable-wg-f16` / `portable-wg-f32` (iOS remains blocked).
- On GPUs that clear the 150 ms submit budget, portable tiers prefill in larger chunks instead of fixed 64-token slices. For `fit-0.8b` latency below (`v050_rc3_fit_ab.json` on `3aaddf2`, 3 rounds interleaved, 0 Dawn errors, 0 page errors on both Chrome and Safari), lower milliseconds is better (negative time change = faster, positive = slower; all 12 rows had 0 score diff):
  - Chrome `fast-sg32-f16`: 65t 54.0 vs 72.0 ms (-25.0% time), 154t 112.8 vs 112.7 ms (+0.1% time, parity), 556t 313.0 vs 319.5 ms (-2.0% time).
  - Chrome `portable-wg-f16`: 65t 57.5 vs 54.7 ms (+5.1% time), 154t 113.8 vs 129.9 ms (-12.4% time), 556t 321.6 vs 394.2 ms (-18.4% time).
  - Chrome `portable-wg-f32`: 65t 74.0 vs 70.1 ms (+5.6% time), 154t 160.4 vs 175.4 ms (-8.6% time), 556t 474.7 vs 527.0 ms (-9.9% time).
  - Safari `portable-wg-f16`: 65t 72 vs 66 ms (+9.1% time), 154t 141 vs 166 ms (-15.1% time), 556t 388 vs 494 ms (-21.5% time).
- Full default `verifyGgmlKernels` (all 20 GGML types + 27 mixed pairs, re-run on `3aaddf2` in `v050_rc3_fit_ab.json`): Chrome 372 of 372 (`fast-sg32-f16`), 357 of 357 (`portable-wg-f16`), 357 of 357 (`portable-wg-f32`); Safari 357 of 357 (`portable-wg-f16`), 357 of 357 (`portable-wg-f32`).
- Small-model decode parity vs `0.4.0` (`7804b31`, 3 rounds interleaved on `0d08462` in `v050_final_ab.json`, 15 of 15 exact token match on every model, 0 Dawn errors; decode kernels unchanged in `3aaddf2`; all six decode differences sit within run-to-run noise):
  - Chrome `fast-sg32-f16`: SmolLM2-360M 135.60 vs 137.05 tok/s (-1.06%), Qwen3-0.6B 102.61 vs 101.84 tok/s (+0.76%), Qwen3.5-0.8B 72.13 vs 71.83 tok/s (+0.42%).
  - Safari `portable-wg-f16`: SmolLM2-360M 77.64 vs 78.20 tok/s (-0.72%), Qwen3-0.6B 65.69 vs 65.92 tok/s (-0.35%), Qwen3.5-0.8B 50.64 vs 50.69 tok/s (-0.10%).

Proven vs unproven by chip
- Proven on `0.5.0` (`3aaddf2`, plus unchanged `0d08462` decode and 3-round MTP speed runs):
  - Apple M1, Chrome 159 (`fast-sg32-f16`, `portable-wg-f16`, `portable-wg-f32`): full 372/357/357 self-tests, 65..130-token MTP vs plain logit and token parity (`0.8B` and `4B`), 12-prompt 4B MTP SHA-256 parity (`3aaddf2`) and 3-round speed (`0d08462`), 3-round `fit-0.8b` A/B (`3aaddf2`), small-model decode A/B (`0d08462`), and live E1 tight-context + 11-noop EOS state preservation (`0d08462`).
  - Apple M1, Safari 27.0.1 (`portable-wg-f16`, `portable-wg-f32`): full 357/357 self-tests and 3-round `fit-0.8b` A/B with 0 page errors (`3aaddf2`), plus small-model decode A/B (`0d08462`).
- Proven on `0.5.0` and `0.5.0-rc.3` (same `src/` as `0.5.0`):
  - NVIDIA RTX 5070, Windows, Chrome 159 (`fast-sg32-f16`, `portable-wg-f16`, `portable-wg-f32`): full 3-tier kernel self-test passed (`v050/rtx5070_v050_selftest_receipt.json`: `fast-sg32-f16` 372 of 372 GGML and 44 of 44 LoRA, `portable-wg-f16` 357 of 357 and 44 of 44, `portable-wg-f32` 357 of 357 and 44 of 44). On `fast-sg32-f16`, SmolLM2-360M, Qwen3-0.6B, Qwen3.5-0.8B and Llama-3.2-1B as `Q4_0` and `Q4_K_M` (`v050/rtx5070_rc3_small.json`), plus Ternary-Bonsai-2-4B and Qwen3.5-4B (`v050/rtx5070_rc3_4b.json`) matched the M1's text for all 24 pairs of model file and prompt. The small-model receipt isn't in this repo yet.
- Proven on `feat/any-gpu` before the merges (not re-run after `0d08462`; earlier self-test counts 348/339/108):
  - Apple M1, Edge 159 (`fast-sg32-f16`, `any_gpu_coverage_after.json`): 348 of 348 self-test and 5-prompt exact parity on SmolLM2-360M, Qwen3-0.6B, and Qwen3.5-0.8B.
  - Apple M1, Chrome degraded feature/limit modes (`any_gpu_coverage_after.json`: no subgroups, no f16, simulated Intel 8..32 and AMD 32..64 / 64..64 subgroup bounds, WebGPU 1.0 floor limits, small workgroups): 348/339 self-tests and 5-prompt exact parity.
  - Chrome SwiftShader software adapter (`portable-wg-f32`): macOS (`any_gpu_before_swiftshader.json`) ran SmolLM2-360M only and matched reference tokens; Linux (`any_gpu_linux_swiftshader.json`) passed 108 of 108 self-tests and finished 2 SmolLM2 prompts before hitting the old flat 60 s timeout, Qwen3.5-0.8B timed out with no output, and Qwen3-0.6B was not run.
- Unproven on `0.5.0`:
  - NVIDIA RTX 5070: K = 1 to 4 draft count timings did not run on `0.5.0`, so `0.5.0` keeps its conservative K = 1 default on that card (auto 1 to 2; calibrated to auto 1 to 4 in `0.5.1-rc.1`). The steps are in `docs/DRIVER_BUGS_AND_WINDOWS_RUNBOOK.md`.
  - Intel integrated/Arc GPUs: standalone `file://` verification page is staged for real laptop testing; no real Intel GPU run yet.
  - AMD RDNA/CDNA GPUs (32/64-wide subgroups), Qualcomm Adreno, and ARM Mali: no real hardware run yet.
  - Interactive Firefox desktop WebGPU: CLI launch on macOS hit `Firefox GPU Helper: Connection invalid`; needs an interactive desktop run.
  - 8-wide Mesa lavapipe (AVX2 Vulkan software driver): headless Chromium on Linux fell back to 4-wide SwiftShader; 8-wide subgroup rejection is verified in unit tests (`isSubgroupSizeSupported`) rather than live lavapipe.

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
