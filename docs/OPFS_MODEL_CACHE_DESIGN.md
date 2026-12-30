# Design: Opt-In OPFS GGUF Model Cache (`cache: 'opfs'`)

Target: `youxai-webgpu` `0.5.3` (branch `feat/keep-model`).
Goal: let returning visitors open a previously downloaded GGUF file from the browser's Origin Private File System (OPFS) without re-downloading it, without slowing down the first visit, without growing peak tab memory, and without silently storing gigabytes on disk.

## 1. API Surface (Off by Default)

`cache` is opt-in and defaults to `'none'` (no disk writes unless the caller asks).

```ts
export interface OpfsCacheOptions {
  mode: 'opfs';
  /** Caller-pinned revision (commit hash or tag). Combined with URL into the cache key. */
  revision?: string;
  /** Optional expected full-file SHA-256 hex digest verified once before marking complete; later hits check size, stored sha256 metadata, and three 64 KiB samples. */
  sha256?: string;
  /** Call navigator.storage.persist() before storing (default false; never forced). */
  persist?: boolean;
  /** Send a HEAD check when online to compare size, ETag (sans W/), or Last-Modified (default false). */
  revalidate?: boolean;
  /** Override OPFS read path ('auto' | 'getFile' | 'worker'). */
  readMode?: 'auto' | 'getFile' | 'worker';
  /** Continue loading over HTTP without saving if quota or OPFS write/finalize errors occur (storage access blocks such as SecurityError always fall back). */
  fallbackOnError?: boolean;
  /** Optional callback invoked when OPFS caching degrades to an uncached load. */
  onCacheError?: (err: unknown) => void;
}

// Added to GgufLoadOptions (used by loadGguf, Qwen3Engine.loadGguf, Lfm3Engine.loadGguf):
cache?: 'none' | 'opfs' | OpfsCacheOptions;
ggufMtpCache?: 'none' | 'opfs' | OpfsCacheOptions;
```

Management helpers exported from `youxai-webgpu/decoder`:
- `listCachedModels(): Promise<CachedModelInfo[]>` (includes complete, partial, and orphan `.gguf` entries)
- `deleteCachedModel(urlOrId: string, revision?: string): Promise<boolean>`
- `requestPersistentStorage(): Promise<boolean>`

`CachedModelInfo` reports `{ id, url, revision, etag, size, sha256, complete, bytesStored, updatedAt, completedAt }`. When `cache: 'opfs'` is set on `loadGguf(url, { ggufMtpSource: sideUrl, cache: { mode: 'opfs', sha256 } })`, the trunk `sha256` is stripped from `ggufMtpSource` unless `ggufMtpCache` is passed explicitly; `Blob`, `File`, `ArrayBuffer`, and custom `ByteSource` inputs ignore `cache`.

## 2. Storage Layout and Keys

All files live under OPFS directory `youxai-gguf-cache/`.

- Key: canonical URL (fragment stripped) + revision (`opts.revision`, or `'default'` when omitted).
- File ID: first 32 hex characters of SHA-256(`url + "\0" + revision`).
- Two files per entry:
  - `<id>.gguf`: raw model bytes (sparse/partial while downloading, full file once complete).
  - `<id>.meta.json`: JSON metadata `{ version: 2, id, url, revision, etag, lastModified, size, sha256, fingerprint, complete, ranges, updatedAt, completedAt }`. It is overwritten in place; damaged or incomplete metadata is discarded on read and triggers a fresh download.

Keeping a single `<id>.gguf` file and flipping `complete: true` only inside `<id>.meta.json` after all bytes are flushed avoids non-standard file rename APIs and works identically in Chrome, Edge, Firefox, and Safari.

## 3. Verification Before Use

A cached `<id>.gguf` is treated as a hit only when all checks pass:
1. `<id>.meta.json` parses cleanly, `version === 2`, `Array.isArray(ranges)`, and `complete === true`.
2. Actual OPFS file size equals `meta.size` (`> 0`).
3. If the caller supplied `sha256` or `revision`, it matches the stored `meta.sha256` / `meta.revision` strings. Full-file `sha256` is computed once in JavaScript (`IncrementalSha256`, ~53 MB/s on M1 Chrome) before marking the file complete (only when the file is actually saved; if storage is blocked and falls back to plain HTTP, `sha256` is not checked); later cache hits do not re-hash the entire file.
4. A sample fingerprint (pure-JS `IncrementalSha256` over the file size plus three 64 KiB slices: first 64 KiB, middle 64 KiB, and last 64 KiB) matches `meta.fingerprint`. Corruption inside an unsampled interior region is not caught on a cache hit (per-piece checksums are tracked for a later release). If `revalidate: true` and online, a `HEAD` request checks size and normalized `ETag` (ignoring `W/`), or `Last-Modified` when `ETag` is absent (note `Last-Modified` only has 1-second resolution). Without `revalidate: true`, a remote file change is not detected on a cache hit.

On any mismatch, the engine falls back to a fresh download and waits for the first HTTP response before calling `removeEntry(id)` and truncating the file, so an offline or failed start leaves the previous good copy intact while a crash mid-download never leaves old metadata next to new bytes.

## 4. Tee During First Load and Resumable Downloads

To avoid making the first load slower or inflating tab memory:
- A `teeByteSource` wraps `httpRangeSource` with `sameFile: true`. Every byte range `[off, off + got)` read by `parseGguf` or `coalescingReader` is returned to the engine immediately while an async write queues `[off, off + got)` to `<id>.gguf` at offset `off` and merges `[off, off + got)` into `meta.ranges`. Short writes in the OPFS worker throw `QuotaExceededError`.
- The tee write queue enforces a 32 MiB cap (`teeMaxPendingBytes = 32 MiB`, `teeMaxWrites = 2`) across in-flight writes and recycled buffers combined. The backpressure loop is inlined directly before claiming `pendingWrites`/`pendingBytes` so concurrent `coalescingReader` prefetches cannot race past the cap, and `takeWriteBuf`/`recycleWriteBuf` evict smaller header buffers whenever larger streaming windows arrive so one 32 MiB buffer is reused across the whole model load. Calling `close()` waits for queued tee writes to finish before clearing the write pool and flushing partial metadata.
- Resume safety: a partial entry is resumed only when the server proves it is the same file (matching normalized `ETag` ignoring `W/`, or matching `Last-Modified` when no `ETag` is visible; `Last-Modified` has 1-second precision) and the partial file is not longer than `meta.size`. Without proof, the download starts over from byte 0. Before marking a copy complete without a pinned `sha256`, `finalize()` sends a final `HEAD` check to catch mid-download changes when `GET` hides `ETag` and `Last-Modified`; if the server never exposes either header and no `sha256` was pinned, the unverifiable copy is not kept. If the file changes mid-download, `httpRangeSource` or `finalize()` throws `FILE_CHANGED`, the partial file is deleted, and `loadGguf` destroys its `GPUDevice` and restarts once cleanly (covering both header parsing and weight streaming; throwing `FILE_CHANGED` on a second failure, or falling back once to uncached HTTP when `fallbackOnError: true`).
- Periodic checkpoints: the tee flushes and writes partial `<id>.meta.json` after the first chunk and every 256 MiB of written bytes, so an abrupt tab close leaves a visible, resumable, deletable entry (an abrupt close can lose up to ~256 MiB plus in-flight writes). Any orphan `<id>.gguf` without metadata is also surfaced by `listCachedModels()` and removed by `deleteCachedModel()`. If the server hides both `Content-Length` and `Content-Range` total size, teeing turns off so no unfinalizable file is written.
- Misaligned resumed spans split cleanly into covered OPFS prefixes and missing HTTP tails so zero duplicate bytes are fetched against saved bytes. After `loadGguf` finishes reading all tensors, any tiny uncovered gaps are fetched and written, the sample fingerprint (and optional full `sha256`) is recorded, and `meta.complete = true` is persisted.

## 5. Quota, Persistence, Storage Fallback, and Two-Tab Concurrency

- Storage blocked fallback: if OPFS or Web Locks refuse access (`SecurityError` in sandboxed iframes or restricted private windows), `openOpfsCachedSource` falls back automatically to plain HTTP (`cacheStatus: 'none'`).
- Quota check and `fallbackOnError`: before opening a write, call `navigator.storage.estimate()`. If available space (`quota - usage`) is smaller than the missing bytes (with a 5% safety margin), throw a plain-sentence `EngineError('STORAGE_QUOTA', ...)` naming the required and free MiB and suggesting `deleteCachedModel()` or `cache: 'none'`. `QuotaExceededError` or short writes during saving map to the same error. When `fallbackOnError: true` is passed, quota or write/finalize errors clean up the partial file, call `onCacheError`, and finish loading over HTTP instead of failing the load.
- Persistence: `requestPersistentStorage()` wraps `navigator.storage.persist()` cleanly (returning `false` where unavailable). `loadGguf` calls it only when `persist: true` is explicitly passed.
- Two tabs loading at once: coordinated via Web Locks (`navigator.locks.request('youxai-gguf-cache:' + id)`):
  - Opening a verified complete entry takes a `shared` lock briefly so multiple tabs load from OPFS concurrently with zero contention.
  - Downloading/writing takes an `exclusive` lock (supporting `AbortSignal`). If Tab 2 requests the same uncached model while Tab 1 is downloading it, Tab 2 waits on the lock (abortable via `signal`); when Tab 1 finishes, Tab 2 opens the complete OPFS file without re-downloading. If Tab 1 crashes or closes, the browser releases its lock and Tab 2 resumes from Tab 1's last checkpointed `meta.ranges`.
  - `deleteCachedModel` acquires an `exclusive` lock before removing files.

## 6. Pooled Buffer Reads for `Blob`, `File`, and OPFS

1. `blobSource` implements `readInto(offset, dst, signal)` using `blob.slice(offset, end).stream().getReader({ mode: 'byob' })` (with a copy fallback when `stream()` / BYOB is unavailable), so `Blob`, `File`, and OPFS `getFile()` all reuse `coalescingReader`'s `prefetch + 1` pooled buffers with zero per-window allocation.
2. Empirical M1 Chrome head-to-head (`research/receipts/v053/keep_model_m1_chrome.json`, 0 network bytes on second visit, 3 runs each, `getFile` ran before `worker`, same browser session minutes after saving; repo copy omits the unaudited WebLLM section):
   - Chrome `SmolLM2-360M`: worker `SyncAccessHandle` `218.5 ms` vs `getFile()` `283.5 ms` (23% faster).
   - Chrome `Qwen3.5-4B`: worker `SyncAccessHandle` `1,208.5 ms` vs `getFile()` `1,884.5 ms` (36% faster).
   Because `FileSystemSyncAccessHandle.read(buf, { at })` inside an inline Dedicated Worker is 23% to 36% faster across both model sizes in Chrome (and also works in Safari 27), `readMode: 'auto'` defaults to `'worker'` with automatic fallback to pooled `getFile()` if Workers or `SyncAccessHandle` are unavailable.

## 7. Open Safari GPU Memory Notes and Chrome Range Cache Note

Two Safari observations from December 24 to 26 remain open and are tracked for 0.5.3:
1. On December 24, an idle `com.apple.WebKit.GPU` helper held 15 GB of compressed memory (`CMPRS`) after several Safari test runs in one session. That 15 GB state is still unexplained; none of our controlled `AGXAccelerator` runs on `SmolLM2-360M` or `Qwen3.5-4B` repeated it. A 5-minute background logger watches the helper to catch any recurrence.
2. In 1 of 6 runs that closed a Safari tab halfway through a `Qwen3.5-4B` load (~1.2 GB uploaded), about 1.3 GB remained allocated in `AGXAccelerator` `"Alloc system memory"` 30 seconds after tab close. The other 5 runs returned to baseline within 5 seconds, both with and without a `pagehide` handler calling `device.destroy()`. Completed loads, mid-load aborts, and mid-load `STORAGE_QUOTA` failures all returned to baseline after tab close.

Chrome HTTP Range caching note:
- Before `0.5.3-rc.2`, `httpRangeSource` and `opfsCache` did not set `cache: 'no-store'` on global `fetch` requests. On servers that allow browser caching (including our local benchmark HTTP servers, though not Hugging Face), Chrome's HTTP disk cache restarted concurrent 32 MiB Range requests, issuing up to 73 to 79 duplicate requests out of 85 on a 4B file. Earlier local load races (`0.5.2` and `0.5.3-rc.1`) ran with that handicap (and some rivals may have hit it too); old receipts are kept untouched, and `0.5.3-rc.2` defaults global `fetch` Range and HEAD requests to `cache: 'no-store'` (caller `fetch` or explicit `cache`/`fetchCache` always wins).
