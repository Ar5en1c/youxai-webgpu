// SPDX-License-Identifier: Apache-2.0
// CPU side of loadGguf: open a GGUF (URL, bytes, Blob / File), read its header, build the ModelConfig and the tokenizer, and hand the
// engine a tensor reader. No GPU here, so it runs (and is tested) in Node.
import type { ModelConfig } from '../config';
import type { BpeTokenizer } from '../tokenizer';
import { parseGguf, toByteSource, rowBytes, ggmlTypeName, type ByteSource, type GgufFile, type GgufSource, type GgufTensorInfo, type GgufValue } from './reader';
import { normalizeCacheOption, openOpfsCachedSource, type GgufCacheOption } from './opfsCache';
import { ggufToConfig, type GgufModelInfo } from './config';
import { ggufTokenizer } from './tokenizer';
import { dequantTensor } from './dequant';
import { readHadamardMeta, type HadamardMeta } from './hadamard';

export interface GgufLoadOptions {
  /** fetch used for a URL source (default the global fetch with cache: 'no-store' on Range/HEAD requests). */
  fetch?: typeof fetch;
  /** Optional Fetch API cache mode for URL requests (default 'no-store' on global fetch; explicit setting or custom fetch wins). */
  fetchCache?: RequestCache;
  /** Optional AbortSignal to cancel an in-flight model load and abort any queued prefetch requests. */
  signal?: AbortSignal;
  /** Optional coalescing window override (false disables coalescing; object overrides windowBytes / prefetch). */
  coalesce?: boolean | { windowBytes?: number; prefetch?: number };
  /**
   * Opt-in persistent browser cache for URL sources ('none' by default; pass 'opfs' or OpfsCacheOptions to store in OPFS).
   * Optional sha256 is verified once on save (only when the file is actually saved); later hits check file size, stored sha256
   * metadata, and three 64 KiB sample slices (first, middle, last), so interior damage outside those samples is not detected on a hit.
   */
  cache?: GgufCacheOption;
  /** Optional OPFS cache override for `ggufMtpSource`. Defaults to `cache` with `sha256` stripped so the trunk hash is never applied to the side file. */
  ggufMtpCache?: GgufCacheOption;
}

export interface GgufModel {
  file: GgufFile;
  src: ByteSource;
  cfg: ModelConfig;
  tok: BpeTokenizer;
  /** `prism.hadamard.*` of a rotation-folded GGUF (ternary Bonsai-2); null for every other file. */
  hadamard: HadamardMeta | null;
  info: GgufModelInfo & { fileLabel: string; headerBytes: number };
  /** Raw bytes of one tensor exactly as the file stores them (a fresh array: small tensors only; weights stream through streamTensor). */
  readRaw(t: GgufTensorInfo): Promise<Uint8Array>;
  /**
   * Fill dst's memory with the tensor's file bytes [at, at + dst.length) and return a view of them. With a source that reads in place (HTTP
   * BYOB) the returned view may be on a new ArrayBuffer object over the same memory and dst is then detached: keep the returned view's buffer.
   */
  readInto(t: GgufTensorInfo, at: number, dst: Uint8Array): Promise<Uint8Array>;
  /**
   * Stream a tensor's file bytes through ONE reusable scratch in chunks of at most `chunkBytes` (callers pass a multiple of the row or block
   * size so every chunk is whole rows); `onChunk` gets a view of the scratch and the chunk's byte offset in the tensor, and must be done with
   * the view when it returns (the next chunk overwrites it). `scratch` defaults to a fresh array of chunkBytes.
   */
  streamTensor(t: GgufTensorInfo, chunkBytes: number, onChunk: (bytes: Uint8Array, tensorOffset: number) => void | Promise<void>, scratch?: Uint8Array): Promise<void>;
  /** A small tensor (norm weights, rope factors) as f32, whatever its stored type. */
  readF32(name: string): Promise<Float32Array>;
}

/** Reads up to 32 MiB per request so a big tensor never needs one huge Range reply. */
const READ_CHUNK = 32 << 20;
/** Scratch chunk of the streaming weight loader: the JS heap holds a few of these, not a tensor (or a model) at a time. */
export const STREAM_CHUNK = 16 << 20;

/** The tensor byte readers of one parsed GGUF (shared by the model loader and the MTP side-load loader). */
export interface GgufTensorReader {
  file: GgufFile;
  src: ByteSource;
  readRaw(t: GgufTensorInfo): Promise<Uint8Array>;
  readInto(t: GgufTensorInfo, at: number, dst: Uint8Array): Promise<Uint8Array>;
  streamTensor(t: GgufTensorInfo, chunkBytes: number, onChunk: (bytes: Uint8Array, tensorOffset: number) => void | Promise<void>, scratch?: Uint8Array): Promise<void>;
  readF32(name: string): Promise<Float32Array>;
}

export function tensorReader(src: ByteSource, file: GgufFile): GgufTensorReader {
  const readRaw = async (t: GgufTensorInfo): Promise<Uint8Array> => {
    if (t.byteLength < 0) throw Error(`gguf: tensor ${t.name} has an unknown type ${t.type}`);
    const out = new Uint8Array(t.byteLength);
    for (let at = 0; at < t.byteLength; at += READ_CHUNK) {
      const n = Math.min(READ_CHUNK, t.byteLength - at);
      // A Range reply may hold fewer bytes than asked for; keep asking for the rest until `n` arrive, and fail only on an empty reply (end of file).
      let got = 0;
      while (got < n) {
        const b = await src.read(t.absOffset + at + got, n - got);
        if (b.length === 0) throw Error(`gguf: short read of ${t.name} (${got} of ${n} at ${t.absOffset + at})`);
        const take = Math.min(b.length, n - got);
        out.set(take === b.length ? b : b.subarray(0, take), at + got);
        got += take;
      }
    }
    return out;
  };
  const readInto = async (t: GgufTensorInfo, at: number, dst: Uint8Array): Promise<Uint8Array> => {
    if (t.byteLength < 0) throw Error(`gguf: tensor ${t.name} has an unknown type ${t.type}`);
    const n = dst.length;
    if (at < 0 || at + n > t.byteLength) throw Error(`gguf: read of ${t.name} [${at}, ${at + n}) is outside its ${t.byteLength} B`);
    let got = 0;
    if (src.readInto) {
      // In place (no per-request ArrayBuffer): each call may hand back the scratch's memory on a new ArrayBuffer object.
      let buf = dst.buffer as ArrayBuffer;
      const off = dst.byteOffset;
      while (got < n) {
        const v = await src.readInto(t.absOffset + at + got, new Uint8Array(buf, off + got, Math.min(READ_CHUNK, n - got)));
        buf = v.buffer as ArrayBuffer;
        if (v.length === 0) throw Error(`gguf: short read of ${t.name} (${got} of ${n} at ${t.absOffset + at})`);
        got += v.length;
      }
      return new Uint8Array(buf, off, n);
    }
    while (got < n) {
      const want = Math.min(READ_CHUNK, n - got);
      const b = await src.read(t.absOffset + at + got, want);
      if (b.length === 0) throw Error(`gguf: short read of ${t.name} (${got} of ${n} at ${t.absOffset + at})`);
      const take = Math.min(b.length, want);
      dst.set(take === b.length ? b : b.subarray(0, take), got);
      got += take;
    }
    return dst;
  };
  const streamTensor = async (t: GgufTensorInfo, chunkBytes: number, onChunk: (bytes: Uint8Array, tensorOffset: number) => void | Promise<void>, scratch?: Uint8Array): Promise<void> => {
    if (!(chunkBytes > 0)) throw Error(`gguf: stream chunk must be positive, got ${chunkBytes}`);
    const buf = scratch ?? new Uint8Array(Math.min(chunkBytes, Math.max(0, t.byteLength)));
    if (buf.length < Math.min(chunkBytes, t.byteLength)) throw Error(`gguf: stream scratch is ${buf.length} B, the chunk is ${chunkBytes}`);
    let mem = buf;
    for (let at = 0; at < t.byteLength; at += chunkBytes) {
      const n = Math.min(chunkBytes, t.byteLength - at);
      const off = mem.byteOffset, cap = mem.length; // read before the call: a detached array reports 0
      const v = await readInto(t, at, mem.subarray(0, n));
      mem = new Uint8Array(v.buffer, off, cap); // the same memory, possibly a new ArrayBuffer object (BYOB transfer)
      await onChunk(v, at);
    }
  };
  const readF32 = async (name: string): Promise<Float32Array> => {
    const t = file.tensors.get(name);
    if (!t) throw Error(`gguf: tensor ${name} is missing`);
    const n = t.ne.reduce((a, b) => a * b, 1);
    return dequantTensor(t.type, await readRaw(t), n);
  };
  return { file, src, readRaw, readInto, streamTensor, readF32 };
}

/**
 * Coalescing read-ahead wrapper for sequential GGUF weight loading over HTTP Range or Blob/File sources.
 * Merges hundreds of small per-tensor reads into contiguous `windowBytes` chunks (default 32 MiB) and
 * keeps up to `prefetch` upcoming windows in flight asynchronously while the caller repacks and uploads
 * the current window. Exposes `readView()` for zero-copy slices when a chunk lies inside the active window.
 * Small out-of-order reads bypass the window so sequential prefetch stays intact. In-memory `bytesSource`
 * readers pass through untouched. Calling `dispose()` or aborting `signal` immediately aborts all active
 * and queued prefetch fetches.
 */
export function coalescingReader(
  r: GgufTensorReader,
  windowBytes = 32 << 20,
  prefetch = 3,
  externalSignal?: AbortSignal,
): GgufTensorReader & { readView?(t: GgufTensorInfo, at: number, n: number, fallback: Uint8Array): Promise<Uint8Array>; dispose(): void } {
  if (r.src.inMemory || windowBytes <= 0) return { ...r, dispose() {} };
  let fileEnd = r.src.size ?? 0;
  for (const t of r.file.tensors.values()) {
    if (t.byteLength > 0) fileEnd = Math.max(fileEnd, t.absOffset + t.byteLength);
  }
  interface Win { start: number; end: number; data: Uint8Array; backing: Uint8Array | null }
  interface Pending { start: number; end: number; ac: AbortController; p: Promise<Win> }
  let cur: Win | null = null;
  let queue: Pending[] = [];
  const pool: Uint8Array[] = [];
  let disposed = false;
  const recycle = (w: Win | null) => {
    if (!w?.backing || disposed) return;
    if (w.backing.buffer.byteLength >= windowBytes && pool.length < prefetch + 1) {
      pool.push(new Uint8Array(w.backing.buffer, 0, w.backing.buffer.byteLength));
    }
  };
  const takeBuf = (minLen: number): Uint8Array => {
    for (let i = pool.length - 1; i >= 0; i--) {
      if (pool[i].length >= minLen) {
        const b = pool[i];
        pool.splice(i, 1);
        return b;
      }
    }
    return new Uint8Array(Math.max(windowBytes, minLen));
  };
  const rootAc = new AbortController();
  const abortErr = (): unknown => rootAc.signal.reason ?? (typeof DOMException !== 'undefined' ? new DOMException('Load aborted', 'AbortError') : new Error('gguf: load aborted'));
  const abortAll = (reason?: unknown) => {
    if (!rootAc.signal.aborted) rootAc.abort(reason);
    for (const item of queue) {
      if (!item.ac.signal.aborted) item.ac.abort(reason ?? rootAc.signal.reason);
    }
    queue = [];
  };
  const onExtAbort = () => {
    disposed = true;
    abortAll(externalSignal?.reason);
    cur = null;
    pool.length = 0;
  };
  if (externalSignal) {
    if (externalSignal.aborted) onExtAbort();
    else externalSignal.addEventListener('abort', onExtAbort, { once: true });
  }
  const makeChildController = (): { ac: AbortController; detach(): void } => {
    const ac = new AbortController();
    if (rootAc.signal.aborted) { ac.abort(rootAc.signal.reason); return { ac, detach() {} }; }
    const onRoot = () => ac.abort(rootAc.signal.reason);
    rootAc.signal.addEventListener('abort', onRoot, { once: true });
    return { ac, detach() { rootAc.signal.removeEventListener('abort', onRoot); } };
  };

  const fetchSpan = async (start: number, want: number, signal: AbortSignal): Promise<Win> => {
    if (disposed || signal.aborted) throw abortErr();
    const end = fileEnd > start ? Math.min(fileEnd, start + want) : start + want;
    const len = end - start;
    if (len <= 0) return { start, end: start, data: new Uint8Array(0), backing: null };
    if (r.src.readInto) {
      // Zero-garbage BYOB read straight into a pooled window buffer (at most prefetch + 1 buffers allocated for the entire load).
      let mem = takeBuf(len);
      const cap = mem.length;
      let got = 0;
      while (got < len) {
        if (disposed || signal.aborted) throw abortErr();
        const v = await r.src.readInto(start + got, mem.subarray(got, len), signal);
        if (disposed || signal.aborted) throw abortErr();
        mem = new Uint8Array(v.buffer, 0, cap);
        if (v.length === 0) break;
        got += v.length;
      }
      return { start, end: start + got, data: mem.subarray(0, got), backing: mem };
    }
    const first = await r.src.read(start, len, signal);
    if (disposed || signal.aborted) throw abortErr();
    if (first.length === len || first.length === 0) {
      return { start, end: start + first.length, data: first, backing: null };
    }
    const out = takeBuf(len);
    out.set(first, 0);
    let got = first.length;
    while (got < len) {
      if (disposed || signal.aborted) throw abortErr();
      const more = await r.src.read(start + got, len - got, signal);
      if (disposed || signal.aborted) throw abortErr();
      if (more.length === 0) break;
      const take = Math.min(more.length, len - got);
      out.set(take === more.length ? more : more.subarray(0, take), got);
      got += take;
    }
    return { start, end: start + got, data: out.subarray(0, got), backing: out };
  };

  const fillQueue = () => {
    if (disposed || rootAc.signal.aborted || !cur) return;
    let tail = queue.length ? queue[queue.length - 1].end : cur.end;
    while (queue.length < prefetch && (fileEnd === 0 || tail < fileEnd)) {
      const want = fileEnd > tail ? Math.min(windowBytes, fileEnd - tail) : windowBytes;
      if (want <= 0) break;
      const { ac, detach } = makeChildController();
      const p = fetchSpan(tail, want, ac.signal).finally(detach);
      p.catch(() => {});
      queue.push({ start: tail, end: tail + want, ac, p });
      tail += want;
    }
  };

  const advanceTo = async (pos: number, minSpan: number): Promise<void> => {
    if (disposed || rootAc.signal.aborted) throw abortErr();
    if (cur && pos >= cur.start && pos < cur.end) return;
    recycle(cur);
    cur = null;
    // Abort and drop queued windows completely before `pos` and consume the matching queued window if present.
    while (queue.length && pos >= queue[0].end) {
      const skipped = queue.shift()!;
      skipped.ac.abort();
      skipped.p.then(recycle, () => {});
    }
    if (queue.length && pos >= queue[0].start && pos < queue[0].end) {
      const item = queue.shift()!;
      const win = await item.p;
      if (disposed || rootAc.signal.aborted) throw abortErr();
      cur = win;
      fillQueue();
      if (pos >= cur.start && pos < cur.end) return;
      recycle(cur);
      cur = null;
    }
    // Cold start or out-of-window jump: abort any queued prefetches and start fresh sequential prefetch from `pos`.
    for (const item of queue) {
      item.ac.abort();
      item.p.then(recycle, () => {});
    }
    queue = [];
    const { ac, detach } = makeChildController();
    try {
      const win = await fetchSpan(pos, Math.max(windowBytes, Math.min(READ_CHUNK, minSpan)), ac.signal);
      if (disposed || rootAc.signal.aborted) throw abortErr();
      cur = win;
    } finally {
      detach();
    }
    if (cur.end <= pos) throw Error(`gguf: short read at ${pos}`);
    fillQueue();
  };

  const readRangeInto = async (absOff: number, dst: Uint8Array): Promise<Uint8Array> => {
    if (disposed || rootAc.signal.aborted) throw abortErr();
    const n = dst.length;
    if (n === 0) return dst;
    const lookaheadEnd = queue.length ? queue[queue.length - 1].end : (cur ? cur.end + windowBytes : 0);
    if (cur && n <= 262144 && (absOff < cur.start || absOff >= lookaheadEnd)) {
      let got = 0;
      while (got < n) {
        if (disposed || rootAc.signal.aborted) throw abortErr();
        const b = await r.src.read(absOff + got, n - got, rootAc.signal);
        if (disposed || rootAc.signal.aborted) throw abortErr();
        if (b.length === 0) throw Error(`gguf: short read at ${absOff + got}`);
        const take = Math.min(b.length, n - got);
        dst.set(take === b.length ? b : b.subarray(0, take), got);
        got += take;
      }
      return dst;
    }
    let copied = 0;
    while (copied < n) {
      const pos = absOff + copied;
      await advanceTo(pos, n - copied);
      const avail = Math.min(n - copied, cur!.end - pos);
      const rel = pos - cur!.start;
      dst.set(cur!.data.subarray(rel, rel + avail), copied);
      copied += avail;
    }
    return dst;
  };

  const readView = async (t: GgufTensorInfo, at: number, n: number, fallback: Uint8Array): Promise<Uint8Array> => {
    if (t.byteLength < 0) throw Error(`gguf: tensor ${t.name} has an unknown type ${t.type}`);
    if (at < 0 || at + n > t.byteLength) throw Error(`gguf: read of ${t.name} [${at}, ${at + n}) is outside its ${t.byteLength} B`);
    if (n === 0) return fallback.subarray(0, 0);
    const absOff = t.absOffset + at;
    await advanceTo(absOff, n);
    if (cur && absOff >= cur.start && absOff + n <= cur.end) {
      const rel = absOff - cur.start;
      return cur.data.subarray(rel, rel + n);
    }
    return readRangeInto(absOff, fallback.subarray(0, n));
  };

  const readInto = async (t: GgufTensorInfo, at: number, dst: Uint8Array): Promise<Uint8Array> => {
    if (t.byteLength < 0) throw Error(`gguf: tensor ${t.name} has an unknown type ${t.type}`);
    if (at < 0 || at + dst.length > t.byteLength) throw Error(`gguf: read of ${t.name} [${at}, ${at + dst.length}) is outside its ${t.byteLength} B`);
    return readRangeInto(t.absOffset + at, dst);
  };
  const readRaw = async (t: GgufTensorInfo): Promise<Uint8Array> => {
    if (t.byteLength < 0) throw Error(`gguf: tensor ${t.name} has an unknown type ${t.type}`);
    return readRangeInto(t.absOffset, new Uint8Array(t.byteLength));
  };
  const readF32 = async (name: string): Promise<Float32Array> => {
    const t = r.file.tensors.get(name);
    if (!t) throw Error(`gguf: tensor ${name} is missing`);
    const n = t.ne.reduce((a, b) => a * b, 1);
    return dequantTensor(t.type, await readRaw(t), n);
  };
  const streamTensor = async (t: GgufTensorInfo, chunkBytes: number, onChunk: (bytes: Uint8Array, tensorOffset: number) => void | Promise<void>, scratch?: Uint8Array): Promise<void> => {
    if (!(chunkBytes > 0)) throw Error(`gguf: stream chunk must be positive, got ${chunkBytes}`);
    const buf = scratch ?? new Uint8Array(Math.min(chunkBytes, Math.max(0, t.byteLength)));
    if (buf.length < Math.min(chunkBytes, t.byteLength)) throw Error(`gguf: stream scratch is ${buf.length} B, the chunk is ${chunkBytes}`);
    for (let at = 0; at < t.byteLength; at += chunkBytes) {
      const n = Math.min(chunkBytes, t.byteLength - at);
      const v = await readInto(t, at, buf.subarray(0, n));
      await onChunk(v, at);
    }
  };
  const dispose = () => {
    disposed = true;
    externalSignal?.removeEventListener('abort', onExtAbort);
    abortAll();
    cur = null;
    pool.length = 0;
  };
  return { file: r.file, src: r.src, readRaw, readInto, readView, streamTensor, readF32, dispose };
}

/** Pick coalescing window size and prefetch depth, respecting floor limits, low device memory (<= 4 GiB), and caller overrides. */
export function resolveCoalesceConfig(
  opts: { deviceLimits?: string; coalesce?: boolean | { windowBytes?: number; prefetch?: number } },
  deviceMemoryGiB?: number,
): { windowBytes: number; prefetch: number } {
  if (opts.coalesce === false) return { windowBytes: 0, prefetch: 0 };
  const dm = deviceMemoryGiB ?? (typeof navigator !== 'undefined' && typeof (navigator as { deviceMemory?: number }).deviceMemory === 'number'
    ? (navigator as { deviceMemory?: number }).deviceMemory
    : undefined);
  const constrained = opts.deviceLimits === 'floor' || (typeof dm === 'number' && dm <= 4);
  const defWin = constrained ? (8 << 20) : (32 << 20);
  const defPre = constrained ? 1 : 3;
  if (opts.coalesce && typeof opts.coalesce === 'object') {
    return {
      windowBytes: opts.coalesce.windowBytes ?? defWin,
      prefetch: opts.coalesce.prefetch ?? defPre,
    };
  }
  return { windowBytes: defWin, prefetch: defPre };
}

/** Open a GgufSource as a ByteSource, applying opt-in OPFS caching for URL sources when `cache: 'opfs'` is requested. */
export async function openGgufSource(source: GgufSource, o: GgufLoadOptions = {}): Promise<ByteSource> {
  const cacheOpt = normalizeCacheOption(o.cache);
  if (cacheOpt && (typeof source === 'string' || source instanceof URL)) {
    return await openOpfsCachedSource(String(source), { cache: cacheOpt, fetch: o.fetch, fetchCache: o.fetchCache, signal: o.signal });
  }
  return toByteSource(source, { fetch: o.fetch, fetchCache: o.fetchCache, signal: o.signal });
}

export async function loadGgufModel(source: GgufSource, o: GgufLoadOptions = {}): Promise<GgufModel> {
  const src = await openGgufSource(source, o);
  try {
    const file = await parseGguf(src, { signal: o.signal });
    const r = tensorReader(src, file);
    const { cfg, info } = await ggufToConfig(file, r.readF32);
    const tok = ggufTokenizer(file);
    return { ...r, cfg, tok, hadamard: readHadamardMeta(file.kv), info: { ...info, fileLabel: src.label, headerBytes: file.headerBytesFetched } };
  } catch (err) {
    if (src !== source) await src.close?.().catch(() => {});
    throw err;
  }
}

// ------------------------------------------------------------------------------------------------ v0.4 Wave 2: standalone MTP side-load
/**
 * A standalone Qwen3.5 MTP side-load GGUF (tools/extract_mtp.py): only the native next-token layer `blk.{L}.*` of a `qwen35` model whose trunk
 * has L layers (nextn.eh_proj / enorm / hnorm / shared_head_norm, one gated attention block, the MLP), plus the trunk's `qwen35.*` hyperparameters.
 * No tokenizer and no trunk tensor. It attaches to a trunk GGUF that carries no MTP layer of its own (EngineOptions.ggufMtpSource), so a 949.5 MB
 * PTQ1_0 trunk drafts with a 68 MB Q4_0 (or 128 MB Q8_0) layer instead of downloading the 1.27 GB bundled file.
 */
export interface GgufMtpSideLoad extends GgufTensorReader {
  info: {
    arch: string; name: string;
    /** Trunk layers of the model this layer belongs to (its tensors are blk.{trunkLayers}.*). */
    trunkLayers: number;
    prefix: string;
    tensorBytes: number;
    quantTypes: Record<string, number>;
    /** `youxai.mtp.quant` as written by the extractor ('Q8_0', 'Q4_0'), else the matrix type names joined. */
    quant: string;
    /** `youxai.mtp.source.*`: the file the layer was extracted from (informational). */
    sourceName: string | null; sourceSha256: string | null;
    fileLabel: string; headerBytes: number; fileBytes: number | null;
  };
}

/** Hyperparameters a side-loaded MTP layer must share with its trunk (when both files carry them). */
export const MTP_SIDELOAD_MATCH_KEYS = ['embedding_length', 'feed_forward_length', 'attention.head_count', 'attention.head_count_kv', 'attention.key_length', 'attention.value_length',
  'attention.layer_norm_rms_epsilon', 'rope.freq_base', 'rope.dimension_count', 'full_attention_interval', 'vocab_size'] as const;

const kvNum = (v: GgufValue | undefined): number | undefined => (typeof v === 'number' ? v : undefined);
const kvStr = (v: GgufValue | undefined): string | null => (typeof v === 'string' ? v : null);

/** Validate the header of an MTP side-load GGUF on its own (no trunk needed). Throws with the reason; returns its layout. */
export function checkMtpSideLoadFile(file: GgufFile): { arch: string; trunkLayers: number; prefix: string } {
  const kv = file.kv, arch = String(kv.get('general.architecture') ?? '');
  if (arch !== 'qwen35') throw Error(`gguf mtp: a side-load layer is wired for qwen35 only, this file is '${arch}'`);
  const blocks = kvNum(kv.get(`${arch}.block_count`)), nextn = kvNum(kv.get(`${arch}.nextn_predict_layers`));
  if (blocks === undefined || nextn === undefined) throw Error(`gguf mtp: ${arch}.block_count and ${arch}.nextn_predict_layers are required`);
  if (nextn !== 1) throw Error(`gguf mtp: the side-load has ${nextn} nextn (MTP) layers; the engine drafts with exactly one`);
  const trunkLayers = blocks - nextn, prefix = `blk.${trunkLayers}.`;
  if (!(Number.isInteger(trunkLayers) && trunkLayers > 0)) throw Error(`gguf mtp: block_count ${blocks} leaves no trunk layers`);
  if (file.tensors.size === 0) throw Error('gguf mtp: the side-load holds no tensors');
  for (const name of file.tensors.keys()) if (!name.startsWith(prefix)) throw Error(`gguf mtp: ${name} is not a tensor of the MTP layer ${prefix}* (a side-load holds that layer only)`);
  for (const t of ['nextn.eh_proj.weight', 'nextn.enorm.weight', 'nextn.hnorm.weight', 'nextn.shared_head_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight',
    'ffn_gate.weight', 'ffn_up.weight', 'ffn_down.weight', 'attn_norm.weight', 'post_attention_norm.weight', 'attn_q_norm.weight', 'attn_k_norm.weight']) {
    if (!file.tensors.has(prefix + t)) throw Error(`gguf mtp: ${prefix}${t} is missing`);
  }
  return { arch, trunkLayers, prefix };
}

/** Check a side-load against the trunk it attaches to: same architecture, trunk depth and shared hyperparameters, and a trunk without an MTP layer of its own. */
export function checkMtpSideLoadFits(side: GgufFile, trunk: GgufFile): void {
  const s = checkMtpSideLoadFile(side), tArch = String(trunk.kv.get('general.architecture') ?? '');
  if (tArch !== s.arch) throw Error(`gguf mtp: the side-load is '${s.arch}', the trunk is '${tArch}'`);
  const tBlocks = kvNum(trunk.kv.get(`${tArch}.block_count`)) ?? 0, tNextn = kvNum(trunk.kv.get(`${tArch}.nextn_predict_layers`)) ?? 0;
  if (tNextn > 0) throw Error('gguf mtp: the trunk file already holds its own MTP layer; load it without ggufMtpSource');
  if (tBlocks !== s.trunkLayers) throw Error(`gguf mtp: the side-load is layer blk.${s.trunkLayers} of a ${s.trunkLayers} layer trunk, this trunk has ${tBlocks} layers`);
  for (const k of MTP_SIDELOAD_MATCH_KEYS) {
    const a = side.kv.get(`${s.arch}.${k}`), b = trunk.kv.get(`${s.arch}.${k}`);
    if (a === undefined || b === undefined) continue;
    if (JSON.stringify(a) !== JSON.stringify(b)) throw Error(`gguf mtp: ${s.arch}.${k} is ${String(a)} in the side-load and ${String(b)} in the trunk`);
  }
}

/** Open an MTP side-load GGUF (URL, bytes, Blob / File): its header and tensor readers. Tensor bytes stream later, through the engine's loader. */
export async function loadGgufMtpSideLoad(source: GgufSource, o: GgufLoadOptions = {}): Promise<GgufMtpSideLoad> {
  const src = await openGgufSource(source, o);
  try {
    const file = await parseGguf(src, { signal: o.signal });
    const { arch, trunkLayers, prefix } = checkMtpSideLoadFile(file);
    const quantTypes: Record<string, number> = {};
    let tensorBytes = 0, end = 0;
    for (const t of file.tensors.values()) { const n = ggmlTypeName(t.type); quantTypes[n] = (quantTypes[n] ?? 0) + 1; tensorBytes += Math.max(0, t.byteLength); end = Math.max(end, t.absOffset + Math.max(0, t.byteLength)); }
    const mats = [...file.tensors.values()].filter((t) => t.ne.length === 2).map((t) => ggmlTypeName(t.type));
    const quant = kvStr(file.kv.get('youxai.mtp.quant')) ?? [...new Set(mats)].join('+');
    return { ...tensorReader(src, file), info: { arch, name: String(file.kv.get('general.name') ?? ''), trunkLayers, prefix, tensorBytes, quantTypes, quant,
      sourceName: kvStr(file.kv.get('youxai.mtp.source.name')), sourceSha256: kvStr(file.kv.get('youxai.mtp.source.sha256')), fileLabel: src.label, headerBytes: file.headerBytesFetched, fileBytes: src.size ?? (end || null) } };
  } catch (err) {
    if (src !== source) await src.close?.().catch(() => {});
    throw err;
  }
}

/**
 * Undo llama.cpp's RoPE row permutation of `attn_q` / `attn_k` for the `llama` architecture (convert_hf_to_gguf.py permute()): GGUF row
 * 2t + h of a head holds Hugging Face row h * (headDim / 2) + t. The engine rotates half-split (Hugging Face) pairs, so the rows are put
 * back. Rows are independent quantized runs, so this moves whole rows of bytes and is exact. The permutation stays inside a head, so a run of
 * whole heads (one streaming chunk) unpermutes on its own: pass its rows and its head count. `out` (a reused scratch, at least raw.length B)
 * receives the result when given; the return value is always a view of exactly raw.length bytes.
 */
export function unpermuteRopeRows(raw: Uint8Array, type: number, K: number, rows: number, nHeads: number, out?: Uint8Array): Uint8Array {
  const rb = rowBytes(type, K), hd = rows / nHeads;
  if (!Number.isInteger(hd) || hd % 2) throw Error(`gguf: ${rows} rows do not split into ${nHeads} even heads`);
  if (raw.length !== rows * rb) throw Error(`gguf: ${raw.length} B is not ${rows} rows of ${rb} B`);
  if (out && out.length < raw.length) throw Error(`gguf: unpermute scratch is ${out.length} B, need ${raw.length}`);
  out = out ? out.subarray(0, raw.length) : new Uint8Array(raw.length);
  const half = hd / 2;
  for (let h = 0; h < nHeads; h++) for (let i = 0; i < hd; i++) {
    const hf = h * hd + i;                        // Hugging Face row
    const t = i % half, hh = i >= half ? 1 : 0;   // position in the head: pair index and which half
    const gg = h * hd + 2 * t + hh;               // GGUF row
    out.set(raw.subarray(gg * rb, (gg + 1) * rb), hf * rb);
  }
  return out;
}

/** The tensor names one dense layer needs, and which are optional. */
export function denseLayerTensors(file: GgufFile, i: number): { qkv: string[]; fusedQkv: boolean; gate: string | null; up: string; fusedGateUp: boolean } {
  const p = `blk.${i}.`;
  const fusedQkv = file.tensors.has(p + 'attn_qkv.weight');
  const hasGate = file.tensors.has(p + 'ffn_gate.weight');
  return { qkv: fusedQkv ? [p + 'attn_qkv.weight'] : [p + 'attn_q.weight', p + 'attn_k.weight', p + 'attn_v.weight'], fusedQkv, gate: hasGate ? p + 'ffn_gate.weight' : null, up: p + 'ffn_up.weight', fusedGateUp: !hasGate };
}

