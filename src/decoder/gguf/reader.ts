// SPDX-License-Identifier: Apache-2.0
// Zero-dependency, zero-WASM GGUF v2/v3 reader. Reads the header and the tensor table of a standard, unmodified Hugging Face
import { fileChangedError } from '../errors';

/** Strip optional weak-validator prefix (W/) and whitespace before comparing ETags. */
export function normalizeEtag(etag: string | null | undefined): string | null {
  if (!etag) return null;
  const t = etag.trim();
  if (!t) return null;
  const stripped = t.startsWith('W/') || t.startsWith('w/') ? t.slice(2).trim() : t;
  return stripped || null;
}
// `.gguf` from an HTTP(S) URL (Range requests), an ArrayBuffer / Uint8Array, or a Blob / File (OPFS, <input type=file>).
// Only header bytes are fetched here; tensor bytes are read later, one tensor at a time, by the engine's weight loader.
//
// Layout (ggml/include/gguf.h): u32 'GGUF', u32 version (2 or 3), u64 n_tensors, u64 n_kv, n_kv x (string key, u32 type, value);
// then n_tensors x (string name, u32 n_dims, u64 ne[n_dims], u32 ggml_type, u64 offset); the data section starts at the info end
// rounded up to general.alignment (default 32). ne[0] is the innermost (contiguous) dimension.
// Ported from the proven reader in the browser MoE lab (same format facts, single shard only).

export interface GgmlTypeInfo { name: string; blockSize: number; typeSize: number }

/** ggml_type -> block geometry (ggml type_traits). Unknown ids parse fine but cannot be loaded. */
export const GGML_TYPES: Readonly<Record<number, GgmlTypeInfo>> = {
  0: { name: 'F32', blockSize: 1, typeSize: 4 },
  1: { name: 'F16', blockSize: 1, typeSize: 2 },
  2: { name: 'Q4_0', blockSize: 32, typeSize: 18 },
  3: { name: 'Q4_1', blockSize: 32, typeSize: 20 },
  6: { name: 'Q5_0', blockSize: 32, typeSize: 22 },
  7: { name: 'Q5_1', blockSize: 32, typeSize: 24 },
  8: { name: 'Q8_0', blockSize: 32, typeSize: 34 },
  10: { name: 'Q2_K', blockSize: 256, typeSize: 84 },
  11: { name: 'Q3_K', blockSize: 256, typeSize: 110 },
  12: { name: 'Q4_K', blockSize: 256, typeSize: 144 },
  13: { name: 'Q5_K', blockSize: 256, typeSize: 176 },
  14: { name: 'Q6_K', blockSize: 256, typeSize: 210 },
  15: { name: 'Q8_K', blockSize: 256, typeSize: 292 },
  20: { name: 'IQ4_NL', blockSize: 32, typeSize: 18 },
  23: { name: 'IQ4_XS', blockSize: 256, typeSize: 136 },
  30: { name: 'BF16', blockSize: 1, typeSize: 2 },
  // ggml TQ1_0 (34): block_tq1_0 { uint8_t qs[48]; uint8_t qh[4]; ggml_half d; }, 256 ternary weights, 5 trits per byte (1.6875 bpw).
  34: { name: 'TQ1_0', blockSize: 256, typeSize: 54 },
  // ggml TQ2_0 (35): block_tq2_0 { uint8_t qs[64]; ggml_half d; }, 256 ternary weights, 2 bits each (code - 1, 2.0625 bpw).
  35: { name: 'TQ2_0', blockSize: 256, typeSize: 66 },
  // PrismML llama.cpp fork (ggml.h GGML_TYPE_Q1_0 = 41): block_q1_0 { ggml_half d; uint8_t qs[16]; }, 128 sign bits per f16 scale.
  41: { name: 'Q1_0', blockSize: 128, typeSize: 18 },
  // Upstream llama.cpp (b11556+) GGML_TYPE_Q2_0 = 42: block_q2_0 { ggml_half d; uint8_t qs[16]; }, 64 two-bit codes per f16 scale (00 = -1, 01 = 0, 10 = +1, 11 = +2).
  42: { name: 'Q2_0', blockSize: 64, typeSize: 18 },
  // PrismML fork: PQ2_0 = 142 is the Q2_0 codec at group 128 (block_pq2_0 { ggml_half d; uint8_t qs[32]; }); PTQ1_0 = 143 packs dense trits (5 per byte, 28 B per 128).
  142: { name: 'PQ2_0', blockSize: 128, typeSize: 34 },
  143: { name: 'PTQ1_0', blockSize: 128, typeSize: 28 },
};
export const GGML = {
  F32: 0, F16: 1, Q4_0: 2, Q4_1: 3, Q5_0: 6, Q5_1: 7, Q8_0: 8, Q2_K: 10, Q3_K: 11, Q4_K: 12, Q5_K: 13, Q6_K: 14, IQ4_NL: 20, IQ4_XS: 23, BF16: 30, TQ1_0: 34, TQ2_0: 35, Q1_0: 41, Q2_0: 42, PQ2_0: 142, PTQ1_0: 143,
} as const;
export const ggmlTypeName = (t: number): string => GGML_TYPES[t]?.name ?? `type${t}`;

/** Bytes of one row of ne0 elements of type t. */
export function rowBytes(t: number, ne0: number): number {
  const ti = GGML_TYPES[t];
  if (!ti) throw Error(`gguf: unknown ggml type ${t}`);
  if (ne0 % ti.blockSize !== 0) throw Error(`gguf: a row of ${ne0} is not a whole number of ${ti.name} blocks (${ti.blockSize})`);
  return (ne0 / ti.blockSize) * ti.typeSize;
}

export interface ByteSource {
  /** Exactly `length` bytes at `offset`, or fewer only at end of file. */
  read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>;
  /**
   * Optional zero-garbage read: up to dst.length bytes at `offset` written INTO dst's memory, returning a view of the bytes read (fewer only at
   * end of file). The view may sit on a NEW ArrayBuffer object over the same memory (a BYOB stream read transfers the buffer and detaches
   * dst), so the caller keeps using the returned view's buffer as its scratch from then on.
   */
  readInto?(offset: number, dst: Uint8Array, signal?: AbortSignal): Promise<Uint8Array>;
  readonly label: string;
  /** Total size when known (Blob / memory); URLs learn it lazily. */
  size?: number;
  /** HTTP ETag header if learned from a response. */
  etag?: string;
  /** HTTP Last-Modified header if learned from a response. */
  lastModified?: string;
  /** Cache status reported by OPFS-backed sources ('hit' | 'miss-cached' | 'partial-resumed'). */
  cacheStatus?: string;
  /** True when backed by an already-resident Uint8Array (no I/O coalescing needed). */
  readonly inMemory?: boolean;
  /** Optional lifecycle hook called once all model tensors finish loading (commits tee cache). */
  finalize?(signal?: AbortSignal): Promise<void>;
  /** Optional lifecycle hook called in finally on both success and failure (flushes partial state, releases locks/handles). */
  close?(): Promise<void>;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (!signal?.aborted) return;
  if (typeof signal.throwIfAborted === 'function') signal.throwIfAborted();
  throw signal.reason ?? new Error('gguf: load aborted');
}

function combineSignals(a?: AbortSignal, b?: AbortSignal): { signal?: AbortSignal; cleanup(): void } {
  if (!a && !b) return { signal: undefined, cleanup() {} };
  if (!a) return { signal: b, cleanup() {} };
  if (!b) return { signal: a, cleanup() {} };
  if (a === b) return { signal: a, cleanup() {} };
  const ac = new AbortController();
  const onAbortA = () => ac.abort(a.reason);
  const onAbortB = () => ac.abort(b.reason);
  if (a.aborted) { ac.abort(a.reason); return { signal: ac.signal, cleanup() {} }; }
  if (b.aborted) { ac.abort(b.reason); return { signal: ac.signal, cleanup() {} }; }
  a.addEventListener('abort', onAbortA, { once: true });
  b.addEventListener('abort', onAbortB, { once: true });
  return {
    signal: ac.signal,
    cleanup() {
      a.removeEventListener('abort', onAbortA);
      b.removeEventListener('abort', onAbortB);
    },
  };
}

export function bytesSource(bytes: Uint8Array, label = 'memory'): ByteSource {
  return {
    label,
    size: bytes.length,
    inMemory: true,
    read: async (o, n, signal) => { throwIfAborted(signal); return bytes.subarray(o, Math.min(bytes.length, o + n)); },
  };
}

export interface BlobLike {
  readonly size: number;
  slice(start: number, end: number): {
    arrayBuffer(): Promise<ArrayBuffer>;
    stream?(): ReadableStream<Uint8Array>;
  };
}
export function blobSource(blob: BlobLike, label = 'blob'): ByteSource {
  return {
    label,
    size: blob.size,
    read: async (o, n, signal) => {
      throwIfAborted(signal);
      if (n <= 0 || o >= blob.size) return new Uint8Array(0);
      const out = new Uint8Array(await blob.slice(o, Math.min(blob.size, o + n)).arrayBuffer());
      throwIfAborted(signal);
      return out;
    },
    async readInto(o, dst, signal) {
      throwIfAborted(signal);
      const avail = Math.max(0, Math.min(dst.length, blob.size - o));
      if (avail <= 0) return dst.subarray(0, 0);
      const sl = blob.slice(o, o + avail);
      let reader: ReadableStreamBYOBReader | null = null;
      try {
        const st = typeof sl.stream === 'function' ? sl.stream() : null;
        reader = st ? st.getReader({ mode: 'byob' }) : null;
      } catch {
        reader = null;
      }
      if (!reader) {
        const b = new Uint8Array(await sl.arrayBuffer());
        throwIfAborted(signal);
        const take = Math.min(b.length, avail);
        dst.set(take === b.length ? b : b.subarray(0, take), 0);
        return dst.subarray(0, take);
      }
      let buf = dst.buffer as ArrayBuffer;
      let got = 0;
      const off = dst.byteOffset;
      const onAbort = () => { reader!.cancel(signal?.reason).catch(() => undefined); };
      signal?.addEventListener('abort', onAbort, { once: true });
      try {
        while (got < avail) {
          throwIfAborted(signal);
          const { value, done } = await reader.read(new Uint8Array(buf, off + got, avail - got));
          if (value) { buf = value.buffer as ArrayBuffer; got += value.byteLength; }
          if (done) break;
        }
        throwIfAborted(signal);
      } finally {
        signal?.removeEventListener('abort', onAbort);
        if (got >= avail || signal?.aborted) await reader.cancel().catch(() => undefined);
        reader.releaseLock();
      }
      return new Uint8Array(buf, off, got);
    },
  };
}

/** HTTP Range source. A 200 reply (server ignored Range) cancels the response body and throws: pulling the full file per request would OOM. */
export function httpRangeSource(
  url: string,
  opts: {
    fetch?: typeof fetch;
    headers?: Record<string, string>;
    cache?: RequestCache;
    signal?: AbortSignal;
    /** Throw FILE_CHANGED if ETag (sans W/), Last-Modified (when no ETag is visible), or total size changes across Range responses. */
    sameFile?: boolean;
    expectedEtag?: string | null;
    expectedLastModified?: string | null;
    expectedSize?: number | null;
  } = {},
): ByteSource {
  // Default to cache: 'no-store' on global fetch so Chrome's HTTP cache does not restart concurrent 32 MiB Range requests;
  // a caller-provided fetch or explicit cache option always wins.
  const f = opts.fetch ?? ((i: RequestInfo | URL, init?: RequestInit) => fetch(i, { cache: 'no-store', ...init }));
  let pinnedEtag = normalizeEtag(opts.expectedEtag);
  let pinnedLm = opts.expectedLastModified?.trim() || null;
  let pinnedSize = opts.expectedSize && opts.expectedSize > 0 ? opts.expectedSize : null;
  const checkResponseIdentity = async (r: Response): Promise<void> => {
    const cr = /\/(\d+)$/.exec(r.headers.get('content-range') ?? '');
    const crSize = cr ? Number(cr[1]) : null;
    const rawEt = r.headers.get('etag');
    const normEt = normalizeEtag(rawEt);
    const lm = r.headers.get('last-modified')?.trim() || null;
    if (opts.sameFile) {
      const sizeDrift = crSize !== null && pinnedSize !== null && crSize !== pinnedSize;
      const etagDrift = normEt !== null && pinnedEtag !== null && normEt !== pinnedEtag;
      const lmDrift = (normEt === null || pinnedEtag === null) && lm !== null && pinnedLm !== null && lm !== pinnedLm;
      if (sizeDrift || etagDrift || lmDrift) {
        await r.body?.cancel?.().catch(() => undefined);
        const detail = sizeDrift
          ? `size ${pinnedSize} -> ${crSize}`
          : etagDrift
            ? `etag ${pinnedEtag} -> ${normEt}`
            : `last-modified ${pinnedLm} -> ${lm}`;
        throw fileChangedError(url, detail);
      }
    }
    if (crSize !== null && crSize > 0) {
      src.size = crSize;
      if (pinnedSize === null) pinnedSize = crSize;
    }
    if (rawEt) {
      src.etag = rawEt;
      if (pinnedEtag === null && normEt !== null) pinnedEtag = normEt;
    }
    if (lm) {
      src.lastModified = lm;
      if (pinnedLm === null) pinnedLm = lm;
    }
  };
  const src: ByteSource = {
    label: url,
    async read(o, n, callSignal) {
      if (n <= 0) return new Uint8Array(0);
      const { signal, cleanup } = combineSignals(opts.signal, callSignal);
      try {
        throwIfAborted(signal);
        const init: RequestInit = { headers: { ...opts.headers, Range: `bytes=${o}-${o + n - 1}` } };
        if (opts.cache !== undefined) init.cache = opts.cache;
        if (signal) init.signal = signal;
        const r = await f(url, init);
        if (r.status === 416) { await r.body?.cancel?.().catch(() => undefined); return new Uint8Array(0); }
        if (r.status !== 206) {
          await r.body?.cancel?.().catch(() => undefined);
          throw Error(`gguf: ${url} answered ${r.status} to a Range request (want 206)`);
        }
        await checkResponseIdentity(r);
        return new Uint8Array(await r.arrayBuffer());
      } finally {
        cleanup();
      }
    },
    // The weight loader's path: the Range reply is read with a BYOB reader straight into the caller's scratch, so a model load allocates no
    // per-request ArrayBuffer for the JS heap to collect. A runtime whose fetch body is not a byte stream falls back to one arrayBuffer() copy.
    async readInto(o, dst, callSignal) {
      const n = dst.length;
      if (n <= 0) return dst.subarray(0, 0);
      const { signal, cleanup } = combineSignals(opts.signal, callSignal);
      try {
        throwIfAborted(signal);
        const init: RequestInit = { headers: { ...opts.headers, Range: `bytes=${o}-${o + n - 1}` } };
        if (opts.cache !== undefined) init.cache = opts.cache;
        if (signal) init.signal = signal;
        const r = await f(url, init);
        if (r.status === 416) { await r.body?.cancel?.().catch(() => undefined); return dst.subarray(0, 0); }
        if (r.status !== 206) {
          await r.body?.cancel?.().catch(() => undefined);
          throw Error(`gguf: ${url} answered ${r.status} to a Range request (want 206)`);
        }
        await checkResponseIdentity(r);
        let reader: ReadableStreamBYOBReader | null = null;
        try { reader = r.body ? r.body.getReader({ mode: 'byob' }) : null; } catch { reader = null; }
        if (!reader) {
          const b = new Uint8Array(await r.arrayBuffer()), take = Math.min(b.length, n);
          dst.set(b.subarray(0, take)); return dst.subarray(0, take);
        }
        let buf = dst.buffer as ArrayBuffer, got = 0;
        const off = dst.byteOffset;
        const onAbort = () => { reader!.cancel(signal?.reason).catch(() => undefined); };
        signal?.addEventListener('abort', onAbort, { once: true });
        try {
          while (got < n) {
            throwIfAborted(signal);
            const { value, done } = await reader.read(new Uint8Array(buf, off + got, n - got));
            if (value) { buf = value.buffer as ArrayBuffer; got += value.byteLength; }
            if (done) break;
          }
          throwIfAborted(signal);
        } finally {
          signal?.removeEventListener('abort', onAbort);
          if (got >= n || signal?.aborted) await reader.cancel().catch(() => undefined); // drop any excess or aborted tail
          reader.releaseLock();
        }
        return new Uint8Array(buf, off, got);
      } finally {
        cleanup();
      }
    },
  };
  return src;
}

/** Anything `loadGguf` accepts as a model: URL string / URL, bytes, or a Blob / File. */
export type GgufSource = string | URL | ArrayBuffer | ArrayBufferView | Blob | ByteSource;

export function toByteSource(s: GgufSource, o: { fetch?: typeof fetch; fetchCache?: RequestCache; signal?: AbortSignal } = {}): ByteSource {
  if (typeof s === 'string' || s instanceof URL) return httpRangeSource(String(s), { fetch: o.fetch, cache: o.fetchCache, signal: o.signal });
  if (s instanceof ArrayBuffer) return bytesSource(new Uint8Array(s));
  if (ArrayBuffer.isView(s)) return bytesSource(new Uint8Array(s.buffer, s.byteOffset, s.byteLength));
  if (typeof (s as ByteSource).read === 'function') return s as ByteSource;
  const b = s as Blob;
  return blobSource(b, (b as File).name ?? 'blob');
}

const UTF8 = new TextDecoder('utf-8');

const UTF8_CODES = new Uint16Array(64);
/** Fast UTF-8 string decode: handles 1-byte ASCII and 2-byte UTF-8 (including GPT-2 BPE U+0100..U+0143) without crossing TextDecoder. */
function decodeUtf8(buf: Uint8Array, off: number, n: number): string {
  if (n === 0) return '';
  if (n <= 64) {
    let outLen = 0;
    const end = off + n;
    for (let i = off; i < end; ) {
      const b0 = buf[i++];
      if (b0 < 0x80) {
        UTF8_CODES[outLen++] = b0;
      } else if (b0 >= 0xc2 && b0 <= 0xdf && i < end) {
        const b1 = buf[i++];
        if ((b1 & 0xc0) !== 0x80) return UTF8.decode(buf.subarray(off, end));
        UTF8_CODES[outLen++] = ((b0 & 0x1f) << 6) | (b1 & 0x3f);
      } else {
        return UTF8.decode(buf.subarray(off, end));
      }
    }
    if (outLen === 1) return String.fromCharCode(UTF8_CODES[0]);
    if (outLen === 2) return String.fromCharCode(UTF8_CODES[0], UTF8_CODES[1]);
    if (outLen === 3) return String.fromCharCode(UTF8_CODES[0], UTF8_CODES[1], UTF8_CODES[2]);
    if (outLen === 4) return String.fromCharCode(UTF8_CODES[0], UTF8_CODES[1], UTF8_CODES[2], UTF8_CODES[3]);
    return String.fromCharCode.apply(null, UTF8_CODES.subarray(0, outLen) as unknown as number[]);
  }
  return UTF8.decode(buf.subarray(off, off + n));
}

/** Forward-only reader that fetches in growing chunks and decodes buffered scalars/arrays synchronously. */
class Cursor {
  pos = 0;
  private buf = new Uint8Array(0);
  private dv = new DataView(this.buf.buffer, 0, 0);
  private bufStart = 0;
  constructor(private src: ByteSource, private chunk: number, private maxChunk: number, private signal?: AbortSignal) {}
  get fetched(): number { return this.bufStart + this.buf.length; }
  has(n: number): boolean { return this.pos + n <= this.bufStart + this.buf.length; }
  async ensure(n: number): Promise<void> {
    if (this.pos + n <= this.bufStart + this.buf.length) return;
    while (this.pos + n > this.bufStart + this.buf.length) {
      throwIfAborted(this.signal);
      const have = this.bufStart + this.buf.length;
      const more = await this.src.read(have, Math.max(this.chunk, this.pos + n - have), this.signal);
      if (more.length === 0) throw Error(`gguf: ${this.src.label} ended at byte ${have} inside the header`);
      const keepFrom = Math.min(this.pos, have) - this.bufStart;
      const tail = this.buf.subarray(keepFrom);
      const nb = new Uint8Array(tail.length + more.length);
      nb.set(tail, 0); nb.set(more, tail.length);
      this.bufStart += keepFrom; this.buf = nb;
      this.dv = new DataView(nb.buffer, nb.byteOffset, nb.byteLength);
      this.chunk = Math.min(this.maxChunk, this.chunk * 2);
    }
  }
  u8Sync(): number { const v = this.buf[this.pos - this.bufStart]; this.pos += 1; return v; }
  i8Sync(): number { const v = this.dv.getInt8(this.pos - this.bufStart); this.pos += 1; return v; }
  u16Sync(): number { const v = this.dv.getUint16(this.pos - this.bufStart, true); this.pos += 2; return v; }
  i16Sync(): number { const v = this.dv.getInt16(this.pos - this.bufStart, true); this.pos += 2; return v; }
  u32Sync(): number { const v = this.dv.getUint32(this.pos - this.bufStart, true); this.pos += 4; return v; }
  i32Sync(): number { const v = this.dv.getInt32(this.pos - this.bufStart, true); this.pos += 4; return v; }
  f32Sync(): number { const v = this.dv.getFloat32(this.pos - this.bufStart, true); this.pos += 4; return v; }
  f64Sync(): number { const v = this.dv.getFloat64(this.pos - this.bufStart, true); this.pos += 8; return v; }
  u64Sync(): number {
    const o = this.pos - this.bufStart;
    const lo = this.dv.getUint32(o, true), hi = this.dv.getUint32(o + 4, true);
    if (hi > 0x1fffff) throw Error(`gguf: u64 exceeds 2^53`);
    this.pos += 8;
    return hi * 4294967296 + lo;
  }
  i64Sync(): number {
    const o = this.pos - this.bufStart;
    const lo = this.dv.getUint32(o, true), hi = this.dv.getInt32(o + 4, true);
    if (hi > 0x1fffff || hi < -0x200000) throw Error(`gguf: i64 exceeds 2^53`);
    const v = hi * 4294967296 + lo;
    if (v > Number.MAX_SAFE_INTEGER || v < -Number.MAX_SAFE_INTEGER) throw Error(`gguf: i64 ${v} exceeds 2^53`);
    this.pos += 8;
    return v;
  }
  /** Try decoding a length-prefixed string synchronously if both length and bytes are buffered; returns null if ensure() is needed. */
  tryStrSync(): string | null {
    const avail = this.bufStart + this.buf.length - this.pos;
    if (avail < 8) return null;
    const o = this.pos - this.bufStart;
    const lo = this.dv.getUint32(o, true), hi = this.dv.getUint32(o + 4, true);
    if (hi !== 0 || lo > 1 << 30) return null;
    if (avail < 8 + lo) return null;
    this.pos += 8 + lo;
    return decodeUtf8(this.buf, o + 8, lo);
  }
  async u8() { if (!this.has(1)) await this.ensure(1); return this.u8Sync(); }
  async i8() { if (!this.has(1)) await this.ensure(1); return this.i8Sync(); }
  async u16() { if (!this.has(2)) await this.ensure(2); return this.u16Sync(); }
  async i16() { if (!this.has(2)) await this.ensure(2); return this.i16Sync(); }
  async u32() { if (!this.has(4)) await this.ensure(4); return this.u32Sync(); }
  async i32() { if (!this.has(4)) await this.ensure(4); return this.i32Sync(); }
  async f32() { if (!this.has(4)) await this.ensure(4); return this.f32Sync(); }
  async f64() { if (!this.has(8)) await this.ensure(8); return this.f64Sync(); }
  async u64(): Promise<number> { if (!this.has(8)) await this.ensure(8); return this.u64Sync(); }
  async i64(): Promise<number> { if (!this.has(8)) await this.ensure(8); return this.i64Sync(); }
  async str(): Promise<string> {
    const fast = this.tryStrSync();
    if (fast !== null) return fast;
    const n = await this.u64();
    if (n > 1 << 30) throw Error(`gguf: string of ${n} bytes`);
    if (!this.has(n)) await this.ensure(n);
    const o = this.pos - this.bufStart;
    this.pos += n;
    return decodeUtf8(this.buf, o, n);
  }
}

export const GGUF_MAGIC = 0x46554747; // 'GGUF' little endian
export const GGUF_VALUE = { U8: 0, I8: 1, U16: 2, I16: 3, U32: 4, I32: 5, F32: 6, BOOL: 7, STRING: 8, ARRAY: 9, U64: 10, I64: 11, F64: 12 } as const;
export type GgufValue = number | boolean | string | unknown[];

const SCALAR_BYTES: Readonly<Record<number, number>> = {
  [GGUF_VALUE.U8]: 1, [GGUF_VALUE.I8]: 1, [GGUF_VALUE.BOOL]: 1,
  [GGUF_VALUE.U16]: 2, [GGUF_VALUE.I16]: 2,
  [GGUF_VALUE.U32]: 4, [GGUF_VALUE.I32]: 4, [GGUF_VALUE.F32]: 4,
  [GGUF_VALUE.U64]: 8, [GGUF_VALUE.I64]: 8, [GGUF_VALUE.F64]: 8,
};

async function readScalar(c: Cursor, t: number): Promise<number | boolean | string> {
  switch (t) {
    case GGUF_VALUE.U8: return c.u8();
    case GGUF_VALUE.I8: return c.i8();
    case GGUF_VALUE.U16: return c.u16();
    case GGUF_VALUE.I16: return c.i16();
    case GGUF_VALUE.U32: return c.u32();
    case GGUF_VALUE.I32: return c.i32();
    case GGUF_VALUE.F32: return c.f32();
    case GGUF_VALUE.BOOL: return (await c.u8()) !== 0;
    case GGUF_VALUE.STRING: return c.str();
    case GGUF_VALUE.U64: return c.u64();
    case GGUF_VALUE.I64: return c.i64();
    case GGUF_VALUE.F64: return c.f64();
    default: throw Error(`gguf: unknown value type ${t} at ${c.pos}`);
  }
}

async function readValue(c: Cursor, t: number): Promise<GgufValue> {
  if (t !== GGUF_VALUE.ARRAY) return readScalar(c, t);
  const at = await c.u32(), n = await c.u64();
  if (at === GGUF_VALUE.ARRAY) throw Error('gguf: nested arrays are not used by any GGUF writer');
  const out: unknown[] = new Array(n);
  if (at === GGUF_VALUE.STRING) {
    for (let i = 0; i < n; i++) {
      const s = c.tryStrSync();
      out[i] = s !== null ? s : await c.str();
    }
    return out;
  }
  const sz = SCALAR_BYTES[at];
  if (sz !== undefined) {
    const batch = 65536;
    for (let i = 0; i < n; ) {
      const take = Math.min(batch, n - i);
      if (!c.has(take * sz)) await c.ensure(take * sz);
      const end = i + take;
      switch (at) {
        case GGUF_VALUE.U8: for (; i < end; i++) out[i] = c.u8Sync(); break;
        case GGUF_VALUE.I8: for (; i < end; i++) out[i] = c.i8Sync(); break;
        case GGUF_VALUE.BOOL: for (; i < end; i++) out[i] = c.u8Sync() !== 0; break;
        case GGUF_VALUE.U16: for (; i < end; i++) out[i] = c.u16Sync(); break;
        case GGUF_VALUE.I16: for (; i < end; i++) out[i] = c.i16Sync(); break;
        case GGUF_VALUE.U32: for (; i < end; i++) out[i] = c.u32Sync(); break;
        case GGUF_VALUE.I32: for (; i < end; i++) out[i] = c.i32Sync(); break;
        case GGUF_VALUE.F32: for (; i < end; i++) out[i] = c.f32Sync(); break;
        case GGUF_VALUE.U64: for (; i < end; i++) out[i] = c.u64Sync(); break;
        case GGUF_VALUE.I64: for (; i < end; i++) out[i] = c.i64Sync(); break;
        case GGUF_VALUE.F64: for (; i < end; i++) out[i] = c.f64Sync(); break;
      }
    }
    return out;
  }
  for (let i = 0; i < n; i++) out[i] = await readScalar(c, at);
  return out;
}

export interface GgufTensorInfo {
  name: string;
  /** ne[0] innermost (contiguous), GGML order: a linear weight is [K, rows]. */
  ne: number[];
  type: number;
  /** Absolute byte offset in the file. */
  absOffset: number;
  byteLength: number;
}

export interface GgufFile {
  version: number;
  label: string;
  kv: Map<string, GgufValue>;
  tensors: Map<string, GgufTensorInfo>;
  alignment: number;
  dataStart: number;
  headerBytesFetched: number;
}

export async function parseGguf(src: ByteSource, o: { chunk?: number; maxChunk?: number; signal?: AbortSignal } = {}): Promise<GgufFile> {
  const c = new Cursor(src, o.chunk ?? 4 << 20, o.maxChunk ?? 16 << 20, o.signal);
  const magic = await c.u32();
  if (magic !== GGUF_MAGIC) throw Error(`gguf: ${src.label} has magic 0x${magic.toString(16)}, not GGUF`);
  const version = await c.u32();
  if (version !== 2 && version !== 3) throw Error(`gguf: ${src.label} is GGUF v${version}; v2 and v3 are supported`);
  const nTensors = await c.u64(), nKv = await c.u64();
  const kv = new Map<string, GgufValue>();
  for (let i = 0; i < nKv; i++) {
    const key = await c.str();
    kv.set(key, await readValue(c, await c.u32()));
  }
  const al = kv.get('general.alignment');
  const alignment = typeof al === 'number' ? al : 32;
  if (alignment <= 0 || (alignment & (alignment - 1)) !== 0) throw Error(`gguf: alignment ${alignment} is not a power of two`);
  const raw: { name: string; ne: number[]; type: number; offset: number }[] = [];
  for (let i = 0; i < nTensors; i++) {
    const name = await c.str();
    const nd = await c.u32();
    if (nd < 1 || nd > 4) throw Error(`gguf: tensor ${name} has ${nd} dims`);
    const ne: number[] = [];
    for (let d = 0; d < nd; d++) ne.push(await c.u64());
    const type = await c.u32();
    const offset = await c.u64();
    raw.push({ name, ne, type, offset });
  }
  const dataStart = Math.ceil(c.pos / alignment) * alignment;
  const tensors = new Map<string, GgufTensorInfo>();
  for (const t of raw) {
    const n = t.ne.reduce((a, b) => a * b, 1);
    const ti = GGML_TYPES[t.type];
    tensors.set(t.name, { name: t.name, ne: t.ne, type: t.type, absOffset: dataStart + t.offset, byteLength: ti ? rowBytes(t.type, t.ne[0]) * (n / t.ne[0]) : -1 });
  }
  return { version, label: src.label, kv, tensors, alignment, dataStart, headerBytesFetched: c.fetched };
}
