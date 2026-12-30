// SPDX-License-Identifier: Apache-2.0
// Opt-in Origin Private File System (OPFS) cache for GGUF URL sources (`cache: 'opfs'`).
// Off by default so gigabytes are never stored silently. Tees HTTP Range reads to OPFS while loading
// (no extra first-visit download pass), tracks written byte intervals for resume after a broken download,
// checks optional full-file SHA-256 once on save and checks size, stored sha256 metadata, and three
// 64 KiB sample slices (first, middle, last) on later hits (interior damage outside those samples is not
// detected on a hit), coordinates concurrent tabs via Web Locks, and serves cached reads through pooled
// BYOB / SyncAccessHandle buffers.

import { blobSource, httpRangeSource, normalizeEtag, type ByteSource } from './reader';
import { fileChangedError, storageQuotaError } from '../errors';

export const OPFS_CACHE_DIR = 'youxai-gguf-cache';
const META_VERSION = 2;
const FINGERPRINT_SLICE = 65536;
const GAP_CHUNK = 8 << 20;
const DEFAULT_CHECKPOINT_BYTES = 256 << 20;

export interface OpfsCacheOptions {
  mode: 'opfs';
  /** Caller-pinned revision (commit hash or tag). Combined with canonical URL into one cache entry. */
  revision?: string;
  /** Optional expected full-file SHA-256 hex digest verified once before marking complete; later hits check size, stored sha256 metadata, and a 3 x 64 KiB sample fingerprint. */
  sha256?: string;
  /** Call navigator.storage.persist() before storing (default false; offered, never forced). */
  persist?: boolean;
  /** Send a conditional HEAD check when online to compare size, ETag (sans W/), or Last-Modified (default false). */
  revalidate?: boolean;
  /** Override OPFS read path ('auto' | 'getFile' | 'worker'). Default 'auto' uses worker SyncAccessHandle with getFile() fallback. */
  readMode?: 'auto' | 'getFile' | 'worker';
  /** If true, fall back to a plain uncached load instead of throwing when quota or OPFS write/finalize errors occur (storage access blocks such as SecurityError always fall back). */
  fallbackOnError?: boolean;
  /** Optional callback invoked when OPFS caching degrades to an uncached load. */
  onCacheError?: (err: unknown) => void;
}

export type GgufCacheOption = 'none' | 'opfs' | OpfsCacheOptions;

export interface CachedModelInfo {
  id: string;
  url: string;
  revision: string;
  etag: string | null;
  lastModified: string | null;
  size: number;
  sha256: string | null;
  complete: boolean;
  bytesStored: number;
  updatedAt: number;
  completedAt: number | null;
}

export type ByteRange = [number, number];

export interface CacheMeta {
  version: number;
  id: string;
  url: string;
  revision: string;
  etag: string | null;
  lastModified: string | null;
  size: number;
  sha256: string | null;
  fingerprint: string | null;
  complete: boolean;
  ranges: ByteRange[];
  updatedAt: number;
  completedAt: number | null;
}

// ------------------------------------------------------------------------------------------------ Incremental FIPS-180-4 SHA-256 (zero deps, streaming)

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

export class IncrementalSha256 {
  private h0 = 0x6a09e667;
  private h1 = 0xbb67ae85;
  private h2 = 0x3c6ef372;
  private h3 = 0xa54ff53a;
  private h4 = 0x510e527f;
  private h5 = 0x9b05688c;
  private h6 = 0x1f83d9ab;
  private h7 = 0x5be0cd19;
  private buf = new Uint8Array(64);
  private w = new Uint32Array(64);
  private bufLen = 0;
  private totalBytes = 0;

  private compress(block: Uint8Array, off: number): void {
    const w = this.w;
    for (let i = 0; i < 16; i++) {
      const j = off + i * 4;
      w[i] = ((block[j]! << 24) | (block[j + 1]! << 16) | (block[j + 2]! << 8) | block[j + 3]!) >>> 0;
    }
    for (let i = 16; i < 64; i++) {
      const s0 = ((w[i - 15]! >>> 7) | (w[i - 15]! << 25)) ^ ((w[i - 15]! >>> 18) | (w[i - 15]! << 14)) ^ (w[i - 15]! >>> 3);
      const s1 = ((w[i - 2]! >>> 17) | (w[i - 2]! << 15)) ^ ((w[i - 2]! >>> 19) | (w[i - 2]! << 13)) ^ (w[i - 2]! >>> 10);
      w[i] = (w[i - 16]! + s0 + w[i - 7]! + s1) >>> 0;
    }
    let a = this.h0, b = this.h1, c = this.h2, d = this.h3;
    let e = this.h4, f = this.h5, g = this.h6, h = this.h7;
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + SHA256_K[i]! + w[i]!) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      h = g; g = f; f = e; e = (d + temp1) >>> 0;
      d = c; c = b; b = a; a = (temp1 + temp2) >>> 0;
    }
    this.h0 = (this.h0 + a) >>> 0;
    this.h1 = (this.h1 + b) >>> 0;
    this.h2 = (this.h2 + c) >>> 0;
    this.h3 = (this.h3 + d) >>> 0;
    this.h4 = (this.h4 + e) >>> 0;
    this.h5 = (this.h5 + f) >>> 0;
    this.h6 = (this.h6 + g) >>> 0;
    this.h7 = (this.h7 + h) >>> 0;
  }

  update(data: Uint8Array): this {
    let off = 0;
    const len = data.length;
    this.totalBytes += len;
    if (this.bufLen > 0) {
      const take = Math.min(64 - this.bufLen, len);
      this.buf.set(data.subarray(0, take), this.bufLen);
      this.bufLen += take;
      off += take;
      if (this.bufLen === 64) {
        this.compress(this.buf, 0);
        this.bufLen = 0;
      }
    }
    while (off + 64 <= len) {
      this.compress(data, off);
      off += 64;
    }
    if (off < len) {
      this.buf.set(data.subarray(off), 0);
      this.bufLen = len - off;
    }
    return this;
  }

  hex(): string {
    const bitsHi = Math.floor(this.totalBytes / 0x20000000) >>> 0;
    const bitsLo = (this.totalBytes * 8) >>> 0;
    const pad = new Uint8Array(this.bufLen < 56 ? 56 - this.bufLen : 120 - this.bufLen);
    pad[0] = 0x80;
    const tail = new Uint8Array(pad.length + 8);
    tail.set(pad, 0);
    const dv = new DataView(tail.buffer);
    dv.setUint32(pad.length, bitsHi, false);
    dv.setUint32(pad.length + 4, bitsLo, false);
    this.update(tail);
    const hs = [this.h0, this.h1, this.h2, this.h3, this.h4, this.h5, this.h6, this.h7];
    return hs.map((x) => x.toString(16).padStart(8, '0')).join('');
  }
}

export function sha256Hex(data: Uint8Array | string): string {
  const bytes = typeof data === 'string' ? new TextEncoder().encode(data) : data;
  return new IncrementalSha256().update(bytes).hex();
}

// ------------------------------------------------------------------------------------------------ Keys & Byte-Range Algebra

export function canonicalCacheUrl(url: string): string {
  const hash = url.indexOf('#');
  return hash >= 0 ? url.slice(0, hash) : url;
}

export function cacheEntryId(url: string, revision = 'default'): string {
  return sha256Hex(`${canonicalCacheUrl(url)}\0${revision}`).slice(0, 32);
}

export function normalizeCacheOption(opt?: GgufCacheOption): OpfsCacheOptions | null {
  if (!opt || opt === 'none') return null;
  if (opt === 'opfs') return { mode: 'opfs' };
  if (opt.mode === 'opfs') return opt;
  return null;
}

/** Resolve cache options for an MTP side-load GGUF: explicit override wins; otherwise inherits `cache` with trunk `sha256` stripped. */
export function resolveMtpCacheOption(cache?: GgufCacheOption, ggufMtpCache?: GgufCacheOption): GgufCacheOption | undefined {
  if (ggufMtpCache !== undefined) return ggufMtpCache;
  if (cache && typeof cache === 'object') return { ...cache, sha256: undefined };
  return cache;
}

export function mergeRanges(ranges: readonly ByteRange[]): ByteRange[] {
  if (ranges.length === 0) return [];
  const sorted = ranges
    .filter(([s, e]) => e > s)
    .map(([s, e]): ByteRange => [s, e])
    .sort((a, b) => a[0] - b[0]);
  if (sorted.length === 0) return [];
  const out: ByteRange[] = [sorted[0]!];
  for (let i = 1; i < sorted.length; i++) {
    const [s, e] = sorted[i]!;
    const last = out[out.length - 1]!;
    if (s <= last[1]) {
      if (e > last[1]) last[1] = e;
    } else {
      out.push([s, e]);
    }
  }
  return out;
}

export function isRangeCovered(ranges: readonly ByteRange[], start: number, end: number): boolean {
  if (end <= start) return true;
  for (const [s, e] of ranges) {
    if (s <= start && e >= end) return true;
    if (s > start) return false;
  }
  return false;
}

export function missingRanges(ranges: readonly ByteRange[], start: number, end: number): ByteRange[] {
  if (end <= start) return [];
  const out: ByteRange[] = [];
  let cur = start;
  for (const [s, e] of ranges) {
    if (e <= cur) continue;
    if (s >= end) break;
    if (s > cur) out.push([cur, Math.min(s, end)]);
    cur = Math.max(cur, e);
    if (cur >= end) break;
  }
  if (cur < end) out.push([cur, end]);
  return out;
}

export function coveredBytes(ranges: readonly ByteRange[]): number {
  let sum = 0;
  for (const [s, e] of ranges) sum += Math.max(0, e - s);
  return sum;
}

// ------------------------------------------------------------------------------------------------ Storage Backend Abstraction (Browser OPFS + Test Mock)

export interface OpfsFileHandleLike {
  getSize(): Promise<number>;
  read(offset: number, length: number, signal?: AbortSignal): Promise<Uint8Array>;
  readInto(offset: number, dst: Uint8Array, signal?: AbortSignal): Promise<Uint8Array>;
  write(offset: number, data: Uint8Array, transfer?: boolean): Promise<ArrayBuffer | void>;
  truncate(size: number): Promise<void>;
  flush(): Promise<void>;
  close(): Promise<void>;
  asBlobSource?(label: string): Promise<ByteSource>;
}

export interface OpfsCacheBackend {
  available(): boolean;
  estimate(): Promise<{ usage?: number; quota?: number } | null>;
  persist(): Promise<boolean>;
  withLock<T>(name: string, mode: 'shared' | 'exclusive', signal: AbortSignal | undefined, fn: () => Promise<T>): Promise<T>;
  readMeta(id: string): Promise<CacheMeta | null>;
  writeMeta(id: string, meta: CacheMeta): Promise<void>;
  listIds(): Promise<string[]>;
  statDataSize?(id: string): Promise<number | null>;
  openData(id: string, write: boolean, readMode?: 'auto' | 'getFile' | 'worker'): Promise<OpfsFileHandleLike>;
  removeEntry(id: string): Promise<boolean>;
}

// Inline OPFS Dedicated Worker using FileSystemSyncAccessHandle: works in Chrome, Edge, Firefox, and Safari.
const OPFS_WORKER_SRC = `
let dirPromise = null;
const handles = new Map();
async function getDir() {
  if (!dirPromise) {
    dirPromise = (async () => {
      const root = await navigator.storage.getDirectory();
      return await root.getDirectoryHandle(${JSON.stringify(OPFS_CACHE_DIR)}, { create: true });
    })();
  }
  return await dirPromise;
}
self.onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.op === 'open') {
      const d = await getDir();
      const fh = await d.getFileHandle(m.file, { create: !!m.create });
      const sah = await fh.createSyncAccessHandle();
      handles.set(m.hid, sah);
      self.postMessage({ id: m.id, ok: true, size: sah.getSize() });
    } else if (m.op === 'size') {
      const sah = handles.get(m.hid);
      self.postMessage({ id: m.id, ok: true, size: sah.getSize() });
    } else if (m.op === 'write') {
      const sah = handles.get(m.hid);
      const u8 = new Uint8Array(m.buf, m.byteOffset, m.byteLength);
      const written = sah.write(u8, { at: m.at });
      if (written !== m.byteLength) {
        throw new DOMException('QuotaExceededError: short write (' + written + ' of ' + m.byteLength + ' bytes)', 'QuotaExceededError');
      }
      self.postMessage({ id: m.id, ok: true, written, buf: m.buf }, [m.buf]);
    } else if (m.op === 'read') {
      const sah = handles.get(m.hid);
      const u8 = new Uint8Array(m.buf, m.byteOffset, m.byteLength);
      const got = sah.read(u8, { at: m.at });
      self.postMessage({ id: m.id, ok: true, got, buf: m.buf }, [m.buf]);
    } else if (m.op === 'truncate') {
      const sah = handles.get(m.hid);
      sah.truncate(m.size);
      self.postMessage({ id: m.id, ok: true });
    } else if (m.op === 'flush') {
      const sah = handles.get(m.hid);
      sah.flush();
      self.postMessage({ id: m.id, ok: true });
    } else if (m.op === 'close') {
      const sah = handles.get(m.hid);
      if (sah) {
        handles.delete(m.hid);
        try { sah.flush(); } catch {}
        sah.close();
      }
      self.postMessage({ id: m.id, ok: true });
    } else if (m.op === 'writeText') {
      const d = await getDir();
      const fh = await d.getFileHandle(m.file, { create: true });
      const sah = await fh.createSyncAccessHandle();
      try {
        const bytes = new TextEncoder().encode(m.text);
        sah.truncate(0);
        sah.write(bytes, { at: 0 });
        sah.flush();
      } finally {
        sah.close();
      }
      self.postMessage({ id: m.id, ok: true });
    }
  } catch (err) {
    const out = { id: m.id, ok: false, name: err?.name || 'Error', message: err?.message || String(err) };
    if (m.buf && m.buf.byteLength > 0) {
      try { self.postMessage({ ...out, buf: m.buf }, [m.buf]); return; } catch {}
    }
    self.postMessage(out);
  }
};
`;

class OpfsWorkerClient {
  private worker: Worker | null = null;
  private url: string | null = null;
  private nextId = 1;
  private nextHid = 1;
  private inflight = new Map<number, { resolve(v: any): void; reject(e: unknown): void }>();

  private ensure(): Worker {
    if (this.worker) return this.worker;
    const blob = new Blob([OPFS_WORKER_SRC], { type: 'text/javascript' });
    this.url = URL.createObjectURL(blob);
    const w = new Worker(this.url);
    w.onmessage = (ev: MessageEvent) => {
      const d = ev.data;
      const p = this.inflight.get(d.id);
      if (!p) return;
      this.inflight.delete(d.id);
      if (d.ok) p.resolve(d);
      else {
        const err = new Error(d.message || 'OPFS worker error');
        err.name = d.name || 'Error';
        p.reject(err);
      }
    };
    w.onerror = (ev: ErrorEvent) => {
      const err = new Error(ev.message || 'OPFS worker failed');
      for (const p of this.inflight.values()) p.reject(err);
      this.inflight.clear();
      this.worker = null;
    };
    this.worker = w;
    return w;
  }

  call(msg: Record<string, unknown>, transfer: Transferable[] = []): Promise<any> {
    const w = this.ensure();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.inflight.set(id, { resolve, reject });
      w.postMessage({ ...msg, id }, transfer);
    });
  }

  allocHid(): number { return this.nextHid++; }
}

let sharedWorker: OpfsWorkerClient | null = null;
function getWorker(): OpfsWorkerClient | null {
  if (typeof Worker === 'undefined' || typeof Blob === 'undefined' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
    return null;
  }
  if (!sharedWorker) sharedWorker = new OpfsWorkerClient();
  return sharedWorker;
}

// In-process Web Locks fallback for environments without navigator.locks (Node tests, older engines).
const memLocks = new Map<string, { shared: number; exclusive: boolean; waiters: Array<() => void> }>();

async function withMemLock<T>(name: string, mode: 'shared' | 'exclusive', signal: AbortSignal | undefined, fn: () => Promise<T>): Promise<T> {
  let state = memLocks.get(name);
  if (!state) { state = { shared: 0, exclusive: false, waiters: [] }; memLocks.set(name, state); }
  const canTake = () => (mode === 'exclusive' ? !state!.exclusive && state!.shared === 0 : !state!.exclusive);
  while (!canTake()) {
    if (signal?.aborted) throw signal.reason ?? new Error('gguf: load aborted');
    await new Promise<void>((resolve, reject) => {
      const wake = () => {
        signal?.removeEventListener('abort', onAbort);
        resolve();
      };
      const onAbort = () => {
        const idx = state!.waiters.indexOf(wake);
        if (idx >= 0) state!.waiters.splice(idx, 1);
        reject(signal?.reason ?? new Error('gguf: load aborted'));
      };
      signal?.addEventListener('abort', onAbort, { once: true });
      state!.waiters.push(wake);
    });
  }
  if (mode === 'exclusive') state.exclusive = true;
  else state.shared++;
  try {
    return await fn();
  } finally {
    if (mode === 'exclusive') state.exclusive = false;
    else state.shared--;
    const waiters = state.waiters.splice(0);
    for (const w of waiters) w();
    if (!state.exclusive && state.shared === 0 && waiters.length === 0 && state.waiters.length === 0) memLocks.delete(name);
  }
}

async function getBrowserOpfsDir(create: boolean): Promise<FileSystemDirectoryHandle | null> {
  const s = (globalThis as { navigator?: { storage?: { getDirectory?: () => Promise<FileSystemDirectoryHandle> } } }).navigator?.storage;
  if (typeof s?.getDirectory !== 'function') return null;
  try {
    const root = await s.getDirectory();
    return await root.getDirectoryHandle(OPFS_CACHE_DIR, { create });
  } catch (e) {
    if (!create && (e as DOMException)?.name === 'NotFoundError') return null;
    throw e;
  }
}

function isQuotaError(err: unknown): boolean {
  const name = (err as { name?: string })?.name ?? '';
  const msg = err instanceof Error ? err.message : String(err);
  return name === 'QuotaExceededError' || /QuotaExceededError|quota.*exceeded|not enough.*space|NS_ERROR_DOM_QUOTA_REACHED/i.test(msg);
}

export function createBrowserOpfsBackend(): OpfsCacheBackend {
  return {
    available(): boolean {
      const s = (globalThis as { navigator?: { storage?: { getDirectory?: unknown } } }).navigator?.storage;
      return typeof s?.getDirectory === 'function';
    },
    async estimate() {
      const s = (globalThis as { navigator?: { storage?: { estimate?: () => Promise<{ usage?: number; quota?: number }> } } }).navigator?.storage;
      if (typeof s?.estimate !== 'function') return null;
      try { return await s.estimate(); } catch { return null; }
    },
    async persist() {
      const s = (globalThis as { navigator?: { storage?: { persist?: () => Promise<boolean> } } }).navigator?.storage;
      if (typeof s?.persist !== 'function') return false;
      try { return Boolean(await s.persist()); } catch { return false; }
    },
    async withLock<T>(name: string, mode: 'shared' | 'exclusive', signal: AbortSignal | undefined, fn: () => Promise<T>): Promise<T> {
      const locks = (globalThis as { navigator?: { locks?: { request<R>(n: string, o: Record<string, unknown>, cb: () => Promise<R>): Promise<R> } } }).navigator?.locks;
      if (locks && typeof locks.request === 'function') {
        const opts: Record<string, unknown> = { mode };
        if (signal) opts.signal = signal;
        return await locks.request(name, opts, fn);
      }
      return await withMemLock(name, mode, signal, fn);
    },
    async readMeta(id: string): Promise<CacheMeta | null> {
      const d = await getBrowserOpfsDir(false);
      if (!d) return null;
      let fh: FileSystemFileHandle;
      try { fh = await d.getFileHandle(`${id}.meta.json`); } catch (e) {
        if ((e as DOMException)?.name === 'NotFoundError') return null;
        throw e;
      }
      try {
        const f = await fh.getFile();
        const text = await f.text();
        const parsed = JSON.parse(text) as CacheMeta;
        if (!parsed || parsed.version !== META_VERSION || !Array.isArray(parsed.ranges)) return null;
        return parsed;
      } catch {
        return null;
      }
    },
    async writeMeta(id: string, meta: CacheMeta): Promise<void> {
      const text = JSON.stringify(meta);
      const w = getWorker();
      if (w) {
        try {
          await w.call({ op: 'writeText', file: `${id}.meta.json`, text });
          return;
        } catch (err) {
          if (isQuotaError(err)) throw storageQuotaError(undefined, undefined, err instanceof Error ? err.message : String(err));
          // Fall back to main-thread createWritable if worker SyncAccessHandle is unsupported.
        }
      }
      const d = await getBrowserOpfsDir(true);
      if (!d) throw Error('gguf cache: OPFS is unavailable');
      const fh = await d.getFileHandle(`${id}.meta.json`, { create: true });
      const ws = await (fh as FileSystemFileHandle & { createWritable(o?: { keepExistingData?: boolean }): Promise<FileSystemWritableFileStream> }).createWritable({ keepExistingData: false });
      try {
        await ws.write(text);
        await ws.close();
      } catch (e) {
        await ws.abort().catch(() => {});
        if (isQuotaError(e)) throw storageQuotaError(undefined, undefined, e instanceof Error ? e.message : String(e));
        throw e;
      }
    },
    async listIds(): Promise<string[]> {
      const d = await getBrowserOpfsDir(false);
      if (!d) return [];
      const ids = new Set<string>();
      for await (const [name] of (d as unknown as { entries(): AsyncIterable<[string, FileSystemHandle]> }).entries()) {
        if (name.endsWith('.meta.json')) ids.add(name.slice(0, -'.meta.json'.length));
        else if (name.endsWith('.gguf')) ids.add(name.slice(0, -'.gguf'.length));
      }
      return [...ids].sort();
    },
    async statDataSize(id: string): Promise<number | null> {
      const d = await getBrowserOpfsDir(false);
      if (!d) return null;
      try {
        const fh = await d.getFileHandle(`${id}.gguf`);
        return (await fh.getFile()).size;
      } catch {
        return null;
      }
    },
    async openData(id: string, write: boolean, readMode: 'auto' | 'getFile' | 'worker' = 'auto'): Promise<OpfsFileHandleLike> {
      const fileName = `${id}.gguf`;
      const wantWorker = write || readMode !== 'getFile';
      const w = wantWorker ? getWorker() : null;
      if (w) {
        const hid = w.allocHid();
        let opened = false;
        try {
          await w.call({ op: 'open', hid, file: fileName, create: write });
          opened = true;
        } catch (err) {
          if (isQuotaError(err)) throw storageQuotaError(undefined, undefined, err instanceof Error ? err.message : String(err));
          // Fall through to getFile() / createWritable() fallback if SyncAccessHandle is unavailable or locked.
        }
        if (opened) {
          return {
            async getSize() { return (await w.call({ op: 'size', hid })).size; },
            async read(offset, length, signal) {
              if (signal?.aborted) throw signal.reason ?? new Error('gguf: load aborted');
              const buf = new ArrayBuffer(length);
              const res = await w.call({ op: 'read', hid, at: offset, buf, byteOffset: 0, byteLength: length }, [buf]);
              return new Uint8Array(res.buf, 0, res.got);
            },
            async readInto(offset, dst, signal) {
              if (signal?.aborted) throw signal.reason ?? new Error('gguf: load aborted');
              if (dst.length === 0) return dst;
              const ab = dst.buffer as ArrayBuffer;
              const off = dst.byteOffset;
              const len = dst.byteLength;
              const res = await w.call({ op: 'read', hid, at: offset, buf: ab, byteOffset: off, byteLength: len }, [ab]);
              return new Uint8Array(res.buf, off, res.got);
            },
            async write(offset, data, transfer = false) {
              let ab: ArrayBuffer;
              let byteOffset = 0;
              const byteLength = data.byteLength;
              if (transfer) {
                ab = data.buffer as ArrayBuffer;
                byteOffset = data.byteOffset;
              } else {
                const copy = new Uint8Array(byteLength);
                copy.set(data);
                ab = copy.buffer;
              }
              try {
                const res = await w.call({ op: 'write', hid, at: offset, buf: ab, byteOffset, byteLength }, [ab]);
                if (typeof res.written === 'number' && res.written !== byteLength) {
                  throw storageQuotaError(undefined, undefined, `short write (${res.written} of ${byteLength} bytes)`);
                }
                return res.buf as ArrayBuffer | undefined;
              } catch (err) {
                if (isQuotaError(err)) throw storageQuotaError(undefined, undefined, err instanceof Error ? err.message : String(err));
                throw err;
              }
            },
            async truncate(size) {
              try { await w.call({ op: 'truncate', hid, size }); }
              catch (err) {
                if (isQuotaError(err)) throw storageQuotaError(size, undefined, err instanceof Error ? err.message : String(err));
                throw err;
              }
            },
            async flush() { await w.call({ op: 'flush', hid }); },
            async close() { await w.call({ op: 'close', hid }).catch(() => {}); },
          };
        }
      }
      // Main-thread getFile() (pooled BYOB readInto via blobSource) + createWritable fallback for writes.
      const d = await getBrowserOpfsDir(write);
      if (!d) throw Error('gguf cache: OPFS is unavailable');
      const fh = await d.getFileHandle(fileName, { create: write });
      let cachedFile: File | null = write ? null : await fh.getFile();
      let cachedSrc: ByteSource | null = cachedFile ? blobSource(cachedFile, fileName) : null;
      return {
        async getSize() {
          if (cachedFile) return cachedFile.size;
          return (await fh.getFile()).size;
        },
        async read(offset, length, signal) {
          const src = cachedSrc ?? blobSource(await fh.getFile(), fileName);
          return await src.read(offset, length, signal);
        },
        async readInto(offset, dst, signal) {
          const src = cachedSrc ?? blobSource(await fh.getFile(), fileName);
          return await src.readInto!(offset, dst, signal);
        },
        async write(offset, data) {
          cachedFile = null; cachedSrc = null;
          const ws = await (fh as FileSystemFileHandle & { createWritable(o?: { keepExistingData?: boolean }): Promise<FileSystemWritableFileStream> }).createWritable({ keepExistingData: true });
          try {
            await ws.write({ type: 'write', position: offset, data: data as unknown as BufferSource });
            await ws.close();
          } catch (err) {
            await ws.abort().catch(() => {});
            if (isQuotaError(err)) throw storageQuotaError(undefined, undefined, err instanceof Error ? err.message : String(err));
            throw err;
          }
        },
        async truncate(size) {
          cachedFile = null; cachedSrc = null;
          const ws = await (fh as FileSystemFileHandle & { createWritable(o?: { keepExistingData?: boolean }): Promise<FileSystemWritableFileStream> }).createWritable({ keepExistingData: true });
          try {
            await ws.truncate(size);
            await ws.close();
          } catch (err) {
            await ws.abort().catch(() => {});
            if (isQuotaError(err)) throw storageQuotaError(size, undefined, err instanceof Error ? err.message : String(err));
            throw err;
          }
        },
        async flush() {},
        async close() { cachedFile = null; cachedSrc = null; },
        async asBlobSource(label: string) {
          const f = cachedFile ?? await fh.getFile();
          return blobSource(f, label);
        },
      };
    },
    async removeEntry(id: string): Promise<boolean> {
      const d = await getBrowserOpfsDir(false);
      if (!d) return false;
      let removed = false;
      for (const name of [`${id}.gguf`, `${id}.meta.json`]) {
        try { await d.removeEntry(name); removed = true; }
        catch (e) { if ((e as DOMException)?.name !== 'NotFoundError') throw e; }
      }
      return removed;
    },
  };
}

let activeBackend: OpfsCacheBackend = createBrowserOpfsBackend();

/** Swap the storage backend in Node tests. Never needed in browser code. */
export function setOpfsCacheBackendForTest(backend: OpfsCacheBackend | null): void {
  activeBackend = backend ?? createBrowserOpfsBackend();
}

// ------------------------------------------------------------------------------------------------ Public Management Helpers

/** Offer persistent storage via navigator.storage.persist() without forcing it. Returns false when unavailable or declined. */
export async function requestPersistentStorage(): Promise<boolean> {
  return await activeBackend.persist();
}

/** List every cached (complete or partial, including orphan .gguf files) entry stored in OPFS. Empty when OPFS is unavailable or blocked. */
export async function listCachedModels(): Promise<CachedModelInfo[]> {
  if (!activeBackend.available()) return [];
  let ids: string[];
  try { ids = await activeBackend.listIds(); } catch { return []; }
  const out: CachedModelInfo[] = [];
  for (const id of ids) {
    let meta: CacheMeta | null = null;
    try { meta = await activeBackend.readMeta(id); } catch { meta = null; }
    if (meta) {
      out.push({
        id: meta.id,
        url: meta.url,
        revision: meta.revision,
        etag: meta.etag,
        lastModified: meta.lastModified,
        size: meta.size,
        sha256: meta.sha256,
        complete: meta.complete,
        bytesStored: meta.complete ? meta.size : coveredBytes(meta.ranges),
        updatedAt: meta.updatedAt,
        completedAt: meta.completedAt,
      });
      continue;
    }
    let orphanSize: number | null = null;
    try {
      if (activeBackend.statDataSize) orphanSize = await activeBackend.statDataSize(id);
      else {
        const h = await activeBackend.openData(id, false);
        try { orphanSize = await h.getSize(); } finally { await h.close().catch(() => {}); }
      }
    } catch { orphanSize = null; }
    if (orphanSize !== null) {
      out.push({
        id,
        url: '',
        revision: 'partial',
        etag: null,
        lastModified: null,
        size: 0,
        sha256: null,
        complete: false,
        bytesStored: orphanSize,
        updatedAt: 0,
        completedAt: null,
      });
    }
  }
  return out;
}

/** Delete one cached model by cache ID or by URL (+ optional revision). Waits for an exclusive lock so active writes finish cleanly. */
export async function deleteCachedModel(urlOrId: string, revision?: string): Promise<boolean> {
  if (!activeBackend.available()) return false;
  let ids: string[];
  try { ids = await activeBackend.listIds(); } catch { return false; }
  const targetIds: string[] = [];
  if (ids.includes(urlOrId)) {
    targetIds.push(urlOrId);
  } else {
    const canon = canonicalCacheUrl(urlOrId);
    if (revision !== undefined) {
      const id = cacheEntryId(canon, revision);
      if (ids.includes(id)) targetIds.push(id);
    } else {
      const defaultId = cacheEntryId(canon, 'default');
      if (ids.includes(defaultId)) targetIds.push(defaultId);
      for (const id of ids) {
        if (targetIds.includes(id)) continue;
        let m: CacheMeta | null = null;
        try { m = await activeBackend.readMeta(id); } catch { m = null; }
        if (m && canonicalCacheUrl(m.url) === canon) targetIds.push(id);
      }
    }
  }
  let removed = false;
  for (const id of targetIds) {
    try {
      await activeBackend.withLock(`youxai-gguf-cache:${id}`, 'exclusive', undefined, async () => {
        if (await activeBackend.removeEntry(id)) removed = true;
      });
    } catch {
      // Best effort if storage is blocked.
    }
  }
  return removed;
}

// ------------------------------------------------------------------------------------------------ Verification & Fingerprint

async function computeFingerprint(h: OpfsFileHandleLike, size: number, signal?: AbortSignal): Promise<string> {
  const sha = new IncrementalSha256();
  const slices: Array<[number, number]> = [];
  const headLen = Math.min(FINGERPRINT_SLICE, size);
  slices.push([0, headLen]);
  if (size > FINGERPRINT_SLICE * 2) {
    const midOff = Math.floor((size - FINGERPRINT_SLICE) / 2);
    slices.push([midOff, FINGERPRINT_SLICE]);
  }
  if (size > FINGERPRINT_SLICE) {
    const tailOff = Math.max(headLen, size - FINGERPRINT_SLICE);
    slices.push([tailOff, size - tailOff]);
  }
  const sizeBuf = new Uint8Array(8);
  new DataView(sizeBuf.buffer).setFloat64(0, size, true);
  sha.update(sizeBuf);
  for (const [off, len] of slices) {
    const chunk = await h.read(off, len, signal);
    sha.update(chunk);
  }
  return sha.hex();
}

async function computeFullSha256(h: OpfsFileHandleLike, size: number, signal?: AbortSignal): Promise<string> {
  const sha = new IncrementalSha256();
  const cap = Math.min(GAP_CHUNK, Math.max(1, size));
  let scratch = new Uint8Array(cap);
  for (let off = 0; off < size; off += GAP_CHUNK) {
    if (signal?.aborted) throw signal.reason ?? new Error('gguf: load aborted');
    const want = Math.min(GAP_CHUNK, size - off);
    const v = await h.readInto(off, scratch.subarray(0, want), signal);
    sha.update(v);
    scratch = new Uint8Array(v.buffer as ArrayBuffer, 0, cap);
  }
  return sha.hex();
}

async function probeHead(
  url: string,
  fetchFn: typeof fetch,
  signal?: AbortSignal,
  fetchCache?: RequestCache,
): Promise<{ size?: number; etag?: string; lastModified?: string } | null> {
  try {
    const init: RequestInit = { method: 'HEAD', signal };
    if (fetchCache !== undefined) init.cache = fetchCache;
    const r = await fetchFn(url, init);
    if (!r.ok) return null;
    const cl = r.headers.get('content-length');
    const size = cl && /^\d+$/.test(cl) ? Number(cl) : undefined;
    const etag = r.headers.get('etag') ?? undefined;
    const lastModified = r.headers.get('last-modified') ?? undefined;
    return { size, etag, lastModified };
  } catch {
    return null;
  }
}

async function checkQuota(needBytes: number): Promise<void> {
  if (!(needBytes > 0)) return;
  const est = await activeBackend.estimate();
  if (!est || typeof est.quota !== 'number' || typeof est.usage !== 'number') return;
  const free = Math.max(0, est.quota - est.usage);
  const withHeadroom = Math.ceil(needBytes * 1.05);
  if (free < withHeadroom) {
    throw storageQuotaError(withHeadroom, free);
  }
}

// ------------------------------------------------------------------------------------------------ Open Cached / Tee ByteSource

function createReadOnlyOpfsSource(
  url: string,
  h: OpfsFileHandleLike,
  size: number,
  etag: string | null,
  lastModified: string | null,
  releaseLock: () => void,
): ByteSource {
  let closed = false;
  const src: ByteSource = {
    label: url,
    size,
    etag: etag ?? undefined,
    lastModified: lastModified ?? undefined,
    cacheStatus: 'hit',
    async read(o, n, signal) {
      if (n <= 0 || o >= size) return new Uint8Array(0);
      return await h.read(o, Math.min(n, size - o), signal);
    },
    async readInto(o, dst, signal) {
      const avail = Math.max(0, Math.min(dst.length, size - o));
      if (avail <= 0) return dst.subarray(0, 0);
      return await h.readInto(o, dst.subarray(0, avail), signal);
    },
    async close() {
      if (closed) return;
      closed = true;
      await h.close().catch(() => {});
      releaseLock();
    },
  };
  return src;
}

/**
 * Open a URL with opt-in OPFS caching (`cache: 'opfs'`).
 * - Hit: returns a pooled OPFS ByteSource (zero network requests unless `revalidate: true`).
 * - Miss / partial resume: returns a tee ByteSource wrapping `httpRangeSource` that serves already-saved
 *   intervals from OPFS and tees new HTTP bytes to OPFS in parallel, committing on `finalize()`.
 * - Concurrent tabs: coordinated via Web Locks so Tab 2 waits for Tab 1's download (abortable via `signal`)
 *   and opens the completed cache entry (or resumes cleanly if Tab 1 failed).
 */
export async function openOpfsCachedSource(
  url: string,
  opts: {
    cache: OpfsCacheOptions;
    fetch?: typeof fetch;
    fetchCache?: RequestCache;
    signal?: AbortSignal;
    /** Internal cap on live + pooled tee write queue bytes (default 32 MiB). */
    teeMaxPendingBytes?: number;
    /** Internal byte interval between periodic partial-metadata checkpoints (default 256 MiB). */
    checkpointBytes?: number;
  },
): Promise<ByteSource> {
  const plainFallback = (err?: unknown): ByteSource => {
    if (err !== undefined) {
      try { opts.cache.onCacheError?.(err); } catch { /* ignore callback error */ }
    }
    const src = httpRangeSource(url, { fetch: opts.fetch, cache: opts.fetchCache, signal: opts.signal });
    src.cacheStatus = 'none';
    return src;
  };
  const isAbortErr = (err: unknown): boolean => {
    if (opts.signal?.aborted) return true;
    const name = (err as { name?: string })?.name ?? '';
    return name === 'AbortError';
  };
  if (!activeBackend.available()) {
    // Graceful degradation when OPFS is absent (Node or private mode without OPFS): plain HTTP Range source.
    return plainFallback();
  }
  const fetchFn = opts.fetch ?? ((i: RequestInfo | URL, init?: RequestInit) => fetch(i, { cache: 'no-store', ...init }));
  const canonUrl = canonicalCacheUrl(url);
  const revision = opts.cache.revision ?? 'default';
  const id = cacheEntryId(canonUrl, revision);
  const lockName = `youxai-gguf-cache:${id}`;
  const readMode = opts.cache.readMode ?? 'auto';
  const expectedSha = opts.cache.sha256 ? opts.cache.sha256.toLowerCase() : null;
  const fallbackOnError = opts.cache.fallbackOnError === true;

  const verifyCompleteHit = async (meta: CacheMeta | null): Promise<OpfsFileHandleLike | null> => {
    if (!meta || !meta.complete || !(meta.size > 0) || !meta.fingerprint) return null;
    if (canonicalCacheUrl(meta.url) !== canonUrl || meta.revision !== revision) return null;
    if (expectedSha && meta.sha256 !== expectedSha) return null;
    if (opts.cache.revalidate) {
      const head = await probeHead(url, fetchFn, opts.signal, opts.fetchCache);
      if (head) {
        if (typeof head.size === 'number' && head.size !== meta.size) return null;
        const normHeadEt = normalizeEtag(head.etag);
        const normMetaEt = normalizeEtag(meta.etag);
        if (normHeadEt && normMetaEt) {
          if (normHeadEt !== normMetaEt) return null;
        } else if (head.lastModified && meta.lastModified && head.lastModified.trim() !== meta.lastModified.trim()) {
          return null;
        }
      }
    }
    let h: OpfsFileHandleLike;
    try {
      h = await activeBackend.openData(id, false, readMode);
    } catch {
      return null;
    }
    try {
      const actualSize = await h.getSize();
      if (actualSize !== meta.size) { await h.close(); return null; }
      const fp = await computeFingerprint(h, actualSize, opts.signal);
      if (fp !== meta.fingerprint) { await h.close(); return null; }
      return h;
    } catch {
      await h.close().catch(() => {});
      return null;
    }
  };

  // Helper that acquires a long-lived lock; calling release() resolves the lock and waits for release to settle.
  const acquireHeldLock = (mode: 'shared' | 'exclusive'): Promise<() => Promise<void>> => {
    return new Promise<() => Promise<void>>((resolveAcquired, rejectAcquired) => {
      let releaseNow!: () => void;
      const done = activeBackend.withLock(lockName, mode, opts.signal, () => {
        return new Promise<void>((resolveRelease) => {
          releaseNow = resolveRelease;
          resolveAcquired(() => { releaseNow(); return done.catch(() => {}); });
        });
      });
      done.catch(rejectAcquired);
    });
  };

  // Fast path: check under a shared lock so concurrent tabs read a complete cached model in parallel.
  let sharedRelease: (() => Promise<void>) | null = null;
  try {
    sharedRelease = await acquireHeldLock('shared');
    const meta = await activeBackend.readMeta(id);
    const hitHandle = await verifyCompleteHit(meta);
    if (hitHandle && meta) {
      const rel = sharedRelease;
      sharedRelease = null;
      return createReadOnlyOpfsSource(url, hitHandle, meta.size, meta.etag, meta.lastModified, () => { void rel(); });
    }
  } catch (err) {
    if (isAbortErr(err)) throw err;
    return plainFallback(err);
  } finally {
    if (sharedRelease) { const r = sharedRelease; sharedRelease = null; await r(); }
  }

  // Miss or partial resume: acquire an exclusive lock. If another tab is already downloading this entry,
  // we wait here (abortable via opts.signal) and re-check for a complete hit the moment the lock transfers.
  let exclRelease: (() => Promise<void>) | null = null;
  try {
    exclRelease = await acquireHeldLock('exclusive');
  } catch (err) {
    if (isAbortErr(err)) throw err;
    return plainFallback(err);
  }
  try {
    const metaAfterWait = await activeBackend.readMeta(id);
    const hitAfterWait = await verifyCompleteHit(metaAfterWait);
    if (hitAfterWait && metaAfterWait) {
      // Another tab finished downloading while we waited: downgrade to shared lock and serve from OPFS.
      const r = exclRelease;
      exclRelease = null;
      await r();
      const shRel = await acquireHeldLock('shared');
      return createReadOnlyOpfsSource(url, hitAfterWait, metaAfterWait.size, metaAfterWait.etag, metaAfterWait.lastModified, () => { void shRel(); });
    }

    if (opts.cache.persist) {
      await activeBackend.persist().catch(() => false);
    }

    // Check existing partial state for resume (only resume with proof it is the same file).
    let existingMeta = metaAfterWait && !metaAfterWait.complete && canonicalCacheUrl(metaAfterWait.url) === canonUrl && metaAfterWait.revision === revision
      ? metaAfterWait
      : null;

    const head = await probeHead(url, fetchFn, opts.signal, opts.fetchCache);
    const headEtag = head?.etag ?? null;
    const headLm = head?.lastModified?.trim() || null;

    if (existingMeta) {
      const normHeadEtag = normalizeEtag(headEtag);
      const normMetaEtag = normalizeEtag(existingMeta.etag);
      const metaLm = existingMeta.lastModified?.trim() || null;
      const sizeMismatch = head?.size !== undefined && existingMeta.size > 0 && head.size !== existingMeta.size;
      const etagMismatch = normHeadEtag !== null && normMetaEtag !== null && normHeadEtag !== normMetaEtag;
      const lmMismatch = headLm !== null && metaLm !== null && headLm !== metaLm;
      const sameFile = normHeadEtag !== null && normMetaEtag !== null
        ? normHeadEtag === normMetaEtag
        : (headLm !== null && metaLm !== null && !lmMismatch);
      if (sizeMismatch || etagMismatch || lmMismatch || !sameFile) {
        existingMeta = null;
      }
    }

    const knownSize = head?.size ?? existingMeta?.size ?? 0;
    let ranges: ByteRange[] = existingMeta ? mergeRanges(existingMeta.ranges) : [];
    const alreadyStored = coveredBytes(ranges);
    if (knownSize > 0) {
      try {
        await checkQuota(Math.max(0, knownSize - alreadyStored));
      } catch (err) {
        if (fallbackOnError && (err as { code?: string })?.code === 'STORAGE_QUOTA') {
          const r = exclRelease;
          exclRelease = null;
          await r();
          return plainFallback(err);
        }
        throw err;
      }
    }

    // Only open/read existing OPFS data immediately when resuming a verified partial copy.
    // For fresh downloads (including replacing a complete copy), open and truncate lazily on the first successful HTTP chunk
    // so an offline or failed start never wipes a good existing copy (P2-1).
    let handle: OpfsFileHandleLike | null = null;
    let handleModified = false;
    if (existingMeta) {
      handle = await activeBackend.openData(id, true, readMode);
      const fileSize = await handle.getSize();
      // Start over if the partial file grew longer than the model; otherwise trim any range past EOF.
      ranges = fileSize > existingMeta.size
        ? []
        : mergeRanges(ranges.map(([s, e]): ByteRange => [s, Math.min(e, fileSize)]));
      if (ranges.length === 0) {
        await handle.close().catch(() => {});
        handle = null;
      }
    }

    let totalSize = knownSize;
    let etag: string | null = headEtag ?? existingMeta?.etag ?? null;
    let lastModified: string | null = headLm ?? existingMeta?.lastModified ?? null;
    const httpSrc = httpRangeSource(url, {
      fetch: opts.fetch,
      cache: opts.fetchCache,
      signal: opts.signal,
      sameFile: true,
      expectedEtag: etag,
      expectedLastModified: lastModified,
      expectedSize: totalSize > 0 ? totalSize : null,
    });
    const resumed = ranges.length > 0;
    let quotaCheckedForTotal = knownSize > 0;
    let teeDisabled = false;
    let abortedForChange = false;
    const teeMaxBytes = Math.max(1, opts.teeMaxPendingBytes ?? (32 << 20));
    const checkpointEvery = Math.max(1, opts.checkpointBytes ?? DEFAULT_CHECKPOINT_BYTES);
    const teeMaxWrites = 2;
    let writeChain: Promise<void> = Promise.resolve();
    let pendingWrites = 0;
    let pendingBytes = 0;
    let bytesSinceCheckpoint = 0;
    let firstMetaPersisted = resumed;
    let writeError: unknown = null;
    let closed = false;
    let closing = false;
    let finalized = false;
    const writePool: ArrayBuffer[] = [];
    let writePoolBytes = 0;
    const slotWaiters: Array<() => void> = [];
    const wakeSlotWaiters = () => {
      while (slotWaiters.length > 0) slotWaiters.shift()!();
    };
    const takeWriteBuf = (minBytes: number): Uint8Array => {
      let bestIdx = -1;
      for (let i = 0; i < writePool.length; i++) {
        const sz = writePool[i]!.byteLength;
        if (sz >= minBytes && (bestIdx < 0 || sz < writePool[bestIdx]!.byteLength)) bestIdx = i;
      }
      if (bestIdx >= 0) {
        const ab = writePool.splice(bestIdx, 1)[0]!;
        writePoolBytes -= ab.byteLength;
        return new Uint8Array(ab, 0, minBytes);
      }
      while (writePool.length > 0 && writePoolBytes + minBytes > teeMaxBytes) {
        const evicted = writePool.shift()!;
        writePoolBytes -= evicted.byteLength;
      }
      return new Uint8Array(minBytes);
    };
    const recycleWriteBuf = (ab: ArrayBuffer | void) => {
      if (!ab || closed || ab.byteLength === 0 || ab.byteLength > teeMaxBytes) return;
      while (writePool.length > 0 && (writePool.length >= teeMaxWrites || writePoolBytes + ab.byteLength > teeMaxBytes)) {
        let smallestIdx = 0;
        for (let i = 1; i < writePool.length; i++) {
          if (writePool[i]!.byteLength < writePool[smallestIdx]!.byteLength) smallestIdx = i;
        }
        if (writePool[smallestIdx]!.byteLength >= ab.byteLength && writePoolBytes + ab.byteLength > teeMaxBytes) return;
        const dropped = writePool.splice(smallestIdx, 1)[0]!;
        writePoolBytes -= dropped.byteLength;
      }
      if (writePool.length < teeMaxWrites && writePoolBytes + ab.byteLength <= teeMaxBytes) {
        writePool.push(ab);
        writePoolBytes += ab.byteLength;
      }
    };

    const persistMeta = async (complete: boolean, fingerprint: string | null, sha256: string | null) => {
      const now = Date.now();
      const meta: CacheMeta = {
        version: META_VERSION,
        id,
        url: canonUrl,
        revision,
        etag,
        lastModified,
        size: totalSize,
        sha256,
        fingerprint,
        complete,
        ranges: complete ? [[0, totalSize]] : mergeRanges(ranges),
        updatedAt: now,
        completedAt: complete ? now : null,
      };
      await activeBackend.writeMeta(id, meta);
    };

    const disableTeeWithFallback = (err: unknown) => {
      if (teeDisabled) return;
      teeDisabled = true;
      writeError = null;
      teeSrc.cacheStatus = 'none';
      wakeSlotWaiters();
      try { opts.cache.onCacheError?.(err); } catch { /* ignore callback error */ }
    };

    const ensureWriteHandle = async (): Promise<OpfsFileHandleLike | null> => {
      if (teeDisabled || abortedForChange || closed) return null;
      if (handle) {
        handleModified = true;
        return handle;
      }
      if (!(totalSize > 0)) {
        // Unknown total size (HEAD failed and Content-Range not exposed): do not write an unfinalizable hidden file (P1-4).
        teeDisabled = true;
        teeSrc.cacheStatus = 'none';
        return null;
      }
      try {
        await activeBackend.removeEntry(id);
        const h = await activeBackend.openData(id, true, readMode);
        await h.truncate(0);
        handle = h;
        handleModified = true;
        return h;
      } catch (err) {
        if (fallbackOnError || !isQuotaError(err)) {
          disableTeeWithFallback(err);
          return null;
        }
        throw isQuotaError(err) ? storageQuotaError(totalSize || undefined, undefined, err instanceof Error ? err.message : String(err)) : err;
      }
    };

    const syncRemoteMeta = async () => {
      if (httpSrc.size && httpSrc.size > 0) {
        totalSize = httpSrc.size;
        if (!quotaCheckedForTotal && !teeDisabled) {
          quotaCheckedForTotal = true;
          try {
            await checkQuota(Math.max(0, totalSize - coveredBytes(ranges)));
          } catch (err) {
            if (fallbackOnError) disableTeeWithFallback(err);
            else throw err;
          }
        }
      }
      if (httpSrc.etag && !etag) etag = httpSrc.etag;
      if (httpSrc.lastModified && !lastModified) lastModified = httpSrc.lastModified;
    };

    const noteHttpError = (err: unknown): never => {
      if ((err as { code?: string })?.code === 'FILE_CHANGED') {
        abortedForChange = true;
        writeError = err;
        wakeSlotWaiters();
      }
      throw err;
    };

    const enqueueTeeWrite = async (offset: number, bytes: Uint8Array, signal?: AbortSignal): Promise<void> => {
      if (bytes.length === 0 || teeDisabled || abortedForChange || closed || closing) return;
      if (writeError) {
        if (fallbackOnError && (writeError as { code?: string })?.code !== 'FILE_CHANGED') {
          disableTeeWithFallback(writeError);
          return;
        }
        throw writeError;
      }
      // Inline the backpressure loop so checking the budget and claiming pendingWrites/pendingBytes
      // happen in the exact same microtask with zero extra await boundary between them.
      while (pendingWrites > 0 && (pendingWrites >= teeMaxWrites || pendingBytes + bytes.length > teeMaxBytes)) {
        if (writeError) {
          if (fallbackOnError && (writeError as { code?: string })?.code !== 'FILE_CHANGED') {
            disableTeeWithFallback(writeError);
            return;
          }
          throw writeError;
        }
        if (teeDisabled || abortedForChange || closed || closing) return;
        if (signal?.aborted) throw signal.reason ?? new Error('gguf: load aborted');
        await new Promise<void>((resolve, reject) => {
          const wake = () => {
            signal?.removeEventListener('abort', onAbort);
            resolve();
          };
          const onAbort = () => {
            const idx = slotWaiters.indexOf(wake);
            if (idx >= 0) slotWaiters.splice(idx, 1);
            reject(signal?.reason ?? new Error('gguf: load aborted'));
          };
          signal?.addEventListener('abort', onAbort, { once: true });
          slotWaiters.push(wake);
        });
      }
      if (writeError) {
        if (fallbackOnError && (writeError as { code?: string })?.code !== 'FILE_CHANGED') {
          disableTeeWithFallback(writeError);
          return;
        }
        throw writeError;
      }
      if (teeDisabled || abortedForChange || closed || closing) return;
      const copy = takeWriteBuf(bytes.length);
      copy.set(bytes);
      const chunkLen = copy.length;
      const heldBytes = copy.buffer.byteLength;
      const end = offset + chunkLen;
      pendingWrites++;
      pendingBytes += heldBytes;
      const p = writeChain.then(async () => {
        if (writeError || teeDisabled || abortedForChange || closed) return;
        try {
          const h = await ensureWriteHandle();
          if (!h) return;
          const ret = await h.write(offset, copy, true);
          const back = ret ?? (copy.buffer.byteLength > 0 ? (copy.buffer as ArrayBuffer) : undefined);
          recycleWriteBuf(back);
          ranges = mergeRanges([...ranges, [offset, end]]);
          bytesSinceCheckpoint += chunkLen;
          if (totalSize > 0 && (!firstMetaPersisted || bytesSinceCheckpoint >= checkpointEvery)) {
            await h.flush();
            await persistMeta(false, null, null);
            firstMetaPersisted = true;
            bytesSinceCheckpoint = 0;
          }
        } catch (err) {
          const norm = isQuotaError(err) ? storageQuotaError(totalSize || undefined, undefined, err instanceof Error ? err.message : String(err)) : err;
          if (fallbackOnError) disableTeeWithFallback(norm);
          else writeError = norm;
        }
      }).finally(() => {
        pendingWrites--;
        pendingBytes -= heldBytes;
        wakeSlotWaiters();
      });
      writeChain = p;
    };

    const releaseExcl = exclRelease;
    exclRelease = null;

    const teeSrc: ByteSource = {
      label: url,
      size: totalSize > 0 ? totalSize : undefined,
      etag: etag ?? undefined,
      lastModified: lastModified ?? undefined,
      cacheStatus: resumed ? 'partial-resumed' : 'miss-cached',

      async read(o, n, signal) {
        if (n <= 0) return new Uint8Array(0);
        if (writeError) {
          if (fallbackOnError && (writeError as { code?: string })?.code !== 'FILE_CHANGED') disableTeeWithFallback(writeError);
          else throw writeError;
        }
        const end = totalSize > 0 ? Math.min(totalSize, o + n) : o + n;
        if (end <= o) return new Uint8Array(0);
        if (!teeDisabled && !abortedForChange && handle && isRangeCovered(ranges, o, end)) {
          await writeChain;
          return await handle.read(o, end - o, signal);
        }
        let b: Uint8Array;
        try {
          b = await httpSrc.read(o, n, signal);
        } catch (err) {
          return noteHttpError(err);
        }
        await syncRemoteMeta();
        if (totalSize > 0) teeSrc.size = totalSize;
        if (etag) teeSrc.etag = etag;
        if (lastModified) teeSrc.lastModified = lastModified;
        if (b.length > 0 && !teeDisabled) await enqueueTeeWrite(o, b, signal);
        return b;
      },

      async readInto(o, dst, signal) {
        if (dst.length <= 0) return dst.subarray(0, 0);
        if (writeError) {
          if (fallbackOnError && (writeError as { code?: string })?.code !== 'FILE_CHANGED') disableTeeWithFallback(writeError);
          else throw writeError;
        }
        const avail = totalSize > 0 ? Math.min(dst.length, Math.max(0, totalSize - o)) : dst.length;
        if (avail <= 0) return dst.subarray(0, 0);
        if (!teeDisabled && !abortedForChange && handle && isRangeCovered(ranges, o, o + avail)) {
          await writeChain;
          return await handle.readInto(o, dst.subarray(0, avail), signal);
        }
        // On a resumed download with misaligned windows, split into covered OPFS pieces and missing HTTP pieces so 0 duplicate bytes are fetched.
        const miss = !teeDisabled && !abortedForChange && handle && ranges.length > 0 ? missingRanges(ranges, o, o + avail) : [];
        if (!teeDisabled && !abortedForChange && handle && ranges.length > 0 && !(miss.length === 1 && miss[0]![0] === o && miss[0]![1] === o + avail)) {
          await writeChain;
          let buf = dst.buffer as ArrayBuffer;
          const baseOff = dst.byteOffset;
          let cur = o;
          for (const [ms, me] of miss) {
            if (ms > cur) {
              const len = ms - cur;
              const v = await handle.readInto(cur, new Uint8Array(buf, baseOff + (cur - o), len), signal);
              buf = v.buffer as ArrayBuffer;
              cur += v.length;
            }
            const need = me - ms;
            let v: Uint8Array;
            try {
              v = await httpSrc.readInto!(ms, new Uint8Array(buf, baseOff + (ms - o), need), signal);
            } catch (err) {
              return noteHttpError(err);
            }
            buf = v.buffer as ArrayBuffer;
            await syncRemoteMeta();
            if (totalSize > 0) teeSrc.size = totalSize;
            if (etag) teeSrc.etag = etag;
            if (lastModified) teeSrc.lastModified = lastModified;
            if (v.length > 0 && !teeDisabled) await enqueueTeeWrite(ms, v, signal);
            cur = ms + v.length;
            if (v.length < need) return new Uint8Array(buf, baseOff, cur - o);
          }
          if (cur < o + avail) {
            const len = o + avail - cur;
            const v = await handle.readInto(cur, new Uint8Array(buf, baseOff + (cur - o), len), signal);
            buf = v.buffer as ArrayBuffer;
            cur += v.length;
          }
          return new Uint8Array(buf, baseOff, cur - o);
        }
        let v: Uint8Array;
        try {
          v = await httpSrc.readInto!(o, dst.subarray(0, avail), signal);
        } catch (err) {
          return noteHttpError(err);
        }
        await syncRemoteMeta();
        if (totalSize > 0) teeSrc.size = totalSize;
        if (etag) teeSrc.etag = etag;
        if (lastModified) teeSrc.lastModified = lastModified;
        if (v.length > 0 && !teeDisabled) await enqueueTeeWrite(o, v, signal);
        return v;
      },

      async finalize(signal) {
        if (closed || finalized) return;
        await writeChain;
        if (abortedForChange) throw writeError;
        if (teeDisabled) return;
        if (writeError) {
          if (fallbackOnError) { disableTeeWithFallback(writeError); return; }
          throw writeError;
        }
        if (!(totalSize > 0)) return;
        const h = await ensureWriteHandle();
        if (!h) return;
        try {
          // Fill any small gaps (alignment padding or unreferenced tail tensors) so the saved file is 100% byte-complete.
          const gaps = missingRanges(ranges, 0, totalSize);
          if (gaps.length > 0) {
            const cap = Math.min(GAP_CHUNK, Math.max(...gaps.map(([s, e]) => e - s)));
            let scratch = new Uint8Array(cap);
            for (const [gs, ge] of gaps) {
              for (let at = gs; at < ge; at += GAP_CHUNK) {
                if (signal?.aborted) throw signal.reason ?? new Error('gguf: load aborted');
                const want = Math.min(GAP_CHUNK, ge - at);
                let v: Uint8Array;
                try {
                  v = await httpSrc.readInto!(at, scratch.subarray(0, want), signal);
                } catch (err) {
                  return noteHttpError(err);
                }
                if (v.length !== want) throw Error(`gguf cache: short gap read at ${at} (${v.length} of ${want})`);
                try {
                  await h.write(at, v, false);
                } catch (err) {
                  throw isQuotaError(err) ? storageQuotaError(totalSize || undefined, undefined, err instanceof Error ? err.message : String(err)) : err;
                }
                ranges = mergeRanges([...ranges, [at, at + want]]);
                scratch = new Uint8Array(v.buffer as ArrayBuffer, 0, cap);
              }
            }
          }
          await h.flush();
          const actualSize = await h.getSize();
          if (actualSize !== totalSize) {
            throw Error(`gguf cache: size mismatch on finalize (${actualSize} vs ${totalSize})`);
          }
          let verifiedSha: string | null = null;
          if (expectedSha) {
            verifiedSha = await computeFullSha256(h, totalSize, signal);
            if (verifiedSha !== expectedSha) {
              await h.close().catch(() => {});
              handle = null;
              await activeBackend.removeEntry(id).catch(() => {});
              closed = true;
              await releaseExcl();
              throw Error(`gguf cache: SHA-256 mismatch for ${canonUrl} (got ${verifiedSha}, expected ${expectedSha})`);
            }
          }
          if (!verifiedSha) {
            const finalHead = await probeHead(url, fetchFn, signal, opts.fetchCache);
            const normNow = normalizeEtag(finalHead?.etag);
            const normSaved = normalizeEtag(etag);
            const lmNow = finalHead?.lastModified?.trim() || null;
            const lmSaved = lastModified?.trim() || null;
            if (
              (finalHead?.size !== undefined && finalHead.size > 0 && finalHead.size !== totalSize)
              || (normNow && normSaved && normNow !== normSaved)
              || (lmNow && lmSaved && lmNow !== lmSaved)
            ) {
              noteHttpError(fileChangedError(url, 'changed before the download finished'));
            }
            if (!normSaved && !lmSaved) {
              disableTeeWithFallback(Error('gguf cache: server exposes neither ETag nor Last-Modified, so this copy cannot be verified without a pinned sha256 and was not kept'));
              return;
            }
          }
          const fp = await computeFingerprint(h, totalSize, signal);
          await persistMeta(true, fp, verifiedSha);
          finalized = true;
        } catch (err) {
          if (
            fallbackOnError
            && !isAbortErr(err)
            && (err as { code?: string })?.code !== 'FILE_CHANGED'
            && !/SHA-256 mismatch/i.test(err instanceof Error ? err.message : String(err))
          ) {
            disableTeeWithFallback(err);
            return;
          }
          throw err;
        }
      },

      async close() {
        if (closed || closing) return;
        closing = true;
        wakeSlotWaiters();
        try {
          await writeChain.catch(() => {});
          closed = true;
          writePool.length = 0;
          writePoolBytes = 0;
          if (abortedForChange || teeDisabled) {
            if (handle) { await handle.close().catch(() => {}); handle = null; }
            if (handleModified || (abortedForChange && resumed)) await activeBackend.removeEntry(id).catch(() => {});
          } else {
            if (!finalized && handle && totalSize > 0 && ranges.length > 0) {
              await handle.flush().catch(() => {});
              await persistMeta(false, null, null).catch(() => {});
            }
            if (handle) { await handle.close().catch(() => {}); handle = null; }
          }
        } finally {
          await releaseExcl();
        }
      },
    };
    return teeSrc;
  } catch (err) {
    if (exclRelease) { await exclRelease(); exclRelease = null; }
    if (isAbortErr(err)) throw err;
    if ((err as { code?: string })?.code === 'STORAGE_QUOTA' && !fallbackOnError) throw err;
    if ((err as { code?: string })?.code === 'FILE_CHANGED') throw err;
    // Storage refused / SecurityError / locked OPFS (P1-5) or opt-in fallbackOnError (P2-3): degrade to uncached HTTP.
    return plainFallback(err);
  }
}
