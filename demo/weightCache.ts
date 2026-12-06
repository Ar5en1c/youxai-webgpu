// SPDX-License-Identifier: Apache-2.0
// A fetch wrapper for the demo that keeps every successful model file response in IndexedDB, so a
// second visit loads the 1 GB of weights from disk. Responses are keyed by URL plus Range header (the
// engine reads the safetensors header and body as ranged GETs) and stored as 32 MiB Blob slices, so
// nothing larger than one slice sits in page memory. A response only counts as cached once every byte
// arrived and its meta record is written. Any IndexedDB failure falls back to the plain network fetch.

const DB_NAME = 'youxai-labs-demo-weights-v1';
const SLICE = 32 * 1024 * 1024;

type Meta = { parts: number; size: number; status: number; type: string; at: number };
export type ModelMark = { bytes: number; at: number };

let dbp: Promise<IDBDatabase | null> | null = null;
function db(): Promise<IDBDatabase | null> {
  if (dbp) return dbp;
  dbp = new Promise((resolve) => {
    try {
      if (typeof indexedDB === 'undefined') { resolve(null); return; }
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const d = req.result;
        if (!d.objectStoreNames.contains('blobs')) d.createObjectStore('blobs');
        if (!d.objectStoreNames.contains('meta')) d.createObjectStore('meta');
      };
      req.onsuccess = () => {
        const d = req.result;
        d.onclose = () => { dbp = null; };
        d.onversionchange = () => { d.close(); dbp = null; };
        resolve(d);
      };
      req.onerror = () => { dbp = null; resolve(null); };
      req.onblocked = () => { dbp = null; resolve(null); };
    } catch { dbp = null; resolve(null); }
  });
  return dbp;
}

function tx<T>(d: IDBDatabase, store: string, mode: IDBTransactionMode, fn: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    const t = d.transaction(store, mode);
    const req = fn(t.objectStore(store));
    t.oncomplete = () => resolve(req.result);
    t.onerror = () => reject(t.error ?? req.error);
    t.onabort = () => reject(t.error ?? Error('IndexedDB transaction aborted'));
  });
}

const partKey = (key: string, i: number) => `${key}#${String(i).padStart(5, '0')}`;
const partRange = (key: string) => IDBKeyRange.bound(`${key}#`, `${key}#￿`);

function rangeOf(init?: RequestInit): string {
  const h = init?.headers;
  if (!h) return '';
  if (h instanceof Headers) return h.get('range') ?? '';
  if (Array.isArray(h)) return h.find(([k]) => k.toLowerCase() === 'range')?.[1] ?? '';
  const rec = h as Record<string, string>;
  return rec.Range ?? rec.range ?? '';
}

function rangeLen(range: string): number {
  const m = /^bytes=(\d+)-(\d+)$/.exec(range.trim());
  return m ? Number(m[2]) - Number(m[1]) + 1 : NaN;
}

/** Count bytes as a body streams through, and call done once the whole body has passed. */
function meter(body: ReadableStream<Uint8Array>, onChunk: (c: Uint8Array) => void, onEnd: () => void): ReadableStream<Uint8Array> {
  return body.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, ctl) { onChunk(chunk); ctl.enqueue(chunk); },
    flush() { onEnd(); },
  }));
}

export type CacheStats = { hits: number; misses: number; fromDisk: number; fromNet: number; writeFailed: boolean };

/**
 * Build a fetch for the engine's `fetch` option. onBytes sees every body byte as it is read, from
 * disk or from the network, which is what the throughput readout uses. Pass cache=false to skip
 * IndexedDB (no room, or the visitor cleared it).
 */
export function cachingFetch(onBytes: (n: number, fromDisk: boolean) => void, cache = true): { fetch: typeof fetch; stats: CacheStats; settled: () => Promise<void> } {
  const stats: CacheStats = { hits: 0, misses: 0, fromDisk: 0, fromNet: 0, writeFailed: false };
  const writes: Promise<unknown>[] = [];
  const net = globalThis.fetch.bind(globalThis);

  const f = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    const range = rangeOf(init);
    const key = `${url}|${range}`;
    const d = cache && (!init?.method || init.method === 'GET') ? await db() : null;

    if (d) {
      try {
        const m = await tx<Meta | undefined>(d, 'meta', 'readonly', (s) => s.get(key));
        if (m) {
          const parts = await tx<Blob[]>(d, 'blobs', 'readonly', (s) => s.getAll(partRange(key)));
          const blob = new Blob(parts, { type: m.type });
          if (parts.length === m.parts && blob.size === m.size) {
            stats.hits++;
            const body = meter(blob.stream(), (c) => { stats.fromDisk += c.byteLength; onBytes(c.byteLength, true); }, () => {});
            return new Response(body, { status: m.status, headers: { 'content-type': m.type, 'content-length': String(m.size) } });
          }
        }
      } catch { /* fall through to the network */ }
    }

    const res = await net(input, init);
    stats.misses++;
    if (!res.body) return res;
    // Compressed bodies decode to a different length than Content-Length, so only trust a Range length or an identity length.
    const encoded = !!res.headers.get('content-encoding') && res.headers.get('content-encoding') !== 'identity';
    const want = range ? rangeLen(range) : encoded ? NaN : Number(res.headers.get('content-length') ?? NaN);
    const store = d && res.ok && !stats.writeFailed;
    let buf: Uint8Array[] = [], bufLen = 0, total = 0, part = 0, closed = false;
    let chain: Promise<unknown> = Promise.resolve();
    const fail = () => {
      if (stats.writeFailed) return;
      stats.writeFailed = true;
      if (d) void tx(d, 'blobs', 'readwrite', (s) => s.delete(partRange(key))).catch(() => {});
    };
    const cut = () => {
      if (!d || !bufLen || stats.writeFailed) { buf = []; bufLen = 0; return; }
      const blob = new Blob(buf as BlobPart[]); const i = part++;
      buf = []; bufLen = 0;
      chain = chain.then(() => {
        if (stats.writeFailed) return;
        return tx(d, 'blobs', 'readwrite', (s) => s.put(blob, partKey(key, i)));
      }).catch(fail);
    };
    const finish = () => {
      if (!store || closed || stats.writeFailed) return;
      closed = true; cut();
      const meta: Meta = { parts: part, size: total, status: res.status, type: res.headers.get('content-type') ?? '', at: Date.now() };
      chain = chain.then(() => { if (!stats.writeFailed) return tx(d!, 'meta', 'readwrite', (s) => s.put(meta, key)); }).catch(fail);
      writes.push(chain);
    };
    const body = meter(res.body, (c) => {
      total += c.byteLength; stats.fromNet += c.byteLength; onBytes(c.byteLength, false);
      if (!store || closed) return;
      buf.push(c); bufLen += c.byteLength;
      if (bufLen >= SLICE) cut();
      // The engine cancels the weight stream once it has every tensor, so finish on the expected length, not only on flush.
      if (Number.isFinite(want) && total >= want) finish();
    }, finish);
    return new Response(body, { status: res.status, statusText: res.statusText, headers: res.headers });
  };
  // Resolves once every started IndexedDB write has landed or failed.
  const settled = async () => { await Promise.all(writes); };
  return { fetch: f as typeof fetch, stats, settled };
}

const markKey = (base: string) => `model:${base}`;

/** Marks a model base URL as fully cached after a load that read everything from disk or stored it all. */
export async function markModel(base: string, bytes: number): Promise<boolean> {
  const d = await db(); if (!d) return false;
  try { await tx(d, 'meta', 'readwrite', (s) => s.put({ bytes, at: Date.now() } satisfies ModelMark, markKey(base))); return true; } catch { return false; }
}

/** False when IndexedDB will not open at all (some private windows, blocked site data). */
export async function cacheAvailable(): Promise<boolean> { return !!(await db()); }

export async function modelMark(base: string): Promise<ModelMark | null> {
  const d = await db(); if (!d) return null;
  try { return (await tx<ModelMark | undefined>(d, 'meta', 'readonly', (s) => s.get(markKey(base)))) ?? null; } catch { return null; }
}

export async function clearCache(): Promise<void> {
  const d = await db(); if (!d) return;
  await Promise.all(['blobs', 'meta'].map((s) => tx(d, s, 'readwrite', (st) => st.clear()).catch(() => {})));
}

/** Free browser storage in bytes, or Infinity when the browser will not say. */
export async function freeBytes(): Promise<number> {
  try {
    const e = await navigator.storage?.estimate?.();
    if (!e || e.quota === undefined) return Infinity;
    return e.quota - (e.usage ?? 0);
  } catch { return Infinity; }
}
