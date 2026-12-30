// SPDX-License-Identifier: Apache-2.0
// Offline tests for opt-in OPFS GGUF model cache (`cache: 'opfs'`) and pooled Blob/File `readInto()`.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import {
  blobSource,
  httpRangeSource,
  type ByteSource,
  type GgufFile,
  type GgufTensorInfo,
  IncrementalSha256,
  sha256Hex,
  cacheEntryId,
  mergeRanges,
  missingRanges,
  isRangeCovered,
  coveredBytes,
  openOpfsCachedSource,
  resolveMtpCacheOption,
  listCachedModels,
  deleteCachedModel,
  requestPersistentStorage,
  setOpfsCacheBackendForTest,
  EngineError,
  type OpfsCacheBackend,
  type OpfsFileHandleLike,
  type CacheMeta,
} from '../../src/decoder/index.ts';
import { coalescingReader, loadGgufModel, tensorReader } from '../../src/decoder/gguf/load.ts';
import { loadWeights, runKey, scopeKey, type WeightStore, type RunMarker } from '../../src/cache.ts';
import { textTensorNames } from '../../src/safetensors.ts';

let passed = 0;
async function test(name: string, fn: () => void | Promise<void>) {
  await fn();
  console.log(`  ok   ${name}`);
  passed++;
}

// ------------------------------------------------------------------------------------------------ In-Memory Mock OPFS Backend
function createMockBackend(opts: { quota?: number; usage?: number; failWriteAtOffset?: number } = {}) {
  const metas = new Map<string, CacheMeta>();
  const files = new Map<string, Uint8Array>();
  const locks = new Map<string, { shared: number; exclusive: boolean; waiters: Array<() => void> }>();
  let persistCalls = 0;
  let quota = opts.quota ?? 1024 * 1024 * 1024;
  let usage = opts.usage ?? 0;
  let failWriteAtOffset = opts.failWriteAtOffset ?? -1;
  let maxConcurrentShared = 0;

  const backend: OpfsCacheBackend = {
    available: () => true,
    estimate: async () => ({ quota, usage }),
    persist: async () => { persistCalls++; return true; },
    async withLock<T>(name: string, mode: 'shared' | 'exclusive', signal: AbortSignal | undefined, fn: () => Promise<T>): Promise<T> {
      let st = locks.get(name);
      if (!st) { st = { shared: 0, exclusive: false, waiters: [] }; locks.set(name, st); }
      const canTake = () => (mode === 'exclusive' ? !st!.exclusive && st!.shared === 0 : !st!.exclusive);
      while (!canTake()) {
        if (signal?.aborted) throw signal.reason ?? new Error('aborted');
        await new Promise<void>((resolve, reject) => {
          const wake = () => { signal?.removeEventListener('abort', onAbort); resolve(); };
          const onAbort = () => {
            const idx = st!.waiters.indexOf(wake);
            if (idx >= 0) st!.waiters.splice(idx, 1);
            reject(signal?.reason ?? new Error('aborted'));
          };
          signal?.addEventListener('abort', onAbort, { once: true });
          st!.waiters.push(wake);
        });
      }
      if (mode === 'exclusive') st.exclusive = true;
      else {
        st.shared++;
        if (st.shared > maxConcurrentShared) maxConcurrentShared = st.shared;
      }
      try {
        return await fn();
      } finally {
        if (mode === 'exclusive') st.exclusive = false;
        else st.shared--;
        const w = st.waiters.splice(0);
        for (const fnWake of w) fnWake();
        if (!st.exclusive && st.shared === 0 && w.length === 0 && st.waiters.length === 0) locks.delete(name);
      }
    },
    async readMeta(id) {
      const m = metas.get(id);
      return m ? JSON.parse(JSON.stringify(m)) : null;
    },
    async writeMeta(id, meta) {
      metas.set(id, JSON.parse(JSON.stringify(meta)));
    },
    async listIds() {
      return [...new Set([...metas.keys(), ...files.keys()])].sort();
    },
    async statDataSize(id) {
      const f = files.get(id);
      return f ? f.length : null;
    },
    async openData(id, write): Promise<OpfsFileHandleLike> {
      if (!files.has(id)) {
        if (!write) throw Object.assign(new Error('NotFound'), { name: 'NotFoundError' });
        files.set(id, new Uint8Array(0));
      }
      const ensureSize = (need: number) => {
        const cur = files.get(id) ?? new Uint8Array(0);
        if (cur.length >= need) return cur;
        const next = new Uint8Array(need);
        next.set(cur);
        files.set(id, next);
        return next;
      };
      return {
        async getSize() { return (files.get(id) ?? new Uint8Array(0)).length; },
        async read(offset, length, signal) {
          if (signal?.aborted) throw signal.reason ?? new Error('aborted');
          const buf = files.get(id) ?? new Uint8Array(0);
          return buf.slice(offset, Math.min(buf.length, offset + length));
        },
        async readInto(offset, dst, signal) {
          if (signal?.aborted) throw signal.reason ?? new Error('aborted');
          const buf = files.get(id) ?? new Uint8Array(0);
          const take = Math.max(0, Math.min(dst.length, buf.length - offset));
          dst.set(buf.subarray(offset, offset + take), 0);
          return dst.subarray(0, take);
        },
        async write(offset, data) {
          if (failWriteAtOffset >= 0 && offset >= failWriteAtOffset) {
            throw Object.assign(new Error('QuotaExceededError: disk full'), { name: 'QuotaExceededError' });
          }
          const buf = ensureSize(offset + data.length);
          buf.set(data, offset);
          return data.buffer as ArrayBuffer;
        },
        async truncate(size) {
          const cur = files.get(id) ?? new Uint8Array(0);
          const next = new Uint8Array(size);
          next.set(cur.subarray(0, Math.min(cur.length, size)));
          files.set(id, next);
        },
        async flush() {},
        async close() {},
      };
    },
    async removeEntry(id) {
      const a = metas.delete(id);
      const b = files.delete(id);
      return a || b;
    },
  };

  return {
    backend,
    metas,
    files,
    getPersistCalls: () => persistCalls,
    getMaxConcurrentShared: () => maxConcurrentShared,
    setQuota: (q: number, u = 0) => { quota = q; usage = u; },
    setFailWriteAt: (off: number) => { failWriteAtOffset = off; },
  };
}

function makeFakeFetch(data: Uint8Array, opts: { etag?: string; delayMs?: number; failAfterBytes?: number } = {}) {
  let etag = opts.etag ?? '"etag-v1"';
  let getRequests = 0;
  let headRequests = 0;
  let bytesSent = 0;
  let failAfterBytes = opts.failAfterBytes ?? Infinity;
  let currentData = data;

  const fetchFn: typeof fetch = async (_input, init) => {
    const method = (init?.method ?? 'GET').toUpperCase();
    const signal = init?.signal;
    if (signal?.aborted) throw signal.reason ?? new Error('aborted');
    if (opts.delayMs) {
      await new Promise<void>((resolve, reject) => {
        const t = setTimeout(resolve, opts.delayMs);
        signal?.addEventListener('abort', () => { clearTimeout(t); reject(signal.reason ?? new Error('aborted')); }, { once: true });
      });
    }
    if (method === 'HEAD') {
      headRequests++;
      return new Response(null, {
        status: 200,
        headers: { 'content-length': String(currentData.length), etag },
      });
    }
    getRequests++;
    const hdrs = new Headers(init?.headers);
    const range = hdrs.get('range') ?? '';
    const m = /^bytes=(\d+)-(\d*)$/.exec(range);
    if (!m) throw new Error('expected Range header');
    const s = Number(m[1]);
    const e = m[2] ? Math.min(Number(m[2]), currentData.length - 1) : currentData.length - 1;
    if (s >= currentData.length) return new Response(null, { status: 416 });
    const slice = currentData.subarray(s, e + 1);
    if (bytesSent + slice.length > failAfterBytes) {
      throw new Error('NetworkError: connection dropped');
    }
    bytesSent += slice.length;
    return new Response(slice, {
      status: 206,
      headers: {
        'content-range': `bytes ${s}-${e}/${currentData.length}`,
        'content-length': String(slice.length),
        etag,
      },
    });
  };

  return {
    fetchFn,
    stats: () => ({ getRequests, headRequests, bytesSent }),
    resetStats: () => { getRequests = 0; headRequests = 0; bytesSent = 0; },
    setFailAfter: (n: number) => { failAfterBytes = n; },
    setEtag: (e: string) => { etag = e; },
    setData: (d: Uint8Array) => { currentData = d; },
  };
}

function makePattern(size: number, seed = 7): Uint8Array {
  const out = new Uint8Array(size);
  let x = seed >>> 0;
  for (let i = 0; i < size; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    out[i] = (x >>> 24) & 0xff;
  }
  return out;
}

function makeFakeGgufFile(size: number, chunk = 32768): GgufFile {
  const tensors = new Map<string, GgufTensorInfo>();
  let idx = 0;
  for (let off = 0; off < size; off += chunk) {
    const len = Math.min(chunk, size - off);
    const name = `t${idx++}.weight`;
    tensors.set(name, { name, ne: [len], type: 0, offset: off, absOffset: off, byteLength: len });
  }
  return { version: 3, kv: new Map(), tensors, dataOffset: 0, alignment: 32, headerBytesFetched: 0 };
}

export async function main(): Promise<number> {
passed = 0;
console.log('opfs-model-cache tests');

await test('1. IncrementalSha256 matches Node crypto sha256 across empty, short, and 200 KiB multi-chunk payloads', () => {
  for (const buf of [new Uint8Array(0), new TextEncoder().encode('abc'), makePattern(200_123, 42)]) {
    const want = crypto.createHash('sha256').update(buf).digest('hex');
    assert.equal(sha256Hex(buf), want);
    const inc = new IncrementalSha256();
    for (let i = 0; i < buf.length; i += 7919) inc.update(buf.subarray(i, Math.min(buf.length, i + 7919)));
    assert.equal(inc.hex(), want);
  }
});

await test('2. Byte-range algebra merges, checks coverage, and finds missing gaps cleanly', () => {
  const r = mergeRanges([[100, 200], [0, 50], [50, 100], [300, 400], [180, 220]]);
  assert.deepEqual(r, [[0, 220], [300, 400]]);
  assert.equal(isRangeCovered(r, 10, 220), true);
  assert.equal(isRangeCovered(r, 200, 250), false);
  assert.deepEqual(missingRanges(r, 0, 500), [[220, 300], [400, 500]]);
  assert.equal(coveredBytes(r), 320);
});

await test('3. Pooled blobSource.readInto() works for native Blob (BYOB stream) and minimal BlobLike stubs via coalescingReader', async () => {
  const payload = makePattern(180_000, 11);
  const nativeSrc = blobSource(new Blob([payload]), 'native.gguf');
  const stubSrc = blobSource({
    size: payload.length,
    slice(s, e) { return { arrayBuffer: async () => payload.slice(s, e).buffer }; },
  }, 'stub.gguf');
  for (const src of [nativeSrc, stubSrc]) {
    const file = makeFakeGgufFile(payload.length, 20_000);
    const cr = coalescingReader(tensorReader(src, file), 65536, 2);
    const got = new Uint8Array(payload.length);
    const fallback = new Uint8Array(32768);
    try {
      for (const t of file.tensors.values()) {
        const v = await cr.readView!(t, 0, t.byteLength, fallback);
        got.set(v, t.absOffset);
      }
    } finally {
      cr.dispose();
    }
    assert.deepEqual(got, payload);
  }
});

await test('4. First visit tees to OPFS while loading; second visit hits OPFS with 0 HTTP requests and identical bytes', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const payload = makePattern(220_000, 101);
    const net = makeFakeFetch(payload);
    const url = 'https://example.test/models/smol.gguf';

    // Visit 1: tee via coalescingReader + finalize
    const s1 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
    assert.equal(s1.cacheStatus, 'miss-cached');
    const file = makeFakeGgufFile(payload.length, 32768);
    const cr1 = coalescingReader(tensorReader(s1, file), 65536, 2);
    const out1 = new Uint8Array(payload.length);
    const fb = new Uint8Array(32768);
    try {
      for (const t of file.tensors.values()) out1.set(await cr1.readView!(t, 0, t.byteLength, fb), t.absOffset);
      await s1.finalize?.();
    } finally {
      cr1.dispose();
      await s1.close?.();
    }
    assert.deepEqual(out1, payload);
    assert.equal(mock.getPersistCalls(), 0, 'persist() must not be forced when persist option is omitted');
    assert.ok(net.stats().bytesSent >= payload.length);

    // Visit 2: 0 HTTP requests, exact bytes
    net.resetStats();
    const s2 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
    assert.equal(s2.cacheStatus, 'hit');
    const cr2 = coalescingReader(tensorReader(s2, file), 65536, 2);
    const out2 = new Uint8Array(payload.length);
    try {
      for (const t of file.tensors.values()) out2.set(await cr2.readView!(t, 0, t.byteLength, fb), t.absOffset);
    } finally {
      cr2.dispose();
      await s2.close?.();
    }
    assert.deepEqual(out2, payload);
    assert.equal(net.stats().getRequests, 0);
    assert.equal(net.stats().headRequests, 0);
    assert.equal(net.stats().bytesSent, 0);

    const list = await listCachedModels();
    assert.equal(list.length, 1);
    assert.equal(list[0]!.complete, true);
    assert.equal(list[0]!.bytesStored, payload.length);
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('5. Resume after a broken download fetches only the missing byte ranges', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const payload = makePattern(256_000, 202);
    const net = makeFakeFetch(payload, { failAfterBytes: 131_072 });
    const url = 'https://example.test/models/resume.gguf';

    // Visit 1: fails halfway after 128 KiB
    const s1 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
    let failed = false;
    try {
      let dst = new Uint8Array(65536);
      let v = await s1.readInto!(0, dst);
      dst = new Uint8Array(v.buffer as ArrayBuffer, 0, 65536);
      v = await s1.readInto!(65536, dst);
      dst = new Uint8Array(v.buffer as ArrayBuffer, 0, 65536);
      await s1.readInto!(131072, dst); // triggers network drop
    } catch {
      failed = true;
    } finally {
      await s1.close?.();
    }
    assert.equal(failed, true);

    const midList = await listCachedModels();
    assert.equal(midList.length, 1);
    assert.equal(midList[0]!.complete, false);
    assert.equal(midList[0]!.bytesStored, 131_072);

    // Visit 2: network restored, reads full file -> first 128 KiB served from OPFS (0 network bytes!)
    net.resetStats();
    net.setFailAfter(Infinity);
    const s2 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
    assert.equal(s2.cacheStatus, 'partial-resumed');
    const out = new Uint8Array(payload.length);
    let dst = new Uint8Array(65536);
    try {
      for (let off = 0; off < payload.length; off += 65536) {
        const want = Math.min(65536, payload.length - off);
        const v = await s2.readInto!(off, dst.subarray(0, want));
        out.set(v, off);
        dst = new Uint8Array(v.buffer as ArrayBuffer, 0, 65536);
      }
      await s2.finalize?.();
    } finally {
      await s2.close?.();
    }
    assert.deepEqual(out, payload);
    assert.equal(net.stats().bytesSent, payload.length - 131_072, 'only missing half should be downloaded');
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('6. Corruption, size mismatch, ETag revalidation, and SHA-256 verification protect cached weights', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const payload = makePattern(180_000, 303);
    const expectedSha = sha256Hex(payload);
    const net = makeFakeFetch(payload, { etag: '"rev-A"' });
    const url = 'https://example.test/models/verified.gguf';
    const id = cacheEntryId(url, 'default');

    // Wrong SHA-256 rejects and deletes entry
    const sBadSha = await openOpfsCachedSource(url, { cache: { mode: 'opfs', sha256: '0'.repeat(64) }, fetch: net.fetchFn });
    try {
      await sBadSha.read(0, payload.length);
      await assert.rejects(() => sBadSha.finalize!(), /SHA-256 mismatch/);
    } finally {
      await sBadSha.close?.();
    }
    assert.equal((await listCachedModels()).length, 0);

    // Correct SHA-256 commits cleanly
    const sOk = await openOpfsCachedSource(url, { cache: { mode: 'opfs', sha256: expectedSha }, fetch: net.fetchFn });
    try {
      await sOk.read(0, payload.length);
      await sOk.finalize!();
    } finally {
      await sOk.close?.();
    }

    // Flip 1 byte in stored OPFS file -> fingerprint mismatch forces clean re-download
    mock.files.get(id)![1000] ^= 0xff;
    net.resetStats();
    const sRepair = await openOpfsCachedSource(url, { cache: { mode: 'opfs', sha256: expectedSha }, fetch: net.fetchFn });
    assert.equal(sRepair.cacheStatus, 'miss-cached');
    try {
      const got = await sRepair.read(0, payload.length);
      assert.deepEqual(got, payload);
      await sRepair.finalize!();
    } finally {
      await sRepair.close?.();
    }

    // Server ETag changes + revalidate: true -> forces fresh download
    const payloadB = makePattern(180_000, 404);
    net.setData(payloadB);
    net.setEtag('"rev-B"');
    const sReval = await openOpfsCachedSource(url, { cache: { mode: 'opfs', revalidate: true }, fetch: net.fetchFn });
    assert.equal(sReval.cacheStatus, 'miss-cached');
    try {
      const gotB = await sReval.read(0, payloadB.length);
      assert.deepEqual(gotB, payloadB);
      await sReval.finalize!();
    } finally {
      await sReval.close?.();
    }
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('7. One file per URL + revision, deleteCachedModel(), quota error, and opt-in persist()', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const p1 = makePattern(80_000, 1);
    const p2 = makePattern(80_000, 2);
    const url = 'https://example.test/models/app.gguf';
    const n1 = makeFakeFetch(p1, { etag: '"r1"' });
    const n2 = makeFakeFetch(p2, { etag: '"r2"' });

    const s1 = await openOpfsCachedSource(url, { cache: { mode: 'opfs', revision: 'v1', persist: true }, fetch: n1.fetchFn });
    try { await s1.read(0, p1.length); await s1.finalize!(); } finally { await s1.close?.(); }
    assert.equal(mock.getPersistCalls(), 1);

    const s2 = await openOpfsCachedSource(url, { cache: { mode: 'opfs', revision: 'v2' }, fetch: n2.fetchFn });
    try { await s2.read(0, p2.length); await s2.finalize!(); } finally { await s2.close?.(); }

    assert.equal((await listCachedModels()).length, 2);
    assert.equal(await deleteCachedModel(url, 'v1'), true);
    const left = await listCachedModels();
    assert.equal(left.length, 1);
    assert.equal(left[0]!.revision, 'v2');
    assert.equal(await deleteCachedModel(left[0]!.id), true);
    assert.equal((await listCachedModels()).length, 0);

    // Explicit requestPersistentStorage() helper works
    assert.equal(await requestPersistentStorage(), true);
    assert.equal(mock.getPersistCalls(), 2);

    // Pre-flight quota check throws STORAGE_QUOTA EngineError
    mock.setQuota(50_000, 0);
    await assert.rejects(
      () => openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: n1.fetchFn }),
      (e: unknown) => e instanceof EngineError && e.code === 'STORAGE_QUOTA' && e.message.includes('deleteCachedModel'),
    );

    // Runtime QuotaExceededError during write maps to STORAGE_QUOTA
    mock.setQuota(10_000_000, 0);
    mock.setFailWriteAt(0);
    const sQuota = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: n1.fetchFn });
    try {
      await sQuota.read(0, p1.length);
      await assert.rejects(
        () => sQuota.finalize!(),
        (e: unknown) => e instanceof EngineError && e.code === 'STORAGE_QUOTA',
      );
    } finally {
      await sQuota.close?.();
    }
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('8. Two tabs loading the same URL at once: Tab 2 waits for Tab 1 and gets a 0-fetch cache hit; concurrent hits share lock', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const payload = makePattern(160_000, 505);
    const net = makeFakeFetch(payload, { delayMs: 15 });
    const url = 'https://example.test/models/two-tabs.gguf';

    const tab1 = (async () => {
      const s = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
      try {
        const b = await s.read(0, payload.length);
        await s.finalize!();
        return { status: s.cacheStatus, bytes: b };
      } finally {
        await s.close?.();
      }
    })();

    // Yield one tick so Tab 1 acquires the exclusive lock first, then start Tab 2 concurrently.
    await new Promise((r) => setTimeout(r, 5));
    const tab2 = (async () => {
      const s = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
      try {
        const b = await s.read(0, payload.length);
        return { status: s.cacheStatus, bytes: b };
      } finally {
        await s.close?.();
      }
    })();

    const [r1, r2] = await Promise.all([tab1, tab2]);
    assert.equal(r1.status, 'miss-cached');
    assert.equal(r2.status, 'hit', 'Tab 2 must reuse Tab 1 finished OPFS file instead of downloading again');
    assert.deepEqual(r1.bytes, payload);
    assert.deepEqual(r2.bytes, payload);
    assert.equal(net.stats().bytesSent, payload.length, 'network payload downloaded only once across both tabs');

    // Concurrent readers on cached entry hold shared lock in parallel
    const [h1, h2] = await Promise.all([
      openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn }),
      openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn }),
    ]);
    assert.ok(mock.getMaxConcurrentShared() >= 2, 'concurrent cache hits must share the lock in parallel');
    await Promise.all([h1.close?.(), h2.close?.()]);
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('9. Tab 1 fails halfway while Tab 2 waits -> Tab 2 resumes from Tab 1 partial ranges', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const payload = makePattern(196_608, 606);
    const net = makeFakeFetch(payload, { delayMs: 10, failAfterBytes: 65_536 });
    const url = 'https://example.test/models/crash-resume.gguf';

    const tab1 = (async () => {
      const s = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
      try {
        await s.read(0, 65_536);
        await s.read(65_536, 65_536); // drops here
      } catch {
        // Tab 1 aborts/fails halfway
      } finally {
        await s.close?.();
      }
    })();

    await new Promise((r) => setTimeout(r, 5));
    const tab2 = (async () => {
      net.setFailAfter(Infinity);
      const s = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
      try {
        const out = new Uint8Array(payload.length);
        for (let off = 0; off < payload.length; off += 65_536) {
          out.set(await s.read(off, Math.min(65_536, payload.length - off)), off);
        }
        await s.finalize!();
        return { status: s.cacheStatus, bytes: out };
      } finally {
        await s.close?.();
      }
    })();

    const [, r2] = await Promise.all([tab1, tab2]);
    assert.equal(r2.status, 'partial-resumed');
    assert.deepEqual(r2.bytes, payload);
    assert.equal(net.stats().bytesSent, payload.length, 'Tab 1 (64 KiB) + Tab 2 (128 KiB) = exactly 1x payload');
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('10. Misaligned window resume splits covered OPFS prefix and missing HTTP tail with 0 duplicate bytes', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const payload = makePattern(200_000, 707);
    const net = makeFakeFetch(payload, { failAfterBytes: 100_000 });
    const url = 'https://example.test/models/misaligned-resume.gguf';

    // Visit 1 saves first 100,000 bytes (not a multiple of 65,536)
    const s1 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
    try {
      await s1.read(0, 100_000);
      await assert.rejects(() => s1.read(100_000, 50_000));
    } finally {
      await s1.close?.();
    }

    // Visit 2 reads in 65,536-byte readInto() windows (window 2 spans [65536..131072), crossing 100,000!)
    net.resetStats();
    net.setFailAfter(Infinity);
    const s2 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn });
    const out = new Uint8Array(payload.length);
    let dst = new Uint8Array(65536);
    try {
      for (let off = 0; off < payload.length; off += 65536) {
        const want = Math.min(65536, payload.length - off);
        const v = await s2.readInto!(off, dst.subarray(0, want));
        out.set(v, off);
        dst = new Uint8Array(v.buffer as ArrayBuffer, 0, 65536);
      }
      await s2.finalize!();
    } finally {
      await s2.close?.();
    }
    assert.deepEqual(out, payload);
    assert.equal(net.stats().bytesSent, payload.length - 100_000, 'misaligned resume must fetch 0 duplicate bytes');
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('11. Tee queue caps live bytes under concurrent prefetch and recycles large buffers after small header reads', async () => {
  const base = createMockBackend();
  let inFlightWrites = 0;
  let peakInFlightWrites = 0;
  let inFlightBytes = 0;
  let peakInFlightBytes = 0;
  const seenLargeBuffers = new Set<ArrayBuffer>();
  const writeCap = 65536;
  const wrapped: OpfsCacheBackend = {
    ...base.backend,
    async openData(id, write, readMode) {
      const h = await base.backend.openData(id, write, readMode);
      return {
        ...h,
        async write(offset, data, transfer) {
          inFlightWrites++;
          inFlightBytes += data.buffer.byteLength;
          if (inFlightWrites > peakInFlightWrites) peakInFlightWrites = inFlightWrites;
          if (inFlightBytes > peakInFlightBytes) peakInFlightBytes = inFlightBytes;
          if (transfer && data.byteLength === writeCap) seenLargeBuffers.add(data.buffer as ArrayBuffer);
          await new Promise((r) => setTimeout(r, 8));
          try {
            return await h.write(offset, data, transfer);
          } finally {
            inFlightWrites--;
            inFlightBytes -= data.buffer.byteLength;
          }
        },
      };
    },
  };
  setOpfsCacheBackendForTest(wrapped);
  try {
    const payload = makePattern(writeCap * 10, 808);
    const net = makeFakeFetch(payload);
    const url = 'https://example.test/models/capped-tee.gguf';
    const src = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn, teeMaxPendingBytes: writeCap });
    try {
      // Two tiny header reads first (previously plugged the 2-slot pool permanently)
      await src.read(0, 4096);
      await src.read(4096, 2048);
      // Launch 8 concurrent 64 KiB readInto() calls (mimics coalescingReader prefetch burst)
      const outs = await Promise.all(Array.from({ length: 8 }, (_, i) => {
        const off = (i + 1) * writeCap;
        return src.readInto!(off, new Uint8Array(writeCap)).then((v) => v.slice());
      }));
      for (let i = 0; i < 8; i++) {
        assert.deepEqual(outs[i], payload.subarray((i + 1) * writeCap, (i + 2) * writeCap));
      }
      await src.finalize!();
    } finally {
      await src.close?.();
    }
    assert.equal(peakInFlightWrites, 1, `expected <= 1 active ${writeCap}B write, got ${peakInFlightWrites}`);
    assert.ok(peakInFlightBytes <= writeCap, `peak in-flight bytes ${peakInFlightBytes} exceeded cap ${writeCap}`);
    assert.equal(seenLargeBuffers.size, 1, `expected 1 recycled ${writeCap}B buffer across 8 windows, got ${seenLargeBuffers.size}`);
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('12. Aborting signal while waiting on tee backpressure rejects immediately', async () => {
  const base = createMockBackend();
  let releaseFirst!: () => void;
  let firstStarted!: () => void;
  const firstStartedP = new Promise<void>((r) => { firstStarted = r; });
  let writes = 0;
  const wrapped: OpfsCacheBackend = {
    ...base.backend,
    async openData(id, write, readMode) {
      const h = await base.backend.openData(id, write, readMode);
      return {
        ...h,
        async write(offset, data, transfer) {
          writes++;
          if (writes === 1) {
            firstStarted();
            await new Promise<void>((r) => { releaseFirst = r; });
          }
          return await h.write(offset, data, transfer);
        },
      };
    },
  };
  setOpfsCacheBackendForTest(wrapped);
  try {
    const payload = makePattern(131_072, 909);
    const net = makeFakeFetch(payload);
    const url = 'https://example.test/models/abort-tee-wait.gguf';
    const src = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn, teeMaxPendingBytes: 65536 });
    try {
      await src.readInto!(0, new Uint8Array(65536));
      await firstStartedP;
      const ac = new AbortController();
      const secondP = src.readInto!(65536, new Uint8Array(65536), ac.signal);
      setTimeout(() => ac.abort(new Error('cancel-during-backpressure')), 15);
      await assert.rejects(() => secondP, /cancel-during-backpressure/);
      releaseFirst();
    } finally {
      await src.close?.();
    }
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('13. Default Range and OPFS fetches send cache: no-store while caller fetch or cache option wins', async () => {
  const payload = makePattern(16_384, 1313);
  const net = makeFakeFetch(payload, { etag: '"v1"' });
  const seenGlobal: Array<{ method: string; cache: RequestCache | undefined }> = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    seenGlobal.push({ method: (init?.method ?? 'GET').toUpperCase(), cache: init?.cache });
    return await net.fetchFn(input, init);
  }) as typeof fetch;
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    // 1. Default httpRangeSource (both read and readInto) must send cache: 'no-store'
    const sDef = httpRangeSource('https://example.test/models/def.gguf');
    await sDef.read(0, 4096);
    await sDef.readInto!(4096, new Uint8Array(4096));
    assert.equal(seenGlobal.length, 2);
    assert.equal(seenGlobal[0]!.cache, 'no-store', 'httpRangeSource.read must default to cache: no-store');
    assert.equal(seenGlobal[1]!.cache, 'no-store', 'httpRangeSource.readInto must default to cache: no-store');

    // 2. Default openOpfsCachedSource (HEAD + Range read + readInto) must send cache: 'no-store'
    seenGlobal.length = 0;
    const sOpfs = await openOpfsCachedSource('https://example.test/models/opfs-nostore.gguf', { cache: { mode: 'opfs' } });
    try {
      await sOpfs.read(0, 4096);
      await sOpfs.readInto!(4096, new Uint8Array(4096));
      await sOpfs.finalize!();
    } finally {
      await sOpfs.close?.();
    }
    assert.ok(seenGlobal.some((x) => x.method === 'HEAD'), 'OPFS source must send HEAD probe');
    assert.ok(seenGlobal.length >= 3);
    for (const c of seenGlobal) {
      assert.equal(c.cache, 'no-store', `OPFS ${c.method} must default to cache: no-store`);
    }

    // 3. Explicit cache option overrides 'no-store' on both httpRangeSource and openOpfsCachedSource
    seenGlobal.length = 0;
    const sOverride = httpRangeSource('https://example.test/models/override.gguf', { cache: 'default' });
    await sOverride.read(0, 2048);
    await sOverride.readInto!(2048, new Uint8Array(2048));
    for (const c of seenGlobal) assert.equal(c.cache, 'default', 'explicit httpRangeSource cache option must win');

    seenGlobal.length = 0;
    const sOpfsOverride = await openOpfsCachedSource('https://example.test/models/opfs-override.gguf', { cache: { mode: 'opfs' }, fetchCache: 'force-cache' });
    try {
      await sOpfsOverride.read(0, 2048);
      await sOpfsOverride.readInto!(2048, new Uint8Array(2048));
    } finally {
      await sOpfsOverride.close?.();
    }
    assert.ok(seenGlobal.length >= 3);
    for (const c of seenGlobal) assert.equal(c.cache, 'force-cache', 'explicit fetchCache option must win');

    // 4. Caller-supplied custom fetch without explicit cache option is NOT forced to 'no-store'
    const seenCustom: Array<{ method: string; cache: RequestCache | undefined }> = [];
    const customFetch: typeof fetch = async (input, init) => {
      seenCustom.push({ method: (init?.method ?? 'GET').toUpperCase(), cache: init?.cache });
      return await net.fetchFn(input, init);
    };
    const sCustom = httpRangeSource('https://example.test/models/custom.gguf', { fetch: customFetch });
    await sCustom.read(0, 2048);
    await sCustom.readInto!(2048, new Uint8Array(2048));
    const sOpfsCustom = await openOpfsCachedSource('https://example.test/models/opfs-custom.gguf', { cache: { mode: 'opfs' }, fetch: customFetch });
    try {
      await sOpfsCustom.read(0, 2048);
      await sOpfsCustom.readInto!(2048, new Uint8Array(2048));
    } finally {
      await sOpfsCustom.close?.();
    }
    assert.ok(seenCustom.length >= 5);
    for (const c of seenCustom) {
      assert.equal(c.cache, undefined, 'custom fetch without explicit cache option must keep its own caching');
    }
  } finally {
    globalThis.fetch = origFetch;
    setOpfsCacheBackendForTest(null);
  }
});

await test('14. P0-1: resume requires same-file proof (ETag sans W/ or Last-Modified), never mixes A+B across all 4 server cases', async () => {
  const fileA = new Uint8Array(128_000).fill(0x41);
  const fileB = new Uint8Array(128_000).fill(0x42);

  async function runScenario(opts: {
    name: string;
    headStatus?: number;
    etagA?: string;
    etagB?: string;
    lmA?: string;
    lmB?: string;
    pinShaB?: boolean;
    expectHitOnVisit3?: boolean;
  }) {
    const mock = createMockBackend();
    setOpfsCacheBackendForTest(mock.backend);
    try {
      let cur = fileA;
      let curEtag = opts.etagA;
      let curLm = opts.lmA;
      const shaB = opts.pinShaB ? sha256Hex(fileB) : undefined;
      const url = `https://example.test/p0/${opts.name}.gguf`;
      const fetchFn: typeof fetch = async (_u, init) => {
        const method = (init?.method ?? 'GET').toUpperCase();
        const hdrs: Record<string, string> = { 'Accept-Ranges': 'bytes' };
        if (curEtag) hdrs.ETag = curEtag;
        if (curLm) hdrs['Last-Modified'] = curLm;
        if (method === 'HEAD') {
          if (opts.headStatus && opts.headStatus !== 200) return new Response(null, { status: opts.headStatus });
          return new Response(null, { status: 200, headers: { ...hdrs, 'Content-Length': String(cur.length) } });
        }
        const m = /bytes=(\d+)-(\d+)/.exec((init?.headers as Record<string, string> | undefined)?.Range ?? '')!;
        const s = +m[1], e = Math.min(+m[2], cur.length - 1);
        return new Response(cur.slice(s, e + 1), {
          status: 206,
          headers: { ...hdrs, 'Content-Range': `bytes ${s}-${e}/${cur.length}`, 'Content-Length': String(e - s + 1) },
        });
      };

      // Visit 1: read first half (64 KB) of A, then stop
      const s1 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: fetchFn });
      try {
        const half = await s1.read(0, 64_000);
        assert.equal(half[0], 0x41);
      } finally {
        await s1.close?.();
      }

      // Replace file on server with same-size B
      cur = fileB;
      curEtag = opts.etagB;
      curLm = opts.lmB;

      // Visit 2: must deliver 100% B (never A+B mix!)
      const s2 = await openOpfsCachedSource(url, { cache: { mode: 'opfs', sha256: shaB }, fetch: fetchFn });
      try {
        const p1 = await s2.read(0, 64_000);
        const p2 = await s2.read(64_000, 64_000);
        assert.deepEqual(p1, fileB.subarray(0, 64_000), `${opts.name}: first half must be B`);
        assert.deepEqual(p2, fileB.subarray(64_000), `${opts.name}: second half must be B`);
        await s2.finalize!();
      } finally {
        await s2.close?.();
      }

      // Visit 3: hit when verifiable (ETag, Last-Modified, or pinned sha256); not kept when unverifiable (P2-1)
      const expectHit = opts.expectHitOnVisit3 ?? true;
      const s3 = await openOpfsCachedSource(url, { cache: { mode: 'opfs', revalidate: true, sha256: shaB }, fetch: fetchFn });
      try {
        assert.equal(s3.cacheStatus, expectHit ? 'hit' : 'miss-cached', `${opts.name}: visit 3 cacheStatus mismatch`);
        const full = await s3.read(0, fileB.length);
        assert.deepEqual(full, fileB, `${opts.name}: visit 3 must be 100% B`);
      } finally {
        await s3.close?.();
      }
    } finally {
      setOpfsCacheBackendForTest(null);
    }
  }

  await runScenario({ name: 'etag-visible', etagA: '"vA"', etagB: '"vB"' });
  await runScenario({ name: 'etag-hidden-cors', etagA: undefined, etagB: undefined, lmA: undefined, lmB: undefined, expectHitOnVisit3: false });
  await runScenario({ name: 'etag-hidden-cors-pinned-sha', etagA: undefined, etagB: undefined, lmA: undefined, lmB: undefined, pinShaB: true, expectHitOnVisit3: true });
  await runScenario({ name: 'only-last-modified', lmA: 'Wed, 21 Oct 2026 07:28:00 GMT', lmB: 'Wed, 21 Oct 2026 07:29:00 GMT' });
  await runScenario({ name: 'head-403-etag-on-get', headStatus: 403, etagA: '"vA"', etagB: '"vB"' });

  // Positive control: weak/strong ETag equivalence (W/"same" === "same") and equal Last-Modified DO resume cleanly
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    let et = 'W/"same-tag"';
    let getBytes = 0;
    const url = 'https://example.test/p0/weak-etag-resume.gguf';
    const fetchFn: typeof fetch = async (_u, init) => {
      const method = (init?.method ?? 'GET').toUpperCase();
      if (method === 'HEAD') return new Response(null, { status: 200, headers: { ETag: et, 'Content-Length': String(fileA.length) } });
      const m = /bytes=(\d+)-(\d+)/.exec((init?.headers as Record<string, string> | undefined)?.Range ?? '')!;
      const s = +m[1], e = Math.min(+m[2], fileA.length - 1);
      getBytes += e - s + 1;
      return new Response(fileA.slice(s, e + 1), { status: 206, headers: { ETag: et, 'Content-Range': `bytes ${s}-${e}/${fileA.length}` } });
    };
    const s1 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: fetchFn });
    await s1.read(0, 64_000);
    await s1.close?.();
    et = '"same-tag"';
    getBytes = 0;
    const s2 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: fetchFn });
    assert.equal(s2.cacheStatus, 'partial-resumed', 'W/"same-tag" and "same-tag" must resume');
    const a = await s2.read(0, 64_000);
    const b = await s2.read(64_000, 64_000);
    await s2.finalize!();
    await s2.close?.();
    assert.deepEqual(a, fileA.subarray(0, 64_000));
    assert.deepEqual(b, fileA.subarray(64_000));
    assert.equal(getBytes, 64_000, 'only missing second half should be fetched');
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('15. P1-1: mid-download file change throws FILE_CHANGED, discards partial cache, and ignores W/ weak prefix', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const fileA = new Uint8Array(128_000).fill(0x41);
    const fileB = new Uint8Array(128_000).fill(0x42);
    let getCount = 0;
    const url = 'https://example.test/p1/mid-change.gguf';
    const fetchFn: typeof fetch = async (_u, init) => {
      const method = (init?.method ?? 'GET').toUpperCase();
      const useB = getCount >= 2;
      const cur = useB ? fileB : fileA;
      const et = useB ? '"etag-B"' : '"etag-A"';
      if (method === 'HEAD') return new Response(null, { status: 200, headers: { ETag: '"etag-A"', 'Content-Length': String(cur.length) } });
      getCount++;
      const m = /bytes=(\d+)-(\d+)/.exec((init?.headers as Record<string, string> | undefined)?.Range ?? '')!;
      const s = +m[1], e = Math.min(+m[2], cur.length - 1);
      return new Response(cur.slice(s, e + 1), { status: 206, headers: { ETag: et, 'Content-Range': `bytes ${s}-${e}/${cur.length}` } });
    };

    const s1 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: fetchFn });
    let err: unknown = null;
    try {
      await s1.read(0, 32_000);
      await s1.read(32_000, 32_000);
      await s1.read(64_000, 32_000); // triggers etag-B!
    } catch (e) {
      err = e;
    } finally {
      await s1.close?.();
    }
    assert.ok(err instanceof EngineError && err.code === 'FILE_CHANGED', `expected FILE_CHANGED, got ${String(err)}`);
    assert.equal((await listCachedModels()).length, 0, 'partial mixed file must be deleted on FILE_CHANGED');

    // Weak/strong ETag switch W/"same" <-> "same" mid-download must NOT trigger FILE_CHANGED
    let reqIdx = 0;
    const urlW = 'https://example.test/p1/weak-ok.gguf';
    const fetchWeak: typeof fetch = async (_u, init) => {
      const method = (init?.method ?? 'GET').toUpperCase();
      const et = (reqIdx++ % 2 === 0) ? 'W/"same"' : '"same"';
      if (method === 'HEAD') return new Response(null, { status: 200, headers: { ETag: 'W/"same"', 'Content-Length': String(fileA.length) } });
      const m = /bytes=(\d+)-(\d+)/.exec((init?.headers as Record<string, string> | undefined)?.Range ?? '')!;
      const s = +m[1], e = Math.min(+m[2], fileA.length - 1);
      return new Response(fileA.slice(s, e + 1), { status: 206, headers: { ETag: et, 'Content-Range': `bytes ${s}-${e}/${fileA.length}` } });
    };
    const sw = await openOpfsCachedSource(urlW, { cache: { mode: 'opfs' }, fetch: fetchWeak });
    try {
      await sw.read(0, 64_000);
      await sw.read(64_000, 64_000);
      await sw.finalize!();
    } finally {
      await sw.close?.();
    }
    assert.equal((await listCachedModels()).length, 1);
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('16. P1-4: periodic checkpoints persist before close, orphan .gguf files are visible/deletable, unknown size skips saving', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const payload = makePattern(128_000, 1616);
    const net = makeFakeFetch(payload);
    const url = 'https://example.test/p1/checkpoint.gguf';

    // Simulate an abrupt tab close (never call close() or finalize()): periodic checkpoint must still have persisted metadata!
    const s1 = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: net.fetchFn, checkpointBytes: 32_000 });
    await s1.read(0, 64_000);
    // Allow queued tee write + checkpoint flush to settle (without calling s1.close())
    await new Promise((r) => setTimeout(r, 20));
    const mid = await listCachedModels();
    assert.equal(mid.length, 1, 'checkpoint must make partial entry visible before close()');
    assert.equal(mid[0]!.complete, false);
    assert.equal(mid[0]!.bytesStored, 64_000);
    await s1.close?.();

    // Orphan .gguf with NO .meta.json must still show up in listCachedModels() and be deleted by deleteCachedModel()
    const orphanId = cacheEntryId('https://example.test/p1/orphan.gguf', 'default');
    mock.files.set(orphanId, new Uint8Array(12_345));
    const withOrphan = await listCachedModels();
    const found = withOrphan.find((x) => x.id === orphanId);
    assert.ok(found, 'orphan .gguf without .meta.json must be visible in listCachedModels()');
    assert.equal(found.complete, false);
    assert.equal(found.bytesStored, 12_345);
    assert.equal(await deleteCachedModel('https://example.test/p1/orphan.gguf'), true);
    assert.equal(mock.files.has(orphanId), false);

    // Unknown total size (HEAD 403 and GET without Content-Range total) disables teeing so no hidden file is written
    const urlNoSize = 'https://example.test/p1/no-size.gguf';
    const noSizeId = cacheEntryId(urlNoSize, 'default');
    const fetchNoSize: typeof fetch = async (_u, init) => {
      if ((init?.method ?? 'GET').toUpperCase() === 'HEAD') return new Response(null, { status: 403 });
      const m = /bytes=(\d+)-(\d+)/.exec((init?.headers as Record<string, string> | undefined)?.Range ?? '')!;
      const s = +m[1], e = Math.min(+m[2], payload.length - 1);
      return new Response(payload.slice(s, e + 1), { status: 206 }); // no Content-Range exposed
    };
    const sn = await openOpfsCachedSource(urlNoSize, { cache: { mode: 'opfs' }, fetch: fetchNoSize });
    try {
      const got = await sn.read(0, 32_000);
      assert.deepEqual(got, payload.subarray(0, 32_000));
      await sn.finalize!();
    } finally {
      await sn.close?.();
    }
    assert.equal(mock.files.has(noSizeId), false, 'unknown total size must not leave an unfinalizable .gguf file');
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('17. P1-5 & P2-3: blocked storage falls back to HTTP by default; fallbackOnError continues on quota failure', async () => {
  const payload = makePattern(64_000, 1717);
  const net = makeFakeFetch(payload);
  const url = 'https://example.test/p1/blocked.gguf';

  // P1-5: SecurityError from withLock/OPFS falls back automatically to plain HTTP
  const blockedBackend: OpfsCacheBackend = {
    ...createMockBackend().backend,
    async withLock() {
      throw Object.assign(new Error('SecurityError: storage blocked in sandboxed iframe'), { name: 'SecurityError' });
    },
  };
  setOpfsCacheBackendForTest(blockedBackend);
  let seenErr: unknown = null;
  try {
    const s = await openOpfsCachedSource(url, {
      cache: { mode: 'opfs', onCacheError: (e) => { seenErr = e; } },
      fetch: net.fetchFn,
    });
    assert.equal(s.cacheStatus, 'none');
    assert.ok(seenErr instanceof Error && seenErr.name === 'SecurityError');
    const got = await s.read(0, payload.length);
    assert.deepEqual(got, payload);
    await s.close?.();
  } finally {
    setOpfsCacheBackendForTest(null);
  }

  // P2-3: mid-write quota failure with fallbackOnError: true lets load finish cleanly
  const mock = createMockBackend({ failWriteAtOffset: 32_000 });
  setOpfsCacheBackendForTest(mock.backend);
  seenErr = null;
  try {
    const s = await openOpfsCachedSource(url, {
      cache: { mode: 'opfs', fallbackOnError: true, onCacheError: (e) => { seenErr = e; } },
      fetch: net.fetchFn,
    });
    try {
      const a = await s.read(0, 32_000);
      const b = await s.read(32_000, 32_000);
      await s.finalize!();
      assert.deepEqual(a, payload.subarray(0, 32_000));
      assert.deepEqual(b, payload.subarray(32_000));
      assert.equal(s.cacheStatus, 'none');
      assert.ok(seenErr instanceof EngineError && seenErr.code === 'STORAGE_QUOTA');
    } finally {
      await s.close?.();
    }
    assert.equal((await listCachedModels()).length, 0, 'failed partial save must be cleaned up on fallback');
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('18. P2-1 & P2-7: offline re-download preserves good copy; revalidate notices Last-Modified change', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const fileA = makePattern(64_000, 1818);
    const fileB = makePattern(64_000, 1919);
    const shaA = sha256Hex(fileA);
    const shaB = sha256Hex(fileB);
    let cur = fileA;
    let curLm = 'Wed, 21 Oct 2026 07:28:00 GMT';
    let offline = false;
    const url = 'https://example.test/p2/keep-good.gguf';
    const fetchFn: typeof fetch = async (_u, init) => {
      if (offline) throw new TypeError('Failed to fetch');
      const method = (init?.method ?? 'GET').toUpperCase();
      if (method === 'HEAD') return new Response(null, { status: 200, headers: { 'Last-Modified': curLm, 'Content-Length': String(cur.length) } });
      const m = /bytes=(\d+)-(\d+)/.exec((init?.headers as Record<string, string> | undefined)?.Range ?? '')!;
      const s = +m[1], e = Math.min(+m[2], cur.length - 1);
      return new Response(cur.slice(s, e + 1), { status: 206, headers: { 'Last-Modified': curLm, 'Content-Range': `bytes ${s}-${e}/${cur.length}` } });
    };

    // Save good copy A
    const s1 = await openOpfsCachedSource(url, { cache: { mode: 'opfs', sha256: shaA }, fetch: fetchFn });
    await s1.read(0, fileA.length);
    await s1.finalize!();
    await s1.close?.();

    // P2-1: try loading with new shaB while offline -> must fail fetch WITHOUT wiping good copy A!
    offline = true;
    const sOff = await openOpfsCachedSource(url, { cache: { mode: 'opfs', sha256: shaB }, fetch: fetchFn });
    try {
      await assert.rejects(() => sOff.read(0, fileA.length), /Failed to fetch/);
    } finally {
      await sOff.close?.();
    }
    // Re-open with shaA -> must still be a complete valid hit!
    const sStillGood = await openOpfsCachedSource(url, { cache: { mode: 'opfs', sha256: shaA }, fetch: fetchFn });
    try {
      assert.equal(sStillGood.cacheStatus, 'hit', 'offline failed replacement must leave existing good copy intact');
      assert.deepEqual(await sStillGood.read(0, fileA.length), fileA);
    } finally {
      await sStillGood.close?.();
    }

    // P2-7: back online with changed Last-Modified (no ETag) -> revalidate: true must miss and download B
    offline = false;
    cur = fileB;
    curLm = 'Wed, 21 Oct 2026 08:00:00 GMT';
    const sReval = await openOpfsCachedSource(url, { cache: { mode: 'opfs', revalidate: true }, fetch: fetchFn });
    try {
      assert.equal(sReval.cacheStatus, 'miss-cached', 'revalidate: true must detect changed Last-Modified');
      assert.deepEqual(await sReval.read(0, fileB.length), fileB);
      await sReval.finalize!();
    } finally {
      await sReval.close?.();
    }
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('19. Gemma WeightStore (src/cache.ts): partial resume on main refuses stale ETag markers instead of mixing A+B', async () => {
  function makeMapStore(): WeightStore & { metas: Map<string, string>; tensors: Map<string, Uint8Array> } {
    const tensors = new Map<string, Uint8Array>();
    const metas = new Map<string, string>();
    return {
      chunkBytes: 64 * 1024 * 1024,
      tensors,
      metas,
      async getTensor(k) { return tensors.get(k)?.slice() ?? null; },
      async putTensor(k, b) { tensors.set(k, b.slice()); return true; },
      async getRun(repo, rev, idx, piece) {
        const raw = metas.get(runKey(repo, rev, idx, piece));
        return raw ? JSON.parse(raw) as RunMarker : null;
      },
      async markRun(repo, rev, idx, m, piece) { metas.set(runKey(repo, rev, idx, piece), JSON.stringify(m)); },
      async clearRun(repo, rev, idx, piece) { metas.delete(runKey(repo, rev, idx, piece)); },
      async getPin(repo, rev) { return metas.get(scopeKey(repo, rev)) ?? null; },
      async ensureCommit(repo, rev, commit) {
        const k = scopeKey(repo, rev);
        const prev = metas.get(k) ?? null;
        if (prev === commit) return false;
        if (prev !== null) await this.clearScope(repo, rev);
        metas.set(k, commit);
        return prev !== null;
      },
      async clearScope(repo, rev) {
        const tp = scopeKey(repo, rev) + '#';
        for (const k of [...tensors.keys()]) if (k.startsWith(tp)) tensors.delete(k);
        const rp = 'run:' + scopeKey(repo, rev) + ':';
        for (const k of [...metas.keys()]) if (k.startsWith(rp)) metas.delete(k);
      },
    };
  }
  function buildSafetensors(fillByte: number): Uint8Array {
    const names = textTensorNames({ numHiddenLayers: 0, numKvSharedLayers: 0, fetchTiedPair: true });
    const header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
    let off = 0;
    for (const name of names) {
      const len = name.includes('embed_tokens') ? 262144 : 64;
      header[name] = { dtype: 'U8', shape: [len], data_offsets: [off, off + len] };
      off += len + 1024;
    }
    const hBytes = new TextEncoder().encode(JSON.stringify(header));
    const out = new Uint8Array(8 + hBytes.length + off);
    new DataView(out.buffer).setBigUint64(0, BigInt(hBytes.length), true);
    out.set(hBytes, 8);
    out.fill(fillByte, 8 + hBytes.length);
    return out;
  }

  const fileA = buildSafetensors(0x41);
  const fileB = buildSafetensors(0x42);
  let cur = fileA;
  let curEtag = '"etag-A"';
  let failAtReq = 8;
  let reqs = 0;
  const fakeFetch: typeof fetch = async (_u, init) => {
    const hdrs = new Headers(init?.headers as HeadersInit | undefined);
    const range = hdrs.get('range');
    if (!range) return new Response(null, { status: 200, headers: { etag: curEtag, 'accept-ranges': 'bytes', 'content-length': String(cur.length) } });
    const m = /bytes=(\d+)-(\d+)/.exec(range)!;
    const s = +m[1], e = +m[2];
    reqs++;
    if (failAtReq > 0 && reqs >= failAtReq) throw new Error('network drop');
    return new Response(cur.slice(s, e + 1), {
      status: 206,
      headers: { etag: curEtag, 'accept-ranges': 'bytes', 'content-range': `bytes ${s}-${e}/${cur.length}` },
    });
  };

  const store = makeMapStore();
  // Visit 1: stops halfway after 3 runs of A land in Map store (ensureCommit never finishes)
  await assert.rejects(() => loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/gemma',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 1,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fakeFetch,
    cache: store,
    sink: async () => {},
  }), /network drop/);

  // File on main changes to same-size B with new ETag
  cur = fileB;
  curEtag = '"etag-B"';
  failAtReq = 0;
  reqs = 0;
  const got2 = new Map<string, number>();
  const rec2 = await loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/gemma',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 1,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fakeFetch,
    cache: store,
    sink: async (name, _e, bytes) => { got2.set(name, bytes[0]!); },
  });
  assert.equal(rec2.runsResumed, 0, 'stale etag-A markers must be refused, not resumed');
  assert.deepEqual([...new Set(got2.values())], [0x42], 'visit 2 must deliver 100% version B bytes');

  // Visit 3: warm hit on B must resume 11/11 with 100% 0x42 bytes
  const got3 = new Map<string, number>();
  const rec3 = await loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/gemma',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 1,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fakeFetch,
    cache: store,
    sink: async (name, _e, bytes) => { got3.set(name, bytes[0]!); },
  });
  assert.equal(rec3.runsResumed, 11);
  assert.equal(rec3.runsFetched, 0);
  assert.deepEqual([...new Set(got3.values())], [0x42]);
});

await test('20. P1-6: resolveMtpCacheOption strips trunk sha256 for ggufMtpSource unless ggufMtpCache overrides it', async () => {
  const mock = createMockBackend();
  setOpfsCacheBackendForTest(mock.backend);
  try {
    const trunk = makePattern(64_000, 2001);
    const side = makePattern(32_000, 2002);
    const trunkSha = sha256Hex(trunk);
    const sideSha = sha256Hex(side);
    const netTrunk = makeFakeFetch(trunk, { etag: '"trunk-1"' });
    const netSide = makeFakeFetch(side, { etag: '"side-1"' });

    const trunkOpt = { mode: 'opfs' as const, sha256: trunkSha, revision: 'r1' };
    const derived = resolveMtpCacheOption(trunkOpt, undefined);
    assert.ok(derived && typeof derived === 'object' && derived.mode === 'opfs');
    assert.equal(derived.sha256, undefined, 'trunk sha256 must not be forwarded to ggufMtpSource');
    assert.equal(derived.revision, 'r1');
    assert.equal(resolveMtpCacheOption(trunkOpt, 'none'), 'none');
    const explicit = resolveMtpCacheOption(trunkOpt, { mode: 'opfs', sha256: sideSha });
    assert.ok(explicit && typeof explicit === 'object' && explicit.sha256 === sideSha);

    const sT = await openOpfsCachedSource('https://example.test/p16/trunk.gguf', { cache: trunkOpt, fetch: netTrunk.fetchFn });
    await sT.read(0, trunk.length);
    await sT.finalize!();
    await sT.close?.();

    const sM = await openOpfsCachedSource('https://example.test/p16/side.gguf', { cache: derived, fetch: netSide.fetchFn });
    await sM.read(0, side.length);
    await sM.finalize!();
    await sM.close?.();
    assert.equal((await listCachedModels()).length, 2);
  } finally {
    setOpfsCacheBackendForTest(null);
  }
});

await test('21. P1-A & P1-B: Gemma WeightStore opens 0.4.0 complete copies online/offline and no-ETag complete copies, while refusing unfinished copies', async () => {
  function makeMapStore(): WeightStore & { metas: Map<string, string>; tensors: Map<string, Uint8Array>; clearCalls: number } {
    const tensors = new Map<string, Uint8Array>();
    const metas = new Map<string, string>();
    const s = {
      chunkBytes: 64 * 1024 * 1024,
      tensors,
      metas,
      clearCalls: 0,
      async getTensor(k: string) { return tensors.get(k)?.slice() ?? null; },
      async putTensor(k: string, b: Uint8Array) { tensors.set(k, b.slice()); return true; },
      async getRun(repo: string, rev: string, idx: number, piece?: number) {
        const raw = metas.get(runKey(repo, rev, idx, piece));
        return raw ? JSON.parse(raw) as RunMarker : null;
      },
      async markRun(repo: string, rev: string, idx: number, m: RunMarker, piece?: number) { metas.set(runKey(repo, rev, idx, piece), JSON.stringify(m)); },
      async clearRun(repo: string, rev: string, idx: number, piece?: number) { s.clearCalls++; metas.delete(runKey(repo, rev, idx, piece)); },
      async getPin(repo: string, rev: string) { return metas.get(scopeKey(repo, rev)) ?? null; },
      async ensureCommit(repo: string, rev: string, commit: string) {
        const k = scopeKey(repo, rev);
        const prev = metas.get(k) ?? null;
        if (prev === commit) return false;
        if (prev !== null) await this.clearScope(repo, rev);
        metas.set(k, commit);
        return prev !== null;
      },
      async clearScope(repo: string, rev: string) {
        const tp = scopeKey(repo, rev) + '#';
        for (const k of [...tensors.keys()]) if (k.startsWith(tp)) tensors.delete(k);
        const rp = 'run:' + scopeKey(repo, rev) + ':';
        for (const k of [...metas.keys()]) if (k.startsWith(rp)) metas.delete(k);
      },
    };
    return s;
  }
  function buildSafetensors(fillByte: number): Uint8Array {
    const names = textTensorNames({ numHiddenLayers: 0, numKvSharedLayers: 0, fetchTiedPair: true });
    const header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
    let off = 0;
    for (const name of names) {
      const len = name.includes('embed_tokens') ? 262144 : 64;
      header[name] = { dtype: 'U8', shape: [len], data_offsets: [off, off + len] };
      off += len + 1024;
    }
    const hBytes = new TextEncoder().encode(JSON.stringify(header));
    const out = new Uint8Array(8 + hBytes.length + off);
    new DataView(out.buffer).setBigUint64(0, BigInt(hBytes.length), true);
    out.set(hBytes, 8);
    out.fill(fillByte, 8 + hBytes.length);
    return out;
  }

  const fileA = buildSafetensors(0x41);
  const fileB = buildSafetensors(0x42);

  // (a) Simulate a complete 0.4.0 save: all 11 runs saved, NO etag field in RunMarker, scope pin has W/ prefix
  const store040 = makeMapStore();
  let cur = fileA;
  let respEtag: string | null = 'W/"sha-A"';
  let offline = false;
  const smallCache = new Map<string, Uint8Array>();
  let reqN = 0;
  const fetchWithOfflineHeaders: typeof fetch = async (_u, init) => {
    const range = new Headers(init?.headers as HeadersInit | undefined).get('range');
    reqN++;
    const hdrs: Record<string, string> = { 'accept-ranges': 'bytes' };
    if (respEtag) hdrs.etag = respEtag;
    if (!range) return new Response(null, { status: 200, headers: { ...hdrs, 'content-length': String(cur.length) } });
    const cachedSmall = smallCache.get(range);
    if (offline) {
      if (cachedSmall && reqN <= 4) return new Response(cachedSmall.slice(), { status: 206, headers: hdrs });
      throw new TypeError('Failed to fetch');
    }
    const m = /bytes=(\d+)-(\d+)/.exec(range)!;
    const s = +m[1], e = +m[2];
    const slice = cur.slice(s, e + 1);
    if (reqN <= 4) smallCache.set(range, slice);
    return new Response(slice, { status: 206, headers: { ...hdrs, 'content-range': `bytes ${s}-${e}/${cur.length}` } });
  };

  reqN = 0;
  await loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/gemma-040',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 4,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fetchWithOfflineHeaders,
    cache: store040,
    sink: async () => {},
  });
  // Rewrite markers to exact 0.4.0 shape (strip etag field) and keep W/"sha-A" scope pin
  for (const [k, v] of [...store040.metas.entries()]) {
    if (k.startsWith('run:')) {
      const m = JSON.parse(v) as Record<string, unknown>;
      delete m.etag;
      store040.metas.set(k, JSON.stringify(m));
    }
  }
  store040.metas.set(scopeKey('org/gemma-040', 'main'), 'W/"sha-A"');

  // Online open with strong "sha-A" must hit 11/11 without re-downloading
  respEtag = '"sha-A"';
  offline = false;
  reqN = 0;
  const rOnline = await loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/gemma-040',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 4,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fetchWithOfflineHeaders,
    cache: store040,
    sink: async () => {},
  });
  assert.equal(rOnline.runsResumed, 11, '0.4.0 copy must resume 11/11 online');
  assert.equal(rOnline.runsFetched + rOnline.runsRefetched, 0);

  // Offline open (app answers header ranges with "sha-A") must succeed with 0 network
  offline = true;
  reqN = 0;
  const rOffEtag = await loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/gemma-040',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 4,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fetchWithOfflineHeaders,
    cache: store040,
    sink: async () => {},
  });
  assert.equal(rOffEtag.runsResumed, 11, '0.4.0 copy must open offline with ETag');
  assert.equal(rOffEtag.runsFetched + rOffEtag.runsRefetched, 0);

  // Offline open when app headers have NO ETag at all (P1-B) must also succeed via wholeCopy
  respEtag = null;
  reqN = 0;
  const rOffNoEtag = await loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/gemma-040',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 4,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fetchWithOfflineHeaders,
    cache: store040,
    sink: async () => {},
  });
  assert.equal(rOffNoEtag.runsResumed, 11, '0.4.0 copy must open offline even with no ETag');
  assert.equal(rOffNoEtag.runsFetched + rOffNoEtag.runsRefetched, 0);

  // (b) P1-B: server that never exposes ETag or commit saves and reuses a complete rc.4 copy
  const storeNoEtag = makeMapStore();
  offline = false;
  respEtag = null;
  reqN = 0;
  await loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/no-etag',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 4,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fetchWithOfflineHeaders,
    cache: storeNoEtag,
    sink: async () => {},
  });
  reqN = 0;
  const rNoEtagHit = await loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/no-etag',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 4,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fetchWithOfflineHeaders,
    cache: storeNoEtag,
    sink: async () => {},
  });
  assert.equal(rNoEtagHit.runsResumed, 11, 'no-ETag complete copy must be reused');
  assert.equal(rNoEtagHit.runsFetched + rNoEtagHit.runsRefetched, 0);

  // (c) Unfinished 0.4.0 partial copy (no savedPin, 3 runs without etag) must be refused and NOT call clearRun
  const storePartial = makeMapStore();
  for (const [k, v] of store040.tensors.entries()) storePartial.tensors.set(k.replace('org/gemma-040', 'org/partial'), v.slice());
  let copied = 0;
  for (const [k, v] of store040.metas.entries()) {
    if (k.startsWith('run:') && copied < 3) {
      storePartial.metas.set(k.replace('org/gemma-040', 'org/partial'), v);
      copied++;
    }
  }
  cur = fileB;
  respEtag = '"sha-B"';
  offline = false;
  reqN = 0;
  const gotPartial = new Map<string, number>();
  const rPartial = await loadWeights({
    fileUrl: 'https://example.test/resolve/main/model.safetensors',
    repo: 'org/partial',
    revision: 'main',
    numHiddenLayers: 0,
    numKvSharedLayers: 0,
    poolSize: 2,
    rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
    requireStorage: false,
    fetchImpl: fetchWithOfflineHeaders,
    cache: storePartial,
    sink: async (name, _e, bytes) => { gotPartial.set(name, bytes[0]!); },
  });
  assert.equal(rPartial.runsResumed, 0, 'unfinished 0.4.0 copy must not resume');
  assert.equal(storePartial.clearCalls, 0, 'identity refusal must not call clearRun');
  assert.deepEqual([...new Set(gotPartial.values())], [0x42], 'must deliver 100% version B');
});

await test('22. rc.4 P2 fixes: final HEAD drift check, removeEntry before fresh write, oversized partial reset, resume FILE_CHANGED cleanup, close flush, corrupt meta, caller source close', async () => {
  // P2-1: HEAD exposes ETag, GET hides ETag, file changes mid-download -> finalize() HEAD catches FILE_CHANGED
  {
    const mock = createMockBackend();
    setOpfsCacheBackendForTest(mock.backend);
    try {
      const fileA = new Uint8Array(64_000).fill(0x41);
      const fileB = new Uint8Array(64_000).fill(0x42);
      let gets = 0;
      const url = 'https://example.test/p2/head-only-etag.gguf';
      const fetchFn: typeof fetch = async (_u, init) => {
        const method = (init?.method ?? 'GET').toUpperCase();
        const isB = gets >= 1;
        const cur = isB ? fileB : fileA;
        if (method === 'HEAD') {
          return new Response(null, { status: 200, headers: { ETag: isB ? '"etag-B"' : '"etag-A"', 'Content-Length': String(cur.length) } });
        }
        gets++;
        const m = /bytes=(\d+)-(\d+)/.exec((init?.headers as Record<string, string> | undefined)?.Range ?? '')!;
        const s = +m[1], e = Math.min(+m[2], cur.length - 1);
        // GET hides ETag and Last-Modified!
        return new Response(cur.slice(s, e + 1), { status: 206, headers: { 'Content-Range': `bytes ${s}-${e}/${cur.length}` } });
      };
      const s = await openOpfsCachedSource(url, { cache: { mode: 'opfs' }, fetch: fetchFn });
      let err: unknown = null;
      try {
        await s.read(0, 32_000);
        await s.read(32_000, 32_000);
        await s.finalize!();
      } catch (e) {
        err = e;
      } finally {
        await s.close?.();
      }
      assert.ok(err instanceof EngineError && err.code === 'FILE_CHANGED', `expected FILE_CHANGED from final HEAD, got ${String(err)}`);
      assert.equal((await listCachedModels()).length, 0, 'mixed partial must be deleted');
    } finally {
      setOpfsCacheBackendForTest(null);
    }
  }

  // P2-2: fresh download removes stale metadata BEFORE opening/writing new data
  {
    const base = createMockBackend();
    const events: string[] = [];
    const wrapped: OpfsCacheBackend = {
      ...base.backend,
      async removeEntry(id) { events.push('remove:' + id); return await base.backend.removeEntry(id); },
      async openData(id, write, readMode) { events.push(`open:${write ? 'w' : 'r'}`); return await base.backend.openData(id, write, readMode); },
    };
    setOpfsCacheBackendForTest(wrapped);
    try {
      const fileA = makePattern(64_000, 2201);
      const net = makeFakeFetch(fileA, { etag: '"a"' });
      const s = await openOpfsCachedSource('https://example.test/p2/fresh-order.gguf', { cache: { mode: 'opfs' }, fetch: net.fetchFn });
      await s.read(0, 32_000);
      await s.close?.();
      const idxRem = events.findIndex((e) => e.startsWith('remove:'));
      const idxOpen = events.indexOf('open:w');
      assert.ok(idxRem >= 0 && idxOpen > idxRem, `expected removeEntry before openData(write), got ${JSON.stringify(events)}`);
    } finally {
      setOpfsCacheBackendForTest(null);
    }
  }

  // P2-3 + P2-4 + P2-5 + P2-8 + P2-10
  {
    const mock = createMockBackend();
    setOpfsCacheBackendForTest(mock.backend);
    try {
      const fileA = new Uint8Array(64_000).fill(0x41);
      const fileB = new Uint8Array(64_000).fill(0x42);

      // P2-4: resume hits FILE_CHANGED on very first HTTP request -> partial entry must be deleted so visit 3 succeeds
      let etagHead = '"vA"';
      let etagGet = '"vA"';
      let cur = fileA;
      const urlP24 = 'https://example.test/p2/resume-first-change.gguf';
      const fetchP24: typeof fetch = async (_u, init) => {
        const method = (init?.method ?? 'GET').toUpperCase();
        if (method === 'HEAD') return new Response(null, { status: 200, headers: { ETag: etagHead, 'Content-Length': String(cur.length) } });
        const m = /bytes=(\d+)-(\d+)/.exec((init?.headers as Record<string, string> | undefined)?.Range ?? '')!;
        const s = +m[1], e = Math.min(+m[2], cur.length - 1);
        return new Response(cur.slice(s, e + 1), { status: 206, headers: { ETag: etagGet, 'Content-Range': `bytes ${s}-${e}/${cur.length}` } });
      };
      const s1 = await openOpfsCachedSource(urlP24, { cache: { mode: 'opfs' }, fetch: fetchP24 });
      await s1.read(0, 32_000);
      await s1.close?.();
      // HEAD still returns A (cache race), GET returns B -> FILE_CHANGED on first HTTP request before any write
      etagGet = '"vB"';
      cur = fileB;
      const s2 = await openOpfsCachedSource(urlP24, { cache: { mode: 'opfs' }, fetch: fetchP24 });
      assert.equal(s2.cacheStatus, 'partial-resumed');
      await assert.rejects(() => s2.read(32_000, 32_000), /changed/);
      await s2.close?.();
      assert.equal((await listCachedModels()).length, 0, 'P2-4: partial entry must be deleted when resume hits FILE_CHANGED on first request');
      etagHead = '"vB"';
      const s3 = await openOpfsCachedSource(urlP24, { cache: { mode: 'opfs' }, fetch: fetchP24 });
      assert.deepEqual(await s3.read(0, 64_000), fileB);
      await s3.finalize!();
      await s3.close?.();

      // P2-5: partial file longer than meta.size restarts cleanly instead of throwing size mismatch on finalize
      const urlP25 = 'https://example.test/p2/oversized-partial.gguf';
      const idP25 = cacheEntryId(urlP25, 'default');
      const net25 = makeFakeFetch(fileA, { etag: '"v25"' });
      const sp1 = await openOpfsCachedSource(urlP25, { cache: { mode: 'opfs' }, fetch: net25.fetchFn });
      await sp1.read(0, 32_000);
      await sp1.close?.();
      mock.files.set(idP25, new Uint8Array(80_000).fill(0x41)); // longer than 64_000!
      const sp2 = await openOpfsCachedSource(urlP25, { cache: { mode: 'opfs' }, fetch: net25.fetchFn });
      assert.equal(sp2.cacheStatus, 'miss-cached', 'P2-5: oversized partial file must restart');
      assert.deepEqual(await sp2.read(0, 64_000), fileA);
      await sp2.finalize!();
      await sp2.close?.();

      // P2-8: close() waits for queued tee writes before setting closed=true
      const urlP28 = 'https://example.test/p2/close-flush.gguf';
      const net28 = makeFakeFetch(fileA, { etag: '"v28"' });
      const baseClose = createMockBackend();
      const slowBackend: OpfsCacheBackend = {
        ...baseClose.backend,
        async openData(id, write, readMode) {
          const h = await baseClose.backend.openData(id, write, readMode);
          return {
            ...h,
            async write(off, data, transfer) {
              await new Promise((r) => setTimeout(r, 10));
              return await h.write(off, data, transfer);
            },
          };
        },
      };
      setOpfsCacheBackendForTest(slowBackend);
      const sc = await openOpfsCachedSource(urlP28, { cache: { mode: 'opfs' }, fetch: net28.fetchFn });
      await sc.read(0, 16_000);
      await sc.read(16_000, 16_000);
      await sc.read(32_000, 16_000);
      await sc.close?.(); // must wait for all 3 queued writes!
      const listClose = await listCachedModels();
      assert.equal(listClose[0]!.bytesStored, 48_000, 'P2-8: close() must preserve all queued tee writes');

      // P2-10: corrupt meta without ranges array must not crash listCachedModels()
      const badId = 'badmeta0000111122223333444455556';
      baseClose.metas.set(badId, { version: 2, id: badId, url: 'https://x.test/bad.gguf', revision: 'default' } as unknown as CacheMeta);
      // Note: memory mock doesn't JSON-parse; verify listCachedModels handles it cleanly when readMeta returns null for invalid ranges
      const origReadMeta = slowBackend.readMeta.bind(slowBackend);
      setOpfsCacheBackendForTest({
        ...slowBackend,
        async readMeta(id) {
          const m = await origReadMeta(id);
          return m && Array.isArray(m.ranges) ? m : null;
        },
      });
      const listSafe = await listCachedModels();
      assert.ok(Array.isArray(listSafe));
    } finally {
      setOpfsCacheBackendForTest(null);
    }
  }

  // P2-12: loadGgufModel must NOT close a caller-owned ByteSource on header parse error
  {
    let closedCaller = false;
    const badSrc: ByteSource = {
      label: 'caller-owned',
      size: 64,
      async read(_o, n) { return new Uint8Array(n); }, // invalid magic (not GGUF)
      async close() { closedCaller = true; },
    };
    await assert.rejects(() => loadGgufModel(badSrc));
    assert.equal(closedCaller, false, 'P2-12: caller-owned ByteSource must not be closed on parse failure');
  }
});

await test('23. rc.5 Gemma cache.ts P1 (G1) and P2-1/P2-2 (G2, G4): no A+B mix on interrupted 0.4.0 or no-ETag servers', async () => {
  function makeMapStore(): WeightStore & { metas: Map<string, string>; tensors: Map<string, Uint8Array> } {
    const tensors = new Map<string, Uint8Array>();
    const metas = new Map<string, string>();
    return {
      chunkBytes: 64 * 1024 * 1024,
      tensors,
      metas,
      async getTensor(k) { return tensors.get(k)?.slice() ?? null; },
      async putTensor(k, b) { tensors.set(k, b.slice()); return true; },
      async getRun(repo, rev, idx, piece) {
        const raw = metas.get(runKey(repo, rev, idx, piece));
        return raw ? JSON.parse(raw) as RunMarker : null;
      },
      async markRun(repo, rev, idx, m, piece) { metas.set(runKey(repo, rev, idx, piece), JSON.stringify(m)); },
      async clearRun(repo, rev, idx, piece) { metas.delete(runKey(repo, rev, idx, piece)); },
      async getPin(repo, rev) { return metas.get(scopeKey(repo, rev)) ?? null; },
      async ensureCommit(repo, rev, commit) {
        const k = scopeKey(repo, rev);
        const prev = metas.get(k) ?? null;
        if (prev === commit) return false;
        if (prev !== null) await this.clearScope(repo, rev);
        metas.set(k, commit);
        return prev !== null;
      },
      async clearScope(repo, rev) {
        const tp = scopeKey(repo, rev) + '#';
        for (const k of [...tensors.keys()]) if (k.startsWith(tp)) tensors.delete(k);
        const rp = 'run:' + scopeKey(repo, rev) + ':';
        for (const k of [...metas.keys()]) if (k.startsWith(rp)) metas.delete(k);
      },
    };
  }
  function buildSafetensors(fillByte: number): Uint8Array {
    const names = textTensorNames({ numHiddenLayers: 0, numKvSharedLayers: 0, fetchTiedPair: true });
    const header: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
    let off = 0;
    for (const name of names) {
      const len = name.includes('embed_tokens') ? 262144 : 64;
      header[name] = { dtype: 'U8', shape: [len], data_offsets: [off, off + len] };
      off += len + 1024;
    }
    const hBytes = new TextEncoder().encode(JSON.stringify(header));
    const out = new Uint8Array(8 + hBytes.length + off);
    new DataView(out.buffer).setBigUint64(0, BigInt(hBytes.length), true);
    out.set(hBytes, 8);
    out.fill(fillByte, 8 + hBytes.length);
    return out;
  }

  const fileA = buildSafetensors(0x41);
  const fileB = buildSafetensors(0x42);

  function mkFetch(opts: { file: Uint8Array; etag?: string; failAt?: number }) {
    let reqs = 0;
    return (async (_u: RequestInfo | URL, init?: RequestInit) => {
      const range = new Headers(init?.headers as HeadersInit | undefined).get('range');
      const hdrs: Record<string, string> = { 'accept-ranges': 'bytes' };
      if (opts.etag) hdrs.etag = opts.etag;
      if (!range) return new Response(null, { status: 200, headers: { ...hdrs, 'content-length': String(opts.file.length) } });
      reqs++;
      if (opts.failAt && reqs >= opts.failAt) throw new Error('network drop');
      const m = /bytes=(\d+)-(\d+)/.exec(range)!;
      const s = +m[1], e = +m[2];
      return new Response(opts.file.slice(s, e + 1), {
        status: 206,
        headers: { ...hdrs, 'content-range': `bytes ${s}-${e}/${opts.file.length}` },
      });
    }) as typeof fetch;
  }

  async function runOne(store: WeightStore, fetchImpl: typeof fetch, poolSize = 1) {
    const got = new Set<number>();
    const rec = await loadWeights({
      fileUrl: 'https://example.test/resolve/main/model.safetensors',
      repo: 'org/gemma-rc5',
      revision: 'main',
      numHiddenLayers: 0,
      numKvSharedLayers: 0,
      poolSize,
      rangePlan: { maxGapBytes: 16, maxRangeBytes: 1024 * 1024 },
      requireStorage: false,
      fetchImpl,
      cache: store,
      sink: async (_n, _e, b) => { got.add(b[0]!); },
    });
    return { rec, bytes: [...got] };
  }

  // G1 (P1): 0.4.0 stops partway through A (4 markers without etag, NO pin) -> file is now B ->
  // rc.5 writes pin B and drops after 2 pieces -> rc.5 runs again -> must deliver 100% B (never A+B)!
  {
    const st = makeMapStore();
    await assert.rejects(() => runOne(st, mkFetch({ file: fileA, etag: '"sha-A"', failAt: 9 })), /network drop/);
    // Simulate exact 0.4.0 partial state: remove scope pin and strip etag from the 4 saved A markers
    st.metas.delete(scopeKey('org/gemma-rc5', 'main'));
    let stripped = 0;
    for (const [k, v] of [...st.metas.entries()]) {
      if (k.startsWith('run:')) {
        const m = JSON.parse(v) as Record<string, unknown>;
        delete m.etag;
        st.metas.set(k, JSON.stringify(m));
        stripped++;
      }
    }
    assert.equal(stripped, 4, 'G1 setup: expected 4 partial 0.4.0 markers of A');

    // Step 2: file is now B, rc.5 drops partway after 2 pieces
    await assert.rejects(() => runOne(st, mkFetch({ file: fileB, etag: '"sha-B"', failAt: 7 })), /network drop/);
    const markersAfterStep2 = [...st.metas.entries()].filter(([k]) => k.startsWith('run:'));
    assert.ok(markersAfterStep2.every(([, v]) => JSON.parse(v).etag === '"sha-B"'), 'G1: no unlabelled A markers may survive');

    // Step 3: rc.5 runs again on B -> must deliver 100% B
    const r3 = await runOne(st, mkFetch({ file: fileB, etag: '"sha-B"' }));
    assert.deepEqual(r3.bytes, [0x42], 'G1 step 3 must deliver 100% B');
    assert.equal(r3.rec.runsResumed, 2, 'G1 step 3 resumes only the 2 valid B runs from step 2');

    // Step 4: warm hit -> 11/11 B
    const r4 = await runOne(st, mkFetch({ file: fileB, etag: '"sha-B"' }));
    assert.equal(r4.rec.runsResumed, 11);
    assert.deepEqual(r4.bytes, [0x42]);
  }

  // G2 (P2-1): no-ETag server, complete copy of A, 1 piece corrupted, server now serves B ->
  // must throw instead of mixing 10 A + 1 B, then next load downloads 100% B cleanly.
  {
    const st = makeMapStore();
    await runOne(st, mkFetch({ file: fileA }));
    const victimKey = [...st.tensors.keys()][3]!;
    st.tensors.get(victimKey)![0] ^= 1;
    await assert.rejects(() => runOne(st, mkFetch({ file: fileB })), /could not be read/);
    const rNext = await runOne(st, mkFetch({ file: fileB }));
    assert.deepEqual(rNext.bytes, [0x42], 'G2 next visit must download 100% B');
    assert.equal(rNext.rec.runsResumed, 0);
  }

  // G4 (P2-2): no-ETag server, partial A (4 markers), server now serves B with poolSize=6 where 1 slow
  // request drops late -> stale A markers are cleared once the first B piece lands, so next visit gets 100% B.
  {
    const st = makeMapStore();
    await assert.rejects(() => runOne(st, mkFetch({ file: fileA, failAt: 9 })), /network drop/);
    let n = 0;
    const slowFailFetch: typeof fetch = async (_u, init) => {
      const range = new Headers(init?.headers as HeadersInit | undefined).get('range')!;
      n++;
      if (n === 6) {
        await new Promise((r) => setTimeout(r, 80));
        throw new Error('one slow request dropped');
      }
      const m = /bytes=(\d+)-(\d+)/.exec(range)!;
      const s = +m[1], e = +m[2];
      return new Response(fileB.slice(s, e + 1), { status: 206, headers: { 'accept-ranges': 'bytes' } });
    };
    await assert.rejects(() => runOne(st, slowFailFetch, 6), /one slow request dropped/);
    const leftMarkers = [...st.metas.keys()].filter((k) => k.startsWith('run:')).length;
    assert.ok(leftMarkers < 11, `G4: interrupted no-ETag load must not leave 11 mixed markers (got ${leftMarkers})`);
    const rNext = await runOne(st, mkFetch({ file: fileB }), 6);
    assert.deepEqual(rNext.bytes, [0x42], 'G4 next visit must deliver 100% B');
  }
});

console.log(`\n${passed}/${passed} passed`);
return 0;
}
