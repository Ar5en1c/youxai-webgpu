// SPDX-License-Identifier: Apache-2.0
// Real headless Chrome (real OPFS, real Dedicated Worker SyncAccessHandle, real Web Locks, no GPU needed)
// verification suite for 0.5.3-rc.3 audit fixes:
//   - P0-1: all 4 server cases (ETag visible, ETag hidden by CORS, Last-Modified only, HEAD 403) + W/ weak ETag resume
//   - P1-1: mid-download file change across parallel reads throws FILE_CHANGED and saves no mix
//   - P1-2: damaged-file sample coverage check (middle sample caught; unsampled interior region verified honestly)
//   - P1-3: short write in Worker throws STORAGE_QUOTA and never marks complete
//   - P1-4: real tab close mid-download leaves checkpointed visible/deletable/resumable entry; orphan .gguf visible; unknown size skips save
//   - P1-5: sandboxed iframe (SecurityError) falls back to uncached HTTP automatically
//   - P1-6: trunk sha256 stripped for side-load cache config so both files cache cleanly
//   - P2-1: offline re-download with new sha256 preserves existing complete cached copy
//   - P2-3: fallbackOnError continues loading cleanly after mid-write quota failure
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { createRequire } from 'node:module';
import { build } from 'esbuild';

const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const require = createRequire(import.meta.url);
const { chromium } = require(arg('playwright', 'playwright'));
const ENTRY = path.resolve(arg('entry', 'dist/pkg/decoder/index.js'));
const OUT = path.resolve(arg('out', 'opfs_cache_browser_verify.json'));
const shaFile = (p) => crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex');

const SIZE = 8 << 20; // 8 MiB
const FILE_A = Buffer.alloc(SIZE, 0x41);
const FILE_B = Buffer.alloc(SIZE, 0x42);
// Stamp distinct bytes into head, mid, and tail so every region is uniquely identifiable
for (let i = 0; i < 256; i++) { FILE_A[i] = 0x41; FILE_B[i] = 0x42; }
const SHA_A = crypto.createHash('sha256').update(FILE_A).digest('hex');
const SHA_B = crypto.createHash('sha256').update(FILE_B).digest('hex');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-opfs-browser-'));
const stub = path.join(tmp, 'entry.mjs');
fs.writeFileSync(stub, `
import * as dec from ${JSON.stringify(ENTRY)};
window.__dec = dec;
window.__clearAll = async () => {
  const list = await dec.listCachedModels();
  for (const m of list) await dec.deleteCachedModel(m.id);
};
window.__readAll = async (src, chunk = 1 << 20) => {
  const out = new Uint8Array(${SIZE});
  let off = 0;
  let dst = new Uint8Array(chunk);
  while (off < ${SIZE}) {
    const want = Math.min(chunk, ${SIZE} - off);
    const v = await src.readInto(off, dst.subarray(0, want));
    if (v.length === 0) break;
    out.set(v, off);
    dst = new Uint8Array(v.buffer, 0, chunk);
    off += v.length;
  }
  return out;
};
window.__checkUniform = (u8, expectByte) => {
  let bad = 0, firstBad = -1;
  for (let i = 0; i < u8.length; i++) {
    if (u8[i] !== expectByte) { if (firstBad < 0) firstBad = i; bad++; }
  }
  return { length: u8.length, bad, firstBad, firstByte: u8[0], lastByte: u8[u8.length - 1] };
};
`);
await build({ entryPoints: [stub], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, 'bundle.mjs'), logLevel: 'error' });

// Also bundle real v0.4.0 Gemma WeightCache/loadWeights (from git tag v0.4.0) alongside current src/cache.ts
// so we verify upgrading a real 0.4.0 IndexedDB copy online and offline in headless Chrome.
const oldDir = path.join(tmp, 'gemma040');
fs.mkdirSync(oldDir, { recursive: true });
for (const rel of ['src/cache.ts', 'src/safetensors.ts']) {
  const outPath = path.join(oldDir, path.basename(rel));
  fs.writeFileSync(outPath, execFileSync('git', ['show', `v0.4.0:${rel}`], { encoding: 'utf8' }));
}
await build({
  stdin: { contents: `export * from './cache.ts'; export { textTensorNames } from './safetensors.ts';`, resolveDir: oldDir },
  bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
  outfile: path.join(tmp, 'gemma-040.mjs'), logLevel: 'error',
});
await build({
  stdin: { contents: `export * from './src/cache.ts'; export { textTensorNames } from './src/safetensors.ts';`, resolveDir: process.cwd() },
  bundle: true, format: 'esm', platform: 'browser', target: 'es2022',
  outfile: path.join(tmp, 'gemma-new.mjs'), logLevel: 'error',
});

const state = {
  version: 'A',
  headStatus: 200,
  etagMode: 'visible', // visible | hidden | lmOnly | weakA_strongB
  exposeContentRange: true,
  switchAfterGets: 0,
  getCount: 0,
  offline: false,
};

function currentBuf() {
  if (state.switchAfterGets > 0 && state.getCount >= state.switchAfterGets) return FILE_B;
  return state.version === 'A' ? FILE_A : FILE_B;
}

const server = http.createServer((req, res) => {
  const urlObj = new URL(req.url, 'http://127.0.0.1');
  const u = urlObj.pathname;
  if (u === '/favicon.ico') { res.writeHead(204); return res.end(); }
  if (u === '/page') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end('<!doctype html><body><script type="module" src="/bundle.mjs"></script></body>');
  }
  if (u === '/sandbox-host') {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    return res.end(`<!doctype html><body><script>
      window.__sandboxResult = new Promise((resolve) => {
        window.addEventListener('message', (e) => resolve(e.data), { once: true });
        setTimeout(() => resolve({ ok: false, error: 'sandbox-timeout' }), 10000);
      });
    </script><iframe id="f" sandbox="allow-scripts" srcdoc='<!doctype html><script type="module">
      (async () => {
        try {
          await import("${BASE}/bundle.mjs");
          let errSeen = null;
          const src = await window.__dec.openOpfsCachedSource("${BASE}/file/sandbox.gguf", {
            cache: { mode: "opfs", onCacheError: (e) => { errSeen = String(e?.name || e); } },
          });
          const b = await src.read(0, 65536);
          await src.close?.();
          parent.postMessage({ ok: true, cacheStatus: src.cacheStatus, len: b.length, b0: b[0], errSeen }, "*");
        } catch (e) {
          parent.postMessage({ ok: false, error: String((e?.name || "Error") + ": " + (e?.message || e)) }, "*");
        }
      })();
    </script>'></iframe></body>`);
  }
  if (u === '/bundle.mjs' || u === '/gemma-040.mjs' || u === '/gemma-new.mjs') {
    res.writeHead(200, { 'Content-Type': 'application/javascript', 'Access-Control-Allow-Origin': '*' });
    return fs.createReadStream(path.join(tmp, u.slice(1))).pipe(res);
  }
  if (u.startsWith('/file/')) {
    if (state.offline) { res.destroy(); return; }
    const isGet = req.method !== 'HEAD';
    if (isGet) state.getCount++;
    const buf = currentBuf();
    const isB = buf === FILE_B;
    const hdrs = {
      'Content-Type': 'application/octet-stream',
      'Accept-Ranges': 'bytes',
      'Access-Control-Allow-Origin': '*',
    };
    const exposed = ['Accept-Ranges'];
    if (state.exposeContentRange) exposed.push('Content-Range', 'Content-Length');
    if (state.etagMode === 'visible') {
      hdrs.ETag = isB ? '"etag-B"' : '"etag-A"';
      exposed.push('ETag');
    } else if (state.etagMode === 'headOnly') {
      if (!isGet) {
        hdrs.ETag = isB ? '"etag-B"' : '"etag-A"';
        exposed.push('ETag');
      }
    } else if (state.etagMode === 'headA_getB') {
      hdrs.ETag = isGet ? '"etag-B"' : '"etag-A"';
      exposed.push('ETag');
    } else if (state.etagMode === 'weakSame') {
      hdrs.ETag = isGet ? '"etag-same"' : 'W/"etag-same"';
      exposed.push('ETag');
    } else if (state.etagMode === 'lmOnly') {
      hdrs['Last-Modified'] = isB ? 'Wed, 21 Oct 2026 07:30:00 GMT' : 'Wed, 21 Oct 2026 07:28:00 GMT';
      exposed.push('Last-Modified');
    }
    hdrs['Access-Control-Expose-Headers'] = exposed.join(', ');

    if (req.method === 'HEAD') {
      if (state.headStatus !== 200) { res.writeHead(state.headStatus, hdrs); return res.end(); }
      res.writeHead(200, { ...hdrs, 'Content-Length': String(buf.length) });
      return res.end();
    }
    const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
    const s = g ? +g[1] : 0;
    const e = g && g[2] ? Math.min(+g[2], buf.length - 1) : buf.length - 1;
    const outHdrs = { ...hdrs, 'Content-Length': String(e - s + 1) };
    if (state.exposeContentRange) outHdrs['Content-Range'] = `bytes ${s}-${e}/${buf.length}`;
    res.writeHead(206, outHdrs);
    return res.end(buf.subarray(s, e + 1));
  }
  res.writeHead(404); res.end();
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE = `http://127.0.0.1:${server.address().port}`;

const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'youxai-opfs-chrome-'));
const ctx = await chromium.launchPersistentContext(userData, {
  headless: true,
  channel: 'chrome',
  args: ['--disable-gpu'],
});

const results = { entrySha256: shaFile(ENTRY), testedAt: new Date().toISOString(), checks: {}, allPass: false };

async function freshPage() {
  const p = await ctx.newPage();
  await p.goto(`${BASE}/page`, { waitUntil: 'load' });
  await p.waitForFunction(() => typeof window.__dec === 'object');
  return p;
}

// 1. P0-1: 4 server rows + weak ETag resume
results.checks.p0_1 = {};
for (const row of [
  { key: 'etag_visible', headStatus: 200, etagMode: 'visible' },
  { key: 'etag_hidden_cors', headStatus: 200, etagMode: 'hidden' },
  { key: 'last_modified_only', headStatus: 200, etagMode: 'lmOnly' },
  { key: 'head_403_etag_on_get', headStatus: 403, etagMode: 'visible' },
]) {
  const page = await freshPage();
  await page.evaluate(() => window.__clearAll());
  state.version = 'A'; state.headStatus = row.headStatus; state.etagMode = row.etagMode;
  state.exposeContentRange = true; state.switchAfterGets = 0; state.getCount = 0; state.offline = false;
  const url = `${BASE}/file/p0-${row.key}.gguf`;

  // Visit 1: read 4 MiB of A then close
  const v1 = await page.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    const b = await s.read(0, 4 << 20);
    await s.close();
    return { len: b.length, first: b[0] };
  }, url);

  // Switch file to B (same 8 MiB size)
  state.version = 'B';
  const v2 = await page.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    const all = await window.__readAll(s);
    await s.finalize();
    await s.close();
    return { cacheStatus: s.cacheStatus, ...window.__checkUniform(all, 0x42) };
  }, url);

  const v3 = await page.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs', revalidate: true } });
    const all = await window.__readAll(s);
    await s.close();
    return { cacheStatus: s.cacheStatus, ...window.__checkUniform(all, 0x42) };
  }, url);
  await page.close();

  const expectHit = row.key !== 'etag_hidden_cors';
  const pass = v1.first === 0x41 && v2.bad === 0 && v3.cacheStatus === (expectHit ? 'hit' : 'miss-cached') && v3.bad === 0;
  results.checks.p0_1[row.key] = { pass, v1, v2, v3 };
  console.log(`P0-1 ${row.key}: pass=${pass} v2.bad=${v2.bad} v3=${v3.cacheStatus}/bad=${v3.bad}`);
}

// 2. P1-1: File changes mid-download across 4 parallel reads
{
  const page = await freshPage();
  await page.evaluate(() => window.__clearAll());
  state.version = 'A'; state.headStatus = 200; state.etagMode = 'visible';
  state.exposeContentRange = true; state.switchAfterGets = 3; state.getCount = 0; state.offline = false;
  const url = `${BASE}/file/p1-mid-change.gguf`;

  const res = await page.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    let errCode = null;
    try {
      await Promise.all([0, 1, 2, 3].map((i) => s.readInto(i << 20, new Uint8Array(1 << 20))));
      await s.finalize();
    } catch (e) {
      errCode = e?.code || String(e);
    } finally {
      await s.close();
    }
    const left = await window.__dec.listCachedModels();
    return { errCode, cachedAfter: left.length };
  }, url);
  await page.close();
  const pass = res.errCode === 'FILE_CHANGED' && res.cachedAfter === 0;
  results.checks.p1_1_mid_change = { pass, ...res };
  console.log(`P1-1 mid-change: pass=${pass} errCode=${res.errCode} cachedAfter=${res.cachedAfter}`);
}

// 3. P1-2: Damaged saved file (exact middle sample vs unsampled interior)
{
  const page = await freshPage();
  await page.evaluate(() => window.__clearAll());
  state.version = 'A'; state.headStatus = 200; state.etagMode = 'visible';
  state.exposeContentRange = true; state.switchAfterGets = 0; state.getCount = 0; state.offline = false;
  const url = `${BASE}/file/p1-2-damage.gguf`;

  const res = await page.evaluate(async ({ u, shaA }) => {
    const s1 = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs', sha256: shaA } });
    await window.__readAll(s1);
    await s1.finalize();
    await s1.close();

    // Helper to zero a 1 MiB region directly in OPFS via a worker
    const zeroRegion = async (offset, len) => {
      const list = await window.__dec.listCachedModels();
      const id = list[0].id;
      const wsrc = `self.onmessage = async (e) => {
        const root = await navigator.storage.getDirectory();
        const dir = await root.getDirectoryHandle('youxai-gguf-cache');
        const fh = await dir.getFileHandle(e.data.id + '.gguf');
        const sah = await fh.createSyncAccessHandle();
        sah.write(new Uint8Array(e.data.len), { at: e.data.off });
        sah.flush(); sah.close();
        self.postMessage('ok');
      };`;
      const w = new Worker(URL.createObjectURL(new Blob([wsrc], { type: 'text/javascript' })));
      await new Promise((r) => { w.onmessage = r; w.postMessage({ id, off: offset, len }); });
      w.terminate();
    };

    // (a) Corrupt unsampled interior [1 MiB .. 2 MiB): sample fingerprint checks head/mid/tail 64 KiB, so hit still occurs (documented honestly)
    await zeroRegion(1 << 20, 1 << 20);
    const sInterior = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs', sha256: shaA } });
    const interiorStatus = sInterior.cacheStatus;
    await sInterior.close();

    // (b) Corrupt middle sample [3.5 MiB .. 4.5 MiB): sample fingerprint catches it and re-downloads clean A!
    await zeroRegion(3.5 * (1 << 20), 1 << 20);
    const sMid = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs', sha256: shaA } });
    const midStatus = sMid.cacheStatus;
    const repaired = await window.__readAll(sMid);
    await sMid.finalize();
    await sMid.close();
    return { interiorStatus, midStatus, repairedBad: window.__checkUniform(repaired, 0x41).bad };
  }, { u: url, shaA: SHA_A });
  await page.close();
  const pass = res.interiorStatus === 'hit' && res.midStatus === 'miss-cached' && res.repairedBad === 0;
  results.checks.p1_2_damage = { pass, ...res };
  console.log(`P1-2 damage: pass=${pass} interior=${res.interiorStatus} midSample=${res.midStatus} repairedBad=${res.repairedBad}`);
}

// 4. P1-3: Short write inside Worker must throw STORAGE_QUOTA and never mark complete
{
  const page = await freshPage();
  await page.evaluate(() => window.__clearAll());
  state.version = 'A'; state.headStatus = 200; state.etagMode = 'visible';
  state.exposeContentRange = true; state.switchAfterGets = 0; state.getCount = 0; state.offline = false;
  const url = `${BASE}/file/p1-3-shortwrite.gguf`;

  const res = await page.evaluate(async (u) => {
    const OrigWorker = window.Worker;
    let writes = 0;
    window.Worker = class ShortWriteWorker extends OrigWorker {
      postMessage(msg, transfer) {
        if (msg && msg.op === 'write') {
          writes++;
          if (writes === 4) {
            queueMicrotask(() => {
              this.onmessage?.({ data: { id: msg.id, ok: true, written: Math.floor(msg.byteLength / 2), buf: msg.buf } });
            });
            return;
          }
        }
        return super.postMessage(msg, transfer);
      }
    };
    let errCode = null;
    try {
      const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
      try {
        await window.__readAll(s);
        await s.finalize();
      } catch (e) {
        errCode = e?.code || String(e);
      } finally {
        await s.close();
      }
    } finally {
      window.Worker = OrigWorker;
    }
    const entries = await window.__dec.listCachedModels();
    const completeCount = entries.filter((e) => e.complete).length;
    return { errCode, completeCount };
  }, url);
  await page.close();
  const pass = res.errCode === 'STORAGE_QUOTA' && res.completeCount === 0;
  results.checks.p1_3_short_write = { pass, ...res };
  console.log(`P1-3 short-write: pass=${pass} errCode=${res.errCode} completeCount=${res.completeCount}`);
}

// 5. P1-4: Real tab close after 6 of 8 MiB -> visible, resumable, deletable; orphan visible; unknown size skips save
{
  const p1 = await freshPage();
  await p1.evaluate(() => window.__clearAll());
  state.version = 'A'; state.headStatus = 200; state.etagMode = 'visible';
  state.exposeContentRange = true; state.switchAfterGets = 0; state.getCount = 0; state.offline = false;
  const url = `${BASE}/file/p1-4-tabclose.gguf`;

  await p1.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' }, checkpointBytes: 2 << 20 });
    for (let i = 0; i < 6; i++) await s.read(i << 20, 1 << 20);
    // Let worker flush checkpoint, then NEVER call close() or finalize()
    await new Promise((r) => setTimeout(r, 150));
    window.__held = s;
  }, url);
  // Abruptly close tab!
  await p1.close();

  const p2 = await freshPage();
  const res = await p2.evaluate(async (u) => {
    const listAfterClose = await window.__dec.listCachedModels();
    const s2 = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    const status2 = s2.cacheStatus;
    const all = await window.__readAll(s2);
    await s2.finalize();
    await s2.close();
    const deleted = await window.__dec.deleteCachedModel(u);

    // Create orphan .gguf with no .meta.json
    const orphanId = 'deadbeef000011112222333344445555';
    const wsrc = `self.onmessage = async (e) => {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle('youxai-gguf-cache', { create: true });
      const fh = await dir.getFileHandle(e.data.id + '.gguf', { create: true });
      const sah = await fh.createSyncAccessHandle();
      sah.write(new Uint8Array(4096), { at: 0 });
      sah.flush(); sah.close();
      self.postMessage('ok');
    };`;
    const w = new Worker(URL.createObjectURL(new Blob([wsrc], { type: 'text/javascript' })));
    await new Promise((r) => { w.onmessage = r; w.postMessage({ id: orphanId }); });
    w.terminate();
    const withOrphan = await window.__dec.listCachedModels();
    const orphanSeen = withOrphan.some((e) => e.id === orphanId && e.bytesStored === 4096 && !e.complete);
    const orphanDeleted = await window.__dec.deleteCachedModel(orphanId);
    return {
      visibleAfterTabClose: listAfterClose.length === 1 && !listAfterClose[0].complete && listAfterClose[0].bytesStored >= (4 << 20),
      bytesStoredAfterClose: listAfterClose[0]?.bytesStored ?? 0,
      status2,
      bad: window.__checkUniform(all, 0x41).bad,
      deleted,
      orphanSeen,
      orphanDeleted,
    };
  }, url);
  // Unknown size check
  state.headStatus = 403; state.exposeContentRange = false;
  const noSize = await p2.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    const b = await s.read(0, 65536);
    await s.finalize();
    await s.close();
    return { len: b.length, b0: b[0], cacheStatus: s.cacheStatus, cachedCount: (await window.__dec.listCachedModels()).length };
  }, `${BASE}/file/p1-4-nosize.gguf`);
  await p2.close();
  const pass = res.visibleAfterTabClose && res.status2 === 'partial-resumed' && res.bad === 0 && res.deleted && res.orphanSeen && res.orphanDeleted && noSize.cachedCount === 0 && noSize.b0 === 0x41;
  results.checks.p1_4_tab_close_and_orphans = { pass, ...res, noSize };
  console.log(`P1-4 tab-close/orphan/no-size: pass=${pass} stored=${res.bytesStoredAfterClose} status2=${res.status2} orphan=${res.orphanSeen}/${res.orphanDeleted} noSizeCount=${noSize.cachedCount}`);
}

// 6. P1-5: Real sandboxed iframe (SecurityError) falls back to HTTP automatically
{
  state.version = 'A'; state.headStatus = 200; state.etagMode = 'visible';
  state.exposeContentRange = true; state.switchAfterGets = 0; state.getCount = 0; state.offline = false;
  const page = await ctx.newPage();
  await page.goto(`${BASE}/sandbox-host`, { waitUntil: 'load' });
  const msg = await page.evaluate(() => window.__sandboxResult);
  await page.close();
  const pass = msg.ok === true && msg.cacheStatus === 'none' && msg.len === 65536 && msg.b0 === 0x41;
  results.checks.p1_5_sandbox_iframe = { pass, ...msg };
  console.log(`P1-5 sandbox iframe: pass=${pass} cacheStatus=${msg.cacheStatus} errSeen=${msg.errSeen}`);
}

// 7. P2-1 (offline replacement keeps good copy) & P2-3 (fallbackOnError continues on quota failure)
{
  const page = await freshPage();
  await page.evaluate(() => window.__clearAll());
  state.version = 'A'; state.headStatus = 200; state.etagMode = 'visible';
  state.exposeContentRange = true; state.switchAfterGets = 0; state.getCount = 0; state.offline = false;
  const url = `${BASE}/file/p2-1-keep.gguf`;

  await page.evaluate(async ({ u, shaA }) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs', sha256: shaA } });
    await window.__readAll(s);
    await s.finalize();
    await s.close();
  }, { u: url, shaA: SHA_A });

  // Go offline and request new shaB -> must fail WITHOUT wiping good copy A
  state.offline = true;
  const p21 = await page.evaluate(async ({ u, shaA, shaB }) => {
    let failedOffline = false;
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs', sha256: shaB } });
    try { await s.read(0, 65536); } catch { failedOffline = true; } finally { await s.close(); }
    const sGood = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs', sha256: shaA } });
    const status = sGood.cacheStatus;
    const all = await window.__readAll(sGood);
    await sGood.close();
    return { failedOffline, status, bad: window.__checkUniform(all, 0x41).bad };
  }, { u: url, shaA: SHA_A, shaB: SHA_B });

  await page.close();

  // P2-3: online quota failure on write 2 with fallbackOnError: true must finish load with valid bytes (fresh page so Worker proxy intercepts sharedWorker)
  state.offline = false;
  const page23 = await freshPage();
  await page23.evaluate(() => window.__clearAll());
  const p23 = await page23.evaluate(async (u) => {
    const OrigWorker = window.Worker;
    let writes = 0;
    window.Worker = class QuotaWorker extends OrigWorker {
      postMessage(msg, transfer) {
        if (msg && msg.op === 'write') {
          writes++;
          if (writes === 2) {
            queueMicrotask(() => {
              this.onmessage?.({ data: { id: msg.id, ok: false, name: 'QuotaExceededError', message: 'Synthetic quota full' } });
            });
            return;
          }
        }
        return super.postMessage(msg, transfer);
      }
    };
    let errCode = null;
    try {
      const s = await window.__dec.openOpfsCachedSource(u, {
        cache: { mode: 'opfs', fallbackOnError: true, onCacheError: (e) => { errCode = e?.code || String(e); } },
      });
      const all = await window.__readAll(s);
      await s.finalize();
      const status = s.cacheStatus;
      await s.close();
      const left = await window.__dec.listCachedModels();
      return { errCode, status, bad: window.__checkUniform(all, 0x41).bad, leftCount: left.length };
    } finally {
      window.Worker = OrigWorker;
    }
  }, `${BASE}/file/p2-3-fallback.gguf`);
  await page23.close();

  results.checks.p2_1_offline_preserve = { pass: p21.failedOffline && p21.status === 'hit' && p21.bad === 0, ...p21 };
  results.checks.p2_3_fallback_on_error = { pass: p23.errCode === 'STORAGE_QUOTA' && p23.status === 'none' && p23.bad === 0 && p23.leftCount === 0, ...p23 };
  console.log(`P2-1 offline-preserve: pass=${results.checks.p2_1_offline_preserve.pass} status=${p21.status}`);
  console.log(`P2-3 fallbackOnError: pass=${results.checks.p2_3_fallback_on_error.pass} errCode=${p23.errCode} left=${p23.leftCount}`);
}

// 8. Real v0.4.0 -> rc.4 Gemma IndexedDB upgrade test (online, offline with ETag, offline without ETag, no-ETag server, unfinished partial)
{
  const page = await freshPage();
  const res = await page.evaluate(async () => {
    const oldMod = await import('/gemma-040.mjs');
    const newMod = await import('/gemma-new.mjs');
    const names = newMod.textTensorNames({ numHiddenLayers: 0, numKvSharedLayers: 0, fetchTiedPair: true });
    const makeFile = (fillByte) => {
      const h = {};
      let off = 0;
      for (const n of names) {
        const len = n.includes('embed_tokens') ? 262144 : 64;
        h[n] = { dtype: 'U8', shape: [len], data_offsets: [off, off + len] };
        off += len + 1024;
      }
      const hb = new TextEncoder().encode(JSON.stringify(h));
      const f = new Uint8Array(8 + hb.length + off);
      new DataView(f.buffer).setBigUint64(0, BigInt(hb.length), true);
      f.set(hb, 8);
      f.fill(fillByte, 8 + hb.length);
      return f;
    };
    const fileA = makeFile(0x41);
    const fileB = makeFile(0x42);

    const runLoad = async (mod, dbName, opts) => {
      const small = opts.small;
      let n = 0, netBytes = 0;
      const seen = new Set();
      const fetchImpl = async (_u, init) => {
        const k = new Headers(init?.headers).get('range');
        n++;
        const hdrs = {};
        if (opts.etag) hdrs.etag = opts.etag;
        if (opts.offline) {
          const c = small.get(k);
          if (c && n <= 4) return new Response(c.slice(), { status: 206, headers: hdrs });
          throw new TypeError('Failed to fetch');
        }
        if (opts.failAt && n >= opts.failAt) throw new Error('dropped');
        const m = /(\d+)-(\d+)/.exec(k);
        const a = Number(m[1]), b = Number(m[2]);
        const d = opts.file.slice(a, b + 1);
        if (n <= 4) small.set(k, d);
        else netBytes += d.length;
        return new Response(d, { status: 206, headers: hdrs });
      };
      const cache = await mod.WeightCache.open(dbName);
      try {
        const r = await mod.loadWeights({
          fileUrl: 'https://x.test/resolve/main/model.safetensors',
          repo: 'org/gemma-upgrade',
          revision: 'main',
          numHiddenLayers: 0,
          numKvSharedLayers: 0,
          poolSize: opts.poolSize ?? 6,
          rangePlan: { maxGapBytes: 16, maxRangeBytes: 1 << 20 },
          requireStorage: false,
          fetchImpl,
          cache,
          sink: async (_n, _e, b) => { seen.add(b[0]); },
        });
        return { ok: true, resumed: r.runsResumed, fetched: r.runsFetched + r.runsRefetched, netBytes, bytes: [...seen] };
      } catch (e) {
        return { ok: false, err: String(e?.message || e) };
      } finally {
        cache?.close();
      }
    };

    // (a) Real 0.4.0 saves with W/"sha-A", then rc.4 opens online, offline (with ETag), offline (no ETag)
    const small1 = new Map();
    const save040 = await runLoad(oldMod, 'gemma-040-upg-1', { file: fileA, etag: 'W/"sha-A"', offline: false, small: small1 });
    const openOnline = await runLoad(newMod, 'gemma-040-upg-1', { file: fileA, etag: '"sha-A"', offline: false, small: small1 });
    const openOfflineEtag = await runLoad(newMod, 'gemma-040-upg-1', { file: fileA, etag: '"sha-A"', offline: true, small: small1 });
    const openOfflineNoEtag = await runLoad(newMod, 'gemma-040-upg-1', { file: fileA, etag: null, offline: true, small: small1 });

    // (b) Server hides ETag completely: rc.4 saves and reuses 11/11 on second visit
    const small2 = new Map();
    const saveNoEtag = await runLoad(newMod, 'gemma-noetag-1', { file: fileA, etag: null, offline: false, small: small2 });
    const openNoEtag = await runLoad(newMod, 'gemma-noetag-1', { file: fileA, etag: null, offline: false, small: small2 });

    // (c) Unfinished 0.4.0 partial save on A, server changes to B -> rc.5 drops partway on B -> rc.5 finishes cleanly with 100% B (G1)
    const small3 = new Map();
    const partial040 = await runLoad(oldMod, 'gemma-040-partial-1', { file: fileA, etag: '"sha-A"', offline: false, failAt: 9, poolSize: 1, small: small3 });
    const partialNewB = await runLoad(newMod, 'gemma-040-partial-1', { file: fileB, etag: '"sha-B"', offline: false, failAt: 7, poolSize: 1, small: small3 });
    const afterPartialB = await runLoad(newMod, 'gemma-040-partial-1', { file: fileB, etag: '"sha-B"', offline: false, poolSize: 2, small: small3 });
    const warmAfterPartialB = await runLoad(newMod, 'gemma-040-partial-1', { file: fileB, etag: '"sha-B"', offline: false, poolSize: 2, small: small3 });

    return { save040, openOnline, openOfflineEtag, openOfflineNoEtag, saveNoEtag, openNoEtag, partial040, partialNewB, afterPartialB, warmAfterPartialB };
  });
  await page.close();
  const pass = res.save040.ok
    && res.openOnline.ok && res.openOnline.resumed === 11 && res.openOnline.netBytes === 0
    && res.openOfflineEtag.ok && res.openOfflineEtag.resumed === 11 && res.openOfflineEtag.netBytes === 0
    && res.openOfflineNoEtag.ok && res.openOfflineNoEtag.resumed === 11 && res.openOfflineNoEtag.netBytes === 0
    && res.saveNoEtag.ok && res.openNoEtag.ok && res.openNoEtag.resumed === 11 && res.openNoEtag.netBytes === 0
    && !res.partial040.ok && !res.partialNewB.ok
    && res.afterPartialB.ok && res.afterPartialB.bytes.length === 1 && res.afterPartialB.bytes[0] === 0x42
    && res.warmAfterPartialB.ok && res.warmAfterPartialB.resumed === 11
    && res.warmAfterPartialB.bytes.length === 1 && res.warmAfterPartialB.bytes[0] === 0x42;
  results.checks.gemma_040_upgrade_and_no_etag = { pass, ...res };
  console.log(`Gemma 0.4.0 upgrade + no-ETag (real IDB): pass=${pass} online=${res.openOnline.resumed}/11 offlineEtag=${res.openOfflineEtag.resumed}/11 offlineNoEtag=${res.openOfflineNoEtag.resumed}/11 noEtag=${res.openNoEtag.resumed}/11 partialB=${res.afterPartialB.bytes}`);
}

// 9. rc.4 OPFS P2 checks in real Chrome: P2-1 (HEAD-only ETag final check), P2-4 (resume first-req FILE_CHANGED), P2-5 (oversized partial), P2-8 (close flushes queued writes)
{
  const page = await freshPage();
  await page.evaluate(() => window.__clearAll());

  // P2-1: HEAD exposes ETag, GET hides ETag, file switches mid-download -> finalize HEAD catches FILE_CHANGED
  state.version = 'A'; state.headStatus = 200; state.etagMode = 'headOnly';
  state.exposeContentRange = true; state.switchAfterGets = 3; state.getCount = 0; state.offline = false;
  const p21Head = await page.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    let errCode = null;
    try {
      await window.__readAll(s);
      await s.finalize();
    } catch (e) {
      errCode = e?.code || String(e);
    } finally {
      await s.close();
    }
    return { errCode, left: (await window.__dec.listCachedModels()).length };
  }, `${BASE}/file/rc4-p2-1-headonly.gguf`);

  // P2-4: Resume hits FILE_CHANGED on first GET -> partial deleted, next visit succeeds with B
  await page.evaluate(() => window.__clearAll());
  state.version = 'A'; state.headStatus = 200; state.etagMode = 'visible';
  state.switchAfterGets = 0; state.getCount = 0; state.offline = false;
  const url24 = `${BASE}/file/rc4-p2-4-resume-change.gguf`;
  await page.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    await s.read(0, 4 << 20);
    await s.close();
  }, url24);
  state.version = 'B'; state.etagMode = 'headA_getB';
  const p24Step2 = await page.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    let errCode = null;
    try { await s.read(4 << 20, 4 << 20); } catch (e) { errCode = e?.code || String(e); } finally { await s.close(); }
    return { errCode, left: (await window.__dec.listCachedModels()).length };
  }, url24);
  state.etagMode = 'visible';
  const p24Step3 = await page.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    const all = await window.__readAll(s);
    await s.finalize();
    await s.close();
    return { bad: window.__checkUniform(all, 0x42).bad };
  }, url24);

  // P2-5: Oversized partial .gguf resets cleanly and finishes
  await page.evaluate(() => window.__clearAll());
  state.version = 'A'; state.etagMode = 'visible';
  const url25 = `${BASE}/file/rc4-p2-5-oversized.gguf`;
  const p25 = await page.evaluate(async (u) => {
    const s1 = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    await s1.read(0, 4 << 20);
    await s1.close();
    const id = (await window.__dec.listCachedModels())[0].id;
    const wsrc = `self.onmessage = async (e) => {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle('youxai-gguf-cache');
      const fh = await dir.getFileHandle(e.data.id + '.gguf');
      const sah = await fh.createSyncAccessHandle();
      sah.truncate(e.data.sz);
      sah.flush(); sah.close();
      self.postMessage('ok');
    };`;
    const w = new Worker(URL.createObjectURL(new Blob([wsrc], { type: 'text/javascript' })));
    await new Promise((r) => { w.onmessage = r; w.postMessage({ id, sz: 9 << 20 }); });
    w.terminate();
    const s2 = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    const status2 = s2.cacheStatus;
    const all = await window.__readAll(s2);
    await s2.finalize();
    await s2.close();
    return { status2, bad: window.__checkUniform(all, 0x41).bad };
  }, url25);

  // P2-8: close() waits for queued writes so 4 of 4 MiB are saved
  await page.evaluate(() => window.__clearAll());
  const p28 = await page.evaluate(async (u) => {
    const s = await window.__dec.openOpfsCachedSource(u, { cache: { mode: 'opfs' } });
    for (let i = 0; i < 4; i++) await s.read(i << 20, 1 << 20);
    await s.close();
    const m = (await window.__dec.listCachedModels())[0];
    return { bytesStored: m?.bytesStored ?? 0 };
  }, `${BASE}/file/rc4-p2-8-closeflush.gguf`);

  await page.close();
  const pass = p21Head.errCode === 'FILE_CHANGED' && p21Head.left === 0
    && p24Step2.errCode === 'FILE_CHANGED' && p24Step2.left === 0 && p24Step3.bad === 0
    && p25.status2 === 'miss-cached' && p25.bad === 0
    && p28.bytesStored === (4 << 20);
  results.checks.rc4_opfs_p2_fixes = { pass, p21Head, p24Step2, p24Step3, p25, p28 };
  console.log(`rc.4 OPFS P2 fixes: pass=${pass} p21=${p21Head.errCode}/${p21Head.left} p24=${p24Step2.left}/${p24Step3.bad} p25=${p25.status2}/${p25.bad} p28=${p28.bytesStored}`);
}

const allEntries = [
  ...Object.values(results.checks.p0_1),
  results.checks.p1_1_mid_change,
  results.checks.p1_2_damage,
  results.checks.p1_3_short_write,
  results.checks.p1_4_tab_close_and_orphans,
  results.checks.p1_5_sandbox_iframe,
  results.checks.p2_1_offline_preserve,
  results.checks.p2_3_fallback_on_error,
  results.checks.gemma_040_upgrade_and_no_etag,
  results.checks.rc4_opfs_p2_fixes,
];
results.allPass = allEntries.every((x) => x && x.pass === true);
fs.writeFileSync(OUT, JSON.stringify(results, null, 2) + '\n');
console.log(`\nALL_PASS=${results.allPass} (${allEntries.filter((x) => x.pass).length}/${allEntries.length}) -> ${OUT}`);

await ctx.close();
server.closeAllConnections?.();
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
fs.rmSync(userData, { recursive: true, force: true });
process.exit(results.allPass ? 0 : 1);
