import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execSync } from 'node:child_process';
import { pathToFileURL } from 'node:url';

const REPO = process.cwd();
const { build } = await import(pathToFileURL(path.join(REPO, 'node_modules/esbuild/lib/main.js')).href);
const { chromium } = await import(pathToFileURL('<local-path>/index.mjs').href);

const SCRATCH = '<local-path>/scratch';
const BASE_ENTRY = path.join(SCRATCH, 'v051_pkg/package/dist/pkg/decoder/index.js');
const CAND_ENTRY = path.join(REPO, 'dist/pkg/decoder/index.js');
const MODEL_FILE = '<local-path>/Qwen3.5-4B-Q4_K_M.gguf';
const OUT = '<local-path>/loadfast_m1_qwen35_4b_peakmem.json';
const CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

if (execSync('pgrep -x llama-server || true', { encoding: 'utf8' }).trim()) {
  throw Error('llama-server is running');
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'peakmem-4b-'));
async function makeBundle(name, entryPath) {
  const f = path.join(tmp, `${name}.entry.mjs`);
  fs.writeFileSync(f, `
import * as dec from ${JSON.stringify(entryPath)};
window.go = async (url, opts) => {
  const t0 = performance.now();
  const eng = await dec.loadGguf(url, { maxContext: 2048, ...opts });
  const loadMs = performance.now() - t0;
  const e = eng.deviceErrors();
  const stats = eng.bufferStats ? eng.bufferStats() : null;
  const mem = typeof performance.memory !== 'undefined' ? {
    usedJSHeapSize: performance.memory.usedJSHeapSize,
    totalJSHeapSize: performance.memory.totalJSHeapSize,
  } : null;
  eng.dispose();
  return { loadMs, gpuErrors: e.errors.length, stats, mem };
};
window.__ready = true;
`);
  await build({ entryPoints: [f], bundle: true, format: 'esm', platform: 'browser', target: 'es2022', outfile: path.join(tmp, `${name}.mjs`), logLevel: 'error' });
}
await makeBundle('base', BASE_ENTRY);
await makeBundle('cand', CAND_ENTRY);

const server = http.createServer((req, res) => {
  const u = decodeURIComponent(req.url.split('?')[0]);
  let m = /^\/page\/(\w+)$/.exec(u);
  if (m) { res.writeHead(200, { 'Content-Type': 'text/html' }); return res.end(`<!doctype html><body><script type="module" src="/b/${m[1]}.mjs"></script></body>`); }
  const f = (m = /^\/b\/([\w.]+)$/.exec(u)) ? path.join(tmp, m[1]) : u === '/model.gguf' ? MODEL_FILE : null;
  if (!f || !fs.existsSync(f)) { res.writeHead(404); return res.end(); }
  const size = fs.statSync(f).size;
  const h = { 'Content-Type': u.startsWith('/b/') ? 'application/javascript' : 'application/octet-stream', 'Accept-Ranges': 'bytes' };
  const g = /^bytes=(\d+)-(\d*)$/.exec(req.headers.range || '');
  if (!g) { res.writeHead(200, { ...h, 'Content-Length': size }); return fs.createReadStream(f).pipe(res); }
  const a = +g[1], b = g[2] ? Math.min(+g[2], size - 1) : size - 1;
  res.writeHead(206, { ...h, 'Content-Range': `bytes ${a}-${b}/${size}`, 'Content-Length': b - a + 1 });
  fs.createReadStream(f, { start: a, end: b }).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const BASE_URL = `http://127.0.0.1:${server.address().port}`;

function sampleChromeProcs(marker) {
  const out = execSync('ps -axo pid=,ppid=,rss=,command=', { encoding: 'utf8' });
  let rendererRssKb = 0, gpuRssKb = 0, networkRssKb = 0, totalRssKb = 0;
  const children = new Map();
  const rows = [];
  const roots = [];
  for (const line of out.split('\n')) {
    const m = /^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/.exec(line);
    if (!m) continue;
    const pid = +m[1], ppid = +m[2], rss = +m[3], cmd = m[4];
    rows.push({ pid, ppid, rss, cmd });
    if (!children.has(ppid)) children.set(ppid, []);
    children.get(ppid).push(pid);
    if (cmd.includes(marker)) roots.push(pid);
  }
  const tree = new Set(roots);
  const q = [...roots];
  while (q.length) {
    const p = q.shift();
    for (const c of (children.get(p) || [])) { if (!tree.has(c)) { tree.add(c); q.push(c); } }
  }
  for (const r of rows) {
    if (!tree.has(r.pid)) continue;
    totalRssKb += r.rss;
    if (r.cmd.includes('--type=renderer')) rendererRssKb = Math.max(rendererRssKb, r.rss);
    else if (r.cmd.includes('--type=gpu-process')) gpuRssKb += r.rss;
    else if (r.cmd.includes('network.mojom.NetworkService')) networkRssKb += r.rss;
  }
  return { rendererRssMiB: rendererRssKb / 1024, gpuRssMiB: gpuRssKb / 1024, networkRssMiB: networkRssKb / 1024, totalRssMiB: totalRssKb / 1024 };
}

let armSeq = 0;
async function runArm(arm, opts = {}) {
  const profDir = path.join(tmp, `prof-${arm}-${++armSeq}`);
  const ctx = await chromium.launchPersistentContext(profDir, {
    executablePath: CHROME,
    headless: false,
    args: ['--enable-unsafe-webgpu', '--no-first-run'],
  });
  const page = ctx.pages()[0] ?? await ctx.newPage();
  const cdp = await ctx.newCDPSession(page);
  await cdp.send('Performance.enable');
  await page.goto(`${BASE_URL}/page/${arm}`);
  await page.waitForFunction(() => window.__ready === true);
  const baseProc = sampleChromeProcs(profDir);
  let peakRendererMiB = baseProc.rendererRssMiB;
  let peakGpuMiB = baseProc.gpuRssMiB;
  let peakNetworkMiB = baseProc.networkRssMiB;
  let peakTotalMiB = baseProc.totalRssMiB;
  let peakJsUsedMiB = 0, peakJsTotalMiB = 0;
  let done = false;
  const poll = (async () => {
    while (!done) {
      try {
        const s = sampleChromeProcs(profDir);
        if (s.rendererRssMiB > peakRendererMiB) peakRendererMiB = s.rendererRssMiB;
        if (s.gpuRssMiB > peakGpuMiB) peakGpuMiB = s.gpuRssMiB;
        if (s.networkRssMiB > peakNetworkMiB) peakNetworkMiB = s.networkRssMiB;
        if (s.totalRssMiB > peakTotalMiB) peakTotalMiB = s.totalRssMiB;
        const m = await cdp.send('Performance.getMetrics');
        for (const item of m.metrics) {
          if (item.name === 'JSHeapUsedSize') peakJsUsedMiB = Math.max(peakJsUsedMiB, item.value / (1024 * 1024));
          if (item.name === 'JSHeapTotalSize') peakJsTotalMiB = Math.max(peakJsTotalMiB, item.value / (1024 * 1024));
        }
      } catch {}
      await new Promise((r) => setTimeout(r, 40));
    }
  })();
  const res = await page.evaluate(([u, o]) => window.go(u, o), [`${BASE_URL}/model.gguf`, opts]);
  done = true;
  await poll;
  await ctx.close();
  return {
    arm,
    opts,
    loadMs: +res.loadMs.toFixed(1),
    gpuErrors: res.gpuErrors,
    baseRendererMiB: +baseProc.rendererRssMiB.toFixed(1),
    peakRendererMiB: +peakRendererMiB.toFixed(1),
    rendererDeltaMiB: +(peakRendererMiB - baseProc.rendererRssMiB).toFixed(1),
    peakJsUsedMiB: +peakJsUsedMiB.toFixed(1),
    peakJsTotalMiB: +peakJsTotalMiB.toFixed(1),
    peakNetworkMiB: +peakNetworkMiB.toFixed(1),
    peakGpuMiB: +peakGpuMiB.toFixed(1),
    peakTotalMiB: +peakTotalMiB.toFixed(1),
  };
}

const schedule = [
  ['base', {}],
  ['cand', {}],
  ['cand', { coalesce: { windowBytes: 8 << 20, prefetch: 1 } }],
  ['cand', {}],
  ['base', {}],
  ['cand', { coalesce: { windowBytes: 8 << 20, prefetch: 1 } }],
];
const runs = [];
for (const [arm, opts] of schedule) {
  const r = await runArm(arm, opts);
  runs.push(r);
  const tag = arm === 'base' ? '0.5.1' : opts.coalesce ? 'cand-8Mx1' : 'cand-32Mx3';
  console.log(`${tag.padEnd(11)} load=${r.loadMs.toFixed(0).padStart(5)}ms | renderer=${r.peakRendererMiB.toFixed(1).padStart(6)} MiB (delta +${r.rendererDeltaMiB.toFixed(1)}) | jsHeap=${r.peakJsUsedMiB.toFixed(1)}/${r.peakJsTotalMiB.toFixed(1)} MiB | net=${r.peakNetworkMiB.toFixed(1)} | gpu=${r.peakGpuMiB.toFixed(1)} | err=${r.gpuErrors}`);
}

const med = (a) => { const s = [...a].sort((x, y) => x - y); return s.length % 2 ? s[s.length >> 1] : (s[(s.length >> 1) - 1] + s[s.length >> 1]) / 2; };
const group = (pred) => {
  const g = runs.filter(pred);
  return {
    loadMs: +med(g.map((x) => x.loadMs)).toFixed(1),
    peakRendererMiB: +med(g.map((x) => x.peakRendererMiB)).toFixed(1),
    rendererDeltaMiB: +med(g.map((x) => x.rendererDeltaMiB)).toFixed(1),
    peakJsUsedMiB: +med(g.map((x) => x.peakJsUsedMiB)).toFixed(1),
    peakGpuMiB: +med(g.map((x) => x.peakGpuMiB)).toFixed(1),
  };
};
const summary = {
  base_051: group((x) => x.arm === 'base'),
  cand_32Mx3: group((x) => x.arm === 'cand' && !x.opts.coalesce),
  cand_8Mx1: group((x) => x.arm === 'cand' && !!x.opts.coalesce),
};
summary.delta_32Mx3_vs_051_rendererMiB = +(summary.cand_32Mx3.peakRendererMiB - summary.base_051.peakRendererMiB).toFixed(1);
summary.delta_8Mx1_vs_051_rendererMiB = +(summary.cand_8Mx1.peakRendererMiB - summary.base_051.peakRendererMiB).toFixed(1);
console.log('\n=== SUMMARY ===\n' + JSON.stringify(summary, null, 2));
fs.writeFileSync(OUT, JSON.stringify({ model: 'Qwen3.5-4B-Q4_K_M', testedAt: new Date().toISOString(), summary, runs }, null, 2));
server.close();
fs.rmSync(tmp, { recursive: true, force: true });
