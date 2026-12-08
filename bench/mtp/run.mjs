#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
// Native MTP live verification in headed Chrome: plain greedy vs EAGL1 vs native MTP on this repo's engine (dist/mtp-bench, bench/mtp/build.mjs).
// Fresh browser profile per round, weights streamed from their existing folder by a local range server (nothing copied or downloaded).
//
//   node bench/mtp/run.mjs --suite scoreboard --rounds 3 --out m1-mtp-scoreboard
//   node bench/mtp/run.mjs --suite extra --out m1-mtp-extra          (long prompts across prefill chunks, 3-turn chats with and without the prefix cache)
//
// Paths (flags or env): --weights / MTP_WEIGHTS (folder with model.safetensors, config.json, tokenizer files), --eagle / MTP_EAGLE (.eagl1),
// --mtp / MTP_HEAD (mtp-q4-hot16k.safetensors), --prompts / MTP_PROMPTS (prompts-rendered.json), --chrome / MTP_CHROME, --playwright / MTP_PLAYWRIGHT.
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { pathToFileURL, fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const HOME = os.homedir();
const argOf = (f, env, d) => { const i = process.argv.indexOf(f); return i >= 0 && process.argv[i + 1] && !process.argv[i + 1].startsWith('--') ? process.argv[i + 1] : process.env[env] ?? d; };
const SUITE = argOf('--suite', 'MTP_SUITE', 'scoreboard');
const ROUNDS = Number(argOf('--rounds', 'MTP_ROUNDS', '1'));
const OUTN = argOf('--out', 'MTP_OUT', `mtp-${SUITE}`);
const PORT = Number(argOf('--port', 'MTP_PORT', '5489'));
const MODES = argOf('--modes', 'MTP_MODES', 'd0,eagle,mtp').split(',').filter(Boolean);
const CHROME = argOf('--chrome', 'MTP_CHROME', process.platform === 'win32' ? 'C:/Program Files/Google/Chrome/Application/chrome.exe' : '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
const PLAYWRIGHT = argOf('--playwright', 'MTP_PLAYWRIGHT', path.join(HOME, 'MyProjects/localqa/node_modules/playwright/index.mjs'));
const WEIGHTS = argOf('--weights', 'MTP_WEIGHTS', path.join(HOME, 'MyProjects/gemma4-webgpu-engine/.claude/worktrees/consolidate/weights/qwen3.5-2b-g32-d8-v140k-broad'));
const EAGLE = argOf('--eagle', 'MTP_EAGLE', path.join(HOME, 'MyProjects/llm-stack-research/side/wave19a-clean-base-drafter/model/qwen35-2b-w19a-bal-v8k.eagl1'));
const MTP = argOf('--mtp', 'MTP_HEAD', path.join(HOME, 'MyProjects/youxai-moonshot-lab/native-mtp-chrome-demo/weights/mtp-q4-hot16k.safetensors'));
const PROMPTS = argOf('--prompts', 'MTP_PROMPTS', path.join(HOME, 'MyProjects/llm-stack-research/side/wave14e-webgpu-shootout/receipts/prompts-rendered.json'));
const OUTDIR = argOf('--outdir', 'MTP_OUTDIR', path.join(ROOT, 'bench/mtp/receipts'));
const WEIGHTS_SHA = 'b86b8277eb9265c00a392b26a0e6351196b72c42fb9ad7baf7027c4b0b5af535';
const EAGLE_SHA = 'a06293c2b03649ee64e758351d952243117b16e9a10f31195751877a33aec624';
const MTP_SHA = '034563b4ec7dfcc89040cf872722b9231e0f74e39f2b31791c93feb1ff8e6590';
const LOCK = path.join(os.tmpdir(), 'm1-gpu.lock');

const sha = (f) => { const h = crypto.createHash('sha256'); const fd = fs.openSync(f, 'r'); const b = Buffer.alloc(1 << 24); let n; while ((n = fs.readSync(fd, b, 0, b.length)) > 0) h.update(b.subarray(0, n)); fs.closeSync(fd); return h.digest('hex'); };
const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
const { chromium } = await import(pathToFileURL(PLAYWRIGHT).href);

if (!fs.existsSync(path.join(ROOT, 'dist/mtp-bench/page.js'))) throw Error('run `node bench/mtp/build.mjs` first');
if (sha(EAGLE) !== EAGLE_SHA) throw Error('EAGL1 drafter SHA-256 mismatch on disk');
if (sha(MTP) !== MTP_SHA) throw Error('MTP head SHA-256 mismatch on disk');
const wSha = process.argv.includes('--check-weights') ? sha(path.join(WEIGHTS, 'model.safetensors')) : null;
if (wSha && wSha !== WEIGHTS_SHA) throw Error('weights SHA-256 mismatch on disk');

const ROUTES = [['/w/youxai/', path.resolve(WEIGHTS) + path.sep], ['/dist/', path.resolve(ROOT, 'dist') + path.sep]];
const TYPES = { '.js': 'text/javascript', '.json': 'application/json', '.html': 'text/html', '.jinja': 'text/plain' };
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  res.setHeader('Cache-Control', 'no-store');
  let f = u === '/w/eagle.eagl1' ? EAGLE : u === '/w/mtp.safetensors' ? MTP : null;
  for (const [p, d] of ROUTES) if (!f && u.startsWith(p)) { f = path.join(d, u.slice(p.length)); if (!f.startsWith(d)) f = null; }
  if (!f || !fs.existsSync(f) || !fs.statSync(f).isFile()) { res.statusCode = 404; res.end('nf'); return; }
  const size = fs.statSync(f).size;
  res.setHeader('Accept-Ranges', 'bytes'); res.setHeader('Content-Type', TYPES[path.extname(f)] ?? 'application/octet-stream');
  const m = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range ?? '');
  let start = 0, end = size - 1;
  if (m && (m[1] || m[2])) { if (m[1] === '') start = Math.max(0, size - Number(m[2])); else { start = Number(m[1]); if (m[2]) end = Math.min(size - 1, Number(m[2])); } res.statusCode = 206; res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`); }
  res.setHeader('Content-Length', end - start + 1);
  if (req.method === 'HEAD') { res.end(); return; }
  fs.createReadStream(f, { start, end }).pipe(res);
});

let held = false;
async function lock() {
  for (let i = 0; ; i++) {
    try { fs.mkdirSync(LOCK); fs.writeFileSync(path.join(LOCK, 'pid'), `${process.pid} mtp-bench ${new Date().toISOString()}\n`); held = true; return; } catch (e) { if (e.code !== 'EEXIST') throw e; }
    let pid = 0; try { pid = Number(fs.readFileSync(path.join(LOCK, 'pid'), 'utf8').split(' ')[0]); } catch { /* */ }
    let alive = false; if (pid > 0) { try { process.kill(pid, 0); alive = true; } catch (e) { alive = e.code === 'EPERM'; } }
    if (!alive && (pid > 0 || i > 3)) { fs.rmSync(LOCK, { recursive: true, force: true }); continue; }
    if (i % 6 === 0) log(`waiting for ${LOCK} (pid ${pid})`);
    await new Promise((r) => setTimeout(r, 5000));
  }
}
const unlock = () => { if (held) { held = false; fs.rmSync(LOCK, { recursive: true, force: true }); log('released lock'); } };
for (const s of ['SIGINT', 'SIGTERM', 'SIGHUP']) process.on(s, () => { unlock(); process.exit(2); });
process.on('exit', unlock);

// ------------------------------------------------------------------------------------ extra-suite inputs (fictional content, no personal data)
const SECTIONS = [
  'Section 1, Overview. Riverbend Cycle Share is a fictional bike-share network with 64 docking stations, 820 bicycles and 210 electric bikes spread across four districts. The operations team runs two shifts. The morning shift rebalances bikes from residential areas toward the business district; the evening shift moves them back. A central dashboard shows dock occupancy every 90 seconds, and dispatchers assign rebalancing vans by hand.',
  'Section 2, Demand. Weekday ridership peaks twice: between 7:30 and 9:00, and between 17:00 and 18:45. Weekend demand is flatter but runs longer, with most trips starting near the river path and the central market. Rain cuts weekday trips by about 35 percent and weekend trips by almost half. School holidays shift the morning peak later by roughly forty minutes.',
  'Section 3, Fleet health. Mechanics log every repair in a shared spreadsheet. The most common faults are flat tires, worn brake pads, loose chains and broken phone mounts. Electric bikes add battery faults and motor controller errors. The average bike spends 2.3 days a month out of service. Bikes parked at the hill stations need brake work almost twice as often as the rest of the fleet.',
  'Section 4, Rebalancing. Each van carries up to 18 bikes. A full rebalancing loop through the business district takes about 55 minutes in light traffic and up to 95 minutes during the evening peak. Dispatchers often send a van to a station that empties again within the hour, because riders keep taking bikes downhill and few ride back up.',
  'Section 5, Batteries. Electric bikes use swappable batteries rated for about 60 kilometers. Swap crews visit stations on a fixed route twice a day. On busy days roughly one electric bike in six sits idle with a battery below 15 percent, which riders cannot unlock. The charging room holds 120 batteries and needs about four hours to charge a full rack.',
  'Section 6, Customer feedback. Riders praise the river path stations and the easy unlocking flow in the app. Complaints focus on empty docks in the morning, full docks in the evening that block returns, and electric bikes that show as available but cannot be unlocked. Support tickets about blocked returns rise sharply on Friday evenings.',
  'Section 7, Pilot ideas. The team is considering three pilots: dynamic pricing that rewards riders for returning bikes to hill stations, a predictive model that schedules vans thirty minutes ahead of demand, and a battery swap trigger based on live charge levels instead of a fixed route. Budget allows only one pilot this quarter.',
  'Section 8, Constraints. The city requires at least two free docks at every station during events in the central market. Vans cannot enter the old town between 11:00 and 15:00. Union rules cap each van driver at nine hours a day. The charging room power supply limits simultaneous charging to 80 batteries.',
];
const TABLE = Array.from({ length: 48 }, (_, i) => `Station S${String(i + 1).padStart(2, '0')}: district ${['North', 'River', 'Market', 'Hill'][i % 4]}, docks ${12 + (i * 7) % 15}, morning empty ${(i * 13) % 40} min, evening full ${(i * 17) % 35} min, faults ${(i * 5) % 9}.`).join('\n');
const LONG = [
  { id: 'long-2chunk', max: 200, text: `Read this operations report and answer the question after it.\n\n${SECTIONS.join('\n\n')}\n\nQuestion: Which single pilot from Section 7 should the team run this quarter? Give your recommendation, then three reasons that cite specific numbers or constraints from the report.` },
  { id: 'long-6chunk', max: 200, text: `Read this operations report and its station appendix, then answer the question after it.\n\n${SECTIONS.join('\n\n')}\n\nAppendix, station log:\n${TABLE}\n\n${SECTIONS.slice(0, 4).join('\n\n')}\n\nQuestion: List the three stations from the appendix with the longest morning empty time, then explain in two sentences how the rebalancing limits in Section 4 make those stations hard to serve.` },
];
const CHAT = [
  'I am planning a small vegetable garden on a balcony that gets about five hours of direct sun a day. Which three vegetables should I start with, and why?',
  'Good. For the second vegetable you listed, give me a simple weekly watering and feeding schedule.',
  'Now write a short checklist I can print that covers everything we discussed, in under 120 words.',
];
const CHAT_MAX = 512; // the Playground's CHAT_MAX_NEW

const BASE = `http://127.0.0.1:${PORT}`;
const LOADCFG = { model: `${BASE}/w/youxai`, eagle: `${BASE}/w/eagle.eagl1`, eagleSha: EAGLE_SHA, mtp: `${BASE}/w/mtp.safetensors`, mtpSha: MTP_SHA };
const prompts = JSON.parse(fs.readFileSync(PROMPTS, 'utf8')).prompts;

async function withPage(fn) {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'mtp-bench-'));
  let ctx; const errs = [];
  try {
    ctx = await chromium.launchPersistentContext(profile, { executablePath: CHROME, headless: false, viewport: { width: 900, height: 600 }, args: ['--no-first-run', '--no-default-browser-check'] });
    const page = ctx.pages()[0] ?? await ctx.newPage();
    page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') errs.push(`${m.type()}: ${m.text().slice(0, 400)}`); });
    page.on('pageerror', (e) => errs.push(String(e).slice(0, 600)));
    await page.goto(`${BASE}/dist/mtp-bench/page.html`);
    await page.waitForFunction(() => window.__ready === true, null, { timeout: 120000 });
    page.setDefaultTimeout(0);
    const out = await fn(page);
    out.consoleErrors = errs.slice(0, 40);
    return out;
  } finally {
    if (ctx) await Promise.race([ctx.close().catch(() => {}), new Promise((res) => setTimeout(res, 8000))]);
    if (process.platform !== 'win32') spawnSync('pkill', ['-9', '-f', profile]);
    fs.rmSync(profile, { recursive: true, force: true });
  }
}
const gen = (page, req) => page.evaluate((q) => window.__gen(q), req);
const brief = (g) => ({ ...g, ids: undefined, idsHead: g.ids.slice(0, 8) });

async function scoreboardRound(r) {
  return withPage(async (page) => {
    const out = { round: r, startedAt: new Date().toISOString(), adapter: await page.evaluate(() => window.__info()), runs: [] };
    out.load = await page.evaluate((c) => window.__load(c), LOADCFG);
    log('loaded', JSON.stringify({ ...out.load, vram: undefined }));
    out.renderCheck = await page.evaluate((ps) => ps.map((p) => ({ id: p.id, equal: window.__render(p.text) === p.rendered })), prompts);
    if (!out.renderCheck.every((x) => x.equal)) throw Error('prompt render mismatch ' + JSON.stringify(out.renderCheck));
    const modes = r % 2 ? [...MODES].reverse() : MODES;
    for (const mode of modes) await gen(page, { msgs: [{ role: 'user', content: prompts[0].text }], max: 24, mode }); // untimed warmup per mode
    for (const p of prompts) for (const mode of modes) {
      const g = await gen(page, { msgs: [{ role: 'user', content: p.text }], max: p.max, mode });
      out.runs.push({ id: p.id, round: r, ...brief(g) });
      log(`r${r}`, p.id.padEnd(6), mode.padEnd(6), `n=${g.nTokens}`, `${g.tokPerSec} tok/s`, `ttft=${g.ttftMs}`, g.tau ? `tau=${g.tau}` : '', g.idsSha256.slice(0, 12), g.mtpInfo?.fallback ?? '');
    }
    out.finishedAt = new Date().toISOString();
    return out;
  });
}

async function chat(page, mode, label) {
  const hist = [], turns = [];
  for (let t = 0; t < CHAT.length; t++) {
    hist.push({ role: 'user', content: CHAT[t] });
    const g = await gen(page, { msgs: hist.slice(), max: CHAT_MAX, mode });
    turns.push({ turn: t + 1, ...brief(g) });
    log(label, mode.padEnd(6), `turn ${t + 1}`, `prompt=${g.promptTokens}`, `reused=${g.reusedTokens}`, `n=${g.nTokens}`, `${g.tokPerSec} tok/s`, g.tau ? `tau=${g.tau}` : '', g.idsSha256.slice(0, 12), g.mtpInfo ? JSON.stringify(g.mtpInfo) : '');
    hist.push({ role: 'assistant', content: g.text });
  }
  return turns;
}

async function extraRound() {
  return withPage(async (page) => {
    const out = { startedAt: new Date().toISOString(), adapter: await page.evaluate(() => window.__info()) };
    out.load = await page.evaluate((c) => window.__load(c), LOADCFG);
    log('loaded', JSON.stringify({ ...out.load, vram: undefined }));
    await gen(page, { msgs: [{ role: 'user', content: prompts[0].text }], max: 24, mode: 'mtp' });
    await gen(page, { msgs: [{ role: 'user', content: prompts[0].text }], max: 24, mode: 'd0' });
    out.long = [];
    for (const p of LONG) for (const mode of ['d0', 'mtp', 'eagle']) {
      const g = await gen(page, { msgs: [{ role: 'user', content: p.text }], max: p.max, mode });
      out.long.push({ id: p.id, ...brief(g) });
      log(p.id, mode.padEnd(6), `prompt=${g.promptTokens}`, `n=${g.nTokens}`, `${g.tokPerSec} tok/s`, `ttft=${g.ttftMs}`, g.tau ? `tau=${g.tau}` : '', g.idsSha256.slice(0, 12), g.mtpInfo ? JSON.stringify(g.mtpInfo) : '');
    }
    out.chatNoCache = { d0: await chat(page, 'd0', 'chat'), mtp: await chat(page, 'mtp', 'chat'), eagle: await chat(page, 'eagle', 'chat') };
    await page.evaluate(() => window.__dispose());
    out.loadCache = await page.evaluate((c) => window.__load({ ...c, prefixCache: true }), LOADCFG);
    log('reloaded with prefixCache');
    // Prefix-cache reuse. Qwen3.5's template renders earlier assistant turns differently from the generation prompt, so a multi-turn chat
    // never reuses a prefix (the chats above, and the same chats with the cache on, report reused=0). These requests do reuse:
    //   shared: one long system prompt (a snapshot at its end via savePrefixTokens) and three questions; questions 2 and 3 restore it.
    //   mixed:  the same with drafters MTP, plain, MTP (the plain request restores the MTP half too).
    //   plainSaved: the snapshot is saved by a plain request, then MTP restores it (no MTP half: that request must decode plain, exactly).
    //   continuation: generateIds on the previous request's prompt + reply + a new user turn (live-state reuse when the state allows it).
    const sys = `You are an operations analyst. Answer only from this report.\n\n${SECTIONS.join('\n\n')}`;
    const QS = ['Which pilot from Section 7 should the team run first, and why?', 'What limits how fast a van can rebalance the business district?', 'Summarize the battery problem in two sentences.'];
    const sysLen = await page.evaluate((m) => window.__encode(m).length, [{ role: 'system', content: sys }]);
    const qMsgs = (q) => [{ role: 'system', content: sys }, { role: 'user', content: q }];
    // The snapshot point: the longest common prefix of the rendered prompts (the system turn and the user turn's opening tokens).
    const enc = await page.evaluate((ms) => ms.map((m) => window.__encode(m)), QS.map(qMsgs));
    let cut = 0; while (enc.every((e) => e[cut] === enc[0][cut])) cut++;
    out.reuse = { systemTokens: sysLen, snapshotAt: cut };
    const series = async (label, modes) => {
      await page.evaluate(() => window.__clear());
      const runs = [];
      for (let i = 0; i < QS.length; i++) {
        const g = await gen(page, { msgs: qMsgs(QS[i]), max: 160, mode: modes[i], savePrefixTokens: cut });
        runs.push({ q: i + 1, ...brief(g) });
        log(label, modes[i].padEnd(6), `q${i + 1}`, `prompt=${g.promptTokens}`, `reused=${g.reusedTokens}`, `n=${g.nTokens}`, `${g.tokPerSec} tok/s`, `ttft=${g.ttftMs}`, g.tau ? `tau=${g.tau}` : '', g.idsSha256.slice(0, 12), g.mtpInfo ? JSON.stringify(g.mtpInfo) : '');
      }
      return runs;
    };
    out.reuse.shared = { d0: await series('shared', ['d0', 'd0', 'd0']), mtp: await series('shared', ['mtp', 'mtp', 'mtp']) };
    out.reuse.mixed = await series('mixed', ['mtp', 'd0', 'mtp']);
    out.reuse.plainSaved = await series('plainSaved', ['d0', 'mtp', 'mtp']);
    // Continuation: request 2 = request 1's prompt ids + every reply id + a new user turn, through generateIds.
    const cont = async (mode) => {
      await page.evaluate(() => window.__clear());
      const ids1 = enc[0];
      const g1 = await gen(page, { ids: ids1, max: 96, mode });
      const turn = await page.evaluate(() => window.__encode([{ role: 'user', content: 'Now give one risk of that pilot.' }]));
      const g2 = await gen(page, { ids: ids1.concat(g1.ids, turn), max: 96, mode });
      log('continuation', mode.padEnd(6), `r1 n=${g1.nTokens} stop=${g1.stop} ${g1.idsSha256.slice(0, 12)}`, `r2 prompt=${g2.promptTokens} reused=${g2.reusedTokens} n=${g2.nTokens}`, g2.idsSha256.slice(0, 12), g2.mtpInfo ? JSON.stringify(g2.mtpInfo) : '');
      return [brief(g1), brief(g2)];
    };
    out.reuse.continuation = { d0: await cont('d0'), mtp: await cont('mtp') };
    out.finishedAt = new Date().toISOString();
    return out;
  });
}

const power = process.platform === 'darwin' ? spawnSync('pmset', ['-g', 'batt'], { encoding: 'utf8' }).stdout.split('\n').slice(0, 2).join(' | ') : 'n/a';
log('power', power);
fs.mkdirSync(OUTDIR, { recursive: true });
await new Promise((r) => server.listen(PORT, '127.0.0.1', r));
await lock();
const chromeVer = process.platform === 'win32' ? 'see adapter ua' : spawnSync(CHROME, ['--version'], { encoding: 'utf8' }).stdout.trim();
const loadAvg = () => (process.platform === 'win32' ? null : os.loadavg().map((x) => Math.round(x * 100) / 100));
const rec = { suite: SUITE, startedAt: new Date().toISOString(), power, loadAvgStart: loadAvg(), chrome: chromeVer, modes: MODES, git: spawnSync('git', ['-C', ROOT, 'rev-parse', '--short', 'HEAD'], { encoding: 'utf8' }).stdout.trim(),
  files: { weights: WEIGHTS, weightsSha256: wSha ?? `${WEIGHTS_SHA} (pinned, not rehashed this run)`, eagleSha256: EAGLE_SHA, mtpSha256: MTP_SHA, mtpBytes: fs.statSync(MTP).size }, rounds: [] };
const save = () => fs.writeFileSync(path.join(OUTDIR, `${OUTN}.json`), JSON.stringify(rec, null, 1));
try {
  if (SUITE === 'scoreboard') for (let r = 1; r <= ROUNDS; r++) { rec.rounds.push(await scoreboardRound(r)); save(); }
  else if (SUITE === 'extra') { rec.rounds.push(await extraRound()); save(); }
  else throw Error('unknown suite ' + SUITE);
} finally {
  unlock(); server.close();
  rec.finishedAt = new Date().toISOString();
  rec.loadAvgEnd = loadAvg();
  save();
  log('wrote', path.join(OUTDIR, `${OUTN}.json`));
}
