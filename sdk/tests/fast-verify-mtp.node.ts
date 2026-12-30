// SPDX-License-Identifier: Apache-2.0
// Offline checks of K = 1..4 MTP drafting with a draft count that changes between batches (v0.5). The rounds run through the engine's own pure TS mirrors of the
// GPU control kernels (specIdsRef / specAcceptRef / specReadBatch); the GPU runs are scripts/bench-fast-verify-chrome.mjs.
import fs from 'node:fs';
import path from 'node:path';
import { SPEC, specIdsRef, specAcceptRef, specReadBatch, type SpecConfig } from '../../src/decoder/kernels/specResident';
import { mtpPosWgsl } from '../../src/decoder/kernels/mtp';
import { MtpAutoDraft, MtpRowTracker, mtpDeviceProfile, MTP_AUTO_MAX, MTP_ROUND_COST, MTP_AUTO_MAX_NVIDIA, MTP_ROUND_COST_NVIDIA } from '../../src/decoder/mtpModel';
import { Qwen3Engine } from '../../src/decoder/engine';
import { encodePrefixState } from '../../src/decoder/prefixState';

let passed = 0, failed = 0;
function assert(c: unknown, m: string): asserts c { if (!c) throw Error(m); }
function check(name: string, fn: () => void): void { try { fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${(e as Error).message}`); failed++; } }
async function checkAsync(name: string, fn: () => Promise<void>): Promise<void> { try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${(e as Error).stack ?? (e as Error).message}`); failed++; } }
const rng = (s: number) => () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return (s >>> 0) / 4294967296; };
const V = 997, EOS = 996;
/** A stand-in trunk: the next token is a fixed function of the last 4 tokens and the length. */
const trunk = (h: number[]) => { let x = h.length * 2654435761; for (const t of h.slice(-4)) x = Math.imul(x ^ t, 1597334677) >>> 0; return (x >>> 7) % EOS; };

/** Decode `n` tokens in batches of 2 rounds; `pickK` names each batch's K. Checks position, kept columns and the sync width every round. */
function decode(prompt: number[], n: number, right: number, pickK: (b: number) => number, sync: number, seed: number): { out: number[]; ks: Set<number> } {
  const r = rng(seed), hist = prompt.slice(), out: number[] = [], ks = new Set<number>(), states = new Map<number, Uint32Array>();
  let last = trunk(hist), prev: Uint32Array | null = null; out.push(last);
  for (let b = 0; out.length < n; b++) {
    const K = pickK(b), cfg: SpecConfig = { C: K + 1, K, vocab: V, eos: [EOS], hidden: 8 }; ks.add(K);
    if (!states.has(K)) states.set(K, new Uint32Array(SPEC.WORDS));
    const st = states.get(K)!;
    st[SPEC.OUTN] = 0; st[SPEC.ROUND] = 0; // the host's queue writes
    if (!prev) { st[SPEC.POS] = hist.length; st[SPEC.LAST] = last; }
    else if (prev !== st) { st.set(prev.subarray(0, SPEC.OUTN)); st[SPEC.EOS] = prev[SPEC.EOS]; } // the engine's two copies when K changes
    prev = st;
    for (let q = 0; q < 2; q++) {
      assert(st[SPEC.POS] === hist.length && st[SPEC.FEAT] + 1 <= sync, `position ${st[SPEC.POS]} of ${hist.length}, ${st[SPEC.FEAT] + 1} kept columns, sync ${sync}`);
      const draft: number[] = [], h = [...hist, st[SPEC.LAST]];
      for (let i = 0; i < K; i++) { const t = trunk(h), d = r() < right ? t : (t + 1) % EOS; draft.push(d); h.push(d); }
      const ids = specIdsRef(cfg, st, draft), preds: number[] = [], f = hist.slice();
      for (const t of ids) { f.push(t); preds.push(trunk(f)); } // the verify pass: the argmax after every column
      const fed = [st[SPEC.LAST], ...draft], g = specAcceptRef(cfg, st, preds), k = st[SPEC.K];
      assert(g.commit ? k === K + 1 : g.replayT === k, `gates ${JSON.stringify(g)} for k ${k}`);
      hist.push(...fed.slice(0, k));
    }
    const got = specReadBatch(cfg, st, 2); out.push(...got.tokens);
  }
  return { out: out.slice(0, n), ks };
}

export async function main(): Promise<number> {
  console.log('fast-verify-mtp');
  const plain = (p: number[], n: number) => { const h = p.slice(), o: number[] = []; for (let i = 0; i < n; i++) { const t = trunk(h); o.push(t); h.push(t); } return o; };
  check('K = 1, 2, 3, 4 with rollback: every acceptance level gives the plain greedy tokens', () => {
    for (const K of [1, 2, 3, 4]) for (const right of [0, 0.4, 0.8, 1]) for (let s = 1; s <= 6; s++) {
      const p = [s, 7, 3 * s, 11], d = decode(p, 90, right, () => K, K + 1, s * 7919);
      assert(JSON.stringify(d.out) === JSON.stringify(plain(p, 90)), `K ${K} right ${right} seed ${s}`);
    }
  });
  check('K changing between batches: same tokens, and the widest sync pass covers the kept columns of the batch before', () => {
    for (let s = 1; s <= 40; s++) {
      const r = rng(s * 104729), p = [s, 2, 5], d = decode(p, 120, 0.7, () => 1 + Math.floor(r() * MTP_AUTO_MAX), MTP_AUTO_MAX + 1, s);
      assert(d.ks.size > 1 && JSON.stringify(d.out) === JSON.stringify(plain(p, 120)), `seed ${s}`);
    }
    let caught = false; try { let b = 0; decode([1, 2, 3], 60, 1, () => (b++ % 2 ? 1 : 3), 2, 5); } catch (e) { caught = /sync 2/.test((e as Error).message); }
    assert(caught, 'a K + 1 = 2 column sync after a K = 3 batch would miss rows');
  });
  check('sync positions: slots follow the sync width, the kept column stays at pos - 1, draft step s at row pos + s - 1', () => {
    for (const K of [1, 2, 3]) {
      const w = mtpPosWgsl(K, SPEC.POS, SPEC.FEAT, true, 4);
      assert(/dyn\[2u\] = p0;/.test(w) && /dyn\[66u\] = pos - 1u;/.test(w), 'prologue and kept column');
      for (let s = 1; s < K; s++) for (const slot of [4 + 2 * s - 1, 4 + 2 * s]) assert(w.includes(`dyn[${slot * 64 + 2}u] = pos + ${s - 1}u;`), `K ${K} step ${s}`);
    }
    assert(mtpPosWgsl(2, 0, 4, true) === mtpPosWgsl(2, 0, 4, true, 3), 'default width is K + 1');
  });
  check('automatic draft count: K 1 on prose-like, 3 on JSON-like acceptance, recovers after a bad stretch, within 2% of the best fixed K', () => {
    const run = (ps: number[], n: number, seed: number, a = new MtpAutoDraft()) => {
      const r = rng(seed), hist = [0, 0, 0, 0]; let tok = 0, cost = 0;
      for (let i = 0; i < n; i++) { const K = a.next(); let k = 0; while (k < K && r() < ps[k]) k++; a.record(K, k); hist[K]++; tok += k + 1; cost += MTP_ROUND_COST[K - 1]; }
      return { hist, rate: tok / cost, a };
    };
    const fixed = (ps: number[]) => Math.max(...MTP_ROUND_COST.map((c, K) => { let e = 1, p = 1; for (let i = 0; i <= K; i++) { p *= ps[i]; e += p; } return e / c; }));
    assert(MTP_ROUND_COST.length === MTP_AUTO_MAX && new MtpAutoDraft().next() === 2, 'starts at K = 2');
    const prose = run([0.6, 0.5, 0.45], 4000, 11), json = run([0.98, 0.95, 0.93], 4000, 12);
    assert(prose.hist[1] > 3000 && json.hist[3] > 3400, `prose ${prose.hist} json ${json.hist}`);
    for (const ps of [[0.6, 0.5, 0.45], [0.85, 0.77, 0.7], [0.98, 0.95, 0.93]]) assert(run(ps, 20000, 5).rate > 0.98 * fixed(ps), `rate for ${ps}`);
    assert(run([0.98, 0.95, 0.93], 60, 9, prose.a).hist[3] > 20, 'climbs back');
  });
  check('per-device MTP profile: K = 2 (auto 1..3) on Apple M1 / general GPUs, K = 2 (auto 1..4) on NVIDIA calibrated on RTX 5070, explicit K = 4 still works', () => {
    const m1 = mtpDeviceProfile('apple', 'apple m1');
    const nv = mtpDeviceProfile('nvidia', 'nvidia geforce rtx 5070');
    const fallback = mtpDeviceProfile('', '');
    assert(m1.defaultDraft === 2 && m1.maxAuto === MTP_AUTO_MAX && m1.roundCost === MTP_ROUND_COST, 'Apple M1 profile');
    assert(nv.defaultDraft === 2 && nv.maxAuto === MTP_AUTO_MAX_NVIDIA && nv.maxAuto === 4 && nv.roundCost === MTP_ROUND_COST_NVIDIA, 'NVIDIA calibrated RTX 5070 profile');
    assert(fallback.defaultDraft === 2 && fallback.maxAuto === 3, 'default profile');
    assert(new MtpAutoDraft(nv.roundCost, 0.92, 4, nv.defaultDraft).next() === 2, 'NVIDIA auto starts at K = 2');
    assert(new MtpAutoDraft(m1.roundCost, 0.92, 4, m1.defaultDraft).next() === 2, 'M1 auto starts at K = 2');
  });
  check('E1 regression: posUpper reclaims rejected draft budget across all 4 audit tight-context requests (M1 auto, NVIDIA auto, explicit K = 4)', () => {
    const runTight = (promptLen: number, maxNew: number, maxCtx: number, accProbs: number[], mode: 'm1' | 'nvidia' | 'k4') => {
      const r = rng(promptLen * 31 + maxNew * 17 + maxCtx);
      const prof = mode === 'nvidia' ? mtpDeviceProfile('nvidia', 'rtx 5070') : mtpDeviceProfile('apple', 'm1');
      const auto = mode === 'k4' ? null : new MtpAutoDraft(prof.roundCost, 0.92, 4, prof.defaultDraft);
      const wide = mode === 'k4' ? 5 : prof.maxAuto + 1;
      const gB = 2, depth = 2;
      let pos = promptLen, posUpper = promptLen, outLen = 1, expectTok = 0, liveRounds = 0, maxPeakUpper = posUpper;
      const pending: Array<{ R: number; K: number; C: number; expect: number }> = [];
      const perRound = () => (liveRounds ? Math.max(1, outLen / liveRounds) : 1.5);
      const nextR = () => Math.max(1, Math.min(gB, Math.ceil((maxNew - outLen - expectTok) / perRound())));
      const submit = (R: number) => {
        const K = auto ? auto.next() : 4;
        const C = K + 1;
        if (posUpper + R * C + 2 >= maxCtx) throw Error(`context full at out=${outLen}/${maxNew} pos=${pos} posUpper=${posUpper} maxCtx=${maxCtx} mode=${mode}`);
        const expect = R * perRound();
        pending.push({ R, K, C, expect });
        posUpper += R * C; expectTok += expect;
        if (posUpper > maxPeakUpper) maxPeakUpper = posUpper;
      };
      const take = () => {
        const b = pending.shift()!;
        expectTok -= b.expect;
        const pos0 = pos;
        let moved = 0;
        for (let q = 0; q < b.R; q++) {
          let accepted = 0;
          while (accepted < b.K && r() < accProbs[accepted]) accepted++;
          moved += accepted + 1;
          if (auto) auto.record(b.K, accepted);
        }
        pos += moved;
        posUpper -= b.R * b.C - (pos - pos0);
        liveRounds += b.R;
        outLen += moved;
      };
      submit(nextR());
      while (pending.length && outLen < maxNew) {
        if (depth === 2 && pending.length < 2 && maxNew - outLen - expectTok > 0 && posUpper + gB * wide + 2 < maxCtx) submit(nextR());
        take();
        if (outLen >= maxNew) break;
        if (!pending.length) submit(nextR());
      }
      while (pending.length) take();
      assert(posUpper === pos, `posUpper (${posUpper}) must match pos (${pos}) after drain`);
      return { outLen, pos, maxPeakUpper };
    };
    const prose = [0.64, 0.50, 0.45, 0.40];
    const json = [0.95, 0.90, 0.85, 0.80];
    const cases: Array<[number, number, number, number[]]> = [
      [300, 512, 1024, prose],
      [1000, 800, 2048, prose],
      [1500, 512, 2048, prose],
      [1500, 512, 2048, json],
    ];
    for (const mode of ['m1', 'nvidia', 'k4'] as const) {
      for (const [p, n, ctx, probs] of cases) {
        const res = runTight(p, n, ctx, probs, mode);
        assert(res.outLen >= n, `${mode} ${p}+${n}@${ctx}: finished only ${res.outLen}`);
      }
    }
  });
  check('engine wiring: explicit draft stays fixed, K changes between batches, posUpper reclaimed, no EOS deltaPos drop', () => {
    const src = fs.readFileSync(path.join(process.env.SDK_TEST_DIR ?? '.', '../../src/decoder/engine.ts'), 'utf8');
    assert(/const mtpAuto = mtpK !== null && o\.draft === undefined;/.test(src), 'auto only without a draft count');
    assert(/if \(auto\) g = gs\[auto\.next\(\) - 1\];/.test(src) && /prev\.spec, 0, g\.spec, 0, SPEC\.OUTN \* 4\)/.test(src) && /prev\.spec, SPEC\.EOS \* 4, g\.spec, SPEC\.EOS \* 4, 4\)/.test(src), 'copies');
    assert(/posUpper -= b\.R \* C - \(r\.pos - pos0\);/.test(src), 'E1 posUpper reclaim wired in take()');
    assert(/mtpDeviceProfile\(this\.adapterInfo\.vendor, this\.adapterInfo\.device\)/.test(src), 'per-device K profile wired');
    assert(!/if \(noopTotal >= 2\) this\.deltaPos = -1;/.test(src), 'empty rounds after EOS must not drop deltaPos');
    assert(SPEC.POS < SPEC.OUTN && SPEC.PAR < SPEC.OUTN && SPEC.LAST < SPEC.OUTN && SPEC.FEAT < SPEC.OUTN, 'the first copy holds position, parity, last token and kept column');
  });

  await checkAsync('deferMtp early-stop & lifecycle: token-0 break/return/json, maxNewTokens 1, EOS, token-1 overshoot, abort, reuse, saveCurrentPrefix, importPrefix, scoreHead, generateMany', async () => {
    const gAny = globalThis as any;
    if (!gAny.GPUBufferUsage) gAny.GPUBufferUsage = { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
    if (!gAny.GPUMapMode) gAny.GPUMapMode = { READ: 1, WRITE: 2 };
    const mkBuf = (size = 64) => ({ size, destroy() {}, mapAsync: async () => {}, getMappedRange: () => new ArrayBuffer(size), unmap() {} });
    const makeMockMtpEngine = (opts: { token0?: number; batchReply?: number[][]; prefillFail?: boolean; eos?: number; decodeMap?: Record<number, string> } = {}) => {
      const e: any = Object.create(Qwen3Engine.prototype);
      const token0 = opts.token0 ?? 10;
      const eos = opts.eos ?? 99;
      const batches = (opts.batchReply ?? [[20, 21], [22, 23]]).map((b) => b.slice());
      let mtpEndCalls = 0, specSubmits = 0, mtpSnapRestores = 0, batchIdx = 0, gpuPos = -1;
      const slots = new Map<number, { tokens: number[]; slotId: number }>();
      let nextSlot = 1;
      const encOf = (label = '') => ({
        label,
        copyBufferToBuffer() {},
        beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
        finish() { return { label }; },
      });
      e.disposed = false; e.lost = null; e.generating = false;
      e.cfg = { hidden: 16, intermediate: 32, layers: 2, heads: 2, kvHeads: 1, headDim: 8, vocab: 128, eps: 1e-6, hybrid: { deltaHeads: 1, keyHeads: 1, layerTypes: ['delta', 'attn'] } };
      e.hl = [
        { kind: 'delta', S: mkBuf(64), conv: [mkBuf(64), mkBuf(64)] },
        { kind: 'attn', k: mkBuf(1024), v: mkBuf(1024) },
      ];
      e.opts = { prefillChunk: 512 };
      e.adapterInfo = { vendor: 'apple', device: 'm1', tier: 'fast-sg32-f16', architecture: '', description: '' };
      e.reduce = 'subgroup'; e.hasF16 = true; e.maxContext = 256; e.attnChunk = 16; e.maxCols = 16;
      e.pos = 0; e.deltaPos = 0; e.deltaZero = true; e.convPar = 0; e.ropeOff = 0; e.uniUsed = 0;
      e.cached = []; e.activeLora = null; e.loras = new Map(); e.ggml = new Map([[{}, { kind: 'mat', m: { type: 12 } }]]);
      e.vmax = 16; e.mtpAccGate = new Map();
      e.mtpTrack = new MtpRowTracker(); e.mtpFill = null; e.pendingMtp = null; e.pendingDelta = null;
      e.mtpSnaps = new Map(); e.deltaSnaps = new Map();
      e.featBuf = mkBuf(256); e.bufs = { ids: mkBuf(64), proj: mkBuf(4096), x: mkBuf(4096), x16: mkBuf(4096) };
      e.vram = { add() {}, sub() {} }; e.prefixMinTokens = 2;
      e.mtp = { k: mkBuf(1024), v: mkBuf(1024), promptTok: mkBuf(1024), tok: mkBuf(64), boundH: mkBuf(64), gguf: { head: 'full', keys: [] } };
      e.mtpDrafter = { ready: Promise.resolve(), setTargetFeature() {}, onOutcome() {} };
      e.tok = {
        eosIds: [eos],
        decode(arr: number[]) { return arr.map((id) => opts.decodeMap?.[id] ?? `t${id}`).join(''); },
        encode(s: string) { return Array.from(s, (_, i) => i + 1); },
      };
      e.device = {
        limits: { maxStorageBufferBindingSize: 1 << 24, maxBufferSize: 1 << 24, minStorageBufferOffsetAlignment: 256 },
        createCommandEncoder: (d?: any) => encOf(d?.label ?? ''),
        createBuffer: (d: any) => mkBuf(d?.size ?? 64),
        queue: {
          writeBuffer() {},
          submit(cmds: any[]) {
            for (const c of cmds) if (c?.label === 'spec-batch') specSubmits++;
          },
          onSubmittedWorkDone: async () => {},
        },
      };
      e.prefixCache = {
        matchPrefix(ids: readonly number[], mo?: any) {
          for (const s of slots.values()) {
            const match = s.tokens.every((t, i) => ids[i] === t);
            if (match && ids.length >= s.tokens.length + (mo?.leaveTokens ?? 0)) return { slotId: s.slotId, reuseTokens: s.tokens.length, wholeSlot: true };
          }
          return null;
        },
        restorePrefix(slotId: number) { const s = slots.get(slotId)!; return { restored: s.tokens.length, tokens: s.tokens.slice() }; },
        slotTokens(slotId: number) { return slots.get(slotId)?.tokens ?? null; },
        slotInfo() { return Array.from(slots.values()).map((s) => ({ slotId: s.slotId })); },
        savePrefix(tokens: readonly number[]) { const slotId = nextSlot++; slots.set(slotId, { tokens: tokens.slice(), slotId }); return { saved: true, slotId, tokens: tokens.length }; },
        liveSlotIds() { return Array.from(slots.keys()); },
        invalidate(slotId: number) { return slots.delete(slotId); },
        clear() { slots.clear(); },
      };
      e.encodeMtpLayer = () => {};
      e.encodeFeatureCopy = () => {};
      e.encodeDeltaCopy = () => {};
      e.encodeMtpSnapCopy = () => {};
      e.restoreDeltaState = () => {};
      e.resetDeltaState = () => { e.deltaPos = 0; e.deltaZero = true; e.convPar = 0; };
      e.planDeltaSnap = () => null;
      e.savePromptPrefix = () => null;
      e.encodeMtpPromptEnd = () => { mtpEndCalls++; e.mtpFill = null; };
      e.restoreMtpSnap = (slotId: number, n: number, toks: readonly number[]) => {
        if (e.mtpSnaps.has(slotId)) { mtpSnapRestores++; e.mtpTrack.exactTo(toks.slice(0, n)); }
      };
      e.encodePrefill = (enc: any, tail: number[]) => {
        if (e.mtpFill) e.mtpFill.last = { pos0: e.pos, T: tail.length };
        e.pos += tail.length; e.deltaPos = e.pos; e.deltaZero = false;
        return enc;
      };
      e.submitWithRead = () => (opts.prefillFail ? Promise.reject(new Error('prefill fail')) : Promise.resolve(token0));
      e.encodeGresRound = () => {};
      e.mtpFinalSync = () => {};
      e.ensureGres = (_neural: any, K: number) => {
        const cfg: SpecConfig = { C: K + 1, K, vocab: 128, eos: [eos], hidden: 16 };
        const makeRead = () => {
          const buf = new Uint32Array(SPEC.WORDS);
          return {
            size: SPEC.WORDS * 4,
            _words: buf,
            mapAsync: async () => {},
            getMappedRange: () => buf.buffer,
            unmap() {},
            destroy() {},
          };
        };
        return { K, cfg, spec: mkBuf(SPEC.WORDS * 4), dyn: mkBuf(64), attnGrids: [[1]], reads: [makeRead(), makeRead()], readNext: 0 };
      };
      e.mapReadGuarded = async (rb: any) => {
        if (rb._words) {
          if (gpuPos < 0) gpuPos = e.pos;
          const toks = batches[batchIdx++] ?? [eos];
          const w: Uint32Array = rb._words;
          w.fill(0);
          gpuPos += toks.length;
          w[SPEC.POS] = gpuPos;
          w[SPEC.OUTN] = toks.length;
          w[SPEC.EOS] = toks.includes(eos) ? 1 : 0;
          w[SPEC.RK] = toks.length;
          for (let i = 0; i < toks.length; i++) w[SPEC.OUT + i] = toks[i];
        }
      };
      return { e, stats: () => ({ mtpEndCalls, specSubmits, mtpSnapRestores }) };
    };

    const prompt = [1, 2, 3, 4, 5];

    // 1. Stop at token 0 via `break` / `.return()`: deferMtp flushes in finally, prefix reuse stays on MTP, saveCurrentPrefix keeps MTP half
    {
      const { e, stats } = makeMockMtpEngine();
      const got: number[] = [];
      for await (const c of e.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 16 })) { got.push(c.token); break; }
      assert(got.length === 1 && got[0] === 10, 'token 0 yielded');
      assert(stats().mtpEndCalls === 1, `token-0 break must flush deferred MTP fill (got ${stats().mtpEndCalls})`);
      assert(stats().specSubmits === 0, 'token-0 break must not submit speculative batches');
      assert(e.pos === prompt.length && e.deltaPos === prompt.length && e.cached.length === prompt.length, 'live cache matches prompt');
      assert(e.mtpTrack.canReuse([...prompt, 6, 7], prompt.length), 'mtpTrack stays exact for live reuse after token-0 break');

      // saveCurrentPrefix after token-0 break captures the MTP half too
      const saved = e.saveCurrentPrefix({ tag: 't0' });
      assert(saved?.saved && e.mtpSnaps.has(saved.slotId), 'saveCurrentPrefix must save MTP snapshot after token-0 break');

      // Reusing the live prefix on turn 2 stays on MTP without fallback
      const got2: number[] = [];
      for await (const c of e.generateIds([...prompt, 6, 7], { drafter: 'mtp', maxNewTokens: 1 })) got2.push(c.token);
      assert(e.lastMtpInfo?.fallback === null && e.lastMtpInfo?.reusedTokens === prompt.length && e.lastMtpInfo?.boundaryRow === true,
        `turn 2 must reuse MTP boundary cleanly (got ${JSON.stringify(e.lastMtpInfo)})`);

      // Reset live state and restore from saved snapshot -> restores MTP half and stays on MTP
      e.reset();
      assert(!e.mtpTrack.canReuse([...prompt, 6], prompt.length), 'reset() invalidates mtpTrack');
      for await (const _c of e.generateIds([...prompt, 8, 9], { drafter: 'mtp', maxNewTokens: 1 })) { /* drain */ }
      assert(stats().mtpSnapRestores === 1 && e.lastMtpInfo?.fallback === null && e.lastMtpInfo?.reusedTokens === prompt.length,
        'saved prefix snapshot restores MTP half cleanly');
    }

    // 2. Stop at token 0 via jsonClosed (`stopOnJsonComplete: true`)
    {
      const { e, stats } = makeMockMtpEngine({ token0: 42, decodeMap: { 42: '{}' } });
      const got: number[] = [];
      for await (const c of e.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 16, stopOnJsonComplete: true })) got.push(c.token);
      assert(got.length === 1 && e.lastStopReason === 'json', `expected json stop at token 0, got ${e.lastStopReason}`);
      assert(stats().mtpEndCalls === 1 && stats().specSubmits === 0, 'jsonClosed at token 0 flushes deferred MTP with zero spec submits');
      assert(e.mtpTrack.canReuse([...prompt, 6], prompt.length), 'mtpTrack stays exact after token-0 jsonClosed');
    }

    // 3. maxNewTokens: 1 and EOS at token 0 never submit speculative batches and leave MTP state exact
    {
      const { e, stats } = makeMockMtpEngine({ token0: 11 });
      const got: number[] = [];
      for await (const c of e.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 1 })) got.push(c.token);
      assert(got.length === 1 && e.lastStopReason === 'length', 'maxNewTokens 1 stops with length');
      assert(stats().mtpEndCalls === 1 && stats().specSubmits === 0, 'maxNewTokens 1 submits 0 speculative batches and flushes MTP');
      assert(e.pos === prompt.length && e.mtpTrack.canReuse([...prompt, 6], prompt.length), 'maxNewTokens 1 preserves MTP reuse');

      const { e: eEos, stats: sEos } = makeMockMtpEngine({ token0: 99, eos: 99 });
      const gotEos: number[] = [];
      for await (const c of eEos.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 16 })) gotEos.push(c.token);
      assert(gotEos.length === 1 && eEos.lastStopReason === 'eos', 'EOS at token 0 stops with eos');
      assert(sEos().mtpEndCalls === 1 && sEos().specSubmits === 0, 'EOS at token 0 submits 0 speculative batches and flushes MTP');
      assert(eEos.mtpTrack.canReuse([...prompt, 6], prompt.length), 'EOS at token 0 preserves MTP reuse');
    }

    // 4. Stop at token 1 inside gB > 0 with depth-2 overshoot drain: preserves `cached` at `pos` for live reuse & saveCurrentPrefix
    {
      const { e, stats } = makeMockMtpEngine({ token0: 10, batchReply: [[20, 21], [22, 23]] });
      const got: number[] = [];
      for await (const c of e.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 16, gpuResident: 1, gpuResidentDepth: 2 })) {
        got.push(c.token);
        if (got.length === 2) break; // stop at token 1 while second depth-2 batch is in flight
      }
      assert(got.length === 2 && got[0] === 10 && got[1] === 20, 'yielded token 0 and token 1');
      assert(stats().mtpEndCalls === 1 && stats().specSubmits === 2, 'flushed MTP before gB loop and drained queued depth-2 batch');
      // Both batches moved pos by 2 + 2 = 4 (pos = 9); cached must match pos = 9 so live reuse & saveCurrentPrefix stay valid
      assert(e.pos === 9 && e.deltaPos === 9 && e.cached.length === 9, `overshoot must keep cached.length (${e.cached.length}) === pos (${e.pos})`);
      assert(e.mtpTrack.canReuse([...e.cached, 30], e.pos), 'mtpTrack exact up to drained overshoot pos');
      const saved = e.saveCurrentPrefix({ tag: 't1-overshoot' });
      assert(saved?.saved && e.mtpSnaps.has(saved.slotId), 'saveCurrentPrefix succeeds with MTP half after token-1 overshoot');
    }

    // 5. Abort via gen.throw() at token 0 and prefill failure: does NOT flush deferred MTP and invalidates cache + mtpTrack
    {
      const { e, stats } = makeMockMtpEngine();
      const gen = e.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 16 });
      const first = await gen.next();
      assert(!first.done && first.value.token === 10, 'got token 0 before abort');
      let threw = false;
      try { await gen.throw(new Error('user abort')); } catch (err) { threw = /user abort/.test(String(err)); }
      assert(threw, 'gen.throw propagated');
      assert(stats().mtpEndCalls === 0 && stats().specSubmits === 0, 'abort at token 0 must not flush deferred MTP or submit spec batches');
      assert(e.cached.length === 0 && !e.mtpTrack.canReuse([...prompt, 6], prompt.length), 'abort clears cached and invalidates mtpTrack');

      const { e: eFail, stats: sFail } = makeMockMtpEngine({ prefillFail: true });
      let failCaught = false;
      try { for await (const _c of eFail.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 8 })) { /* none */ } } catch { failCaught = true; }
      assert(failCaught && sFail().mtpEndCalls === 0 && !eFail.mtpTrack.canReuse([...prompt, 6], prompt.length), 'prefill error skips deferred MTP and invalidates tracker');
    }

    // 6. importPrefix invalidates mtpTrack cleanly; scoreHead / prefillHidden invalidates mtpTrack and resets live state; generateMany runs cleanly on live prefix after token-0 stop
    {
      const { e } = makeMockMtpEngine();
      for await (const _c of e.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 1 })) { /* populate mtpTrack */ }
      assert(e.mtpTrack.canReuse([...prompt, 6], prompt.length), 'precondition: mtpTrack exact');

      // importPrefix invalidates mtpTrack so imported trunk-only state never claims MTP rows
      e.modelFingerprint = async () => 'fp-test';
      e.kernelBuildHash = async () => 'kb-test';
      const layout = e.prefixStateLayout();
      const payloadBytes = layout.attnLayers.length * 2 * 1 * prompt.length * 8 * 2 + layout.deltaLayers.length * (layout.stateBytes + layout.convBytes);
      const blob = await encodePrefixState(
        { modelFingerprint: 'fp-test', tier: e.tierName, kernelBuildHash: 'kb-test', loraId: null, layout, createdAt: new Date().toISOString() },
        prompt,
        new Uint8Array(payloadBytes),
      );
      await e.importPrefix(blob, { savePrefix: false });
      assert(e.pos === prompt.length && e.deltaPos === prompt.length && !e.mtpTrack.canReuse([...prompt, 6], prompt.length),
        'importPrefix restores trunk state and invalidates mtpTrack');

      // scoreHead / prefillHidden invalidates mtpTrack cleanly
      for await (const _c of e.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 1 })) { /* repopulate mtpTrack */ }
      assert(e.mtpTrack.canReuse([...prompt, 6], prompt.length), 'repopulated mtpTrack');
      e.encodePrefillHybrid = (enc: any) => enc;
      e.releaseStaging = () => {};
      e.tapBufs = { taps: mkBuf(256), read: { size: 256, mapAsync: async () => {}, getMappedRange: () => new Float32Array(16).fill(0.25).buffer, unmap() {} } };
      const scores = await e.scoreHead(prompt, { layer: 1, norm: 'none', eps: 1e-6, dim: 16, outputs: ['ok'], weight: new Float32Array(16).fill(1), bias: new Float32Array([0]) });
      assert(Number.isFinite(scores.ok) && !e.mtpTrack.canReuse([...prompt, 6], prompt.length) && e.pos === 0,
        'scoreHead returns finite score, resets live state, and invalidates mtpTrack');

      // generateMany after token-0 stop reuses live prefix cleanly without crashing or leaving generating=true
      for await (const _c of e.generateIds(prompt, { drafter: 'mtp', maxNewTokens: 1 })) { /* live prompt with mtpTrack */ }
      assert(e.mtpTrack.canReuse([...prompt, 6], prompt.length), 'mtpTrack exact before generateMany');
      e.ensureStreams = () => ({ n: 1, ctx: 64, first: mkBuf(64), fork: mkBuf(64), reads: [mkBuf(64)], readNext: 0, owned: [], uni: [] });
      e.forkPlan = () => ({ packs: [], solo: [0] });
      e.encodeStreamSave = () => {};
      e.gmRec = new Map();
      e.device.createBuffer = (d: any) => {
        const b = new Uint32Array(Math.max(16, (d?.size ?? 64) / 4));
        b[0] = 99; // EOS on stream 0 first token
        return { size: b.byteLength, mapAsync: async () => {}, getMappedRange: () => b.buffer, unmap() {}, destroy() {} };
      };
      const gmRes = await e.generateMany(prompt, [{ suffix: [7], maxNewTokens: 1 }]);
      assert(gmRes.metrics.prefixSource[''] === 'live' && gmRes.streams.length === 1 && gmRes.streams[0].tokens[0] === 99 && !e.generating,
        'generateMany reuses live prefix after token-0 MTP stop cleanly');
    }
  });
  console.log(`${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
