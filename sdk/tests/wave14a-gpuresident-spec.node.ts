// SPDX-License-Identifier: Apache-2.0
// Offline tests for Wave 14A, GPU-resident speculation (src/decoder/kernels/specResident.ts and the engine's GPU-resident loop).
// specAcceptRef / specIdsRef are the word-for-word CPU mirror of the spec-accept / spec-ids WGSL. Here they drive the DeltaNet CPU oracle
// (src/decoder/kernels/deltanet.ts) through whole batches exactly as the engine records them: round r of a batch runs with conv parity
// par0 ^ (r & 1); the verify pass reads ring[par], writes ring[par ^ 1] and puts its final state in a side buffer; then the gates spec-accept
// wrote decide: commit flag -> copy the side state in; T = k -> replay the first k saved rows in place; neither -> nothing (a round after an
// end token, which still runs its verify pass). Every accept length k = 1..C (j = 0..K matched drafts), every C = 2..5, batches of B = 1, 2,
// 4, 8 rounds, and an end token mid batch must leave the state, the live ring and every kept column's output bit-identical to plain
// single-token decoding. The GPU side (the same kernels) is checked live on the M1: docs/GPU_RESIDENT_SPECULATION.md.
import { deltaPrepRef, deltaRecSeqRef, deltaTestWeights, deltaTestProj, deltaProjStride, deltaConvCh, deltaStateWords, type DeltaState } from '../../src/decoder/kernels/deltanet';
import { SPEC, specAcceptRef, specIdsRef, specReadBatch, specBeginWgsl, specIdsWgsl, specAcceptWgsl, specCommitWgsl, specSlots, type SpecConfig } from '../../src/decoder/kernels/specResident';

let failed = 0, passed = 0;
function check(name: string, fn: () => void): void {
  try { fn(); passed += 1; console.log(`PASS  ${name}`); } catch (e) { failed += 1; console.error(`FAIL  ${name}: ${e instanceof Error ? e.message : String(e)}`); }
}
function assert(c: unknown, m: string): asserts c { if (!c) throw new Error(m); }
const same = (a: Float32Array, b: Float32Array) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));

const H = 2, PS = deltaProjStride(H), CH = deltaConvCh(H);
const W = deltaTestWeights(H, 3);
const VOCAB = 1000, EOS = 999;
const cfgOf = (K: number): SpecConfig => ({ C: K + 1, K, vocab: VOCAB, eos: [EOS, 998], hidden: 64 });

interface Live { S: Float32Array; ring: [Float32Array, Float32Array]; par: number }
const newLive = (): Live => ({ S: new Float32Array(deltaStateWords(H)), ring: [new Float32Array(3 * CH), new Float32Array(3 * CH)], par: 0 });
const cloneLive = (l: Live): Live => ({ S: l.S.slice(), ring: [l.ring[0].slice(), l.ring[1].slice()], par: l.par });

/** One pass of T columns: prep reads ring[par] (never written) and writes ring[par ^ 1]; the recurrence updates S in place. */
function pass(l: Live, proj: Float32Array, T: number, par: number): Float32Array {
  const st: DeltaState = { S: l.S, conv: l.ring[par].slice() };
  const { cv, gb } = deltaPrepRef(proj, T, H, W, st);
  l.ring[par ^ 1] = st.conv;
  return deltaRecSeqRef(cv, gb, T, H, st);
}

/** The plain decoding reference: one column per step, parity flips every step. Returns each step's output. */
function steps(l: Live, rows: Float32Array, from: number, n: number): Float32Array[] {
  const outs: Float32Array[] = [];
  for (let t = from; t < from + n; t++) { outs.push(pass(l, rows.subarray(t * PS, (t + 1) * PS), 1, l.par)); l.par ^= 1; }
  return outs;
}

/** Deterministic PRNG. */
function rng(seed: number) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 2 ** 32; }; }

/**
 * Run one GPU-resident batch of R rounds on the oracle, the engine's way. `tokens[p]` is the true greedy token at position p + 1 (the target's
 * argmax after the token at p); `rows` are the projection rows of the true tokens; `plan[r]` is how many drafts round r gets right (0..K).
 * A wrong draft feeds a garbage row (and its column predicts garbage). Returns the per-round kept outputs and the final control block.
 */
function batch(cfg: SpecConfig, l: Live, st: Uint32Array, tokens: number[], rows: Float32Array, plan: number[], garbage: () => Float32Array) {
  const { C, K } = cfg;
  const par0 = l.par;
  st[SPEC.OUTN] = 0; st[SPEC.ROUND] = 0;
  const kept: Float32Array[][] = [];
  for (let r = 0; r < plan.length; r++) {
    const par = par0 ^ (r & 1);
    const pos = st[SPEC.POS];
    const j = plan[r];
    // drafter output: right for the first j, then a wrong token (an out-of-vocabulary one every third round), then anything
    const dout: number[] = [];
    for (let i = 0; i < K; i++) dout.push(i < j ? tokens[pos + 1 + i] : i === j ? (r % 3 === 2 ? VOCAB + 5 : (tokens[pos + 1 + i] + 1) % 900) : 7);
    const ids = specIdsRef(cfg, st, dout);
    assert(ids[0] === st[SPEC.LAST] && ids.every((x) => x < VOCAB), 'spec-ids fed an id outside the vocabulary');
    // verify pass: columns 0..j have their true inputs; the rest read garbage
    const proj = new Float32Array(C * PS);
    for (let c = 0; c < C; c++) proj.set(c <= j ? rows.subarray((pos + c) * PS, (pos + c + 1) * PS) : garbage(), c * PS);
    const preds: number[] = [];
    for (let c = 0; c < C; c++) preds.push(c <= j ? tokens[pos + 1 + c] : (tokens[pos + 1 + c] + 3) % 900);
    const side: Live = { S: l.S.slice(), ring: l.ring, par };
    // spec-begin sets VPREP.T = C while live and 0 after EOS, so delta-prep-guard skips writing cout on empty rounds.
    const out = st[SPEC.EOS] === 0 ? pass(side, proj, C, par) : new Float32Array(C * 128 * H);
    const gates = specAcceptRef(cfg, st, preds);
    const k = st[SPEC.ROUNDK + r];
    if (gates.commit) l.S = side.S;
    else if (gates.replayT > 0) pass(l, proj.subarray(0, gates.replayT * PS), gates.replayT, par);
    kept.push(k ? Array.from({ length: k }, (_, c) => out.subarray(c * 128 * H, (c + 1) * 128 * H)) : []);
  }
  return kept;
}

function warm(seed: number, n: number, rows: Float32Array): Live {
  const l = newLive();
  steps(l, rows, 0, n);
  return l;
}

// ---------------------------------------------------------------------------------------------- spec-accept, word for word
check('spec-accept: every j = 0..K for K = 1..4 sets k = j + 1, pos, lastTok, featCol, the out ring, the parity and the gates', () => {
  for (let K = 1; K <= 4; K++) {
    const cfg = cfgOf(K);
    for (let j = 0; j <= K; j++) {
      const st = new Uint32Array(SPEC.WORDS);
      st[SPEC.POS] = 40; st[SPEC.LAST] = 11; st[SPEC.PAR] = 1;
      const truth = [21, 22, 23, 24, 25];
      const dout = truth.slice(0, K).map((t, i) => (i < j ? t : i === j ? t + 100 : 5));
      specIdsRef(cfg, st, dout);
      const g = specAcceptRef(cfg, st, truth.slice(0, K + 1));
      const k = j + 1;
      assert(st[SPEC.K] === k && st[SPEC.ROUNDK] === k, `K ${K} j ${j}: k ${st[SPEC.K]}`);
      assert(st[SPEC.POS] === 40 + k && st[SPEC.LAST] === truth[k - 1] && st[SPEC.FEAT] === k - 1, `K ${K} j ${j}: pos / last / feat`);
      assert(st[SPEC.OUTN] === k && truth.slice(0, k).every((t, i) => st[SPEC.OUT + i] === t), `K ${K} j ${j}: out ring`);
      assert(st[SPEC.PAR] === 0 && st[SPEC.ROUND] === 1 && st[SPEC.EOS] === 0, `K ${K} j ${j}: parity / round / end`);
      assert(g.commit === (k === K + 1) && g.replayT === (k === K + 1 ? 0 : k), `K ${K} j ${j}: gates ${JSON.stringify(g)}`);
    }
  }
});

check('spec-ids: a draft outside the vocabulary is fed as id 0 but kept raw, so it is never accepted, even when the target predicts 0', () => {
  const cfg = cfgOf(2), st = new Uint32Array(SPEC.WORDS);
  st[SPEC.LAST] = 9;
  const ids = specIdsRef(cfg, st, [VOCAB + 7, 4]);
  assert(ids[0] === 9 && ids[1] === 0 && ids[2] === 4 && st[SPEC.DRAFT] === VOCAB + 7, `ids ${ids}`);
  specAcceptRef(cfg, st, [0, 4, 4]);
  assert(st[SPEC.K] === 1 && st[SPEC.OUT] === 0, 'an out-of-vocabulary draft was accepted');
});

check('spec-accept: an end token mid round keeps the whole round (the state holds it), flags the end, and later rounds do nothing', () => {
  const cfg = cfgOf(3), st = new Uint32Array(SPEC.WORDS);
  st[SPEC.POS] = 10; st[SPEC.LAST] = 1;
  specIdsRef(cfg, st, [2, EOS, 4]);
  specAcceptRef(cfg, st, [2, EOS, 4, 6]); // j = 3 drafts match: k = 4, the end token is the 2nd
  assert(st[SPEC.EOS] === 1 && st[SPEC.POS] === 14 && st[SPEC.OUTN] === 4, 'end round');
  const before = st.slice();
  specIdsRef(cfg, st, [8, 8, 8]);
  const g = specAcceptRef(cfg, st, [8, 8, 8, 8]);
  assert(!g.commit && g.replayT === 0 && st[SPEC.ROUNDK + 1] === 0, 'a round after the end token must do nothing');
  for (const w of [SPEC.POS, SPEC.LAST, SPEC.FEAT, SPEC.OUTN, SPEC.K, SPEC.PAR]) assert(st[w] === before[w], `word ${w} changed after the end`);
  assert(st[SPEC.EOS] === 2, 'first no-op round marks EOS = 2 so later rounds leave MTP boundary and KV rows untouched');
  const r = specReadBatch(cfg, st, 2);
  assert(JSON.stringify(r.tokens) === JSON.stringify([2, EOS]) && r.all.length === 4 && r.live === 1 && r.noop === 1 && r.eos && r.pos === 14, JSON.stringify(r));
});

// ---------------------------------------------------------------------------------------------- whole batches on the DeltaNet oracle
for (const K of [1, 2, 3, 4]) {
  check(`oracle: C = ${K + 1}, every accept length k = 1..${K + 1}, batches of 1, 2, 4, 8 rounds: state, ring and kept outputs = plain decoding`, () => {
    const cfg = cfgOf(K);
    const N = 400, rows = deltaTestProj(N, H, 100 + K);
    const tokens = Array.from({ length: N + 8 }, (_, i) => 10 + ((i * 37) % 800));
    const g = rng(K);
    const garbage = () => { const r = new Float32Array(PS); for (let i = 0; i < PS; i++) r[i] = (g() - 0.5) * 4; return r; };
    for (const B of [1, 2, 4, 8]) {
      for (let k0 = 0; k0 <= K; k0++) {
        // every round accepts k0 drafts, then a mixed plan
        for (const mixed of [false, true]) {
          const warmN = 5 + B + k0;
          const l = warm(0, warmN, rows), ref = cloneLive(l);
          // rows 0..warmN - 1 are consumed; the next round feeds the true token at position `start` (its row) and drafts after it
          const start = warmN;
          const st = new Uint32Array(SPEC.WORDS);
          st[SPEC.POS] = start; st[SPEC.LAST] = tokens[start];
          const plan = Array.from({ length: B }, (_, r) => (mixed ? (r * 7 + k0) % (K + 1) : k0));
          const kept = batch(cfg, l, st, tokens, rows, plan, garbage);
          const fed = st[SPEC.POS] - start;
          assert(fed === plan.reduce((a, j) => a + j + 1, 0), `B ${B} k0 ${k0}: fed ${fed}`);
          const refOut = steps(ref, rows, start, fed);
          assert(same(l.S, ref.S), `B ${B} k0 ${k0} mixed ${mixed}: state differs from plain decoding`);
          // The live ring after a batch is ring[par0 ^ (rounds & 1)] (every round flips once, whatever k); plain decoding flips per token.
          const livePar = l.par ^ (B & 1);
          assert(same(l.ring[livePar], ref.ring[ref.par]), `B ${B} k0 ${k0} mixed ${mixed}: live conv ring differs`);
          const flat = kept.flat();
          assert(flat.length === fed && flat.every((o, i) => same(o, refOut[i])), `B ${B} k0 ${k0} mixed ${mixed}: a kept column's output differs`);
        }
      }
    }
  });
}

check('oracle: an end token mid batch; 1, 2, or 3+ no-op rounds after it leave BOTH state and live conv ring bit-identical to plain decoding', () => {
  const K = 2, cfg = cfgOf(K);
  const N = 200, rows = deltaTestProj(N, H, 77);
  const tokens = Array.from({ length: N + 8 }, (_, i) => 10 + ((i * 13) % 800));
  const g = rng(5);
  const garbage = () => { const r = new Float32Array(PS); for (let i = 0; i < PS; i++) r[i] = (g() - 0.5) * 4; return r; };
  for (const tail of [1, 2, 3, 5]) {
    const start = 9;
    tokens[start + 3] = EOS; // round 1 (k = 2 at pos 11) predicts the end token at its 2nd column
    const l = warm(0, start, rows), ref = cloneLive(l);
    const st = new Uint32Array(SPEC.WORDS);
    st[SPEC.POS] = start; st[SPEC.LAST] = tokens[start];
    const plan = [1, 1, ...new Array(tail).fill(2)];
    const kept = batch(cfg, l, st, tokens, rows, plan, garbage);
    const r = specReadBatch(cfg, st, plan.length);
    assert(r.eos && r.live === 2 && r.noop === tail && r.tokens[r.tokens.length - 1] === EOS, JSON.stringify(r));
    const fed = st[SPEC.POS] - start;
    assert(fed === 4, `fed ${fed}`);
    steps(ref, rows, start, fed);
    assert(same(l.S, ref.S), `tail ${tail}: the state changed after the end token`);
    const livePar = l.par ^ (r.live & 1);
    const ringOk = same(l.ring[livePar], ref.ring[ref.par]);
    assert(ringOk, `tail ${tail}: empty rounds after EOS must leave the live conv ring intact`);
    assert(kept.flat().length === 4, 'kept columns');
    tokens[start + 3] = 10 + (((start + 3) * 13) % 800);
  }
});

check('WGSL builds: the kernels name their bindings, constants and gate slots as the engine binds them', () => {
  const cfg = cfgOf(2), sl = specSlots(3);
  const b = specBeginWgsl(cfg), i = specIdsWgsl(cfg), a = specAcceptWgsl(cfg), c = specCommitWgsl(65536);
  assert((b.match(/@binding\(/g) ?? []).length === 6 && (i.match(/@binding\(/g) ?? []).length === 3 && (a.match(/@binding\(/g) ?? []).length === 3 && (c.match(/@binding\(/g) ?? []).length === 3, 'binding counts');
  assert(a.includes(`dyn[${sl.COMMIT * 64}u] = commit`) && a.includes(`dyn[${sl.PREP * 64}u] = t`) && a.includes(`dyn[${sl.REC * 64}u] = t`), 'gate slots');
  assert(a.includes('t == 999u || t == 998u') && i.includes('d >= 1000u'), 'end ids and vocabulary');
  assert(b.includes(`dyn[${sl.PRO * 64 + 2}u] = pos`) && b.includes(`dyn[${sl.VPREP * 64}u] = select(3u, 0u, st[6] != 0u)`) && b.includes('st[6] < 2u') && b.includes('hid[i] = feat[st[4] * 64u + i]'), 'position slots, VPREP EOS guard, and feature select');
  let threw = false; try { specAcceptWgsl({ ...cfg, C: 4 }); } catch { threw = true; }
  assert(threw, 'C must be K + 1');
});

/** run-node.mjs entry: the checks above ran on import. */
export async function main(): Promise<number> {
  console.log(`\n${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
