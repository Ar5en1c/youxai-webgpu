// SPDX-License-Identifier: Apache-2.0
// Offline tests for Wave 10C, the rewindable Gated DeltaNet verify (src/decoder/engine.ts verifyDraftTokens / encodeDeltaReplay), on the CPU
// oracle of the DeltaNet kernels (src/decoder/kernels/deltanet.ts). The engine's bookkeeping is modelled exactly: two conv rings in ping-pong,
// a verify pass of C columns that reads ring[par] and writes ring[par ^ 1] and whose recurrence writes its final state to a side buffer (the live
// state stays the state before the pass), a commit of that buffer on a full accept, and on a partial accept of k columns a replay of the conv and
// the recurrence for the first k saved projection rows in place (ring[par] again in, ring[par ^ 1] out).
// Every k = 1..C for every C = 2..8 must leave the state, the live ring and every output bit-identical to k single decode steps.
// The GPU side (the same kernels at T = C and T = k) is checked live on the M1: docs/WAVE10C_REWINDABLE_DELTANET_REPORT.md.
import { deltaPrepRef, deltaRecSeqRef, deltaTestWeights, deltaTestProj, deltaProjStride, deltaConvCh, deltaStateWords, type DeltaState } from '../../src/decoder/kernels/deltanet';

let failed = 0, passed = 0;
function check(name: string, fn: () => void): void {
  try { fn(); passed += 1; console.log(`PASS  ${name}`); } catch (e) { failed += 1; console.error(`FAIL  ${name}: ${e instanceof Error ? e.message : String(e)}`); }
}
function assert(c: unknown, m: string): asserts c { if (!c) throw new Error(m); }
const same = (a: Float32Array, b: Float32Array) => a.length === b.length && a.every((v, i) => Object.is(v, b[i]));

const H = 2, PS = deltaProjStride(H), CH = deltaConvCh(H);
const W = deltaTestWeights(H, 3);

/** The engine's live DeltaNet layer: state, two rings, the parity of the live one. */
interface Live { S: Float32Array; ring: [Float32Array, Float32Array]; par: number }
const newLive = (): Live => ({ S: new Float32Array(deltaStateWords(H)), ring: [new Float32Array(3 * CH), new Float32Array(3 * CH)], par: 0 });
const cloneLive = (l: Live): Live => ({ S: l.S.slice(), ring: [l.ring[0].slice(), l.ring[1].slice()], par: l.par });

/** One pass of T columns as encodeHybrid runs it: prep reads ring[par] (never written), writes ring[par ^ 1]; the recurrence updates S in place. */
function pass(l: Live, proj: Float32Array, T: number, par = l.par): Float32Array {
  const st: DeltaState = { S: l.S, conv: l.ring[par].slice() };
  const { cv, gb } = deltaPrepRef(proj, T, H, W, st);
  l.ring[par ^ 1] = st.conv;
  return deltaRecSeqRef(cv, gb, T, H, st);
}

/** k single decode steps from `l` (the C = 1 reference): each step flips the parity. Returns the outputs. */
function steps(l: Live, proj: Float32Array, k: number): Float32Array[] {
  const outs: Float32Array[] = [];
  for (let t = 0; t < k; t++) { outs.push(pass(l, proj.subarray(t * PS, (t + 1) * PS), 1)); l.par ^= 1; }
  return outs;
}

/**
 * A verify pass of C columns as the engine runs it: the recurrence starts from the live state but writes its final state to a side buffer (sOut),
 * so the live state is still the state before the pass. Full accept (k = C) commits sOut; a partial accept replays the first k saved rows in
 * place, reading ring[par] again and writing ring[par ^ 1].
 */
function verify(l: Live, proj: Float32Array, C: number, k: number): Float32Array {
  const par = l.par, live = l.S;
  const side: Live = { S: live.slice(), ring: l.ring, par };
  const out = pass(side, proj, C, par);
  l.par = par ^ 1;
  if (k === C) l.S = side.S;
  else pass(l, proj.subarray(0, k * PS), k, par); // replay in place; its outputs are discarded (the pass already produced them)
  return out;
}

function warm(seed: number, n: number): Live {
  const l = newLive();
  steps(l, deltaTestProj(n, H, seed), n);
  return l;
}

export async function main(_args: string[] = []): Promise<number> {
  check('verify of C columns: column outputs equal C single steps bit for bit (C = 2..8)', () => {
    for (let C = 2; C <= 8; C++) {
      const a = warm(100 + C, 5), b = cloneLive(a), proj = deltaTestProj(C, H, 200 + C);
      const o = verify(a, proj, C, C), ref = steps(b, proj, C);
      for (let t = 0; t < C; t++) assert(same(o.subarray(t * H * 128, (t + 1) * H * 128), ref[t]), `C ${C} column ${t}`);
      assert(same(a.S, b.S), `C ${C} full accept state`);
      assert(same(a.ring[a.par], b.ring[b.par]), `C ${C} full accept live ring`);
    }
  });
  check('rollback to every k = 1..C (C = 2..8): state and live ring equal k single steps bit for bit', () => {
    for (let C = 2; C <= 8; C++) for (let k = 1; k <= C; k++) {
      const a = warm(300 + C * 9 + k, 4), b = cloneLive(a), proj = deltaTestProj(C, H, 400 + C * 9 + k);
      verify(a, proj, C, k); steps(b, proj, k);
      assert(same(a.S, b.S), `C ${C} k ${k}: state differs`);
      assert(same(a.ring[a.par], b.ring[b.par]), `C ${C} k ${k}: live ring differs`);
    }
  });
  check('rollback near the start (fewer than 3 tokens of history in the ring): every k', () => {
    for (let h = 0; h <= 2; h++) for (let C = 2; C <= 8; C++) for (let k = 1; k <= C; k++) {
      const a = h ? warm(500 + h, h) : newLive(), b = cloneLive(a), proj = deltaTestProj(C, H, 600 + h * 100 + C * 9 + k);
      verify(a, proj, C, k); steps(b, proj, k);
      assert(same(a.S, b.S) && same(a.ring[a.par], b.ring[b.par]), `history ${h} C ${C} k ${k}`);
    }
  });
  check('a 120 token stream of verify passes with random accepts equals 120 single steps (outputs, state, ring)', () => {
    let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) >>> 0; return seed / 4294967296; };
    const total = 120, proj = deltaTestProj(total + 8, H, 77);
    const a = warm(9, 3), b = cloneLive(a);
    const ref = steps(b, proj, total);
    let p = 0, passes = 0, rollbacks = 0;
    while (p < total) {
      const C = Math.min(1 + Math.floor(rnd() * 8), total - p + 0);
      const k = Math.max(1, Math.min(C, 1 + Math.floor(rnd() * C)));
      const rows = proj.subarray(p * PS, (p + C) * PS);
      const out = C === 1 ? steps(a, rows, 1)[0] : verify(a, rows, C, k);
      for (let t = 0; t < k; t++) assert(same(out.subarray(t * H * 128, (t + 1) * H * 128), ref[p + t]), `token ${p + t}`);
      p += k; passes++; if (k < C) rollbacks++;
    }
    assert(same(a.S, b.S) && same(a.ring[a.par], b.ring[b.par]), 'end state');
    assert(passes < total && rollbacks > 0, `passes ${passes} rollbacks ${rollbacks}`);
  });
  check('the replay never writes the ring the verify pass read (so it can be read again)', () => {
    const a = warm(11, 6), proj = deltaTestProj(6, H, 12);
    const inRing = a.ring[a.par].slice(), par = a.par;
    verify(a, proj, 6, 2);
    assert(same(a.ring[par], inRing), 'input ring changed');
    assert(a.par === (par ^ 1), 'parity after the pass');
  });
  console.log(`\n${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
