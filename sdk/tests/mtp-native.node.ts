// SPDX-License-Identifier: Apache-2.0
// Offline tests for the native Qwen3.5 MTP drafter (src/decoder/mtpModel.ts): the file format and its validation, the MTP rows a chunked
// prefill fills (every prompt row exactly once, for any prompt length up to 4096 and any snapshot cut), the last-layer tail rule, and the
// tracker that decides which MTP KV rows are exact across reused prefixes (live state, prefix-cache snapshots, mixed drafters). The GPU side
// (same rows, same kernels) is checked live in Chrome: bench/mtp/run.mjs. With MTP_HEAD=<path to mtp-q4-hot16k.safetensors> the real file
// is validated against Qwen3.5-2B's shape too.
import { decodeMtpModel, isMtpSafetensors, mtpExpectedTensors, mtpChunkRows, mtpRowPasses, mtpTailNeeded, MtpRowTracker, MTP_ARCH } from '../../src/decoder/mtpModel';
import { isEagleBinary } from '../../src/neuralDraft';

let failed = 0, passed = 0;
function check(name: string, fn: () => void): void {
  try { fn(); passed += 1; console.log(`PASS  ${name}`); } catch (e) { failed += 1; console.error(`FAIL  ${name}: ${e instanceof Error ? e.message : String(e)}`); }
}
function assert(c: unknown, m: string): asserts c { if (!c) throw new Error(m); }
function throws(fn: () => unknown, re: RegExp, m: string): void {
  try { fn(); } catch (e) { if (re.test(String(e instanceof Error ? e.message : e))) return; throw new Error(`${m}: wrong error ${String(e)}`); }
  throw new Error(`${m}: did not throw`);
}

// A small target: hidden 64, 2 heads of 32 (attnDim 64), kv heads 1 -> qkvRows = 2 * 2 * 32 + 2 * 32 = 192, intermediate 96, vocab 500.
const SHAPE = { hidden: 64, intermediate: 96, qkvRows: 192, attnDim: 64, headDim: 32, vocab: 500 };

/** A safetensors file of the given tensors (filled with a pattern) and metadata. */
function makeFile(tensors: Record<string, { dtype: string; shape: number[] }>, meta: Record<string, string>, hot: Int32Array, tweak?: (h: Record<string, any>) => void): Uint8Array {
  const hdr: Record<string, any> = { __metadata__: meta };
  const parts: Uint8Array[] = [];
  let off = 0;
  const add = (name: string, dtype: string, shape: number[], bytes: Uint8Array) => { hdr[name] = { dtype, shape, data_offsets: [off, off + bytes.byteLength] }; parts.push(bytes); off += bytes.byteLength; };
  for (const [n, t] of Object.entries(tensors)) {
    const el = t.shape.reduce((a, b) => a * b, 1), w = t.dtype === 'F16' ? 2 : 4;
    const b = new Uint8Array(el * w); for (let i = 0; i < b.length; i++) b[i] = (i * 31 + n.length) & 255;
    add(n, t.dtype, t.shape, b);
  }
  add('mtp.hot_rows', 'I32', [hot.length], new Uint8Array(hot.buffer.slice(0)));
  tweak?.(hdr);
  let json = JSON.stringify(hdr);
  while ((8 + json.length) % 8) json += ' ';
  const hj = new TextEncoder().encode(json);
  const out = new Uint8Array(8 + hj.length + off);
  new DataView(out.buffer).setBigUint64(0, BigInt(hj.length), true);
  out.set(hj, 8);
  let p = 8 + hj.length; for (const b of parts) { out.set(b, p); p += b.byteLength; }
  return out;
}
const META = { format: 'purrview-g32', arch: MTP_ARCH, group_size: '32' };
const HOT = Int32Array.from({ length: 64 }, (_, i) => (i * 7) % SHAPE.vocab);
const good = () => makeFile(mtpExpectedTensors(SHAPE), META, HOT);

// ------------------------------------------------------------------------------------ format
check('a valid file decodes, hot rows intact, tensors sliced by offset', () => {
  const m = decodeMtpModel(good(), SHAPE);
  assert(m.hotRows.length === 64 && m.hotRows.every((v, i) => v === HOT[i]), 'hot rows');
  const fc = m.tensor('mtp.fc.qweight');
  assert(fc.byteLength === SHAPE.hidden * (2 * SHAPE.hidden / 8) * 4, `fc bytes ${fc.byteLength}`);
  assert(Object.keys(mtpExpectedTensors(SHAPE)).length === 17, '17 expected tensors (+ hot_rows = 18)');
});
check('isMtpSafetensors: MTP yes; EAGL1 magic, garbage and empty no', () => {
  assert(isMtpSafetensors(good()), 'mtp');
  const eagl = new Uint8Array(64); eagl.set(new TextEncoder().encode('EAGL'), 0);
  assert(!isMtpSafetensors(eagl), 'eagl1 bytes');
  assert(!isMtpSafetensors(new Uint8Array(3)), 'tiny');
  assert(!isMtpSafetensors(makeFile(mtpExpectedTensors(SHAPE), { ...META, arch: 'qwen3_5_text' }, HOT)), 'trunk export');
  assert(!isEagleBinary(good()), 'the MTP file is not an EAGL1 binary');
});
check('wrong arch / format / group size are refused', () => {
  throws(() => decodeMtpModel(makeFile(mtpExpectedTensors(SHAPE), { ...META, arch: 'x' }, HOT), SHAPE), /arch/, 'arch');
  throws(() => decodeMtpModel(makeFile(mtpExpectedTensors(SHAPE), { ...META, format: 'gguf' }, HOT), SHAPE), /format/, 'format');
  throws(() => decodeMtpModel(makeFile(mtpExpectedTensors(SHAPE), { ...META, group_size: '64' }, HOT), SHAPE), /group size/, 'group');
});
check('a missing tensor, a wrong shape and a wrong dtype are refused', () => {
  const t = mtpExpectedTensors(SHAPE);
  const { ['mtp.down.scales']: _drop, ...missing } = t;
  throws(() => decodeMtpModel(makeFile(missing, META, HOT), SHAPE), /missing mtp\.down\.scales/, 'missing');
  throws(() => decodeMtpModel(makeFile({ ...t, 'mtp.fc.qweight': { dtype: 'I32', shape: [64, 4] } }, META, HOT), SHAPE), /mtp\.fc\.qweight/, 'shape');
  throws(() => decodeMtpModel(makeFile({ ...t, 'mtp.norm': { dtype: 'F16', shape: [64] } }, META, HOT), SHAPE), /mtp\.norm/, 'dtype');
});
check('offsets past the file and byte counts that disagree with the shape are refused', () => {
  throws(() => decodeMtpModel(makeFile(mtpExpectedTensors(SHAPE), META, HOT, (h) => { h['mtp.ne'].data_offsets[1] += 1e9; }), SHAPE), /outside the file/, 'offsets');
  throws(() => decodeMtpModel(makeFile(mtpExpectedTensors(SHAPE), META, HOT, (h) => { h['mtp.ne'].shape = [65]; }), SHAPE), /holds/, 'bytes');
});
check('hot rows outside the target vocabulary are refused (a file for another trim)', () => {
  const bad = HOT.slice(); bad[10] = SHAPE.vocab;
  throws(() => decodeMtpModel(makeFile(mtpExpectedTensors(SHAPE), META, bad), SHAPE), /hot row 10/, 'oob');
  const neg = HOT.slice(); neg[0] = -1;
  throws(() => decodeMtpModel(makeFile(mtpExpectedTensors(SHAPE), META, neg), SHAPE), /hot row 0/, 'negative');
});
check('Qwen3.5-2B expected shapes match the shipped export layout', () => {
  const t = mtpExpectedTensors({ hidden: 2048, intermediate: 6144, qkvRows: 5120, attnDim: 2048, headDim: 256 });
  const want: Record<string, number[]> = { 'mtp.fc.qweight': [2048, 512], 'mtp.fc.scales': [2048, 128], 'mtp.qkv.qweight': [5120, 256], 'mtp.o.qweight': [2048, 256],
    'mtp.gate_up.qweight': [12288, 256], 'mtp.down.qweight': [2048, 768], 'mtp.down.scales': [2048, 192], 'mtp.q_norm': [256] };
  for (const [n, s] of Object.entries(want)) assert(JSON.stringify(t[n]!.shape) === JSON.stringify(s), `${n} ${JSON.stringify(t[n]!.shape)}`);
});
// ------------------------------------------------------------------------------------ chunked prefill rows
/** The rows a prompt of P tokens fills when prefilled from position R in chunks of `step` (cut at `snapAt` like encodePrefillHybrid), the
 *  boundary row R-1 recomputed first when R > 0. Returns how many times each row was written, and the tokens each row read (row t: t + 1). */
function simulate(P: number, R: number, step: number, snapAt: number | null): { writes: number[]; tokenOk: boolean; passCols: number[] } {
  const writes = new Array(Math.max(0, P)).fill(0);
  let tokenOk = true;
  const passCols: number[] = [];
  if (R > 0) { writes[R - 1]++; if (R > P - 1) tokenOk = false; }
  let pos = R;
  for (let s = 0; s < P - R;) {
    let e = Math.min(s + step, P - R);
    if (snapAt !== null && pos < snapAt && pos + (e - s) > snapAt) e = s + (snapAt - pos);
    const T = e - s;
    const [from, to] = mtpChunkRows(pos, T, P);
    for (const { p0, C } of mtpRowPasses(from, to, 8)) {
      passCols.push(C);
      for (let c = 0; c < C; c++) { writes[p0 + c]++; if (p0 + c + 1 >= P) tokenOk = false; }
    }
    pos += T; s = e;
  }
  return { writes, tokenOk, passCols };
}
check('every prompt row 0..P-2 is written exactly once, row P-1 never, for P = 1..4096 (512-token chunks)', () => {
  for (const P of [1, 2, 3, 7, 8, 9, 63, 64, 65, 511, 512, 513, 514, 650, 686, 1023, 1024, 1025, 1128, 2566, 4095, 4096]) {
    const { writes, tokenOk, passCols } = simulate(P, 0, 512, null);
    for (let t = 0; t < P - 1; t++) assert(writes[t] === 1, `P=${P}: row ${t} written ${writes[t]} times`);
    if (P >= 1) assert(writes[P - 1] === 0, `P=${P}: row P-1 written`);
    assert(tokenOk, `P=${P}: a row read a token past the prompt`);
    assert(passCols.every((c) => c >= 1 && c <= 8), `P=${P}: a pass outside 1..8 columns`);
  }
});
check('snapshot cuts anywhere (chunk ends at the cut) keep exactly-once coverage', () => {
  for (const P of [600, 1300]) for (const snap of [1, 2, 7, 64, 511, 512, 513, 599, P - 1, P]) {
    const { writes } = simulate(P, 0, 512, snap);
    for (let t = 0; t < P - 1; t++) assert(writes[t] === 1, `P=${P} snap=${snap}: row ${t} x${writes[t]}`);
  }
});
check('a reused prefix of R tokens: row R-1 recomputed once, rows R..P-2 by the suffix chunks, rows below R-1 untouched', () => {
  for (const [P, R] of [[700, 44], [700, 512], [700, 699], [2566, 1300], [20, 1], [600, 599]] as [number, number][]) {
    const { writes, tokenOk } = simulate(P, R, 512, null);
    for (let t = 0; t < R - 1; t++) assert(writes[t] === 0, `P=${P} R=${R}: reused row ${t} rewritten`);
    for (let t = Math.max(0, R - 1); t < P - 1; t++) assert(writes[t] === 1, `P=${P} R=${R}: row ${t} x${writes[t]}`);
    assert(tokenOk, `P=${P} R=${R}: token past the prompt`);
  }
});
check('mtpChunkRows: the final chunk stops at P-2, a one-token final chunk fills nothing', () => {
  assert(JSON.stringify(mtpChunkRows(0, 512, 686)) === '[0,512]', 'first chunk all rows');
  assert(JSON.stringify(mtpChunkRows(512, 174, 686)) === '[512,685]', 'final chunk to P-2');
  const [a, b] = mtpChunkRows(685, 1, 686); assert(a === b, 'one-token final chunk');
});
check('mtpTailNeeded: only a pruned GEMM chunk (T > 1) with an attention last layer needs the tail', () => {
  assert(mtpTailNeeded(512, undefined, true), 'default prune');
  assert(mtpTailNeeded(2, true, true), 'T=2');
  assert(!mtpTailNeeded(1, undefined, true), 'T=1 decode path computes the full last layer');
  assert(!mtpTailNeeded(512, false, true), 'pruneLastLayer false: full GEMM chunk');
  assert(!mtpTailNeeded(512, undefined, false), 'DeltaNet last layer is never pruned');
});

// ------------------------------------------------------------------------------------ which rows are exact
check('tracker: cold start and R = 0 always run; nothing reusable before any MTP prompt', () => {
  const t = new MtpRowTracker();
  assert(t.canReuse([1, 2, 3], 0), 'R=0');
  assert(!t.canReuse([1, 2, 3], 2), 'nothing exact yet');
});
check('tracker: after a prompt fill, a later prompt reusing exactly that prompt runs exact (boundary at P)', () => {
  const t = new MtpRowTracker(); const p = [5, 6, 7, 8, 9];
  t.promptFilled(p);
  assert(t.rows === 4 && t.boundPos === 5, `rows ${t.rows} bound ${t.boundPos}`);
  assert(t.canReuse([5, 6, 7, 8, 9, 10, 11], 5), 'extension of the prompt');
  assert(!t.canReuse([5, 6, 7, 8, 9, 10], 4), 'R below the boundary: H_{R-1} is not kept');
  assert(!t.canReuse([5, 6, 0, 8, 9, 10], 5), 'a different token inside the reused prefix');
});
check('tracker: decode with a reusable live state (synced) moves the boundary to the live end', () => {
  const t = new MtpRowTracker(); const p = [1, 2, 3];
  t.promptFilled(p); t.decodeLost(p); // what generate does before the rounds start
  assert(t.boundPos === -1 && t.rows === 2, 'boundary cleared during the rounds, prompt rows kept');
  t.exactTo([1, 2, 3, 40, 41, 42]);
  assert(t.canReuse([1, 2, 3, 40, 41, 42, 7, 8], 6), 'live reuse of prompt + reply');
  assert(!t.canReuse([1, 2, 3, 40, 41, 42, 7, 8], 3), 'snapshot at the old prompt end without its boundary');
});
check('tracker: decode whose live state is not reusable keeps only the prompt rows, no boundary', () => {
  const t = new MtpRowTracker(); const p = [1, 2, 3, 4];
  t.promptFilled(p); t.decodeLost(p);
  assert(t.rows === 3 && t.boundPos === -1 && !t.canReuse([1, 2, 3, 4, 9], 4), 'no boundary, no reuse');
  const t2 = new MtpRowTracker(); t2.promptFilled([1, 2, 3, 4]); t2.decodeLost([1, 2, 9, 9]);
  assert(t2.rows === 1, `rows exact for a different prompt are cut at the first difference (rows ${t2.rows})`);
  const t3 = new MtpRowTracker(); t3.promptFilled([1, 2]); t3.decodeLost([7, 2]);
  assert(t3.rows === 0 && t3.ids.length === 0, 'first token differs');
});
check('tracker: a restored snapshot with an MTP half is exact; invalidate forgets everything', () => {
  const t = new MtpRowTracker();
  t.exactTo([9, 8, 7, 6]);
  assert(t.canReuse([9, 8, 7, 6, 5], 4), 'snapshot restore');
  t.invalidate();
  assert(!t.canReuse([9, 8, 7, 6, 5], 4) && t.canReuse([9], 0), 'invalidated');
});
check('tracker: multi-turn scenario with mixed drafters never claims a row it did not see computed', () => {
  // A ground truth of what the GPU MTP rows hold: row t = the token pair (ids[t], ids[t+1]) prefix hash it was computed from, plus the boundary.
  type Truth = { rows: string[]; bound: string | null };
  const truth: Truth = { rows: [], bound: null };
  const key = (ids: number[], t: number) => ids.slice(0, t + 2).join(',');
  const t = new MtpRowTracker();
  let rng = 0x9e3779b9; // mulberry32
  const rand = (n: number) => { rng = (rng + 0x6d2b79f5) | 0; let z = Math.imul(rng ^ (rng >>> 15), 1 | rng); z = (z + Math.imul(z ^ (z >>> 7), 61 | z)) ^ z; return (((z ^ (z >>> 14)) >>> 0) % n); };
  let live: number[] = [], exercised = 0, refused = 0;
  for (let step = 0; step < 2000; step++) {
    // Next prompt: extend the live tokens, share a prefix of them, or start fresh.
    const k = rand(3);
    const base = k === 0 ? live.slice() : k === 1 ? live.slice(0, rand(live.length + 1)) : [];
    const prompt = base.concat(Array.from({ length: 1 + rand(6) }, () => 1 + rand(4)));
    let l = 0; while (l < live.length && l < prompt.length - 1 && live[l] === prompt[l]) l++;
    const R = l > 0 && l === live.length && rand(4) > 0 ? l : 0; // live reuse needs the whole live state to match
    const mtp = rand(2) === 0;
    if (mtp) {
      const ok = t.canReuse(prompt, R);
      if (ok && R > 0) {
        exercised++;
        // Every row the request reads below R-1 must really be exact for this prompt, and the boundary must be H_{R-1} of this prompt.
        for (let r = 0; r < R - 1; r++) assert(truth.rows[r] === key(prompt, r), `step ${step}: row ${r} claimed exact but holds ${truth.rows[r]}`);
        assert(truth.bound === prompt.slice(0, R).join(','), `step ${step}: boundary ${truth.bound} is not H_${R - 1}`);
      }
      if (ok) {
        t.invalidate();
        for (let r = Math.max(0, R - 1); r < prompt.length - 1; r++) truth.rows[r] = key(prompt, r);
        truth.bound = prompt.join(',');
        t.promptFilled(prompt);
        const reply = Array.from({ length: 1 + rand(5) }, () => 1 + rand(4));
        const all = prompt.concat(reply);
        t.decodeLost(prompt); truth.bound = 'clobbered';
        // Decode writes rows from P-1 on (true rows for the kept tokens, scratch past them).
        for (let r = prompt.length - 1; r < all.length + 3; r++) truth.rows[r] = 'scratch';
        if (rand(2) === 0) { // reusable live end: final sync writes rows up to the live end, boundary = H_{end-1}
          const end = all.length - 1;
          for (let r = prompt.length - 1; r < end - 1; r++) truth.rows[r] = key(all, r);
          truth.bound = all.slice(0, end).join(',');
          t.exactTo(all.slice(0, end));
          live = all.slice(0, end);
        } else live = [];
      } else { refused++; live = prompt.concat([1]); } // fell back to plain decoding: MTP rows untouched
    } else live = prompt.concat([2, 3]); // plain / EAGL1 request: MTP rows untouched
  }
  assert(exercised >= 20 && refused >= 20, `the scenario exercised ${exercised} exact reuses and ${refused} fallbacks; both should be common`);
});

export async function main(): Promise<number> {
  const real = (globalThis as any).process?.env?.MTP_HEAD as string | undefined;
  if (real) {
    try {
      const fs = await import('node:fs');
      const m = decodeMtpModel(new Uint8Array(fs.readFileSync(real)), { hidden: 2048, intermediate: 6144, qkvRows: 5120, attnDim: 2048, headDim: 256, vocab: 140189 });
      assert(m.hotRows.length === 65536, `hot rows ${m.hotRows.length}`);
      assert(new Set(Array.from(m.hotRows.subarray(0, 16384))).size === 16384, 'the 16K hot prefix has distinct rows');
      passed += 1; console.log('PASS  real mtp-q4-hot16k.safetensors: every tensor matches Qwen3.5-2B, 65,536 hot rows inside the v140k vocabulary, 16K prefix distinct');
    } catch (e) { failed += 1; console.error(`FAIL  real file: ${String(e)}`); }
  } else console.log('SKIP  real file check (set MTP_HEAD to the mtp-q4-hot16k.safetensors path)');
  console.log(`\nmtp-native: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
