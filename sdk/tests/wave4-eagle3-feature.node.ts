// SPDX-License-Identifier: Apache-2.0
// Wave 4 EAGLE-3 wiring tests: the speculative loop hands a neural drafter the right row of the
// target's final-norm output before every propose, a drafter receives it through setTargetFeature,
// and (when the trained artifact is on disk) the shipped drafter.eagl1 decodes with the config the
// Colab receipt names. No weights, no GPU, no network: pure Node.
//   node sdk/tests/run-node.mjs wave4-eagle3-feature
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import { runSpeculativeLoop, type Drafter } from '../../src/draft';
import { decodeEagleModel, eagleEmbedByTarget, eagleEmbedRow, eagleTargetToDraft } from '../../src/neuralDraft';

type Result = { name: string; ok: boolean; detail: string };
const results: Result[] = [];
const info: string[] = [];
async function test(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); results.push({ name, ok: true, detail: '' }); } catch (e) {
    results.push({ name, ok: false, detail: e instanceof Error ? e.message : String(e) });
  }
}
function assert(cond: unknown, message: string): asserts cond {
  if (!cond) throw new Error(message);
}
function eq<T>(a: T, b: T, message: string): void {
  if (JSON.stringify(a) !== JSON.stringify(b)) throw new Error(`${message}: ${JSON.stringify(a)} !== ${JSON.stringify(b)}`);
}

// A scripted "model": the greedy token after position p is script[p]. verify answers exactly that.
const script = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29];
const answerAfter = (inputPos: number): number => script[inputPos]!;

interface Calls { rows: number[]; events: string[] }

function run(drafts: (number[] | null)[], budget: number, calls: Calls, withHook = true) {
  let pass = 0;
  const drafter: Drafter = {
    name: 'scripted',
    propose(_tokens, want) {
      calls.events.push('propose');
      const d = drafts[pass++] ?? [];
      return d === null ? [] : d.slice(0, want);
    },
  };
  return runSpeculativeLoop({
    firstToken: script[0]!,
    maxNewTokens: budget,
    eosIds: new Set<number>(),
    startPosition: 1,
    history: [1, 2, 3],
    maxColumns: 4,
    isAborted: () => false,
    drafter,
    decode: async (_prev, position) => { calls.events.push('decode'); return answerAfter(position); },
    verify: async (tokens, position) => {
      calls.events.push('verify');
      return tokens.map((_t, i) => answerAfter(position + i));
    },
    ...(withHook ? { onFeatureRow: (row: number) => { calls.rows.push(row); calls.events.push(`row${row}`); } } : {}),
  });
}

async function collect(gen: AsyncGenerator<{ token: number }>): Promise<number[]> {
  const out: number[] = [];
  for await (const s of gen) out.push(s.token);
  return out;
}

export async function main(): Promise<number> {
  await test('the feature row is 0 after the prefill, then the accepted count after each pass, before the next propose', async () => {
    const calls: Calls = { rows: [], events: [] };
    // Pass 1 drafts [11, 12, 99]: model answers 11,12,13 after inputs 10,11,12 -> two accepted, third wrong.
    // Pass 2 drafts nothing (plain decode). Pass 3 drafts [15, 16] fully right.
    const ids = await collect(run([[11, 12, 99], null, [15, 16]], 9, calls));
    eq(ids.slice(0, 4), [10, 11, 12, 13], 'greedy ids unchanged by the hook');
    assert(calls.rows[0] === 0, 'row 0 right after the prefill');
    assert(calls.rows[1] === 2, `row after a verify that accepted 2 drafts is 2, got ${calls.rows[1]}`);
    assert(calls.rows[2] === 0, 'row 0 after a plain decode');
    assert(calls.rows[3] === 2, 'row 2 after a fully accepted two token draft');
    // Ordering: every propose is preceded by a row event since the last pass.
    const ev = calls.events;
    for (let i = 0; i < ev.length; i += 1) {
      if (ev[i] === 'propose') assert(ev[i - 1]!.startsWith('row'), `propose at ${i} follows a feature row, got ${ev[i - 1]}`);
    }
  });

  await test('the hook does not change the token stream', async () => {
    const a: Calls = { rows: [], events: [] };
    const b: Calls = { rows: [], events: [] };
    const drafts = [[11, 12, 13], [14, 99], [16, 17, 18]];
    eq(await collect(run(drafts, 12, a, true)), await collect(run(drafts, 12, b, false)), 'ids with and without the hook');
    assert(b.rows.length === 0, 'no hook, no rows');
  });

  await test('a rejected first draft reports row 0 (the verify pass state of its own input)', async () => {
    const calls: Calls = { rows: [], events: [] };
    await collect(run([[99, 98]], 6, calls));
    assert(calls.rows[1] === 0, `a pass that accepted nothing reads row 0, got ${calls.rows[1]}`);
  });

  // Optional: point EAGLE_ARTIFACT at a trained drafter.eagl1 to check it decodes. Skipped when unset.
  const artifact = process.env.EAGLE_ARTIFACT ?? '';
  if (artifact && fs.existsSync(artifact)) {
    await test('the shipped Colab drafter.eagl1 decodes as a 16K hot vocabulary EAGLE-3 chain with f16 scales', () => {
      const bytes = fs.readFileSync(artifact);
      const m = decodeEagleModel(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
      eq({ ...m.config, embedScale: Math.round(m.config.embedScale * 1000) / 1000 }, {
        hiddenSize: 1536, intermediateSize: 2048, vocabSize: 262144, draftVocabSize: 16384, maxDraftSteps: 4,
        groupSize: 128, rmsEps: 1e-6, hasFcFusion: true, activation: 'silu', embedScale: 39.192,
      }, 'config');
      assert(m.kind === 'eagle' && !!m.mlpNorm && !!m.outNorm && !!m.embed && !!m.draftToTarget, 'every optional tensor is present');
      assert(!eagleEmbedByTarget(m), 'embed is indexed by hot vocabulary index through draft_to_target');
      // Round trip: every kept id maps to its own row, and an id outside the hot set reads row 0.
      const inv = eagleTargetToDraft(m);
      for (const i of [0, 1, 5, 16383]) assert(eagleEmbedRow(m, m.draftToTarget![i]!, inv) === i, `kept row ${i} round trips`);
      let outside = 0;
      while (inv.has(outside)) outside += 1;
      assert(eagleEmbedRow(m, outside, inv) === 0, 'an out of vocabulary token reads the fallback row 0');
      info.push(`artifact sha256 ${createHash('sha256').update(bytes).digest('hex').slice(0, 16)} bytes ${bytes.length}`);
    });
  } else {
    info.push(`SKIPPED artifact test: ${artifact} not present (set EAGLE_ARTIFACT)`);
  }

  const failed = results.filter((r) => !r.ok);
  for (const r of results) console.log(`${r.ok ? 'PASS' : 'FAIL'}  ${r.name}${r.ok ? '' : `\n      ${r.detail}`}`);
  if (info.length > 0) {
    console.log('\nmeasured:');
    for (const line of info) console.log(`  ${line}`);
  }
  console.log(`\n${results.length - failed.length}/${results.length} passed`);
  return failed.length === 0 ? 0 : 1;
}
