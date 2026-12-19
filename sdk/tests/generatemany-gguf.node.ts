// SPDX-License-Identifier: Apache-2.0
// v0.4 generateMany on GGUF, offline: the per-column adapter plan (lora.ts planLoraColumnGroups), the shared-prefix split, stop strings, the
// field-parallel JSON helpers (generateMany.ts), the multi-stream ("ms") kernel variants (deltanet.ts, attn256.ts) and the stream-slot buffer plan
// (engine.ts generateManyBufferPlan) for the real Ternary-Bonsai-2-2B and -4B shapes under the WebGPU 1.0 floor. Bit-exactness of every stream
// against its single-stream run, throughput and the mixed-adapter batch are gated live in Chrome: scripts/bench-v040-chrome.mjs.
import { planLoraColumnGroups } from '../../src/decoder/lora';
import { findStop, splitSharedPrefix, fieldQuestion, fieldStops, parseFieldValue, assembleFields, checkFields, type FieldSpec } from '../../src/decoder/generateMany';
import { deltaPrepWgsl, deltaRecWgsl, deltaProjStride, MS_MAX_COLS } from '../../src/decoder/kernels/deltanet';
import { attn256PrologueWgsl, attn256DecodeWgsl, attn256MergeWgsl } from '../../src/decoder/kernels/attn256';
import { GGML_GEMV_MAX_C } from '../../src/decoder/gguf/wgsl';
import { generateManyBufferPlan } from '../../src/decoder/engine';
import { WEBGPU_FLOOR_LIMITS } from '../../src/decoder/gguf/rowSplit';
import type { ModelConfig } from '../../src/decoder/config';

let passed = 0, failed = 0;
const assert = (c: unknown, m: string): void => { if (!c) throw new Error(m); };
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.stack ?? e.message : String(e)}`); failed++; }
}
const throws = (fn: () => unknown, re: RegExp, what: string) => { try { fn(); } catch (e) { assert(re.test(String(e)), `${what}: ${String(e)}`); return; } throw Error(`${what}: did not throw`); };

/** The two shapes the live gates run (read from the GGUF headers: hidden, layers, heads, kvHeads, intermediate, DeltaNet heads). */
const shape = (hidden: number, layers: number, heads: number, kvHeads: number, intermediate: number, deltaHeads: number, keyHeads?: number) => ({
  hidden, layers, heads, kvHeads, headDim: 256, intermediate, vocab: 248_320, eps: 1e-6,
  hybrid: { deltaHeads, keyHeads, layerTypes: Array.from({ length: layers }, (_, i) => (i % 4 === 3 ? 'attn' : 'delta')) },
}) as unknown as ModelConfig;
const M2B = shape(2048, 24, 8, 2, 6144, 16);
const B4 = shape(2560, 32, 16, 4, 9216, 32, 16);

const storageBuffers = (w: string) => (w.match(/var<storage/g) ?? []).length;

export async function main(): Promise<number> {
  await check('planLoraColumnGroups: base columns first, then each adapter in first-appearance order, contiguous runs, stable inside a run', () => {
    const p = planLoraColumnGroups(['apply', null, 'dompi', 'apply', undefined, null]);
    assert(p.adapters.join(',') === ',apply,dompi', `adapters ${JSON.stringify(p.adapters)}`);
    assert(p.order.join(',') === '1,4,5,0,3,2', `order ${p.order.join(',')}`);
    assert(JSON.stringify(p.groups) === JSON.stringify([{ loraId: null, index: 0, c0: 0, c1: 3 }, { loraId: 'apply', index: 1, c0: 3, c1: 5 }, { loraId: 'dompi', index: 2, c0: 5, c1: 6 }]), `groups ${JSON.stringify(p.groups)}`);
    assert(p.columnAdapter.join(',') === '0,0,0,1,1,2', 'column adapters');
    // Gate 3's batch: Base, Apply, DOM-PI in request order.
    const g3 = planLoraColumnGroups([null, 'bonsai2_4b_apply_10mod_r32', 'bonsai2_4b_dom_pi_10mod_r32']);
    assert(g3.order.join(',') === '0,1,2' && g3.groups.length === 3, 'mixed batch keeps request order');
    const one = planLoraColumnGroups(Array(8).fill('apply'));
    assert(one.groups.length === 1 && one.groups[0].c0 === 0 && one.groups[0].c1 === 8 && one.adapters.length === 2, 'eight streams of one adapter are one run');
  });

  await check('compaction keeps every adapter run contiguous: dropping finished columns from the plan order never interleaves adapters', () => {
    const ids = ['a', null, 'b', 'a', null, 'b', 'a', null];
    const p = planLoraColumnGroups(ids);
    for (let mask = 0; mask < 256; mask++) {
      const kept = p.order.filter((s) => (mask >> s) & 1);
      const seq = kept.map((s) => ids[s] ?? '');
      const runs = seq.filter((x, i) => i === 0 || x !== seq[i - 1]);
      assert(new Set(runs).size === runs.length, `mask ${mask}: ${seq.join(',')}`);
    }
  });

  await check('splitSharedPrefix: longest common token prefix, every suffix keeps at least one token', () => {
    const r = splitSharedPrefix([[1, 2, 3, 4, 9], [1, 2, 3, 5], [1, 2, 3, 4, 7, 8]]);
    assert(r.prefix.join(',') === '1,2,3' && r.suffixes.map((s) => s.join(',')).join('|') === '4,9|5|4,7,8', JSON.stringify(r));
    const same = splitSharedPrefix([[1, 2, 3], [1, 2, 3]]);
    assert(same.prefix.join(',') === '1,2' && same.suffixes.every((s) => s.join(',') === '3'), 'identical prompts leave their last token');
    const solo = splitSharedPrefix([[5, 6, 7]]);
    assert(solo.prefix.join(',') === '5,6' && solo.suffixes[0].join(',') === '7', 'one prompt');
    const none = splitSharedPrefix([[1, 2], [3, 4]]);
    assert(none.prefix.length === 0, 'nothing shared');
    throws(() => splitSharedPrefix([]), /no prompts/, 'empty list');
    throws(() => splitSharedPrefix([[1], []]), /empty prompt/, 'empty prompt');
  });

  await check('findStop: earliest match over all stop strings, empty strings ignored', () => {
    assert(findStop('Acme Corp\nSenior', ['\n']) === 9, 'newline');
    assert(findStop('a}b,c', [',', '}']) === 1, 'earliest of two');
    assert(findStop('abc', ['']) === -1 && findStop('abc', undefined) === -1 && findStop('abc', []) === -1, 'no stops');
  });

  await check('field helpers: questions per type, newline stop, parsing of string / number / integer / boolean / enum replies, assembly and validation', () => {
    const fields: FieldSpec[] = [
      { key: 'full_name', prompt: "the applicant's full name" },
      { key: 'years_experience', type: 'integer' },
      { key: 'expected_salary', type: 'number' },
      { key: 'requires_sponsorship', type: 'boolean' },
      { key: 'work_mode', type: 'enum', options: ['Remote', 'Hybrid', 'Onsite'] },
      { key: 'linkedin', required: false },
    ];
    checkFields(fields);
    assert(fieldQuestion(fields[0]).includes("the applicant's full name") && fieldQuestion(fields[1]).includes('number only') && fieldQuestion(fields[4]).includes('Remote, Hybrid, Onsite'), 'questions');
    assert(fieldStops({ key: 'x', stop: ['}'] }).join('|') === '\n|}', 'stops');
    assert(parseFieldValue(fields[1], ' 7 years').value === 7, 'integer');
    assert(parseFieldValue(fields[1], '7.5').valid === false, 'integer refuses 7.5');
    assert(parseFieldValue(fields[2], '"$145,000"').value === 145000, 'number with $ and comma');
    assert(parseFieldValue(fields[3], 'Yes, they do').value === true && parseFieldValue(fields[3], 'no').value === false && !parseFieldValue(fields[3], 'maybe').valid, 'boolean');
    assert(parseFieldValue(fields[4], 'remote').value === 'Remote' && !parseFieldValue(fields[4], 'Mars').valid, 'enum');
    assert(parseFieldValue(fields[0], 'full_name: "Kai Lee"').value === 'Kai Lee', 'key prefix and quotes stripped');
    const a = assembleFields(fields, ['Kai Lee', '7', '145000', 'No', 'Hybrid', ''], [3, 1, 2, 1, 1, 1]);
    assert(a.valid && a.object.linkedin === null && a.object.years_experience === 7 && a.json === JSON.stringify(a.object), `assembled ${a.json}`);
    assert(!assembleFields(fields, ['', '7', '1', 'No', 'Hybrid', ''], [1, 1, 1, 1, 1, 1]).valid, 'a required empty field makes the object invalid');
    throws(() => checkFields([{ key: 'a' }, { key: 'a' }]), /duplicate/, 'duplicate keys');
    throws(() => checkFields([{ key: 'm', type: 'enum' }]), /options/, 'enum without options');
    throws(() => checkFields([]), /at least one/, 'no fields');
  });

  await check('multi-stream kernels: column map binding in place, at most 8 storage buffers, and the forms that cannot be multi-stream refuse', () => {
    const cases: [string, string, number][] = [
      ['deltaPrep ms', deltaPrepWgsl(false, true), 8], ['deltaRec ms sg', deltaRecWgsl(false, false, 'subgroup', true), 5], ['deltaRec ms wg', deltaRecWgsl(false, false, 'workgroup', true), 5],
      ['a256 prologue ms f16', attn256PrologueWgsl(false, true, true), 8], ['a256 prologue ms f32', attn256PrologueWgsl(false, false, true), 8],
      ['a256 decode ms', attn256DecodeWgsl(4, 'subgroup', true, true), 5], ['a256 decode ms wg f32', attn256DecodeWgsl(4, 'workgroup', false, true), 5],
      ['a256 merge ms', attn256MergeWgsl(true, true), 4],
    ];
    for (const [name, w, b] of cases) {
      assert(new RegExp(`@binding\\(${b}\\) var<storage, read> cmap: array<u32>`).test(w), `${name}: cmap at binding ${b}`);
      assert(storageBuffers(w) <= WEBGPU_FLOOR_LIMITS.maxStorageBuffersPerShaderStage, `${name}: ${storageBuffers(w)} storage buffers`);
    }
    // The single-stream forms carry no column map (their text is the v0.3.0 text).
    for (const w of [deltaPrepWgsl(), deltaRecWgsl(), attn256PrologueWgsl(), attn256DecodeWgsl(), attn256MergeWgsl()]) assert(!/cmap/.test(w), 'single-stream kernel has no cmap');
    assert(/let pos = cmap\[16u \+ t\]/.test(attn256PrologueWgsl(false, true, true)) && /if \(p0 >= nPos\) \{ return; \}/.test(attn256DecodeWgsl(4, 'subgroup', true, true)), 'per-column position and the early return past it');
    assert(/let sb = cmap\[t\] \* H \* 16384u/.test(deltaRecWgsl(false, false, 'subgroup', true)) && /let rb = cmap\[t\] \* 3u \* C;/.test(deltaPrepWgsl(false, true)), 'per-slot recurrent state and conv ring');
    throws(() => deltaRecWgsl(true, false, 'subgroup', true), /no split or guard/, 'ms + split');
    throws(() => attn256PrologueWgsl(true, true, true), /no posIdx/, 'ms + posIdx');
    assert(MS_MAX_COLS === GGML_GEMV_MAX_C, 'the column map holds as many columns as the multi-column GEMV takes');
  });

  await check('stream slots for N = 2, 4, 8, 16 on the 2B and 4B shapes: every buffer fits one WebGPU 1.0 floor binding, every column range binds 256 B aligned', () => {
    for (const [name, c] of [['Ternary-Bonsai-2-2B', M2B], ['Ternary-Bonsai-2-4B', B4]] as [string, ModelConfig][]) {
      const H = c.hybrid!.deltaHeads, Hk = c.hybrid!.keyHeads ?? H;
      for (const n of [2, 4, 8, 16]) {
        const p = generateManyBufferPlan(c, n, 1400 + 64 + 64 + 4, 64);
        const lim = Math.min(WEBGPU_FLOOR_LIMITS.maxStorageBufferBindingSize, WEBGPU_FLOOR_LIMITS.maxBufferSize);
        for (const [k, v] of Object.entries({ ...p.perLayer, ...p.shared })) assert(v <= lim, `${name} N${n} ${k} ${v} B over ${lim}`);
        for (const [k, v] of Object.entries(p.columnRows)) assert(v % 256 === 0, `${name} ${k} row ${v} B is not 256 B aligned`);
        assert(p.psPad % 64 === 0 && p.psPad >= deltaProjStride(H, Hk) && p.psPad - deltaProjStride(H, Hk) < 64, `${name} psPad ${p.psPad}`);
        assert(p.ctx % 64 === 0 && p.chunks === p.ctx / 64, 'ctx in whole attention chunks');
        if (n === 8) console.log(`       ${name} N=8 ctx ${p.ctx}: ${(p.totalBytes / 2 ** 20).toFixed(1)} MiB of stream state, largest buffer ${(Math.max(...Object.values({ ...p.perLayer, ...p.shared })) / 2 ** 20).toFixed(1)} MiB`);
      }
    }
    // The unpadded projection row is what forces the padding: 8,224 f32 (32,896 B) on the 2B is not 256 B aligned; the 4B's 12,352 f32 happens to be.
    assert((deltaProjStride(16) * 4) % 256 !== 0 && (deltaProjStride(32, 16) * 4) % 256 === 0, 'projection rows of the 2B and 4B');
    throws(() => generateManyBufferPlan({ ...M2B, hybrid: undefined } as unknown as ModelConfig, 2, 128), /hybrid/, 'dense model');
  });

  console.log(`\ngeneratemany-gguf: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
