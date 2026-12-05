// SPDX-License-Identifier: Apache-2.0
// Wave 2 tests: the EAGL1 / MTP4 neural drafter (src/neuralDraft.ts). No weights, no GPU, no network, no Ajv: Node, deterministic
// synthetic models, the generated WGSL text, and a recording fake GPUDevice.
//   node sdk/tests/run-node.mjs wave2-neural-draft
// (run-node.mjs lists the Ajv free suites; the integrator adds 'wave2-neural-draft' to AJV_FREE. Until
// then bundle it with esbuild and call main() directly.)
//
// What Node cannot prove, the live M1 harness did on Nov 29 2026 (headless Chrome, Metal, subgroups):
// the EAGLE kernels match this file's f64 reference to about 1e-6 under both reduce policies.
import {
  EAGLE_MAGIC,
  EAGLE_MAX_BYTES,
  EAGLE_WGSL_KERNELS,
  EAGLE_ARGMAX_FINAL_BINDINGS,
  EAGLE_ARGMAX_PARTIAL_BINDINGS,
  EAGLE_RMSNORM_BINDINGS,
  CpuNeuralDrafter,
  GpuNeuralDrafter,
  buildSyntheticEagleModel,
  createCpuNeuralDrafter,
  createNeuralDrafter,
  createOracleSimulatedDrafter,
  decodeEagleModel,
  eagleActivationCpu,
  eagleArgmaxWgsl,
  eagleDequantRow,
  eagleEmbedRow,
  eagleForwardCpu,
  eagleGemvBindingKinds,
  eagleModelBytes,
  eagleQgemv4Wgsl,
  eagleRmsnormFuseWgsl,
  eagleStepCpu,
  eagleTargetToDraft,
  encodeEagleModel,
  expectedAcceptedPerPass,
  f16BitsToF32,
  f32ToF16Bits,
  isEagleBinary,
  normalizeEagleConfig,
  parseEagleSafetensors,
  roundToF16,
  validateEagleModel,
  type EagleBindingKind,
  type EagleConfig,
  type EagleModel,
  type EagleQuantTensor,
  type EagleReduceVariant,
} from '../../src/neuralDraft';
import { emptySpeculationStats, runSpeculativeLoop, type Drafter } from '../../src/draft';
import { runGreedyLoop } from '../../src/plan';

// ------------------------------------------------------------------------------------ harness

const results: { name: string; ok: boolean; detail?: string }[] = [];
async function check(name: string, body: () => void | Promise<void>): Promise<void> {
  try {
    await body();
    results.push({ name, ok: true });
  } catch (error) {
    results.push({ name, ok: false, detail: error instanceof Error ? (error.stack ?? error.message) : String(error) });
  }
}
function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(`assertion failed: ${message}`);
}
function equal<T>(actual: T, expected: T, message: string): void {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a !== e) throw new Error(`${message}: expected ${e}, got ${a}`);
}
function close(actual: number, expected: number, message: string, eps = 1e-9): void {
  if (!(Math.abs(actual - expected) <= eps)) throw new Error(`${message}: expected ${expected}, got ${actual}`);
}
async function throws(body: () => unknown | Promise<unknown>, match: RegExp, message: string): Promise<void> {
  try {
    await body();
  } catch (error) {
    const text = error instanceof Error ? error.message : String(error);
    if (!match.test(text)) throw new Error(`${message}: wrong error: ${text}`);
    return;
  }
  throw new Error(`${message}: expected a throw and got none`);
}
const sameBytes = (a: ArrayBufferView, b: ArrayBufferView): boolean => {
  const x = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  const y = new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  if (x.length !== y.length) return false;
  for (let i = 0; i < x.length; i += 1) if (x[i] !== y[i]) return false;
  return true;
};

// Browser globals the bind functions and the recording device read. Present in no Node.
const g = globalThis as Record<string, unknown>;
g.GPUShaderStage ??= { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
g.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 };
g.GPUMapMode ??= { READ: 1, WRITE: 2 };

// --------------------------------------------------------------------------------- test models

/** A small model with every moving part on: groupSize 32, hot vocabulary with a LUT, optional embed. */
function smallModel(over: Partial<EagleConfig> & { seed?: number; withEmbed?: boolean } = {}): EagleModel {
  return buildSyntheticEagleModel({
    hiddenSize: 64, intermediateSize: 96, vocabSize: 1000, draftVocabSize: 128, groupSize: 32,
    hasFcFusion: true, maxDraftSteps: 4, seed: 5, ...over,
  });
}
const SMALL_VARIANTS: { name: string; make: () => EagleModel }[] = [
  { name: 'eagle fusion, embed by draft index, LUT, group 32', make: () => smallModel() },
  { name: 'mtp hidden only, LUT, group 128', make: () => smallModel({ hiddenSize: 128, intermediateSize: 128, groupSize: 128, hasFcFusion: false, seed: 6 }) },
  { name: 'mtp residual embed, full vocab, gelu', make: () => smallModel({ vocabSize: 256, draftVocabSize: 256, hasFcFusion: false, withEmbed: true, activation: 'gelu', seed: 7 }) },
  { name: 'eagle fusion, embed by target token, LUT', make: () => {
    const m = smallModel({ seed: 8 });
    // An embed table with one row per target token: indexed by target id, not draft index.
    const big = buildSyntheticEagleModel({ hiddenSize: 64, intermediateSize: 96, vocabSize: 1000, draftVocabSize: 1000, groupSize: 32, hasFcFusion: true, seed: 9 });
    m.embed = big.embed;
    return m;
  } },
];

function assertModelsEqual(a: EagleModel, b: EagleModel, label: string): void {
  equal(a.config, b.config, `${label}: config`);
  equal(a.kind, b.kind, `${label}: kind`);
  const q = (x: EagleQuantTensor | undefined, y: EagleQuantTensor | undefined, name: string): void => {
    assert((x === undefined) === (y === undefined), `${label}: ${name} presence`);
    if (!x || !y) return;
    equal([x.rows, x.cols], [y.rows, y.cols], `${label}: ${name} shape`);
    assert(sameBytes(x.qweight, y.qweight), `${label}: ${name}.qweight bytes`);
    assert(sameBytes(x.scales, y.scales), `${label}: ${name}.scales bytes`);
  };
  assert(sameBytes(a.norm, b.norm), `${label}: norm`);
  assert((a.mlpNorm === undefined) === (b.mlpNorm === undefined) && (!a.mlpNorm || sameBytes(a.mlpNorm, b.mlpNorm!)), `${label}: mlp_norm`);
  assert((a.outNorm === undefined) === (b.outNorm === undefined) && (!a.outNorm || sameBytes(a.outNorm, b.outNorm!)), `${label}: out_norm`);
  q(a.fc, b.fc, 'fc'); q(a.gate, b.gate, 'gate'); q(a.up, b.up, 'up'); q(a.down, b.down, 'down'); q(a.lmHead, b.lmHead, 'lm_head'); q(a.embed, b.embed, 'embed');
  assert((a.draftToTarget === undefined) === (b.draftToTarget === undefined) && (!a.draftToTarget || sameBytes(a.draftToTarget, b.draftToTarget!)), `${label}: draft_to_target`);
}

// ----------------------------------------------------------------- header surgery for rejection tests

function splitFile(bytes: Uint8Array): { headerLen: number; header: Record<string, unknown>; payload: Uint8Array } {
  const headerLen = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + headerLen)));
  return { headerLen, header, payload: bytes.subarray(12 + headerLen) };
}
/** Rewrite the JSON header with `mutate`, re-padding it so the payload stays 16 byte aligned. */
function withHeader(bytes: Uint8Array, mutate: (header: Record<string, any>) => void, keepPayload = true): Uint8Array {
  const { header, payload } = splitFile(bytes);
  mutate(header);
  const json = new TextEncoder().encode(JSON.stringify(header));
  const headerLen = ((12 + json.length + 15) & ~15) - 12;
  const out = new Uint8Array(12 + headerLen + (keepPayload ? payload.length : 0));
  out.set(bytes.subarray(0, 8), 0);
  new DataView(out.buffer).setUint32(8, headerLen, true);
  out.fill(0x20, 12, 12 + headerLen);
  out.set(json, 12);
  if (keepPayload) out.set(payload, 12 + headerLen);
  return out;
}

// ============================================================================ EAGL1 container

await check('1 f16 helpers: round trips, subnormals, ties to even, infinities', () => {
  for (const v of [0, 1, -1, 0.5, 65504, 1 / 1024, 2 ** -14, 2 ** -24, 3.140625, -0.000123046875]) {
    close(f16BitsToF32(f32ToF16Bits(v)), roundToF16(v), `f16 of ${v}`, 0);
  }
  for (const v of [1, 0.5, 2 ** -24, 65504, -3.5, 0.0009765625]) equal(roundToF16(v), v, `${v} is an exact f16`);
  equal(f32ToF16Bits(1), 0x3c00, '1.0 bits');
  equal(f32ToF16Bits(-2), 0xc000, '-2.0 bits');
  equal(f16BitsToF32(0x7c00), Infinity, 'f16 inf');
  equal(f32ToF16Bits(1e6), 0x7c00, 'overflow is inf');
  equal(f32ToF16Bits(2 ** -26), 0, 'underflow is zero');
  // 1 + 2^-11 is exactly halfway between 1 and 1 + 2^-10: ties go to the even mantissa (1.0).
  equal(f32ToF16Bits(1 + 2 ** -11), 0x3c00, 'tie to even, down');
  equal(f32ToF16Bits(1 + 3 * 2 ** -11), 0x3c02, 'tie to even, up');
  assert(Number.isNaN(f16BitsToF32(0x7e00)), 'f16 NaN');
});

await check('2 buildSyntheticEagleModel is deterministic, shaped, and its scales are f16 exact', () => {
  const a = smallModel();
  const b = smallModel();
  assertModelsEqual(a, b, 'same seed');
  const c = smallModel({ seed: 99 });
  assert(!sameBytes(a.lmHead.qweight, c.lmHead.qweight), 'a different seed differs');
  equal([a.fc.rows, a.fc.cols], [64, 128], 'EAGLE fc is [H, 2H]');
  equal([a.gate.rows, a.gate.cols, a.down.rows, a.down.cols], [96, 64, 64, 96], 'mlp shapes');
  equal([a.lmHead.rows, a.lmHead.cols], [128, 64], 'hot vocabulary head');
  assert(a.embed !== undefined && a.embed.rows === 128, 'EAGLE default has an embed table');
  const lut = a.draftToTarget!;
  equal(lut.length, 128, 'LUT length');
  equal(new Set(lut).size, 128, 'LUT ids are distinct');
  assert(Array.from(lut).every((v) => v < 1000), 'LUT ids are inside the target vocabulary');
  assert(Array.from(a.fc.scales).every((s) => s > 0 && roundToF16(s) === s), 'scales are positive and f16 exact');
  const mtp = smallModel({ hasFcFusion: false });
  equal([mtp.fc.rows, mtp.fc.cols], [64, 64], 'MTP fc is [H, H]');
  equal(mtp.embed, undefined, 'MTP default has no embed table');
  equal(mtp.kind, 'mtp', 'MTP kind');
  const inv = eagleTargetToDraft(a);
  equal(inv.get(lut[5]!), 5, 'inverse LUT');
  equal(eagleEmbedRow(a, lut[9]!, inv), 9, 'embed row of a hot token is its draft index');
  equal(eagleEmbedRow(a, 999999, inv), 0, 'an out of vocabulary token reads row 0');
});

await check('3 EAGL1 round trip: every variant, f16 and f32 scales, aligned header, ArrayBuffer and offset views', () => {
  for (const v of SMALL_VARIANTS) {
    const model = v.make();
    for (const scaleDtype of ['f16', 'f32'] as const) {
      const bytes = encodeEagleModel(model, { scaleDtype });
      assert(isEagleBinary(bytes), `${v.name}: magic`);
      equal(new TextDecoder().decode(bytes.subarray(0, 8)), EAGLE_MAGIC, `${v.name}: the magic text`);
      const { headerLen, header } = splitFile(bytes);
      equal((12 + headerLen) % 16, 0, `${v.name}: payload starts 16 byte aligned`);
      const tensors = header.tensors as { name: string; offset: number; bytes: number }[];
      assert(tensors.every((t) => t.offset % 16 === 0), `${v.name}: every tensor offset is 16 byte aligned`);
      for (let i = 1; i < tensors.length; i += 1) assert(tensors[i]!.offset >= tensors[i - 1]!.offset + tensors[i - 1]!.bytes, `${v.name}: tensors do not overlap`);
      equal(header.payloadBytes, bytes.length - 12 - headerLen, `${v.name}: payloadBytes is the real payload`);
      assertModelsEqual(model, decodeEagleModel(bytes), `${v.name} ${scaleDtype}`);
      // An ArrayBuffer, and a view at an unaligned offset into a larger buffer.
      assertModelsEqual(model, decodeEagleModel(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer), `${v.name} ArrayBuffer`);
      const padded = new Uint8Array(bytes.length + 7);
      padded.set(bytes, 3);
      assertModelsEqual(model, decodeEagleModel(padded.subarray(3, 3 + bytes.length)), `${v.name} unaligned view`);
    }
  }
  // f32 scales that are not f16 exact are stored exactly under f32 and rounded under f16.
  const m = smallModel();
  m.fc.scales[0] = 0.1234567;
  assert(decodeEagleModel(encodeEagleModel(m, { scaleDtype: 'f32' })).fc.scales[0] === Math.fround(0.1234567), 'f32 scales are exact');
  assert(decodeEagleModel(encodeEagleModel(m, { scaleDtype: 'f16' })).fc.scales[0] === roundToF16(0.1234567), 'f16 scales are rounded');
});

await check('4 EAGL1 size budget: a realistic E2B 16K hot vocabulary drafter is far under 35 MB', () => {
  // The MTP head (hidden only): fc 1536x1536 + gate/up/down 2048 + a 16384 x 1536 head, 4 bit.
  const mtp = buildSyntheticEagleModel({ hasFcFusion: false, seed: 1 });
  equal([mtp.config.hiddenSize, mtp.config.intermediateSize, mtp.config.draftVocabSize, mtp.config.groupSize], [1536, 2048, 16384, 128], 'the E2B dimensions');
  const mtpBytes = encodeEagleModel(mtp).length;
  assert(mtpBytes > 17e6 && mtpBytes < 23e6, `the MTP drafter is about 19 MB: ${(mtpBytes / 1e6).toFixed(2)} MB`);
  // The head alone is the 12.6 MB the notebook budgets for.
  equal(mtp.lmHead.qweight.byteLength, 16384 * 1536 / 2, 'lm_head is 12.58 MB of 4 bit codes');
  // EAGLE with its own 16K embedding table: the biggest thing the format carries.
  const eagle = buildSyntheticEagleModel({ hasFcFusion: true, seed: 2 });
  for (const scaleDtype of ['f16', 'f32'] as const) {
    const bytes = encodeEagleModel(eagle, { scaleDtype }).length;
    assert(bytes < EAGLE_MAX_BYTES, `EAGLE + embed with ${scaleDtype} scales is ${(bytes / 1e6).toFixed(2)} MB, under ${(EAGLE_MAX_BYTES / 1e6).toFixed(1)} MB`);
  }
  // A 32K hot vocabulary head still fits as an MTP head, group 128.
  const wide = buildSyntheticEagleModel({ hasFcFusion: false, draftVocabSize: 32768, seed: 3 });
  const wideBytes = encodeEagleModel(wide).length;
  assert(wideBytes < EAGLE_MAX_BYTES, `32K head is ${(wideBytes / 1e6).toFixed(2)} MB`);
  assert(eagleModelBytes(mtp) < eagleModelBytes(mtp, 4), 'f16 scales are smaller than f32');
  // Why the hot vocabulary exists: the same head at the full 262144 vocabulary is 201 MB of codes alone.
  assert(262144 * 1536 / 2 > 5 * EAGLE_MAX_BYTES, 'a full vocabulary head cannot ship');
  // The GEMV needs K whole words and whole scale groups, which the E2B hidden and intermediate sizes meet.
  assert(1536 % 128 === 0 && 2048 % 128 === 0 && 3072 % 128 === 0, 'E2B sizes are group aligned');
});

await check('5 EAGL1 corrupt input is rejected with a message that names the problem', async () => {
  const good = encodeEagleModel(smallModel());
  await throws(() => decodeEagleModel(new Uint8Array(0)), /bad magic/, 'empty');
  await throws(() => decodeEagleModel(new Uint8Array(7)), /bad magic/, 'shorter than the magic');
  const bad = good.slice(); bad[0] = 0x58;
  await throws(() => decodeEagleModel(bad), /bad magic/, 'wrong magic');
  const nul = good.slice(); nul[6] = 1;
  await throws(() => decodeEagleModel(nul), /bad magic/, 'the NUL padding of the magic is part of it');
  await throws(() => decodeEagleModel(good.subarray(0, 10)), /truncated/, 'no header length');
  await throws(() => decodeEagleModel(good.subarray(0, 40)), /runs past the end/, 'header cut short');
  const { headerLen } = splitFile(good);
  await throws(() => decodeEagleModel(good.subarray(0, 12 + headerLen + 1000)), /payload is/, 'payload cut short');
  await throws(() => decodeEagleModel(good.subarray(0, good.length - 1)), /payload is/, 'one byte short');
  const huge = good.slice(); new DataView(huge.buffer).setUint32(8, ((good.length + 64) & ~15) - 12, true);
  await throws(() => decodeEagleModel(huge), /runs past the end/, 'a header length past the file');
  const unaligned = good.slice(); new DataView(unaligned.buffer).setUint32(8, headerLen + 4, true);
  await throws(() => decodeEagleModel(unaligned), /align/, 'a header length that breaks payload alignment');
  const zero = good.slice(); new DataView(zero.buffer).setUint32(8, 0, true);
  await throws(() => decodeEagleModel(zero), /runs past|align|header/, 'zero header length');
  const junk = good.slice(); junk.fill(0x7b, 12, 12 + 16);
  await throws(() => decodeEagleModel(junk), /not valid JSON/, 'a JSON header with garbage in it');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.version = 2; })), /unsupported version/, 'a future version');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.format = 'EAGL2'; })), /unknown format/, 'wrong format string');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.kind = 'medusa'; })), /unknown kind/, 'unknown kind');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.scaleDtype = 'bf16'; })), /scaleDtype/, 'unknown scale dtype');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { delete h.config; })), /no config/, 'no config');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.config.maxDraftSteps = 5; })), /maxDraftSteps/, 'five draft steps');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.config.groupSize = 64; })), /groupSize/, 'group 64');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.config.draftVocabSize = 5000; })), /draftVocabSize/, 'draft vocabulary larger than the vocabulary');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.config.hiddenSize = 96; })), /norm\.weight|expected|shape|bytes/, 'config disagreeing with the tensors');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.tensors = h.tensors.filter((t: any) => t.name !== 'mlp.up.scales'); })), /missing tensor mlp\.up\.scales/, 'a missing tensor');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.tensors.push({ ...h.tensors[0] }); })), /duplicate tensor/, 'a duplicate tensor');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.tensors[1].offset += 4; })), /16 byte aligned/, 'a misaligned offset');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.tensors[2].offset = h.payloadBytes; })), /runs past the payload/, 'an offset past the payload');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.tensors[2].bytes += 16; })), /holds|runs past/, 'a size that disagrees with the shape');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.tensors[2].dtype = 'f64'; })), /unknown dtype/, 'an unknown dtype');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.tensors[2].shape = [0, 4]; })), /bad shape/, 'a zero dimension');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.tensors.find((t: any) => t.name === 'norm.weight').dtype = 'u32'; })), /dtype u32/, 'a tensor of the wrong dtype');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.payloadBytes += 16; })), /payload is/, 'payloadBytes that lies');
  await throws(() => decodeEagleModel(withHeader(good, (h) => { h.tensors.find((t: any) => t.name === 'fc.qweight').shape = [128, 64]; })), /fc|shape/, 'a transposed fc');
  // A LUT value outside the vocabulary, and a non finite scale, both live in the payload.
  const model = smallModel();
  model.draftToTarget![3] = 5000;
  await throws(() => encodeEagleModel(model), /draft_to_target\[3\]/, 'the encoder refuses an out of range LUT');
  const lutFile = good.slice();
  const { header, headerLen: hl } = splitFile(lutFile);
  const lutEntry = (header.tensors as any[]).find((t) => t.name === 'draft_to_target');
  new DataView(lutFile.buffer).setUint32(12 + hl + lutEntry.offset + 4, 1000, true);
  await throws(() => decodeEagleModel(lutFile), /draft_to_target\[1\]/, 'the decoder refuses an out of range LUT');
  const f32File = encodeEagleModel(smallModel(), { scaleDtype: 'f32' });
  const { header: h2, headerLen: hl2 } = splitFile(f32File);
  const sEntry = (h2.tensors as any[]).find((t) => t.name === 'mlp.down.scales');
  new DataView(f32File.buffer).setUint32(12 + hl2 + sEntry.offset, 0x7fc00000, true);
  await throws(() => decodeEagleModel(f32File), /not finite/, 'a NaN scale');
  // Config level errors.
  await throws(() => normalizeEagleConfig({ hiddenSize: 100, intermediateSize: 128, groupSize: 32 }), /multiple of groupSize/, 'hidden not group aligned');
  await throws(() => normalizeEagleConfig({ hiddenSize: 128, intermediateSize: 128, draftVocabSize: 0 }), /draftVocabSize/, 'zero draft vocabulary');
  await throws(() => normalizeEagleConfig({ hiddenSize: 128, intermediateSize: 128, maxDraftSteps: 0 }), /maxDraftSteps/, 'zero steps');
  await throws(() => normalizeEagleConfig({ hiddenSize: 128, intermediateSize: 128, activation: 'relu' as never }), /activation/, 'unknown activation');
  await throws(() => normalizeEagleConfig({ hiddenSize: 128, intermediateSize: 128, rmsEps: 0 }), /rmsEps/, 'zero eps');
});

await check('6 validateEagleModel: the contract between config and tensors', async () => {
  const noEmbed = smallModel(); delete noEmbed.embed;
  await throws(() => validateEagleModel(noEmbed), /needs an embed table/, 'EAGLE fusion without embed');
  const noLut = smallModel(); delete noLut.draftToTarget;
  await throws(() => validateEagleModel(noLut), /needs draft_to_target/, 'a hot vocabulary without a LUT');
  const shortLut = smallModel(); shortLut.draftToTarget = shortLut.draftToTarget!.slice(0, 10);
  await throws(() => validateEagleModel(shortLut), /draft_to_target has 10/, 'a short LUT');
  const wrongRows = smallModel(); wrongRows.lmHead = { ...wrongRows.lmHead, rows: 64, qweight: wrongRows.lmHead.qweight.slice(0, 64 * 8), scales: wrongRows.lmHead.scales.slice(0, 64 * 2) };
  await throws(() => validateEagleModel(wrongRows), /lm_head is \[64, 64\]/, 'a head with the wrong rows');
  const shortScales = smallModel(); shortScales.gate = { ...shortScales.gate, scales: shortScales.gate.scales.slice(1) };
  await throws(() => validateEagleModel(shortScales), /mlp\.gate\.scales/, 'short scales');
  const badEmbed = smallModel(); badEmbed.embed = { ...badEmbed.embed!, rows: 77, qweight: badEmbed.embed!.qweight.slice(0, 77 * 8), scales: badEmbed.embed!.scales.slice(0, 77 * 2) };
  await throws(() => validateEagleModel(badEmbed), /embed has 77 rows/, 'an embed table of an odd height');
  const badNorm = smallModel(); badNorm.norm = new Float32Array(10);
  await throws(() => validateEagleModel(badNorm), /norm\.weight has 10/, 'a short norm');
  validateEagleModel(smallModel());
});

// ========================================================================== safetensors adapter

type StTensor = { name: string; dtype: string; shape: number[]; bytes: Uint8Array };
function writeSafetensors(tensors: StTensor[], metadata?: Record<string, string>): Uint8Array {
  const header: Record<string, unknown> = {};
  if (metadata) header.__metadata__ = metadata;
  let cursor = 0;
  for (const t of tensors) { header[t.name] = { dtype: t.dtype, shape: t.shape, data_offsets: [cursor, cursor + t.bytes.length] }; cursor += t.bytes.length; }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const out = new Uint8Array(8 + json.length + cursor);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true);
  out.set(json, 8);
  let at = 8 + json.length;
  for (const t of tensors) { out.set(t.bytes, at); at += t.bytes.length; }
  return out;
}
const u8 = (a: ArrayBufferView): Uint8Array => new Uint8Array(a.buffer.slice(a.byteOffset, a.byteOffset + a.byteLength) as ArrayBuffer);
function toSafetensors(m: EagleModel, opts: { qDtype?: 'U32' | 'I32' | 'U8'; scaleDtype?: 'F32' | 'F16' | 'BF16'; lutDtype?: 'U32' | 'I64'; metadata?: boolean } = {}): Uint8Array {
  const t: StTensor[] = [];
  const f32 = (name: string, a: Float32Array): void => { t.push({ name, dtype: 'F32', shape: [a.length], bytes: u8(a) }); };
  const q = (prefix: string, x: EagleQuantTensor): void => {
    const qd = opts.qDtype ?? 'U32';
    t.push({ name: `${prefix}.qweight`, dtype: qd, shape: [x.rows, qd === 'U8' ? x.cols / 2 : x.cols / 8], bytes: u8(x.qweight) });
    const sd = opts.scaleDtype ?? 'F16';
    const sShape = [x.rows, x.scales.length / x.rows];
    if (sd === 'F32') t.push({ name: `${prefix}.scales`, dtype: 'F32', shape: sShape, bytes: u8(x.scales) });
    else if (sd === 'F16') t.push({ name: `${prefix}.scales`, dtype: 'F16', shape: sShape, bytes: u8(Uint16Array.from(x.scales, f32ToF16Bits)) });
    else t.push({ name: `${prefix}.scales`, dtype: 'BF16', shape: sShape, bytes: u8(Uint16Array.from(new Uint32Array(x.scales.buffer.slice(0)), (v) => v >>> 16)) });
  };
  f32('norm.weight', m.norm);
  if (m.mlpNorm) f32('mlp_norm.weight', m.mlpNorm);
  if (m.outNorm) f32('out_norm.weight', m.outNorm);
  q('fc', m.fc); q('mlp.gate', m.gate); q('mlp.up', m.up); q('mlp.down', m.down); q('lm_head', m.lmHead);
  if (m.embed) q('embed', m.embed);
  if (m.draftToTarget) {
    if ((opts.lutDtype ?? 'U32') === 'I64') t.push({ name: 'draft_to_target', dtype: 'I64', shape: [m.draftToTarget.length], bytes: u8(BigInt64Array.from(m.draftToTarget, BigInt)) });
    else t.push({ name: 'draft_to_target', dtype: 'U32', shape: [m.draftToTarget.length], bytes: u8(m.draftToTarget) });
  }
  const c = m.config;
  const metadata = opts.metadata === false ? undefined : { eagle_config: JSON.stringify({ vocabSize: c.vocabSize, activation: c.activation, maxDraftSteps: c.maxDraftSteps, rmsEps: c.rmsEps, embedScale: c.embedScale }) };
  return writeSafetensors(t, metadata);
}

await check('7 safetensors adapter: names, U32 / I32 / U8 packing, F16 / F32 / BF16 scales, I64 LUT, inferred config', () => {
  for (const v of SMALL_VARIANTS) {
    const model = v.make();
    for (const opts of [
      { qDtype: 'U32', scaleDtype: 'F16', lutDtype: 'U32' },
      { qDtype: 'I32', scaleDtype: 'F32', lutDtype: 'I64' },
      { qDtype: 'U8', scaleDtype: 'F16', lutDtype: 'U32' },
    ] as const) {
      const parsed = parseEagleSafetensors(toSafetensors(model, opts));
      assertModelsEqual({ ...model, kind: parsed.kind }, parsed, `${v.name} ${JSON.stringify(opts)}`);
    }
  }
  // Config inference without metadata: everything the shapes imply comes back; vocabSize falls back to
  // the head height, or to one past the largest LUT id when a hot vocabulary head carries a LUT.
  const m = smallModel({ vocabSize: 128, draftVocabSize: 128 });
  const bare = parseEagleSafetensors(toSafetensors(m, { metadata: false }));
  equal([bare.config.hiddenSize, bare.config.intermediateSize, bare.config.draftVocabSize, bare.config.groupSize, bare.config.hasFcFusion],
    [64, 96, 128, 32, true], 'inferred from the tensors');
  equal(bare.config.vocabSize, 128, 'vocabSize defaults to the head height');
  const mtp = parseEagleSafetensors(toSafetensors(smallModel({ hasFcFusion: false, seed: 11 }), { metadata: false }));
  equal([mtp.config.hasFcFusion, mtp.kind], [false, 'mtp'], 'a [H, H] fc is the MTP fusion');
  const lutModel = smallModel({ hasFcFusion: false, seed: 11 });
  equal(mtp.config.vocabSize, Math.max(...lutModel.draftToTarget!) + 1, 'vocabSize is one past the largest LUT id');
  assert(sameBytes(mtp.draftToTarget!, lutModel.draftToTarget!), 'the LUT survives');
  // An override beats the metadata, and BF16 scales (here bf16 exact) decode.
  const over = parseEagleSafetensors(toSafetensors(m), { activation: 'gelu', maxDraftSteps: 2 });
  equal([over.config.activation, over.config.maxDraftSteps], ['gelu', 2], 'override wins over metadata');
  const bf = smallModel({ vocabSize: 128, draftVocabSize: 128, seed: 12 });
  for (const t of [bf.fc, bf.gate, bf.up, bf.down, bf.lmHead, bf.embed!]) {
    const u = new Uint32Array(t.scales.buffer); for (let i = 0; i < u.length; i += 1) u[i] = (u[i]! & 0xffff0000) >>> 0;
  }
  const bfParsed = parseEagleSafetensors(toSafetensors(bf, { scaleDtype: 'BF16' }));
  assert(sameBytes(bfParsed.fc.scales, bf.fc.scales), 'bf16 scales decode exactly when they are bf16 values');
  // The parsed model drives the same forward as the original.
  const hidden = Float32Array.from({ length: 64 }, (_, i) => Math.cos(i));
  equal(eagleForwardCpu(parseEagleSafetensors(toSafetensors(smallModel())), hidden, 7, 3).tokens, eagleForwardCpu(smallModel(), hidden, 7, 3).tokens, 'the adapter keeps the function');
});

await check('8 safetensors adapter rejects malformed files', async () => {
  const good = toSafetensors(smallModel());
  await throws(() => parseEagleSafetensors(new Uint8Array(4)), /truncated/, 'no length');
  const huge = good.slice(); new DataView(huge.buffer).setBigUint64(0, 1n << 40n, true);
  await throws(() => parseEagleSafetensors(huge), /past the end/, 'a header longer than the file');
  const junk = good.slice(); junk.fill(0x7b, 8, 24);
  await throws(() => parseEagleSafetensors(junk), /not valid JSON/, 'garbage header');
  await throws(() => parseEagleSafetensors(good.subarray(0, good.length - 64)), /outside the .* byte data section/, 'a data section cut short');
  const rewrite = (mutate: (tensors: StTensor[]) => void): Uint8Array => {
    const h = JSON.parse(new TextDecoder().decode(good.subarray(8, 8 + Number(new DataView(good.buffer).getBigUint64(0, true)))));
    const dataStart = 8 + Number(new DataView(good.buffer).getBigUint64(0, true));
    const tensors: StTensor[] = Object.entries(h).filter(([n]) => n !== '__metadata__').map(([name, e]: [string, any]) => ({ name, dtype: e.dtype, shape: e.shape, bytes: good.slice(dataStart + e.data_offsets[0], dataStart + e.data_offsets[1]) }));
    mutate(tensors);
    return writeSafetensors(tensors, h.__metadata__);
  };
  await throws(() => parseEagleSafetensors(rewrite((t) => { t.splice(t.findIndex((x) => x.name === 'lm_head.scales'), 1); })), /missing tensor lm_head\.scales/, 'a missing tensor');
  await throws(() => parseEagleSafetensors(rewrite((t) => { t.find((x) => x.name === 'fc.qweight')!.dtype = 'F32'; })), /unsupported packed dtype/, 'float codes');
  await throws(() => parseEagleSafetensors(rewrite((t) => { t.find((x) => x.name === 'norm.weight')!.dtype = 'I32'; })), /unsupported float dtype/, 'integer norm');
  await throws(() => parseEagleSafetensors(rewrite((t) => { t.find((x) => x.name === 'mlp.gate.scales')!.shape = [96]; })), /not 2 dimensional/, 'flat scales');
  await throws(() => parseEagleSafetensors(rewrite((t) => { t.find((x) => x.name === 'mlp.up.scales')!.shape = [96, 3]; })), /do not cover/, 'scales that do not cover K');
  await throws(() => parseEagleSafetensors(rewrite((t) => { t.find((x) => x.name === 'draft_to_target')!.dtype = 'F32'; })), /draft_to_target has unsupported dtype/, 'float LUT');
  const neg = smallModel();
  const bad = toSafetensors(neg, { lutDtype: 'I64' });
  const dv = new DataView(bad.buffer);
  const hlen = Number(dv.getBigUint64(0, true));
  const hdr = JSON.parse(new TextDecoder().decode(bad.subarray(8, 8 + hlen)));
  dv.setBigInt64(8 + hlen + hdr.draft_to_target.data_offsets[0], -1n, true);
  await throws(() => parseEagleSafetensors(bad), /not a u32/, 'a negative LUT id');
  const lutBad = toSafetensors(smallModel());
  const dv2 = new DataView(lutBad.buffer);
  const hlen2 = Number(dv2.getBigUint64(0, true));
  const hdr2 = JSON.parse(new TextDecoder().decode(lutBad.subarray(8, 8 + hlen2)));
  dv2.setUint32(8 + hlen2 + hdr2.draft_to_target.data_offsets[0], 5000, true);
  await throws(() => parseEagleSafetensors(lutBad), /draft_to_target\[0\]/, 'an out of range LUT id');
});

// ===================================================================== CPU reference forward

/** An independent, dense, f64 implementation: bit level dequant written here, not taken from the module. */
function denseRow(t: EagleQuantTensor, row: number, groupSize: number): number[] {
  const out: number[] = [];
  for (let k = 0; k < t.cols; k += 1) {
    const word = t.qweight[row * (t.cols / 8) + Math.floor(k / 8)]!;
    const code = (word >>> (4 * (k % 8))) & 15;
    out.push((code - 8) * t.scales[row * (t.cols / groupSize) + Math.floor(k / groupSize)]!);
  }
  return out;
}
const denseMat = (t: EagleQuantTensor, groupSize: number): number[][] => Array.from({ length: t.rows }, (_, r) => denseRow(t, r, groupSize));
const matvec = (m: number[][], x: ArrayLike<number>): number[] => m.map((row) => row.reduce((s, w, i) => s + w * x[i]!, 0));
const rms = (x: ArrayLike<number>, w: ArrayLike<number>, eps: number): number[] => {
  const mean = Array.from(x as ArrayLike<number> as number[]).reduce((s, v) => s + v * v, 0) / x.length;
  return Array.from(x as ArrayLike<number> as number[], (v, i) => (v / Math.sqrt(mean + eps)) * w[i]!);
};

await check('9 CPU forward: 4 bit group dequant, RMSNorm and the activations against hand known values', () => {
  // A row of codes 0..15 repeating over K = 64, two groups of 32 with scales 0.5 and 2.
  const words = new Uint32Array(8);
  for (let w = 0; w < 8; w += 1) { let word = 0; for (let j = 0; j < 8; j += 1) word |= (((w * 8 + j) % 16)) << (4 * j); words[w] = word >>> 0; }
  const t: EagleQuantTensor = { rows: 1, cols: 64, qweight: words, scales: Float32Array.of(0.5, 2) };
  const row = eagleDequantRow(t, 0, 32);
  for (let k = 0; k < 64; k += 1) close(row[k]!, ((k % 16) - 8) * (k < 32 ? 0.5 : 2), `dequant element ${k}`, 0);
  close(row[0]!, -4, 'code 0 is -8 * 0.5', 0);
  close(row[63]!, 14, 'code 15 in the second group is 7 * 2', 0);
  // The word layout: code i lives at bits 4 * (i & 7), low nibble first.
  equal(words[0]! & 0xf, 0, 'first code is the lowest nibble');
  equal((words[0]! >>> 28) & 0xf, 7, 'eighth code is the highest nibble');
  // silu and the tanh gelu.
  close(eagleActivationCpu('silu', 0), 0, 'silu(0)');
  close(eagleActivationCpu('silu', 1), 1 / (1 + Math.exp(-1)), 'silu(1)');
  close(eagleActivationCpu('silu', -100), 0, 'silu of a large negative', 1e-30);
  close(eagleActivationCpu('gelu', 0), 0, 'gelu(0)');
  close(eagleActivationCpu('gelu', 1), 0.8411919906082768, 'gelu(1) tanh form', 1e-9);
  close(eagleActivationCpu('gelu', 50), 50, 'gelu is the identity for large inputs', 1e-9);
  close(eagleActivationCpu('gelu', -50), 0, 'and zero for large negative ones', 1e-9);
});

await check('10 CPU forward: eagleStepCpu equals an independent dense implementation, every variant', () => {
  for (const v of SMALL_VARIANTS) {
    const m = v.make();
    const c = m.config;
    const hidden = Float64Array.from({ length: c.hiddenSize }, (_, i) => Math.sin(i * 0.7) * 3 + (i % 5) - 2);
    const row = m.embed ? 11 : 0;
    const got = eagleStepCpu(m, hidden, row);
    // Reference, line by line from the file's contract.
    const hn = rms(hidden, m.norm, c.rmsEps);
    const e = m.embed ? denseRow(m.embed, row, c.groupSize).map((x) => x * c.embedScale) : undefined;
    let z: number[];
    if (c.hasFcFusion) z = matvec(denseMat(m.fc, c.groupSize), [...hn, ...e!]);
    else { z = matvec(denseMat(m.fc, c.groupSize), hn); if (e) z = z.map((x, i) => x + e[i]!); }
    const zn = rms(z, m.mlpNorm ?? m.norm, c.rmsEps);
    const gate = matvec(denseMat(m.gate, c.groupSize), zn);
    const up = matvec(denseMat(m.up, c.groupSize), zn);
    const act = gate.map((x, i) => eagleActivationCpu(c.activation, x) * up[i]!);
    const down = matvec(denseMat(m.down, c.groupSize), act);
    const h2 = z.map((x, i) => x + down[i]!);
    const logits = matvec(denseMat(m.lmHead, c.groupSize), rms(h2, m.outNorm ?? m.norm, c.rmsEps));
    for (let i = 0; i < h2.length; i += 1) close(got.hidden[i]!, h2[i]!, `${v.name}: hidden ${i}`, 1e-9);
    for (let i = 0; i < logits.length; i += 1) close(got.logits[i]!, logits[i]!, `${v.name}: logit ${i}`, 1e-9);
    let best = 0; for (let i = 1; i < logits.length; i += 1) if (logits[i]! > logits[best]!) best = i;
    equal(got.draftIndex, best, `${v.name}: the argmax`);
    equal(got.token, m.draftToTarget ? m.draftToTarget[best]! : best, `${v.name}: the draft to target id`);
  }
  // RMSNorm on a known vector: x = [3, 4, 0, ...], mean(x^2) = 25 / n.
  const m = smallModel();
  const hidden = new Float64Array(64); hidden[0] = 3; hidden[1] = 4;
  const hn = rms(hidden, m.norm, m.config.rmsEps);
  close(hn[0]!, (3 / Math.sqrt(25 / 64 + m.config.rmsEps)) * m.norm[0]!, 'rmsnorm of a known vector', 1e-12);
});

await check('11 CPU forward: the vocabulary LUT maps draft indices to target ids and embeddings follow the chosen token', () => {
  const m = smallModel();
  const hidden = Float32Array.from({ length: 64 }, (_, i) => Math.cos(i * 1.3) * 2);
  const out = eagleForwardCpu(m, hidden, 123, 4);
  equal(out.tokens.length, 4, 'four tokens');
  out.draftIndices.forEach((idx, s) => equal(out.tokens[s], m.draftToTarget![idx], `step ${s}: token is lut[index]`));
  assert(out.tokens.every((t) => t >= 0 && t < 1000), 'every token is a valid target id');
  // A token outside the hot vocabulary embeds as row 0; one inside embeds as its draft index.
  const inv = eagleTargetToDraft(m);
  const hot = m.draftToTarget![17]!;
  const cold = Array.from({ length: 1000 }, (_, i) => i).find((i) => !inv.has(i))!;
  equal(eagleEmbedRow(m, hot, inv), 17, 'hot token row');
  equal(eagleEmbedRow(m, cold, inv), 0, 'cold token row');
  const a = eagleForwardCpu(m, hidden, hot, 1);
  const b = eagleStepCpu(m, hidden, 17);
  equal(a.tokens[0], b.token, 'forward embeds the hot token at its draft index');
  // An embed table indexed by target token takes the target id as the row.
  const byTarget = SMALL_VARIANTS[3]!.make();
  equal(eagleEmbedRow(byTarget, 321), 321, 'target indexed embed uses the id');
  equal(eagleEmbedRow(byTarget, 5000), 0, 'and row 0 beyond the table');
  // A full vocabulary model has no LUT: the token is the index.
  const full = smallModel({ vocabSize: 256, draftVocabSize: 256, seed: 13 });
  equal(full.draftToTarget, undefined, 'no LUT at full vocabulary');
  const r = eagleForwardCpu(full, hidden, 9, 2);
  equal(r.tokens, r.draftIndices, 'token equals index without a LUT');
});

await check('12 CPU forward: multi step K = 1..4 chains autoregressively, deterministically and from the previous hidden', async () => {
  for (const v of SMALL_VARIANTS) {
    const m = v.make();
    const hidden = Float32Array.from({ length: m.config.hiddenSize }, (_, i) => Math.sin(i * 0.31) * 2.5);
    const four = eagleForwardCpu(m, hidden, 42, 4);
    for (let k = 1; k <= 4; k += 1) equal(eagleForwardCpu(m, hidden, 42, k).tokens, four.tokens.slice(0, k), `${v.name}: K=${k} is a prefix of K=4`);
    // Step s reads the hidden step s - 1 produced, and the embedding of the token it chose.
    const inv = eagleTargetToDraft(m);
    let h: ArrayLike<number> = hidden;
    let row = eagleEmbedRow(m, 42, inv);
    for (let s = 0; s < 4; s += 1) {
      const step = eagleStepCpu(m, h, row);
      equal(step.token, four.tokens[s], `${v.name}: manual step ${s}`);
      for (let i = 0; i < step.hidden.length; i += 1) assert(step.hidden[i] === four.steps[s]!.hidden[i], `${v.name}: step ${s} hidden is bit identical`);
      h = step.hidden;
      row = m.embed ? (m.embed.rows === m.config.draftVocabSize && m.draftToTarget ? step.draftIndex : Math.min(step.token, m.embed.rows - 1)) : 0;
    }
    // A different starting token changes an embed driven chain, and a hidden only chain ignores it.
    const other = eagleForwardCpu(m, hidden, 43, 4);
    if (!m.embed) equal(other.tokens, four.tokens, `${v.name}: no embed table, the token is ignored`);
  }
  const m = smallModel();
  await throws(() => eagleForwardCpu(m, new Float32Array(64), 1, 0), /steps must be 1\.\.4/, 'zero steps');
  await throws(() => eagleForwardCpu(m, new Float32Array(64), 1, 5), /steps must be 1\.\.4/, 'five steps');
  await throws(() => eagleForwardCpu(m, new Float32Array(10), 1, 1), /hidden has 10/, 'a wrong hidden width');
  const two = smallModel({ maxDraftSteps: 2, seed: 14 });
  await throws(() => eagleForwardCpu(two, new Float32Array(64), 1, 3), /steps must be 1\.\.2/, 'more steps than the model allows');
});

// ================================================================================ WGSL lints

const noComments = (src: string): string => src.replace(/\/\/[^\n]*/g, '');

function walk(src: string, onStatement: (stmt: string, headers: string[], line: number) => void, onPush?: (header: string, depth: number) => void): void {
  const s = noComments(src);
  const stack: string[] = [];
  let buf = '';
  let paren = 0;
  let line = 1;
  let lastClosed = '';
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i];
    if (ch === '\n') line += 1;
    if (ch === '(') paren += 1;
    if (ch === ')') paren -= 1;
    if (paren === 0 && ch === ';') { onStatement(buf.trim(), stack, line); buf = ''; continue; }
    if (paren === 0 && ch === '{') {
      let header = buf.trim();
      if (/^else\b/.test(header)) header = `${lastClosed} ${header}`;
      stack.push(header);
      onPush?.(header, stack.length);
      buf = '';
      continue;
    }
    if (paren === 0 && ch === '}') {
      if (buf.trim()) onStatement(buf.trim(), stack, line);
      lastClosed = stack.pop() ?? '';
      buf = '';
      continue;
    }
    buf += ch;
  }
}

/** Barriers and subgroup operations must sit in uniform control flow: no enclosing header may mention a lane dependent name. */
function nonUniformSyncs(wgsl: string, divergent: RegExp): string[] {
  const bad: string[] = [];
  walk(wgsl, (stmt, headers, line) => {
    if (!/\bworkgroupBarrier\s*\(|\bsgSum32\s*\(|\bmmSum\s*\(|\bsubgroupShuffleXor\s*\(/.test(stmt)) return;
    for (const h of headers) {
      if (/\bfn\s+\w+\s*\(/.test(h)) continue;
      if (divergent.test(h)) bad.push(`line ${line}: ${stmt.slice(0, 40)} inside "${h.slice(0, 80)}"`);
    }
  });
  return bad;
}

function duplicateDeclarations(wgsl: string): string[] {
  const dups: string[] = [];
  const scopes: Set<string>[] = [new Set()];
  const decl = (name: string, line: string): void => {
    const top = scopes[scopes.length - 1]!;
    if (top.has(name)) dups.push(`${name} (${line.slice(0, 50)})`);
    top.add(name);
  };
  walk(wgsl, (stmt) => {
    const m = /^(?:@[\w]+(?:\([^)]*\))?\s*)*(?:let|var(?:<[^>]*>)?|const)\s+(\w+)/.exec(stmt);
    if (m) decl(m[1]!, stmt);
  }, (header, depth) => {
    scopes.length = depth;
    scopes[depth] = new Set();
    const fn = /^fn\s+(\w+)/.exec(header);
    if (fn) {
      if (scopes[depth - 1]!.has(fn[1]!)) dups.push(`fn ${fn[1]}`); else scopes[depth - 1]!.add(fn[1]!);
      for (const p of header.matchAll(/(?:^|[,(])\s*(?:@\w+\([^)]*\)\s*)*(\w+)\s*:/g)) scopes[depth]!.add(p[1]!);
    }
    for (const v of header.matchAll(/\bfor\s*\(\s*var\s+(\w+)/g)) scopes[depth]!.add(v[1]!);
  });
  return dups;
}

function workgroupBytesOf(wgsl: string): number {
  let total = 0;
  const unit: Record<string, number> = { 'vec4<f32>': 16, 'vec4<u32>': 16, f32: 4, u32: 4, i32: 4 };
  for (const m of noComments(wgsl).matchAll(/var<workgroup>\s+\w+\s*:\s*array<\s*([\w<>]+)\s*,\s*(\d+)\s*>/g)) {
    const u = unit[m[1]!];
    if (u === undefined) throw new Error(`workgroup array of unknown element ${m[1]}`);
    total += u * Number(m[2]);
  }
  return total;
}

function braceBalance(wgsl: string): boolean {
  let depth = 0;
  for (const ch of noComments(wgsl)) { if (ch === '{') depth += 1; if (ch === '}') depth -= 1; if (depth < 0) return false; }
  return depth === 0;
}

/** The binding kinds a WGSL text declares, by binding index. */
function declaredBindings(wgsl: string): { index: number; kind: EagleBindingKind; name: string }[] {
  const out: { index: number; kind: EagleBindingKind; name: string }[] = [];
  for (const m of noComments(wgsl).matchAll(/@group\(0\)\s*@binding\((\d+)\)\s*var<(storage,\s*read_write|storage,\s*read|uniform)>\s*(\w+)/g)) {
    const kind: EagleBindingKind = m[2]!.startsWith('uniform') ? 'uniform' : m[2]!.includes('read_write') ? 'rw' : 'ro';
    out.push({ index: Number(m[1]), kind, name: m[3]! });
  }
  return out;
}

const DIVERGENT = /\b(lid|lane|vsg|wi|row|rowC|i)\b/;
const VARIANTS: EagleReduceVariant[] = ['subgroup', 'workgroup'];

function kindsFor(name: string, opts: { mode?: 'plain' | 'residual' | 'gateup'; stage?: 'partial' | 'final' }): readonly EagleBindingKind[] {
  if (name === 'eagle-rmsnorm-fuse') return EAGLE_RMSNORM_BINDINGS;
  if (name === 'eagle-qgemv4') return eagleGemvBindingKinds(opts.mode ?? 'plain');
  return opts.stage === 'final' ? EAGLE_ARGMAX_FINAL_BINDINGS : EAGLE_ARGMAX_PARTIAL_BINDINGS;
}

await check('13 EAGLE WGSL: structure under both reduce policies, no f16, bindings match their metadata', () => {
  equal(EAGLE_WGSL_KERNELS.map((k) => k.name), ['eagle-rmsnorm-fuse', 'eagle-qgemv4', 'eagle-argmax'], 'the three kernels');
  let built = 0;
  for (const spec of EAGLE_WGSL_KERNELS) {
    assert(spec.builds.length > 0, `${spec.name} lists its builds`);
    for (const variant of VARIANTS) {
      for (const opts of spec.builds) {
        const label = `${spec.name} ${variant} ${JSON.stringify(opts)}`;
        const text = spec.wgslFor(variant, opts);
        const code = noComments(text);
        built += 1;
        assert(text.includes('@compute @workgroup_size('), `${label}: compute entry`);
        assert(/fn main\(/.test(text), `${label}: fn main`);
        assert(!/enable\s+f16\s*;/.test(code) && !/\bf16\b/.test(code) && !/vec\d<f16>/.test(code), `${label}: no f16 anywhere`);
        assert(!/undefined|NaN|\[object|Infinity/.test(text), `${label}: no JS leakage`);
        assert(braceBalance(text), `${label}: balanced braces`);
        assert(!text.includes('${'), `${label}: no unexpanded template`);
        // Reduction policy.
        const usesReduce = spec.name !== 'eagle-argmax';
        if (usesReduce && variant === 'subgroup') {
          assert(code.includes('enable subgroups;') && code.includes('sgSum32') && code.includes('subgroupShuffleXor'), `${label}: butterfly build`);
          assert(!code.includes('mmScratch'), `${label}: no scratch under subgroups`);
          assert(code.indexOf('enable subgroups;') < code.indexOf('struct '), `${label}: the enable directive leads the module`);
        } else if (usesReduce) {
          assert(code.includes('var<workgroup> mmScratch'), `${label}: scratch tree build`);
          assert(!code.includes('enable subgroups') && !code.includes('subgroupShuffleXor'), `${label}: no subgroup ops in the fallback`);
        } else {
          assert(!code.includes('enable subgroups') && !code.includes('subgroup'), `${label}: argmax needs no subgroups`);
        }
        // Uniformity, scoping, bindings, workgroup memory.
        equal(nonUniformSyncs(text, DIVERGENT), [], `${label}: every barrier and reduction is in uniform control flow`);
        equal(duplicateDeclarations(text), [], `${label}: no redeclared names`);
        assert(workgroupBytesOf(text) <= 16384, `${label}: workgroup memory ${workgroupBytesOf(text)} B within 16 KiB`);
        const b = declaredBindings(text);
        const kinds = kindsFor(spec.name, opts);
        equal(b.map((x) => x.index), kinds.map((_, i) => i), `${label}: binding indices are 0..n-1`);
        equal(b.map((x) => x.kind), [...kinds], `${label}: binding kinds match the exported metadata`);
        assert(b.at(-1)!.kind === 'uniform', `${label}: the params block is the last binding`);
      }
    }
  }
  assert(built === 2 * (1 + 8 + 2), `${built} builds linted`);
  // The argmax text does not depend on the reduce policy: an index tie break is not a butterfly's job.
  for (const stage of ['partial', 'final'] as const) equal(eagleArgmaxWgsl('subgroup', { stage }), eagleArgmaxWgsl('workgroup', { stage }), `argmax ${stage} is policy independent`);
});

await check('14 EAGLE WGSL: group size, activation and mode specialise the text; bad inputs throw', async () => {
  const g32 = eagleQgemv4Wgsl('subgroup', { groupSize: 32 });
  const g128 = eagleQgemv4Wgsl('subgroup', { groupSize: 128 });
  assert(g32.includes('wi >> params.groupWordShift') && g32.includes('groupSize 32: one scale per 4 words, so the scale index is wi >> 2'), 'group 32 shift comment');
  assert(g128.includes('groupSize 128: one scale per 16 words, so the scale index is wi >> 4'), 'group 128 shift comment');
  const silu = eagleQgemv4Wgsl('subgroup', { mode: 'gateup', activation: 'silu' });
  const gelu = eagleQgemv4Wgsl('subgroup', { mode: 'gateup', activation: 'gelu' });
  assert(silu.includes('v / (1.0 + exp(-v))') && !silu.includes('tanh'), 'silu text');
  assert(gelu.includes('tanh(inner)') && gelu.includes('clamp(0.7978845608028654'), 'gelu text, clamped against tanh overflow');
  assert(silu.includes('var accA = 0.0;') && silu.includes('var accB = 0.0;') && silu.includes('out[row] = actFn(sumA) * sumB;'), 'the fused gate times up epilogue');
  assert(silu.includes('wq2') && silu.includes('scales2'), 'the second weight matrix');
  const resid = eagleQgemv4Wgsl('subgroup', { mode: 'residual' });
  assert(resid.includes('out[row] = sum + resid[row + params.residOffset];') && /var<storage, read> resid: array<f32>/.test(resid), 'the residual epilogue reads f32');
  const plain = eagleQgemv4Wgsl('subgroup');
  assert(plain.includes('out[row] = sum;') && !plain.includes('resid['), 'the plain epilogue');
  // The store is the only divergent block and the reduction sits above it.
  assert(plain.indexOf('mmSum(acc, lid)') < plain.indexOf('if (lane == 0u && row < params.rows)'), 'reduction before the divergent store');
  // One subgroup a row, four rows a workgroup, and K is walked a word per lane per step.
  assert(plain.includes('@workgroup_size(128)') && plain.includes('group * 4u + vsg') && plain.includes('wi = wi + 32u'), 'rows per workgroup and lane stride');
  assert(plain.includes('min(row, params.rows - 1u)'), 'out of range rows read a clamped row, never past the buffer');
  // The rmsnorm kernel writes the concatenation at an offset and dequantises the embed row.
  const rms = eagleRmsnormFuseWgsl('subgroup');
  assert(rms.includes('outBuf[params.embedOffset + i]') && rms.includes('tokBuf[params.tokenSlot]') && rms.includes('params.useEmbed != 0u'), 'fused embedding concatenation');
  assert(rms.includes('1.0 / sqrt(total / f32(params.n) + params.eps)'), 'rsqrt is an explicit reciprocal square root');
  // The final argmax stage writes the chain's two outputs.
  const fin = eagleArgmaxWgsl('subgroup', { stage: 'final' });
  assert(fin.includes('outTargets[params.step] = tgt;') && fin.includes('tokBuf[params.step + 1u]') && fin.includes('select(idx, lut[idx], params.useLut != 0u)'), 'argmax final outputs');
  assert(fin.includes('oi < bi') && eagleArgmaxWgsl('subgroup').includes('oi < bi'), 'the lowest index wins a tie');
  await throws(() => eagleQgemv4Wgsl('subgroup', { groupSize: 64 as never }), /groupSize must be 32 or 128/, 'group 64');
  // The lint itself is not vacuous: a barrier under a lane dependent branch is reported.
  const bad = `fn f(lid: u32) {\n  if (lid < 4u) {\n    workgroupBarrier();\n  }\n}\n`;
  assert(nonUniformSyncs(bad, DIVERGENT).length === 1, 'the uniformity lint catches a divergent barrier');
  assert(duplicateDeclarations('fn f() {\n let a = 1;\n let a = 2;\n}').length === 1, 'the scope lint catches a redeclaration');
});

// ================================================================== recording fake GPU device

interface Recorded {
  dispatches: { pipeline: string; groups: [number, number, number] }[];
  writes: { label: string; bytes: Uint8Array }[];
  submits: number;
  pipelines: string[];
  buffers: { label: string; size: number; usage: number; destroyed: boolean }[];
}
function fakeDevice(features: string[], readback: number[]): { device: GPUDevice; rec: Recorded } {
  const rec: Recorded = { dispatches: [], writes: [], submits: 0, pipelines: [], buffers: [] };
  const device = {
    features: new Set(features),
    queue: {
      writeBuffer(buf: { label: string }, _offset: number, data: ArrayBuffer | ArrayBufferView, dataOffset?: number, size?: number) {
        const view = data instanceof ArrayBuffer ? new Uint8Array(data, dataOffset ?? 0, size) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        rec.writes.push({ label: buf.label, bytes: view.slice() });
      },
      submit() { rec.submits += 1; },
    },
    createBuffer(d: { label?: string; size: number; usage: number }) {
      const entry = { label: d.label ?? '', size: d.size, usage: d.usage, destroyed: false };
      rec.buffers.push(entry);
      return {
        label: d.label ?? '', size: d.size,
        destroy() { entry.destroyed = true; },
        async mapAsync() { /* resolved */ },
        getMappedRange(_o?: number, n?: number) { const ab = new ArrayBuffer(n ?? d.size); new Uint32Array(ab).set(readback.slice(0, Math.floor((n ?? d.size) / 4))); return ab; },
        unmap() { /* no-op */ },
      };
    },
    createBindGroupLayout: (d: { entries: unknown[] }) => ({ entries: d.entries }),
    createPipelineLayout: (d: unknown) => d,
    createShaderModule: (d: { code: string }) => ({ code: d.code, async getCompilationInfo() { return { messages: [] }; } }),
    createComputePipeline(d: { label: string; compute: { module: { code: string } } }) {
      rec.pipelines.push(d.label);
      return { label: d.label, code: d.compute.module.code };
    },
    createBindGroup: (d: unknown) => d,
    createCommandEncoder: () => ({
      beginComputePass() {
        let current = '';
        return {
          setPipeline(p: { label: string }) { current = p.label; },
          setBindGroup() { /* no-op */ },
          dispatchWorkgroups(x: number, y = 1, z = 1) { rec.dispatches.push({ pipeline: current, groups: [x, y, z] }); },
          end() { /* no-op */ },
        };
      },
      copyBufferToBuffer() { /* no-op */ },
      finish: () => ({}),
    }),
    pushErrorScope() { /* no-op */ },
    async popErrorScope() { return null; },
  };
  return { device: device as unknown as GPUDevice, rec };
}

await check('15 GpuNeuralDrafter plans nine dispatches a step, one submission and one readback, on a recording device', async () => {
  const model = smallModel();
  const { device, rec } = fakeDevice(['subgroups'], [77, 88, 99, 111]);
  const drafter = createNeuralDrafter(device, model, { initialK: 3, name: 'gpu-test' });
  assert(drafter instanceof GpuNeuralDrafter && drafter.name === 'gpu-test', 'the factory builds a GpuNeuralDrafter');
  equal(drafter.reduceVariant, 'subgroup', "'auto' picks the subgroup build when the feature exists");
  await drafter.ready;
  // Five pipelines per policy: rmsnorm, three GEMV modes, argmax x2 (partial and final).
  equal(rec.pipelines.length, 6, 'rmsnorm, plain / residual / gateup GEMV, argmax partial and final');
  assert(drafter.vramBytes > 0 && drafter.stats().modelVramBytes === drafter.vramBytes, 'VRAM is reported');
  // Silent until a hidden state arrives.
  equal(await drafter.propose([5], 3), [], 'no hidden state yet, nothing proposed');
  equal(drafter.stats().skippedStale, 1, 'counted as a stale skip');
  drafter.setLastHidden(new Float32Array(64));
  const tok = model.draftToTarget![21]!;
  const before = rec.dispatches.length;
  const out = await drafter.propose([1, 2, tok], 3);
  equal(out, [77, 88, 99], 'the readback is the K target ids');
  const mine = rec.dispatches.slice(before);
  equal(mine.length, 27, 'K = 3 steps of nine dispatches');
  const order = mine.slice(0, 9).map((d) => d.pipeline.replace('eagle ', ''));
  equal(order, ['rmsnorm', 'qgemv4-plain', 'rmsnorm', 'qgemv4-gateup', 'qgemv4-residual', 'rmsnorm', 'qgemv4-plain', 'argmax-partial', 'argmax-final'], 'the step order');
  equal(mine.slice(9, 18).map((d) => d.pipeline), mine.slice(0, 9).map((d) => d.pipeline), 'every step is the same nine');
  // Grid sizes: rows / 4 workgroups for a GEMV, one workgroup for a norm and the final argmax.
  equal(mine[1]!.groups, [16, 1, 1], 'fc: 64 rows, 4 a workgroup');
  equal(mine[3]!.groups, [24, 1, 1], 'gate and up: 96 rows');
  equal(mine[6]!.groups, [32, 1, 1], 'lm_head: 128 rows');
  equal(mine[7]!.groups, [1, 1, 1], 'argmax partial: 128 logits in one chunk');
  assert(mine.every((d) => d.groups.every((v) => v >= 1)), 'every grid is positive');
  equal(rec.submits >= 1, true, 'submitted');
  // The embed row of the last token is written to tokBuf slot 0 as its draft index.
  const rowWrite = rec.writes.filter((w) => w.label === 'eagle tok').map((w) => new Uint32Array(w.bytes.buffer, w.bytes.byteOffset, 1)[0]);
  equal(rowWrite[rowWrite.length - 1], 21, 'the embed row is the draft index of the last token');
  // A stale hidden stays silent after a proposal (it was consumed), unless reuseHidden.
  equal(await drafter.propose([1, 2, tok], 3), [], 'hidden state is consumed by a proposal');
  // K follows want and the adaptive K.
  drafter.setLastHidden(new Float32Array(64));
  const k1 = rec.dispatches.length;
  await drafter.propose([4], 1);
  equal(rec.dispatches.length - k1, 9, 'want 1 runs one step');
  const st = drafter.stats();
  equal([st.drafts, st.draftSteps], [2, 4], 'draft counters');
  assert(st.totalDraftMs >= 0 && st.meanMsPerDraftToken >= 0, 'latency counters');
  drafter.dispose();
  assert(rec.buffers.every((b) => b.destroyed), 'dispose destroys every buffer it created');
  await throws(() => drafter.setLastHidden(new Float32Array(64)), /disposed/, 'use after dispose');
});

await check('16 GpuNeuralDrafter: reduce policy selection, MTP and embed wiring, hidden from a GPU buffer', async () => {
  await throws(() => createNeuralDrafter(fakeDevice([], []).device, smallModel(), { reduce: 'subgroup' }), /subgroups device feature/, 'the subgroup build needs the feature');
  const wg = fakeDevice([], [5, 6, 7, 8]);
  const d = createNeuralDrafter(wg.device, smallModel({ hasFcFusion: false, hiddenSize: 128, intermediateSize: 128, groupSize: 128, seed: 6 }), { reduce: 'auto' });
  equal(d.reduceVariant, 'workgroup', "'auto' falls back to the workgroup reduction without the feature");
  await d.ready;
  d.setLastHidden(new Float32Array(128));
  equal(await d.propose([9, 9], 4), [5, 6], 'K starts at min(2, maxDraftSteps)');
  // The MTP head without an embed table runs plain fc, with no residual dispatch.
  const labels = wg.rec.dispatches.slice(0, 9).map((x) => x.pipeline.replace('eagle ', ''));
  equal(labels[1], 'qgemv4-plain', 'MTP without embed: fc is a plain GEMV');
  // A GPU buffer hidden is copied, not read back.
  const gpuHidden = { size: 128 * 4 } as unknown as GPUBuffer;
  d.setLastHidden(gpuHidden);
  equal((await d.propose([1, 2], 1)).length, 1, 'a GPU buffer hidden state drafts');
  await throws(() => d.setLastHidden({ size: 8 } as unknown as GPUBuffer), /buffer holds 8 bytes/, 'a buffer that is too small');
  await throws(() => d.setLastHidden(new Float32Array(3)), /3 values, expected 128/, 'a wrong width');
  d.dispose();
  // MTP with an embed table adds the residual add as a fc epilogue.
  const withEmbed = fakeDevice(['subgroups'], [1, 2, 3, 4]);
  const e = createNeuralDrafter(withEmbed.device, smallModel({ vocabSize: 256, draftVocabSize: 256, hasFcFusion: false, withEmbed: true, seed: 7 }), { reuseHidden: true, initialK: 1 });
  e.setLastHidden(new Float32Array(64));
  await e.propose([3], 1);
  equal(withEmbed.rec.dispatches[1]!.pipeline.replace('eagle ', ''), 'qgemv4-residual', 'MTP with embed: fc adds the embedding as a residual');
  equal((await e.propose([3], 1)).length, 1, 'reuseHidden proposes again from the same hidden state');
  // Hot vocabulary: the LUT buffer is uploaded and the argmax final stage is told to use it.
  assert(wg.rec.buffers.some((b) => b.label === 'eagle draft_to_target'), 'the LUT is a GPU buffer');
  e.dispose();
});

// ============================================================================ the CPU neural drafter

await check('17 neural drafter protocol on the CPU backend: staleness, K bounds, adaptive K, circuit breaker, stats', async () => {
  const model = smallModel();
  const hidden = Float32Array.from({ length: 64 }, (_, i) => Math.sin(i));
  const d = createCpuNeuralDrafter(model, { initialK: 2, maxK: 4, missCooldownThreshold: 2, cooldownSteps: 3 });
  assert(d instanceof CpuNeuralDrafter && d.name.startsWith('neural-eagle-cpu'), 'name');
  equal(await d.propose([1, 2, 3], 3), [], 'silent before a hidden state');
  d.setLastHidden(hidden);
  const want = eagleForwardCpu(model, hidden, 3, 4).tokens;
  equal(await d.propose([1, 2, 3], 3), want.slice(0, 2), 'K = min(want, currentK) = 2, and the tokens are the f64 reference chain');
  equal(await d.propose([1, 2, 3], 3), [], 'a proposal consumes the hidden state');
  d.setLastHidden(hidden);
  equal(await d.propose([1, 2, 3], 1), want.slice(0, 1), 'want caps the draft');
  equal(await d.propose([], 3), [], 'no tokens, nothing to embed');
  d.setLastHidden(hidden);
  equal(await d.propose([1], 0), [], 'want 0');
  // Adaptive K: full acceptance ramps, a miss halves, a partial acceptance settles at the accepted length.
  const k = (): number => d.stats().currentK;
  equal(k(), 2, 'starts at 2');
  d.onOutcome(2, 2); equal(k(), 3, 'a full acceptance ramps');
  d.onOutcome(3, 3); d.onOutcome(4, 4); equal(k(), 4, 'capped at maxK');
  d.onOutcome(4, 1); equal(k(), 1, 'a partial acceptance settles at the accepted length');
  d.onOutcome(1, 1); d.onOutcome(2, 2); equal(k(), 3, 'ramps again');
  d.onOutcome(3, 0); equal(k(), 1, 'a miss halves: floor(3 / 2)');
  d.onOutcome(0, 0); equal(k(), 1, 'a pass that proposed nothing changes nothing');
  // Circuit breaker: two consecutive misses open it for three passes.
  d.setLastHidden(hidden);
  d.onOutcome(1, 0);
  equal(d.stats().cooldownLeft, 3, 'the second consecutive miss opens the breaker');
  for (let i = 0; i < 3; i += 1) { d.setLastHidden(hidden); equal(await d.propose([1, 2, 3], 3), [], `cooldown pass ${i} proposes nothing`); }
  equal(d.stats().skipped, 3, 'three skipped passes');
  d.setLastHidden(hidden);
  assert((await d.propose([1, 2, 3], 3)).length > 0, 'proposing resumes after the cooldown');
  const s = d.stats();
  assert(s.drafts >= 3 && s.draftSteps >= 4 && s.totalDraftMs >= 0 && s.modelVramBytes === 0, 'CPU stats');
  assert(s.proposed > 0 && s.accepted <= s.proposed && s.acceptanceRate >= 0 && s.acceptanceRate <= 1, 'acceptance telemetry');
  assert(s.rejectedPasses >= 2, 'rejections counted');
  // reuseHidden keeps drafting from one hidden state; resetPolicy clears counters and K.
  const r = createCpuNeuralDrafter(model, { reuseHidden: true });
  r.setLastHidden(hidden);
  assert((await r.propose([5], 2)).length === 2 && (await r.propose([5], 2)).length === 2, 'reuseHidden');
  r.resetPolicy();
  equal([r.stats().drafts, r.stats().currentK], [0, 2], 'resetPolicy');
  await throws(() => r.setLastHidden(new Float32Array(5)), /5 values, expected 64/, 'a wrong hidden width');
  await throws(() => r.setLastHidden({} as GPUBuffer), /Float32Array or Float64Array/, 'a GPU buffer is not a CPU hidden');
  // A drafter that needs a hidden state for a model without one is still a valid Drafter.
  const asDrafter: Drafter = r;
  assert(typeof asDrafter.propose === 'function' && typeof asDrafter.onOutcome === 'function', 'implements Drafter');
});

// ==================================================================== speculative loop integration

const mix = (x: number): number => {
  let h = x >>> 0;
  h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
  return h >>> 0;
};
/** A deterministic target whose next token is noise: only a drafter that knows the reference can hit it. */
const target = (p: readonly number[]): number => 200 + (mix(p.length * 2654435761 + p[p.length - 1]!) % 5000);
const PROMPT = [11, 12, 13, 14, 15, 16, 17];
function referenceSequence(extra: number): number[] {
  const seq = PROMPT.slice();
  for (let i = 0; i < extra; i += 1) seq.push(target(seq));
  return seq;
}

async function runSpec(drafter: Drafter, budget: number, maxColumns: number): Promise<{ tokens: number[]; stats: ReturnType<typeof emptySpeculationStats>; verifies: number }> {
  const known = PROMPT.slice();
  let verifies = 0;
  const decode = async (prev: number, position: number): Promise<number> => { known.length = position; known.push(prev); return target(known); };
  const verify = async (tokens: readonly number[], position: number): Promise<number[]> => {
    verifies += 1;
    known.length = position;
    const answer: number[] = [];
    for (const t of tokens) { known.push(t); answer.push(target(known)); }
    return answer;
  };
  const stats = emptySpeculationStats();
  const tokens: number[] = [];
  for await (const s of runSpeculativeLoop({
    firstToken: target(PROMPT), maxNewTokens: budget, eosIds: new Set<number>(), startPosition: PROMPT.length, history: PROMPT,
    maxColumns, isAborted: () => false, drafter, decode, verify, stats,
  })) tokens.push(s.token);
  return { tokens, stats, verifies };
}

await check('18 oracle drafter: 60 / 75 / 85 / 95 percent acceptance, measured, with 100 percent greedy parity', async () => {
  const budget = 6000;
  const ref = referenceSequence(budget + 8);
  const truth = ref.slice(PROMPT.length, PROMPT.length + budget);
  // Plain greedy through the real loop, to compare against both the reference and the speculative runs.
  const plain: number[] = [];
  const known = PROMPT.slice();
  for await (const s of runGreedyLoop({
    firstToken: target(PROMPT), maxNewTokens: 500, eosIds: new Set<number>(), startPosition: PROMPT.length, isAborted: () => false,
    decode: async (prev, position) => { known.length = position; known.push(prev); return target(known); },
  })) plain.push(s.token);
  equal(plain, truth.slice(0, 500), 'the reference sequence is what the plain loop emits');
  for (const alpha of [0.6, 0.75, 0.85, 0.95]) {
    for (const maxColumns of [2, 4]) {
      const oracle = createOracleSimulatedDrafter(ref, alpha, 17);
      const run = await runSpec(oracle, budget, maxColumns);
      equal(run.tokens, truth, `alpha ${alpha}/cols ${maxColumns}: the emitted tokens are exactly the greedy tokens`);
      const st = oracle.stats();
      const width = maxColumns - 1;
      assert(st.passes > 100, `alpha ${alpha}: ${st.passes} verify passes`);
      assert(Math.abs(st.perTokenAcceptance - alpha) < 0.03, `alpha ${alpha}/cols ${maxColumns}: realised per token acceptance ${st.perTokenAcceptance.toFixed(4)}`);
      const meanAccepted = st.accepted / st.passes;
      assert(Math.abs(meanAccepted - expectedAcceptedPerPass(alpha, width)) < 0.06, `alpha ${alpha}/cols ${maxColumns}: mean accepted ${meanAccepted.toFixed(3)} vs ${expectedAcceptedPerPass(alpha, width).toFixed(3)}`);
      equal(run.stats.acceptedDrafts, st.accepted, 'the loop and the drafter agree on accepted drafts');
      equal(run.stats.draftedTokens, st.proposed, 'and on proposed drafts');
      equal(run.verifies, st.passes, 'one outcome per verify pass');
    }
  }
  // The extremes: always right never rejects, always wrong always rejects, and neither changes a token.
  const always = createOracleSimulatedDrafter(ref, 1, 1);
  const a = await runSpec(always, 400, 4);
  equal(a.tokens, truth.slice(0, 400), 'alpha 1 emits the greedy tokens');
  equal(always.stats().rejectedPasses, 0, 'alpha 1 never rejects');
  equal(a.stats.tokens / a.stats.passes > 3.9, true, 'and emits about K + 1 tokens a pass');
  const never = createOracleSimulatedDrafter(ref, 0, 1);
  const n = await runSpec(never, 400, 4);
  equal(n.tokens, truth.slice(0, 400), 'alpha 0 still emits the greedy tokens');
  equal(never.stats().accepted, 0, 'alpha 0 accepts nothing');
  equal(n.stats.tokens, n.stats.passes, 'one token a pass, the plain rate');
});

await check('19 oracle drafter: deterministic per position, seed sensitive, bounded by the reference, validated', async () => {
  const ref = referenceSequence(300);
  const a = createOracleSimulatedDrafter(ref, 0.7, 5);
  const b = createOracleSimulatedDrafter(ref, 0.7, 5);
  const c = createOracleSimulatedDrafter(ref, 0.7, 6);
  const history = ref.slice(0, 120);
  equal(a.propose(history, 3), b.propose(history, 3), 'same seed, same proposal');
  equal(a.propose(history, 3), a.propose(history, 3), 'the same position always answers the same');
  let differs = 0;
  for (let n = 20; n < 200; n += 1) if (JSON.stringify(a.propose(ref.slice(0, n), 3)) !== JSON.stringify(c.propose(ref.slice(0, n), 3))) differs += 1;
  assert(differs > 40, `a different seed makes different mistakes (${differs} of 180 positions)`);
  const wrong = (d: Drafter, n: number): number => (d.propose(ref.slice(0, n), 1) as number[])[0]! === ref[n] ? 0 : 1;
  let misses = 0;
  for (let n = 20; n < 280; n += 1) misses += wrong(a, n);
  assert(misses > 40 && misses < 120, `about 30 percent wrong slots: ${misses} of 260`);
  for (let n = 20; n < 280; n += 1) {
    const p = a.propose(ref.slice(0, n), 3) as number[];
    assert(p.every((t) => Number.isInteger(t) && t >= 0), 'proposals are valid token ids');
    p.forEach((t, i) => { if (t !== ref[n + i]) assert(t > ref[n + i]!, 'a wrong slot is never the true token'); });
  }
  equal(a.propose(ref.slice(0, ref.length - 1), 3).length, 1, 'the reference ends: draft only what exists');
  equal(a.propose(ref, 3), [], 'past the end, nothing');
  equal(a.propose(ref.slice(0, 50), 0), [], 'want 0');
  equal(a.name, 'oracle-70', 'name');
  close(expectedAcceptedPerPass(0.75, 3), 0.75 + 0.5625 + 0.421875, 'expected accepted per pass is a geometric sum', 1e-12);
  equal([expectedAcceptedPerPass(1, 3), expectedAcceptedPerPass(0, 3)], [3, 0], 'extremes');
  await throws(() => createOracleSimulatedDrafter(ref, 1.2, 1), /targetAcceptRate/, 'alpha above 1');
  await throws(() => createOracleSimulatedDrafter(ref, -0.1, 1), /targetAcceptRate/, 'negative alpha');
  const s = a.stats();
  equal([s.proposed, s.accepted, s.passes], [0, 0, 0], 'stats start at zero');
  a.onOutcome(3, 3); a.onOutcome(3, 1); a.onOutcome(0, 0);
  equal(a.stats().rejectedPasses, 1, 'a partial acceptance is a rejected pass');
  close(a.stats().perTokenAcceptance, 4 / 5, 'accepted over accepted plus rejections', 1e-12);
});

await check('20 a neural drafter inside the speculative loop is lossless whatever it proposes', async () => {
  const model = smallModel({ vocabSize: 6000, draftVocabSize: 128, seed: 21 });
  // The drafter's hidden input is the engine's job; here a fresh pseudo hidden each pass stands in.
  const inner = createCpuNeuralDrafter(model, { initialK: 3, maxK: 3 });
  let calls = 0;
  const wrapped: Drafter = {
    name: inner.name,
    propose: (tokens, want) => {
      calls += 1;
      inner.setLastHidden(Float32Array.from({ length: 64 }, (_, i) => Math.sin(calls * 0.37 + i)));
      return inner.propose(tokens, want);
    },
    onOutcome: (p, a) => inner.onOutcome(p, a),
  };
  const budget = 300;
  const truth = referenceSequence(budget + 5).slice(PROMPT.length, PROMPT.length + budget);
  const run = await runSpec(wrapped, budget, 4);
  equal(run.tokens, truth, 'a drafter that is noise cannot change a token');
  assert(run.stats.proposedDrafts > 0, 'it did propose');
  assert(inner.stats().draftSteps > 0 && inner.stats().rejectedPasses > 0, 'and was rejected');
  // Its breaker opens on a model that is always wrong, so the loop falls back to plain decode passes.
  assert(run.stats.passes - run.stats.proposedDrafts > 0, 'the breaker produced plain decode passes');
  const verifyColumns = run.stats.draftedTokens / run.stats.proposedDrafts;
  assert(verifyColumns <= 3, 'never more than maxColumns - 1 drafts a pass');
});

// --------------------------------------------------------------------------- report

export async function main(): Promise<number> {
  const failed = results.filter((r) => !r.ok);
  for (const r of results) console.log(`${r.ok ? 'PASS' : 'FAIL'}  ${r.name}${r.ok ? '' : `\n      ${r.detail}`}`);
  console.log(`\n${results.length - failed.length}/${results.length} passed`);
  return failed.length === 0 ? 0 : 1;
}
