// SPDX-License-Identifier: Apache-2.0
// v0.4 persistent prefix state, offline: the blob format (src/decoder/prefixState.ts), its compatibility fingerprint and every refusal of
// validatePrefixState, the OPFS helper (src/decoder/prefixOpfs.ts) in Node (no OPFS: clean false / null) and over an in-memory OPFS double,
// and the default GGUF model fingerprint source (engine.ts ggufFingerprintSource). The GPU side (exportPrefix / importPrefix on a live engine,
// 64-token SHA parity after an OPFS round trip) is gated live in Chrome: scripts/bench-v040-chrome.mjs, research/receipts/v040_*.json.
import {
  PREFIX_STATE_MAGIC, PREFIX_STATE_VERSION, PrefixStateError, prefixPayloadBytes, prefixPayloadParts, prefixFingerprint, encodePrefixState, decodePrefixState, validatePrefixState,
  type PrefixStateLayout, type PrefixStateExpect,
} from '../../src/decoder/prefixState';
import { hasOpfs, savePrefixToOpfs, loadPrefixFromOpfs, deletePrefixFromOpfs, listPrefixesInOpfs, prefixOpfsFileName, PREFIX_OPFS_DIR } from '../../src/decoder/prefixOpfs';
import { ggufFingerprintSource } from '../../src/decoder/engine';

let passed = 0, failed = 0;
const assert = (c: unknown, m: string): void => { if (!c) throw new Error(m); };
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.stack ?? e.message : String(e)}`); failed++; }
}
async function rejects(p: Promise<unknown> | (() => unknown), code: string, what: string): Promise<void> {
  try { await (typeof p === 'function' ? p() : p); } catch (e) {
    assert(e instanceof PrefixStateError, `${what}: threw ${String(e)}, not a PrefixStateError`);
    assert((e as PrefixStateError).code === code, `${what}: code ${(e as PrefixStateError).code}, want ${code}`);
    return;
  }
  throw Error(`${what}: did not throw ${code}`);
}

// A small hybrid layout: layers 0..2 DeltaNet, 3 attention, 4..6 DeltaNet, 7 attention (the Qwen3.5 3:1 pattern), 2 KV heads of 256.
const LAYOUT: PrefixStateLayout = { attnLayers: [3, 7], deltaLayers: [0, 1, 2, 4, 5, 6], kvHeads: 2, headDim: 256, kvElemBytes: 2, stateBytes: 4 * 1024, convBytes: 3 * 96 * 4 };
// The real Ternary-Bonsai-2-4B layout (32 layers, 8 attention, 4 KV heads, 32 value heads, 16 key heads).
const L4B: PrefixStateLayout = { attnLayers: [3, 7, 11, 15, 19, 23, 27, 31], deltaLayers: Array.from({ length: 32 }, (_, i) => i).filter((i) => i % 4 !== 3), kvHeads: 4, headDim: 256, kvElemBytes: 2,
  stateBytes: 32 * 128 * 128 * 4, convBytes: 3 * (2 * 16 + 32) * 128 * 4 };

function rand(n: number, seed: number): Uint8Array {
  const out = new Uint8Array(n); let s = seed >>> 0;
  for (let i = 0; i < n; i++) { s = (s * 1664525 + 1013904223) >>> 0; out[i] = s >>> 24; }
  return out;
}
const META = { modelFingerprint: 'a'.repeat(64), tier: 'fast-sg32-f16|apple|metal-3||Apple M1|limits=adapter', kernelBuildHash: 'b'.repeat(64), loraId: null as string | null, layout: LAYOUT };
const expectOf = (over: Partial<PrefixStateExpect> = {}): PrefixStateExpect => ({ modelFingerprint: META.modelFingerprint, tier: META.tier, kernelBuildHash: META.kernelBuildHash, loraId: null, layout: LAYOUT, maxContext: 4096, ...over });

export async function main(): Promise<number> {
  const ids = Array.from({ length: 37 }, (_, i) => (i * 7919) % 248_320);
  const payload = rand(prefixPayloadBytes(LAYOUT, ids.length), 7);
  let blob = new Uint8Array(0);

  await check('payload layout: parts are contiguous, in K heads, V heads per attention layer then state, conv per DeltaNet layer order, and cover payloadBytes', () => {
    const parts = prefixPayloadParts(LAYOUT, ids.length);
    let off = 0;
    for (const p of parts) { assert(p.off === off, `part ${p.kind} ${p.layer}.${p.head} at ${p.off}, want ${off}`); off += p.bytes; }
    assert(off === prefixPayloadBytes(LAYOUT, ids.length), `parts end at ${off}`);
    assert(parts.length === 2 * 2 * 2 + 6 * 2, `${parts.length} parts`);
    assert(parts[0].kind === 'k' && parts[2].kind === 'v' && parts[4].layer === 7 && parts[8].kind === 'state' && parts[9].kind === 'conv', 'part order');
    assert(parts.every((p) => p.off % 4 === 0 && p.bytes % 4 === 0), 'every part is 4 B aligned (copyBufferToBuffer / writeBuffer need it)');
    // The 4B at the Gate A prefix length: what a 1,400-token Apply prefix costs on disk.
    const b4 = prefixPayloadBytes(L4B, 1400);
    assert(b4 === 8 * 2 * 4 * 1400 * 512 + 24 * (32 * 16384 * 4 + 3 * 64 * 128 * 4), `4B payload ${b4}`);
    console.log(`       Ternary-Bonsai-2-4B, 1,400 tokens: ${(b4 / 1e6).toFixed(2)} MB payload (KV ${(8 * 2 * 4 * 1400 * 512 / 1e6).toFixed(2)} MB, DeltaNet ${(24 * (32 * 16384 * 4 + 3 * 64 * 128 * 4) / 1e6).toFixed(2)} MB)`);
  });

  await check('encode / decode round trip: frame, header, ids and payload come back exactly', async () => {
    blob = await encodePrefixState({ ...META, createdAt: '2026-12-18T00:00:00.000Z' }, ids, payload);
    const dv = new DataView(blob.buffer);
    assert(dv.getUint32(0, true) === PREFIX_STATE_MAGIC && dv.getUint32(4, true) === PREFIX_STATE_VERSION, 'magic and version');
    assert(String.fromCharCode(...blob.subarray(0, 4)) === 'YXPF', 'magic reads YXPF');
    const d = decodePrefixState(blob);
    assert(d.ids.length === ids.length && d.ids.every((v, i) => v === ids[i]), 'ids');
    assert(d.payload.length === payload.length && d.payload.every((v, i) => v === payload[i]), 'payload bytes');
    assert(d.header.tokens === ids.length && d.header.loraId === null && d.header.payloadBytes === payload.length && /^[0-9a-f]{64}$/.test(d.header.fingerprint) && /^[0-9a-f]{64}$/.test(d.header.payloadSha256), 'header');
    assert(d.payload.byteOffset % 4 === 0, 'payload starts 4 B aligned in the blob');
    await validatePrefixState(d, expectOf());
  });

  await check('fingerprint: deterministic, and any change in model, tier, kernel build, one token id or the adapter changes it', async () => {
    const f = { modelFingerprint: META.modelFingerprint, tier: META.tier, kernelBuildHash: META.kernelBuildHash, tokenIds: ids, loraId: null as string | null };
    const base = await prefixFingerprint(f);
    assert(base === await prefixFingerprint({ ...f, tokenIds: ids.slice() }), 'deterministic');
    const variants = [
      { ...f, modelFingerprint: 'c'.repeat(64) }, { ...f, tier: 'portable-wg-f16|apple|metal-3||Apple M1|limits=adapter' }, { ...f, tier: META.tier.replace('limits=adapter', 'limits=floor') },
      { ...f, kernelBuildHash: 'd'.repeat(64) }, { ...f, tokenIds: [...ids.slice(0, -1), ids[ids.length - 1] + 1] }, { ...f, tokenIds: ids.slice(0, -1) },
      { ...f, loraId: 'bonsai2_4b_apply_10mod_r32' }, { ...f, loraId: '' },
    ];
    const seen = new Set([base]);
    for (const v of variants) { const h = await prefixFingerprint(v); assert(!seen.has(h), `collision for ${JSON.stringify({ ...v, tokenIds: v.tokenIds.length })}`); seen.add(h); }
  });

  await check('validate refuses a blob from another model, tier, kernel build, adapter or layout, naming the reason, before any byte is used', async () => {
    const d = decodePrefixState(blob);
    await rejects(validatePrefixState(d, expectOf({ modelFingerprint: 'e'.repeat(64) })), 'MODEL_MISMATCH', 'other model');
    await rejects(validatePrefixState(d, expectOf({ tier: 'portable-wg-f32|x|y|z|w|limits=floor' })), 'TIER_MISMATCH', 'other tier');
    await rejects(validatePrefixState(d, expectOf({ kernelBuildHash: 'f'.repeat(64) })), 'KERNEL_MISMATCH', 'other kernels');
    await rejects(validatePrefixState(d, expectOf({ loraId: 'bonsai2_4b_apply_10mod_r32' })), 'ADAPTER_MISMATCH', 'adapter active, blob without');
    await rejects(validatePrefixState(d, expectOf({ layout: { ...LAYOUT, kvHeads: 4 } })), 'LAYOUT_MISMATCH', 'other layout');
    await rejects(validatePrefixState(d, expectOf({ maxContext: 32 })), 'CONTEXT', 'context too small');
    const withAdapter = decodePrefixState(await encodePrefixState({ ...META, loraId: 'bonsai2_4b_apply_10mod_r32' }, ids, payload));
    await rejects(validatePrefixState(withAdapter, expectOf()), 'ADAPTER_MISMATCH', 'blob with adapter, none active');
    await rejects(validatePrefixState(withAdapter, expectOf({ loraId: 'bonsai2_4b_dom_pi_10mod_r32' })), 'ADAPTER_MISMATCH', 'other adapter');
    await validatePrefixState(withAdapter, expectOf({ loraId: 'bonsai2_4b_apply_10mod_r32' }));
  });

  await check('tampering: an edited state byte (TAMPERED), an edited token id or header field (FINGERPRINT_MISMATCH), truncation and garbage (BOUNDS, BAD_MAGIC, BAD_VERSION, BAD_HEADER)', async () => {
    const flip = blob.slice(); flip[flip.length - 5] ^= 0x40;
    await rejects(validatePrefixState(decodePrefixState(flip), expectOf()), 'TAMPERED', 'payload byte flipped');
    const d0 = decodePrefixState(blob), idsOff = d0.payload.byteOffset - 4 * ids.length;
    const idEdit = blob.slice(); new DataView(idEdit.buffer).setUint32(idsOff, ids[0] + 1, true);
    await rejects(validatePrefixState(decodePrefixState(idEdit), expectOf()), 'FINGERPRINT_MISMATCH', 'token id edited');
    // Re-stamp the header with another model name of the same length: the named check passes (the expectation is edited to match), the fingerprint does not.
    const hl = new DataView(blob.buffer).getUint32(8, true), hdr = JSON.parse(new TextDecoder().decode(blob.subarray(12, 12 + hl)));
    hdr.modelFingerprint = 'c'.repeat(64);
    const hj = new TextEncoder().encode(JSON.stringify(hdr));
    assert(hj.length === hl, 'same header length');
    const hdrEdit = blob.slice(); hdrEdit.set(hj, 12);
    await rejects(validatePrefixState(decodePrefixState(hdrEdit), expectOf({ modelFingerprint: 'c'.repeat(64) })), 'FINGERPRINT_MISMATCH', 'header model edited');
    await rejects(() => decodePrefixState(blob.subarray(0, blob.length - 1)), 'BOUNDS', 'truncated by one byte');
    await rejects(() => decodePrefixState(new Uint8Array([...blob, 0, 0, 0, 0])), 'BOUNDS', 'four trailing bytes');
    await rejects(() => decodePrefixState(new Uint8Array(8)), 'BAD_MAGIC', 'too short');
    const badMagic = blob.slice(); badMagic[0] = 0x00;
    await rejects(() => decodePrefixState(badMagic), 'BAD_MAGIC', 'magic');
    const badVer = blob.slice(); new DataView(badVer.buffer).setUint32(4, 99, true);
    await rejects(() => decodePrefixState(badVer), 'BAD_VERSION', 'version');
    const badLen = blob.slice(); new DataView(badLen.buffer).setUint32(8, 0xfffffff0, true);
    await rejects(() => decodePrefixState(badLen), 'BOUNDS', 'header length past the blob');
    const badJson = blob.slice(); badJson[12] = 0x7b + 1;
    await rejects(() => decodePrefixState(badJson), 'BAD_HEADER', 'header not JSON');
    await rejects(() => decodePrefixState('YXPF' as unknown as Uint8Array), 'BAD_HEADER', 'not a Uint8Array');
    // A payload hash check can be skipped for speed; the fingerprint is still checked.
    await validatePrefixState(decodePrefixState(flip), expectOf(), { checkPayloadHash: false });
    await rejects(encodePrefixState(META, ids, payload.subarray(1)), 'BOUNDS', 'encode with a short payload');
  });

  await check('OPFS helper in Node (no OPFS): hasOpfs false, save false, load null, delete false, list empty, nothing throws', async () => {
    assert(!hasOpfs(), 'Node has no navigator.storage.getDirectory');
    assert(await savePrefixToOpfs('apply-resume', blob) === false, 'save');
    assert(await loadPrefixFromOpfs('apply-resume') === null, 'load');
    assert(await deletePrefixFromOpfs('apply-resume') === false, 'delete');
    assert((await listPrefixesInOpfs()).length === 0, 'list');
  });

  await check('OPFS file names: safe characters kept, everything else %XX escaped, distinct keys never collide, bad keys refused', () => {
    assert(prefixOpfsFileName('apply-resume_v1.0') === 'apply-resume_v1.0.yxpf', 'plain key');
    assert(prefixOpfsFileName('a/b c') === 'a%2Fb%20c.yxpf', 'slash and space');
    assert(prefixOpfsFileName('..') === '%2E%2E.yxpf' && prefixOpfsFileName('.') === '%2E.yxpf', 'dot names');
    assert(prefixOpfsFileName('é') === '%C3%A9.yxpf', 'UTF-8 bytes');
    assert(prefixOpfsFileName('a%2Fb') !== prefixOpfsFileName('a/b'), 'an escaped-looking key stays distinct');
    let n = 0; for (const k of ['', 'x'.repeat(201)]) { try { prefixOpfsFileName(k); } catch { n++; } }
    assert(n === 2, 'empty and over-long keys refused');
  });

  await check('OPFS round trip over an in-memory OPFS double: save, overwrite, load exact bytes, list decoded keys, delete, missing key', async () => {
    const files = new Map<string, Uint8Array>();
    let dirMade = false;
    const nf = () => Object.assign(new Error('missing'), { name: 'NotFoundError' });
    const sub = {
      async getFileHandle(name: string, o?: { create?: boolean }) {
        if (!files.has(name) && !o?.create) throw nf();
        if (!files.has(name)) files.set(name, new Uint8Array(0));
        return {
          async createWritable() { let buf = new Uint8Array(0); return { async write(b: Uint8Array) { const n = new Uint8Array(buf.length + b.length); n.set(buf); n.set(b, buf.length); buf = n; }, async close() { files.set(name, buf); }, async abort() {} }; },
          async getFile() { const b = files.get(name)!; return { async arrayBuffer() { return b.slice().buffer; } }; },
        };
      },
      async removeEntry(name: string) { if (!files.delete(name)) throw nf(); },
      async *entries() { for (const k of files.keys()) yield [k, {}]; },
    };
    const root = { async getDirectoryHandle(name: string, o?: { create?: boolean }) { assert(name === PREFIX_OPFS_DIR, `dir ${name}`); if (!dirMade && !o?.create) throw nf(); dirMade = true; return sub; } };
    const g = globalThis as unknown as { navigator?: unknown };
    const had = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    Object.defineProperty(globalThis, 'navigator', { value: { storage: { getDirectory: async () => root } }, configurable: true, writable: true });
    try {
      assert(hasOpfs(), 'the double is an OPFS');
      assert(await loadPrefixFromOpfs('resume') === null, 'load before the directory exists');
      assert(await savePrefixToOpfs('resume/é', blob.subarray(0, 100)) === true, 'save');
      assert(await savePrefixToOpfs('resume/é', blob) === true, 'overwrite');
      const back = await loadPrefixFromOpfs('resume/é');
      assert(back !== null && back.length === blob.length && back.every((v, i) => v === blob[i]), 'loaded bytes equal the saved blob');
      await validatePrefixState(decodePrefixState(back!), expectOf());
      await savePrefixToOpfs('other', blob.subarray(0, 16));
      const keys = await listPrefixesInOpfs();
      assert(keys.join('|') === 'other|resume/é', `keys ${keys.join('|')}`);
      assert(await deletePrefixFromOpfs('resume/é') === true && await deletePrefixFromOpfs('resume/é') === false, 'delete once');
      assert(await loadPrefixFromOpfs('resume/é') === null, 'gone after delete');
    } finally {
      if (had) Object.defineProperty(globalThis, 'navigator', had); else delete g.navigator;
    }
  });

  await check('default GGUF model fingerprint source: independent of metadata order, changes with any tensor type, shape, offset or scalar key', () => {
    const tensors = new Map([['blk.0.attn_qkv.weight', { name: 'blk.0.attn_qkv.weight', ne: [2560, 8192], type: 143, absOffset: 4096, byteLength: 1000 }], ['token_embd.weight', { name: 'token_embd.weight', ne: [2560, 248320], type: 143, absOffset: 8192, byteLength: 2000 }]]);
    const kv = new Map<string, unknown>([['general.architecture', 'qwen35'], ['qwen35.block_count', 32], ['tokenizer.ggml.tokens', Array.from({ length: 100 }, (_, i) => `t${i}`)]]);
    const f = { version: 3, alignment: 32, dataStart: 4096, kv: kv as any, tensors: tensors as any };
    const a = ggufFingerprintSource(f);
    const kvRev = new Map([...kv].reverse());
    assert(ggufFingerprintSource({ ...f, kv: kvRev as any }) === a, 'metadata order does not matter');
    const t2 = new Map(tensors); t2.set('token_embd.weight', { ...tensors.get('token_embd.weight')!, type: 42 });
    assert(ggufFingerprintSource({ ...f, tensors: t2 as any }) !== a, 'tensor type');
    const t3 = new Map(tensors); t3.set('token_embd.weight', { ...tensors.get('token_embd.weight')!, absOffset: 8224 });
    assert(ggufFingerprintSource({ ...f, tensors: t3 as any }) !== a, 'tensor offset');
    const k2 = new Map(kv); k2.set('qwen35.block_count', 24);
    assert(ggufFingerprintSource({ ...f, kv: k2 as any }) !== a, 'scalar key');
    const k3 = new Map(kv); k3.set('tokenizer.ggml.tokens', Array.from({ length: 101 }, (_, i) => `t${i}`));
    assert(ggufFingerprintSource({ ...f, kv: k3 as any }) !== a, 'array length');
    assert(a.length < 20_000, 'arrays are summarized, not dumped');
  });

  console.log(`\nopfs-prefix: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
