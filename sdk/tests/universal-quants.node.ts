// SPDX-License-Identifier: Apache-2.0
// Offline verification of the universal quant coverage (Lane C): Q4_1, Q5_1, IQ4_NL, Q2_K, Q3_K on the GPU as K-quant / legacy kernels, and the ternary
// types PTQ1_0, TQ1_0, TQ2_0 as lossless load-time repacks into the PQ2_0 GPU block.
//   1. type ids, block geometry, GPU padding and word alignment of every new type;
//   2. CPU dequant against gguf-py `dequantize` (bit equal): embedded blocks and, with KQUANT_ORACLE_DIR, every block of the oracle files
//      (<dir>/<TYPE>.raw and <TYPE>.f32 written by the gguf-py script, 10,000 blocks per type);
//   3. TQ1_0 / TQ2_0 repack is lossless: the two PQ2_0 GPU blocks decode to exactly the CPU dequant of the source block, duplicated d, zero pads;
//   4. GPU row geometry: rowWords of ggmlGemvParams / ggmlEmbedParams equals the repacked bytes of a row for every K that is a block multiple (and a K that is not throws);
//   5. kernel text per tier for every new type: no subgroup op off the subgroup tier, no f16 on portable-wg-f32, workgroup memory <= 16,384 B, and the
//      PTQ1_0 kernels are the PQ2_0 text word for word.
import fs from 'node:fs';
import crypto from 'node:crypto';
import { GGML, GGML_TYPES, rowBytes } from '../../src/decoder/gguf/reader';
import { GPU_QUANTS, dequantTensor, repackForGpu, gpuRowWords, fileBytesOf } from '../../src/decoder/gguf/dequant';
import { ggmlGemvWgsl, ggmlGemvName, ggmlGemvRowTile, ggmlGemvParams, ggmlEmbedWgsl, ggmlEmbedParams, ggmlQ2GemvWgsl, q2FastEligible, typeFns, type GgmlMode } from '../../src/decoder/gguf/wgsl';
import { ggmlGemmWgsl, ggmlGemmSharedBytes } from '../../src/decoder/gguf/gemm';
import { randomBlocks } from '../../src/decoder/gguf/selftest';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
const strip = (w: string) => w.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
const hasSubgroup = (w: string) => { const s = strip(w); return /\benable\s+subgroups\b/.test(s) || /\bsubgroup[A-Z]\w*/.test(s) || /\bsubgroup_/.test(s); };
const hasF16 = (w: string) => { const s = strip(w); return /\benable\s+f16\b/.test(s) || /\bf16\b/.test(s) || /\d+\.\d+h\b/.test(s); };
function workgroupBytes(wgsl: string): number {
  const size: Record<string, number> = { f32: 4, u32: 4, f16: 2, 'vec4<f32>': 16, 'vec4<u32>': 16, 'vec4<f16>': 8 };
  let total = 0;
  for (const m of strip(wgsl).matchAll(/var<workgroup>\s+\w+\s*:\s*array<\s*([^,>]+(?:<[^>]*>)?)\s*,\s*(\d+)\s*>/g)) {
    const t = m[1].trim();
    if (!(t in size)) throw new Error('unknown workgroup element type ' + t);
    total += size[t] * Number(m[2]);
  }
  return total;
}
const sha256 = (u8: Uint8Array) => crypto.createHash('sha256').update(u8).digest('hex');
const bitsEqual = (a: Float32Array, b: Float32Array) => { const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length); let bad = 0; for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) bad++; return a.length === b.length ? bad : -1; };
const hex = (h: string) => Uint8Array.from(h.match(/../g)!.map((x) => parseInt(x, 16)));

const NEW = ['Q4_1', 'Q5_1', 'IQ4_NL', 'Q2_K', 'Q3_K', 'PTQ1_0', 'TQ1_0', 'TQ2_0'] as const;
const IDS: Record<string, number> = { Q4_1: 3, Q5_1: 7, Q2_K: 10, Q3_K: 11, IQ4_NL: 20, TQ1_0: 34, TQ2_0: 35, PTQ1_0: 143 };
const GEOM: Record<string, [number, number, number]> = { // blockElems, fileBytes, gpuWords
  Q4_1: [32, 20, 5], Q5_1: [32, 24, 6], IQ4_NL: [32, 18, 5], Q2_K: [256, 84, 21], Q3_K: [256, 110, 28], PTQ1_0: [128, 28, 9], TQ1_0: [256, 54, 18], TQ2_0: [256, 66, 18],
};
// 5 blocks per type, written by gguf-py (vendor/prism-llama.cpp/gguf-py, gguf.quants.dequantize) from random blocks; sha256 is of the float32 bytes it returned.
const GGUFPY: Record<string, { hex: string; sha256: string }> = {
  Q4_1: { hex: '720ac481f50a101a442f1e5f9bdc926b900fcaa8e8d91435524489db6f916024799ba2dbd80bc373bfa4029dcdef3b0bdbb1a0964b76fe429a019e855b4e28ec9718e74300561bcd25b333ed39f8c07b0f547e1f55fa6f97426416376bbd52b1a89b6ea8', sha256: '603ea79997fa7769744c6c7cb2fe04a4fd6ddfb2bc42042fdf030372a1e1a377' },
  Q5_1: { hex: '793680f64ca0b7c45ea0b422d5c152915bde55d9af376b9e4eec03f6267b16855ce94e81e3d2ba79aa2b00c61aafd7d3049cd3bd9a2e82e78fb3f7ecc04ca30df376f0f017f06aafe8806cb2748b1ed51fb44e4c6950745689bce6205fc0278d7dc08a8222a0451c80333dd51933a2fdebe0b21ac322ca87', sha256: '5e03455dc1e0a39e22f7750ef0c2883e09462460a81e0d3db16dbb8cd4eaa653' },
  IQ4_NL: { hex: '1a6a377c4001f375104e1b193a489cf32bcdd93eeac53416ff4579280fe21dbe74f107042697417fc6c5a2972aa35e773c1c07ba28a961c91391291dd1ebca84c11c362c920a04693fbdee1d4422397f23aca48a94b080c7925d', sha256: 'dab454f28ee36ec7fe3a86bfcd654e8a90d19de07143b1e0821c745cd131f983' },
  Q2_K: { hex: '697403fa704ab040983a4a66ac0dd4c2fa5ba3448833e84c466bce35a3528dffd8a6cc6563de535e216f5827f35e25c59a80e78f026733ee4e1c315ae26a10622997f7a15e2542292a882c1cdbca215a9bb7e70fac6fc630e90cf73c97c5faa87d9cbf1652655c10b0e76748d570f36ad9abe6aaf9302c1751140a6651235cab12f69fc84ffd5710ba121ff803463461c20f54d93e5d172f531117dec3be9cb6e77ab4dec33fb2e140b46ade5d07e065daf229aab87be64b3abb463a1a0bcc277be9307a2d15f346ab876ac037f8151ce006e2f66698ea218b94dd2c22a0e073956dfe6e866c4aa15a3c6d722458b52d0bff277b8dcfc8cd74598918adf005b378975437696f81182e92b070c170f50c0cab67bbb584e5cac15e9495dc13b9081bd40baad3eb2ad76c9e8660927c2deaa78732df0c50c7fafa716eb08a05e4c8b1fd9d68f04c60ecf5b341205f844fa5ef29331947e4116f4058f8e7d69c512b4b14577d6a4a6d19a4cf30c3f044aa3e8d34da2a395597d6232aa09d24694d017c753bdfd80456c9ec153a06ad23e4573ee7ec4d17f47d277e62ec289e57197f1ff8d41f', sha256: '71d01945e18753e70341137166772ab75894908f905a0b45b1e25f184315288b' },
  Q3_K: { hex: 'dc8558f01d33d007451f169f482b1a1f70a63dfa33f3e225d82744574ab736ab1870cb5cc139a909b52e67d4b57a4557c424c34bd67bb91fbdb307f86b232964bdf3780b67f9cd41781588e182aefe66beec4231747c4182b2e1b1a6b1ce7d24adebb74294ea6256927c74268a143c8f4587f94d5ec5d5ffccf36918ea9a616bcb03fc0bfe55fcfbcbbd8fe9cb21c5c58fb5cb052a7400a375ba6d0d596b5b926208ff5763bf6df4f1838d4d598c4f515067b26ea5fd6042aae291c689c679fe9338a1721f3767936f10f72dc8f47668576e356320be66524f60cafae72dec9af08e7753ecf54ddcadf89dc276b08126776a254a5662f46ab88d0755cd891cc9368c7d428c88815fc8ba8afcc1e2508fd50b57234a652c189479231c9631e93d6b94c8f538822c1157948d52e99a45355092dbea6a10aaed20e85242472a90fac08619d4c3657266626d86243b0162fe7d987cf73ea4de6b07de5afd31448e5181b1fd3f67c1d62f977bb0f8590d95aa93a4b53c6fab00b56a8ef39455d01fd6025a050b6b2940baa0f6665dbaf837fb23c5e5addfb07c9a289142fc2471b9cdb081ad63e8246734b4ed805a0b9116cfc59b94aab57d2cb18874d38171d71d90a2fe1184264009248246c45249d0a9dd85b489af461813e7c38a284d1dbea425a06dc1dc72aff04bc4afb78eb3673c6d9d44152626de2b906299a6e35c700eaf38ca208ed47613d06439439a929b8d29f3e65e204cfa10153b8a9045493d290e55313a0f5dbe', sha256: '4ccb5a6dcb76a15d6e4a893047aa90bfb46214af9037419554c74404b22f9a63' },
  TQ1_0: { hex: '23c13a623a00fb8fb951711968806b6294c10c4d489b2ee0cb90938045ae077f655be0e9250bbb6763631ae314e3ad8f1f6bd8f1382b792d9a069f71d04cad2b7b64ce552779b331de46d6a083c2a8b872b4868ab08881217c47d9e4e71007c490fe1ccc8b85a266e264cc82015935382c557dfbea88cf84e3f7c8fbf9f2732628b95acc46be5834498cc8e225790192d55d55e2f38caeee30b67ded91928f060381667fa7f453af617bb671da94d784c023aee8a67216f03078a806566898efc9cba0417c8d63ce1507e952c92119dc4022d43b60a599d4a09c60a1ec137d7945ed69003fe4458e0070c079856212497daff0d49bbf6b8a57c4a8e56acacc3beb69c1e905c6a6f57d9b5e856054', sha256: 'a142de5a6ea7114cde347db80e928da68e15471f15401dc8711541fea115b79f' },
  TQ2_0: { hex: '89c31c7cac70d07ac8b88884f68abf21efa45d2eb54efd8725e48fa4f1d5a5e14d9fd6a9d757976940d6cf78e94e848f55920e669fa58b626c25e1cc8a3ddd3680dae7940f5ccf87751c7cdfa7396758010c91860022360511a91a934a145fb1ebe0f10bd354a90e3e1336743291569209643d134d61295cd860db7d963f1a1213fe435d941010377f8540cd153bb99b4487c259412240d8c943bbd1fab17fb52ce86c9ff40475b76d268a4254e20437c6ea7ef2f226fd595e9bf388ee70fb9a9b5d69433c2b7aa9e5f0cd3caca33109ab259fcee8c3d66339e3c42b600dffd4be4d719f379858ed55bb0e686e36211ef86231ac814139906efe4fea571c61194ffb74ea84bfd527e4cfe4634682b8e63a4b2745598adf7afba4e01ff99a67e5c4bf8eeeca6497721cdc13993ea863d492724e1010ffe453b023086ba5a38c1c9dd830e8c26d21a6ec67', sha256: '5bd954153430cacc3915e4e0e1b6f9e2e941a02b8ca9d458df7ab0ac4bab701b' },
};
const TIERS = [
  { name: 'fast-sg32-f16', xf16: true, reduce: 'subgroup' as const },
  { name: 'portable-wg-f16', xf16: true, reduce: 'workgroup' as const },
  { name: 'portable-wg-f32', xf16: false, reduce: 'workgroup' as const },
];

export async function main(): Promise<number> {
await check('type ids, block geometry, GPU padding and 4 byte alignment', () => {
  for (const n of NEW) {
    const id = IDS[n], [be, fb, gw] = GEOM[n];
    assert((GGML as Record<string, number>)[n] === id, `${n} id`);
    const q = GPU_QUANTS[id];
    assert(q && q.name === n && q.blockElems === be && q.fileBytes === fb && q.gpuWords === gw, `${n} GPU_QUANTS`);
    assert(GGML_TYPES[id].name === n && GGML_TYPES[id].typeSize === fb && GGML_TYPES[id].blockSize === be, `${n} reader table`);
    assert(q.gpuWords * 4 >= (n === 'TQ1_0' || n === 'TQ2_0' || n === 'PTQ1_0' ? 72 * q.blockElems / 256 : fb), `${n} GPU block holds the file block`);
  }
  assert(GPU_QUANTS[GGML.Q3_K].gpuWords * 4 === 112 && GPU_QUANTS[GGML.Q3_K].fileBytes === 110, 'Q3_K pads 110 -> 112');
  // every non ternary new type keeps its block size a multiple of 4 bytes after padding; the ternary ones are PQ2_0 blocks (36 B)
  for (const n of ['Q4_1', 'Q5_1', 'IQ4_NL', 'Q2_K', 'Q3_K']) assert((GPU_QUANTS[IDS[n]].gpuWords * 4) % 4 === 0 && GPU_QUANTS[IDS[n]].gpuWords * 4 - GPU_QUANTS[IDS[n]].fileBytes <= 2, `${n} pad`);
  assert(GPU_QUANTS[GGML.PTQ1_0].gpuWords === GPU_QUANTS[GGML.PQ2_0].gpuWords && GPU_QUANTS[GGML.PTQ1_0].blockElems === GPU_QUANTS[GGML.PQ2_0].blockElems, 'PTQ1_0 geometry is PQ2_0 on the GPU');
  assert(GPU_QUANTS[GGML.TQ1_0].gpuWords === 2 * GPU_QUANTS[GGML.PQ2_0].gpuWords && GPU_QUANTS[GGML.TQ2_0].blockElems === 2 * GPU_QUANTS[GGML.PQ2_0].blockElems, 'TQ is two PQ2_0 blocks');
  assert(rowBytes(GGML.TQ1_0, 512) === 108 && rowBytes(GGML.TQ2_0, 512) === 132 && fileBytesOf(GGML.Q3_K, 256 * 3) === 330, 'file row bytes');
});

await check('CPU dequant is bit equal to gguf-py on the embedded blocks', () => {
  for (const n of ['Q4_1', 'Q5_1', 'IQ4_NL', 'Q2_K', 'Q3_K', 'TQ1_0', 'TQ2_0']) {
    const raw = hex(GGUFPY[n].hex), ti = GGML_TYPES[IDS[n]], nb = raw.length / ti.typeSize;
    assert(Number.isInteger(nb) && nb === 5, `${n} fixture blocks`);
    const y = dequantTensor(IDS[n], raw, nb * ti.blockSize);
    assert(sha256(new Uint8Array(y.buffer)) === GGUFPY[n].sha256, `${n}: sha256 of the dequantized floats differs from gguf-py`);
  }
});

const ORACLE = process.env.KQUANT_ORACLE_DIR;
await check(ORACLE ? `CPU dequant is bit equal to gguf-py on every oracle block (${ORACLE})` : 'CPU dequant vs the full gguf-py oracle (skipped: set KQUANT_ORACLE_DIR)', () => {
  if (!ORACLE) return;
  for (const n of ['Q4_1', 'Q5_1', 'IQ4_NL', 'Q2_K', 'Q3_K', 'TQ1_0', 'TQ2_0']) {
    const raw = new Uint8Array(fs.readFileSync(`${ORACLE}/${n}.raw`)), want = fs.readFileSync(`${ORACLE}/${n}.f32`);
    const ti = GGML_TYPES[IDS[n]], nb = raw.length / ti.typeSize;
    assert(nb >= 10000, `${n}: ${nb} oracle blocks, expected 10,000`);
    const bad = bitsEqual(dequantTensor(IDS[n], raw, nb * ti.blockSize), new Float32Array(want.buffer.slice(want.byteOffset, want.byteOffset + want.length)));
    assert(bad === 0, `${n}: ${bad} of ${nb * ti.blockSize} weights differ from gguf-py`);
    console.log(`       ${n}: ${nb} blocks, ${nb * ti.blockSize} weights, 0 bit mismatches`);
  }
});

/** Independent reader of PQ2_0 GPU blocks (36 B: d f16 @0, pad @2, codes @4, 4 per byte, lowest bits first): (code - 1) * d. */
function pq2GpuDequant(gpu: Uint8Array, nBlocks: number): Float32Array {
  const y = new Float32Array(nBlocks * 128), f = Math.fround;
  for (let b = 0; b < nBlocks; b++) {
    const h = gpu[b * 36] | (gpu[b * 36 + 1] << 8);
    const d = dequantTensor(GGML.F16, new Uint8Array([h & 255, h >> 8]), 1)[0];
    for (let i = 0; i < 128; i++) y[b * 128 + i] = f((((gpu[b * 36 + 4 + (i >> 2)] >> (2 * (i & 3))) & 3) - 1) * d);
  }
  return y;
}

for (const n of ['TQ1_0', 'TQ2_0'] as const) {
  await check(`${n} repacks losslessly into two PQ2_0 GPU blocks (random, extreme scales, code 3 of TQ2_0)`, () => {
    const NB = 600, raw = randomBlocks(IDS[n], NB * 256, 99);
    // extreme scales: subnormal, negative, large; random bytes cover every trit digit and (TQ2_0) the unused code 3
    const dOff = n === 'TQ1_0' ? 52 : 64;
    [0x0001, 0x8400, 0x7bff, 0x8000, 0x0000, 0xfbff].forEach((h, i) => { raw[i * GEOM[n][1] + dOff] = h & 255; raw[i * GEOM[n][1] + dOff + 1] = h >> 8; });
    const gpu = repackForGpu(IDS[n], raw);
    assert(gpu.length === NB * 72, `${n} GPU bytes ${gpu.length}`);
    const want = dequantTensor(IDS[n], raw, NB * 256), got = pq2GpuDequant(gpu, NB * 2);
    assert(bitsEqual(want, got) === 0, `${n}: repacked blocks dequantize differently`);
    for (let b = 0; b < NB; b++) {
      for (let h = 0; h < 2; h++) {
        const o = b * 72 + h * 36;
        assert(gpu[o] === raw[b * GEOM[n][1] + dOff] && gpu[o + 1] === raw[b * GEOM[n][1] + dOff + 1], `${n} block ${b}.${h}: d not duplicated`);
        assert(gpu[o + 2] === 0 && gpu[o + 3] === 0, `${n} block ${b}.${h}: pad bytes not zero`);
      }
    }
  });
}

await check('Q3_K pads 110 -> 112 B with zeros and keeps d at byte 108; Q2_K / Q4_1 / Q5_1 are used as stored; IQ4_NL is the Q4_0 layout', () => {
  const q3 = randomBlocks(GGML.Q3_K, 256 * 5, 5), g3 = repackForGpu(GGML.Q3_K, q3);
  assert(g3.length === 5 * 112, 'Q3_K gpu length');
  for (let b = 0; b < 5; b++) { for (let i = 0; i < 110; i++) assert(g3[b * 112 + i] === q3[b * 110 + i], 'Q3_K byte copy'); assert(g3[b * 112 + 110] === 0 && g3[b * 112 + 111] === 0, 'Q3_K pad'); }
  for (const n of ['Q2_K', 'Q4_1', 'Q5_1'] as const) { const r = randomBlocks(IDS[n], 256 * 4, 6); assert(repackForGpu(IDS[n], r) === r, `${n} returned as stored`); }
  const nl = randomBlocks(GGML.IQ4_NL, 32 * 6, 7), gn = repackForGpu(GGML.IQ4_NL, nl);
  assert(gn.length === 6 * 20, 'IQ4_NL length');
  for (let b = 0; b < 6; b++) { assert(gn[b * 20] === nl[b * 18] && gn[b * 20 + 1] === nl[b * 18 + 1] && gn[b * 20 + 2] === 0 && gn[b * 20 + 3] === 0, 'IQ4_NL d / pad'); for (let i = 0; i < 16; i++) assert(gn[b * 20 + 4 + i] === nl[b * 18 + 2 + i], 'IQ4_NL qs'); }
  let threw = false; try { repackForGpu(GGML.Q3_K, new Uint8Array(111)); } catch { threw = true; } assert(threw, 'a Q3_K tensor of a partial block is rejected');
});

await check('GPU row geometry: rowWords of the GEMV / embed params equals the repacked bytes of a row for every block-multiple K; a bad K throws', () => {
  for (const n of NEW) {
    const id = IDS[n], q = GPU_QUANTS[id];
    for (const mult of [1, 2, 3, 5, 8, 12]) {
      const K = q.blockElems * mult * (q.blockElems < 256 ? Math.ceil(256 / q.blockElems) : 1);
      const rows = 3, raw = randomBlocks(id, rows * K, 11 + mult), gpu = repackForGpu(id, raw);
      assert(gpu.length === rows * K / q.blockElems * q.gpuWords * 4, `${n} K ${K}: gpu bytes`);
      assert(gpuRowWords(id, K) * 4 * rows === gpu.length, `${n} K ${K}: gpuRowWords`);
      const p = new Uint32Array(ggmlGemvParams({ rows, K, type: id, xStride: K, dstStride: rows }));
      assert(p[2] === gpuRowWords(id, K) && p[1] === K / 32 && p[8] === p[2], `${n} K ${K}: GEMV params`);
      assert(new Uint32Array(ggmlEmbedParams(K, 2, K, id))[2] === gpuRowWords(id, K), `${n} K ${K}: embed params`);
      assert(K % 32 === 0 && (K / 32) * 8 % 1 === 0, 'units');
    }
    let threw = false; try { ggmlGemvParams({ rows: 2, K: q.blockElems + 32 * (q.blockElems === 32 ? 0 : 1), type: id, xStride: 512, dstStride: 2 }); } catch { threw = true; }
    assert(q.blockElems === 32 || threw, `${n}: a K that is not a block multiple must throw`);
  }
});

await check('PTQ1_0 kernels are the PQ2_0 text word for word; TQ and the other new types use the generic kernel', () => {
  assert(typeFns(GGML.PTQ1_0, '', 'wq') === typeFns(GGML.PQ2_0, '', 'wq'), 'typeFns PTQ1_0 == PQ2_0');
  for (const t of TIERS) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
    const o = (type: number) => ({ type, C: 1, mode, xf16: t.xf16, out16: mode === 'swiglu' && t.xf16, reduce: t.reduce });
    if (t.name === 'portable-wg-f32' && mode === 'swiglu') { /* out16 off on f32 */ }
    assert(q2FastEligible(o(GGML.PTQ1_0)) && ggmlGemvRowTile(o(GGML.PTQ1_0)) === ggmlGemvRowTile(o(GGML.PQ2_0)), 'PTQ1_0 takes the fast Q2 decode kernel');
    assert(ggmlGemvWgsl(o(GGML.PTQ1_0)) === ggmlGemvWgsl(o(GGML.PQ2_0)), `PTQ1_0 fast kernel text ${t.name} ${mode}`);
    assert(ggmlGemvName(o(GGML.PTQ1_0)) !== ggmlGemvName(o(GGML.PQ2_0)), 'pipeline names differ');
    for (const n of ['TQ1_0', 'TQ2_0', 'Q2_K', 'Q3_K', 'Q4_1', 'Q5_1', 'IQ4_NL']) assert(!q2FastEligible(o(IDS[n])) && ggmlGemvRowTile(o(IDS[n])) === 1, `${n} is not Q2-fast`);
  }
  let threw = false; try { ggmlQ2GemvWgsl({ type: GGML.TQ2_0, C: 1, mode: 'store', xf16: true, reduce: 'workgroup' }, { R: 8 }); } catch { threw = true; } assert(threw, 'the Q2 fast kernel refuses TQ2_0');
});

await check('kernel text of every new type per tier: no subgroup op off the subgroup tier, no f16 on portable-wg-f32, workgroup memory in budget', () => {
  for (const n of NEW) for (const t of TIERS) {
    for (const C of [1, 4]) for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
      const w = ggmlGemvWgsl({ type: IDS[n], C, mode, xf16: t.xf16, out16: mode === 'swiglu' && t.xf16, reduce: t.reduce });
      const tag = `${n} gemv ${t.name} C${C} ${mode}`;
      assert(/fn uScale|var<workgroup> TB|0x64006400u/.test(w), 'decoder present in ' + tag); // 0x64006400u: the inline f16 magic decode of the word-fold Q2 family
      if (t.reduce === 'workgroup') assert(!hasSubgroup(w), 'subgroup in ' + tag);
      if (!t.xf16) assert(!hasF16(w), 'f16 in ' + tag);
      assert(workgroupBytes(w) <= 16384, `workgroup ${workgroupBytes(w)} B in ${tag}`);
    }
    for (const mode of ['store', 'add', 'swiglu'] as GgmlMode[]) {
      const w = ggmlGemmWgsl({ type: IDS[n], mode, xf16: t.xf16, out16: mode === 'swiglu' && t.xf16 });
      const tag = `${n} gemm ${t.name} ${mode}`;
      assert(!hasSubgroup(w), 'subgroup in ' + tag);
      if (!t.xf16) assert(!hasF16(w), 'f16 in ' + tag);
      assert(workgroupBytes(w) <= 16384 && workgroupBytes(w) === ggmlGemmSharedBytes({ mode, xf16: t.xf16 }), `workgroup ${workgroupBytes(w)} B in ${tag}`);
    }
    const e = ggmlEmbedWgsl(IDS[n]);
    assert(!hasSubgroup(e) && !hasF16(e), `${n} embed`);
  }
  // mixed gate | up pairs keep two distinct decoders (the IQ4 codebook of IQ4_NL has its own suffixed name)
  const mixed = ggmlGemvWgsl({ type: GGML.IQ4_NL, type2: GGML.Q3_K, C: 1, mode: 'swiglu', xf16: true, out16: true, reduce: 'subgroup' });
  assert(/KV:|KV\b/.test(mixed) && /q3scU/.test(mixed) && !/KVU/.test(mixed), 'IQ4_NL + Q3_K swiglu text');
  const mixed2 = ggmlGemvWgsl({ type: GGML.Q3_K, type2: GGML.IQ4_NL, C: 4, mode: 'swiglu', xf16: false, reduce: 'workgroup' });
  assert(/KVU/.test(mixed2) && /fn q3sc\(/.test(mixed2), 'Q3_K + IQ4_NL swiglu text');
});

  console.log(`\nuniversal-quants: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
