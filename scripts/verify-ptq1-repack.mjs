// SPDX-License-Identifier: Apache-2.0
// Byte-level proof that the load-time CPU repack of PTQ1_0 (type 143, 28 B per 128 weights) produces EXACTLY the GPU bytes the engine builds from the
// PQ2_0 twin file (type 142, 34 B per 128 weights), tensor by tensor, with SHA-256 per tensor. No tolerance: one differing byte is a bug.
//   node scripts/verify-ptq1-repack.mjs <model-PTQ1_0.gguf> <model-PQ2_0.gguf> [out.json]
// For every tensor name in the PTQ1_0 file it compares
//   * type 143 tensors: sha256(repackForGpu(143, raw)) against sha256(repackForGpu(142, rawOfTheSameNameInThePQ2_0File)),
//     and the same repack against the PQ2_0 file's own bytes with the 2 pad bytes per block removed (the 34 B file block);
//   * every other tensor (norms, F32 / F16 vectors): the raw bytes must be identical in both files.
// Exit code 0 only when every tensor matches.
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import crypto from 'node:crypto';
import { build } from 'esbuild';
import { pathToFileURL, fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const [A, B, OUT] = process.argv.slice(2);
if (!A || !B || !fs.existsSync(A) || !fs.existsSync(B)) { console.error('usage: node scripts/verify-ptq1-repack.mjs <model-PTQ1_0.gguf> <model-PQ2_0.gguf> [out.json]'); process.exit(2); }

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'ptq1-verify-'));
await build({ entryPoints: [path.join(REPO, 'src/decoder/index.ts')], bundle: true, format: 'esm', platform: 'node', target: 'node22', outfile: path.join(tmp, 'decoder.mjs'), logLevel: 'warning' });
const dec = await import(pathToFileURL(path.join(tmp, 'decoder.mjs')).href);

const open = (file) => {
  const fd = fs.openSync(file, 'r'), size = fs.fstatSync(fd).size;
  const read = (offset, length) => { const buf = Buffer.alloc(Math.min(length, Math.max(0, size - offset))); fs.readSync(fd, buf, 0, buf.length, offset); return buf; };
  return { fd, size, read, src: { label: file, size, read: async (o, n) => new Uint8Array(read(o, n)) } };
};
const fa = open(A), fb = open(B);
const ga = await dec.parseGguf(fa.src), gb = await dec.parseGguf(fb.src);
const sha = (u8) => crypto.createHash('sha256').update(u8).digest('hex');

let eq = 0, differ = 0, otherEq = 0, otherDiffer = 0, missing = 0, blocks = 0, weights = 0, repackMs = 0, gpuBytes = 0, fileEqPq2 = 0;
const rows = [], bad = [];
for (const [name, ta] of ga.tensors) {
  const tb = gb.tensors.get(name);
  if (!tb) { missing++; bad.push({ name, why: 'missing in the PQ2_0 file' }); continue; }
  const ra = fa.read(ta.absOffset, ta.byteLength), rb = fb.read(tb.absOffset, tb.byteLength);
  if (ta.type === dec.GGML.PTQ1_0) {
    if (tb.type !== dec.GGML.PQ2_0) { differ++; bad.push({ name, why: `twin type ${tb.type}, not PQ2_0` }); continue; }
    const t0 = performance.now();
    const gpuA = dec.repackForGpu(dec.GGML.PTQ1_0, new Uint8Array(ra));
    repackMs += performance.now() - t0;
    const gpuB = dec.repackForGpu(dec.GGML.PQ2_0, new Uint8Array(rb));
    const shaA = sha(gpuA), shaB = sha(gpuB);
    // the PQ2_0 file block is the GPU block without its 2 pad bytes: 34 B = d (2) + qs (32)
    const nb = rb.length / 34, un = Buffer.alloc(rb.length);
    for (let i = 0; i < nb; i++) { un[i * 34] = gpuA[i * 36]; un[i * 34 + 1] = gpuA[i * 36 + 1]; Buffer.from(gpuA.buffer, gpuA.byteOffset + i * 36 + 4, 32).copy(un, i * 34 + 2); }
    const fileSha = sha(un), twinSha = sha(rb);
    const same = shaA === shaB && fileSha === twinSha && gpuA.length === gpuB.length;
    if (same) { eq++; fileEqPq2++; } else { differ++; bad.push({ name, shaA, shaB, fileSha, twinSha }); }
    blocks += rb.length / 34; weights += (rb.length / 34) * 128; gpuBytes += gpuA.length;
    rows.push({ name, blocks: nb, gpuSha256: shaA, equal: same });
  } else if (sha(ra) === sha(rb) && ta.type === tb.type) otherEq++; else { otherDiffer++; bad.push({ name, why: 'non-143 tensor differs', typeA: ta.type, typeB: tb.type }); }
}
const out = {
  when: new Date().toISOString(), ptq1File: path.basename(A), pq2File: path.basename(B), ptq1Bytes: fa.size, pq2Bytes: fb.size,
  tensorsPtq1: eq + differ, tensorsEqual: eq, tensorsDiffer: differ, otherTensorsEqual: otherEq, otherTensorsDiffer: otherDiffer, missing, blocks, weights, gpuBytes,
  repackMsNodeOnly: Math.round(repackMs), allEqual: differ === 0 && otherDiffer === 0 && missing === 0, bad, rows,
};
console.log(`PTQ1_0 tensors equal ${eq} differ ${differ} | other tensors equal ${otherEq} differ ${otherDiffer} | missing ${missing} | blocks ${blocks} | repack ${out.repackMsNodeOnly} ms (Node, repack only)`);
if (OUT) { fs.mkdirSync(path.dirname(OUT), { recursive: true }); fs.writeFileSync(OUT, JSON.stringify(out, null, 2)); console.log('->', OUT); }
if (!out.allEqual) { console.error('MISMATCH', JSON.stringify(bad.slice(0, 5))); process.exit(1); }
