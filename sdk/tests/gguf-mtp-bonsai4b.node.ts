// SPDX-License-Identifier: Apache-2.0
// Offline checks of Wave 2B, native GGUF MTP drafting (Node, no GPU; a recording mock device stands in where the engine needs one; the live
// Chrome gates are scripts/bench-wave2b-mtp-chrome.mjs and research/receipts/wave2b_4b_mtp_m1_receipt.json):
//   1. gguf/config.ts: `qwen35.block_count` counts the `nextn_predict_layers` MTP blocks, so the trunk is block_count - nextn layers (a 33 block
//      Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf runs 32 trunk layers, 0..31); bad nextn values and nextn on a dense architecture are refused;
//   2. the loader: blk.{layers} (nextn.eh_proj / enorm / hnorm / shared_head_norm, one gated attention block) becomes the 'mtp' drafter, every
//      matrix byte equal to its GGUF tensor in GPU layout, norms and q / k norms copied as stored, the tied output table as the draft head (whole
//      by default, its first ggufMtpHot rows on request, keeping the table's Hadamard rotation), identity hot rows; ggufMtp false loads nothing
//      of it; attachMtp() is refused on a GGUF engine;
//   3. the sync pass kernels: mtpPosWgsl(pickOnly) puts the kept column's row pos - 1 in attention slot 1 and nothing else changes; mtpPickColWgsl
//      moves row st[feat] of z, q and gate to column 0 (a JS model of the in-place copy for every feat); both inside the WebGPU 1.0 floor;
//   4. engine wiring: the MTP chain's embedding is the engine's own gather (encodeEmbed: GGML row slices, latent inverse transform) and its head
//      encodeMtpDraftHead; only a GGUF head runs the one-column sync pass, the attachMtp() (g32) chain keeps every column as before;
//   5. the committed M1 Chrome receipt: every MTP run token-identical to MTP OFF, MTP OFF identical to the local PQ2_0 file, the floor run and
//      the LoRA run exact, no device, console or page errors, no WASM.
import fs from 'node:fs';
import path from 'node:path';
import { Qwen3Engine } from '../../src/decoder/engine';
import { GGML, loadGgufModel, randomBlocks, repackForGpu } from '../../src/decoder';
import { mtpPosWgsl, mtpPickColWgsl } from '../../src/decoder/kernels/mtp';
import { SPEC } from '../../src/decoder/kernels/specResident';
import { writeGguf, f32Bytes, tinyVocab, type KV } from './fixtures/gguf-writer';

let passed = 0, failed = 0;
function assert(cond: unknown, msg: string): void { if (!cond) throw new Error(msg); }
async function check(name: string, fn: () => void | Promise<void>): Promise<void> {
  try { await fn(); console.log(`  ok   ${name}`); passed++; } catch (e) { console.error(`  FAIL ${name}\n       ${e instanceof Error ? e.message : String(e)}`); failed++; }
}
const strip = (w: string) => w.replace(/\/\/[^\n]*/g, '').replace(/\/\*[\s\S]*?\*\//g, '');
const HERE = process.env.SDK_TEST_DIR ?? path.dirname(new URL(import.meta.url).pathname);
const REPO = path.join(HERE, '../..');

interface MockBuf { label: string; size: number; data: Uint8Array; destroyed?: boolean; destroy(): void }
function mockEngine(cfg: any, opts: Record<string, unknown> = {}): { e: any; bufs: MockBuf[] } {
  (globalThis as any).GPUBufferUsage ??= { COPY_SRC: 4, COPY_DST: 8, STORAGE: 128, UNIFORM: 64, MAP_READ: 1 };
  const bufs: MockBuf[] = [];
  const device = {
    createBuffer: (d: { label?: string; size: number }) => { const b: MockBuf = { label: d.label ?? '', size: d.size, data: new Uint8Array(d.size), destroy() { this.destroyed = true; } }; bufs.push(b); return b; },
    queue: { writeBuffer: (b: MockBuf, off: number, data: ArrayBufferView | ArrayBuffer) => {
      const u8 = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
      b.data.set(u8, off);
    } },
  };
  const e: any = Object.create(Qwen3Engine.prototype);
  Object.assign(e, { device, opts, maxContext: 64, maxCols: 8, hasF16: true, vram: { add() {}, sub() {} }, cfg, layers: [], hl: [], ggml: new Map(), bytesLoaded: 0, featBuf: null, mtp: null, mtpDrafter: null,
    mtpSnaps: new Map(), pendingMtp: null, gres: null, mtpChain: null, mtpFill: null, mtpTrack: { invalidate() {} } });
  return { e, bufs };
}
const f32of = (b: MockBuf, n: number) => new Float32Array(b.data.buffer.slice(b.data.byteOffset, b.data.byteOffset + n * 4));

// A tiny qwen35 GGUF: `layers` trunk blocks (3 DeltaNet + 1 attention) and, with `mtp`, one more block holding the nextn MTP layer (Q8_0 matrices).
const hid = 256, H = 2, HD = H * 128, heads = 4, kvh = 1, hd = 256, ff = 512, VOC = 512;
function tinyQwen35(o: { layers?: number; mtp?: boolean; nextn?: number; arch?: string } = {}): Uint8Array {
  const layers = o.layers ?? 4, vocab = tinyVocab();
  const T: { name: string; ne: number[]; type: number; data: Uint8Array }[] = [];
  const add = (name: string, ne: number[], type: number, seed: number) => T.push({ name, ne, type, data: randomBlocks(type, ne.reduce((a, b) => a * b, 1), seed) });
  const vecT = (name: string, vals: number[]) => T.push({ name, ne: [vals.length], type: GGML.F32, data: f32Bytes(vals) });
  add('token_embd.weight', [hid, VOC], GGML.Q8_0, 1);
  vecT('output_norm.weight', new Array(hid).fill(1.5));
  const attn = (p: string, seed: number) => {
    add(p + 'attn_q.weight', [hid, 2 * heads * hd], GGML.Q8_0, seed); add(p + 'attn_k.weight', [hid, kvh * hd], GGML.Q8_0, seed + 1);
    add(p + 'attn_v.weight', [hid, kvh * hd], GGML.Q8_0, seed + 2); add(p + 'attn_output.weight', [heads * hd, hid], GGML.Q8_0, seed + 3);
    vecT(p + 'attn_q_norm.weight', Array.from({ length: hd }, (_, k) => 1 + k / 1000)); vecT(p + 'attn_k_norm.weight', Array.from({ length: hd }, (_, k) => 2 + k / 1000));
  };
  for (let i = 0; i < layers; i++) {
    const p = `blk.${i}.`;
    vecT(p + 'attn_norm.weight', new Array(hid).fill(1 + i)); vecT(p + 'post_attention_norm.weight', new Array(hid).fill(2 + i));
    add(p + 'ffn_gate.weight', [hid, ff], GGML.Q4_K, 100 + i); add(p + 'ffn_up.weight', [hid, ff], GGML.Q4_K, 200 + i); add(p + 'ffn_down.weight', [ff, hid], GGML.Q6_K, 300 + i);
    if (i % 4 !== 3) {
      add(p + 'attn_qkv.weight', [hid, 3 * HD], GGML.Q4_K, 400 + i); add(p + 'attn_gate.weight', [hid, HD], GGML.Q4_K, 500 + i);
      add(p + 'ssm_beta.weight', [hid, H], GGML.Q8_0, 600 + i); add(p + 'ssm_alpha.weight', [hid, H], GGML.Q8_0, 700 + i);
      T.push({ name: p + 'ssm_conv1d.weight', ne: [4, 3 * HD], type: GGML.F32, data: f32Bytes(new Array(4 * 3 * HD).fill(0.25)) });
      vecT(p + 'ssm_a', [-1, -2]); vecT(p + 'ssm_dt.bias', [0.25, 0.75]); vecT(p + 'ssm_norm.weight', new Array(128).fill(0.5));
      add(p + 'ssm_out.weight', [HD, hid], GGML.Q4_K, 800 + i);
    } else attn(p, 900 + i);
  }
  if (o.mtp) {
    const p = `blk.${layers}.`;
    vecT(p + 'attn_norm.weight', new Array(hid).fill(1.25)); vecT(p + 'post_attention_norm.weight', new Array(hid).fill(1.375));
    add(p + 'ffn_gate.weight', [hid, ff], GGML.Q8_0, 1100); add(p + 'ffn_up.weight', [hid, ff], GGML.Q8_0, 1101); add(p + 'ffn_down.weight', [ff, hid], GGML.Q8_0, 1102);
    attn(p, 1200);
    add(p + 'nextn.eh_proj.weight', [2 * hid, hid], GGML.Q8_0, 1300);
    vecT(p + 'nextn.enorm.weight', new Array(hid).fill(0.5)); vecT(p + 'nextn.hnorm.weight', new Array(hid).fill(0.75)); vecT(p + 'nextn.shared_head_norm.weight', new Array(hid).fill(3.5));
  }
  const arch = o.arch ?? 'qwen35', A = (k: string) => `${arch}.${k}`;
  const kv: KV = [
    ['general.architecture', arch], [A('block_count'), layers + (o.mtp ? 1 : 0)], [A('embedding_length'), hid], [A('feed_forward_length'), ff], [A('attention.head_count'), heads],
    [A('attention.head_count_kv'), kvh], [A('attention.key_length'), hd], [A('attention.layer_norm_rms_epsilon'), 1e-6, 'f32'], [A('rope.freq_base'), 10000000, 'f32'],
    [A('rope.dimension_count'), 64], [A('full_attention_interval'), 4], [A('ssm.inner_size'), HD], [A('ssm.time_step_rank'), H], [A('ssm.state_size'), 128],
    [A('ssm.group_count'), H], [A('ssm.conv_kernel'), 4], ['tokenizer.ggml.model', 'gpt2'], ['tokenizer.ggml.pre', 'qwen35'], ['tokenizer.ggml.tokens', vocab.tokens, 'arrStr'],
    ['tokenizer.ggml.token_type', vocab.types, 'arrI32'], ['tokenizer.ggml.merges', vocab.merges, 'arrStr'], ['tokenizer.ggml.eos_token_id', vocab.tokens.indexOf('<|im_end|>')],
  ];
  if (o.nextn !== undefined || o.mtp) kv.push([A('nextn_predict_layers'), o.nextn ?? 1]);
  return writeGguf(kv, T);
}

export async function main(): Promise<number> {
  console.log('gguf-mtp-bonsai4b: native GGUF MTP drafting (Wave 2B)');

  await check('config: block_count counts the nextn MTP block, the trunk is block_count - nextn_predict_layers', async () => {
    const m = await loadGgufModel(tinyQwen35({ mtp: true }));
    assert(m.cfg.layers === 4 && m.info.nextnLayers === 1, `layers ${m.cfg.layers}, nextn ${m.info.nextnLayers}`);
    assert(m.cfg.hybrid!.layerTypes.join() === 'delta,delta,delta,attn', 'trunk layer types: ' + m.cfg.hybrid!.layerTypes.join());
    const plain = await loadGgufModel(tinyQwen35());
    assert(plain.cfg.layers === 4 && plain.info.nextnLayers === 0, 'a file without nextn_predict_layers keeps every block as trunk');
    let threw = '';
    try { await loadGgufModel(tinyQwen35({ nextn: 5 })); } catch (e) { threw = String(e); }
    assert(/nextn_predict_layers 5 does not fit block_count 4/.test(threw), 'nextn >= block_count refused: ' + threw);
    threw = '';
    try { await loadGgufModel(tinyQwen35({ nextn: 1, arch: 'qwen3' })); } catch (e) { threw = String(e); }
    assert(/wired for qwen35 only/.test(threw), 'nextn on a dense architecture refused: ' + threw);
  });

  await check('loader: blk.{layers} becomes the mtp drafter, byte equal matrices, norms as stored, tied head, identity hot rows', async () => {
    const model = await loadGgufModel(tinyQwen35({ mtp: true }));
    const { e } = mockEngine(model.cfg);
    await e.loadGgufWeights(model);
    assert(e.hl.length === 4 && e.hl.map((l: any) => l.kind).join() === 'delta,delta,delta,attn', 'trunk is 4 layers');
    const m = e.mtp;
    assert(m && m.gguf && m.gguf.head === 'full' && m.hotN === VOC && e.mtpHead.source === 'gguf' && e.mtpDrafter, 'drafter with the whole tied table');
    const p = 'blk.4.', T = model.file.tensors;
    const same = async (mm: any, name: string) => {
      const t = T.get(p + name)!, want = repackForGpu(t.type, await model.readRaw(t));
      assert(mm.type === GGML.Q8_0 && !mm.rot && Buffer.compare(Buffer.from(mm.buf.data.subarray(0, want.length)), Buffer.from(want)) === 0, `${name} bytes`);
    };
    const ent = (k: any) => e.ggml.get(k[0]);
    const fc = ent(m.fc); assert(fc.kind === 'mat' && fc.m.rows === hid && fc.m.K === 2 * hid, 'eh_proj is fc: hidden rows of 2 * hidden inputs (embedding first)'); await same(fc.m, 'nextn.eh_proj.weight');
    const qkv = ent(m.qkv); assert(qkv.kind === 'qkv3' && qkv.parts.map((x: any) => x.rows).join() === `${2 * heads * hd},${kvh * hd},${kvh * hd}`, 'q | gate, k, v');
    for (const [i, n] of ['attn_q.weight', 'attn_k.weight', 'attn_v.weight'].entries()) await same(qkv.parts[i], n);
    const o = ent(m.o); assert(o.kind === 'mat' && o.m.K === heads * hd, 'attn_output'); await same(o.m, 'attn_output.weight');
    const gu = ent(m.gateUp); assert(gu.kind === 'gu2' && gu.gate.rows === ff && gu.up.rows === ff, 'gate | up'); await same(gu.gate, 'ffn_gate.weight'); await same(gu.up, 'ffn_up.weight');
    const dn = ent(m.down); assert(dn.kind === 'mat' && dn.m.K === ff, 'ffn_down'); await same(dn.m, 'ffn_down.weight');
    for (const [b, v] of [[m.ne, 0.5], [m.nh, 0.75], [m.norm, 3.5], [m.inNorm, 1.25], [m.postNorm, 1.375]] as [MockBuf, number][]) assert(f32of(b, hid).every((x) => x === v), `norm ${v} copied as stored (1 + w already)`);
    const qk = f32of(m.qkNorm, 2 * hd);
    assert(Math.abs(qk[0] - 1) < 1e-6 && Math.abs(qk[hd] - 2) < 1e-6 && Math.abs(qk[hd - 1] - (1 + (hd - 1) / 1000)) < 1e-6, 'q_norm | k_norm');
    const rows = new Int32Array(m.hotRows.data.buffer.slice(0, VOC * 4));
    assert(rows.every((v, i) => v === i), 'identity hot rows');
    assert(m.k.size === kvh * 64 * hd * 2 && m.logits.size === VOC * 4, 'own f16 KV cache and a logits row of the draft vocabulary');
    // the draft head shares the trunk's table: no copy of token_embd
    assert(m.hot[0] === e.head[0] && e.head[0] === e.embed[0], 'tied output table');
    // detach frees the MTP matrices and drops their GGML entries; the trunk's stay
    const keys = [...m.gguf.keys];
    e.detachMtp();
    assert(e.mtp === null && keys.every((b: MockBuf) => b.destroyed && !e.ggml.has(b)) && e.ggml.has(e.embed[0]), 'detachMtp frees the GGUF MTP weights');
  });

  await check('loader: ggufMtp false loads nothing of the MTP block; ggufMtpHot takes a prefix of the tied table; attachMtp refused on GGUF', async () => {
    const model = await loadGgufModel(tinyQwen35({ mtp: true }));
    const off = mockEngine(model.cfg, { ggufMtp: false });
    await off.e.loadGgufWeights(model);
    assert(off.e.mtp === null && !off.bufs.some((b) => b.label.startsWith('blk.4.')), 'no blk.4 buffer with ggufMtp false');
    const on = mockEngine(model.cfg);
    await on.e.loadGgufWeights(model);
    const trunk = (bufs: MockBuf[]) => bufs.filter((b) => /^(blk\.[0-3]\.|token_embd|output_norm)/.test(b.label)).map((b) => `${b.label}:${Buffer.from(b.data).toString('base64')}`).join('|');
    assert(trunk(off.bufs) === trunk(on.bufs), 'the trunk buffers are identical with and without the MTP block');
    const hot = mockEngine(model.cfg, { ggufMtpHot: 256 });
    await hot.e.loadGgufWeights(model);
    const h = hot.e.mtp.gguf.head, emb = hot.e.ggml.get(hot.e.embed[0]).m;
    assert(h !== 'full' && h.kind === 'mat' && h.m.rows === 256 && h.m.buf === emb.buf && h.m.K === hid && h.m.rot === emb.rot && h.m.latent === emb.latent && hot.e.mtp.hotN === 256, 'first 256 rows of the tied table, its rotation kept');
    for (const bad of [100, 300, VOC + 256]) {
      let threw = '';
      try { await mockEngine(model.cfg, { ggufMtpHot: bad }).e.loadGgufWeights(model); } catch (err) { threw = String(err); }
      assert(/ggufMtpHot/.test(threw), `ggufMtpHot ${bad} refused`);
    }
    let threw = '';
    try { await on.e.attachMtp(new Uint8Array(64)); } catch (err) { threw = String(err); }
    assert(/attachMtp\(\) takes a g32 head file/.test(threw), 'attachMtp on a GGUF engine: ' + threw);
  });

  await check('sync pass kernels: pickOnly slot 1 = pos - 1, the pick copy for every feat, floor limits', () => {
    const W = 64;
    for (let K = 1; K <= 7; K++) {
      const a = strip(mtpPosWgsl(K, SPEC.POS, SPEC.FEAT)), b = strip(mtpPosWgsl(K, SPEC.POS, SPEC.FEAT, true));
      assert(/for \(var t = 0u; t < \d+u;/.test(a) && !/for \(var t/.test(b), `K${K}: the column loop only without pickOnly`);
      assert(b.includes(`dyn[${W + 2}u] = pos - 1u;`), `K${K}: slot 1 position`);
      // the chain slots (steps 2..K) are the same text in both
      const chain = (w: string) => w.split('\n').filter((l) => /= pos \+ \d+u;/.test(l)).join('\n');
      assert(chain(a) === chain(b), `K${K}: chain slots unchanged`);
    }
    const Hh = 8, qd = 12, w = strip(mtpPickColWgsl(Hh, qd, SPEC.FEAT));
    assert((w.match(/var<storage\b/g) ?? []).length === 5 && !/var<workgroup>/.test(w) && /@workgroup_size\(256\)/.test(w), 'five storage buffers, no workgroup memory');
    assert(w.includes(`let f = st[${SPEC.FEAT}u];`) && w.includes(`o[i] = z[f * ${Hh}u + i];`) && w.includes(`q[i] = q[f * ${qd}u + i]; gate[i] = gate[f * ${qd}u + i];`), 'row f of z, q and gate');
    // a model of the in-place copy: thread i reads index f * qd + i and writes index i; no thread writes another one's source, so any order is the same
    for (let f = 0; f < 8; f++) {
      const q = Float32Array.from({ length: 8 * qd }, (_, i) => i), want = q.slice(f * qd, f * qd + qd);
      const order = Array.from({ length: qd }, (_, i) => i).sort(() => 0.5 - Math.random());
      for (const i of order) q[i] = q[f * qd + i];
      assert(want.every((v, i) => q[i] === v), `feat ${f}`);
      for (let i = 0; i < qd; i++) assert(f * qd + i >= qd || f === 0, 'sources sit outside row 0 for feat > 0');
    }
  });

  await check('engine wiring: shared embed gather and draft head, one-column sync pass for the GGUF head only', () => {
    const src = fs.readFileSync(path.join(REPO, 'src/decoder/engine.ts'), 'utf8');
    const chain = src.slice(src.indexOf('  private buildMtpChain('), src.indexOf('  private mtpFinalSync('));
    const layer = src.slice(src.indexOf('  private encodeMtpLayer('), src.indexOf('  private encodeLastLayerTail('));
    assert(chain.length > 0 && layer.length > 0, 'sections found');
    for (const [n, s] of [['buildMtpChain', chain], ['encodeMtpLayer', layer]] as const) {
      assert(/this\.encodeEmbed\(/.test(s) && !/EMBED_WGSL/.test(s), `${n}: the engine's own embedding gather`);
    }
    assert(/this\.encodeMtpDraftHead\(null\)/.test(chain) && !/'head', 'store', m\.hot/.test(chain), 'chain head through encodeMtpDraftHead');
    assert(/const pickOnly = !!m\.gguf;/.test(chain) && /const one = pick && pickOnly, CA = one \? 1 : C/.test(chain), 'one column only for a GGUF head');
    assert(/mtpPosWgsl\(K, SPEC\.POS, SPEC\.FEAT, pickOnly, CS\)/.test(chain) && /`mtp-pos-k\$\{K\}\$\{CS === K \+ 1 \? '' : `s\$\{CS\}`\}\$\{pickOnly \? '-p1' : ''\}`/.test(chain), 'distinct pos kernel per mode');
    const head = src.slice(src.indexOf('  private encodeMtpDraftHead('), src.indexOf('  /** Rotate the T rows'));
    assert(/if \(!gg\) this\.gemv\(pass, 'head', 'store', m\.hot/.test(head) && /gg\.head === 'full'\) this\.headGemv\(pass, m\.logits, 1\)/.test(head), 'g32 hot head unchanged, whole GGUF table through headGemv (row slices)');
    const lw = src.slice(src.indexOf('  private async loadGgufWeights('), src.indexOf('  private async loadGgufHybridLayers('));
    assert(/if \(loadMtp\) await this\.loadGgufMtp\(m, \{ mat, vec, upload, pair \}, emb\);/.test(lw) && /this\.opts\.ggufMtp !== false/.test(lw), 'loaded by loadGguf through the streaming mat()');
    // default K: a request naming drafter 'mtp' and no draft drafts mtpDefaultDraft on a GGUF MTP layer, even though loadGguf loads with draft 0
    assert(/const mtpK = o\.drafter === 'mtp' && !\(\(this\.opts\.draft \?\? 0\) > 0\) \? this\.mtpDefaultDraft : null;/.test(src) && /const draftAsked = o\.draft \?\? mtpK \?\? this\.opts\.draft \?\? 0;/.test(src), 'default K precedence');
    assert(/if \(this\.verifyCols <= PREFILL_GEMV_COLS\) \{ draft = 0; this\.lastMtpGated = true; \}/.test(src) && /this\.lastMtpGated = false;\s*const mtpAuto = mtpK !== null && o\.draft === undefined;\s*const mtpGateKey = `\$\{this\.activeLora \?\? ''\}\|\$\{mtpAuto \? 'auto' : Math\.min\(draft, 4\)\}`;/.test(src), 'GGUF MTP drafts only with the word-fold verify kernels, plain elsewhere (lastMtpGated)');
    assert(/const GGUF_MTP_MIN_ACC = 0\.35, GGUF_MTP_GATE_MIN_DRAFTS = 16, GGUF_MTP_REPROBE = 8;/.test(src)
      && /g\.rate < \(this\.opts\.ggufMtpMinAcc \?\? this\.mtpProfile\(\)\.minAcc \?\? GGUF_MTP_MIN_ACC\)\) \{\s*if \(g\.gated < GGUF_MTP_REPROBE\) \{ g\.gated\+\+; draft = 0; this\.lastMtpGated = true; \} else g\.gated = 0;/.test(src)
      && /if \(useMtp && this\.mtp\?\.gguf && st\.eagleDrafted >= GGUF_MTP_GATE_MIN_DRAFTS\) \{/.test(src), 'acceptance gate per adapter and K: below 0.35 accepted share the next 8 requests decode plain, then one re-probes');
    assert(/get mtpDefaultDraft\(\): number \| null \{ return this\.mtp\?\.gguf \? mtpDeviceProfile\(this\.adapterInfo\.vendor, this\.adapterInfo\.device\)\.defaultDraft : null; \}/.test(src) && /const GGUF_MTP_HOT = 65536;/.test(src), 'defaults: per-device K profile (2 on M1, 4 on NVIDIA), 65,536 row draft head, GGUF heads only');
  });

  await check('receipt: research/receipts/wave2b_4b_mtp_m1_receipt.json gates', () => {
    const f = path.join(REPO, 'research/receipts/wave2b_4b_mtp_m1_receipt.json');
    assert(fs.existsSync(f), 'receipt missing');
    const r = JSON.parse(fs.readFileSync(f, 'utf8'));
    const g = r.gates;
    assert(g && g.trunkExactVsPq2 === true && g.mtpExactAllRuns === true && g.floorExact === true && g.loraExact === true && g.trunkExactVsPtq1 === true && g.portableExact === true, 'exactness gates: ' + JSON.stringify(g));
    assert(g.fastTierDrafts === true && g.floorDrafts === true && g.acceptanceGate === true && g.portablePlain === true, 'gate behaviour: drafts on the fast tier and at the floor, the live acceptance gate, plain on the portable tiers: ' + JSON.stringify(g));
    assert(g.deviceErrors === 0 && g.consoleErrors === 0 && g.pageErrors === 0 && g.wasmCalls === 0, 'error counters');
    assert(Array.isArray(r.suite) && r.suite.length >= 8, 'suite of at least 8 prompts');
  });

  console.log(`\ngguf-mtp-bonsai4b: ${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}
