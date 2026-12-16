// SPDX-License-Identifier: Apache-2.0
// Shared helpers for the GGUF test suites: a tiny GGUF v3 writer and a tiny byte-level BPE vocabulary.
// ------------------------------------------------------------------------------------------------ a tiny GGUF v3 writer
export type KV = [string, number | boolean | string | (string | number)[], ('u32' | 'f32' | 'str' | 'bool' | 'arrStr' | 'arrI32' | 'arrF32' | 'u64')?][];
export function writeGguf(kvs: KV, tensors: { name: string; ne: number[]; type: number; data: Uint8Array }[], alignment = 32): Uint8Array {
  const parts: number[] = [];
  const u32 = (v: number) => { parts.push(v & 255, (v >>> 8) & 255, (v >>> 16) & 255, (v >>> 24) & 255); };
  const u64 = (v: number) => { u32(v >>> 0); u32(Math.floor(v / 4294967296)); };
  const f32 = (v: number) => { const b = new Uint8Array(new Float32Array([v]).buffer); parts.push(...b); };
  const str = (s: string) => { const b = new TextEncoder().encode(s); u64(b.length); parts.push(...b); };
  parts.push(0x47, 0x47, 0x55, 0x46); u32(3); u64(tensors.length); u64(kvs.length);
  for (const [k, v, t] of kvs) {
    str(k);
    if (t === 'arrStr') { u32(9); u32(8); u64((v as string[]).length); for (const s of v as string[]) str(s); }
    else if (t === 'arrI32') { u32(9); u32(5); u64((v as number[]).length); for (const n of v as number[]) u32(n); }
    else if (t === 'arrF32') { u32(9); u32(6); u64((v as number[]).length); for (const n of v as number[]) f32(n); }
    else if (typeof v === 'string') { u32(8); str(v); }
    else if (typeof v === 'boolean') { u32(7); parts.push(v ? 1 : 0); }
    else if (t === 'f32') { u32(6); f32(v as number); }
    else if (t === 'u64') { u32(10); u64(v as number); }
    else { u32(4); u32(v as number); }
  }
  let off = 0; const offs: number[] = [];
  for (const t of tensors) { offs.push(off); off += Math.ceil(t.data.length / alignment) * alignment; }
  tensors.forEach((t, i) => { str(t.name); u32(t.ne.length); t.ne.forEach(u64); u32(t.type); u64(offs[i]); });
  while (parts.length % alignment) parts.push(0);
  const head = new Uint8Array(parts);
  const out = new Uint8Array(head.length + off); out.set(head, 0);
  tensors.forEach((t, i) => out.set(t.data, head.length + offs[i]));
  return out;
}

export const f32Bytes = (a: number[] | Float32Array) => new Uint8Array(Float32Array.from(a).buffer);

// A tiny byte-level BPE vocabulary.
export function bytesToUnicode(): string[] {
  const bs: number[] = []; for (let b = 33; b <= 126; b++) bs.push(b); for (let b = 161; b <= 172; b++) bs.push(b); for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice(); let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const out = new Array<string>(256); bs.forEach((b, i) => { out[b] = String.fromCodePoint(cs[i]); }); return out;
}
export function tinyVocab(): { tokens: string[]; types: number[]; merges: string[] } {
  const u = bytesToUnicode();
  const tokens = [...u]; const merges: string[] = [];
  const add = (a: string, b: string) => { merges.push(`${a} ${b}`); tokens.push(a + b); };
  add(u[104], u[101]); add(u[108], u[108]); add(u[104] + u[101], u[108] + u[108]); // h e, l l, he ll
  add(u[104] + u[101] + u[108] + u[108], u[111]);                                     // hell o
  const types = tokens.map(() => 1);
  for (const sp of ['<|im_start|>', '<|im_end|>', '<|endoftext|>']) { tokens.push(sp); types.push(3); }
  return { tokens, types, merges };
}

