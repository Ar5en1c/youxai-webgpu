// SPDX-License-Identifier: Apache-2.0
// Zero-dependency, zero-WASM GGUF v2/v3 reader. Reads the header and the tensor table of a standard, unmodified Hugging Face
// `.gguf` from an HTTP(S) URL (Range requests), an ArrayBuffer / Uint8Array, or a Blob / File (OPFS, <input type=file>).
// Only header bytes are fetched here; tensor bytes are read later, one tensor at a time, by the engine's weight loader.
//
// Layout (ggml/include/gguf.h): u32 'GGUF', u32 version (2 or 3), u64 n_tensors, u64 n_kv, n_kv x (string key, u32 type, value);
// then n_tensors x (string name, u32 n_dims, u64 ne[n_dims], u32 ggml_type, u64 offset); the data section starts at the info end
// rounded up to general.alignment (default 32). ne[0] is the innermost (contiguous) dimension.
// Ported from the proven reader in the browser MoE lab (same format facts, single shard only).

export interface GgmlTypeInfo { name: string; blockSize: number; typeSize: number }

/** ggml_type -> block geometry (ggml type_traits). Unknown ids parse fine but cannot be loaded. */
export const GGML_TYPES: Readonly<Record<number, GgmlTypeInfo>> = {
  0: { name: 'F32', blockSize: 1, typeSize: 4 },
  1: { name: 'F16', blockSize: 1, typeSize: 2 },
  2: { name: 'Q4_0', blockSize: 32, typeSize: 18 },
  3: { name: 'Q4_1', blockSize: 32, typeSize: 20 },
  6: { name: 'Q5_0', blockSize: 32, typeSize: 22 },
  7: { name: 'Q5_1', blockSize: 32, typeSize: 24 },
  8: { name: 'Q8_0', blockSize: 32, typeSize: 34 },
  10: { name: 'Q2_K', blockSize: 256, typeSize: 84 },
  11: { name: 'Q3_K', blockSize: 256, typeSize: 110 },
  12: { name: 'Q4_K', blockSize: 256, typeSize: 144 },
  13: { name: 'Q5_K', blockSize: 256, typeSize: 176 },
  14: { name: 'Q6_K', blockSize: 256, typeSize: 210 },
  15: { name: 'Q8_K', blockSize: 256, typeSize: 292 },
  20: { name: 'IQ4_NL', blockSize: 32, typeSize: 18 },
  23: { name: 'IQ4_XS', blockSize: 256, typeSize: 136 },
  30: { name: 'BF16', blockSize: 1, typeSize: 2 },
  // ggml TQ1_0 (34): block_tq1_0 { uint8_t qs[48]; uint8_t qh[4]; ggml_half d; }, 256 ternary weights, 5 trits per byte (1.6875 bpw).
  34: { name: 'TQ1_0', blockSize: 256, typeSize: 54 },
  // ggml TQ2_0 (35): block_tq2_0 { uint8_t qs[64]; ggml_half d; }, 256 ternary weights, 2 bits each (code - 1, 2.0625 bpw).
  35: { name: 'TQ2_0', blockSize: 256, typeSize: 66 },
  // PrismML llama.cpp fork (ggml.h GGML_TYPE_Q1_0 = 41): block_q1_0 { ggml_half d; uint8_t qs[16]; }, 128 sign bits per f16 scale.
  41: { name: 'Q1_0', blockSize: 128, typeSize: 18 },
  // Upstream llama.cpp (b11556+) GGML_TYPE_Q2_0 = 42: block_q2_0 { ggml_half d; uint8_t qs[16]; }, 64 two-bit codes per f16 scale (00 = -1, 01 = 0, 10 = +1, 11 = +2).
  42: { name: 'Q2_0', blockSize: 64, typeSize: 18 },
  // PrismML fork: PQ2_0 = 142 is the Q2_0 codec at group 128 (block_pq2_0 { ggml_half d; uint8_t qs[32]; }); PTQ1_0 = 143 packs dense trits (5 per byte, 28 B per 128).
  142: { name: 'PQ2_0', blockSize: 128, typeSize: 34 },
  143: { name: 'PTQ1_0', blockSize: 128, typeSize: 28 },
};
export const GGML = {
  F32: 0, F16: 1, Q4_0: 2, Q4_1: 3, Q5_0: 6, Q5_1: 7, Q8_0: 8, Q2_K: 10, Q3_K: 11, Q4_K: 12, Q5_K: 13, Q6_K: 14, IQ4_NL: 20, IQ4_XS: 23, BF16: 30, TQ1_0: 34, TQ2_0: 35, Q1_0: 41, Q2_0: 42, PQ2_0: 142, PTQ1_0: 143,
} as const;
export const ggmlTypeName = (t: number): string => GGML_TYPES[t]?.name ?? `type${t}`;

/** Bytes of one row of ne0 elements of type t. */
export function rowBytes(t: number, ne0: number): number {
  const ti = GGML_TYPES[t];
  if (!ti) throw Error(`gguf: unknown ggml type ${t}`);
  if (ne0 % ti.blockSize !== 0) throw Error(`gguf: a row of ${ne0} is not a whole number of ${ti.name} blocks (${ti.blockSize})`);
  return (ne0 / ti.blockSize) * ti.typeSize;
}

export interface ByteSource {
  /** Exactly `length` bytes at `offset`, or fewer only at end of file. */
  read(offset: number, length: number): Promise<Uint8Array>;
  /**
   * Optional zero-garbage read: up to dst.length bytes at `offset` written INTO dst's memory, returning a view of the bytes read (fewer only at
   * end of file). The view may sit on a NEW ArrayBuffer object over the same memory (a BYOB stream read transfers the buffer and detaches
   * dst), so the caller keeps using the returned view's buffer as its scratch from then on.
   */
  readInto?(offset: number, dst: Uint8Array): Promise<Uint8Array>;
  readonly label: string;
  /** Total size when known (Blob / memory); URLs learn it lazily. */
  size?: number;
}

export function bytesSource(bytes: Uint8Array, label = 'memory'): ByteSource {
  return { label, size: bytes.length, read: async (o, n) => bytes.subarray(o, Math.min(bytes.length, o + n)) };
}

export interface BlobLike { readonly size: number; slice(start: number, end: number): { arrayBuffer(): Promise<ArrayBuffer> } }
export function blobSource(blob: BlobLike, label = 'blob'): ByteSource {
  return { label, size: blob.size, read: async (o, n) => new Uint8Array(await blob.slice(o, Math.min(blob.size, o + n)).arrayBuffer()) };
}

/** HTTP Range source. A 200 reply (server ignored Range) is an error: it would pull the whole multi-hundred-MB file per request. */
export function httpRangeSource(url: string, opts: { fetch?: typeof fetch; headers?: Record<string, string> } = {}): ByteSource {
  const f = opts.fetch ?? ((i: RequestInfo | URL, init?: RequestInit) => fetch(i, init));
  const src: ByteSource = {
    label: url,
    async read(o, n) {
      if (n <= 0) return new Uint8Array(0);
      const r = await f(url, { headers: { ...opts.headers, Range: `bytes=${o}-${o + n - 1}` } });
      if (r.status === 416) return new Uint8Array(0);
      if (r.status !== 206) throw Error(`gguf: ${url} answered ${r.status} to a Range request (want 206)`);
      const cr = /\/(\d+)$/.exec(r.headers.get('content-range') ?? '');
      if (cr) src.size = Number(cr[1]);
      return new Uint8Array(await r.arrayBuffer());
    },
    // The weight loader's path: the Range reply is read with a BYOB reader straight into the caller's scratch, so a model load allocates no
    // per-request ArrayBuffer for the JS heap to collect. A runtime whose fetch body is not a byte stream falls back to one arrayBuffer() copy.
    async readInto(o, dst) {
      const n = dst.length;
      if (n <= 0) return dst.subarray(0, 0);
      const r = await f(url, { headers: { ...opts.headers, Range: `bytes=${o}-${o + n - 1}` } });
      if (r.status === 416) return dst.subarray(0, 0);
      if (r.status !== 206) throw Error(`gguf: ${url} answered ${r.status} to a Range request (want 206)`);
      const cr = /\/(\d+)$/.exec(r.headers.get('content-range') ?? '');
      if (cr) src.size = Number(cr[1]);
      let reader: ReadableStreamBYOBReader | null = null;
      try { reader = r.body ? r.body.getReader({ mode: 'byob' }) : null; } catch { reader = null; }
      if (!reader) {
        const b = new Uint8Array(await r.arrayBuffer()), take = Math.min(b.length, n);
        dst.set(b.subarray(0, take)); return dst.subarray(0, take);
      }
      let buf = dst.buffer as ArrayBuffer, got = 0;
      const off = dst.byteOffset;
      try {
        while (got < n) {
          const { value, done } = await reader.read(new Uint8Array(buf, off + got, n - got));
          if (value) { buf = value.buffer as ArrayBuffer; got += value.byteLength; }
          if (done) break;
        }
      } finally {
        if (got >= n) await reader.cancel().catch(() => undefined); // a server that sends more than asked: drop the rest
        reader.releaseLock();
      }
      return new Uint8Array(buf, off, got);
    },
  };
  return src;
}

/** Anything `loadGguf` accepts as a model: URL string / URL, bytes, or a Blob / File. */
export type GgufSource = string | URL | ArrayBuffer | ArrayBufferView | Blob | ByteSource;

export function toByteSource(s: GgufSource, o: { fetch?: typeof fetch } = {}): ByteSource {
  if (typeof s === 'string' || s instanceof URL) return httpRangeSource(String(s), { fetch: o.fetch });
  if (s instanceof ArrayBuffer) return bytesSource(new Uint8Array(s));
  if (ArrayBuffer.isView(s)) return bytesSource(new Uint8Array(s.buffer, s.byteOffset, s.byteLength));
  if (typeof (s as ByteSource).read === 'function') return s as ByteSource;
  const b = s as Blob;
  return blobSource(b, (b as File).name ?? 'blob');
}

const UTF8 = new TextDecoder('utf-8');

/** Forward-only reader that fetches in growing chunks as the parse needs bytes. */
class Cursor {
  pos = 0;
  private buf = new Uint8Array(0);
  private bufStart = 0;
  constructor(private src: ByteSource, private chunk: number, private maxChunk: number) {}
  get fetched(): number { return this.bufStart + this.buf.length; }
  private async ensure(n: number): Promise<void> {
    while (this.pos + n > this.bufStart + this.buf.length) {
      const have = this.bufStart + this.buf.length;
      const more = await this.src.read(have, Math.max(this.chunk, this.pos + n - have));
      if (more.length === 0) throw Error(`gguf: ${this.src.label} ended at byte ${have} inside the header`);
      const keepFrom = Math.min(this.pos, have) - this.bufStart;
      const tail = this.buf.subarray(keepFrom);
      const nb = new Uint8Array(tail.length + more.length);
      nb.set(tail, 0); nb.set(more, tail.length);
      this.bufStart += keepFrom; this.buf = nb;
      this.chunk = Math.min(this.maxChunk, this.chunk * 2);
    }
  }
  private async view(n: number): Promise<DataView> {
    await this.ensure(n);
    const v = new DataView(this.buf.buffer, this.buf.byteOffset + this.pos - this.bufStart, n);
    this.pos += n;
    return v;
  }
  async u8() { return (await this.view(1)).getUint8(0); }
  async i8() { return (await this.view(1)).getInt8(0); }
  async u16() { return (await this.view(2)).getUint16(0, true); }
  async i16() { return (await this.view(2)).getInt16(0, true); }
  async u32() { return (await this.view(4)).getUint32(0, true); }
  async i32() { return (await this.view(4)).getInt32(0, true); }
  async f32() { return (await this.view(4)).getFloat32(0, true); }
  async f64() { return (await this.view(8)).getFloat64(0, true); }
  async u64(): Promise<number> {
    const x = (await this.view(8)).getBigUint64(0, true);
    if (x > BigInt(Number.MAX_SAFE_INTEGER)) throw Error(`gguf: u64 ${x} exceeds 2^53`);
    return Number(x);
  }
  async i64(): Promise<number> {
    const x = (await this.view(8)).getBigInt64(0, true);
    if (x > BigInt(Number.MAX_SAFE_INTEGER) || x < -BigInt(Number.MAX_SAFE_INTEGER)) throw Error(`gguf: i64 ${x} exceeds 2^53`);
    return Number(x);
  }
  async str(): Promise<string> {
    const n = await this.u64();
    if (n > 1 << 30) throw Error(`gguf: string of ${n} bytes`);
    await this.ensure(n);
    const s = UTF8.decode(this.buf.subarray(this.pos - this.bufStart, this.pos - this.bufStart + n));
    this.pos += n;
    return s;
  }
}

export const GGUF_MAGIC = 0x46554747; // 'GGUF' little endian
export const GGUF_VALUE = { U8: 0, I8: 1, U16: 2, I16: 3, U32: 4, I32: 5, F32: 6, BOOL: 7, STRING: 8, ARRAY: 9, U64: 10, I64: 11, F64: 12 } as const;
export type GgufValue = number | boolean | string | unknown[];

async function readScalar(c: Cursor, t: number): Promise<number | boolean | string> {
  switch (t) {
    case GGUF_VALUE.U8: return c.u8();
    case GGUF_VALUE.I8: return c.i8();
    case GGUF_VALUE.U16: return c.u16();
    case GGUF_VALUE.I16: return c.i16();
    case GGUF_VALUE.U32: return c.u32();
    case GGUF_VALUE.I32: return c.i32();
    case GGUF_VALUE.F32: return c.f32();
    case GGUF_VALUE.BOOL: return (await c.u8()) !== 0;
    case GGUF_VALUE.STRING: return c.str();
    case GGUF_VALUE.U64: return c.u64();
    case GGUF_VALUE.I64: return c.i64();
    case GGUF_VALUE.F64: return c.f64();
    default: throw Error(`gguf: unknown value type ${t} at ${c.pos}`);
  }
}

async function readValue(c: Cursor, t: number): Promise<GgufValue> {
  if (t !== GGUF_VALUE.ARRAY) return readScalar(c, t);
  const at = await c.u32(), n = await c.u64();
  if (at === GGUF_VALUE.ARRAY) throw Error('gguf: nested arrays are not used by any GGUF writer');
  const out: unknown[] = new Array(n);
  for (let i = 0; i < n; i++) out[i] = await readScalar(c, at);
  return out;
}

export interface GgufTensorInfo {
  name: string;
  /** ne[0] innermost (contiguous), GGML order: a linear weight is [K, rows]. */
  ne: number[];
  type: number;
  /** Absolute byte offset in the file. */
  absOffset: number;
  byteLength: number;
}

export interface GgufFile {
  version: number;
  label: string;
  kv: Map<string, GgufValue>;
  tensors: Map<string, GgufTensorInfo>;
  alignment: number;
  dataStart: number;
  headerBytesFetched: number;
}

export async function parseGguf(src: ByteSource, o: { chunk?: number; maxChunk?: number } = {}): Promise<GgufFile> {
  const c = new Cursor(src, o.chunk ?? 1 << 20, o.maxChunk ?? 8 << 20);
  const magic = await c.u32();
  if (magic !== GGUF_MAGIC) throw Error(`gguf: ${src.label} has magic 0x${magic.toString(16)}, not GGUF`);
  const version = await c.u32();
  if (version !== 2 && version !== 3) throw Error(`gguf: ${src.label} is GGUF v${version}; v2 and v3 are supported`);
  const nTensors = await c.u64(), nKv = await c.u64();
  const kv = new Map<string, GgufValue>();
  for (let i = 0; i < nKv; i++) {
    const key = await c.str();
    kv.set(key, await readValue(c, await c.u32()));
  }
  const al = kv.get('general.alignment');
  const alignment = typeof al === 'number' ? al : 32;
  if (alignment <= 0 || (alignment & (alignment - 1)) !== 0) throw Error(`gguf: alignment ${alignment} is not a power of two`);
  const raw: { name: string; ne: number[]; type: number; offset: number }[] = [];
  for (let i = 0; i < nTensors; i++) {
    const name = await c.str();
    const nd = await c.u32();
    if (nd < 1 || nd > 4) throw Error(`gguf: tensor ${name} has ${nd} dims`);
    const ne: number[] = [];
    for (let d = 0; d < nd; d++) ne.push(await c.u64());
    const type = await c.u32();
    const offset = await c.u64();
    raw.push({ name, ne, type, offset });
  }
  const dataStart = Math.ceil(c.pos / alignment) * alignment;
  const tensors = new Map<string, GgufTensorInfo>();
  for (const t of raw) {
    const n = t.ne.reduce((a, b) => a * b, 1);
    const ti = GGML_TYPES[t.type];
    tensors.set(t.name, { name: t.name, ne: t.ne, type: t.type, absOffset: dataStart + t.offset, byteLength: ti ? rowBytes(t.type, t.ne[0]) * (n / t.ne[0]) : -1 });
  }
  return { version, label: src.label, kv, tensors, alignment, dataStart, headerBytesFetched: c.fetched };
}
