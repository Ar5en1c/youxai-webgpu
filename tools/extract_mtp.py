#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Extract the native Qwen3.5 MTP (nextn) layer of a GGUF into a standalone side-load GGUF.

    python3 tools/extract_mtp.py SRC.gguf OUT.gguf [--quant q8_0|q4_0] [--sha256 HEX]
    python3 tools/extract_mtp.py --fixture OUT.json

SRC is a qwen35 GGUF that bundles its MTP layer after the trunk (qwen35.nextn_predict_layers 1, for example
Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf). OUT holds only the tensors blk.{L}.* of that layer (L = trunk layers), every
qwen35.* hyperparameter of SRC, general.architecture / general.name and a few youxai.mtp.* keys. No tokenizer and no trunk
tensor. The engine attaches it to a trunk without its own MTP layer (loadGguf(trunk, { ggufMtpSource: OUT })).

--quant q8_0 (default) copies every tensor byte for byte (a lossless side-load).
--quant q4_0 re-quantizes the Q8_0 matrices to GGML Q4_0 (32 weights per 18 byte block: f16 d, then 16 bytes of nibbles,
low nibble = weight j, high nibble = weight j + 16), exactly as ggml's quantize_row_q4_0_ref does in f32:
    max = the weight of largest |w| in the block (the first one on ties), d = max / -8, id = 1 / d (0 when d is 0),
    q = min(15, trunc(w * id + 8.5)), d stored as f16 (round to nearest even).
The Q8_0 weights are dequantized first (w = q8 * d8 in f32, exact). 1-D tensors (norms) and any non Q8_0 matrix are copied
as stored. The output is deterministic: same input, same bytes.

--fixture writes a small JSON fixture (deterministic Q8_0 blocks and their Q4_0 encoding) that the Node test suite checks its
own Q4_0 oracle against, so the Python and the TypeScript encoders are pinned to the same bytes.

Needs numpy. Reads SRC in streaming chunks; never loads the trunk tensors.
"""
import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

GGUF_MAGIC = b"GGUF"
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
SCALAR = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f", T_BOOL: "<?", T_U64: "<Q", T_I64: "<q", T_F64: "<d"}
GGML_F32, GGML_F16, GGML_Q4_0, GGML_Q8_0 = 0, 1, 2, 8
TYPE_BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34), 30: (1, 2)}  # the types this tool reads or writes
TOOL = "tools/extract_mtp.py v1"


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise SystemExit(f"short read: wanted {n} bytes")
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode("utf-8")

    def value(self, t):
        if t == T_STR:
            return self.string()
        if t == T_ARR:
            et, n = self.u32(), self.u64()
            return (et, [self.value(et) for _ in range(n)])
        return struct.unpack(SCALAR[t], self.take(struct.calcsize(SCALAR[t])))[0]


def parse_gguf(path):
    with open(path, "rb") as f:
        r = Reader(f)
        if r.take(4) != GGUF_MAGIC:
            raise SystemExit(f"{path}: not a GGUF file")
        version = r.u32()
        if version not in (2, 3):
            raise SystemExit(f"{path}: GGUF version {version} is not supported")
        n_t, n_kv = r.u64(), r.u64()
        kv = []  # ordered (key, type, value)
        for _ in range(n_kv):
            k = r.string()
            t = r.u32()
            kv.append((k, t, r.value(t)))
        tensors = []
        for _ in range(n_t):
            name = r.string()
            nd = r.u32()
            ne = [r.u64() for _ in range(nd)]
            ty = r.u32()
            off = r.u64()
            tensors.append({"name": name, "ne": ne, "type": ty, "offset": off})
        align = next((v for k, t, v in kv if k == "general.alignment"), 32)
        data_start = (f.tell() + align - 1) // align * align
    for t in tensors:
        if t["type"] not in TYPE_BLOCK:
            t["bytes"] = None
            continue
        bs, ts = TYPE_BLOCK[t["type"]]
        n = 1
        for e in t["ne"]:
            n *= e
        if n % bs:
            raise SystemExit(f"{t['name']}: {n} values are not whole blocks of {bs}")
        t["bytes"] = n // bs * ts
        t["abs"] = data_start + t["offset"]
    return {"version": version, "kv": kv, "tensors": tensors, "align": align}


def put_value(out, t, v):
    if t == T_STR:
        b = v.encode("utf-8")
        out += struct.pack("<Q", len(b)) + b
    elif t == T_ARR:
        et, items = v
        out += struct.pack("<IQ", et, len(items))
        for x in items:
            put_value(out, et, x)
    else:
        out += struct.pack(SCALAR[t], v)


def write_gguf(path, kv, tensors, align=32):
    """kv: [(key, type, value)]; tensors: [(name, ne, type, bytes)]. GGUF v3, data aligned to `align`."""
    head = bytearray(GGUF_MAGIC + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, t, v in kv:
        put_value(head, T_STR, k)
        head += struct.pack("<I", t)
        put_value(head, t, v)
    off, offs = 0, []
    for name, ne, ty, data in tensors:
        offs.append(off)
        off += (len(data) + align - 1) // align * align
    for (name, ne, ty, data), o in zip(tensors, offs):
        put_value(head, T_STR, name)
        head += struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", e) for e in ne) + struct.pack("<IQ", ty, o)
    head += b"\0" * ((-len(head)) % align)
    with open(path, "wb") as f:
        f.write(head)
        for (name, ne, ty, data), o in zip(tensors, offs):
            f.write(data)
            f.write(b"\0" * ((-len(data)) % align))
    return len(head) + off


def q8_0_dequant(raw):
    """Q8_0 blocks (34 B: f16 d, 32 int8) -> f32 [nblocks, 32]; w = q * d is exact in f32."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    q = b[:, 2:].copy().view(np.int8).astype(np.float32)
    return q * d


def q4_0_quant(x):
    """f32 [nblocks, 32] -> Q4_0 bytes, as ggml's quantize_row_q4_0_ref (f32 arithmetic, no fused multiply-add)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    nb = x.shape[0]
    idx = np.abs(x).argmax(axis=1)  # first index of the largest |w| (ggml: strict `amax < |v|`)
    mx = x[np.arange(nb), idx]
    d = (mx / np.float32(-8.0)).astype(np.float32)
    idv = np.zeros_like(d)
    nz = d != 0
    idv[nz] = (np.float32(1.0) / d[nz]).astype(np.float32)
    v = (x * idv[:, None]).astype(np.float32)
    v = (v + np.float32(8.5)).astype(np.float32)
    q = np.minimum(np.trunc(v), np.float32(15)).astype(np.int32)  # C (int8_t) truncates toward zero; v > -1 always
    q = q.astype(np.uint8)
    out = np.empty((nb, 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(nb, 2)
    out[:, 2:] = q[:, :16] | (q[:, 16:] << 4)
    return out.tobytes()


def q4_0_dequant(raw):
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    qs = b[:, 2:]
    q = np.concatenate([qs & 15, qs >> 4], axis=1).astype(np.float32) - np.float32(8)
    return q * d


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(src, out, quant, src_sha=None):
    g = parse_gguf(src)
    kv = {k: (t, v) for k, t, v in g["kv"]}
    arch = kv.get("general.architecture", (None, None))[1]
    if arch != "qwen35":
        raise SystemExit(f"{src}: architecture {arch!r}; the MTP layer is wired for qwen35")
    blocks = kv.get(f"{arch}.block_count", (None, None))[1]
    nextn = kv.get(f"{arch}.nextn_predict_layers", (None, 0))[1]
    if nextn != 1:
        raise SystemExit(f"{src}: {arch}.nextn_predict_layers is {nextn}; this tool extracts exactly one MTP layer")
    trunk = blocks - nextn
    prefix = f"blk.{trunk}."
    mtp = [t for t in g["tensors"] if t["name"].startswith(prefix)]
    if not mtp:
        raise SystemExit(f"{src}: no {prefix}* tensors")
    out_kv = [("general.architecture", T_STR, arch)]
    name = kv.get("general.name", (T_STR, "model"))[1]
    out_kv.append(("general.name", T_STR, f"{name} MTP layer {quant.upper()}"))
    for k, t, v in g["kv"]:  # every hyperparameter of the architecture, in file order (scalars and small arrays)
        if k.startswith(arch + "."):
            out_kv.append((k, t, v))
    src_sha = src_sha or sha256_file(src)
    out_kv += [
        ("youxai.mtp.quant", T_STR, quant.upper()),
        ("youxai.mtp.source.name", T_STR, os.path.basename(src)),
        ("youxai.mtp.source.sha256", T_STR, src_sha),
        ("youxai.mtp.source.bytes", T_U64, os.path.getsize(src)),
        ("youxai.mtp.trunk_layers", T_U32, trunk),
        ("youxai.mtp.tool", T_STR, TOOL),
    ]
    tensors, stats = [], []
    with open(src, "rb") as f:
        for t in mtp:
            if t["bytes"] is None:
                raise SystemExit(f"{t['name']}: ggml type {t['type']} is not one this tool reads")
            f.seek(t["abs"])
            raw = f.read(t["bytes"])
            if len(raw) != t["bytes"]:
                raise SystemExit(f"{t['name']}: short read")
            ty, data, st = t["type"], raw, {"name": t["name"], "ne": t["ne"], "srcType": t["type"], "srcBytes": t["bytes"]}
            if quant == "q4_0" and len(t["ne"]) == 2 and t["type"] == GGML_Q8_0:
                x = q8_0_dequant(raw)
                data, ty = q4_0_quant(x), GGML_Q4_0
                y = q4_0_dequant(data)
                err = (y - x).astype(np.float64)
                st["relRmse"] = float(np.sqrt((err * err).mean() / max(1e-30, (x.astype(np.float64) ** 2).mean())))
                st["maxAbsErr"] = float(np.abs(err).max())
            st["type"], st["bytes"] = ty, len(data)
            tensors.append((t["name"], t["ne"], ty, data))
            stats.append(st)
    size = write_gguf(out, out_kv, tensors, g["align"])
    return {"src": os.path.basename(src), "srcSha256": src_sha, "srcBytes": os.path.getsize(src), "out": os.path.basename(out), "outBytes": size,
            "outSha256": sha256_file(out), "quant": quant.upper(), "trunkLayers": trunk, "tensors": stats,
            "tensorBytes": sum(len(t[3]) for t in tensors), "matrixBytes": sum(len(t[3]) for t in tensors if len(t[1]) == 2)}


def fixture(path):
    """Deterministic Q8_0 blocks (an LCG plus edge cases) and their Q4_0 encoding."""
    rng = np.random.default_rng(20261218)
    blocks = []
    for i in range(48):
        d = np.float16(rng.uniform(1e-4, 4e-2) * (1 if i % 2 else -1))
        q = rng.integers(-127, 128, size=32, dtype=np.int64).astype(np.int8)
        blocks.append((d, q))
    edge = [
        (np.float16(0.01), np.zeros(32, dtype=np.int8)),  # all zero: d = 0, every nibble 8
        (np.float16(0.0), np.arange(32, dtype=np.int8)),  # zero scale
        (np.float16(0.02), np.array([127] + [-127] + [0] * 30, dtype=np.int8)),  # tie on |w|: the first wins (max positive)
        (np.float16(0.02), np.array([-127] + [127] + [0] * 30, dtype=np.int8)),  # tie on |w|: the first wins (max negative)
        (np.float16(0.03), np.array([(k * 9) % 255 - 127 for k in range(32)], dtype=np.int8)),
        (np.float16(-0.0123), np.array([16 * ((k % 16) - 8) for k in range(32)], dtype=np.int64).clip(-127, 127).astype(np.int8)),  # values on the half steps
    ]
    blocks += edge
    raw = b"".join(np.array([d], dtype=np.float16).tobytes() + q.tobytes() for d, q in blocks)
    q4 = q4_0_quant(q8_0_dequant(raw))
    with open(path, "w") as f:
        json.dump({"tool": TOOL, "blocks": len(blocks), "q8_0": raw.hex(), "q4_0": q4.hex()}, f, indent=1)
        f.write("\n")
    return {"fixture": path, "blocks": len(blocks)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--quant", choices=["q8_0", "q4_0"], default="q8_0")
    ap.add_argument("--sha256", help="SHA-256 of SRC when already known (skips hashing it again)")
    ap.add_argument("--report", help="also write the JSON report here")
    ap.add_argument("--fixture", help="write the Q4_0 test fixture JSON here and exit")
    a = ap.parse_args()
    if a.fixture:
        print(json.dumps(fixture(a.fixture)))
        return
    if not a.src or not a.out:
        ap.error("SRC and OUT are required")
    rep = extract(a.src, a.out, a.quant, a.sha256)
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
            f.write("\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "tensors"}))


if __name__ == "__main__":
    sys.exit(main())
