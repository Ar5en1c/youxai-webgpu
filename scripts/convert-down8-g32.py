# SPDX-License-Identifier: Apache-2.0
# Repack the 4-bit down projections of a purrview-g32 export as signed bytes (meta down_bits = 8), EXACTLY: code q8 = code4 - 8 (-8..7), same f16 scale,
# so every dequantized weight is bit-identical to the 4-bit file's. This is the engine's 8-bit path test file (layout, kernels, dispatch): its
# outputs must equal the 4-bit export's up to float summation order. It carries NO quality gain, since the values are still 4-bit. The real
# mixed precision file, int8 RTN from the BF16 weights, comes from `export-qwen35-g32.py --down-bits 8` (needs the HF checkpoint and torch).
#   python convert-down8-g32.py SRC_DIR OUT_DIR       (standard library only; copies every other tensor and file verbatim)
import json, mmap, os, shutil, struct, sys

src, out = sys.argv[1], sys.argv[2]
f = open(os.path.join(src, 'model.safetensors'), 'rb'); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
hl = struct.unpack('<Q', mm[:8])[0]; header = json.loads(mm[8:8 + hl]); body = 8 + hl
meta = dict(header.pop('__metadata__', {}))
LO = bytes(((b & 15) - 8) & 255 for b in range(256)); HI = bytes((((b >> 4) & 15) - 8) & 255 for b in range(256))
out_header, chunks, off = {}, [], 0
for name, t in sorted(header.items(), key=lambda kv: kv[1]['data_offsets'][0]):
    s, e = t['data_offsets']; raw = mm[body + s:body + e]; shape = list(t['shape'])
    if name.endswith('.down.qweight'):
        n = len(raw); b = bytearray(2 * n); b[0::2] = raw.translate(LO); b[1::2] = raw.translate(HI); raw = bytes(b)
        shape = [shape[0], shape[1] * 2]   # U32 [out, in/4]: four signed bytes per word
    out_header[name] = {'dtype': t['dtype'], 'shape': shape, 'data_offsets': [off, off + len(raw)]}; chunks.append(raw); off += len(raw)
meta.update({'down_bits': '8', 'down_bits_note': 'exact int8 repack of the 4 bit down projections (engine path test file)'})
hb = json.dumps({'__metadata__': meta, **out_header}, separators=(',', ':')).encode(); hb += b' ' * ((-len(hb)) % 8)
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, 'model.safetensors'), 'wb') as w:
    for blk in [struct.pack('<Q', len(hb)), hb] + chunks: w.write(blk)
for fn in os.listdir(src):
    if fn not in ('model.safetensors', 'export.json') and os.path.isfile(os.path.join(src, fn)): shutil.copy(os.path.join(src, fn), out)
print(json.dumps({'bytes': os.path.getsize(os.path.join(out, 'model.safetensors')), 'srcBytes': os.path.getsize(os.path.join(src, 'model.safetensors'))}))
