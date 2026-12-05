# SPDX-License-Identifier: Apache-2.0
# Exercise the REAL int8 quantizer and packing of export-qwen35-g32.py (quant_rtn8, the int32 view) on real shapes without the HF checkpoint:
# take a g32 export, dequantize each 4-bit down projection to f32, int8 RTN it with the exporter's own function, write meta down_bits = 8.
# The file is a near-lossless re-quantization of the 4-bit values (int8 grid is finer), so engine logits must track the 4-bit file closely.
#   python test-export-down8.py SRC_DIR OUT_DIR        (needs torch, safetensors)
import importlib.util, json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file
HERE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('exp', os.path.join(HERE, 'export-qwen35-g32.py')); exp = importlib.util.module_from_spec(sp); sp.loader.exec_module(exp)
src, out = sys.argv[1], sys.argv[2]
f = safe_open(os.path.join(src, 'model.safetensors'), 'pt'); meta = dict(f.metadata())
t, rel = {}, []
for k in f.keys():
    v = f.get_tensor(k)
    if k.endswith('.down.qweight'):
        n = k[:-len('.qweight')]; W = exp.unpack(v, f.get_tensor(n + '.scales'))
        q, s = exp.quant_rtn8(W)
        assert q.dtype == torch.int8 and q.shape == W.shape and int(q.abs().max()) <= 127
        deq = (q.float().reshape(W.shape[0], -1, 32) * s.float().unsqueeze(-1)).reshape(W.shape)
        rel.append(((deq - W).pow(2).mean() / W.pow(2).mean()).item())
        t[k] = q.contiguous().view(torch.int32).contiguous(); t[n + '.scales'] = s.contiguous()
    elif not k.endswith('.down.scales'): t[k] = v
meta['down_bits'] = '8'
os.makedirs(out, exist_ok=True); save_file(t, os.path.join(out, 'model.safetensors'), metadata=meta)
for fn in os.listdir(src):
    if fn not in ('model.safetensors', 'export.json') and os.path.isfile(os.path.join(src, fn)): shutil.copy(os.path.join(src, fn), out)
print(json.dumps({'downLayers': len(rel), 'relMseVs4bitValuesMax': max(rel), 'bytes': os.path.getsize(os.path.join(out, 'model.safetensors'))}))
