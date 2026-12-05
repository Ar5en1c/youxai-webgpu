# SPDX-License-Identifier: Apache-2.0
# Export a Hugging Face Llama-style decoder (Qwen3, Llama, SmolLM) from bf16 safetensors to the
# purrview group-32 4-bit format the decoder engine (src/decoder) reads. Phi-3 style fused qkv_proj / gate_up_proj are
# taken as they are (same row order as the split form).
#
#   python export_g32.py HF_DIR OUT_DIR [--codes CODES.pt]
#
# Format (model.safetensors, metadata format=purrview-g32):
#   every quantized linear W [out, in] is two tensors
#     NAME.qweight  U32 [out, in/8]   eight 4-bit codes per word, code j at bits 4j (low nibble first,
#                                      the same byte order as the engine's per-row 4-bit family)
#     NAME.scales   F16 [out, in/32]  one scale per 32 consecutive inputs of the row
#   dequant: w = (code - 8) * scale. Symmetric RTN: scale = f16(absmax / 7), code = round(w / scale) + 8,
#   so codes are 1..15 for RTN (0 is legal, a calibrated export may use it).
#   names: embed (the token table, also the head when tied), lm_head (only when untied),
#          layers.N.qkv (q rows, then k rows, then v rows), layers.N.o, layers.N.gate_up (gate rows,
#          then up rows), layers.N.down; F32 vectors layers.N.input_norm, layers.N.post_norm,
#          layers.N.q_norm, layers.N.k_norm (when the model has QK-norm), final_norm.
# --codes takes a dict {hf_linear_name: (codes uint8 [out,in], scales f16 [out,in/32])} from a calibration
# run, so a calibrated export lands in exactly the same format.
import json, os, shutil, sys, glob
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

G = 32

def quant_rtn(W):  # W f32 [out, in] -> codes u8 [out, in], scales f16 [out, in/G]
    out, inn = W.shape
    assert inn % G == 0, (out, inn)
    Wg = W.reshape(out, inn // G, G)
    s16 = (Wg.abs().amax(-1) / 7).to(torch.float16)
    s = s16.float().unsqueeze(-1)
    q = torch.where(s > 0, torch.round(Wg / torch.where(s > 0, s, torch.ones_like(s))), torch.zeros_like(Wg)) + 8
    q = q.clamp(0, 15).to(torch.uint8).reshape(out, inn)
    return q, s16

def pack(q):  # u8 codes [out, in] -> int32 view of u32 words [out, in/8]
    out, inn = q.shape
    q = q.to(torch.int64).reshape(out, inn // 8, 8)
    w = torch.zeros(out, inn // 8, dtype=torch.int64)
    for j in range(8): w |= q[:, :, j] << (4 * j)
    return w.to(torch.uint32) if hasattr(torch, 'uint32') else w.to(torch.int32)

def dequant(q, s16):
    out, inn = q.shape
    return ((q.float().reshape(out, inn // G, G) - 8) * s16.float().unsqueeze(-1)).reshape(out, inn)

def main():
    hf, out = sys.argv[1], sys.argv[2]
    codes = torch.load(sys.argv[sys.argv.index('--codes') + 1]) if '--codes' in sys.argv else {}
    cfg = json.load(open(os.path.join(hf, 'config.json')))
    T = {}
    for f in sorted(glob.glob(os.path.join(hf, '*.safetensors'))):
        with safe_open(f, 'pt') as h:
            for k in h.keys(): T[k] = h.get_tensor(k)
    L = cfg['num_hidden_layers']; tied = cfg.get('tie_word_embeddings', False)
    out_t = {}; used = set(); stats = []
    def lin(name, hf_names):
        Ws, qs, ss = [], [], []
        for n in hf_names:
            used.add(n)
            if n in codes:
                q, s = codes[n]; q = q.to(torch.uint8); s = s.to(torch.float16)
            else:
                q, s = quant_rtn(T[n].float())
            err = (dequant(q, s) - T[n].float()).pow(2).mean().item() / max(T[n].float().pow(2).mean().item(), 1e-30)
            stats.append((n, err)); qs.append(q); ss.append(s)
        q = torch.cat(qs); s = torch.cat(ss)
        out_t[name + '.qweight'] = pack(q).contiguous()
        out_t[name + '.scales'] = s.contiguous()
    vec = lambda name, n: (used.add(n), out_t.__setitem__(name, T[n].float().contiguous()))
    lin('embed', ['model.embed_tokens.weight'])
    if not tied: lin('lm_head', ['lm_head.weight'])
    elif 'lm_head.weight' in T: used.add('lm_head.weight')
    for i in range(L):
        p = f'model.layers.{i}.'
        fused = p + 'self_attn.qkv_proj.weight' in T
        lin(f'layers.{i}.qkv', [p + 'self_attn.qkv_proj.weight'] if fused else [p + 'self_attn.q_proj.weight', p + 'self_attn.k_proj.weight', p + 'self_attn.v_proj.weight'])
        lin(f'layers.{i}.o', [p + 'self_attn.o_proj.weight'])
        lin(f'layers.{i}.gate_up', [p + 'mlp.gate_up_proj.weight'] if p + 'mlp.gate_up_proj.weight' in T else [p + 'mlp.gate_proj.weight', p + 'mlp.up_proj.weight'])
        lin(f'layers.{i}.down', [p + 'mlp.down_proj.weight'])
        vec(f'layers.{i}.input_norm', p + 'input_layernorm.weight')
        vec(f'layers.{i}.post_norm', p + 'post_attention_layernorm.weight')
        if p + 'self_attn.q_norm.weight' in T:
            vec(f'layers.{i}.q_norm', p + 'self_attn.q_norm.weight')
            vec(f'layers.{i}.k_norm', p + 'self_attn.k_norm.weight')
    vec('final_norm', 'model.norm.weight')
    left = set(T) - used
    if left: raise SystemExit(f'unexported tensors: {sorted(left)[:10]}')
    os.makedirs(out, exist_ok=True)
    meta = {'format': 'purrview-g32', 'group_size': str(G), 'calibrated': str(bool(codes)), 'source': os.path.basename(os.path.normpath(hf))}
    save_file(out_t, os.path.join(out, 'model.safetensors'), metadata=meta)
    for f in ['config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja']:
        if os.path.exists(os.path.join(hf, f)): shutil.copy(os.path.join(hf, f), out)
    rel = np.array([e for _, e in stats])
    json.dump({'tensors': len(out_t), 'linears': len(stats), 'relMseMean': float(rel.mean()), 'relMseMax': float(rel.max()),
               'bytes': os.path.getsize(os.path.join(out, 'model.safetensors')), 'meta': meta},
              open(os.path.join(out, 'export.json'), 'w'), indent=1)
    print(open(os.path.join(out, 'export.json')).read())

if __name__ == '__main__':
    main()
