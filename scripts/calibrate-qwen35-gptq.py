# SPDX-License-Identifier: Apache-2.0
# GPTQ for the Qwen3.5-2B purrview-g32 export (Wave 7C). Produces a codes file for `export-qwen35-g32.py --codes`.
#
#   python calibrate-qwen35-gptq.py HF_DIR CODES.pt [--text FILE ...] [--chunks 64] [--seq 1024] [--device mps]
#
# Same 4-bit g32 symmetric format as the RTN export (scale = f16(absmax / 7) per group of 32, w = (code - 8) * scale, code in 0..15), so the
# engine and the kernels are unchanged. GPTQ only changes WHICH codes are picked: columns are rounded one at a time and the rounding error
# is pushed onto the not yet rounded columns through the inverse Hessian of the layer input (X^T X from the calibration text).
# Calibration text is generic (the Qwen README, the repo's public docs and sources). Nothing user derived.
#   Hessians: one per distinct layer input. DeltaNet: in_proj_{qkv,z,b,a} share one, out_proj has its own; attention: q/k/v share one, o_proj
#   its own; MLP: gate/up share one, down has its own; the tied head's Hessian is the final norm output (embed_tokens is quantized as the head).
import argparse, glob, json, os, sys, time
import torch
from safetensors import safe_open
import importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('export_g32', os.path.join(HERE, '..', 'tools', 'export_g32.py'))
g32 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g32)
G = g32.G
PFX = 'model.language_model.'


def gptq(W, Hinv, block=128):
    """W f32 [rows, K] (rows independent), Hinv upper Cholesky factor of the damped inverse Hessian [K, K]. Returns (codes u8 [rows, K], scales f16 [rows, K/G])."""
    rows, K = W.shape
    W = W.clone(); codes = torch.empty(rows, K, dtype=torch.uint8, device=W.device); scales = torch.empty(rows, K // G, dtype=torch.float16, device=W.device)
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K); W1 = W[:, i1:i2].clone(); Err = torch.zeros_like(W1); Hb = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if (i1 + i) % G == 0:
                s16 = (W1[:, i:i + G].abs().amax(-1) / 7).to(torch.float16); s = s16.float(); sd = torch.where(s > 0, s, torch.ones_like(s))
                scales[:, (i1 + i) // G] = s16
            w = W1[:, i]; q = torch.round(w / sd).clamp(-8, 7); codes[:, i1 + i] = (q + 8).to(torch.uint8)
            err = (w - q * s) / Hb[i, i]
            W1[:, i:] -= err.unsqueeze(1) * Hb[i, i:].unsqueeze(0); Err[:, i] = err
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    return codes, scales


def hinv_factor(H, damp=0.01):
    H = H.clone(); d = torch.diag(H); dead = d == 0
    H[dead, dead] = 1.0
    H += damp * torch.diag(H).mean() * torch.eye(H.shape[0], device=H.device)
    L = torch.linalg.cholesky(H); Hi = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hi, upper=True), dead


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('hf'); ap.add_argument('out'); ap.add_argument('--text', nargs='*', default=[])
    ap.add_argument('--chunks', type=int, default=64); ap.add_argument('--seq', type=int, default=1024); ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    ap.add_argument('--only', default='')
    a = ap.parse_args(); dev = torch.device(a.device)
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(a.hf)
    texts = [open(p, errors='ignore').read() for p in a.text]
    ids = torch.tensor(tok('\n\n'.join(texts), add_special_tokens=False)['input_ids'])
    n = min(a.chunks, len(ids) // a.seq); assert n >= 8, f'only {len(ids)} calibration tokens'
    batches = ids[:n * a.seq].reshape(n, a.seq); print('calibration tokens', n * a.seq, flush=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(a.hf, dtype=torch.bfloat16); del model.model.visual
    lm = model.model.language_model.to(dev).eval()
    Hs = {}; cnt = {}
    def hook_for(key):
        def f(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            Hs[key] = Hs.get(key, 0) + x.T @ x; cnt[key] = cnt.get(key, 0) + x.shape[0]
        return f
    def hook_out(key):
        def f(mod, args, out):
            x = out.reshape(-1, out.shape[-1]).float()
            Hs[key] = Hs.get(key, 0) + x.T @ x; cnt[key] = cnt.get(key, 0) + x.shape[0]
        return f
    handles = []
    GROUPS = {}  # key -> list of hf tensor names (relative to PFX)
    for i, layer in enumerate(lm.layers):
        p = f'layers.{i}.'
        if hasattr(layer, 'linear_attn'):
            at = layer.linear_attn; handles.append(at.in_proj_qkv.register_forward_pre_hook(hook_for(p + 'in')))
            GROUPS[p + 'in'] = [p + 'linear_attn.in_proj_qkv.weight', p + 'linear_attn.in_proj_z.weight', p + 'linear_attn.in_proj_b.weight', p + 'linear_attn.in_proj_a.weight']
            handles.append(at.out_proj.register_forward_pre_hook(hook_for(p + 'o'))); GROUPS[p + 'o'] = [p + 'linear_attn.out_proj.weight']
        else:
            at = layer.self_attn; handles.append(at.q_proj.register_forward_pre_hook(hook_for(p + 'in')))
            GROUPS[p + 'in'] = [p + 'self_attn.q_proj.weight', p + 'self_attn.k_proj.weight', p + 'self_attn.v_proj.weight']
            handles.append(at.o_proj.register_forward_pre_hook(hook_for(p + 'o'))); GROUPS[p + 'o'] = [p + 'self_attn.o_proj.weight']
        handles.append(layer.mlp.gate_proj.register_forward_pre_hook(hook_for(p + 'gu'))); GROUPS[p + 'gu'] = [p + 'mlp.gate_proj.weight', p + 'mlp.up_proj.weight']
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook_for(p + 'down'))); GROUPS[p + 'down'] = [p + 'mlp.down_proj.weight']
    handles.append(lm.norm.register_forward_hook(hook_out('head'))); GROUPS['head'] = ['embed_tokens.weight']
    t0 = time.time()
    with torch.no_grad():
        for b in range(n):
            lm(input_ids=batches[b:b + 1].to(dev), use_cache=False)
            if b % 8 == 0: print('calib forward', b, '/', n, f'{time.time() - t0:.0f}s', flush=True)
    for h in handles: h.remove()
    del lm, model; torch.mps.empty_cache() if dev.type == 'mps' else None
    f = safe_open(os.path.join(a.hf, 'model.safetensors-00001-of-00001.safetensors'), 'pt')
    out = {}
    for key, names in GROUPS.items():
        if a.only and a.only not in key: continue
        Hinv, dead = hinv_factor((Hs[key] / cnt[key]).to(dev))
        for nm in names:
            Wf = f.get_tensor(PFX + nm).float()
            qs, ss = [], []
            for r in range(0, Wf.shape[0], 16384):
                W = Wf[r:r + 16384].to(dev); W[:, dead] = 0
                q, s = gptq(W, Hinv); qs.append(q.cpu()); ss.append(s.cpu())
            out[nm] = (torch.cat(qs), torch.cat(ss))
            Wq = g32.dequant(out[nm][0][:2048], out[nm][1][:2048]); W0 = Wf[:2048]
            e = ((Wq - W0) ** 2).mean().item() / W0.pow(2).mean().item()
            print(f'{nm} rel weight mse {e:.4f}  {time.time() - t0:.0f}s', flush=True)
        del Hs[key], Hinv
    torch.save(out, a.out); print('saved', a.out, len(out))

if __name__ == '__main__':
    main()
