# SPDX-License-Identifier: Apache-2.0
# Export Qwen/Qwen3.5-2B (Qwen3_5ForConditionalGeneration, Apache 2.0) to a compact TEXT-ONLY purrview-g32 checkpoint for the
# decoder engine's `qwen3_5_text` path (src/decoder, Gated DeltaNet + gated full attention), and write a tiny HF reference fixture.
#
#   python export-qwen35-g32.py HF_DIR OUT_DIR [--ref-dir DIR] [--no-ref] [--steps 10]
#
# What is stripped: the whole vision tower (`model.visual.*`) and the multi-token-prediction head (`mtp.*`). What is kept:
# `model.language_model.*`; the head is the tied token table (`tie_word_embeddings`), so there is no lm_head tensor.
#
# Format (model.safetensors, metadata format=purrview-g32, arch=qwen3_5_text), the shipped g32 layout of tools/export_g32.py:
#   quantized matrix W [out, in] -> NAME.qweight U32 [out, in/8] + NAME.scales F16 [out, in/32]; w = (code - 8) * scale.
#   embed                       token table, 4-bit g32, also the head (tied)
#   layers.N.proj               DeltaNet layers: rows in_proj_qkv (6144) | in_proj_z (2048) | in_proj_b (16) | in_proj_a (16) = 8224
#   layers.N.qkv                full-attention layers: rows q_proj (8 heads x [q 256 | gate 256] = 4096) | k_proj (512) | v_proj (512)
#   layers.N.o                  out_proj / o_proj (2048 x 2048)
#   layers.N.gate_up, .down     the MLP (gate rows then up rows)
#   F32 auxiliaries, kept exact: layers.N.conv_w [6144, 4] (depthwise conv1d, kernel 4), layers.N.dn_gp [32] = A_log (16) | dt_bias (16),
#   layers.N.dn_norm [128] (gated RMSNorm weight, plain), layers.N.q_norm / k_norm [256], layers.N.input_norm / post_norm [2048], final_norm [2048].
# Qwen3_5RMSNorm is zero centered: it computes x * rsqrt(mean(x^2) + eps) * (1 + w). Every such weight is exported as (1 + w) in f32, so
# the engine's plain `x * rsqrt(..) * w` kernels are exact. The gated DeltaNet norm (Qwen3_5RMSNormGated) is NOT zero centered and is copied as is.
#
# Reference fixture (--ref-dir): three prompts rendered with the model's own chat template (enable_thinking=False), a 10 step greedy decode of
#   (a) the original BF16 weights, and (b) the exact weights the engine reads (the exported 4-bit codes dequantized, f32 compute). Each step
#   records the next token id and the top 5 (id, logit). Nothing user derived goes in; the prompts are generic.
import argparse, hashlib, importlib.util, json, os, shutil, struct, sys, time
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('export_g32', os.path.join(HERE, '..', 'tools', 'export_g32.py'))
g32 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g32)
G = g32.G
PFX = 'model.language_model.'


QUANT = 'rtn'  # 'rtn' (Wave 7B, default) or 'mse' (scale search, Wave 7C ablation: clips outliers). Set by --quant.
CODES = {}     # --codes FILE: {hf_name: (codes u8, scales f16)} from scripts/calibrate-qwen35-gptq.py (GPTQ). Wins over QUANT for the names it holds.
DEV = torch.device('cpu')
SOURCE = 'Qwen/Qwen3.5-2B'  # --source: recorded in the file metadata
DOWN_BITS = 4  # --down-bits 8 (Wave 8): every down_proj as int8 g32 RTN from the BF16 weights (GPTQ stays on the other matrices); engine: kernels/gemv8.ts


def quant_rtn8(W):
    """int8 g32 RTN, symmetric: scale = f16(absmax / 127), codes = clamp(round(w / scale), -127, 127). Packed four signed bytes to an int32 word (byte k % 4 at bits 8 (k % 4))."""
    out, inn = W.shape
    Wg = W.float().reshape(out, inn // G, G); s = (Wg.abs().amax(-1, keepdim=True) / 127).to(torch.float16).float()
    q = torch.round(Wg / torch.where(s > 0, s, torch.ones_like(s))).clamp(-127, 127).to(torch.int8).reshape(out, inn)
    return q, s.squeeze(-1).to(torch.float16)


def quant_mse(W, lo=0.70, hi=1.15, n=19):
    """Scale-search 4-bit g32: per group of 32, try scale = absmax * t / 7 for 19 values of t in [0.70, 1.15] (each scale rounded to f16, the
    way it is stored), codes = clamp(round(w / scale), -8, 7) + 8, and keep the scale with the least squared error. Same format as RTN
    (w = (code - 8) * scale), so the engine and the kernels are unchanged. RTN is t = 1 with codes limited to 1..15."""
    out, inn = W.shape
    Wg = W.reshape(out, inn // G, G); am = Wg.abs().amax(-1, keepdim=True)
    best = None
    for t in torch.linspace(lo, hi, n).tolist():
        s = (am * t / 7).to(torch.float16).float(); sd = torch.where(s > 0, s, torch.ones_like(s))
        q = torch.round(Wg / sd).clamp(-8, 7); err = ((q * s - Wg) ** 2).sum(-1)
        if best is None: best = (err, s, q)
        else:
            m = err < best[0]
            best = (torch.where(m, err, best[0]), torch.where(m.unsqueeze(-1), s, best[1]), torch.where(m.unsqueeze(-1), q, best[2]))
    _, s, q = best
    return (q + 8).clamp(0, 15).to(torch.uint8).reshape(out, inn), s.squeeze(-1).to(torch.float16)


def quant_rows(W, chunk=8192):
    """Quantize over row chunks (the 248,320 row table would need several GB of f32 temporaries at once)."""
    qs, ss = [], []
    fn = quant_mse if QUANT == 'mse' else g32.quant_rtn
    for r in range(0, W.shape[0], chunk):
        q, s = fn(W[r:r + chunk].float().to(DEV))
        qs.append(q.cpu()); ss.append(s.cpu())
    return torch.cat(qs), torch.cat(ss)


def unpack(qw, s16):
    """Inverse of g32.pack: U32 words [out, in/8] + F16 scales -> f32 dequantized weight [out, in]."""
    out, nw = qw.shape
    w = qw.to(torch.int64) & 0xFFFFFFFF
    codes = torch.stack([(w >> (4 * j)) & 15 for j in range(8)], dim=-1).reshape(out, nw * 8)
    return g32.dequant(codes.to(torch.uint8), s16)


def export(hf, out):
    cfg = json.load(open(os.path.join(hf, 'config.json')))
    tc = cfg['text_config']
    L = tc['num_hidden_layers']; types = tc['layer_types']
    assert tc['tie_word_embeddings'] and tc['attn_output_gate'] and tc['hidden_act'] == 'silu'
    assert tc['rope_parameters']['partial_rotary_factor'] == 0.25 and tc['rope_parameters']['rope_theta'] == 10000000
    assert tc['rms_norm_eps'] == 1e-6 and tc['linear_conv_kernel_dim'] == 4
    f = safe_open(os.path.join(hf, 'model.safetensors-00001-of-00001.safetensors'), 'pt')
    keys = set(f.keys())
    out_t, stats, used = {}, [], set()
    get = lambda n: (used.add(n), f.get_tensor(PFX + n))[1]

    def lin(name, hf_names, rows_expected, bits=4):
        qs, ss, ws = [], [], []
        for n in hf_names:
            W = get(n)
            if bits == 8:
                q, s = [t.cpu() for t in quant_rtn8(W.float().to(DEV))]
                qs.append(q); ss.append(s)
                Wn = W.float(); rel = ((q.float().reshape(W.shape[0], -1, G) * s.float().unsqueeze(-1)).reshape(W.shape) - Wn).pow(2).mean().item() / max(Wn.pow(2).mean().item(), 1e-30)
                stats.append((n, rel)); continue
            if n in CODES: q, s = CODES[n][0].to(torch.uint8), CODES[n][1].to(torch.float16); assert q.shape == W.shape, (n, q.shape, W.shape)
            else: q, s = quant_rows(W)
            qs.append(q); ss.append(s)
            rn = min(4096, W.shape[0]); Wn = W[:rn].float()
            stats.append((n, (g32.dequant(q[:rn], s[:rn]) - Wn).pow(2).mean().item() / max(Wn.pow(2).mean().item(), 1e-30)))
        q = torch.cat(qs); s = torch.cat(ss)
        assert q.shape[0] == rows_expected, (name, q.shape, rows_expected)
        out_t[name + '.qweight'] = (q.contiguous().view(torch.int32) if bits == 8 else g32.pack(q)).contiguous()
        out_t[name + '.scales'] = s.contiguous()

    lin('embed', ['embed_tokens.weight'], tc['vocab_size'])
    zc = lambda n: (1.0 + get(n).float()).contiguous()  # zero centered RMSNorm weight -> plain multiplier
    for i in range(L):
        p = f'layers.{i}.'
        lin(f'layers.{i}.gate_up', [p + 'mlp.gate_proj.weight', p + 'mlp.up_proj.weight'], 2 * tc['intermediate_size'])
        lin(f'layers.{i}.down', [p + 'mlp.down_proj.weight'], tc['hidden_size'], DOWN_BITS)
        out_t[f'layers.{i}.input_norm'] = zc(p + 'input_layernorm.weight')
        out_t[f'layers.{i}.post_norm'] = zc(p + 'post_attention_layernorm.weight')
        if types[i] == 'linear_attention':
            a = p + 'linear_attn.'
            lin(f'layers.{i}.proj', [a + 'in_proj_qkv.weight', a + 'in_proj_z.weight', a + 'in_proj_b.weight', a + 'in_proj_a.weight'], 6144 + 2048 + 16 + 16)
            lin(f'layers.{i}.o', [a + 'out_proj.weight'], tc['hidden_size'])
            cw = get(a + 'conv1d.weight').float()
            assert cw.shape == (6144, 1, 4)
            out_t[f'layers.{i}.conv_w'] = cw.reshape(6144, 4).contiguous()
            out_t[f'layers.{i}.dn_gp'] = torch.cat([get(a + 'A_log').float(), get(a + 'dt_bias').float()]).contiguous()
            out_t[f'layers.{i}.dn_norm'] = get(a + 'norm.weight').float().contiguous()
        else:
            a = p + 'self_attn.'
            lin(f'layers.{i}.qkv', [a + 'q_proj.weight', a + 'k_proj.weight', a + 'v_proj.weight'], 4096 + 512 + 512)
            lin(f'layers.{i}.o', [a + 'o_proj.weight'], tc['hidden_size'])
            out_t[f'layers.{i}.q_norm'] = zc(a + 'q_norm.weight')
            out_t[f'layers.{i}.k_norm'] = zc(a + 'k_norm.weight')
    out_t['final_norm'] = zc('norm.weight')
    left = {k for k in keys if k.startswith(PFX)} - {PFX + u for u in used}
    if left: raise SystemExit(f'unexported language_model tensors: {sorted(left)[:10]}')
    dropped = sorted(k for k in keys if not k.startswith(PFX))
    os.makedirs(out, exist_ok=True)
    meta = {'format': 'purrview-g32', 'group_size': str(G), 'arch': 'qwen3_5_text', 'norm': 'zero-centered RMSNorm weights exported as 1 + w',
            'source': SOURCE, 'head': 'tied 4-bit g32 embed_tokens', 'calibrated': str(bool(CODES)), 'quant': ('gptq' if CODES else QUANT), **({'down_bits': '8'} if DOWN_BITS == 8 else {})}
    save_file(out_t, os.path.join(out, 'model.safetensors'), metadata=meta)
    # Text only config: the original text_config, without the vision tower's settings.
    c2 = {k: v for k, v in cfg.items() if k not in ('vision_config', 'image_token_id', 'video_token_id', 'vision_start_token_id', 'vision_end_token_id')}
    json.dump(c2, open(os.path.join(out, 'config.json'), 'w'), indent=2)
    for fn in ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'generation_config.json', 'LICENSE']:
        if os.path.exists(os.path.join(hf, fn)): shutil.copy(os.path.join(hf, fn), out)
    rel = np.array([e for _, e in stats])
    size = os.path.getsize(os.path.join(out, 'model.safetensors'))
    sha = hashlib.sha256()
    with open(os.path.join(out, 'model.safetensors'), 'rb') as fh:
        for blk in iter(lambda: fh.read(1 << 24), b''): sha.update(blk)
    info = {'tensors': len(out_t), 'linears': len(stats), 'relMseMean': float(rel.mean()), 'relMseMax': float(rel.max()), 'bytes': size,
            'sha256': sha.hexdigest(), 'droppedTensorGroups': sorted({k.split('.')[0] + ('.' + k.split('.')[1] if k.startswith('model.') else '') for k in dropped}), 'meta': meta}
    json.dump(info, open(os.path.join(out, 'export.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))
    return out_t


# --------------------------------------------------------------------------------------------------------- reference fixture
def prompts():
    para = ('The harbour town had three bakeries, a small ferry, and a library that stayed open late on Thursdays. '
            'Every spring the council repainted the railings along the quay and counted the boats that wintered in the shallow basin. ')
    p1 = [{'role': 'system', 'content': 'You are a concise assistant.'}, {'role': 'user', 'content': 'Explain in three sentences how a bicycle stays upright while it is moving.'}]
    p2 = [{'role': 'system', 'content': 'Answer in at most two sentences.'},
          {'role': 'user', 'content': (para * 3) + '\n\nQuestion: how many bakeries does the town have, and what day does the library stay open late?'}]
    p3 = [{'role': 'user', 'content': (para * 34) + '\n\nSummarise the passage above in one sentence.'}]
    return [('short-chat', p1), ('mid-qa', p2), ('long-chunked', p3)]


def run_ref(hf, out, ref_dir, steps):
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    os.makedirs(ref_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(hf)
    cases = []
    for name, msgs in prompts():
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(text, add_special_tokens=False)['input_ids']
        cases.append({'name': name, 'messages': msgs, 'text': text, 'ids': ids})
        print(name, 'prompt tokens', len(ids), 'ends with', repr(text[-40:]))
    THINK = {tok.convert_tokens_to_ids('<think>'), tok.convert_tokens_to_ids('</think>')}

    def decode(model, dtype_note):
        res = []
        for c in cases:
            t0 = time.time()
            x = torch.tensor([c['ids']])
            with torch.no_grad():
                o = model.generate(x, max_new_tokens=steps, do_sample=False, return_dict_in_generate=True, output_logits=True, use_cache=True,
                                   pad_token_id=tok.pad_token_id, eos_token_id=None)
            new = o.sequences[0, len(c['ids']):].tolist()
            top = []
            for st in range(steps):
                lg = o.logits[st][0].float()
                v, ix = torch.topk(lg, 5)
                top.append([[int(i), float(a)] for i, a in zip(ix, v)])
            res.append({'name': c['name'], 'next_ids': new, 'top5': top, 'think_tokens': sum(1 for t in new if t in THINK),
                        'text': tok.decode(new, skip_special_tokens=False)})
            print(dtype_note, c['name'], new, repr(res[-1]['text'][:80]), f'{time.time() - t0:.1f}s')
        return res

    fx = {'model': 'Qwen/Qwen3.5-2B', 'steps': steps, 'enable_thinking': False, 'cases': [{k: c[k] for k in ('name', 'text', 'ids')} for c in cases]}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(hf, dtype=torch.bfloat16)
    del model.model.visual
    model.eval()
    fx['bf16'] = decode(model, 'bf16')
    # Simulated 4 bit: the exact dequantized weights the engine reads, from the EXPORTED file, f32 compute.
    f = safe_open(os.path.join(out, 'model.safetensors'), 'pt')
    lm = model.model.language_model
    model.float()
    sd = lm.state_dict()
    def dq(name): return unpack(f.get_tensor(name + '.qweight'), f.get_tensor(name + '.scales'))
    def dq8(name):
        q = f.get_tensor(name + '.qweight').contiguous().view(torch.int8); sc = f.get_tensor(name + '.scales').float()
        return (q.float().reshape(q.shape[0], -1, G) * sc.unsqueeze(-1)).reshape(q.shape[0], -1)
    with torch.no_grad():
        lm.embed_tokens.weight.copy_(dq('embed'))
        model.lm_head.weight = lm.embed_tokens.weight  # tied
        for i, layer in enumerate(lm.layers):
            gu = dq(f'layers.{i}.gate_up'); I = gu.shape[0] // 2
            layer.mlp.gate_proj.weight.copy_(gu[:I]); layer.mlp.up_proj.weight.copy_(gu[I:])
            layer.mlp.down_proj.weight.copy_(dq8(f'layers.{i}.down') if DOWN_BITS == 8 else dq(f'layers.{i}.down'))
            if hasattr(layer, 'linear_attn'):
                a = layer.linear_attn; pw = dq(f'layers.{i}.proj')
                a.in_proj_qkv.weight.copy_(pw[:6144]); a.in_proj_z.weight.copy_(pw[6144:8192]); a.in_proj_b.weight.copy_(pw[8192:8208]); a.in_proj_a.weight.copy_(pw[8208:])
                a.out_proj.weight.copy_(dq(f'layers.{i}.o'))
                # The exact auxiliaries come from the exported file. (Loading the HF model in bf16 rounds the checkpoint's F32 A_log and
                # gated norm weight to bf16; the engine reads the F32 values, so the f32 reference must too.)
                assert torch.equal(a.conv1d.weight.reshape(6144, 4), f.get_tensor(f'layers.{i}.conv_w'))
                gp = f.get_tensor(f'layers.{i}.dn_gp')
                a.A_log.copy_(gp[:16]); a.dt_bias.copy_(gp[16:]); a.norm.weight.copy_(f.get_tensor(f'layers.{i}.dn_norm'))
            else:
                a = layer.self_attn; qw = dq(f'layers.{i}.qkv')
                a.q_proj.weight.copy_(qw[:4096]); a.k_proj.weight.copy_(qw[4096:4608]); a.v_proj.weight.copy_(qw[4608:])
                a.o_proj.weight.copy_(dq(f'layers.{i}.o'))
                assert torch.equal(1.0 + a.q_norm.weight, f.get_tensor(f'layers.{i}.q_norm')) and torch.equal(1.0 + a.k_norm.weight, f.get_tensor(f'layers.{i}.k_norm'))
            assert torch.equal(1.0 + layer.input_layernorm.weight, f.get_tensor(f'layers.{i}.input_norm'))
            assert torch.equal(1.0 + layer.post_attention_layernorm.weight, f.get_tensor(f'layers.{i}.post_norm'))
        assert torch.equal(1.0 + lm.norm.weight, f.get_tensor('final_norm'))
    fx['sim4'] = decode(model, 'sim4-f32')
    json.dump(fx, open(os.path.join(ref_dir, 'fixture.json'), 'w'))
    agree = [sum(1 for a, b in zip(x['next_ids'], y['next_ids']) if a == b) for x, y in zip(fx['bf16'], fx['sim4'])]
    print('bf16 vs sim4 greedy agreement per prompt (of', steps, '):', agree, '| think tokens:', [r['think_tokens'] for r in fx['bf16'] + fx['sim4']])
    return fx


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('hf'); ap.add_argument('out')
    ap.add_argument('--ref-dir'); ap.add_argument('--no-ref', action='store_true'); ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--skip-export', action='store_true'); ap.add_argument('--down-bits', type=int, choices=[4, 8], default=4)
    ap.add_argument('--quant', choices=['mse', 'rtn'], default='rtn'); ap.add_argument('--source', default='Qwen/Qwen3.5-2B'); ap.add_argument('--codes'); ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    a = ap.parse_args()
    QUANT = a.quant; SOURCE = a.source; DEV = torch.device(a.device); DOWN_BITS = a.down_bits
    if a.codes: CODES = torch.load(a.codes)
    if not a.skip_export: export(a.hf, a.out)
    if a.ref_dir and not a.no_ref: run_ref(a.hf, a.out, a.ref_dir, a.steps)
