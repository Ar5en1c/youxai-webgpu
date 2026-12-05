# SPDX-License-Identifier: Apache-2.0
# Shared pieces. The EAGL1 drafter block, group-32 4-bit quantiser/packer and EAGL1 writer compute op for op
# what eagleStepCpu in src/neuralDraft.ts computes. Also here: an EAGL1 reader (dequantises any EAGL1 file back into an EagleNet), the
# engine-weights loader that turns the WebGPU engine's own purrview-g32 checkpoint
# (qwen3.5-2b-g32-d8-v64k-w8e: GPTQ 4-bit g32, int8 down_proj, 64K vocab trim) into a "sim4" HF model,
# and the replay acceptance simulator.
import copy, json, struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

EPS = 1e-6
G = 32


def rms(x, w=None):
    y = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS).to(x.dtype)
    return y * w if w is not None else y


class EagleNet(nn.Module):
    """hn = rms(h)*norm; z = fc([hn; e]); zn = rms(z)*mlp_norm; h' = z + down(silu(gate zn) * up zn);
    logits = lm_head(rms(h')*out_norm)."""

    def __init__(self, H, I, V, W_hot=None, out_scale=1.0):
        super().__init__()
        self.H, self.I, self.V = H, I, V
        self.norm = nn.Parameter(torch.ones(H))
        self.mlp_norm = nn.Parameter(torch.ones(H))
        self.out_norm = nn.Parameter(torch.full((H,), float(out_scale)))
        self.fc = nn.Linear(2 * H, H, bias=False)
        self.gate = nn.Linear(H, I, bias=False)
        self.up = nn.Linear(H, I, bias=False)
        self.down = nn.Linear(I, H, bias=False)
        self.lm_head = nn.Linear(H, V, bias=False)
        self.embed = nn.Embedding(V, H)
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.weight[:, :H].copy_(torch.eye(H))
            self.fc.weight[:, H:].normal_(0, 0.5 / (2 * H) ** 0.5)
            self.down.weight.zero_()
            if W_hot is not None:
                self.lm_head.weight.copy_(W_hot.float())
                self.embed.weight.copy_(W_hot.float())

    def step(self, h, tok):
        hn = rms(h, self.norm)
        z = self.fc(torch.cat([hn, self.embed(tok)], -1))
        zn = rms(z, self.mlp_norm)
        h2 = z + self.down(Fn.silu(self.gate(zn)) * self.up(zn))
        return h2, self.lm_head(rms(h2, self.out_norm))


# ----------------------------------------------------------------------------- 4-bit, group 32
def quant4(w, g=32):
    """Zero point 8, value (code - 8) * scale, per-group MSE search over the clipping divisor, scales rounded
    to f16 before codes are chosen (exactly what the engine dequantises). """
    w = w.detach().float()
    R, C = w.shape
    wg = w.reshape(R, C // g, g)
    amax = wg.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_err, best_s = None, None
    for div in (6.5, 7.0, 7.25, 7.5, 7.75, 8.0):
        s = (amax / div).half().float().clamp_min(6e-8)
        q = torch.clamp(torch.round(wg / s), -8, 7)
        err = ((q * s - wg) ** 2).sum(-1, keepdim=True)
        if best_err is None:
            best_err, best_s = err, s
        else:
            m = err < best_err
            best_err = torch.where(m, err, best_err); best_s = torch.where(m, s, best_s)
    q = torch.clamp(torch.round(wg / best_s), -8, 7)
    codes = (q + 8).to(torch.uint8).reshape(R, C)
    deq = (q * best_s).reshape(R, C)
    return codes, best_s.squeeze(-1).half(), deq


def pack4(codes):
    c = codes.cpu().numpy().astype(np.uint32)
    R, C = c.shape
    c = c.reshape(R, C // 8, 8)
    words = np.zeros((R, C // 8), dtype=np.uint32)
    for k in range(8):
        words |= c[:, :, k] << np.uint32(4 * k)
    return words


def unpack4(words, R, C):
    w = np.asarray(words, dtype=np.uint32).reshape(R, C // 8)
    out = np.zeros((R, C // 8, 8), dtype=np.uint8)
    for k in range(8):
        out[:, :, k] = (w >> np.uint32(4 * k)) & np.uint32(15)
    return out.reshape(R, C)


QNAMES = (('fc', 'fc'), ('mlp.gate', 'gate'), ('mlp.up', 'up'), ('mlp.down', 'down'), ('lm_head', 'lm_head'), ('embed', 'embed'))


def quantize_eagle(net, g=32):
    qn = copy.deepcopy(net).float().cpu()
    qt = {}
    for fname, attr in QNAMES:
        mod = getattr(qn, attr)
        codes, sc, deq = quant4(mod.weight.data, g)
        mod.weight.data.copy_(deq); qt[fname] = (codes, sc)
    return qn, qt


def a16(n):
    return (n + 15) & ~15


def write_eagl1(path, net, qt, draft_to_target, vocab, g=32, kind='eagle'):
    """Mirror of encodeEagleModel in src/neuralDraft.ts."""
    H, I, V = net.H, net.I, net.V
    config = {'hiddenSize': H, 'intermediateSize': I, 'vocabSize': int(vocab), 'draftVocabSize': V, 'maxDraftSteps': 4,
              'groupSize': g, 'rmsEps': EPS, 'hasFcFusion': True, 'activation': 'silu', 'embedScale': 1}
    parts, cursor = [], 0

    def add(name, dtype, shape, data):
        nonlocal cursor
        parts.append(({'name': name, 'dtype': dtype, 'shape': list(shape), 'offset': cursor, 'bytes': len(data)}, data))
        cursor = a16(cursor + len(data))

    f32 = lambda t: t.detach().float().cpu().numpy().astype('<f4').tobytes()
    add('norm.weight', 'f32', [H], f32(net.norm))
    add('mlp_norm.weight', 'f32', [H], f32(net.mlp_norm))
    add('out_norm.weight', 'f32', [H], f32(net.out_norm))
    for name in ('fc', 'mlp.gate', 'mlp.up', 'mlp.down', 'lm_head', 'embed'):
        codes, sc = qt[name]
        R, C = codes.shape
        add(f'{name}.qweight', 'q4', [R, C], pack4(codes).astype('<u4').tobytes())
        add(f'{name}.scales', 'f16', [R, C // g], sc.cpu().numpy().astype('<f2').tobytes())
    add('draft_to_target', 'u32', [V], np.asarray(draft_to_target, dtype='<u4').tobytes())
    payload = a16(cursor)
    header = {'format': 'EAGL1', 'version': 1, 'kind': kind, 'config': config, 'scaleDtype': 'f16', 'payloadBytes': payload,
              'tensors': [p[0] for p in parts]}
    js = json.dumps(header, separators=(',', ':')).encode()
    hl = a16(12 + len(js)) - 12
    out = bytearray(12 + hl + payload)
    out[0:8] = b'EAGL1\0\0\0'
    struct.pack_into('<I', out, 8, hl)
    out[12:12 + hl] = b' ' * hl
    out[12:12 + len(js)] = js
    base = 12 + hl
    for e, d in parts:
        out[base + e['offset']: base + e['offset'] + len(d)] = d
    open(path, 'wb').write(bytes(out))
    return len(out)


def eagl1_size(H, I, V, g=32):
    """Exact payload bytes of write_eagl1 (header excluded; add ~1.7 KB)."""
    q = lambda R, C: a16(R * C // 2) + a16(R * C // g * 2)
    return 3 * a16(4 * H) + q(H, 2 * H) + 2 * q(I, H) + q(H, I) + 2 * q(V, H) + a16(4 * V)


def read_eagl1(path_or_bytes):
    """Parse an EAGL1 file (same checks as decodeEagleModel, subset) -> (header, dict of numpy arrays, dequantised EagleNet, d2t)."""
    b = open(path_or_bytes, 'rb').read() if isinstance(path_or_bytes, str) else bytes(path_or_bytes)
    assert b[:8] == b'EAGL1\0\0\0', 'bad magic'
    hl = struct.unpack_from('<I', b, 8)[0]
    assert (12 + hl) % 16 == 0
    hdr = json.loads(b[12:12 + hl].decode('utf-8'))
    base = 12 + hl
    assert base + hdr['payloadBytes'] == len(b), 'payload size mismatch'
    c = hdr['config']; g = c['groupSize']
    raw = {}
    for e in hdr['tensors']:
        assert e['offset'] % 16 == 0
        seg = b[base + e['offset']: base + e['offset'] + e['bytes']]
        n = int(np.prod(e['shape']))
        if e['dtype'] == 'f32':
            raw[e['name']] = np.frombuffer(seg, '<f4').reshape(e['shape'])
        elif e['dtype'] == 'f16':
            raw[e['name']] = np.frombuffer(seg, '<f2').astype(np.float32).reshape(e['shape'])
        elif e['dtype'] == 'u32':
            raw[e['name']] = np.frombuffer(seg, '<u4').reshape(e['shape'])
        elif e['dtype'] == 'q4':
            assert len(seg) == n // 2
            raw[e['name']] = (np.frombuffer(seg, '<u4'), e['shape'])
    H, I, V = c['hiddenSize'], c['intermediateSize'], c['draftVocabSize']
    net = EagleNet(H, I, V)
    deq = {}
    for fname, attr in QNAMES:
        words, (R, C) = raw[f'{fname}.qweight']
        codes = unpack4(words, R, C).astype(np.float32) - 8.0
        sc = raw[f'{fname}.scales']
        w = (codes.reshape(R, C // g, g) * sc[:, :, None]).reshape(R, C)
        deq[fname] = w
    with torch.no_grad():
        net.norm.copy_(torch.from_numpy(raw['norm.weight'].copy()))
        net.mlp_norm.copy_(torch.from_numpy(raw.get('mlp_norm.weight', raw['norm.weight']).copy()))
        net.out_norm.copy_(torch.from_numpy(raw.get('out_norm.weight', raw['norm.weight']).copy()))
        for fname, attr in QNAMES:
            getattr(net, attr).weight.copy_(torch.from_numpy(deq[fname]))
    d2t = raw['draft_to_target'].astype(np.int64) if 'draft_to_target' in raw else np.arange(V)
    return hdr, raw, net, d2t


def eagle_chain_f64(net, h, tok_hot, steps):
    sd = {k: v.detach().double().cpu() for k, v in net.state_dict().items()}

    def r(x, w):
        return x / torch.sqrt((x * x).mean() + EPS) * w
    h = torch.as_tensor(h, dtype=torch.float64)
    toks, logit_max = [], []
    t = tok_hot
    for _ in range(steps):
        hn = r(h, sd['norm'])
        z = sd['fc.weight'] @ torch.cat([hn, sd['embed.weight'][t]])
        zn = r(z, sd['mlp_norm'])
        g_ = sd['gate.weight'] @ zn
        a = g_ / (1 + torch.exp(-g_)) * (sd['up.weight'] @ zn)
        h = z + sd['down.weight'] @ a
        lg = sd['lm_head.weight'] @ r(h, sd['out_norm'])
        t = int(lg.argmax()); toks.append(t); logit_max.append(float(lg[t]))
    return toks, logit_max


# ------------------------------------------------------------------ engine checkpoint -> sim4 HF model
def unpack_engine4(qw, s16):
    out, nw = qw.shape
    w = qw.to(torch.int64) & 0xFFFFFFFF
    codes = torch.stack([(w >> (4 * j)) & 15 for j in range(8)], dim=-1).reshape(out, nw * 8)
    return ((codes.float() - 8.0).reshape(out, -1, G) * s16.float().unsqueeze(-1)).reshape(out, -1)


def unpack_engine8(qw, s16):
    q = qw.contiguous().view(torch.int8)
    return (q.float().reshape(q.shape[0], -1, G) * s16.float().unsqueeze(-1)).reshape(q.shape[0], -1)


@torch.no_grad()
def load_engine_weights(model, st_path, keep, dev='cuda'):
    """Copy the exact weights the WebGPU engine reads (scripts/export-qwen35-g32.py run_ref 'sim4' path) into an
    HF Qwen3_5ForConditionalGeneration (any dtype). Embedding rows of kept ids get the engine's 4-bit rows; the
    other 184K rows keep the original values but are never emitted (callers mask them). Returns per-matrix
    relative MSE against the original weights as a mapping self-check (~0.01 expected; a wrong row map gives ~2)."""
    from safetensors import safe_open
    f = safe_open(st_path, 'pt', device='cpu')
    lm = model.model.language_model
    rel = {}

    def put(param, w, name):
        w = w.to(param.device, torch.float32)
        ref = param.data.float()
        rel[name] = float(((w - ref) ** 2).mean() / (ref ** 2).mean().clamp_min(1e-30))
        param.data.copy_(w.to(param.dtype))
    dq = lambda n: unpack_engine4(f.get_tensor(n + '.qweight').to(dev), f.get_tensor(n + '.scales').to(dev))
    keep_t = torch.as_tensor(keep, dtype=torch.long)
    E = dq('embed')
    ref = lm.embed_tokens.weight.data[keep_t.to(lm.embed_tokens.weight.device)].float()
    rel['embed'] = float(((E.to(ref.device) - ref) ** 2).mean() / (ref ** 2).mean())
    lm.embed_tokens.weight.data[keep_t.to(lm.embed_tokens.weight.device)] = E.to(lm.embed_tokens.weight.device, lm.embed_tokens.weight.dtype)
    for i, layer in enumerate(lm.layers):
        gu = dq(f'layers.{i}.gate_up'); I = gu.shape[0] // 2
        put(layer.mlp.gate_proj.weight, gu[:I], f'{i}.gate'); put(layer.mlp.up_proj.weight, gu[I:], f'{i}.up')
        put(layer.mlp.down_proj.weight, unpack_engine8(f.get_tensor(f'layers.{i}.down.qweight').to(dev), f.get_tensor(f'layers.{i}.down.scales').to(dev)), f'{i}.down')
        if hasattr(layer, 'linear_attn'):
            a = layer.linear_attn; pw = dq(f'layers.{i}.proj')
            put(a.in_proj_qkv.weight, pw[:6144], f'{i}.qkv'); put(a.in_proj_z.weight, pw[6144:8192], f'{i}.z')
            put(a.in_proj_b.weight, pw[8192:8208], f'{i}.b'); put(a.in_proj_a.weight, pw[8208:], f'{i}.a')
            put(a.out_proj.weight, dq(f'layers.{i}.o'), f'{i}.out')
            gp = f.get_tensor(f'layers.{i}.dn_gp')
            a.A_log.data.copy_(gp[:16].to(a.A_log.device, a.A_log.dtype)); a.dt_bias.data.copy_(gp[16:].to(a.dt_bias.device, a.dt_bias.dtype))
            a.norm.weight.data.copy_(f.get_tensor(f'layers.{i}.dn_norm').to(a.norm.weight.device, a.norm.weight.dtype))
        else:
            a = layer.self_attn; qw = dq(f'layers.{i}.qkv')
            put(a.q_proj.weight, qw[:4096], f'{i}.q'); put(a.k_proj.weight, qw[4096:4608], f'{i}.k'); put(a.v_proj.weight, qw[4608:], f'{i}.v')
            put(a.o_proj.weight, dq(f'layers.{i}.o'), f'{i}.o')
    return rel


# ------------------------------------------------------------------ exact greedy replay simulation
@torch.no_grad()
def replay(net, F, C, offs, ns, t2d, d2t, K, dev='cuda', groups=None, vmask=None):
    """Greedy speculative decoding replayed on fixpoint transcripts (batched over sequences). Sequence s occupies rows offs[s] .. offs[s]+ns[s]-1; row g holds the feature that produced
    token C[g]. vmask: optional bool [V] restricting the drafter head (slicing a hot vocab to its first rows).
    Returns {group: {'tau', 'alpha':[...], 'tokens', 'verifies'}}."""
    net = net.to(dev).float().eval()
    off = torch.as_tensor(offs, device=dev); n = torch.as_tensor(ns, device=dev)
    S = off.numel(); N = F.shape[0]
    j = torch.zeros(S, dtype=torch.long, device=dev)
    produced = torch.zeros(S, device=dev); verifies = torch.zeros(S, device=dev)
    reach = torch.zeros(S, 4, device=dev); hit = torch.zeros(S, 4, device=dev)
    while True:
        act = j < n - 1
        if not act.any():
            break
        ia = torch.nonzero(act).squeeze(1)
        g = off[ia] + j[ia]
        rem = n[ia] - 1 - j[ia]
        h = F[g].float(); tok = t2d[C[g]]
        drafts = []
        for k in range(K):
            h, lg = net.step(h, tok)
            if vmask is not None:
                lg = lg.masked_fill(~vmask, float('-inf'))
            d = lg.argmax(-1); drafts.append(d2t[d]); tok = d
        ok = torch.ones(ia.numel(), dtype=torch.bool, device=dev)
        acc = torch.zeros(ia.numel(), dtype=torch.long, device=dev)
        for k in range(K):
            live = ok & ((k + 1) <= rem)
            truth = C[torch.clamp(g + k + 1, max=N - 1)]
            good = live & (drafts[k] == truth)
            reach[ia, k] += live.float(); hit[ia, k] += good.float()
            acc += good.long(); ok = good
        prod = torch.minimum(acc + 1, rem)
        produced[ia] += prod.float(); verifies[ia] += 1; j[ia] += prod
    groups = groups or {'all': list(range(S))}
    res = {}
    for name, idx in groups.items():
        sel = torch.zeros(S, dtype=torch.bool, device=dev); sel[torch.as_tensor(idx, device=dev, dtype=torch.long)] = True
        res[name] = {'tau': round(float(produced[sel].sum() / verifies[sel].sum().clamp_min(1)), 4),
                     'alpha': [round(float(hit[sel, k].sum() / reach[sel, k].sum().clamp_min(1)), 4) for k in range(K)],
                     'tokens': int(produced[sel].sum()), 'verifies': int(verifies[sel].sum())}
    return res
