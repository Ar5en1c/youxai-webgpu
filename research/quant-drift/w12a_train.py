# SPDX-License-Identifier: Apache-2.0
# Stage 2 (one CUDA GPU, A100 class): hot vocabulary, EAGLE multi-step rollout training on sim4 (engine-weight)
# features, replay evaluation under sim4 and bf16 targets, 4-bit EAGL1 export plus probe vectors.
#   python w12a_train.py --out OUT [--baseline OLD.eagl1] [--warm 1] [--V 12288] [--minutes 32]
# OUT must hold stage 1's sim4_embed_kept.pt and feats_{train_sim4,eval_sim4,eval_bf16}.pt (w12a_gen.py).
import argparse, hashlib, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as Fn
from w12a_common import EagleNet, quantize_eagle, write_eagl1, read_eagl1, eagle_chain_f64, eagl1_size, rms, replay

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True, help='stage 1 output dir; results are written here too')
ap.add_argument('--baseline', default='', help='optional older EAGL1 drafter: warm start source and replay baseline')
ap.add_argument('--vocab', type=int, default=248320, help='target model vocabulary size')
ap.add_argument('--select-set', default='w12a_test', help='eval set used for checkpoint selection and the export choice')
ap.add_argument('--V', type=int, default=12288)
ap.add_argument('--I', type=int, default=1024)
ap.add_argument('--minutes', type=float, default=32)
ap.add_argument('--bs', type=int, default=2048)
ap.add_argument('--lr', type=float, default=6e-4)
ap.add_argument('--ce_w', type=float, default=0.5)
ap.add_argument('--cos_w', type=float, default=0.3)
ap.add_argument('--noise', type=float, default=0.12, help='max relative Gaussian noise on the step-1 target feature')
ap.add_argument('--warm', type=int, default=1, help='warm start fc/mlp/norms from --baseline when given')
ap.add_argument('--val_every_min', type=float, default=4)
ap.add_argument('--tag', default='main')
a = ap.parse_args()
dev = 'cuda'  # training uses bf16 autocast on CUDA
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True
LOG = open(os.path.join(a.out, f'train-{a.tag}.log'), 'a')
STEP_W = [1.0, 0.8, 0.6, 0.4]


def log(*x):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(v) for v in x)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def status(msg):
    open(os.path.join(a.out, 'STATUS'), 'w').write(time.strftime('%H:%M:%S ') + msg + '\n')


REP = {'tag': a.tag, 'args': vars(a)}
EK = torch.load(os.path.join(a.out, 'sim4_embed_kept.pt'))
E_kept = EK['E_kept'].to(dev)                      # [64000, H] the engine's dequantised 4-bit head rows
keep = EK['keep'].to(dev)
VOCAB = a.vocab
H = E_kept.shape[1]
kidx = torch.full((VOCAB,), -1, dtype=torch.long, device=dev); kidx[keep] = torch.arange(keep.numel(), device=dev)


def load_feats(tag):
    D = torch.load(os.path.join(a.out, f'feats_{tag}.pt'))
    D['F'] = D['F'].to(dev); D['C'] = D['C'].to(dev); D['AM'] = D['AM'].to(dev)
    N = D['F'].shape[0]
    END = torch.zeros(N, dtype=torch.long)
    for m in D['meta']:
        END[m['off']:m['off'] + m['n']] = m['off'] + m['n'] - 1
    D['END'] = END.to(dev)
    return D


TR = load_feats('train_sim4')
EV = {'sim4': load_feats('eval_sim4'), 'bf16': load_feats('eval_bf16')}
F, C, AM, END = TR['F'], TR['C'], TR['AM'], TR['END']
N = F.shape[0]
log('train rows', N, 'seqs', len(TR['meta']), 'eval rows', {k: v['F'].shape[0] for k, v in EV.items()})
REP['train_rows'] = N

# ------------------------------------------------------------------------------- hot vocabulary
cnt = torch.bincount(C, minlength=VOCAB)
cnt[kidx < 0] = 0                                    # never pick an id the engine's 64K trim drops
order = torch.argsort(cnt, descending=True, stable=True)
SETS = sorted({m['set'] for D in EV.values() for m in D['meta']})


def set_rows(D, s):
    idx = [torch.arange(m['off'], m['off'] + m['n']) for m in D['meta'] if m['set'] == s]
    return torch.cat(idx).to(dev) if idx else torch.zeros(0, dtype=torch.long, device=dev)


cov = {}
for v in (4096, 8192, 12288, 16384, 24576, 32768):
    hot = torch.zeros(VOCAB, dtype=torch.bool, device=dev); hot[order[:v]] = True
    row = {'train': round(float(hot[C].float().mean()), 4), 'eagl1_MB': round((eagl1_size(H, a.I, v) + 1700) / 1e6, 2)}
    for cond, D in EV.items():
        for s in SETS:
            r = set_rows(D, s)
            row[f'{s}/{cond}'] = round(float(hot[D['C'][r]].float().mean()), 4)
    cov[v] = row
REP['coverage'] = cov
log('coverage', json.dumps(cov))
d2t = order[:a.V].clone()
t2d = torch.zeros(VOCAB, dtype=torch.long, device=dev); t2d[d2t] = torch.arange(a.V, device=dev)
oov = torch.ones(VOCAB, dtype=torch.bool, device=dev); oov[d2t] = False
W_hot = E_kept[kidx[d2t]].float()
out_scale = float(F[:8192].float().pow(2).mean().sqrt())
anchors = torch.nonzero(torch.arange(N, device=dev) < END).squeeze(1)
log('anchors', anchors.numel(), 'out_scale', round(out_scale, 3))

# ----------------------------------------------------------------------------------------- model
net = EagleNet(H, a.I, a.V, W_hot, out_scale)
if a.warm and a.baseline and os.path.exists(a.baseline):
    _, _, n10, _ = read_eagl1(a.baseline)
    with torch.no_grad():
        for name in ('norm', 'mlp_norm', 'out_norm'):
            getattr(net, name).copy_(getattr(n10, name))
        for name in ('fc', 'gate', 'up', 'down'):
            getattr(net, name).weight.copy_(getattr(n10, name).weight)
    log('warm start from', a.baseline)
net = net.to(dev)


def batch_loss(net, g, noise):
    h = F[g].float()
    if noise > 0:
        sig = torch.rand(g.numel(), 1, device=dev) * noise
        h = h + sig * h.pow(2).mean(-1, keepdim=True).sqrt() * torch.randn_like(h)
    tot, parts = 0.0, []
    for k in range(4):
        gi = torch.clamp(g + k + 1, max=N - 1)
        valid = (g + k + 1) <= END[g]
        tok = t2d[C[torch.clamp(g + k, max=N - 1)]]          # the token the target chose (the accepted path)
        h, lg = net.step(h, tok)
        with torch.no_grad():
            ft = F[gi].float()
            p = torch.softmax(ft @ W_hot.T, -1)
            lab = AM[gi]
            hard = torch.where(oov[lab] | ~valid, torch.full_like(lab, -100), t2d[lab])
        lq = torch.log_softmax(lg.float(), -1)
        vf = valid.float()
        kl = ((p * (torch.log(p.clamp_min(1e-9)) - lq)).sum(-1) * vf).sum() / vf.sum().clamp_min(1)
        ce = Fn.nll_loss(lq, hard, ignore_index=-100) if (hard >= 0).any() else lq.sum() * 0
        cs = ((1 - Fn.cosine_similarity(h.float(), ft, dim=-1)) * vf).sum() / vf.sum().clamp_min(1)
        l = kl + a.ce_w * ce + a.cos_w * cs
        tot = tot + STEP_W[k] * l
        parts.append(float(kl.detach()))
    return tot, parts


def groups_of(D, s, by='domain'):
    gs = {}
    for i, m in enumerate(D['meta']):
        if m['set'] == s:
            gs.setdefault(m[by], []).append(i); gs.setdefault('all', []).append(i)
    return gs


def eval_set(model, cond, s, K, vmask=None, d2t_=None, t2d_=None):
    D = EV[cond]
    sel = [i for i, m in enumerate(D['meta']) if m['set'] == s and m['n_fix'] >= 2]
    offs = [D['meta'][i]['off'] for i in sel]; ns = [D['meta'][i]['n_fix'] for i in sel]
    gs = {}
    for j, i in enumerate(sel):
        gs.setdefault(D['meta'][i]['domain'], []).append(j); gs.setdefault('all', []).append(j)
    return replay(model, D['F'], D['C'], offs, ns, t2d if t2d_ is None else t2d_, d2t if d2t_ is None else d2t_, K, dev, gs, vmask)


# -------------------------------------------------------------------------------------- training
big = [p for n_, p in net.named_parameters() if n_.startswith(('lm_head', 'embed'))]
small = [p for n_, p in net.named_parameters() if not n_.startswith(('lm_head', 'embed'))]
opt = torch.optim.AdamW([{'params': small, 'lr': a.lr}, {'params': big, 'lr': a.lr * 0.25}], weight_decay=0.0, betas=(0.9, 0.95))
base = [g['lr'] for g in opt.param_groups]
t0, step, total, hist, vals = time.time(), 0, None, [], []
best = (-1.0, None)
last_val = time.time()
net.train()
while True:
    el = time.time() - t0
    if el > a.minutes * 60:
        break
    if step == 50:
        total = int(a.minutes * 60 / (el / 50))
    frac = step / total if total else 0
    mult = min(1.0, (step + 1) / 200) * (0.5 * (1 + math.cos(math.pi * min(frac, 1.0))) * 0.95 + 0.05)
    for gp, b in zip(opt.param_groups, base):
        gp['lr'] = b * mult
    g = anchors[torch.randint(0, anchors.numel(), (a.bs,), device=dev)]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        tot, parts = batch_loss(net, g, a.noise)
    opt.zero_grad(set_to_none=True)
    tot.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    step += 1
    if step % 250 == 0:
        hist.append([step, round(float(tot), 4)] + [round(x, 4) for x in parts])
        log('step', step, '/', total, 'loss', round(float(tot), 4), 'kl', [round(x, 3) for x in parts], f'{time.time() - t0:.0f}s')
        status(f'train step {step}/{total} loss {float(tot):.3f}')
    if time.time() - last_val > a.val_every_min * 60:
        net.eval()
        r = eval_set(net, 'sim4', a.select_set, 3)['all']    # model selection on one held-out split only
        vals.append([step, r['tau'], r['alpha']]); log('val', a.select_set, 'sim4 K3', r)
        if r['tau'] > best[0]:
            best = (r['tau'], {k: v.detach().clone() for k, v in net.state_dict().items()}, step)
        net.train(); last_val = time.time()
net.eval()
r = eval_set(net, 'sim4', a.select_set, 3)['all']; vals.append([step, r['tau'], r['alpha']])
if r['tau'] >= best[0]:
    best = (r['tau'], {k: v.detach().clone() for k, v in net.state_dict().items()}, step)
net.load_state_dict(best[1])
REP['train'] = {'steps': step, 'seconds': round(time.time() - t0, 1), 'loss_hist': hist, 'val_hist': vals, 'best_step': best[2], 'best_val_tau_K3': best[0]}
log('training done', step, 'steps; best K3 val tau', best[0], 'at', best[2])
torch.save({'state': net.state_dict(), 'd2t': d2t.cpu(), 'H': H, 'I': a.I, 'V': a.V}, os.path.join(a.out, f'drafter-{a.tag}-fp.pt'))

# ------------------------------------------------------------------------------------ evaluation
status('eval')
Q, qt = quantize_eagle(net)
REP['quant_rel_mse'] = {n_: float(((getattr(Q, at).weight - getattr(net, at).weight.detach().float().cpu()) ** 2).mean() / (getattr(net, at).weight.detach().float().cpu() ** 2).mean())
                        for n_, at in (('fc', 'fc'), ('gate', 'gate'), ('up', 'up'), ('down', 'down'), ('lm_head', 'lm_head'), ('embed', 'embed'))}
slice8 = torch.zeros(a.V, dtype=torch.bool, device=dev); slice8[:8192] = True
t2d8 = torch.zeros(VOCAB, dtype=torch.long, device=dev); t2d8[d2t[:8192]] = torch.arange(8192, device=dev)
DRAFTERS = {'w12a_fp': (net, None, None, None), 'w12a_q4': (Q, None, None, None), 'w12a_q4_slice8k': (Q, slice8, d2t, t2d8)}
if a.baseline and os.path.exists(a.baseline):
    _, _, n10, d10 = read_eagl1(a.baseline)
    d10 = torch.as_tensor(d10, device=dev)
    t2d10 = torch.zeros(VOCAB, dtype=torch.long, device=dev); t2d10[d10] = torch.arange(d10.numel(), device=dev)
    DRAFTERS['baseline_q4'] = (n10, None, d10, t2d10)
R = {}
for dn, (m, vm, dd, tt) in DRAFTERS.items():
    for cond in ('sim4', 'bf16'):
        for s in SETS:
            for K in (1, 2, 3, 4):
                R.setdefault(dn, {}).setdefault(cond, {}).setdefault(s, {})[f'K{K}'] = eval_set(m, cond, s, K, vm, dd, tt)
        log(dn, cond, {s: R[dn][cond][s]['K3']['all']['tau'] for s in SETS})
REP['replay'] = R
# fixpoint coverage of the eval transcripts (how much of each set the exact replay sees)
REP['eval_fixpoint'] = {cond: {s: {'tokens': sum(m['n'] for m in D['meta'] if m['set'] == s), 'fix_tokens': sum(m['n_fix'] for m in D['meta'] if m['set'] == s)} for s in SETS} for cond, D in EV.items()}

# ------------------------------------------------------------------------------- speed projection
VERIFY = {2: 24.35, 3: 28.25, 4: 35.05}          # Wave 11A M1 idle bench, ms per verify pass (range midpoints)
DRAFT8K = {2: 2.5, 3: 3.0, 4: 3.45}              # Wave 11A drafter ms per call at 8,192 hot rows
D0 = 51.33                                       # Wave 11A mean d0 tok/s on the 6 bench prompts
step_bytes = lambda V: 8257536 + V * 1152
def proj(tau, K, V):
    dm = DRAFT8K[K] + K * 0.53 * (step_bytes(V) / step_bytes(8192) - 1)
    tps = tau * 1000 / (VERIFY[K] + dm)
    return round(tps, 1), round(tps / D0, 3)
REP['speed_model'] = {'verify_ms': VERIFY, 'drafter_ms_8k': DRAFT8K, 'd0_tok_s': D0, 'note': 'tok/s = tau * 1000 / (verify_ms(K) + drafter_ms(K, V)); per-step drafter time scales with weight bytes read'}
PRJ = {}
for dn, Vd in [('w12a_q4', a.V), ('w12a_q4_slice8k', 8192)] + ([('baseline_q4', int(DRAFTERS['baseline_q4'][2].numel()))] if 'baseline_q4' in DRAFTERS else []):
    for cond in ('sim4', 'bf16'):
        for s in SETS:
            for K in (2, 3, 4):
                for grp, v in R[dn][cond][s][f'K{K}'].items():
                    PRJ.setdefault(dn, {}).setdefault(cond, {}).setdefault(s, {}).setdefault(grp, {})[f'K{K}'] = proj(v['tau'], K, Vd)
REP['projection'] = PRJ
# choose the export (full V vs 8K slice) on the NEW test split only, sim4, best K
pick = lambda dn: max(PRJ[dn]['sim4'][a.select_set]['all'][f'K{K}'][0] for K in (2, 3, 4))
choice = 'w12a_q4' if pick('w12a_q4') >= pick('w12a_q4_slice8k') else 'w12a_q4_slice8k'
REP['export_choice'] = {'choice': choice, 'full_best_tok_s': pick('w12a_q4'), 'slice8k_best_tok_s': pick('w12a_q4_slice8k')}
log('export choice', REP['export_choice'])

# ---------------------------------------------------------------------------------------- export
status('export')
for name, sub in (('full', a.V), ('v8k', 8192)):
    ex = EagleNet(H, a.I, sub)
    with torch.no_grad():
        for p_ in ('norm', 'mlp_norm', 'out_norm'):
            getattr(ex, p_).copy_(getattr(net, p_))
        for p_ in ('fc', 'gate', 'up', 'down'):
            getattr(ex, p_).weight.copy_(getattr(net, p_).weight)
        ex.lm_head.weight.copy_(net.lm_head.weight[:sub]); ex.embed.weight.copy_(net.embed.weight[:sub])
    exq, eqt = quantize_eagle(ex)
    path = os.path.join(a.out, f'qwen35-2b-eagle-w12a-{name}.eagl1')
    size = write_eagl1(path, ex, eqt, d2t[:sub].cpu().numpy(), VOCAB)
    REP.setdefault('eagl1', {})[name] = {'path': os.path.basename(path), 'bytes': size, 'V': sub, 'sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest(),
                                         'under_EAGLE_MAX_BYTES_35MiB': size <= 35 * 1024 * 1024}
    # round trip: decode the file we just wrote and compare to the in-memory dequantised net
    _, _, back, bd2t = read_eagl1(path)
    md = max(float((getattr(back, at).weight - getattr(exq, at).weight).abs().max()) for at in ('fc', 'gate', 'up', 'down', 'lm_head', 'embed'))
    REP['eagl1'][name]['roundtrip_max_abs_diff'] = md
    REP['eagl1'][name]['d2t_roundtrip_ok'] = bool((torch.as_tensor(bd2t) == d2t[:sub].cpu()).all())
    torch.save({'state': exq.state_dict(), 'd2t': d2t[:sub].cpu(), 'H': H, 'I': a.I, 'V': sub}, os.path.join(a.out, f'drafter-{a.tag}-{name}-q4.pt'))
    # probe vectors for the engine side cross check (eagleForwardCpu on the decoded file) and local CPU check
    D = EV['sim4']; probes = []
    picks = [m for m in D['meta'] if m['n'] >= 4][::7][:12]
    for m in picks:
        gq = m['off'] + 1
        hvec = D['F'][gq].float().cpu(); last = int(D['C'][gq])
        td = torch.zeros(VOCAB, dtype=torch.long); td[d2t[:sub].cpu()] = torch.arange(sub)
        toks, lmax = eagle_chain_f64(back, hvec, int(td[last]), 4)
        probes.append({'id': m['id'], 'hidden': [float(x) for x in hvec.numpy().astype(np.float32)], 'lastToken': last,
                       'draftIndices': toks, 'tokens': [int(d2t[t]) for t in toks], 'logitMax': lmax})
    json.dump(probes, open(os.path.join(a.out, f'probes-w12a-{name}.json'), 'w'))
json.dump(REP, open(os.path.join(a.out, f'train-{a.tag}.json'), 'w'), indent=1)
log('DONE')
status('TRAIN_DONE')
open(os.path.join(a.out, f'TRAIN_DONE_{a.tag}'), 'w').write('ok')
