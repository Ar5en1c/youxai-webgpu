# SPDX-License-Identifier: Apache-2.0
# Stage 1 (one CUDA GPU, A100 class): self-distilled transcripts and teacher-forced features from Qwen3.5-2B in
# two conditions:
#   sim4 : the exact weights the WebGPU engine reads (qwen3.5-2b-g32-d8-v64k-w8e: GPTQ 4-bit g32, int8 down,
#          64K vocab trim), dequantised into the HF model; outputs restricted to the 64K kept ids (the engine
#          cannot emit any other id). Features in fp32.
#   bf16 : the original HF checkpoint in bf16, full vocab.
# Each stage writes its outputs and is skipped when they already exist (restartable).
#
#   python w12a_gen.py --engine-dir ENGINE --train-prompts train.jsonl --eval-prompts eval.jsonl --out OUT \
#       --stages check,gen_train,gen_eval,tf_train,tf_eval,fidelity [--limit N]
# Prompt files are JSONL rows {id, domain, set, split?, max_new, messages, tools?}; see prompts/README.md.
import argparse, json, os, time
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, LogitsProcessor, LogitsProcessorList
from w12a_common import load_engine_weights

ap = argparse.ArgumentParser()
ap.add_argument('--engine-dir', required=True, help='g32 engine export dir (model.safetensors + vocab_keep.json)')
ap.add_argument('--train-prompts', required=True, help='JSONL of training prompts (rows with split=train are used)')
ap.add_argument('--eval-prompts', required=True, help='JSONL of held-out prompts')
ap.add_argument('--model', default='Qwen/Qwen3.5-2B')
ap.add_argument('--out', required=True)
ap.add_argument('--stages', default='check,gen_train,gen_eval,tf_train,tf_eval,fidelity')
ap.add_argument('--limit', type=int, default=0, help='smoke: prompts per file')
ap.add_argument('--max_new_cap', type=int, default=0, help='smoke: cap max_new')
ap.add_argument('--tok_budget', type=int, default=200000, help='batch size x (prompt + max_new) budget for generate')
ap.add_argument('--bs_max', type=int, default=192)
ap.add_argument('--gen_dtype', default='bf16', choices=['bf16', 'fp32'])
ap.add_argument('--gen_minutes', type=float, default=0, help='time cap for the train generation (uniform sample of batches)')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = 'cuda'
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
LOG = open(os.path.join(a.out, 'gen.log'), 'a')


def log(*x):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(v) for v in x)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def status(msg):
    open(os.path.join(a.out, 'STATUS'), 'w').write(time.strftime('%H:%M:%S ') + msg + '\n')


MID = a.model
tok = AutoTokenizer.from_pretrained(MID)
keep = json.load(open(os.path.join(a.engine_dir, 'vocab_keep.json')))['keep']
assert len(keep) == 64000
ST = os.path.join(a.engine_dir, 'model.safetensors')


def load(kind, dtype):
    m = Qwen3_5ForConditionalGeneration.from_pretrained(MID, dtype=dtype)
    if hasattr(m.model, 'visual'):
        del m.model.visual
    m = m.to(dev).eval()
    rel = None
    if kind == 'sim4':
        rel = load_engine_weights(m, ST, keep, dev)
    return m, rel


VOCAB = None
keep_t = torch.tensor(keep, device=dev)


class KeptOnly(LogitsProcessor):
    def __init__(self, V):
        self.bias = torch.full((V,), float('-inf'), device=dev); self.bias[keep_t] = 0

    def __call__(self, input_ids, scores):
        return scores + self.bias[: scores.shape[-1]].to(scores.dtype)


def render(r):
    kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if r.get('tools'):
        kw['tools'] = r['tools']
    return tok.apply_chat_template(r['messages'], **kw)


def rows_of(path, split=None):
    rows = [json.loads(l) for l in open(path)]
    if split:
        rows = [r for r in rows if r.get('split') == split]
    if a.limit:
        by = {}
        for r in rows:
            by.setdefault(r['domain'], []).append(r)
        rows = [r for d in by for r in by[d][:max(1, a.limit // len(by))]]
    return rows


EOS = None


@torch.no_grad()
def generate(model, rows, tag, kept_only):
    path = os.path.join(a.out, f'gens_{tag}.json')
    done = json.load(open(path)) if os.path.exists(path) else {}
    todo = [r for r in rows if r['id'] not in done]
    log(f'gen {tag}: {len(done)} cached, {len(todo)} to do')
    ids = {r['id']: tok(render(r), add_special_tokens=False)['input_ids'] for r in todo}
    mx = lambda r: min(r['max_new'], a.max_new_cap) if a.max_new_cap else r['max_new']
    order = sorted(todo, key=lambda r: (mx(r), len(ids[r['id']])))
    tok.padding_side = 'left'
    procs = LogitsProcessorList([KeptOnly(model.lm_head.weight.shape[0])]) if kept_only else None
    t0, ntok, nb = time.time(), 0, 0
    batches, b = [], 0
    while b < len(order):
        mn = mx(order[b]); L = len(ids[order[b]['id']])
        e = b
        while e < len(order) and mx(order[e]) == mn and (e - b + 1) * (max(L, len(ids[order[e]['id']])) + mn) <= a.tok_budget and e - b < a.bs_max:
            L = max(L, len(ids[order[e]['id']])); e += 1
        e = max(e, b + 1)
        batches.append((order[b:e], mn)); b = e
    # random batch order so a time cap drops a uniform sample of prompts, not whole domains
    import random
    random.Random(7).shuffle(batches)
    for bi, (batch, mn) in enumerate(batches):
        if a.gen_minutes and tag.startswith('train') and time.time() - t0 > a.gen_minutes * 60:
            log(f'gen {tag}: time cap hit after {bi}/{len(batches)} batches'); break
        enc = tok.pad({'input_ids': [ids[r['id']] for r in batch]}, return_tensors='pt').to(dev)
        out = model.generate(**enc, max_new_tokens=mn, do_sample=False, temperature=None, top_p=None, top_k=None,
                             logits_processor=procs, pad_token_id=tok.pad_token_id or EOS[0], eos_token_id=EOS)
        P = enc['input_ids'].shape[1]
        for j, r in enumerate(batch):
            g = out[j, P:].tolist(); cut = len(g)
            for k, t in enumerate(g):
                if t in EOS:
                    cut = k + 1; break
            done[r['id']] = g[:cut]; ntok += cut
        nb += 1
        el = time.time() - t0
        log(f'gen {tag} batch {bi + 1}/{len(batches)} bs={len(batch)} P={P} max_new={mn} tokens={ntok} {el:.0f}s {ntok / max(el, 1e-6):.0f} tok/s')
        status(f'gen {tag} batch {bi + 1}/{len(batches)} {ntok} tok {el:.0f}s')
        if nb % 10 == 0:
            json.dump(done, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path)
    json.dump(done, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path)
    return done, ntok, time.time() - t0


@torch.no_grad()
def teacher_force(model, rows, gens, tag, kept_only, E_rows, tok_budget=24000):
    """Right-padded batched teacher forcing (causal, so padding never touches a valid position). Row j of a
    sequence = post final norm feature at position P-1+j, which produced gen[j]. AM[j] = target argmax there
    (over the 64K kept ids for sim4, full vocab for bf16). n_fix = longest prefix where AM == gen."""
    path = os.path.join(a.out, f'feats_{tag}.pt')
    if os.path.exists(path):
        log('skip', path); return
    lm = model.model.language_model
    seqs = []
    for r in rows:
        g = gens.get(r['id'], [])
        if len(g) < 2:
            continue
        p = tok(render(r), add_special_tokens=False)['input_ids']
        seqs.append((r, p, g))
    seqs.sort(key=lambda s: len(s[1]) + len(s[2]))
    Fs, Cs, AMs, meta = [None] * len(seqs), [None] * len(seqs), [None] * len(seqs), [None] * len(seqs)
    t0 = time.time(); b = 0; ntok = 0; nfix = 0
    order = list(range(len(seqs)))
    while b < len(order):
        e = b; L = 0
        while e < len(order) and (e - b + 1) * max(L, len(seqs[order[e]][1]) + len(seqs[order[e]][2])) <= tok_budget:
            L = max(L, len(seqs[order[e]][1]) + len(seqs[order[e]][2])); e += 1
        e = max(e, b + 1); L = max(L, len(seqs[order[b]][1]) + len(seqs[order[b]][2]))
        x = torch.full((e - b, L), tok.pad_token_id or 0, dtype=torch.long, device=dev)
        msk = torch.zeros((e - b, L), dtype=torch.long, device=dev)
        for j, i in enumerate(order[b:e]):
            s = seqs[i][1] + seqs[i][2]
            x[j, :len(s)] = torch.tensor(s, device=dev); msk[j, :len(s)] = 1
        f = lm(input_ids=x, attention_mask=msk, use_cache=False).last_hidden_state
        for j, i in enumerate(order[b:e]):
            r, p, g = seqs[i]; P, n = len(p), len(g)
            fr = f[j, P - 1:P - 1 + n].float()
            lg = fr @ E_rows.T
            am = keep_t[lg.argmax(-1)] if kept_only else lg.argmax(-1)
            gt = torch.tensor(g, device=dev)
            mism = torch.nonzero(am != gt)
            nf = int(mism[0]) if mism.numel() else n
            Fs[i] = fr.half().cpu(); Cs[i] = gt.cpu(); AMs[i] = am.cpu()
            meta[i] = {'id': r['id'], 'domain': r['domain'], 'split': r.get('split', 'eval'), 'set': r.get('set', 'train'), 'P': P, 'n': n, 'n_fix': nf}
            ntok += n; nfix += nf
        b = e
        if b % 200 < (e - b + 1) or b == len(order):
            log(f'tf {tag} {b}/{len(order)} tokens={ntok} fix={nfix / max(ntok, 1):.3f} {time.time() - t0:.0f}s')
            status(f'tf {tag} {b}/{len(order)}')
    off = 0
    for m in meta:
        m['off'] = off; off += m['n']
    torch.save({'F': torch.cat(Fs), 'C': torch.cat(Cs), 'AM': torch.cat(AMs), 'meta': meta}, path)
    st = {'tag': tag, 'seqs': len(meta), 'tokens': ntok, 'fixpoint_tokens': nfix, 'fixpoint_frac': round(nfix / max(ntok, 1), 4),
          'seqs_truncated': sum(m['n_fix'] < m['n'] for m in meta), 'seconds': round(time.time() - t0, 1)}
    json.dump(st, open(os.path.join(a.out, f'tfstats_{tag}.json'), 'w'), indent=1)
    log('tf done', json.dumps(st))


stages = a.stages.split(',')
train_rows = rows_of(a.train_prompts, 'train')
eval_rows = rows_of(a.eval_prompts)
REP_PATH = os.path.join(a.out, 'gen_report.json')
REP = json.load(open(REP_PATH)) if os.path.exists(REP_PATH) else {}


def save_rep():
    json.dump(REP, open(REP_PATH, 'w'), indent=1)


sim, rel = load('sim4', torch.float32)
gcfg = sim.generation_config.eos_token_id
EOS = sorted(set(gcfg if isinstance(gcfg, list) else [gcfg]) | {tok.eos_token_id} - {None})
log('eos', EOS, 'vocab', sim.lm_head.weight.shape[0], 'tied', sim.lm_head.weight.data_ptr() == sim.model.language_model.embed_tokens.weight.data_ptr())
E_kept_sim = sim.model.language_model.embed_tokens.weight.data[keep_t].float()
if 'check' in stages:
    REP['engine_weight_rel_mse'] = {'max': max(rel.values()), 'mean': sum(rel.values()) / len(rel), 'embed': rel['embed'],
                                    'worst': sorted(rel.items(), key=lambda kv: -kv[1])[:5]}
    log('sim4 mapping rel mse', json.dumps(REP['engine_weight_rel_mse']))
    assert REP['engine_weight_rel_mse']['max'] < 0.1, 'engine weight mapping looks wrong'
    torch.save({'E_kept': E_kept_sim.cpu(), 'keep': torch.tensor(keep)}, os.path.join(a.out, 'sim4_embed_kept.pt'))
    save_rep()

if 'gen_train' in stages:
    status('gen_train')
    if a.gen_dtype == 'bf16':
        gm = Qwen3_5ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16)
        del gm.model.visual
        gm = gm.to(dev).eval()
        with torch.no_grad():
            for (n1, p1), (n2, p2) in zip(gm.named_parameters(), sim.named_parameters()):
                assert n1 == n2; p1.copy_(p2.to(torch.bfloat16))
    else:
        gm = sim
    g, nt, sec = generate(gm, train_rows, 'train_sim4', True)
    REP['gen_train'] = {'prompts': len(g), 'tokens': nt, 'seconds': round(sec, 1), 'dtype': a.gen_dtype}
    save_rep()
    if gm is not sim:
        del gm; torch.cuda.empty_cache()

if 'gen_eval' in stages:
    status('gen_eval')
    g, nt, sec = generate(sim, eval_rows, 'eval_sim4', True)
    REP['gen_eval_sim4'] = {'prompts': len(g), 'tokens': nt, 'seconds': round(sec, 1)}
    save_rep()

if 'tf_train' in stages:
    status('tf_train')
    teacher_force(sim, train_rows, json.load(open(os.path.join(a.out, 'gens_train_sim4.json'))), 'train_sim4', True, E_kept_sim)

if 'tf_eval' in stages:
    teacher_force(sim, eval_rows, json.load(open(os.path.join(a.out, 'gens_eval_sim4.json'))), 'eval_sim4', True, E_kept_sim)

if 'fidelity' in stages or 'gen_eval_bf16' in stages or 'tf_eval' in stages:
    # bf16 reference condition: its own greedy transcripts and features
    del sim; torch.cuda.empty_cache()
    bf, _ = load('bf16', torch.bfloat16)
    g, nt, sec = generate(bf, eval_rows, 'eval_bf16', False)
    REP['gen_eval_bf16'] = {'prompts': len(g), 'tokens': nt, 'seconds': round(sec, 1)}
    save_rep()
    teacher_force(bf, eval_rows, g, 'eval_bf16', False, bf.lm_head.weight.data.float())
    if 'fidelity' in stages:
        # Same token sequences through both targets: how far are the engine-weight features from bf16 ones?
        sim, _ = load('sim4', torch.float32)
        D = torch.load(os.path.join(a.out, 'feats_eval_bf16.pt'))
        cos, agree, rel_err, cnt = 0.0, 0, 0.0, 0
        lm = sim.model.language_model
        Ek = sim.model.language_model.embed_tokens.weight.data[keep_t].float()
        rows_by = {r['id']: r for r in eval_rows}
        with torch.no_grad():
            for m in D['meta'][::4][:80]:
                r = rows_by[m['id']]
                p = tok(render(r), add_special_tokens=False)['input_ids']; gseq = D['C'][m['off']:m['off'] + m['n']].tolist()
                f = lm(input_ids=torch.tensor([p + gseq], device=dev), use_cache=False).last_hidden_state[0, len(p) - 1:len(p) - 1 + m['n']].float()
                fb = D['F'][m['off']:m['off'] + m['n']].to(dev).float()
                cos += float(torch.nn.functional.cosine_similarity(f, fb, dim=-1).sum())
                rel_err += float(((f - fb).norm(dim=-1) / fb.norm(dim=-1)).sum())
                am_s = keep_t[(f @ Ek.T).argmax(-1)]
                agree += int((am_s == D['AM'][m['off']:m['off'] + m['n']].to(dev)).sum()); cnt += m['n']
        REP['fidelity_sim4_vs_bf16'] = {'positions': cnt, 'mean_cosine': round(cos / cnt, 4), 'mean_rel_l2': round(rel_err / cnt, 4), 'argmax_agreement': round(agree / cnt, 4)}
        log('fidelity', json.dumps(REP['fidelity_sim4_vs_bf16']))
        save_rep()
status('GEN_DONE')
open(os.path.join(a.out, 'GEN_DONE'), 'w').write('ok')
log('DONE')
