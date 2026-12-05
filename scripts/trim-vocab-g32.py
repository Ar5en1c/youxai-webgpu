# SPDX-License-Identifier: Apache-2.0
# Exact vocabulary trim of a purrview-g32 export (Qwen3.5-2B): keep ~40K of the 248,320 token rows in the tied 4-bit embedding / head.
#
#   python trim-vocab-g32.py SRC_DIR OUT_DIR [--target 40000] [--keep-file FILE]
#
# Pure standard library (no torch, no numpy): the embedding is stored row by row (embed.qweight U32 [V, K/8], embed.scales F16 [V, K/32]), so
# trimming is a byte-exact row selection. Every kept row is bit-identical to the source row, and every other tensor is copied verbatim.
# Because the head is tied and each head row is an independent dot product, the trimmed model's logits equal the source's logits at the kept ids.
#
# Which ids stay (new ids keep the original order, so `keep` is a strictly ascending subsequence):
#   - every added / special token (chat template, <think>, <|im_*|>, ...), and every single byte-level token (so any text can still be spelled),
#   - then the lowest-id tokens whose bytes are English / code / JSON text: ASCII, plus Latin-1 / Latin Extended-A and general punctuation
#     (curly quotes, dashes, bullets, ellipsis, euro ...). The Qwen BPE ids follow merge order, so low ids are the most common merges.
#     The cut-off id is searched so the total lands on --target.
#   Everything else (CJK, Cyrillic, Arabic, rare symbols, long-tail multi-script merges) is dropped. At run time the tokenizer spells a dropped
#   original id as its byte tokens (src/decoder/tokenizer.ts setKeep), so a prompt never hits a missing row.
# Outputs: model.safetensors (trimmed), config.json (text_config.vocab_size), vocab_keep.json ({"keep": [...]}), export.json, and the tokenizer /
# chat template files copied unchanged.
import argparse, hashlib, json, mmap, os, shutil, struct


def byte_decoder():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def text_ok(bs):
    """English / code / JSON text: ASCII, or UTF-8 that decodes to Latin-1 / Latin Extended-A / general punctuation / a few symbols."""
    try: s = bs.decode('utf-8')
    except UnicodeDecodeError: return False
    for ch in s:
        o = ord(ch)
        if o < 128 or 0xA0 <= o <= 0x17F or 0x2010 <= o <= 0x2027 or 0x2030 <= o <= 0x205E or o in (0x20AC, 0x2122, 0x2190, 0x2192, 0x2212, 0x2248, 0x2260, 0x2264, 0x2265, 0xB7, 0x25CF): continue
        return False
    return True


info_tiers = []


def choose(tj, target, freq_files=(), words_file=None, word_floor=12):
    v = tj['model']['vocab']; dec = byte_decoder()
    added = {a['id'] for a in tj['added_tokens']}
    must = set(added)
    for c in dec: must.add(v[c])  # all 256 single byte tokens
    good = []
    for t, i in v.items():
        if i in must: continue
        if text_ok(bytes(dec[c] for c in t)): good.append(i)
    good.sort()
    need = target - len(must)
    if need < 0 or need > len(good): raise SystemExit(f'target {target} outside [{len(must)}, {len(must) + len(good)}]')
    # Rank by effective corpus frequency (most frequent first, ties by lower id): the counts of every --freq file added together, with whole English
    # word tokens (token minus its leading space is a word of --words, 3+ letters) raised to at least --word-floor so rare-in-the-corpus words
    # like " damage" or " lessons" are not lost to the corpus' code bias. Anything still unranked is filled by lowest id.
    goodset = set(good); eff = {}
    for ff in freq_files:
        for k, c in json.load(open(ff))['freq'].items(): eff[int(k)] = eff.get(int(k), 0) + c
    nwords = 0
    if words_file:
        words = {w.strip().lower() for w in open(words_file, errors='ignore') if w.strip().isalpha()}
        for t, i in v.items():
            w = t[1:] if t.startswith('\u0120') else t
            if i in goodset and len(w) >= 3 and w.isascii() and w.isalpha() and w.lower() in words: nwords += 1; eff[i] = max(eff.get(i, 0), word_floor)
    ranked = sorted((i for i in eff if i in goodset), key=lambda i: (-eff[i], i))
    chosen = ranked[:need]; taken = set(chosen)
    lowfill = 0
    for i in good:
        if len(chosen) >= need: break
        if i not in taken: chosen.append(i); taken.add(i); lowfill += 1
    info_tiers.extend([len(ranked), lowfill])
    keep = sorted(must | set(chosen))
    return keep, {'mustKeep': len(must), 'textCandidates': len(good), 'freqFiles': [os.path.basename(x) for x in freq_files], 'wordsFile': bool(words_file), 'wordTokens': nwords, 'wordFloor': word_floor, 'rankedCandidates': info_tiers[0], 'lowIdFill': info_tiers[1], 'minEffFreqKept': eff.get(chosen[need - 1] if False else min(chosen, key=lambda i: eff.get(i, 0)), 0)}


def read_st(path):
    f = open(path, 'rb'); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    hl = struct.unpack('<Q', mm[:8])[0]; header = json.loads(mm[8:8 + hl]); return f, mm, 8 + hl, header


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('out'); ap.add_argument('--target', type=int, default=40000); ap.add_argument('--keep-file'); ap.add_argument('--freq', action='append', default=[]); ap.add_argument('--words'); ap.add_argument('--word-floor', type=int, default=12)
    a = ap.parse_args()
    tj = json.load(open(os.path.join(a.src, 'tokenizer.json')))
    cfg = json.load(open(os.path.join(a.src, 'config.json')))
    tc = cfg.get('text_config', cfg); V = tc['vocab_size']
    if a.keep_file: keep = json.load(open(a.keep_file))['keep']; info = {'keepFile': a.keep_file}
    else: keep, info = choose(tj, a.target, a.freq, a.words, a.word_floor)
    assert keep == sorted(set(keep)) and keep[-1] < V
    f, mm, body, header = read_st(os.path.join(a.src, 'model.safetensors'))
    meta = header.pop('__metadata__', {})
    out_header, chunks, off = {}, [], 0
    for name, t in sorted(header.items(), key=lambda kv: kv[1]['data_offsets'][0]):
        s, e = t['data_offsets']; raw = mm[body + s:body + e]; shape = list(t['shape'])
        if name in ('embed.qweight', 'embed.scales'):
            assert shape[0] == V, (name, shape, V)
            rb = (e - s) // V; assert rb * V == e - s
            raw = b''.join(raw[i * rb:(i + 1) * rb] for i in keep); shape[0] = len(keep)
        out_header[name] = {'dtype': t['dtype'], 'shape': shape, 'data_offsets': [off, off + len(raw)]}
        chunks.append(raw); off += len(raw)  # contiguous, no holes (the safetensors rule)
    meta = dict(meta); meta.update({'vocab_trim': 'rows of embed.* selected by vocab_keep.json', 'vocab_source': str(V), 'vocab_kept': str(len(keep))})
    hdr = {'__metadata__': meta, **out_header}
    hb = json.dumps(hdr, separators=(',', ':')).encode(); hb += b' ' * ((-len(hb)) % 8)
    os.makedirs(a.out, exist_ok=True)
    sha = hashlib.sha256()
    with open(os.path.join(a.out, 'model.safetensors'), 'wb') as w:
        for blk in [struct.pack('<Q', len(hb)), hb] + chunks: w.write(blk); sha.update(blk)
    c2 = json.loads(json.dumps(cfg)); (c2['text_config'] if 'text_config' in c2 else c2)['vocab_size'] = len(keep)
    json.dump(c2, open(os.path.join(a.out, 'config.json'), 'w'), indent=2)
    json.dump({'keep': keep, 'sourceVocab': V}, open(os.path.join(a.out, 'vocab_keep.json'), 'w'), separators=(',', ':'))
    for fn in ['tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'generation_config.json', 'LICENSE']:
        if os.path.exists(os.path.join(a.src, fn)): shutil.copy(os.path.join(a.src, fn), a.out)
    size = os.path.getsize(os.path.join(a.out, 'model.safetensors'))
    srcsize = os.path.getsize(os.path.join(a.src, 'model.safetensors'))
    res = {'sourceVocab': V, 'keptVocab': len(keep), 'srcBytes': srcsize, 'bytes': size, 'savedBytes': srcsize - size, 'sha256': sha.hexdigest(), **info}
    json.dump(res, open(os.path.join(a.out, 'trim.json'), 'w'), indent=1); print(json.dumps(res, indent=1))


if __name__ == '__main__': main()
