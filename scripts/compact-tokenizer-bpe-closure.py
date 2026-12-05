#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""BPE-closure compaction of a trimmed Qwen3.5 tokenizer.json (Wave 14A).

A trimmed model ships vocab_keep.json (the original ids of the rows its embedding and head keep). The full
tokenizer.json still carries all 248K entries and merges. Stripping it to the kept tokens alone breaks BPE:
many kept tokens are built by merges through intermediate tokens that were dropped. This script keeps

  * every kept token (vocab_keep.json),
  * every merge-tree ancestor of a kept token (the closure: both halves of the first merge that produces a
    kept token, recursively), and
  * only the merges whose two halves and whose product are all in that set.

BPE then runs exactly as before on any word whose full tokenization is kept, and on words that reached a
dropped token it stops at kept subwords instead of falling back to single bytes. Ids are unchanged (the
vocab maps tokens to their ORIGINAL ids), so BpeTokenizer.setKeep(vocab_keep) works on the output as is.

Usage:
  python3 scripts/compact-tokenizer-bpe-closure.py \
      [--dir weights/qwen3.5-2b-g32-d8-v64k-w8e] [--out tokenizer.compact.json]

Writes minified JSON (no ASCII escaping, the same bytes JSON.stringify would write) and prints a summary.
"""
import argparse
import hashlib
import json
import os
import sys


def compact(tj, keep_ids):
    vocab = tj["model"]["vocab"]
    id2tok = {i: t for t, i in vocab.items()}
    merges = [m.split(" ") if isinstance(m, str) else list(m) for m in tj["model"]["merges"]]

    # The first (lowest rank) merge producing each token: that is the one BPE uses to build it.
    prod = {}
    for a, b in merges:
        prod.setdefault(a + b, (a, b))

    kept = []
    for i in keep_ids:
        t = id2tok.get(i)
        if t is not None:
            kept.append(t)
    active = set(kept)
    stack = list(kept)
    ancestors = 0
    while stack:
        t = stack.pop()
        p = prod.get(t)
        if not p:
            continue
        for x in p:
            if x not in active:
                active.add(x)
                ancestors += 1
                stack.append(x)

    new_vocab = {t: i for t, i in sorted(((t, vocab[t]) for t in active), key=lambda kv: kv[1])}
    new_merges = [f"{a} {b}" for a, b in merges if a in active and b in active and (a + b) in active]
    keep_set = set(keep_ids)
    out = dict(tj)
    out["added_tokens"] = [a for a in tj["added_tokens"] if a["id"] in keep_set]
    out["model"] = dict(tj["model"])
    out["model"]["vocab"] = new_vocab
    out["model"]["merges"] = new_merges
    stats = {
        "keptTokens": len(kept),
        "ancestorTokens": ancestors,
        "vocabEntries": len(new_vocab),
        "merges": len(new_merges),
        "addedTokens": len(out["added_tokens"]),
        "sourceVocabEntries": len(vocab),
        "sourceMerges": len(merges),
    }
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="weights/qwen3.5-2b-g32-d8-v64k-w8e")
    ap.add_argument("--tokenizer", default=None, help="default: <dir>/tokenizer.json")
    ap.add_argument("--keep", default=None, help="default: <dir>/vocab_keep.json")
    ap.add_argument("--out", default=None, help="default: <dir>/tokenizer.compact.json")
    a = ap.parse_args()
    tok_path = a.tokenizer or os.path.join(a.dir, "tokenizer.json")
    keep_path = a.keep or os.path.join(a.dir, "vocab_keep.json")
    out_path = a.out or os.path.join(a.dir, "tokenizer.compact.json")

    with open(tok_path, "r", encoding="utf-8") as f:
        tj = json.load(f)
    with open(keep_path, "r", encoding="utf-8") as f:
        keep = json.load(f)["keep"]
    if any(keep[i] <= keep[i - 1] for i in range(1, len(keep))):
        sys.exit("vocab_keep must be strictly ascending")

    out, stats = compact(tj, keep)
    data = json.dumps(out, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(data)
    src_bytes = os.path.getsize(tok_path)
    stats.update({
        "source": tok_path,
        "out": out_path,
        "sourceBytes": src_bytes,
        "outBytes": len(data),
        "savedBytes": src_bytes - len(data),
        "outSha256": hashlib.sha256(data).hexdigest(),
    })
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
