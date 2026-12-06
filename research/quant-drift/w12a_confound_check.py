#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""sim4 vs fp32 vs bf16 confound check (CPU only, no GPU/MPS/WebGPU):
Compare exact unquantized fp32 Qwen3.5-2B against:
  1. sim4 (dequantized Q4 g32 + int8 down_proj + 64K kept vocab, computed in fp32)
  2. bf16 (unquantized Qwen3.5-2B computed in bfloat16)
  3. sim4 vs bf16 (direct cross-check reproducing Wave 12A fidelity_sim4_vs_bf16)

Evaluates identical token prefixes across a stratified subset of a prompt JSONL (every row with
set == "bench", plus --per-domain prompts from each domain of the other rows), including BOTH full
prompt prefixes AND fp32-generated assistant continuations (positions [P-1 : P-1+n]).

    python w12a_confound_check.py --engine-dir ENGINE --prompts prompts/public-prompts.jsonl \
        --out-json receipts/my-run.json --out-npz receipts/my-run.npz

ENGINE is a Qwen3.5-2B g32 export (scripts/export-qwen35-g32.py, then scripts/trim-vocab-g32.py)
holding model.safetensors and vocab_keep.json.
"""
import argparse
import gc
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from w12a_common import load_engine_weights

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--engine-dir", required=True, help="g32 engine export dir (model.safetensors + vocab_keep.json)")
ap.add_argument("--prompts", default=os.path.join(HERE, "prompts", "public-prompts.jsonl"))
ap.add_argument("--model", default="Qwen/Qwen3.5-2B", help="HF id or local dir of the bf16 source checkpoint")
ap.add_argument("--per-domain", type=int, default=3)
ap.add_argument("--gen-prompts", type=int, default=8, help="short prompts that also get fp32 greedy continuations")
ap.add_argument("--gen-new", type=int, default=32)
ap.add_argument("--offline", action="store_true", help="local_files_only=True for the HF loads")
ap.add_argument("--out-json", default=os.path.join(HERE, "receipts", "confound-check.json"))
ap.add_argument("--out-npz", default=os.path.join(HERE, "receipts", "confound-arrays.npz"))
ARGS = ap.parse_args()
ST_PATH = os.path.join(ARGS.engine_dir, "model.safetensors")
KEEP_PATH = os.path.join(ARGS.engine_dir, "vocab_keep.json")
EVAL_PATH = ARGS.prompts
OUT_JSON = ARGS.out_json
OUT_NPZ = ARGS.out_npz
MID = ARGS.model

# Force strict CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
DEV = "cpu"


def render(tok, r):
    kw = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if r.get("tools"):
        kw["tools"] = r["tools"]
    return tok.apply_chat_template(r["messages"], **kw)


def select_stratified(tok, rows, per_domain):
    """Every row with set == "bench", plus `per_domain` prompts from each domain of the other rows
    (evenly spaced from the shortest, so batching stays cheap). The original run used 6 bench rows
    and 8 domains x 3 = 30 prompts."""
    bench = [r for r in rows if r.get("set") == "bench"]
    rest = [r for r in rows if r.get("set") != "bench"]
    by_dom = {}
    for r in rest:
        ids = tok(render(tok, r), add_special_tokens=False)["input_ids"]
        by_dom.setdefault(r["domain"], []).append((len(ids), r, ids))
    selected = []
    for r in bench:
        ids = tok(render(tok, r), add_special_tokens=False)["input_ids"]
        selected.append({"row": r, "prompt_ids": ids})
    for dom in sorted(by_dom.keys()):
        items = sorted(by_dom[dom], key=lambda x: x[0])
        # Long tool prompts: take the shortest ones so nothing is truncated.
        if dom == "tools" or len(items) <= per_domain:
            picks = items[:per_domain]
        else:
            picks = [items[(len(items) * k) // (per_domain + 1)] for k in range(per_domain)]
        for _, r, ids in picks:
            selected.append({"row": r, "prompt_ids": ids})
    return selected


@torch.no_grad()
def run_teacher_force(model, seqs, E_full_f32, keep_t=None, batch_size=4, tag="model"):
    """Run right-padded batched teacher-forcing (use_cache=False) on CPU.
    Returns list of dicts per sequence: {'h': float32 [L, H], 'am_full': int64 [L], 'am_kept': int64 [L] or None}."""
    lm = model.model.language_model
    E_kept = E_full_f32[keep_t] if keep_t is not None else None
    # Sort indices by length to minimize right-padding waste
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    results = [None] * len(seqs)
    t0 = time.time()
    total_toks = 0
    for b in range(0, len(order), batch_size):
        idxs = order[b : b + batch_size]
        max_len = max(len(seqs[i]) for i in idxs)
        x = torch.zeros((len(idxs), max_len), dtype=torch.long, device=DEV)
        msk = torch.zeros((len(idxs), max_len), dtype=torch.long, device=DEV)
        for j, i in enumerate(idxs):
            s = seqs[i]
            x[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=DEV)
            msk[j, : len(s)] = 1
        out = lm(input_ids=x, attention_mask=msk, use_cache=False).last_hidden_state
        for j, i in enumerate(idxs):
            L = len(seqs[i])
            h = out[j, :L].float().contiguous()
            # Compute argmax in chunks to keep peak RAM low
            am_full = torch.empty(L, dtype=torch.long)
            am_kept = torch.empty(L, dtype=torch.long) if E_kept is not None else None
            for s0 in range(0, L, 64):
                hc = h[s0 : s0 + 64]
                am_full[s0 : s0 + 64] = (hc @ E_full_f32.T).argmax(-1)
                if E_kept is not None:
                    am_kept[s0 : s0 + 64] = keep_t[(hc @ E_kept.T).argmax(-1)]
            results[i] = {"h": h, "am_full": am_full, "am_kept": am_kept}
            total_toks += L
        el = time.time() - t0
        print(f"[{tag}] batch {b // batch_size + 1}/{(len(order) + batch_size - 1) // batch_size} "
              f"toks={total_toks} el={el:.1f}s ({total_toks / max(el, 1e-6):.1f} tok/s)", flush=True)
    return results, time.time() - t0


def summarize_pair(ha, hb, ama, amb):
    cos = F.cosine_similarity(ha, hb, dim=-1).numpy()
    rel_l2 = ((ha - hb).norm(dim=-1) / hb.norm(dim=-1).clamp_min(1e-12)).numpy()
    agree = (ama == amb).numpy().astype(np.float32)
    return {
        "positions": int(len(cos)),
        "mean_cosine": round(float(cos.mean()), 6),
        "p10_cosine": round(float(np.percentile(cos, 10)), 6),
        "p50_cosine": round(float(np.percentile(cos, 50)), 6),
        "p90_cosine": round(float(np.percentile(cos, 90)), 6),
        "min_cosine": round(float(cos.min()), 6),
        "mean_rel_l2": round(float(rel_l2.mean()), 6),
        "p50_rel_l2": round(float(np.percentile(rel_l2, 50)), 6),
        "p90_rel_l2": round(float(np.percentile(rel_l2, 90)), 6),
        "argmax_agreement": round(float(agree.mean()), 6),
        "argmax_matches": int(agree.sum()),
    }, cos, rel_l2, agree


def main():
    t_start = time.time()
    print(f"Starting CPU confound check on {DEV} (threads={torch.get_num_threads()})", flush=True)
    tok = AutoTokenizer.from_pretrained(MID, local_files_only=ARGS.offline)
    keep = json.load(open(KEEP_PATH))["keep"]
    # 64,000 rows for the earlier v64k exports, 140,189 for the shipped v140k-broad export.
    assert len(keep) in (64000, 140189), len(keep)
    keep_t = torch.tensor(keep, dtype=torch.long)
    keep_set = set(keep)

    eval_rows = [json.loads(l) for l in open(EVAL_PATH)]
    selected = select_stratified(tok, eval_rows, ARGS.per_domain)
    print(f"Selected {len(selected)} prompts, total prompt tokens = {sum(len(s['prompt_ids']) for s in selected)}", flush=True)

    # Short prompts (short bench rows first, then one per domain) get real fp32 greedy continuations,
    # so both prompt-prefix positions and assistant-response [P-1 : P-1+n] positions are measured.
    gen_indices = []
    short_bench = [i for i, s in enumerate(selected) if s["row"].get("set") == "bench" and len(s["prompt_ids"]) <= 100]
    gen_indices.extend(short_bench[: ARGS.gen_prompts])
    seen_dom = set()
    for i, s in enumerate(selected):
        if len(gen_indices) >= ARGS.gen_prompts:
            break
        if s["row"].get("set") != "bench" and s["row"]["domain"] not in seen_dom and len(s["prompt_ids"]) <= 110:
            gen_indices.append(i)
            seen_dom.add(s["row"]["domain"])
    GEN_NEW = ARGS.gen_new
    print(f"Will generate {GEN_NEW} greedy fp32 tokens for {len(gen_indices)} prompts: "
          f"{[selected[i]['row']['id'] for i in gen_indices]}", flush=True)

    # ---------------- 1. EXACT FP32 ----------------
    t0 = time.time()
    m_fp32 = Qwen3_5ForConditionalGeneration.from_pretrained(MID, dtype=torch.float32, local_files_only=ARGS.offline)
    if hasattr(m_fp32.model, "visual"):
        del m_fp32.model.visual
    m_fp32.eval()
    tied_fp32 = m_fp32.lm_head.weight.data_ptr() == m_fp32.model.language_model.embed_tokens.weight.data_ptr()
    print(f"Loaded fp32 in {time.time() - t0:.1f}s (tied={tied_fp32})", flush=True)

    # Generate greedy fp32 continuations on the 8 short prompts (left-padded batch)
    t_gen = time.time()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    gen_prompts = [selected[i]["prompt_ids"] for i in gen_indices]
    enc = tok.pad({"input_ids": gen_prompts}, return_tensors="pt")
    gcfg = m_fp32.generation_config.eos_token_id
    eos_ids = sorted(set(gcfg if isinstance(gcfg, list) else [gcfg]) | {tok.eos_token_id} - {None})
    with torch.no_grad():
        gen_out = m_fp32.generate(
            **enc,
            max_new_tokens=GEN_NEW,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos_ids,
        )
    P_pad = enc["input_ids"].shape[1]
    gen_tok_total = 0
    for j, idx in enumerate(gen_indices):
        g = gen_out[j, P_pad:].tolist()
        cut = len(g)
        for k, tid in enumerate(g):
            if tid in eos_ids:
                cut = k + 1
                break
        selected[idx]["gen_ids"] = g[:cut]
        gen_tok_total += cut
    gen_sec = time.time() - t_gen
    print(f"Generated {gen_tok_total} fp32 completion tokens across {len(gen_indices)} prompts in {gen_sec:.1f}s", flush=True)

    # Build final sequences: prompt_ids + gen_ids (empty if not in gen_indices)
    seqs = []
    for s in selected:
        g = s.get("gen_ids", [])
        s["P"] = len(s["prompt_ids"])
        s["n_gen"] = len(g)
        seqs.append(s["prompt_ids"] + g)

    E_fp32 = m_fp32.lm_head.weight.data.float().clone()
    res_fp32, sec_fp32 = run_teacher_force(m_fp32, seqs, E_fp32, keep_t=None, batch_size=4, tag="fp32")

    # Check fp32 teacher-forced fixpoint on generated completions
    fp32_gen_fix = 0
    fp32_gen_tot = 0
    for idx in gen_indices:
        P = selected[idx]["P"]
        g = selected[idx]["gen_ids"]
        am = res_fp32[idx]["am_full"][P - 1 : P - 1 + len(g)].tolist()
        fp32_gen_fix += sum(a == b for a, b in zip(am, g))
        fp32_gen_tot += len(g)
    print(f"fp32 gen self-fixpoint (tf vs generate): {fp32_gen_fix}/{fp32_gen_tot} ({fp32_gen_fix/max(fp32_gen_tot,1):.4f})", flush=True)

    del m_fp32, E_fp32
    gc.collect()

    # ---------------- 2. UNQUANTIZED BF16 ----------------
    t0 = time.time()
    m_bf16 = Qwen3_5ForConditionalGeneration.from_pretrained(MID, dtype=torch.bfloat16, local_files_only=ARGS.offline)
    if hasattr(m_bf16.model, "visual"):
        del m_bf16.model.visual
    m_bf16.eval()
    print(f"Loaded bf16 in {time.time() - t0:.1f}s", flush=True)
    E_bf16 = m_bf16.lm_head.weight.data.float().clone()
    res_bf16, sec_bf16 = run_teacher_force(m_bf16, seqs, E_bf16, keep_t=None, batch_size=4, tag="bf16")
    del m_bf16, E_bf16
    gc.collect()

    # ---------------- 3. SIM4 (ENGINE WEIGHTS IN FP32) ----------------
    t0 = time.time()
    m_sim4 = Qwen3_5ForConditionalGeneration.from_pretrained(MID, dtype=torch.float32, local_files_only=ARGS.offline)
    if hasattr(m_sim4.model, "visual"):
        del m_sim4.model.visual
    m_sim4.eval()
    rel_mse = load_engine_weights(m_sim4, ST_PATH, keep, dev=DEV)
    mean_rel_mse = sum(rel_mse.values()) / len(rel_mse)
    max_rel_mse = max(rel_mse.values())
    print(f"Loaded sim4 in {time.time() - t0:.1f}s | weight rel_mse mean={mean_rel_mse:.5f} max={max_rel_mse:.5f} embed={rel_mse['embed']:.5f}", flush=True)
    assert max_rel_mse < 0.1, f"Unexpected engine weight rel_mse: {max_rel_mse}"
    E_sim4 = m_sim4.model.language_model.embed_tokens.weight.data.float().clone()
    res_sim4, sec_sim4 = run_teacher_force(m_sim4, seqs, E_sim4, keep_t=keep_t, batch_size=4, tag="sim4")
    del m_sim4, E_sim4
    gc.collect()

    # ---------------- AGGREGATE METRICS ----------------
    # Partition positions into:
    #   - all_positions: every token position across all selected sequences
    #   - prompt_positions: 0 .. P-1 (excluding last prompt pos if gen exists? Keep 0..P-2 for pure prompt, and P-1..P-1+n_gen-1 for gen)
    #   - gen_positions: exact Wave 12A assistant-response positions [P-1 : P-1+n_gen] for the 8 generated prompts
    def gather_slices(mode):
        h_f, h_b, h_s = [], [], []
        am_f, am_b, am_s_kept, am_s_full = [], [], [], []
        meta_per_pos = []
        for i, s in enumerate(selected):
            P, ng = s["P"], s["n_gen"]
            if mode == "all":
                sl = slice(0, P + ng)
            elif mode == "prompt":
                sl = slice(0, P)
            elif mode == "gen":
                if ng == 0:
                    continue
                sl = slice(P - 1, P - 1 + ng)
            else:
                if s["row"].get("set", "eval") != mode:
                    continue
                sl = slice(0, P + ng)
            h_f.append(res_fp32[i]["h"][sl])
            h_b.append(res_bf16[i]["h"][sl])
            h_s.append(res_sim4[i]["h"][sl])
            am_f.append(res_fp32[i]["am_full"][sl])
            am_b.append(res_bf16[i]["am_full"][sl])
            am_s_kept.append(res_sim4[i]["am_kept"][sl])
            am_s_full.append(res_sim4[i]["am_full"][sl])
        return (
            torch.cat(h_f, 0),
            torch.cat(h_b, 0),
            torch.cat(h_s, 0),
            torch.cat(am_f, 0),
            torch.cat(am_b, 0),
            torch.cat(am_s_kept, 0),
            torch.cat(am_s_full, 0),
        )

    def eval_split(mode):
        hf, hb, hs, amf, amb, amsk, amsf = gather_slices(mode)
        in_kept = float(np.mean([int(x) in keep_set for x in amf.tolist()]))
        s_vs_f, c_sf, l_sf, a_sf = summarize_pair(hs, hf, amsk, amf)
        s_vs_f_unmasked, _, _, _ = summarize_pair(hs, hf, amsf, amf)
        b_vs_f, c_bf, l_bf, a_bf = summarize_pair(hb, hf, amb, amf)
        s_vs_b, c_sb, l_sb, a_sb = summarize_pair(hs, hb, amsk, amb)
        # Also test bf16 stored as fp16 (the storage format of w12a_gen.py features)
        hb_half = hb.half().float()
        b_half_vs_f, _, _, _ = summarize_pair(hb_half, hf, amb, amf)
        s_vs_b_half, _, _, _ = summarize_pair(hs, hb_half, amsk, amb)
        out = {
            "positions": int(hf.shape[0]),
            "fp32_argmax_in_64k_kept_frac": round(in_kept, 6),
            "sim4_vs_fp32": s_vs_f,
            "sim4_vs_fp32_unmasked_argmax_agreement": s_vs_f_unmasked["argmax_agreement"],
            "bf16_vs_fp32": b_vs_f,
            "bf16_fp16stored_vs_fp32_mean_cosine": b_half_vs_f["mean_cosine"],
            "sim4_vs_bf16": s_vs_b,
            "sim4_vs_bf16_fp16stored_mean_cosine": s_vs_b_half["mean_cosine"],
        }
        return out, {
            "cos_sim4_vs_fp32": c_sf.astype(np.float32),
            "rel_l2_sim4_vs_fp32": l_sf.astype(np.float32),
            "agree_sim4_vs_fp32": a_sf.astype(np.uint8),
            "cos_bf16_vs_fp32": c_bf.astype(np.float32),
            "rel_l2_bf16_vs_fp32": l_bf.astype(np.float32),
            "agree_bf16_vs_fp32": a_bf.astype(np.uint8),
            "cos_sim4_vs_bf16": c_sb.astype(np.float32),
            "rel_l2_sim4_vs_bf16": l_sb.astype(np.float32),
            "agree_sim4_vs_bf16": a_sb.astype(np.uint8),
        }

    splits = {}
    arrays_to_save = {}
    sets = sorted({s["row"].get("set", "eval") for s in selected})
    for mode in ["all", "prompt", "gen"] + sets:
        splits[mode], arrs = eval_split(mode)
        if mode in ("all", "gen"):
            for k, v in arrs.items():
                arrays_to_save[f"{mode}_{k}"] = v

    # Per-domain breakdown (all positions)
    per_domain = {}
    dom_indices = {}
    for i, s in enumerate(selected):
        dom_indices.setdefault(s["row"]["domain"], []).append(i)
    for dom, idxs in sorted(dom_indices.items()):
        hf = torch.cat([res_fp32[i]["h"] for i in idxs], 0)
        hb = torch.cat([res_bf16[i]["h"] for i in idxs], 0)
        hs = torch.cat([res_sim4[i]["h"] for i in idxs], 0)
        amf = torch.cat([res_fp32[i]["am_full"] for i in idxs], 0)
        amb = torch.cat([res_bf16[i]["am_full"] for i in idxs], 0)
        amsk = torch.cat([res_sim4[i]["am_kept"] for i in idxs], 0)
        sf, _, _, _ = summarize_pair(hs, hf, amsk, amf)
        bf, _, _, _ = summarize_pair(hb, hf, amb, amf)
        sb, _, _, _ = summarize_pair(hs, hb, amsk, amb)
        per_domain[dom] = {
            "prompts": len(idxs),
            "positions": int(hf.shape[0]),
            "sim4_vs_fp32": {
                "mean_cosine": sf["mean_cosine"],
                "mean_rel_l2": sf["mean_rel_l2"],
                "argmax_agreement": sf["argmax_agreement"],
            },
            "bf16_vs_fp32": {
                "mean_cosine": bf["mean_cosine"],
                "mean_rel_l2": bf["mean_rel_l2"],
                "argmax_agreement": bf["argmax_agreement"],
            },
            "sim4_vs_bf16": {
                "mean_cosine": sb["mean_cosine"],
                "mean_rel_l2": sb["mean_rel_l2"],
                "argmax_agreement": sb["argmax_agreement"],
            },
        }

    np.savez_compressed(OUT_NPZ, **arrays_to_save)

    receipt = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": "cpu",
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
        "model_id": MID,
        "engine_weights": os.path.basename(os.path.normpath(ARGS.engine_dir)),
        "engine_weight_rel_mse": {
            "mean": round(mean_rel_mse, 6),
            "max": round(max_rel_mse, 6),
            "embed": round(rel_mse["embed"], 6),
        },
        "prompts_count": len(selected),
        "prompt_ids": [s["row"]["id"] for s in selected],
        "gen_prompt_ids": [selected[i]["row"]["id"] for i in gen_indices],
        "fp32_gen_self_fixpoint": {
            "matches": fp32_gen_fix,
            "total": fp32_gen_tot,
            "frac": round(fp32_gen_fix / max(fp32_gen_tot, 1), 6),
        },
        "timing_sec": {
            "fp32_gen": round(gen_sec, 1),
            "fp32_tf": round(sec_fp32, 1),
            "bf16_tf": round(sec_bf16, 1),
            "sim4_tf": round(sec_sim4, 1),
            "total": round(time.time() - t_start, 1),
        },
        "splits": splits,
        "per_domain": per_domain,
        "per_position_arrays_npz": os.path.basename(OUT_NPZ),
        "wave12a_reference_sim4_vs_bf16_15407pos": {
            "positions": 15407,
            "mean_cosine": 0.9233,
            "mean_rel_l2": 0.3836,
            "argmax_agreement": 0.8203,
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(receipt, f, indent=2)
    print("\n=== SUMMARY ===", flush=True)
    for k in ["all", "prompt", "gen"] + sets:
        sp = splits[k]
        print(
            f"{k:10s} (pos={sp['positions']:4d}): "
            f"sim4_vs_fp32 cos={sp['sim4_vs_fp32']['mean_cosine']:.4f} l2={sp['sim4_vs_fp32']['mean_rel_l2']:.4f} am={sp['sim4_vs_fp32']['argmax_agreement']:.4f} | "
            f"bf16_vs_fp32 cos={sp['bf16_vs_fp32']['mean_cosine']:.4f} l2={sp['bf16_vs_fp32']['mean_rel_l2']:.4f} am={sp['bf16_vs_fp32']['argmax_agreement']:.4f} | "
            f"sim4_vs_bf16 cos={sp['sim4_vs_bf16']['mean_cosine']:.4f} l2={sp['sim4_vs_bf16']['mean_rel_l2']:.4f} am={sp['sim4_vs_bf16']['argmax_agreement']:.4f}",
            flush=True,
        )
    print(f"Wrote {OUT_JSON} and {OUT_NPZ} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
