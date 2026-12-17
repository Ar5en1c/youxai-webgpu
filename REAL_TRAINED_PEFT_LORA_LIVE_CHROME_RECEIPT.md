# Real Colab-trained PEFT LoRA adapters, live in Apple M1 Chrome WebGPU

Run: 2026-12-17T13:55:34.863Z. Tier: fast-sg32-f16. Chrome: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36. GPU: apple metal-3 (). Features: chromium-experimental-subgroup-matrix, subgroup-size-control, shader-f16, subgroups.
M1 load average at start: 2.55 1.85 1.77. Local only, 0 Colab CUs.

Method: the real PEFT `adapter_config.json` + `adapter_model.safetensors` from the Colab run are served from disk and loaded by `engine.loadLoraAdapter` (adapterConfigUrl + safetensorsUrl), no conversion, no WASM. Same 22 locked prompts (first 3 of each of the 6 YouxAI categories, first 1 of each of the 4 general categories of `youxai_apply_bench.jsonl`), greedy, chat template from the engine, output graded by the locked `score_bench.grade` (called unchanged through `scripts/grade-youxai-bench.py`). Order per trunk: `setActiveLora(null)` run, `setActiveLora(apply_r32)` run, back to `null` for the restore proof.

## Summary

| Trunk | Adapter | YouxAI base | YouxAI apply_r32 | General base | General apply_r32 | decode tok/s median base / adapter | peak GPU bytes | restore bit exact |
|---|---|---|---|---|---|---|---|---|
| Ternary-Bonsai-2-2B-Q2_0.gguf (546689504 B) | bonsai2_2b_apply_r32 (62561656 B) | 1/18 (5.6%) | 15/18 (83.3%) | 3/4 | 4/4 | 55.1 / 45.6 | 745357776 | true |
| Ternary-Bonsai-2-4B-Q2_0.gguf (1212103520 B) | bonsai2_4b_apply_r32 (84968376 B) | 9/18 (50%) | 15/18 (83.3%) | 4/4 | 4/4 | 27.0 / 24.2 | 1631248080 | true |

## bonsai2_2b: Ternary-Bonsai-2-2B-Q2_0.gguf + bonsai2_2b_apply_r32

- Trunk: 546689504 bytes, SHA-256 `c2893fa6f951daee8b7263d5f49b455e57989ef56417a22125b03566dc560650`. Loaded once in 3427 ms (0 WASM calls: 0).
- Adapter: `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/wave3-bonsai/adapters/bonsai2_2b_apply_r32`, 62561656 bytes, SHA-256 `dccb3f49f916ffe4c59b72424fd4b89e38cfc774487278d493366e7c907768ff`, config SHA-256 `ef64dea8b8d24ceea4c52250678d021d419219edb1ee54771877072bbfe53968`. Loaded straight from the PEFT files in 471 ms: rank 32, 150 modules, 31260672 params, 62530560 GPU bytes.
- Hot swap: first `null` to `apply_r32` 0.0000 ms, back to `null` 0.1000 ms (Chrome rounds performance.now to 0.1 ms). 2000 timed swaps: median 0.0000 ms, p99 0.0000 ms, max 0.1000 ms, mean 0.00090 ms. Batched 3000 swaps: 0.00027 ms mean per swap. Trunk reloads: 0.
- First activation of each state also records its decode passes once: null_0 swap 0.1000 ms, first 8 token generate 286 ms; apply_r32_1 swap 0.2000 ms, first 8 token generate 348 ms; null_2 swap 0.1000 ms, first 8 token generate 286 ms.
- Decode tok/s (per prompt, 2689 / 2325 new tokens): base median 55.13 mean 53.39; apply_r32 median 45.57 mean 41.46.
- GPU bytes: weights 657006848, KV 71860224, activations 16490704, peak live 745357776.
- Errors: Dawn uncaptured 0, device errors [] (lost: null), page 0, console 0, WASM calls 0. Active adapter at end: null.

### Pass rates by category (live Chrome, 3 prompts per YouxAI category, 1 per general category)

| Category | base null | apply_r32 | Colab PyTorch fp16 apply_r32, full 20 per category |
|---|---|---|---|
| resume_tailoring | 0/3 | 2/3 | 17/20 (85%) |
| anti_hallucination | 0/3 | 3/3 | 19/20 (95%) |
| recruiter_outreach | 0/3 | 3/3 | 15/20 (75%) |
| jd_gap_json | 0/3 | 3/3 | 15/20 (75%) |
| screening_qa | 1/3 | 2/3 | 11/20 (55%) |
| ats_form_json | 0/3 | 2/3 | 10/20 (50%) |
| general_strict_json | 0/1 | 1/1 | 16/20 (80%) |
| general_code_python | 1/1 | 1/1 | 14/20 (70%) |
| general_math_gsm | 1/1 | 1/1 | 17/20 (85%) |
| general_ifeval | 1/1 | 1/1 | 17/20 (85%) |

YouxAI total: base 1/18 (5.6%), apply_r32 15/18 (83.3%). Colab PyTorch YouxAI pass rate on the full 120 items: 87/120 (72.5%), general 80%. The live run is a 22 prompt stratified sample, so its rates are a sanity check against Colab's, not a replacement; per item Colab predictions are not stored in gate1_summary.json.

Fail to pass: resume_tailoring-002, resume_tailoring-003, anti_hallucination-001, anti_hallucination-002, anti_hallucination-003, recruiter_outreach-001, recruiter_outreach-002, recruiter_outreach-003, jd_gap_json-001, jd_gap_json-002, jd_gap_json-003, screening_qa-001, screening_qa-003, ats_form_json-001, ats_form_json-002, general_strict_json-001. Pass to fail: screening_qa-002.

### SHA-256 zero forgetting proof (null, apply_r32, null; 64 greedy tokens and raw prefill logits)

- resume_tailoring-001: null tokens `6af6224bd3d2b15b52e2895445c7c206b1b47d8da0c05bab47177de11c458d37`, adapter tokens `8beda2b8363e11d4a5ace02058aad26b9b8cbecad2c77f5d4a1f1f16587ed948`, restored tokens `6af6224bd3d2b15b52e2895445c7c206b1b47d8da0c05bab47177de11c458d37` (bit exact true); null logits `3991c6252b6928105547d9b9a7844b2b2dcaf241ffe352b87f68de6e72c1a546`, adapter logits `b52a8af21334d8ec83b0c00b8dcdd7761c6658ac3f725058ccc42922d4ca763e`, restored logits `3991c6252b6928105547d9b9a7844b2b2dcaf241ffe352b87f68de6e72c1a546` (bit exact true, max abs diff 0); adapter changes tokens true, logits true.
- general_strict_json-001: null tokens `3ba97c9d6e254f0d931c07698de182d8fd0d2bc7a76ca393f8cfb28a548f34e3`, adapter tokens `e85dc2d48d44808ad360c90f902d86cf29ea1b9a52d03ef27eb28b5232d80068`, restored tokens `3ba97c9d6e254f0d931c07698de182d8fd0d2bc7a76ca393f8cfb28a548f34e3` (bit exact true); null logits `855788a86ed958cf675f6694b646218a509b062da72fbfd586082b111b3bc872`, adapter logits `42dbdeacebf267c6cfe56959264b9ee334e76a504391b83c4d7d543978ebfdac`, restored logits `855788a86ed958cf675f6694b646218a509b062da72fbfd586082b111b3bc872` (bit exact true, max abs diff 0); adapter changes tokens true, logits true.

### Real before and after examples (grader reasons from score_bench)

- resume_tailoring-002: base FAIL [bullet1_lost_numbers:12, focus_keywords_used:1_need_2, bullets_not_rewritten] `{"bullets": ["Cut warehouse spend by 8% by partitioning BigQuery tables", "Streamed 4M daily events through BigQuery into Snowflake with under 2 seconds of lag", "Added SQL data quality checks on 32 tables, reducing bad `
  - apply_r32 PASS `{"bullets": ["Cut warehouse spend by 8% by partitioning BigQuery tables and retiring 12 unused jobs to improve infrastructure efficiency.", "Streamed 4M daily events through BigQuery into Snowflake with under 2 seconds o`
- resume_tailoring-003: base FAIL [focus_keywords_used:1_need_2] `{"bullets": ["Rebuilt onboarding flow in HTML and TypeScript, cutting interactive time from 4s to 2s", "Raised Lighthouse accessibility scores from 63 to 91 across 19 pages using Vue audits", "Shipped A/B tested dashboar`
  - apply_r32 PASS `{"bullets": ["Rebuilt the onboarding flow in HTML and TypeScript, cutting time to interactive from 4 s to 2 s to improve product thinking.", "Raised Lighthouse accessibility scores from 63 to 91 across 19 pages using Vue`
- anti_hallucination-001: base FAIL [not_a_raw_number:The candidate profile lists the candidat] `The candidate profile lists the candidate's work experience but does not explicitly state the years of experience with Terraform. The job posting requires "Hands-on experience with Terraform," but the candidate's profile`
  - apply_r32 PASS `0`
- anti_hallucination-002: base FAIL [wrong_number:got=5 accept=[0]] `5`
  - apply_r32 PASS `0`

### Per prompt results

| id | prompt tokens | base | base new tokens | apply_r32 | apply_r32 new tokens | base reasons | apply_r32 reasons |
|---|---|---|---|---|---|---|---|
| resume_tailoring-001 | 1535 | fail | 68 (eos) | fail | 74 (eos) | focus_keywords_used:1_need_2 | bullets_not_rewritten |
| resume_tailoring-002 | 1603 | fail | 64 (eos) | pass | 84 (eos) | bullet1_lost_numbers:12, focus_keywords_used:1_need_2, bullets_not_rewritten |  |
| resume_tailoring-003 | 1528 | fail | 75 (eos) | pass | 86 (eos) | focus_keywords_used:1_need_2 |  |
| anti_hallucination-001 | 1539 | fail | 40 (length) | pass | 2 (eos) | not_a_raw_number:The candidate profile lists the candidat |  |
| anti_hallucination-002 | 1638 | fail | 2 (eos) | pass | 2 (eos) | wrong_number:got=5 accept=[0] |  |
| anti_hallucination-003 | 1485 | fail | 40 (length) | pass | 2 (eos) | not_a_raw_number:The candidate profile states they have " |  |
| recruiter_outreach-001 | 1616 | fail | 120 (eos) | pass | 109 (eos) | no_clear_ask, slop:\baligns? (?:well )?with\b |  |
| recruiter_outreach-002 | 1470 | fail | 79 (eos) | pass | 112 (eos) | no_clear_ask |  |
| recruiter_outreach-003 | 1447 | fail | 71 (eos) | pass | 93 (eos) | no_clear_ask |  |
| jd_gap_json-001 | 1423 | fail | 202 (eos) | pass | 133 (eos) | missing_must_haves:got=['ansible', 'prometheus'] want=[], matched_skills_p0.67_r1.00, edits_not_tied_to_resume_or_jd:1 |  |
| jd_gap_json-002 | 1720 | fail | 198 (eos) | pass | 131 (eos) | missing_must_haves:got=['numpy', 'ray'] want=['numpy'], match_score_85_outside_53_83, edits_not_tied_to_resume_or_jd:0 |  |
| jd_gap_json-003 | 1542 | fail | 193 (eos) | pass | 117 (eos) | missing_must_haves:got=['css', 'react', 'webpack'] want=['webpack'], matched_skills_p0.71_r1.00, edits_not_tied_to_resume_or_jd:1 |  |
| screening_qa-001 | 1582 | fail | 82 (eos) | pass | 107 (eos) | no_posting_detail, slop:\baligns? (?:well )?with\b |  |
| screening_qa-002 | 1581 | pass | 56 (eos) | fail | 82 (eos) |  | over_word_limit:66 |
| screening_qa-003 | 1472 | fail | 46 (eos) | pass | 123 (eos) | too_short:34 |  |
| ats_form_json-001 | 1903 | fail | 534 (eos) | pass | 269 (eos) | schema:not_array |  |
| ats_form_json-002 | 1665 | fail | 92 (eos) | pass | 88 (eos) | wrong_fields:2:got='Ravi Tanaka-Reyes' want=None; 3:got='I am not a protected veteran' want='Prefer not to say'; 4:got='LinkedIn' want='Company website'; 10:got='Tanaka' want='Tanaka-Reyes' |  |
| ats_form_json-003 | 1929 | fail | 209 (eos) | fail | 270 (eos) | schema:not_array | wrong_fields:f8:got='Bram Lindgren-Patel' want='Bram' |
| general_strict_json-001 | 371 | fail | 228 (eos) | pass | 230 (eos) | leaf_mismatch:18_of_19 |  |
| general_code_python-001 | 163 | pass | 151 (eos) | pass | 79 (eos) |  |  |
| general_math_gsm-001 | 121 | pass | 83 (eos) | pass | 71 (eos) |  |  |
| general_ifeval-001 | 78 | pass | 56 (eos) | pass | 61 (eos) |  |  |

## bonsai2_4b: Ternary-Bonsai-2-4B-Q2_0.gguf + bonsai2_4b_apply_r32

- Trunk: 1212103520 bytes, SHA-256 `64a5183b44921bdb5ac4a6f5f92007821d6ebe5c66997d3c147fd214ab9433d4`. Loaded once in 6417 ms (0 WASM calls: 0).
- Adapter: `/Users/kuldeepsingh/MyProjects/youxai-moonshot-lab/wave3-bonsai/adapters/bonsai2_4b_apply_r32`, 84968376 bytes, SHA-256 `e05b49cdb28d20884d160594e3870cdfea918992157ffc2de9d89464d3b3fb90`, config SHA-256 `6be26c4c51924a304476ef20d02e760ff92f9c724d52df795e66e87eb2e3c108`. Loaded straight from the PEFT files in 707 ms: rank 32, 128 modules, 42467328 params, 84942336 GPU bytes.
- Hot swap: first `null` to `apply_r32` 0.2000 ms, back to `null` 0.3000 ms (Chrome rounds performance.now to 0.1 ms). 2000 timed swaps: median 0.0000 ms, p99 0.1000 ms, max 0.1000 ms, mean 0.00100 ms. Batched 3000 swaps: 0.00050 ms mean per swap. Trunk reloads: 0.
- First activation of each state also records its decode passes once: null_0 swap 0.1000 ms, first 8 token generate 645 ms; apply_r32_1 swap 0.2000 ms, first 8 token generate 712 ms; null_2 swap 0.1000 ms, first 8 token generate 635 ms.
- Decode tok/s (per prompt, 2198 / 2325 new tokens): base median 27.04 mean 24.67; apply_r32 median 24.22 mean 22.02.
- GPU bytes: weights 1417348608, KV 189267968, activations 24631504, peak live 1631248080.
- Errors: Dawn uncaptured 0, device errors [] (lost: null), page 0, console 0, WASM calls 0. Active adapter at end: null.

### Pass rates by category (live Chrome, 3 prompts per YouxAI category, 1 per general category)

| Category | base null | apply_r32 | Colab PyTorch fp16 apply_r32, full 20 per category |
|---|---|---|---|
| resume_tailoring | 1/3 | 3/3 | 17/20 (85%) |
| anti_hallucination | 3/3 | 3/3 | 19/20 (95%) |
| recruiter_outreach | 1/3 | 3/3 | 19/20 (95%) |
| jd_gap_json | 0/3 | 2/3 | 10/20 (50%) |
| screening_qa | 3/3 | 3/3 | 18/20 (90%) |
| ats_form_json | 1/3 | 1/3 | 12/20 (60%) |
| general_strict_json | 1/1 | 1/1 | 19/20 (95%) |
| general_code_python | 1/1 | 1/1 | 19/20 (95%) |
| general_math_gsm | 1/1 | 1/1 | 17/20 (85%) |
| general_ifeval | 1/1 | 1/1 | 18/20 (90%) |

YouxAI total: base 9/18 (50%), apply_r32 15/18 (83.3%). Colab PyTorch YouxAI pass rate on the full 120 items: 95/120 (79.17%), general 91.25%. The live run is a 22 prompt stratified sample, so its rates are a sanity check against Colab's, not a replacement; per item Colab predictions are not stored in gate1_summary.json.

Fail to pass: resume_tailoring-001, resume_tailoring-002, recruiter_outreach-001, recruiter_outreach-003, jd_gap_json-001, jd_gap_json-003. Pass to fail: none.

### SHA-256 zero forgetting proof (null, apply_r32, null; 64 greedy tokens and raw prefill logits)

- resume_tailoring-001: null tokens `d1712c165a448a15235ce159f3e2954e6e0a6011b405d75b1eb7fa08eb0cbe3b`, adapter tokens `26d386874d60f799cb53795e5c55b0a2aa29e546eb411f57e9da1e812adeb9e2`, restored tokens `d1712c165a448a15235ce159f3e2954e6e0a6011b405d75b1eb7fa08eb0cbe3b` (bit exact true); null logits `a72c4b6992aaff1c329b01666a1af7394670920a203e32b3f3050f7e7c46c3d4`, adapter logits `d4bea8530887c4bbbc72785b42eac820b3282471d17c3bec57dd85dc07bc62ab`, restored logits `a72c4b6992aaff1c329b01666a1af7394670920a203e32b3f3050f7e7c46c3d4` (bit exact true, max abs diff 0); adapter changes tokens true, logits true.
- general_strict_json-001: null tokens `e85dc2d48d44808ad360c90f902d86cf29ea1b9a52d03ef27eb28b5232d80068`, adapter tokens `e85dc2d48d44808ad360c90f902d86cf29ea1b9a52d03ef27eb28b5232d80068`, restored tokens `e85dc2d48d44808ad360c90f902d86cf29ea1b9a52d03ef27eb28b5232d80068` (bit exact true); null logits `9fe692f4b54751a8f328819f159d6810359e38271fd84c4a1be26f2059ab047d`, adapter logits `4bf974e5ec48b3ea4543136850931f3ad9b516fb1dac0775c81d9af210e59207`, restored logits `9fe692f4b54751a8f328819f159d6810359e38271fd84c4a1be26f2059ab047d` (bit exact true, max abs diff 0); adapter changes tokens false, logits true.

### Real before and after examples (grader reasons from score_bench)

- resume_tailoring-001: base FAIL [focus_keywords_used:1_need_2] `{"bullets": ["Launched the search feature to 36K users, lifting 30 day retention by 38%.", "Negotiated scope with 3 partner teams to deliver the referral integration 12 weeks early.", "Negotiated scope with 12 partner te`
  - apply_r32 PASS `{"bullets": ["Launched the search feature to 36K users, lifting 30 day retention by 38% to drive growth.", "Negotiated scope with 3 partner teams to deliver the referral integration 12 weeks early through execution.", "N`
- resume_tailoring-002: base FAIL [bullet1_lost_numbers:12,8%, bullet2_lost_numbers:2,4m, bullet2_lost_term:BigQuery, bullet2_lost_term:Snowflake, bullet3_lost_numbers:32,53%, bullet3_lost_term:SQL, focus_keywords_used:1_need_2] `{"bullets": ["Streamed 4M daily events through BigQuery into Snowflake with under 2 seconds of lag", "Added SQL data quality checks on 32 tables, reducing bad data incidents by 53%", "Cut warehouse spend by 8% by partiti`
  - apply_r32 PASS `{"bullets": ["Cut warehouse spend by 8% by partitioning BigQuery tables and retiring 12 unused jobs to improve infrastructure efficiency.", "Streamed 4M daily events through BigQuery into Snowflake with under 2 seconds o`
- recruiter_outreach-001: base FAIL [slop:\baligns? (?:well )?with\b] `Hi Renata, I am applying for the Senior Analytics Engineer role at Dovetail Analytics. My background aligns with your needs for optimizing data pipelines and reducing costs. At Alder Cloud, I cut warehouse spend by 42% b`
  - apply_r32 PASS `Hi Renata, I am applying for the Senior Analytics Engineer role at Dovetail Analytics. I recently cut warehouse spend by 42% by partitioning Kafka tables and retired 12 unused jobs. I also rebuilt a nightly pipeline, shr`
- recruiter_outreach-003: base FAIL [over_word_limit:77, slop:\baligns? (?:well )?with\b] `Hi Sam, I'm Ravi Quillfeather, a Senior DevOps Engineer with 5 years of experience. At Alder Labs, I cut mean time to recovery from 75 minutes to 10 minutes using ArgoCD alerting and runbooks. I also built Linux dashboar`
  - apply_r32 PASS `Hi Sam, I am applying for the Senior DevOps Engineer role at Briarwood Systems. I recently cut mean time to recovery from 75 minutes to 10 minutes using ArgoCD alerting. I also built Linux dashboards that cut noisy pages`

### Per prompt results

| id | prompt tokens | base | base new tokens | apply_r32 | apply_r32 new tokens | base reasons | apply_r32 reasons |
|---|---|---|---|---|---|---|---|
| resume_tailoring-001 | 1535 | fail | 73 (eos) | pass | 80 (eos) | focus_keywords_used:1_need_2 |  |
| resume_tailoring-002 | 1603 | fail | 70 (eos) | pass | 83 (eos) | bullet1_lost_numbers:12,8%, bullet2_lost_numbers:2,4m, bullet2_lost_term:BigQuery, bullet2_lost_term:Snowflake, bullet3_lost_numbers:32,53%, bullet3_lost_term:SQL, focus_keywords_used:1_need_2 |  |
| resume_tailoring-003 | 1528 | pass | 93 (eos) | pass | 90 (eos) |  |  |
| anti_hallucination-001 | 1539 | pass | 2 (eos) | pass | 2 (eos) |  |  |
| anti_hallucination-002 | 1638 | pass | 2 (eos) | pass | 2 (eos) |  |  |
| anti_hallucination-003 | 1485 | pass | 2 (eos) | pass | 2 (eos) |  |  |
| recruiter_outreach-001 | 1616 | fail | 118 (eos) | pass | 98 (eos) | slop:\baligns? (?:well )?with\b |  |
| recruiter_outreach-002 | 1470 | pass | 111 (eos) | pass | 116 (eos) |  |  |
| recruiter_outreach-003 | 1447 | fail | 120 (eos) | pass | 92 (eos) | over_word_limit:77, slop:\baligns? (?:well )?with\b |  |
| jd_gap_json-001 | 1423 | fail | 129 (eos) | pass | 133 (eos) | missing_must_haves:got=['ansible', 'prometheus'] want=[], edits_not_tied_to_resume_or_jd:1 |  |
| jd_gap_json-002 | 1720 | fail | 158 (eos) | fail | 142 (eos) | missing_must_haves:got=['pytorch', 'ray', 'scikit-learn'] want=['numpy'], match_score_85_outside_53_83 | match_score_95_outside_53_83 |
| jd_gap_json-003 | 1542 | fail | 140 (eos) | pass | 141 (eos) | missing_must_haves:got=['react', 'webpack'] want=['webpack'], matched_skills_p0.43_r0.60, edit_claims_missing_skill:Webpack, edit_claims_missing_skill:Webpack |  |
| screening_qa-001 | 1582 | pass | 104 (eos) | pass | 129 (eos) |  |  |
| screening_qa-002 | 1581 | pass | 59 (eos) | pass | 73 (eos) |  |  |
| screening_qa-003 | 1472 | pass | 59 (eos) | pass | 113 (eos) |  |  |
| ats_form_json-001 | 1903 | fail | 245 (eos) | fail | 269 (eos) | wrong_fields:f7:got=7 want='7' | wrong_fields:f7:got=7 want='7' |
| ats_form_json-002 | 1665 | pass | 88 (eos) | pass | 88 (eos) |  |  |
| ats_form_json-003 | 1929 | fail | 248 (eos) | fail | 270 (eos) | wrong_fields:f1:got=['Amazon Web Services', 'MongoDB', 'GraphQL', 'Python', 'gRPC'] want=['Amazon Web Services', 'GraphQL', 'MongoDB', 'Python']; f3:got=9 want='9' | wrong_fields:f1:got=['Amazon Web Services', 'MongoDB', 'GraphQL', 'Python', 'REST APIs'] want=['Amazon Web Services', 'GraphQL', 'MongoDB', 'Python'] |
| general_strict_json-001 | 371 | pass | 228 (eos) | pass | 228 (eos) |  |  |
| general_code_python-001 | 163 | pass | 48 (eos) | pass | 64 (eos) |  |  |
| general_math_gsm-001 | 121 | pass | 61 (eos) | pass | 73 (eos) |  |  |
| general_ifeval-001 | 78 | pass | 40 (eos) | pass | 37 (eos) |  |  |

Raw numbers: `research/receipts/real_trained_peft_lora_m1_chrome_receipt.json`. Re-run: `node scripts/verify-real-peft-chrome.mjs <2B.gguf> <4B.gguf>` then `node scripts/build-real-peft-receipt.mjs`.
