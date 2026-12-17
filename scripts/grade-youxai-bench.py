#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Grade raw model outputs with the locked YouxAI-Apply scorer (score_bench.grade, unchanged).
stdin: JSON {"bench": path_to_jsonl, "scorer_dir": dir_with_score_bench_py, "outputs": [{"id": ..., "text": ...}]}
stdout: JSON list of {id, category, passed, score, reasons}."""
import json
import sys

req = json.load(sys.stdin)
sys.path.insert(0, req["scorer_dir"])
import score_bench  # noqa: E402

items = {it["id"]: it for it in score_bench.load_items(req["bench"])}
out = []
for o in req["outputs"]:
    it = items[o["id"]]
    r = score_bench.grade(it, o["text"])
    out.append({"id": o["id"], "category": it["category"], "group": it["group"], "passed": bool(r.get("passed")), "score": r.get("score"), "reasons": r.get("reasons", [])})
json.dump(out, sys.stdout)
