# Prompt files

`public-prompts.jsonl` holds 32 short prompts written for this repo (8 domains x 4): `code_edit`, `code_gen`, `json`, `markdown`, `math`, `prose`, `qa`, `tools`. They contain no user data.

Each row:

```json
{"id": "math-00", "domain": "math", "set": "public_eval", "split": "eval", "max_new": 128,
 "messages": [{"role": "user", "content": "..."}], "tools": [...]}
```

- `set` groups rows in the reports. The confound check keeps every row whose `set` is `bench` and samples `--per-domain` rows from every other domain.
- `split: "train"` rows are the ones `w12a_gen.py --train-prompts` uses for training.
- `tools` is optional and is passed to the chat template.

The published Wave 12A and 13B numbers were measured on a larger prompt set (8 domains of synthetic and public prompts plus 6 benchmark prompts). That set is not redistributed here. Running the scripts on this file reproduces the method; expect numbers close to, but not identical with, the receipts.
