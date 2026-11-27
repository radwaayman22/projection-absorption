# Results

The scripts write here:

| File | Written by |
|---|---|
| `accounting/*.csv` | `scripts/run_accounting.py` |
| `exactness.jsonl` | `scripts/run_exactness.py` |
| `compact_fit.jsonl` | `scripts/run_compact_fit.py` |
| `train.jsonl` | `scripts/finetune_glue.py`, `scripts/distill_glue.py` |
| `glue.jsonl` | `scripts/eval_glue.py` |
| `lm.jsonl` | `scripts/eval_lm.py` |
| `latency.jsonl` | `scripts/bench_latency.py` |
| `variants.jsonl` | `scripts/run_variants.py` |
| `tables/*.md` | `scripts/make_tables.py` |

`.jsonl` files are append-only: one JSON object per measurement, including the software and
hardware environment. Delete a file to start it fresh. Rows with `"offline": true` come from smoke
runs on tiny random models and are not results.
