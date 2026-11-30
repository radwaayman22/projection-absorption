#!/usr/bin/env python
"""Run the experiment pipeline in stages (works on Linux, macOS and Windows).

Stages
------
smoke     every script on tiny random models, no download (a few minutes on CPU)
analytic  accounting tables; no weights needed
exact     exactness and bias ablation on all checkpoints (downloads weights)
fit       compact fit diagnostics for BERT-large
lm        WikiText-103 perplexity for the decoders, plus long context for RoPE models
glue      fine-tune BERT-large and RoBERTa-large on GLUE (3 seeds), LoRA and distillation baselines,
          and evaluate every variant (GPU strongly recommended)
latency   attention-block latency grid
tables    collect results/*.jsonl into results/tables/*.md

Examples
--------
python scripts/run_all.py smoke
python scripts/run_all.py analytic exact fit lm latency tables
python scripts/run_all.py glue --glue-models bert-large-uncased --tasks rte mrpc stsb cola
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

VARIANTS = ["dense", "exact", "compact", "prune30", "int8", "nf4", "compact+int8", "compact+nf4",
            "compact+prune30+int8"]


def run(script, *args, env=None):
    cmd = [PY, str(HERE / script), *map(str, args)]
    print("\n$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(f"{script} failed with exit code {r.returncode}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+",
                    choices=["smoke", "analytic", "exact", "fit", "lm", "glue", "latency", "tables"])
    ap.add_argument("--glue-models", nargs="+", default=["bert-large-uncased", "roberta-large"])
    ap.add_argument("--tasks", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", default=["1", "2", "3"])
    ap.add_argument("--lm-models", nargs="+", default=["gpt2", "gpt2-large", "gpt2-xl", "bloom-560m"])
    ap.add_argument("--rope-models", nargs="+", default=["pythia-160m", "qwen2.5-0.5b", "llama-3.2-1b", "smollm-135m"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fp16", action="store_true", help="mixed precision for GLUE training")
    ap.add_argument("--models-dir", default="models/glue")
    a = ap.parse_args()

    for stage in a.stages:
        if stage == "smoke":
            env = {**os.environ, "PROJABS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}
            with tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp)
                run("run_accounting.py", "--out-dir", t / "accounting", env=env)
                run("run_exactness.py", "--offline", "--out", t / "exactness.jsonl", env=env)
                run("run_compact_fit.py", "--offline", "--ranks", "0", "8", "--out", t / "compact_fit.jsonl", env=env)
                run("finetune_glue.py", "--offline", "--tasks", "rte", "stsb", "--seeds", "1", "--epochs", "1",
                    "--out-dir", t / "m", "--results", t / "train.jsonl", env=env)
                run("finetune_glue.py", "--offline", "--method", "lora", "--tasks", "rte", "--seeds", "1",
                    "--epochs", "1", "--out-dir", t / "m", "--results", t / "train.jsonl", env=env)
                run("distill_glue.py", "--offline", "--teacher-root", t / "m" / "bert-base-uncased" / "full",
                    "--layers", "1", "--tasks", "rte", "--seeds", "1", "--epochs", "1",
                    "--results", t / "train.jsonl", env=env)
                run("eval_glue.py", "--offline", "--root", t / "m" / "bert-base-uncased", "--methods", "full",
                    "lora8", "distill1", "--tasks", "rte", "stsb", "--variants", *VARIANTS, "--out", t / "glue.jsonl",
                    env=env)
                run("eval_lm.py", "--offline", "--model", "gpt2", "--variants", "dense", "exact", "compact",
                    "compact+nf4", "--windows", "64", "--max-tokens", "400", "--out", t / "lm.jsonl", env=env)
                run("eval_lm.py", "--offline", "--model", "pythia-160m", "--variants", "dense", "exact", "compact",
                    "--rope-policy", "hybrid", "--windows", "64", "--max-tokens", "400", "--out", t / "lm.jsonl",
                    env=env)
                run("run_variants.py", "--offline", "--out", t / "variants.jsonl", env=env)
                run("bench_latency.py", "--model", "gpt2", "--batches", "1", "--seq", "64", "--runs", "3",
                    "--warmup", "1", "--out", t / "latency.jsonl", env=env)
                run("make_tables.py", "--results", t, "--include-offline", env=env)
                made = sorted(p.name for p in (t / "tables").glob("*.md"))
                expected = ["accounting.md", "compact_fit.md", "exactness.md", "glue.md", "latency.md", "lm.md",
                            "variants.md"]
                if made != expected:
                    raise SystemExit(f"make_tables produced {made}, expected {expected}")
            print("\nsmoke test passed: every script ran end to end on tiny random models.")
        elif stage == "analytic":
            run("run_accounting.py")
        elif stage == "exact":
            run("run_exactness.py", "--models", "all", "--device", a.device)
        elif stage == "fit":
            run("run_compact_fit.py", "--model", "bert-large-uncased", "--save-spectrum", "--device", a.device)
        elif stage == "lm":
            for m in a.lm_models:
                run("eval_lm.py", "--model", m, "--variants", "dense", "exact", "compact", "compact+int8",
                    "compact+nf4", "nf4", "--device", a.device)
            for m in a.rope_models:
                run("eval_lm.py", "--model", m, "--variants", "dense", "exact", "compact", "--rope-policy", "hybrid",
                    "--windows", "2048", "4096", "8192", "--max-tokens", "300000", "--device", a.device)
        elif stage == "glue":
            fp = ["--fp16"] if a.fp16 else []
            for m in a.glue_models:
                run("finetune_glue.py", "--model", m, "--tasks", *a.tasks, "--seeds", *a.seeds,
                    "--out-dir", a.models_dir, *fp)
                run("finetune_glue.py", "--model", m, "--method", "lora", "--tasks", *a.tasks, "--seeds", *a.seeds,
                    "--out-dir", a.models_dir, *fp)
                root = Path(a.models_dir) / m
                run("distill_glue.py", "--teacher-root", root / "full", "--layers", "6", "--tasks", *a.tasks,
                    "--seeds", *a.seeds, *fp)
                run("eval_glue.py", "--root", root, "--methods", "full", "--tasks", *a.tasks, "--variants",
                    *VARIANTS, "--device", a.device)
                run("eval_glue.py", "--root", root, "--methods", "full", "--tasks", *a.tasks, "--variants",
                    "compact", "--ranks", "0", "2", "4", "16", "32", "64", "--device", a.device)
                run("eval_glue.py", "--root", root, "--methods", "lora8", "distill6", "--tasks", *a.tasks,
                    "--variants", "dense", "--device", a.device)
        elif stage == "latency":
            from projabs.utils import pick_device

            dev = pick_device(a.device)
            for m in ("bert-large-uncased", "gpt2-xl", "t5-large"):
                run("bench_latency.py", "--model", m, "--device", dev,
                    "--dtype", "float16" if dev == "cuda" else "float32")
        elif stage == "tables":
            run("make_tables.py")


if __name__ == "__main__":
    main()
