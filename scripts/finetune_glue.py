#!/usr/bin/env python
"""Fine-tune an encoder on GLUE tasks (full fine-tuning or LoRA), several seeds.

The compact form is applied to *task* models, so the dense fine-tuned
checkpoints produced here are the starting point of every GLUE row
(Tables 12, 15-18). LoRA (``--method lora``) is the LoRA baseline: rank 8 on
the query and value projections, merged into the weights after training.

Output: ``<out-dir>/<model>/<method>/<task>/seed<k>/`` (model, tokenizer,
``train_info.json``), and one row per run in ``results/train.jsonl``.

Examples
--------
python scripts/finetune_glue.py --model bert-large-uncased --tasks all --seeds 1 2 3
python scripts/finetune_glue.py --model roberta-large --method lora --lora-r 8 --tasks rte mrpc --seeds 1 2 3
python scripts/finetune_glue.py --offline --tasks rte --seeds 1     # smoke test, tiny random model
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

from projabs import glue, registry
from projabs.utils import Results, hub_available, load_model, load_tokenizer, pick_device


def family_of(model):
    t = model.config.model_type
    return {"bert": "bert", "roberta": "roberta", "distilbert": "distilbert", "albert": "albert"}[t]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--tasks", nargs="+", default=["all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--method", choices=["full", "lora"], default="full")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None, help="default 2e-5 (full), 5e-4 (LoRA)")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--max-train", type=int, default=None, help="cap training examples (debugging)")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--out-dir", default="models/glue")
    ap.add_argument("--results", default="results/train.jsonl")
    ap.add_argument("--offline", action="store_true", help="tiny random model and synthetic data (smoke test)")
    a = ap.parse_args()
    offline = a.offline or not hub_available()
    if offline and not a.offline:
        print("Hub not reachable: tiny random model and synthetic data (smoke test only).", file=sys.stderr)
    tasks = list(glue.TASKS) if a.tasks == ["all"] else a.tasks
    lr = a.lr or (5e-4 if a.method == "lora" else 2e-5)
    device = pick_device()
    res = Results(a.results, "finetune")
    tok = None if offline else load_tokenizer(a.model)
    name = Path(a.model).name if Path(a.model).is_dir() else registry.get(a.model).key
    method_dir = a.method if a.method == "full" else f"lora{a.lora_r}"
    for task in tasks:
        _, n_labels, _ = glue.TASKS[task]
        if offline:
            train, _ = glue.synthetic_task(task, vocab=500, n_train=64)
        else:
            train, _ = glue.load_task(task, tok, a.max_length, max_train=a.max_train)
        for seed in a.seeds:
            out = Path(a.out_dir) / name / method_dir / task / f"seed{seed}"
            torch.manual_seed(seed)
            model = load_model(a.model, head="seq-cls", num_labels=n_labels, offline=offline, device=device,
                               seed=seed)
            model.train()
            trainable = model
            if a.method == "lora":
                trainable = glue.lora_wrap(model, family_of(model), r=a.lora_r)
            cfg = glue.TrainConfig(lr=lr, epochs=a.epochs, batch_size=a.batch_size, seed=seed, fp16=a.fp16,
                                   bf16=a.bf16)
            info = glue.finetune(trainable, train, str(out / "_trainer"), cfg,
                                 pad_id=(tok.pad_token_id if tok else 0))
            if a.method == "lora":
                n_trainable = sum(p.numel() for p in trainable.parameters() if p.requires_grad)
                model = trainable.merge_and_unload()
            else:
                n_trainable = sum(p.numel() for p in model.parameters())
            shutil.rmtree(out / "_trainer", ignore_errors=True)
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out)
            if tok is not None:
                tok.save_pretrained(out)
            meta = {"model": a.model, "task": task, "seed": seed, "method": method_dir, "lr": lr,
                    "epochs": a.epochs, "batch_size": a.batch_size, "train_seconds": info["train_seconds"],
                    "trainable_params": n_trainable, "train_examples": len(train), "offline": offline}
            (out / "train_info.json").write_text(json.dumps(meta, indent=2))
            res.add(**meta)
            print(f"{task} seed {seed}: trained in {info['train_seconds'] / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
