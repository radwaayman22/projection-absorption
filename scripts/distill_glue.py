#!/usr/bin/env python
"""Task-specific knowledge distillation baseline (Table 15, "distillation" row).

The student keeps the teacher's width and takes ``--layers`` evenly spaced
teacher layers as initialisation; it is trained on the task with
``alpha * CE + (1 - alpha) * T^2 * KL(teacher || student)``.
Teachers are the dense fine-tuned checkpoints written by ``finetune_glue.py``.

Example
-------
python scripts/distill_glue.py --teacher-root models/glue/bert-large-uncased/full --layers 6 \
    --tasks all --seeds 1 2 3
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from projabs import glue
from projabs.utils import Results, hub_available, load_model, load_tokenizer, pick_device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher-root", required=True, help="<out-dir>/<model>/full from finetune_glue.py")
    ap.add_argument("--tasks", nargs="+", default=["all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--results", default="results/train.jsonl")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    offline = a.offline or not hub_available()
    root = Path(a.teacher_root)
    tasks = list(glue.TASKS) if a.tasks == ["all"] else a.tasks
    device = pick_device()
    res = Results(a.results, "distill")
    for task in tasks:
        for seed in a.seeds:
            tdir = root / task / f"seed{seed}"
            if not tdir.exists():
                print(f"skip {task} seed {seed}: no teacher at {tdir}", file=sys.stderr)
                continue
            teacher = load_model(str(tdir), head="seq-cls", device=device)
            tok = None if offline else load_tokenizer(str(tdir))
            if offline:
                train, _ = glue.synthetic_task(task, vocab=500, n_train=64)
            else:
                train, _ = glue.load_task(task, tok, a.max_length, max_train=a.max_train)
            student, keep = glue.make_student(teacher, a.layers)
            student.to(device).train()
            cfg = glue.TrainConfig(lr=a.lr, epochs=a.epochs, batch_size=a.batch_size, seed=seed, fp16=a.fp16)
            out = root.parent / f"distill{a.layers}" / task / f"seed{seed}"
            info = glue.finetune(student, train, str(out / "_trainer"), cfg, pad_id=(tok.pad_token_id if tok else 0),
                                 compute_loss=glue.distill_loss(teacher, a.temperature, a.alpha))
            shutil.rmtree(out / "_trainer", ignore_errors=True)
            out.mkdir(parents=True, exist_ok=True)
            student.save_pretrained(out)
            if tok is not None:
                tok.save_pretrained(out)
            meta = {"teacher": str(tdir), "task": task, "seed": seed, "method": f"distill{a.layers}",
                    "kept_layers": keep, "train_seconds": info["train_seconds"], "lr": a.lr, "epochs": a.epochs,
                    "temperature": a.temperature, "alpha": a.alpha, "offline": offline}
            (out / "train_info.json").write_text(json.dumps(meta, indent=2))
            res.add(**meta)
            print(f"{task} seed {seed}: distilled in {info['train_seconds'] / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
