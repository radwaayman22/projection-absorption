#!/usr/bin/env python
"""Evaluate fine-tuned GLUE checkpoints under every variant (Tables 12, 15, 16, 18, 19).

For each method directory (``full``, ``lora8``, ``distill6``...), task and seed
found under ``--root``, the checkpoint is loaded fresh for every variant, the
variant is applied (see ``projabs.pipeline``), and the validation split is
scored. Every row records the task metrics, the deployed parameter count, the
non-zero parameter count, the storage in bytes, and the calibration time.

Examples
--------
# the main comparison (Table 15) and the precision study (Table 18)
python scripts/eval_glue.py --root models/glue/bert-large-uncased \
    --variants dense exact compact prune30 int8 nf4 compact+int8 compact+nf4 compact+prune30+int8

# the rank sweep (Table 16)
python scripts/eval_glue.py --root models/glue/bert-large-uncased --methods full --variants compact \
    --ranks 0 2 4 8 16 32 64

# baselines trained with other methods are evaluated dense
python scripts/eval_glue.py --root models/glue/bert-large-uncased --methods lora8 distill6 --variants dense
"""

import argparse
import json
import sys
import time
from pathlib import Path

from projabs import glue
from projabs.pipeline import parse, prepare
from projabs.utils import Results, hub_available, load_model, load_tokenizer, pick_device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="<out-dir>/<model> from finetune_glue.py")
    ap.add_argument("--methods", nargs="+", default=["full"])
    ap.add_argument("--tasks", nargs="+", default=["all"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed found")
    ap.add_argument("--variants", nargs="+", default=["dense", "exact", "compact"])
    ap.add_argument("--ranks", type=int, nargs="+", default=[8])
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/glue.jsonl")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    offline = a.offline or not hub_available()
    device = pick_device(a.device)
    tasks = list(glue.TASKS) if a.tasks == ["all"] else a.tasks
    res = Results(a.out, "glue")
    root = Path(a.root)
    for method in a.methods:
        for task in tasks:
            tdir = root / method / task
            if not tdir.exists():
                print(f"skip {method}/{task}: {tdir} not found", file=sys.stderr)
                continue
            seeds = a.seeds or sorted(int(p.name[4:]) for p in tdir.glob("seed*"))
            for seed in seeds:
                mdir = tdir / f"seed{seed}"
                tok = None if offline else load_tokenizer(str(mdir))
                if offline:
                    _, val = glue.synthetic_task(task, vocab=500, n_eval=48, seed=seed)
                else:
                    _, val = glue.load_task(task, tok, a.max_length, max_eval=a.max_eval)
                for vname in a.variants:
                    ranks = a.ranks if parse(vname).form == "compact" else [None]
                    for r in ranks:
                        model = load_model(str(mdir), head="seq-cls", device=device)
                        ctx, info = prepare(model, vname, rank=8 if r is None else r)
                        info.pop("_blocks", None)
                        t0 = time.time()
                        with ctx():
                            m = glue.evaluate(model, task, val, pad_id=(tok.pad_token_id if tok else 0),
                                              batch_size=a.batch_size, device=device)
                        row = {"method": method, "task": task, "seed": seed, **info, **m,
                               "eval_seconds": time.time() - t0, "eval_examples": len(val), "offline": offline}
                        tinfo = mdir / "train_info.json"
                        if tinfo.exists():
                            row["train_seconds"] = json.loads(tinfo.read_text()).get("train_seconds")
                        res.add(**row)
                        print(f"{method:9s} {task:5s} seed {seed} {vname:22s} r={r}  score {m['score']:6.2f}  "
                              f"params {info['total_params'] / 1e6:7.1f}M  nonzero {info['nonzero_params'] / 1e6:7.1f}M"
                              f"  stored {info['stored_bytes'] / 2 ** 20:7.1f} MiB")
                        del model
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
