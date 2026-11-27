#!/usr/bin/env python
"""Exactness of the absorbed form and the bias ablation (Section 4.1, Tables 11 and 21).

For every model, block inputs are recorded on real text, and each block is
recomputed in every form on those inputs (``projabs.experiments.exactness``).
Reported per model and precision, as the maximum absolute deviation from the
model's own block output:

* ``reference``: this package's implementation of the original block
  (validates weight reading, masks and positions),
* ``exact``: the absorbed form,
* ``no_value_bias`` / ``no_query_bias``: the absorbed form without each bias term,
* ``no_key_bias``: the original block with the key bias zeroed,
* and, end to end, the final hidden state of the patched model.

RoPE models cannot be absorbed exactly; for them the script reports the error
of naive absorption (rotation dropped), the error of the frequency-decomposed
exact form on the first block, and the share of each absorbed operator that
runs through rotated dimensions.

Examples
--------
python scripts/run_exactness.py --models bert-base-uncased gpt2 bloom-560m
python scripts/run_exactness.py --models all --dtypes float32 float16 --device cuda
python scripts/run_exactness.py --offline            # tiny random models, smoke test only
"""

import argparse
import sys

import torch

from projabs import registry
from projabs.experiments import exactness
from projabs.utils import Results, hub_available, load_model, pick_device, sample_batch

DEFAULT = ["bert-base-uncased", "roberta-base", "distilbert-base-uncased", "albert-base-v2", "gpt2", "gpt2-xl",
           "bloom-560m", "pythia-160m", "qwen2.5-0.5b", "smollm-135m", "llama-3.2-1b"]
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT, help="registry keys, Hub ids, or 'all'")
    ap.add_argument("--dtypes", nargs="+", default=["float32", "float16"], choices=list(DTYPES))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--out", default="results/exactness.jsonl")
    ap.add_argument("--offline", action="store_true", help="tiny random models (no download); smoke test only")
    a = ap.parse_args()
    models = list(registry.REGISTRY) if a.models == ["all"] else a.models
    models = [m for m in models if registry.get(m).family != "T5"]  # T5 blocks are not hooked (see docs)
    offline = a.offline or not hub_available()
    if offline and not a.offline:
        print("Hugging Face Hub not reachable: running on tiny random models (numbers are not results).",
              file=sys.stderr)
    device = pick_device(a.device)
    res = Results(a.out, "exactness")
    for key in models:
        spec = registry.get(key)
        for dt in a.dtypes:
            try:
                model = load_model(key, head="base", offline=offline, dtype=DTYPES[dt], device=device)
                batch = sample_batch(key, offline, device, a.max_len)
                row, layers = exactness(model, batch)
            except Exception as e:  # keep going; record the failure
                res.add(kind="error", model=key, dtype=dt, error=repr(e))
                print(f"{key} {dt}: FAILED {e!r}", file=sys.stderr)
                continue
            row = {"model": key, "family": spec.family, "position": spec.position, "offline": offline, **row}
            for L in layers:
                res.add(kind="layer", model=key, dtype=row["dtype"], offline=offline, **L)
            res.add(kind="summary", **row)
            if "naive_rope_score_rel_err_mean" in row:
                extra = (f" naive-RoPE score rel.err {row['naive_rope_score_rel_err_mean']:.3f}, "
                         f"freq-decomposed {row['freq_decomposed_score_max_abs']:.1e}")
            else:
                extra = (f" exact {row['layer_max_abs_exact']:.1e}, no-value-bias "
                         f"{row['layer_max_abs_no_value_bias']:.1e}, no-query-bias "
                         f"{row['layer_max_abs_no_query_bias']:.1e}")
            print(f"{key:24s} {dt:8s} reference {row['layer_max_abs_reference']:.1e}, "
                  f"no-key-bias {row['layer_max_abs_no_key_bias']:.1e},{extra}")
            del model
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
