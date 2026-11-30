#!/usr/bin/env python
"""WikiText-103 perplexity of decoder models under each variant (Section 4.2, Tables 18, 20, 21).

Variants are those of ``projabs.pipeline`` (``dense``, ``exact``, ``compact``,
``int8``, ``compact+nf4``...). RoPE models need a policy: ``--rope-policy hybrid``
uses the exact hybrid form of Section 3.4.2 (and its compact version), and
``--rope-policy drop`` measures *naive* absorption (rotation dropped), which
Proposition 3.3 says cannot be exact. Long-context evaluation is
``--windows 2048 4096 8192``.

Examples
--------
python scripts/eval_lm.py --model gpt2-xl --variants dense exact compact compact+int8
python scripts/eval_lm.py --model pythia-160m --variants dense exact compact --rope-policy hybrid \
    --windows 2048 4096 8192 --max-tokens 300000
"""

import argparse
import sys
import time

import torch
from transformers import AutoConfig

from projabs import registry
from projabs.lm import load_wikitext_ids, perplexity
from projabs.pipeline import parse, prepare
from projabs.utils import Results, hub_available, load_model, load_tokenizer, pick_device

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--variants", nargs="+", default=["dense", "exact", "compact"])
    ap.add_argument("--ranks", type=int, nargs="+", default=[8])
    ap.add_argument("--windows", type=int, nargs="+", default=[1024])
    ap.add_argument("--stride", type=int, default=None, help="default: half the window")
    ap.add_argument("--max-tokens", type=int, default=None, help="cap the test text (default: whole split)")
    ap.add_argument("--max-windows", type=int, default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--rope-policy", choices=["error", "drop", "hybrid"], default="error")
    ap.add_argument("--dtype", choices=list(DTYPES), default="float32")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/lm.jsonl")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    offline = a.offline or not hub_available()
    if offline and not a.offline:
        print("Hub not reachable: tiny random model and random tokens (smoke test only).", file=sys.stderr)
    device = pick_device(a.device)
    dtype = DTYPES[a.dtype]
    spec = registry.get(a.model)
    if spec.position == "rope" and a.rope_policy == "error" and any(parse(v).form != "dense" for v in a.variants):
        sys.exit(f"{a.model} uses RoPE: absorbed variants need --rope-policy hybrid (exact, Section 3.4.2) "
                 "or drop (naive absorption).")
    if offline:
        ids = torch.randint(5, 500, (a.max_tokens or 2000,), generator=torch.Generator().manual_seed(0))
        windows = [min(w, 128) for w in a.windows]
    else:
        ids = load_wikitext_ids(load_tokenizer(a.model), a.split, max_tokens=a.max_tokens)
        windows = a.windows
    res = Results(a.out, "lm")
    cfg = registry.tiny_config(a.model) if offline else AutoConfig.from_pretrained(spec.hub_id)
    maxpos = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", None)
    for window in windows:
        if maxpos and window > maxpos and spec.position == "learned":
            print(f"skip window {window}: {a.model} has {maxpos} learned positions", file=sys.stderr)
            continue
        stride = a.stride or window // 2
        for vname in a.variants:
            for r in (a.ranks if parse(vname).form == "compact" else [None]):
                model = load_model(a.model, head="causal-lm", offline=offline, dtype=dtype, device=device)
                ctx, info = prepare(model, vname, rank=8 if r is None else r, rope_policy=a.rope_policy)
                info.pop("_blocks", None)
                t0 = time.time()
                with ctx():
                    p = perplexity(model, ids, window=window, stride=stride, device=device,
                                   max_windows=a.max_windows)
                row = {"model": a.model, "family": spec.family, "position": spec.position, **info, **p,
                       "rope_policy": a.rope_policy if spec.position == "rope" else None,
                       "dtype": a.dtype, "eval_seconds": time.time() - t0, "offline": offline}
                res.add(**row)
                print(f"{a.model} window {window} {vname:20s} r={r}  ppl {p['ppl']:.3f}  ({p['tokens']} tokens)")
                del model
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
