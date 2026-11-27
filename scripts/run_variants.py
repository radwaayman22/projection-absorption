#!/usr/bin/env python
"""Transfer to other attention variants (Section 4.10, Table 20).

* Block-sparse (BigBird-style) masks on a real encoder: the exact absorbed form
  with the same mask vs the original block with that mask, on recorded inputs.
* Linear attention built from the same projections: with and without the
  value-output absorption, plus the recurrent state size of each.
* GQA/MQA: the cache envelope for the shared-key checkpoints (from accounting).

Example: python scripts/run_variants.py --model bert-base-uncased
"""

import argparse
import sys

import torch

from projabs import accounting
from projabs.attention import AbsorbedOperators, absorbed_attention, reference_attention
from projabs.patch import InputRecorder
from projabs.utils import SAMPLE_TEXT, Results, hub_available, load_model, load_tokenizer, pick_device
from projabs.variants import block_sparse_mask, linear_attention, linear_state_size


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--block", type=int, default=8)
    ap.add_argument("--global-tokens", type=int, default=2)
    ap.add_argument("--gqa-models", nargs="+", default=["qwen2.5-0.5b", "llama-3.2-1b", "smollm-135m"])
    ap.add_argument("--out", default="results/variants.jsonl")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    offline = a.offline or not hub_available()
    if offline and not a.offline:
        print("Hub not reachable: tiny random model (smoke test only).", file=sys.stderr)
    device = pick_device()
    model = load_model(a.model, offline=offline, device=device)
    if offline:
        batch = {"input_ids": torch.randint(5, 500, (2, 48), device=device)}
    else:
        tok = load_tokenizer(a.model)
        text = [" ".join(SAMPLE_TEXT)] * 2
        enc = tok(text, truncation=True, max_length=96, return_tensors="pt")
        batch = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
    with InputRecorder(model) as rec:
        model(**batch)
    res = Results(a.out, "variants")
    worst_sparse, worst_lin = 0.0, 0.0
    kept = None
    for r in rec.records:
        s, X = r["site"], r["X"]
        w = s.weights()
        T = X.shape[1]
        mask = block_sparse_mask(T, a.block, 1, a.global_tokens, device=X.device)
        kept = float((mask == 0).float().mean())
        ref = reference_attention(X, w, s.scale, mask)
        ex = absorbed_attention(X, AbsorbedOperators(w, device=X.device), s.scale, mask)
        worst_sparse = max(worst_sparse, float((ref - ex).abs().max()))
        la = linear_attention(X.double(), w.to(torch.float64))
        lb = linear_attention(X.double(), w.to(torch.float64), absorb_value=True)
        worst_lin = max(worst_lin, float((la - lb).abs().max()))
    s0 = rec.records[0]["site"]
    res.add(kind="block-sparse", model=a.model, block=a.block, global_tokens=a.global_tokens,
            kept_fraction=kept, max_abs_err_exact=worst_sparse, offline=offline)
    res.add(kind="linear-attention", model=a.model, max_abs_err_value_absorbed=worst_lin,
            state_original=linear_state_size(s0.hidden_size, s0.num_heads, s0.head_dim, False),
            state_value_absorbed=linear_state_size(s0.hidden_size, s0.num_heads, s0.head_dim, True), offline=offline)
    print(f"block-sparse mask (kept {kept:.0%} of scores): exact absorbed form max abs err {worst_sparse:.2e}")
    print(f"linear attention: value-output absorption max abs err {worst_lin:.2e}; recurrent state "
          f"{linear_state_size(s0.hidden_size, s0.num_heads, s0.head_dim, False)} -> "
          f"{linear_state_size(s0.hidden_size, s0.num_heads, s0.head_dim, True)} values per sequence")
    for k in a.gqa_models:
        rep = accounting.report(k)
        b = accounting.profile(k).blocks[0]
        res.add(kind="envelope", model=k, H=b.H, G=b.G, dh=b.dh, d=b.d, param_reduction=rep.param_reduction,
                cache_ratio=rep.kv_compact_bytes / rep.kv_original_bytes, envelope_holds=rep.envelope_holds)
        print(f"{k:14s} H={b.H} G={b.G}: params -{rep.param_reduction:.1%}, compact/original cache "
              f"{rep.kv_compact_bytes / rep.kv_original_bytes:.2f}x, envelope holds: {rep.envelope_holds}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
