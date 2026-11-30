#!/usr/bin/env python
"""Closed-form compact fit: residual spectrum, captured energy, the error bound, and block error.

For each rank ``r`` and block, reports

* ``captured``: share of the stacked residual energy in the top-r right singular
  subspace (what the manuscript calls "captured energy"),
* ``achieved``: share actually reproduced by the two-sided correction ``U S_h U^T``,
* the Proposition 3.2 check (per-head error vs the singular-value tail),
* the relative error of the compact block output on real block inputs.

The fit itself is weight-only (no calibration data). Text is used only to
measure block output error.

Example: python scripts/run_compact_fit.py --model bert-large-uncased --ranks 0 4 8 16 32 64
"""

import argparse
import sys

import torch

from projabs import registry
from projabs.attention import additive_mask
from projabs.compact import CompactAttention, layer_diagnostics
from projabs.patch import InputRecorder
from projabs.utils import SAMPLE_TEXT as TEXT
from projabs.utils import Results, hub_available, load_model, load_tokenizer, pick_device


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="bert-base-uncased")
    ap.add_argument("--ranks", type=int, nargs="+", default=[0, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/compact_fit.jsonl")
    ap.add_argument("--save-spectrum", action="store_true", help="store full eigenvalue spectra per layer")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    offline = a.offline or not hub_available()
    if offline and not a.offline:
        print("Hub not reachable: tiny random model (smoke test only).", file=sys.stderr)
    device = pick_device(a.device)
    if registry.get(a.model).position == "rope":
        print("note: RoPE model - the compact form ignores the rotation; block errors measure naive absorption.",
              file=sys.stderr)
    model = load_model(a.model, offline=offline, device=device)
    if offline:
        batch = {"input_ids": torch.randint(5, 500, (4, 24), device=device)}
    else:
        tok = load_tokenizer(a.model)
        enc = tok(TEXT, padding=True, truncation=True, max_length=64, return_tensors="pt")
        batch = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
    with InputRecorder(model) as rec:
        model(**batch)
    res = Results(a.out, "compact_fit")
    cd = torch.float64 if device == "cpu" else torch.float32
    keep = (batch["attention_mask"] if "attention_mask" in batch else torch.ones_like(batch["input_ids"])).bool()
    keep = keep[..., None].float()
    seen = set()
    for li, r in enumerate(rec.records):
        s = r["site"]
        if s.name in seen:  # weight-shared blocks (ALBERT) are fitted once
            continue
        seen.add(s.name)
        X, Y = r["X"], r["Y"]
        B, T, _ = X.shape
        mask = additive_mask(rec.padding, T, s.causal, X.device, B)
        extra = r["alibi"].reshape(B, s.num_heads, 1, -1).float() if "alibi" in r else None
        w = s.weights()
        for rank in a.ranks:
            c = CompactAttention.fit(w, rank, s.scale, compute_dtype=cd, device=X.device).to(X.device)
            out = c(X, mask, extra)
            diag = layer_diagnostics(c)
            rel = float(((out - Y) * keep).norm() / (Y * keep).norm())
            row = {"model": a.model, "layer": li, "rank": rank, "block_rel_err": rel, "offline": offline,
                   "q_captured": diag["q_captured"], "o_captured": diag["o_captured"],
                   "q_achieved": diag["q_achieved"], "o_achieved": diag["o_achieved"],
                   "q_eps2": diag["q_bound"]["eps2_tail"], "q_delta2": diag["q_bound"]["delta2_left"],
                   "q_bound_holds": diag["q_bound"]["tail_identity_holds"],
                   "o_eps2": diag["o_bound"]["eps2_tail"], "o_delta2": diag["o_bound"]["delta2_left"],
                   "o_bound_holds": diag["o_bound"]["tail_identity_holds"],
                   "q_total_err": diag["q_bound"]["total_error"], "o_total_err": diag["o_bound"]["total_error"]}
            if a.save_spectrum and rank == a.ranks[0]:
                row["q_spectrum"] = c.fit_q.eigenvalues.tolist()
                row["o_spectrum"] = c.fit_o.eigenvalues.tolist()
            res.add(**row)
            print(f"layer {li:2d} r={rank:3d}  block rel.err {rel:.3f}  captured q/o {diag['q_captured']:.3f}/"
                  f"{diag['o_captured']:.3f}  achieved q/o {diag['q_achieved']:.3f}/{diag['o_achieved']:.3f}  "
                  f"Prop. 3.2 identity holds q/o {row['q_bound_holds']}/{row['o_bound_holds']}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
