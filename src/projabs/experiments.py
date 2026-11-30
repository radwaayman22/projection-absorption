"""Experiment routines shared by the scripts and the notebooks."""

from __future__ import annotations

import torch

from . import rope
from .rope_hybrid import HybridRopeOperators, hybrid_rope_attention
from .attention import AbsorbedOperators, absorbed_attention, additive_mask, reference_attention
from .patch import AttentionPatch, InputRecorder


def _maxdiff(a, b, keep):
    return float(((a.float() - b.float()).abs() * keep).max())


@torch.no_grad()
def exactness(model, batch: dict, rope_check_tokens: int = 32) -> tuple[dict, list[dict]]:
    """Per-layer exactness of every form on the model's own block inputs.

    Returns ``(summary, layers)``. Each layer row holds the maximum absolute
    deviation from the model's true block output (over non-padding tokens) of:
    ``reference`` (this package's original block), ``no_key_bias``, and for
    non-RoPE blocks ``exact``, ``no_value_bias``, ``no_query_bias``; for RoPE
    blocks ``exact`` is the hybrid form of Section 3.4.2, plus the naive-absorption
    errors and the rotated energy share. The summary
    adds the end-to-end final-hidden-state deviation of the patched model and,
    for RoPE models, the frequency-decomposed exact form on the first block.
    """
    dtype = next(model.parameters()).dtype
    keep = batch.get("attention_mask", torch.ones_like(batch["input_ids"])).bool()[..., None].float()
    with InputRecorder(model) as rec:
        out = model(**batch)
    final = out.last_hidden_state if getattr(out, "last_hidden_state", None) is not None else out.logits
    layers = []
    any_rope = False
    for i, r in enumerate(rec.records):
        s, X, Y = r["site"], r["X"], r["Y"]
        w = s.weights().to(dtype)
        B, T, _ = X.shape
        mask = additive_mask(rec.padding, T, s.causal, X.device, B)
        extra = r["alibi"].reshape(B, s.num_heads, 1, -1).float() if "alibi" in r else None
        rp = r.get("rope")
        row = {"layer": i, "site": s.name,
               "reference": _maxdiff(reference_attention(X, w, s.scale, mask, extra, rp), Y, keep),
               "no_key_bias": _maxdiff(reference_attention(X, w, s.scale, mask, extra, rp, drop_key_bias=True),
                                       Y, keep),
               "output_max_abs": float((Y.float().abs() * keep).max())}
        if s.position == "rope":
            any_rope = True
            q = rope.naive_absorption_error(X.float(), w.to(torch.float32), rp[0].float(), rp[1].float(), s.scale)
            row.update({f"naive_{k}": v for k, v in q.items()})
            row["rotated_energy_share"] = rope.rotated_energy_share(w, s.rope_dims)["mean"]
            hops = HybridRopeOperators(s.weights(), s.rope_dims, dtype=dtype, device=X.device)
            row["exact"] = _maxdiff(hybrid_rope_attention(X, hops, s.scale, rp, mask, extra), Y, keep)
            del hops
        else:
            ops = AbsorbedOperators(s.weights(), dtype=dtype, device=X.device)
            row["exact"] = _maxdiff(absorbed_attention(X, ops, s.scale, mask, extra), Y, keep)
            row["no_value_bias"] = _maxdiff(absorbed_attention(X, ops, s.scale, mask, extra, drop_value_bias=True),
                                            Y, keep)
            row["no_query_bias"] = _maxdiff(absorbed_attention(X, ops, s.scale, mask, extra, drop_query_bias=True),
                                            Y, keep)
        layers.append(row)
    summary = {"layers": len(layers), "dtype": str(dtype).replace("torch.", ""),
               "tokens": int(keep.sum())}
    for k in ("reference", "no_key_bias", "exact", "no_value_bias", "no_query_bias"):
        vals = [L[k] for L in layers if k in L]
        if vals:
            summary[f"layer_max_abs_{k}"] = max(vals)
    with AttentionPatch(model, "exact", rope_policy="hybrid" if any_rope else "error"):
        o2 = model(**batch)
    e2e = o2.last_hidden_state if getattr(o2, "last_hidden_state", None) is not None else o2.logits
    summary["final_hidden_max_abs_exact"] = _maxdiff(e2e, final, keep)
    summary["final_hidden_max_abs"] = float((final.float().abs() * keep).max())
    if any_rope:
        summary["naive_rope_score_rel_err_mean"] = sum(L["naive_score_rel_err"] for L in layers) / len(layers)
        summary["naive_rope_prob_tv_mean"] = sum(L["naive_prob_total_variation"] for L in layers) / len(layers)
        summary["rotated_energy_share_mean"] = sum(L["rotated_energy_share"] for L in layers) / len(layers)
        r0 = rec.records[0]
        s0 = r0["site"]
        theta = rope.inv_freq(s0.rope_dims, model.config.rope_parameters["rope_theta"])
        heads = sorted({0, s0.num_heads - 1})
        Tm = min(r0["X"].shape[1], rope_check_tokens)
        X0 = r0["X"][:1, :Tm]
        cos, sin = r0["rope"]
        ref = rope.rope_scores(X0.double(), s0.weights().to(torch.float64), cos[:1, :Tm].double(),
                               sin[:1, :Tm].double(), s0.scale)[:, heads]
        fd = rope.frequency_decomposed_scores(X0, s0.weights(), s0.rope_dims, theta, s0.scale, heads=heads)
        summary["freq_decomposed_score_max_abs"] = float((ref - fd.to(ref.device)).abs().max())
        summary["freq_decomposed_operators_per_head"] = s0.rope_dims + (1 if s0.rope_dims < s0.head_dim else 0)
    return summary, layers
