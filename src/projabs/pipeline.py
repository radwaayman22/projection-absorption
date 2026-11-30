"""Named model variants used by the evaluation scripts.

A variant is a ``+``-separated list of steps, applied in this order:

``dense``        the checkpoint as released
``exact``        the exact absorbed form (Section 3.2)
``compact``      the compact form at rank ``r`` (Section 3.3)
``pruneNN``      magnitude pruning of NN percent of every stack matrix, no retraining
``int8``/``nf4`` post-training weight quantization

Examples: ``compact``, ``int8``, ``compact+nf4``, ``compact+prune30+int8``.
Pruning and quantization act on the transformer stack's linear weights and, for
compact variants, on the compact operators (the replaced projections are no
longer used and are excluded from storage).
"""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass

import torch

from .compress import apply_pipeline, replaced_weight_names, storage
from .patch import AttentionPatch, fit_compact


@dataclass
class Variant:
    name: str
    form: str  # "dense" | "exact" | "compact"
    prune: float
    quant: str | None


def parse(name: str) -> Variant:
    steps = name.lower().split("+")
    form, prune, quant = "dense", 0.0, None
    for s in steps:
        if s in ("dense", "exact", "compact"):
            form = s
        elif re.fullmatch(r"prune\d+", s):
            prune = int(s[5:]) / 100
        elif s in ("int8", "nf4", "int4"):
            quant = "nf4" if s == "int4" else s
        else:
            raise ValueError(f"unknown step {s!r} in variant {name!r}")
    return Variant(name, form, prune, quant)


@torch.no_grad()
def prepare(model, variant: str | Variant, rank: int = 8, rope_policy: str = "error", compute_device=None):
    """Apply a variant to ``model`` in place.

    Returns ``(context, info)``: enter ``context`` around every forward pass
    (it installs the attention patch, or does nothing for dense variants), and
    ``info`` holds the storage report and fit timings.
    """
    import time

    v = parse(variant) if isinstance(variant, str) else variant
    info: dict = {"variant": v.name, "rank": rank if v.form == "compact" else None}
    blocks = None
    if v.form == "compact":
        t0 = time.time()
        dev = compute_device or next(model.parameters()).device
        blocks = fit_compact(model, rank, device=dev, rope_policy=rope_policy,
                             compute_dtype=torch.float64 if torch.device(dev).type == "cpu" else torch.float32)
        for b in blocks.values():
            b.to(next(model.parameters()).device)
        info["calibration_seconds"] = time.time() - t0
    if v.prune or v.quant:
        skip = replaced_weight_names(model) if blocks else set()
        apply_pipeline(model, blocks, prune=v.prune, quant=v.quant, skip_names=skip)
    st = storage(model, blocks, quant=v.quant, sparse=v.prune > 0)
    info.update(st.as_dict())
    if v.form == "dense":
        ctx = contextlib.nullcontext
    elif v.form == "exact":
        ctx = lambda: AttentionPatch(model, "exact", rope_policy=rope_policy)  # noqa: E731
    else:
        ctx = lambda: AttentionPatch(model, "compact", compact=blocks, rope_policy=rope_policy)  # noqa: E731
    info["_blocks"] = blocks
    return ctx, info
