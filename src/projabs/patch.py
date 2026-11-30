"""Run a Hugging Face model with its attention blocks computed in another form.

:class:`AttentionPatch` registers hooks that capture each block's input ``X``
(and ALiBi / RoPE tensors where the model passes them) and replace the output
of the block's output projection with the output of the chosen form:

``"reference"``             the four original projections, computed by this package
``"reference_no_key_bias"`` the same with the key bias zeroed (bias ablation)
``"exact"``                 the exact absorbed form (Section 3.2)
``"exact_no_value_bias"``   the absorbed form without the folded value bias (ablation)
``"exact_no_query_bias"``   the absorbed form without the surviving query bias (ablation)
``"compact"``               the compact form (Section 3.3); needs fitted blocks

RoPE blocks follow ``rope_policy``: ``"hybrid"`` uses the exact hybrid form of
Section 3.4.2 (:mod:`projabs.rope_hybrid`) in ``"exact"`` mode and its compact
version in ``"compact"`` mode; ``"drop"`` uses naive absorption (rotation
ignored); ``"error"`` refuses.

``"reference"`` reproducing the unpatched model is the check that the hooks,
the weight reader and the masks are right; every other mode is compared with it.

The original modules still run (their output is discarded), so the patch is a
tool for measuring *accuracy*. Parameter, FLOP and latency numbers are measured
separately (:mod:`projabs.accounting`, :mod:`projabs.bench`).

The patch handles full-sequence forward passes (classification, scoring,
perplexity). Incremental decoding with a KV cache is not routed through it.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import nn

from .attention import AbsorbedOperators, absorbed_attention, additive_mask, reference_attention
from .compact import CompactAttention
from .extract import AttentionSite, find_attention_sites
from .rope_hybrid import CompactHybridRope, HybridRopeOperators, hybrid_rope_attention

CACHE_BUDGET_BYTES = 1 << 30  # 1 GiB of cached exact-form operators at most

MODES = ("reference", "reference_no_key_bias", "exact", "exact_no_value_bias", "exact_no_query_bias", "compact")


class RopeNotAbsorbable(RuntimeError):
    pass


def fit_compact(model: nn.Module, rank: int, compute_dtype=torch.float64, device=None, dtype=torch.float32,
                sites: list[AttentionSite] | None = None, rope_policy: str = "drop") -> dict:
    """Closed-form compact fit of every attention block of ``model``.

    With ``rope_policy="hybrid"`` RoPE blocks get :class:`CompactHybridRope` (Section 3.4.2);
    otherwise every block gets :class:`CompactAttention`.
    """
    sites = sites or find_attention_sites(model)
    out = {}
    for s in sites:
        if s.position == "rope" and rope_policy == "hybrid":
            out[s.name] = CompactHybridRope.fit(s.weights(), s.rope_dims, rank, s.scale, compute_dtype, device, dtype)
        else:
            out[s.name] = CompactAttention.fit(s.weights(), rank, s.scale, compute_dtype, device, dtype)
    return out


class AttentionPatch:
    def __init__(self, model: nn.Module, mode: str = "exact", compact: dict[str, CompactAttention] | None = None,
                 rope_policy: str = "error", cache_operators: bool | None = None,
                 sites: list[AttentionSite] | None = None, transform: Callable | None = None):
        """
        rope_policy: what to do with RoPE blocks in the absorbed and compact modes.
            ``"error"`` raises :class:`RopeNotAbsorbable`; ``"drop"`` absorbs the
            projections and ignores the rotation (the naive absorption, which is
            what Proposition 3.3 says cannot be exact); ``"hybrid"`` keeps the rotated
            coordinates factored and absorbs the rest (exact, Section 3.4.2).
        transform: optional ``f(site, out) -> out`` applied to every patched output.
        cache_operators: keep the exact form's ``d x d`` operators between forward passes.
            ``None`` (default) caches them only when all blocks together need at most
            ``CACHE_BUDGET_BYTES``; otherwise they are rebuilt per block on every pass, so
            memory stays at one block's operators (GPT-2 XL would need ~24 GB cached).
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "compact" and compact is None:
            raise ValueError("mode='compact' needs fitted blocks; see fit_compact()")
        self.model, self.mode, self.compact = model, mode, compact
        self.rope_policy, self.transform = rope_policy, transform
        self.sites = sites or find_attention_sites(model)
        if not self.sites:
            raise ValueError(f"no supported attention blocks found in {type(model).__name__}")
        if cache_operators is None:
            need = sum(2 * s.num_heads * s.hidden_size ** 2 * 4 for s in {id(x.attn): x for x in self.sites}.values())
            cache_operators = need <= CACHE_BUDGET_BYTES
        self.cache_operators = cache_operators
        self._handles: list = []
        self._pending: dict[str, dict] = {}
        self._ops: dict[tuple, AbsorbedOperators] = {}
        self._weights: dict[str, object] = {}
        self._padding: torch.Tensor | None = None
        self.calls = 0

    # -- lifecycle ---------------------------------------------------------------
    def __enter__(self):
        self.apply()
        return self

    def __exit__(self, *exc):
        self.remove()

    def apply(self):
        if self._handles:
            return self
        if self.mode != "reference" and self.mode != "reference_no_key_bias" and self.rope_policy == "error":
            bad = [s.name for s in self.sites if s.position == "rope"]
            if bad:
                raise RopeNotAbsorbable(
                    f"{len(bad)} blocks use RoPE; the rotation sits between W_Q and W_K, so the absorbed form "
                    "cannot be applied exactly (Proposition 3.3). Pass rope_policy='drop' to measure naive "
                    "absorption, or rope_policy='hybrid' for the exact hybrid form of Section 3.4.2.")
        self._handles.append(self.model.register_forward_pre_hook(self._capture_mask, with_kwargs=True))
        for s in self.sites:
            self._handles.append(s.attn.register_forward_pre_hook(self._make_capture(s), with_kwargs=True))
            self._handles.append(s.out_proj.register_forward_hook(self._make_replace(s)))
        return self

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._pending.clear()

    # -- hooks ---------------------------------------------------------------------
    def _capture_mask(self, module, args, kwargs):
        m = kwargs.get("attention_mask")
        if m is None and len(args) > 1 and isinstance(args[1], torch.Tensor):
            m = args[1]
        self._padding = m if (m is not None and m.dim() == 2) else None

    def _make_capture(self, site: AttentionSite):
        def hook(module, args, kwargs):
            X = args[0] if args else kwargs.get("hidden_states")
            rec = {"X": X}
            if site.position == "alibi":
                alibi = kwargs.get("alibi")
                if alibi is None and len(args) > 2:
                    alibi = args[2]
                rec["alibi"] = alibi
            elif site.position == "rope":
                rec["rope"] = kwargs.get("position_embeddings")
            self._pending[site.name] = rec
        return hook

    def _make_replace(self, site: AttentionSite):
        def hook(module, args, output):
            rec = self._pending.pop(site.name, None)
            if rec is None:
                raise RuntimeError(f"no captured input for {site.name}")
            out = self.forward_site(site, rec)
            if self.transform is not None:
                out = self.transform(site, out)
            self.calls += 1
            return out.to(output.dtype)
        return hook

    # -- computation -----------------------------------------------------------------
    def _w(self, site):
        if site.name not in self._weights:
            self._weights[site.name] = site.weights()
        return self._weights[site.name]

    def _absorbed(self, site, dtype, device):
        key = (site.name, dtype, device)
        if key in self._ops:
            return self._ops[key]
        ops = AbsorbedOperators(self._w(site), dtype=dtype, device=device)
        if self.cache_operators:
            self._ops[key] = ops
        return ops

    def forward_site(self, site: AttentionSite, rec: dict) -> torch.Tensor:
        X = rec["X"]
        B, T, _ = X.shape
        pad = self._padding
        if pad is not None and pad.shape[-1] != T:
            raise RuntimeError("AttentionPatch handles full-sequence passes only (no incremental decoding); "
                               "call the model with use_cache=False on whole sequences")
        mask = additive_mask(pad, T, site.causal, X.device, B)
        extra = None
        if site.position == "alibi":
            extra = rec["alibi"].reshape(B, site.num_heads, 1, -1).float()
        rope = rec.get("rope") if site.position == "rope" else None
        mode = self.mode
        if mode.startswith("reference"):
            return reference_attention(X, self._w(site).to(X.dtype), site.scale, mask, extra, rope,
                                       drop_key_bias=(mode == "reference_no_key_bias"))
        if mode == "compact":
            c = self.compact[site.name]
            if isinstance(c, CompactHybridRope):
                return c(X, rope, mask, extra)
            return c(X, mask, extra)
        if rope is not None and self.rope_policy == "hybrid":
            if mode != "exact":
                raise ValueError(f"bias ablations are not defined for the hybrid RoPE form ({mode})")
            key = (site.name, X.dtype, X.device, "hybrid")
            ops = self._ops.get(key) or HybridRopeOperators(self._w(site), site.rope_dims, dtype=X.dtype,
                                                            device=X.device)
            if self.cache_operators:
                self._ops[key] = ops
            return hybrid_rope_attention(X, ops, site.scale, rope, mask, extra)
        ops = self._absorbed(site, X.dtype, X.device)
        return absorbed_attention(X, ops, site.scale, mask, extra,
                                  drop_value_bias=(mode == "exact_no_value_bias"),
                                  drop_query_bias=(mode == "exact_no_query_bias"))


# ----------------------------------------------------------------------------- layer-level capture

class InputRecorder:
    """Record the input ``X`` and the true output of every attention block for one forward pass."""

    def __init__(self, model: nn.Module, sites: list[AttentionSite] | None = None):
        self.model = model
        self.sites = sites or find_attention_sites(model)
        self.records: list[dict] = []
        self._handles = []
        self._pending = {}
        self.padding = None

    def __enter__(self):
        def cap_mask(module, args, kwargs):
            m = kwargs.get("attention_mask")
            if m is None and len(args) > 1 and isinstance(args[1], torch.Tensor):
                m = args[1]
            self.padding = m if (m is not None and m.dim() == 2) else None

        self._handles.append(self.model.register_forward_pre_hook(cap_mask, with_kwargs=True))
        for s in self.sites:
            def pre(module, args, kwargs, s=s):
                X = args[0] if args else kwargs.get("hidden_states")
                rec = {"site": s, "X": X.detach()}
                if s.position == "alibi":
                    a = kwargs.get("alibi")
                    rec["alibi"] = (a if a is not None else args[2]).detach()
                if s.position == "rope":
                    cs = kwargs.get("position_embeddings")
                    rec["rope"] = tuple(t.detach() for t in cs)
                self._pending[s.name] = rec

            def post(module, args, output, s=s):
                rec = self._pending.pop(s.name)
                rec["Y"] = output.detach()
                self.records.append(rec)

            self._handles.append(s.attn.register_forward_pre_hook(pre, with_kwargs=True))
            self._handles.append(s.out_proj.register_forward_hook(post))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
