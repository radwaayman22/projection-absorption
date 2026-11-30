"""Exact absorption under RoPE by splitting each head (Section 3.4.2 of the paper).

RoPE rotates only the first ``rho`` coordinates of every query and key head
(``rho = d_h`` for Llama, Qwen2.5 and SmolLM; ``rho = d_h / 4`` for Pythia). The
score of head ``h`` therefore splits into two parts::

    s_mn = (R_m q_m^rot)^T (R_n k_n^rot)  +  x_m^T P_h x_n  +  x_n^T c_h  (+ const_m),

    q^rot = x Wq_h[:, :rho] + bq_h[:rho],     k^rot = x Wk_g[:, :rho] + bk_g[:rho],
    P_h   = Wq_h[:, rho:] Wk_g[:, rho:]^T,     c_h   = Wk_g[:, rho:] bq_h[rho:].

The rotated part keeps its two factors, because the rotation sits between them.
The unrotated part has no rotation between the projections, so it is absorbed
into the ``d x d`` operator ``P_h`` exactly as in Section 3.2 (the unrotated key
bias only adds a constant along each softmax row and cancels). The value side
is never rotated, so ``Mo_h = Wv_g Wo_h`` is absorbed exactly as well.

:class:`HybridRopeOperators` and :func:`hybrid_rope_attention` give the exact
form (it equals the original block to rounding error). :class:`CompactHybridRope`
replaces ``P_h`` and ``Mo_h`` by the compact form of Section 3.3 (shared mean
plus a rank-``r`` correction) and keeps the rotated projections unchanged.
:func:`hybrid_counts` gives parameters and cache values per block.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .attention import apply_rope, project, softmax
from .compact import SideFit, _head_ops, fit_operators
from .extract import AttnWeights


def _value_bias(wc: AttnWeights, g):
    if wc.bo is None and wc.bv is None:
        return None
    bo = torch.zeros(wc.d, dtype=wc.Wq.dtype, device=wc.Wq.device)
    if wc.bo is not None:
        bo = bo + wc.bo
    if wc.bv is not None:
        bo = bo + torch.einsum("hef,he->f", wc.Wo, wc.bv[g])
    return bo


class HybridRopeOperators:
    """Exact hybrid form of one RoPE block."""

    def __init__(self, w: AttnWeights, rope_dims: int, dtype=None, compute_dtype=torch.float64, device=None):
        dtype = dtype or w.Wq.dtype
        rho = int(rope_dims)
        wc = w.to(dtype=compute_dtype, device=device)
        g = wc.group_index()
        self.rho, self.H, self.d, self.g = rho, w.H, w.d, g
        self.Wq_r = wc.Wq[..., :rho].to(dtype)
        self.Wk_r = wc.Wk[..., :rho].to(dtype)
        self.bq_r = None if wc.bq is None else wc.bq[:, :rho].to(dtype)
        self.bk_r = None if wc.bk is None else wc.bk[:, :rho].to(dtype)
        if rho < w.dh:
            Wk = wc.Wk[g]
            self.P = torch.einsum("hde,hfe->hdf", wc.Wq[..., rho:], Wk[..., rho:]).to(dtype)
            self.c = None if wc.bq is None else torch.einsum("hfe,he->hf", Wk[..., rho:], wc.bq[:, rho:]).to(dtype)
        else:
            self.P, self.c = None, None
        self.Mo = torch.einsum("hde,hef->hdf", wc.Wv[g], wc.Wo).to(dtype)
        bo = _value_bias(wc, g)
        self.bo = None if bo is None else bo.to(dtype)


def _rotated_scores(X, Wq_r, bq_r, Wk_r, bk_r, g, rope):
    q = project(X, Wq_r, bq_r)
    k = project(X, Wk_r, bk_r)[:, g]
    cos, sin = rope
    rho = q.shape[-1]
    q = apply_rope(q, cos[..., :rho], sin[..., :rho])
    k = apply_rope(k, cos[..., :rho], sin[..., :rho])
    return torch.einsum("bhte,bhse->bhts", q, k)


def hybrid_rope_attention(X, ops: HybridRopeOperators, scale: float, rope, mask=None, extra=None,
                          return_probs: bool = False):
    """The exact hybrid block. ``rope`` is the ``(cos, sin)`` pair the model passes to the block."""
    dt = X.dtype
    s = _rotated_scores(X, ops.Wq_r, ops.bq_r, ops.Wk_r, ops.bk_r, ops.g, rope)
    if ops.P is not None:
        Z = torch.einsum("btd,hdf->bhtf", X, ops.P)
        if ops.c is not None:
            Z = Z + ops.c[None, :, None, :]
        s = s + torch.einsum("bhtf,bsf->bhts", Z, X)
    s = s.float() * scale
    if extra is not None:
        s = s + extra
    if mask is not None:
        s = s + mask
    A = softmax(s, dt)
    out = torch.einsum("bhtd,hdf->btf", torch.einsum("bhts,bsd->bhtd", A, X), ops.Mo)
    if ops.bo is not None:
        out = out + ops.bo
    return (out, A) if return_probs else out


class CompactHybridRope(nn.Module):
    """Compact hybrid block: rotated projections unchanged, ``P_h`` and ``Mo_h`` in compact form."""

    def __init__(self, ops_r: dict, p_fit: SideFit | None, o_fit: SideFit, c: torch.Tensor | None,
                 bo: torch.Tensor | None, scale: float, num_heads: int, group_index: torch.Tensor):
        super().__init__()
        par = lambda t: None if t is None else nn.Parameter(t.detach().clone(), requires_grad=False)  # noqa: E731
        self.Wq_r, self.Wk_r = par(ops_r["Wq_r"]), par(ops_r["Wk_r"])
        self.bq_r, self.bk_r = par(ops_r["bq_r"]), par(ops_r["bk_r"])
        self.has_p = p_fit is not None
        if self.has_p:
            self.Mp, self.Up, self.Sp = par(p_fit.mean), par(p_fit.basis), par(p_fit.coef)
            self.c = par(c)
        self.Mo, self.Uo, self.So = par(o_fit.mean), par(o_fit.basis), par(o_fit.coef)
        self.bo = par(bo)
        self.register_buffer("g", group_index.clone(), persistent=False)
        self.scale, self.num_heads, self.rank = scale, num_heads, o_fit.rank
        self.fit_p, self.fit_o = p_fit, o_fit

    @classmethod
    def fit(cls, w: AttnWeights, rope_dims: int, rank: int, scale: float, compute_dtype=torch.float64,
            device=None, dtype=torch.float32) -> "CompactHybridRope":
        rho = int(rope_dims)
        wc = w.to(dtype=compute_dtype, device=device)
        g = wc.group_index()
        ops_r = {"Wq_r": wc.Wq[..., :rho].to(dtype), "Wk_r": wc.Wk[..., :rho].to(dtype),
                 "bq_r": None if wc.bq is None else wc.bq[:, :rho].to(dtype),
                 "bk_r": None if wc.bk is None else wc.bk[:, :rho].to(dtype)}
        p_fit, c = None, None
        if rho < w.dh:
            Wq_u, Wk_u = wc.Wq[..., rho:], wc.Wk[g][..., rho:]
            p_fit = fit_operators(lambda h: Wq_u[h] @ Wk_u[h].T, w.H, w.d, rank, compute_dtype, device, dtype)
            if wc.bq is not None:
                c = torch.einsum("hfe,he->hf", Wk_u, wc.bq[:, rho:]).to(dtype)
        o_fit = fit_operators(_head_ops(w, "o", compute_dtype, device), w.H, w.d, rank, compute_dtype, device, dtype)
        bo = _value_bias(wc, g)
        return cls(ops_r, p_fit, o_fit, c, None if bo is None else bo.to(dtype), scale, w.H, g)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, X, rope, mask=None, extra=None, return_probs: bool = False):
        dt = X.dtype
        cv = lambda t: t.to(dt)  # noqa: E731
        s = _rotated_scores(X, cv(self.Wq_r), None if self.bq_r is None else cv(self.bq_r), cv(self.Wk_r),
                            None if self.bk_r is None else cv(self.bk_r), self.g, rope)
        if self.has_p:
            s = s + ((X @ cv(self.Mp)) @ X.transpose(1, 2))[:, None]
            if self.Up.shape[1] > 0:
                Z = X @ cv(self.Up)
                s = s + torch.einsum("bhts,bus->bhtu", torch.einsum("btr,hrs->bhts", Z, cv(self.Sp)), Z)
            if self.c is not None:
                s = s + torch.einsum("bud,hd->bhu", X, cv(self.c))[:, :, None, :]
        s = s.float() * self.scale
        if extra is not None:
            s = s + extra
        if mask is not None:
            s = s + mask
        A = softmax(s, dt)
        out = (A.sum(1) @ X) @ cv(self.Mo)
        if self.rank > 0:
            Yo = torch.einsum("bhts,bsr->bhtr", A, X @ cv(self.Uo))
            out = out + torch.einsum("bhtr,hrq->btq", Yo, cv(self.So)) @ cv(self.Uo).T
        if self.bo is not None:
            out = out + cv(self.bo)
        return (out, A) if return_probs else out


# ----------------------------------------------------------------------------- accounting

@dataclass
class HybridCounts:
    original_params: int  # W_Q, W_K, W_V, W_O and biases of one block
    exact_params: int  # exact hybrid form
    compact_params: int  # compact hybrid form at rank r
    original_cache: int  # values cached per token per block (K and V)
    compact_cache: int  # rotated keys, X, X U_p, X U_o and the column-bias terms


def hybrid_counts(d: int, H: int, G: int, dh: int, rho: int, r: int, q_bias: bool, k_bias: bool,
                  v_bias: bool, o_bias: bool) -> HybridCounts:
    """Parameter and cache counts of one block (matches :class:`CompactHybridRope.num_params`)."""
    unrot = rho < dh
    orig = 2 * d * H * dh + 2 * d * G * dh
    orig += (H * dh if q_bias else 0) + (G * dh if k_bias else 0) + (G * dh if v_bias else 0) + (d if o_bias else 0)
    rot = d * (H + G) * rho + (H * rho if q_bias else 0) + (G * rho if k_bias else 0)
    out_bias = d if (v_bias or o_bias) else 0
    colb = H * d if (q_bias and unrot) else 0
    exact = rot + (H * d * d if unrot else 0) + colb + H * d * d + out_bias
    side = d * d + d * r + H * r * r
    compact = rot + (side if unrot else 0) + colb + side + out_bias
    cache_o = 2 * G * dh
    cache_c = G * rho + d + (r if unrot else 0) + r + (H if (q_bias and unrot) else 0)
    return HybridCounts(orig, exact, compact, cache_o, cache_c)


def model_report(key: str, r: int = 8, config=None) -> dict:
    """Whole-model counts of the hybrid form for a RoPE checkpoint (Table 21), from its configuration."""
    from . import accounting
    from .extract import find_attention_sites

    model = accounting.build_meta(key, config)
    sites = [s for s in find_attention_sites(model) if s.position == "rope"]
    if not sites:
        raise ValueError(f"{key} has no RoPE blocks")
    total = model.num_parameters()
    o = e = c = co = cc = 0
    for s in sites:
        w = s.weights()
        n = hybrid_counts(w.d, w.H, w.G, w.dh, s.rope_dims, r, w.bq is not None, w.bk is not None,
                          w.bv is not None, w.bo is not None)
        o, e, c = o + n.original_params, e + n.exact_params, c + n.compact_params
        co, cc = co + n.original_cache, cc + n.compact_cache
    s0 = sites[0]
    return {"model": key, "d": s0.hidden_size, "H": s0.num_heads, "G": s0.num_kv_heads, "dh": s0.head_dim,
            "rope_dims": s0.rope_dims, "rank": r, "total_params": total,
            "exact_param_growth": (total - o + e) / total,
            "compact_params": total - o + c, "compact_param_reduction": 1 - (total - o + c) / total,
            "cache_ratio": cc / co}
