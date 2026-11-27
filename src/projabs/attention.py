"""Reference attention and the exact absorbed form (Section 3.2 of the paper).

Shapes: ``X`` is ``(B, T, d)``. ``mask`` is an additive ``(B, 1, T, T)`` tensor
(``0`` where attention is allowed, a large negative number elsewhere).
``extra`` is an optional additive per-head score bias of shape broadcastable to
``(B, H, T, T)`` (ALiBi). ``rope`` is an optional ``(cos, sin)`` pair of shape
``(B, T, rope_dims)`` in the Hugging Face ``rotate_half`` convention.

Softmax is evaluated in float32 and cast back, as in the Hugging Face eager
kernels.
"""

from __future__ import annotations

import torch

from .extract import AttnWeights


# ----------------------------------------------------------------------------- masks

def additive_mask(padding_mask: torch.Tensor | None, T: int, causal: bool, device, batch: int,
                  dtype=torch.float32) -> torch.Tensor:
    """``(B, 1, T, T)`` additive mask from a ``(B, T)`` 0/1 padding mask."""
    neg = torch.finfo(dtype).min
    m = torch.zeros(batch, 1, T, T, device=device, dtype=dtype)
    if padding_mask is not None:
        keep = padding_mask.to(device=device).bool()[:, None, None, :]
        m = m.masked_fill(~keep, neg)
    if causal:
        tri = torch.ones(T, T, device=device, dtype=torch.bool).triu(1)
        m = m.masked_fill(tri, neg)
    return m


def softmax(scores: torch.Tensor, out_dtype) -> torch.Tensor:
    return torch.softmax(scores.float(), dim=-1).to(out_dtype)


# ----------------------------------------------------------------------------- RoPE

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``cos.shape[-1]`` dims of ``x`` (``(B, H, T, dh)``)."""
    rd = cos.shape[-1]
    cos, sin = cos[:, None].to(x.dtype), sin[:, None].to(x.dtype)
    xr, xp = x[..., :rd], x[..., rd:]
    return torch.cat((xr * cos + rotate_half(xr) * sin, xp), dim=-1)


# ----------------------------------------------------------------------------- reference

def project(X: torch.Tensor, W: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    """``(B, T, d) x (n, d, dh) -> (B, n, T, dh)``."""
    y = torch.einsum("btd,nde->bnte", X, W)
    if b is not None:
        y = y + b[None, :, None, :]
    return y


def reference_attention(X, w: AttnWeights, scale: float, mask=None, extra=None, rope=None,
                        drop_key_bias: bool = False, return_probs: bool = False):
    """The block as the checkpoint computes it, from the four projections."""
    dt = X.dtype
    g = w.group_index()
    q = project(X, w.Wq, w.bq)
    k = project(X, w.Wk, None if drop_key_bias else w.bk)[:, g]
    v = project(X, w.Wv, w.bv)[:, g]
    if rope is not None:
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
    s = torch.einsum("bhte,bhse->bhts", q, k).float() * scale
    if extra is not None:
        s = s + extra
    if mask is not None:
        s = s + mask
    A = softmax(s, dt)
    ctx = torch.einsum("bhts,bhse->bhte", A, v)
    out = torch.einsum("bhte,hed->btd", ctx, w.Wo)
    if w.bo is not None:
        out = out + w.bo
    return (out, A) if return_probs else out


# ----------------------------------------------------------------------------- exact absorbed form

class AbsorbedOperators:
    """The per-head operators of the exact form, Eqs. (12)-(15) and Section 3.2.1.

    ``Mq[h] = Wq[h] Wk[g(h)]^T`` and ``Mo[h] = Wv[g(h)] Wo[h]`` are ``d x d``.
    The query bias survives as ``bq_t[h] = Wk[g(h)] bq[h]``; the key bias is
    removed by the softmax; the value bias passes through the attention weights
    and folds into ``bo_t = bo + sum_h Wo[h]^T bv[g(h)]``.

    The products are formed in ``compute_dtype`` (float64 by default) and stored
    in ``dtype``.
    """

    def __init__(self, w: AttnWeights, dtype=None, compute_dtype=torch.float64, device=None):
        dtype = dtype or w.Wq.dtype
        wc = w.to(dtype=compute_dtype, device=device)
        g = wc.group_index()
        Wk, Wv = wc.Wk[g], wc.Wv[g]
        self.Mq = torch.einsum("hde,hfe->hdf", wc.Wq, Wk).to(dtype)
        self.Mo = torch.einsum("hde,hef->hdf", Wv, wc.Wo).to(dtype)
        self.bq_t = None if wc.bq is None else torch.einsum("hfe,he->hf", Wk, wc.bq).to(dtype)
        bo = torch.zeros(wc.d, dtype=compute_dtype, device=wc.Wq.device) if wc.bo is None else wc.bo
        self.bo_value = None if wc.bv is None else torch.einsum("hef,he->f", wc.Wo, wc.bv[g]).to(dtype)
        self.bo = None if wc.bo is None else bo.to(dtype)
        self.H, self.d = w.H, w.d

    def num_params(self) -> int:
        n = self.Mq.numel() + self.Mo.numel()
        if self.bq_t is not None:
            n += self.bq_t.numel()
        if self.bo is not None or self.bo_value is not None:
            n += self.d
        return n


def absorbed_attention(X, ops: AbsorbedOperators, scale: float, mask=None, extra=None,
                       drop_value_bias: bool = False, drop_query_bias: bool = False, return_probs: bool = False):
    """The exact absorbed block: ``sum_h softmax((X Mq_h + 1 bq_h^T) X^T s) X Mo_h + bo_t``.

    The key slot of every head is the block input ``X`` itself.
    """
    dt = X.dtype
    P = torch.einsum("btd,hdf->bhtf", X, ops.Mq)
    if ops.bq_t is not None and not drop_query_bias:
        P = P + ops.bq_t[None, :, None, :]
    s = torch.einsum("bhtf,bsf->bhts", P, X).float() * scale
    if extra is not None:
        s = s + extra
    if mask is not None:
        s = s + mask
    A = softmax(s, dt)
    AX = torch.einsum("bhts,bsd->bhtd", A, X)
    out = torch.einsum("bhtd,hdf->btf", AX, ops.Mo)
    if ops.bo is not None:
        out = out + ops.bo
    if ops.bo_value is not None and not drop_value_bias:
        out = out + ops.bo_value
    return (out, A) if return_probs else out
