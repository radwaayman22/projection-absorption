"""Attention variants requested in review: block-sparse masks and linear attention.

* Block-sparse attention changes which entries of the score matrix are kept,
  not the projections, so the exact absorbed form applies unchanged with the
  same mask (:func:`block_sparse_mask`).
* In linear attention, ``out = sum_h phi(Q_h) (phi(K_h)^T V_h) Wo_h``. The
  feature map ``phi`` blocks the query-key absorption, but the value-output
  composition ``V_h Wo_h = X Mo_h`` still holds (:func:`linear_attention`).
"""

from __future__ import annotations

import torch

from .extract import AttnWeights


def block_sparse_mask(T: int, block: int = 16, window_blocks: int = 1, global_tokens: int = 2,
                      device=None) -> torch.Tensor:
    """BigBird-style additive mask ``(1, 1, T, T)``: a band of blocks plus global tokens."""
    b = torch.arange(T, device=device) // block
    keep = (b[:, None] - b[None, :]).abs() <= window_blocks
    keep[:global_tokens, :] = True
    keep[:, :global_tokens] = True
    m = torch.zeros(T, T, device=device)
    return m.masked_fill(~keep, torch.finfo(torch.float32).min)[None, None]


def elu1(x):
    return torch.nn.functional.elu(x) + 1


def linear_attention(X, w: AttnWeights, absorb_value: bool = False, causal: bool = False, phi=elu1):
    """Linear attention (Katharopoulos et al., 2020) from the block's projections.

    With ``absorb_value=True`` the value and output projections are replaced by
    the absorbed ``Mo_h = Wv_h Wo_h`` (``d x d`` per head).
    """
    g = w.group_index()
    q = phi(torch.einsum("btd,hde->bhte", X, w.Wq) + (0 if w.bq is None else w.bq[None, :, None]))
    k = phi(torch.einsum("btd,hde->bhte", X, w.Wk[g]) + (0 if w.bk is None else w.bk[g][None, :, None]))
    if absorb_value:
        Mo = torch.einsum("hde,hef->hdf", w.Wv[g], w.Wo)
        v = torch.einsum("btd,hdf->bhtf", X, Mo)  # values already in output space
        if w.bv is not None:
            v = v + torch.einsum("hef,he->hf", w.Wo, w.bv[g])[None, :, None]
    else:
        v = torch.einsum("btd,hde->bhte", X, w.Wv[g]) + (0 if w.bv is None else w.bv[g][None, :, None])
    if causal:
        kv = torch.einsum("bhte,bhtf->bhtef", k, v).cumsum(2)
        z = k.cumsum(2)
        num = torch.einsum("bhte,bhtef->bhtf", q, kv)
        den = torch.einsum("bhte,bhte->bht", q, z)[..., None]
    else:
        kv = torch.einsum("bhte,bhtf->bhef", k, v)
        num = torch.einsum("bhte,bhef->bhtf", q, kv)
        den = torch.einsum("bhte,bhe->bht", q, k.sum(2))[..., None]
    ctx = num / den
    out = ctx.sum(1) if absorb_value else torch.einsum("bhte,hed->btd", ctx, w.Wo)
    if w.bo is not None:
        out = out + w.bo
    return out


def linear_state_size(d: int, H: int, dh: int, absorb_value: bool) -> int:
    """Recurrent state per sequence for causal decoding (``sum phi(k) v^T`` plus the normaliser)."""
    return H * dh * ((d if absorb_value else dh) + 1)
