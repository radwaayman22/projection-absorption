"""RoPE and absorption (Section 3.4 of the paper).

With rotary embeddings the score of head ``h`` is

    s_mn = (R_m q_m)^T (R_n k_n),   q_m = Wq^T x_m,  k_n = Wk^T x_n,

and the rotation sits between the two projections, so the single product
``Wq Wk^T`` no longer reproduces the score (Proposition 3.3). This module gives
three measurements:

* :func:`naive_absorption_error` - the error of absorbing ``Wq Wk^T`` and
  dropping the rotation, on real block inputs.
* :func:`frequency_decomposed_scores` - an *exact* absorbed form that does exist
  under RoPE: in the Hugging Face ``rotate_half`` pairing, dimension ``j`` is
  paired with ``j + r/2`` and both rotate at frequency ``theta_j``, so

      s_mn = x_m^T P x_n + sum_j [ cos(theta_j (m-n)) x_m^T C_j x_n
                                  + sin(theta_j (m-n)) x_m^T S_j x_n ]

  with ``C_j = a_j b_j^T + a_j' b_j'^T`` and ``S_j = a_j b_j'^T - a_j' b_j^T``
  (``a``, ``b`` columns of ``Wq``, ``Wk``) and ``P`` the absorbed operator of the
  unrotated dimensions. It needs ``r + 1`` operators of size ``d x d`` per head
  instead of one; :func:`rope_exact_cost` counts it.
* :func:`rotated_energy_share` - how much of each absorbed score operator runs
  through rotated dimensions (zero is the only case a single operator is exact).
"""

from __future__ import annotations

import torch

from .attention import apply_rope, project
from .extract import AttnWeights


def rope_scores(X, w: AttnWeights, cos, sin, scale: float) -> torch.Tensor:
    """Reference RoPE scores ``(B, H, T, T)`` before masking."""
    g = w.group_index()
    q = apply_rope(project(X, w.Wq, w.bq), cos, sin)
    k = apply_rope(project(X, w.Wk, w.bk)[:, g], cos, sin)
    return torch.einsum("bhte,bhse->bhts", q, k) * scale


def naive_absorbed_scores(X, w: AttnWeights, scale: float) -> torch.Tensor:
    """Scores of the absorbed operator with the rotation dropped."""
    g = w.group_index()
    q = project(X, w.Wq, w.bq)
    k = project(X, w.Wk, w.bk)[:, g]
    return torch.einsum("bhte,bhse->bhts", q, k) * scale


def _causal_valid(T, device):
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()


def naive_absorption_error(X, w: AttnWeights, cos, sin, scale: float, causal: bool = True) -> dict:
    """Score and attention-probability error of naive absorption on inputs ``X``."""
    s_ref = rope_scores(X, w, cos, sin, scale).float()
    s_abs = naive_absorbed_scores(X, w, scale).float()
    T = X.shape[1]
    valid = _causal_valid(T, X.device) if causal else torch.ones(T, T, dtype=torch.bool, device=X.device)
    neg = torch.finfo(torch.float32).min
    a_ref = torch.softmax(s_ref.masked_fill(~valid, neg), -1)
    a_abs = torch.softmax(s_abs.masked_fill(~valid, neg), -1)
    diff = (s_ref - s_abs)[..., valid]
    return {
        "score_max_abs_err": float(diff.abs().max()),
        "score_rel_err": float(diff.norm() / s_ref[..., valid].norm()),
        "prob_max_abs_err": float((a_ref - a_abs).abs().max()),
        "prob_total_variation": float(0.5 * (a_ref - a_abs).abs().sum(-1).mean()),
    }


def frequency_decomposed_scores(X, w: AttnWeights, rope_dims: int, theta: torch.Tensor, scale: float,
                                heads: list[int] | None = None, positions: torch.Tensor | None = None,
                                compute_dtype=torch.float64) -> torch.Tensor:
    """Exact absorbed RoPE scores, built from materialized ``d x d`` operators.

    ``theta`` holds the ``rope_dims // 2`` inverse frequencies. Biases are
    carried exactly (the query and key biases rotate with the projections).
    Returns ``(B, len(heads), T, T)`` scores before masking.
    """
    B, T, d = X.shape
    heads = list(range(w.H)) if heads is None else heads
    g = w.group_index()
    Xc = X.to(compute_dtype)
    pos = torch.arange(T, device=X.device, dtype=compute_dtype) if positions is None else positions.to(compute_dtype)
    delta = pos[:, None] - pos[None, :]  # m - n
    half = rope_dims // 2
    wc = w.to(dtype=compute_dtype, device=X.device)
    theta = theta.to(device=X.device)
    out = []
    one = torch.ones(B, T, 1, dtype=compute_dtype, device=X.device)
    Xa = torch.cat([Xc, one], dim=-1)  # affine trick: biases become an extra input coordinate
    for h in heads:
        A = wc.Wq[h]
        Bk = wc.Wk[g[h]]
        if wc.bq is not None:
            A = torch.cat([A, wc.bq[h][None]], 0)
        else:
            A = torch.cat([A, A.new_zeros(1, A.shape[1])], 0)
        if wc.bk is not None:
            Bk = torch.cat([Bk, wc.bk[g[h]][None]], 0)
        else:
            Bk = torch.cat([Bk, Bk.new_zeros(1, Bk.shape[1])], 0)
        # unrotated part
        P = A[:, rope_dims:] @ Bk[:, rope_dims:].T
        s = torch.einsum("btd,de,bse->bts", Xa, P, Xa)
        for j in range(half):
            jj = j + half
            C = torch.outer(A[:, j], Bk[:, j]) + torch.outer(A[:, jj], Bk[:, jj])
            S = torch.outer(A[:, j], Bk[:, jj]) - torch.outer(A[:, jj], Bk[:, j])
            XC = torch.einsum("btd,de,bse->bts", Xa, C, Xa)
            XS = torch.einsum("btd,de,bse->bts", Xa, S, Xa)
            ang = theta[j].to(compute_dtype) * delta
            s = s + torch.cos(ang) * XC + torch.sin(ang) * XS
        out.append(s)
    return torch.stack(out, 1) * scale


def inv_freq(rope_dims: int, base: float) -> torch.Tensor:
    return 1.0 / (base ** (torch.arange(0, rope_dims, 2, dtype=torch.float64) / rope_dims))


def rope_exact_cost(d: int, H: int, dh: int, rope_dims: int) -> dict:
    """Parameters per block of the exact absorbed form, with and without RoPE."""
    plain = 2 * H * d * d
    rope = H * (rope_dims + (1 if rope_dims < dh else 0)) * d * d + H * d * d  # score side + value side
    return {"exact_no_rope": plain, "exact_with_rope": rope, "ratio": rope / plain}


def rotated_energy_share(w: AttnWeights, rope_dims: int) -> dict:
    """Share of each head's absorbed score operator that passes through rotated dimensions.

    ``Wq Wk^T = Wq[:, :r] Wk[:, :r]^T + Wq[:, r:] Wk[:, r:]^T``. Only the second
    term can be absorbed into a single position-independent operator, so the
    first term's share of the Frobenius energy measures how much of the score
    RoPE controls. A single absorbed operator is exact only if this share is 0.
    """
    g = w.group_index()
    shares = []
    for h in range(w.H):
        A, B = w.Wq[h].double(), w.Wk[g[h]].double()
        rot = A[:, :rope_dims] @ B[:, :rope_dims].T
        full = A @ B.T
        shares.append(float((rot.norm() / full.norm()) ** 2) if full.norm() > 0 else 0.0)
    return {"mean": sum(shares) / len(shares), "min": min(shares), "max": max(shares)}
