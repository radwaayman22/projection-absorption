"""The compact absorbed form (Section 3.3 of the paper).

For each block, the ``H`` absorbed operators of one side (score or
value-output) are replaced by their mean plus a rank-``r`` correction in a
basis shared by the heads::

    Mhat_h = Mbar + U S_h U^T,   S_h = U^T (M_h - Mbar) U,

where ``U`` holds the top-``r`` right singular vectors of the stacked residuals
``[M_1 - Mbar; ...; M_H - Mbar]``. The fit is closed form and uses no data.

The query bias of the exact form, ``bq_t[h] = Wk[g(h)] bq[h]``, is kept exactly
(``H*d`` values). The manuscript's per-head scalar "logit bias" is not used:
a constant added to every score of a head cancels in the softmax.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from .attention import softmax
from .extract import AttnWeights


@dataclass
class SideFit:
    """Fit of one side (``"q"`` or ``"o"``) of one block."""

    mean: torch.Tensor  # (d, d)
    basis: torch.Tensor  # (d, r)
    coef: torch.Tensor  # (H, r, r)
    eigenvalues: torch.Tensor  # squared singular values of the stacked residual, descending (d,)
    head_residual_energy: torch.Tensor  # ||M_h - Mbar||_F^2, (H,)
    head_error: torch.Tensor  # ||M_h - Mhat_h||_F^2 = ||R_h - P R_h P||_F^2, (H,)
    head_one_sided_error: torch.Tensor = None  # ||R_h - R_h P||_F^2, (H,)

    @property
    def rank(self) -> int:
        return self.basis.shape[1]

    def captured_energy(self) -> float:
        """Fraction of stacked residual energy in the top-r right singular subspace."""
        tot = float(self.eigenvalues.sum())
        return float(self.eigenvalues[: self.rank].sum()) / tot if tot > 0 else 1.0

    def achieved_energy(self) -> float:
        """Fraction of residual energy reproduced by the two-sided correction ``U S_h U^T``."""
        tot = float(self.head_residual_energy.sum())
        return 1.0 - float(self.head_error.sum()) / tot if tot > 0 else 1.0

    def tail(self) -> float:
        """``eps^2 = sum_{i>r} sigma_i^2``, the one-sided term of Proposition 3.2."""
        return float(self.eigenvalues[self.rank:].sum())

    def bound_report(self) -> dict:
        """Check Proposition 3.2 on this fit.

        With ``P = U U^T``, ``R_h - P R_h P = R_h (I - P) + (I - P) R_h P`` and the two terms are
        orthogonal, so

            sum_h ||M_h - Mhat_h||^2 = eps^2 + delta^2,
            eps^2   = sum_h ||R_h (I - P)||^2 = sum_{i>r} sigma_i^2,
            delta^2 = sum_h ||(I - P) R_h P||^2.

        ``eps^2`` is the smallest error any shared rank-r right basis can give (Eckart-Young).
        """
        tail = self.tail()
        total = float(self.head_error.sum())
        one = float(self.head_one_sided_error.sum()) if self.head_one_sided_error is not None else float("nan")
        tol = 1e-6 * max(1.0, float(self.head_residual_energy.sum()))
        return {
            "eps2_tail": tail,
            "sum_one_sided": one,
            "delta2_left": total - one,
            "total_error": total,
            "max_head_error": float(self.head_error.max()),
            "tail_identity_holds": bool(abs(one - tail) <= tol),
            "total_at_least_tail": bool(total + tol >= tail),
        }


def _head_ops(w: AttnWeights, side: str, cd, device):
    wc = w.to(dtype=cd, device=device)
    g = wc.group_index()
    if side == "q":
        return lambda h: wc.Wq[h] @ wc.Wk[g[h]].T
    return lambda h: wc.Wv[g[h]] @ wc.Wo[h]


def fit_operators(op, H: int, d: int, rank: int, compute_dtype=torch.float64, device=None,
                  dtype=torch.float32) -> SideFit:
    """Closed-form fit of ``H`` operators ``op(h)`` (each ``d x d``), streaming over heads."""
    mean = torch.zeros(d, d, dtype=compute_dtype, device=device)
    for h in range(H):
        mean += op(h)
    mean /= H
    gram = torch.zeros(d, d, dtype=compute_dtype, device=device)
    res_energy = torch.zeros(H, dtype=compute_dtype)
    for h in range(H):
        R = op(h) - mean
        gram += R.T @ R
        res_energy[h] = float((R * R).sum())
    evals, evecs = torch.linalg.eigh(gram)
    order = torch.argsort(evals, descending=True)
    evals = evals[order].clamp_min(0)
    evecs = evecs[:, order]
    r = min(rank, d)
    U = evecs[:, :r]
    S = torch.zeros(H, r, r, dtype=compute_dtype, device=device)
    err = torch.zeros(H, dtype=compute_dtype)
    one = torch.zeros(H, dtype=compute_dtype)
    for h in range(H):
        R = op(h) - mean
        RU = R @ U
        S[h] = U.T @ RU
        # ||R - U S U^T||^2 = ||R||^2 - ||S||^2, because U S U^T is the orthogonal projection P R P
        err[h] = max(float(res_energy[h]) - float((S[h] * S[h]).sum()), 0.0)
        # ||R - R P||^2 = ||R||^2 - ||R U||^2
        one[h] = max(float(res_energy[h]) - float((RU * RU).sum()), 0.0)
    return SideFit(mean.to(dtype), U.to(dtype), S.to(dtype), evals.cpu(), res_energy, err, one)


def fit_side(w: AttnWeights, side: str, rank: int, compute_dtype=torch.float64, device=None,
             dtype=torch.float32) -> SideFit:
    """Closed-form fit of one side, streaming over heads (``O(d^2)`` memory)."""
    return fit_operators(_head_ops(w, side, compute_dtype, device), w.H, w.d, rank, compute_dtype, device, dtype)


class CompactAttention(nn.Module):
    """Deployable compact block. Forward follows Section 3.3.4 step by step."""

    def __init__(self, q: SideFit, o: SideFit, bq_t: torch.Tensor | None, bo_t: torch.Tensor | None,
                 scale: float, num_heads: int):
        super().__init__()
        p = lambda t: None if t is None else nn.Parameter(t.detach().clone(), requires_grad=False)  # noqa: E731
        self.Mq = p(q.mean)
        self.Uq = p(q.basis)
        self.Sq = p(q.coef)
        self.Mo = p(o.mean)
        self.Uo = p(o.basis)
        self.So = p(o.coef)
        self.bq = p(bq_t)
        self.bo = p(bo_t)
        self.scale = scale
        self.num_heads = num_heads
        self.rank = q.rank
        self.fit_q, self.fit_o = q, o  # diagnostics (not parameters)

    @classmethod
    def fit(cls, w: AttnWeights, rank: int, scale: float, compute_dtype=torch.float64, device=None,
            dtype=torch.float32) -> "CompactAttention":
        q = fit_side(w, "q", rank, compute_dtype, device, dtype)
        o = fit_side(w, "o", rank, compute_dtype, device, dtype)
        wc = w.to(dtype=compute_dtype, device=device)
        g = wc.group_index()
        bq_t = None if wc.bq is None else torch.einsum("hfe,he->hf", wc.Wk[g], wc.bq).to(dtype)
        bo_t = None
        if wc.bo is not None or wc.bv is not None:
            bo_t = torch.zeros(wc.d, dtype=compute_dtype, device=wc.Wq.device)
            if wc.bo is not None:
                bo_t = bo_t + wc.bo
            if wc.bv is not None:
                bo_t = bo_t + torch.einsum("hef,he->f", wc.Wo, wc.bv[g])
            bo_t = bo_t.to(dtype)
        return cls(q, o, bq_t, bo_t, scale, w.H)

    @classmethod
    def random(cls, d: int, H: int, rank: int, scale: float, q_bias: bool = True, out_bias: bool = True,
               dtype=torch.float32, device=None) -> "CompactAttention":
        """A block with random operators of the right shapes (for latency benchmarks only)."""
        def side():
            U = torch.linalg.qr(torch.randn(d, max(rank, 1), device=device))[0][:, :rank]
            return SideFit(torch.randn(d, d, device=device) / d, U, torch.randn(H, rank, rank, device=device),
                           torch.zeros(d), torch.zeros(H), torch.zeros(H))
        q, o = side(), side()
        blk = cls(q, o, torch.randn(H, d, device=device) if q_bias else None,
                  torch.randn(d, device=device) if out_bias else None, scale, H)
        return blk.to(dtype)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def cache_values_per_token(self) -> int:
        """Values cached per token per layer when decoding: ``X``, ``X Uq``, ``X Uo`` and,
        with a query bias, the ``H`` column-bias terms ``X bq_h``."""
        return self.Mq.shape[0] + 2 * self.rank + (self.num_heads if self.bq is not None else 0)

    # -- incremental decoding -------------------------------------------------------
    def init_cache(self, X: torch.Tensor) -> dict:
        dt = X.dtype
        cache = {"X": X, "Zq": X @ self.Uq.to(dt), "Zo": X @ self.Uo.to(dt)}
        if self.bq is not None:
            cache["cb"] = torch.einsum("btd,hd->bht", X, self.bq.to(dt))
        return cache

    def decode_step(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        """One new token ``x`` (``(B, 1, d)``) attending to the cache and itself (causal)."""
        dt = x.dtype
        c = lambda t: t.to(dt)  # noqa: E731
        cache["X"] = torch.cat([cache["X"], x], 1)
        zq, zo = x @ c(self.Uq), x @ c(self.Uo)
        cache["Zq"] = torch.cat([cache["Zq"], zq], 1)
        cache["Zo"] = torch.cat([cache["Zo"], zo], 1)
        X = cache["X"]
        s = ((x @ c(self.Mq)) @ X.transpose(1, 2))[:, None]  # (B, 1, 1, T)
        if self.rank > 0:
            y = torch.einsum("btr,hrs->bhts", zq, c(self.Sq))
            s = s + torch.einsum("bhts,bus->bhtu", y, cache["Zq"])
        if self.bq is not None:
            cb = torch.einsum("btd,hd->bht", x, c(self.bq))
            cache["cb"] = torch.cat([cache["cb"], cb], 2)
            s = s + cache["cb"][:, :, None, :]
        A = softmax(s.float() * self.scale, dt)
        out = (A.sum(1) @ X) @ c(self.Mo)
        if self.rank > 0:
            yo = torch.einsum("bhts,bsr->bhtr", A, cache["Zo"])
            out = out + torch.einsum("bhtr,hrq->btq", yo, c(self.So)) @ c(self.Uo).T
        if self.bo is not None:
            out = out + c(self.bo)
        return out

    def forward(self, X: torch.Tensor, mask=None, extra=None, return_probs: bool = False):
        dt = X.dtype
        c = lambda t: t.to(dt)  # noqa: E731
        base = (X @ c(self.Mq)) @ X.transpose(1, 2)  # (B, T, T), shared by all heads
        s = base[:, None]
        if self.rank > 0:
            Zq = X @ c(self.Uq)  # (B, T, r)
            Y = torch.einsum("btr,hrs->bhts", Zq, c(self.Sq))
            s = s + torch.einsum("bhts,bus->bhtu", Y, Zq)
        if self.bq is not None:
            s = s + torch.einsum("bud,hd->bhu", X, c(self.bq))[:, :, None, :]
        s = s.float() * self.scale
        if extra is not None:
            s = s + extra
        if mask is not None:
            s = s + mask
        A = softmax(s, dt)
        out = (A.sum(1) @ X) @ c(self.Mo)  # (sum_h A_h) X Mbar_o
        if self.rank > 0:
            Zo = X @ c(self.Uo)
            Yo = torch.einsum("bhts,bsr->bhtr", A, Zo)
            out = out + torch.einsum("bhtr,hrq->btq", Yo, c(self.So)) @ c(self.Uo).T
        if self.bo is not None:
            out = out + c(self.bo)
        return (out, A) if return_probs else out


@dataclass
class CompactReport:
    rank: int
    layers: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        import statistics as st
        k = ["q_captured", "o_captured", "q_achieved", "o_achieved"]
        out = {key: st.mean(L[key] for L in self.layers) for key in k}
        out["prop32_holds_all_layers"] = all(L["q_bound"]["tail_identity_holds"]
                                             and L["o_bound"]["tail_identity_holds"] for L in self.layers)
        out["rank"] = self.rank
        return out


def layer_diagnostics(c: CompactAttention) -> dict:
    return {
        "q_captured": c.fit_q.captured_energy(),
        "o_captured": c.fit_o.captured_energy(),
        "q_achieved": c.fit_q.achieved_energy(),
        "o_achieved": c.fit_o.achieved_energy(),
        "q_bound": c.fit_q.bound_report(),
        "o_bound": c.fit_o.bound_report(),
    }
