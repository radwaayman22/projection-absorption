"""Locate the attention blocks of a Hugging Face model and read their projections.

All weights are returned in the convention of the paper: for head ``h``,
``q_h = x @ Wq[h] + bq[h]`` with ``Wq[h]`` of shape ``(d, d_h)``, and the block
output is ``sum_h ctx_h @ Wo[h] + bo`` with ``Wo[h]`` the ``(d_h, d)`` row block
of the output projection. Key and value tensors have one entry per key/value
group (``G`` of them); query head ``h`` reads group ``h // (H // G)``.

Supported families: BERT, RoBERTa, DistilBERT, ALBERT, GPT-2, BLOOM, GPT-NeoX
(Pythia), and Llama-style decoders (Llama, Qwen2, SmolLM, Mistral, ...).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class AttnWeights:
    Wq: torch.Tensor  # (H, d, dh)
    Wk: torch.Tensor  # (G, d, dh)
    Wv: torch.Tensor  # (G, d, dh)
    Wo: torch.Tensor  # (H, dh, d)
    bq: torch.Tensor | None  # (H, dh)
    bk: torch.Tensor | None  # (G, dh)
    bv: torch.Tensor | None  # (G, dh)
    bo: torch.Tensor | None  # (d,)

    @property
    def H(self) -> int:
        return self.Wq.shape[0]

    @property
    def G(self) -> int:
        return self.Wk.shape[0]

    @property
    def d(self) -> int:
        return self.Wq.shape[1]

    @property
    def dh(self) -> int:
        return self.Wq.shape[2]

    def group_index(self) -> torch.Tensor:
        return torch.arange(self.H, device=self.Wq.device) // (self.H // self.G)

    def to(self, dtype=None, device=None) -> "AttnWeights":
        def c(t):
            return None if t is None else t.to(device=device, dtype=dtype)
        return AttnWeights(*(c(getattr(self, f)) for f in ("Wq", "Wk", "Wv", "Wo", "bq", "bk", "bv", "bo")))

    def num_params(self) -> int:
        return sum(t.numel() for t in (self.Wq, self.Wk, self.Wv, self.Wo, self.bq, self.bk, self.bv, self.bo)
                   if t is not None)


@dataclass
class AttentionSite:
    """One self-attention block of a model, and how to hook it.

    ``attn`` is the module whose input is the block input ``X``; ``out_proj`` is
    the module whose output is the block output before the residual connection
    (``sum_h A_h V_h Wo_h + bo``).
    """

    name: str
    family: str
    attn: nn.Module
    out_proj: nn.Module
    num_heads: int
    num_kv_heads: int
    head_dim: int
    hidden_size: int
    scale: float
    causal: bool
    position: str  # "none" | "alibi" | "rope"
    rope_dims: int = 0

    def weights(self) -> AttnWeights:
        return _READERS[self.family](self)


# ----------------------------------------------------------------------------- readers

def _lin_heads(lin: nn.Linear, n: int, dh: int):
    """nn.Linear(d -> n*dh) as (n, d, dh) weight and (n, dh) bias."""
    W = lin.weight.detach().view(n, dh, -1).transpose(1, 2)
    b = None if lin.bias is None else lin.bias.detach().view(n, dh)
    return W, b


def _lin_out(lin: nn.Linear, H: int, dh: int):
    """nn.Linear(H*dh -> d) as (H, dh, d) row blocks of W^T, plus bias."""
    Wo = lin.weight.detach().t().reshape(H, dh, -1)
    bo = None if lin.bias is None else lin.bias.detach()
    return Wo, bo


def _read_separate(q, k, v, o, s: AttentionSite) -> AttnWeights:
    Wq, bq = _lin_heads(q, s.num_heads, s.head_dim)
    Wk, bk = _lin_heads(k, s.num_kv_heads, s.head_dim)
    Wv, bv = _lin_heads(v, s.num_kv_heads, s.head_dim)
    Wo, bo = _lin_out(o, s.num_heads, s.head_dim)
    return AttnWeights(Wq, Wk, Wv, Wo, bq, bk, bv, bo)


def _read_bert(s):
    a = s.attn
    return _read_separate(a.query, a.key, a.value, s.out_proj, s)


def _read_distilbert(s):
    a = s.attn
    return _read_separate(a.q_lin, a.k_lin, a.v_lin, a.out_lin, s)


def _read_albert(s):
    a = s.attn
    return _read_separate(a.query, a.key, a.value, a.dense, s)


def _read_llama(s):
    a = s.attn
    return _read_separate(a.q_proj, a.k_proj, a.v_proj, a.o_proj, s)


def _read_gpt2(s):
    a = s.attn
    H, dh, d = s.num_heads, s.head_dim, s.hidden_size
    W = a.c_attn.weight.detach()  # Conv1D: (d, 3d), y = x W + b
    b = a.c_attn.bias.detach()

    def part(i):
        Wi = W[:, i * d:(i + 1) * d].reshape(d, H, dh).permute(1, 0, 2)
        bi = b[i * d:(i + 1) * d].reshape(H, dh)
        return Wi, bi

    (Wq, bq), (Wk, bk), (Wv, bv) = part(0), part(1), part(2)
    Wo = a.c_proj.weight.detach().reshape(H, dh, d)
    bo = a.c_proj.bias.detach()
    return AttnWeights(Wq, Wk, Wv, Wo, bq, bk, bv, bo)


def _read_fused_per_head(s, fused: nn.Linear, dense: nn.Linear):
    """BLOOM and GPT-NeoX: output features laid out as (head, {q,k,v}, dh)."""
    H, dh = s.num_heads, s.head_dim
    W = fused.weight.detach().view(H, 3, dh, -1)
    Wq, Wk, Wv = (W[:, i].transpose(1, 2) for i in range(3))
    if fused.bias is not None:
        b = fused.bias.detach().view(H, 3, dh)
        bq, bk, bv = b[:, 0], b[:, 1], b[:, 2]
    else:
        bq = bk = bv = None
    Wo, bo = _lin_out(dense, H, dh)
    return AttnWeights(Wq, Wk, Wv, Wo, bq, bk, bv, bo)


def _read_bloom(s):
    if getattr(s.attn, "pretraining_tp", 1) > 1 and getattr(s.attn, "slow_but_exact", False):
        raise NotImplementedError("BLOOM with pretraining_tp>1 and slow_but_exact is not supported")
    return _read_fused_per_head(s, s.attn.query_key_value, s.attn.dense)


def _read_neox(s):
    return _read_fused_per_head(s, s.attn.query_key_value, s.attn.dense)


_READERS = {
    "bert": _read_bert,
    "distilbert": _read_distilbert,
    "albert": _read_albert,
    "gpt2": _read_gpt2,
    "bloom": _read_bloom,
    "neox": _read_neox,
    "llama": _read_llama,
}


# ----------------------------------------------------------------------------- discovery

def find_attention_sites(model: nn.Module) -> list[AttentionSite]:
    """All self-attention blocks of ``model``, in execution order.

    Weight-shared blocks (ALBERT) appear once; their hooks fire on every reuse.
    Cross-attention blocks are skipped.
    """
    sites: list[AttentionSite] = []
    for name, m in model.named_modules():
        cls = type(m).__name__
        cfg = getattr(m, "config", None)
        if cls in ("BertSelfAttention", "RobertaSelfAttention"):
            parent = model.get_submodule(name.rsplit(".", 1)[0])
            dh = m.attention_head_size
            sites.append(AttentionSite(name, "bert", m, parent.output.dense, m.num_attention_heads,
                                       m.num_attention_heads, dh, m.query.in_features, float(m.scaling),
                                       bool(getattr(m, "is_causal", False)), "none"))
        elif cls == "DistilBertSelfAttention":
            sites.append(AttentionSite(name, "distilbert", m, m.out_lin, m.n_heads, m.n_heads,
                                       m.attention_head_size, m.dim, float(m.scaling), False, "none"))
        elif cls == "AlbertAttention":
            sites.append(AttentionSite(name, "albert", m, m.dense, m.num_attention_heads, m.num_attention_heads,
                                       m.attention_head_size, m.hidden_size, float(m.scaling), False, "none"))
        elif cls == "GPT2Attention":
            if m.is_cross_attention:
                continue
            scale = 1.0
            if m.scale_attn_weights:
                scale /= m.head_dim ** 0.5
            if m.scale_attn_by_inverse_layer_idx:
                scale /= float(m.layer_idx + 1)
            if getattr(m, "reorder_and_upcast_attn", False):
                pass  # numerically different kernel, same function
            sites.append(AttentionSite(name, "gpt2", m, m.c_proj, m.num_heads, m.num_heads, m.head_dim,
                                       m.embed_dim, scale, True, "none"))
        elif cls == "BloomAttention":
            sites.append(AttentionSite(name, "bloom", m, m.dense, m.num_heads, m.num_heads, m.head_dim,
                                       m.hidden_size, float(m.inv_norm_factor), True, "alibi"))
        elif cls == "GPTNeoXAttention":
            H = cfg.num_attention_heads
            sites.append(AttentionSite(name, "neox", m, m.dense, H, H, m.head_size, cfg.hidden_size,
                                       float(m.scaling), True, "rope", int(m.rotary_ndims)))
        elif (cls.endswith("Attention") and all(hasattr(m, a) for a in ("q_proj", "k_proj", "v_proj", "o_proj"))
              and cfg is not None and hasattr(cfg, "num_key_value_heads")):
            H = cfg.num_attention_heads
            G = cfg.num_key_value_heads or H
            dh = m.head_dim
            sites.append(AttentionSite(name, "llama", m, m.o_proj, H, G, dh, cfg.hidden_size, float(m.scaling),
                                       True, "rope", dh))
    return sites
