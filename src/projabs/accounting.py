"""Parameter, FLOP and KV-cache accounting (Sections 3.2.2, 3.3.4 and 3.6).

Everything is derived from the instantiated architecture, not typed by hand:
the model is built on the ``meta`` device from its configuration (no weights
are allocated), parameters are counted from its modules, and FLOPs are derived
from the shapes of the linear layers. ``tests/test_accounting.py`` checks the
FLOP formulas against ``torch.utils.flop_counter.FlopCounterMode`` on real
forward passes.

Protocol (Section 3.6): forward pass, batch 1, sequence length ``T``, a
multiply-accumulate counts as 2 FLOPs, all blocks counted (encoder, decoder and
cross-attention for T5), embeddings, normalisation, softmax and the LM head
excluded.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import transformers as tf
from torch import nn

from . import registry
from .extract import find_attention_sites

_EXCLUDE = ("lm_head", "pooler", "classifier", "predictions", "embed", "pre_classifier", "vocab", "score",
            "qa_outputs", "sop_classifier")


@dataclass
class Block:
    """One attention block use pattern."""

    kind: str  # "self" | "cross"
    d: int
    H: int
    G: int
    dh: int
    q_bias: bool
    out_bias: bool  # bo or bv present
    proj_params: int  # stored parameters of W_Q, W_K, W_V, W_O and their biases
    uses: int = 1  # forward uses per pass (ALBERT shares one block across depth)
    causal: bool = False


@dataclass
class Profile:
    key: str
    total_params: int
    blocks: list[Block]
    other_linear_weights_per_pass: int  # FFN etc. weights applied per token, times uses
    decoder_self_blocks: int  # blocks that keep a KV cache when generating

    @property
    def attn_proj_params(self) -> int:
        return sum(b.proj_params for b in self.blocks)


def _is_linear(m):
    return isinstance(m, nn.Linear) or type(m).__name__ == "Conv1D"


def _weight_numel(m):
    return m.weight.numel()


def build_meta(key: str, config=None) -> nn.Module:
    spec = registry.get(key)
    cfg = config or spec.config()
    cls = getattr(tf, spec.lm_cls)
    with torch.device("meta"):
        return cls(cfg)


def profile(key: str, config=None, model: nn.Module | None = None) -> Profile:
    """Structure of a checkpoint, from its configuration (meta device)."""
    model = model if model is not None else build_meta(key, config)
    cfg = model.config
    total = model.num_parameters()
    blocks: list[Block] = []
    attn_module_ids: set[int] = set()
    albert_uses = cfg.num_hidden_layers // max(getattr(cfg, "num_hidden_groups", 1), 1) \
        if type(cfg).__name__ == "AlbertConfig" else 1

    t5_like = type(cfg).__name__ in ("T5Config", "MT5Config")
    if t5_like:
        for name, m in model.named_modules():
            if type(m).__name__ == "T5Attention":
                cross = "EncDecAttention" in name
                d, H, dh = m.d_model, m.n_heads, m.key_value_proj_dim
                mods = [m.q, m.k, m.v, m.o]
                attn_module_ids.update(id(x) for x in mods)
                blocks.append(Block("cross" if cross else "self", d, H, H, dh, False, False,
                                    sum(p.numel() for x in mods for p in x.parameters()),
                                    causal=(m.is_decoder and not cross)))
    else:
        for s in find_attention_sites(model):
            a = s.attn
            if s.family == "bert":
                mods = [a.query, a.key, a.value, s.out_proj]
            elif s.family == "distilbert":
                mods = [a.q_lin, a.k_lin, a.v_lin, a.out_lin]
            elif s.family == "albert":
                mods = [a.query, a.key, a.value, a.dense]
            elif s.family == "gpt2":
                mods = [a.c_attn, a.c_proj]
            elif s.family in ("bloom", "neox"):
                mods = [a.query_key_value, a.dense]
            else:
                mods = [a.q_proj, a.k_proj, a.v_proj, a.o_proj]
            attn_module_ids.update(id(x) for x in mods)
            q_bias, out_bias = _bias_flags(s, a)
            blocks.append(Block("self", s.hidden_size, s.num_heads, s.num_kv_heads, s.head_dim, q_bias, out_bias,
                                sum(p.numel() for x in mods for p in x.parameters()),
                                uses=albert_uses if s.family == "albert" else 1, causal=s.causal))

    other = 0
    for name, m in model.named_modules():
        if not _is_linear(m) or id(m) in attn_module_ids:
            continue
        if any(t in name.lower() for t in _EXCLUDE):
            continue
        uses = albert_uses if "albert_layer_groups" in name else 1
        other += _weight_numel(m) * uses
    dec_self = sum(b.uses for b in blocks if b.kind == "self" and b.causal)
    return Profile(key, total, blocks, other, dec_self)


def _bias_flags(site, a) -> tuple[bool, bool]:
    fam = site.family
    if fam == "bert":
        return a.query.bias is not None, (a.value.bias is not None or site.out_proj.bias is not None)
    if fam == "distilbert":
        return a.q_lin.bias is not None, (a.v_lin.bias is not None or a.out_lin.bias is not None)
    if fam == "albert":
        return a.query.bias is not None, (a.value.bias is not None or a.dense.bias is not None)
    if fam == "gpt2":
        return True, True
    if fam in ("bloom", "neox"):
        return a.query_key_value.bias is not None, (a.query_key_value.bias is not None or a.dense.bias is not None)
    return a.q_proj.bias is not None, (a.v_proj.bias is not None or a.o_proj.bias is not None)


# ----------------------------------------------------------------------------- per-block formulas

def exact_params(b: Block) -> int:
    """Lemma 3.1: ``2 H d^2`` operators, plus the surviving biases."""
    return 2 * b.H * b.d * b.d + (b.H * b.d if b.q_bias else 0) + (b.d if b.out_bias else 0)


def compact_params(b: Block, r: int) -> int:
    """``2 d^2 + 2 d r + 2 H r^2`` (Section 3.3.1), plus the surviving biases."""
    return 2 * b.d * b.d + 2 * b.d * r + 2 * b.H * r * r + (b.H * b.d if b.q_bias else 0) + (b.d if b.out_bias else 0)


def original_attn_flops(b: Block, T: int) -> int:
    proj = 2 * T * b.d * (2 * b.H * b.dh + 2 * b.G * b.dh)
    core = 2 * 2 * b.H * T * T * b.dh
    return proj + core


def exact_attn_flops(b: Block, T: int) -> int:
    """Matmul FLOPs of :func:`projabs.attention.absorbed_attention`."""
    f = 2 * b.H * T * b.d * b.d  # X Mq_h
    f += 2 * b.H * T * T * b.d  # (X Mq_h) X^T
    f += 2 * b.H * T * T * b.d  # A_h X
    f += 2 * b.H * T * b.d * b.d  # (A_h X) Mo_h
    return f


def compact_attn_flops(b: Block, T: int, r: int) -> int:
    """Matmul FLOPs of :meth:`projabs.compact.CompactAttention.forward`."""
    d, H = b.d, b.H
    f = 2 * T * d * d + 2 * T * T * d  # shared score base
    f += 2 * T * T * d + 2 * T * d * d  # (sum_h A_h) X Mbar_o
    if r > 0:
        f += 3 * 2 * T * d * r  # X Uq, X Uo, (.) Uo^T
        f += 2 * 2 * H * T * r * r  # Zq S_h, Yo S_h
        f += 2 * 2 * H * T * T * r  # corrections on both sides
    if b.q_bias:
        f += 2 * T * d * H  # column bias X bq_h
    return f


# ----------------------------------------------------------------------------- model-level report

@dataclass
class Report:
    key: str
    family: str
    T: int
    r: int
    total_params: int
    attn_proj_params: int
    exact_params: int
    compact_params: int
    param_reduction: float  # compact vs original, fraction of total
    exact_param_growth: float  # exact form vs original, ratio of total
    flops_original: int
    flops_compact: int
    flops_reduction: float
    attn_flops_reduction: float
    kv_original_bytes: int | None
    kv_exact_bytes: int | None
    kv_compact_bytes: int | None
    envelope_holds: bool  # compact cache smaller than the original KV cache (Eq. 30, as implemented)

    def row(self) -> dict:
        return asdict(self)


def report(key: str, T: int = 512, r: int = 8, kv_T: int = 2048, kv_batch: int = 1, bytes_per_value: int = 2,
           config=None, prof: Profile | None = None) -> Report:
    p = prof or profile(key, config)
    spec = registry.get(key)
    lin = 2 * T * p.other_linear_weights_per_pass
    f_orig_attn = sum(original_attn_flops(b, T) * b.uses for b in p.blocks)
    f_comp_attn = sum(compact_attn_flops(b, T, r) * b.uses for b in p.blocks)
    ex = sum(exact_params(b) for b in p.blocks)
    co = sum(compact_params(b, r) for b in p.blocks)
    total_c = p.total_params - p.attn_proj_params + co
    total_e = p.total_params - p.attn_proj_params + ex
    kv_o = kv_e = kv_c = None
    dec = [b for b in p.blocks if b.kind == "self" and b.causal]
    if dec:
        per_tok_o = sum(2 * b.G * b.dh * b.uses for b in dec)
        per_tok_e = sum((b.d + (b.H if b.q_bias else 0)) * b.uses for b in dec)
        per_tok_c = sum((b.d + 2 * r + (b.H if b.q_bias else 0)) * b.uses for b in dec)
        k = kv_T * kv_batch * bytes_per_value
        kv_o, kv_e, kv_c = per_tok_o * k, per_tok_e * k, per_tok_c * k
    b0 = p.blocks[0]
    return Report(
        key=key, family=spec.family, T=T, r=r,
        total_params=p.total_params, attn_proj_params=p.attn_proj_params,
        exact_params=total_e, compact_params=total_c,
        param_reduction=1 - total_c / p.total_params,
        exact_param_growth=total_e / p.total_params,
        flops_original=lin + f_orig_attn, flops_compact=lin + f_comp_attn,
        flops_reduction=1 - (lin + f_comp_attn) / (lin + f_orig_attn),
        attn_flops_reduction=1 - f_comp_attn / f_orig_attn,
        kv_original_bytes=kv_o, kv_exact_bytes=kv_e, kv_compact_bytes=kv_c,
        envelope_holds=2 * b0.G * b0.dh > b0.d + 2 * r + (b0.H if b0.q_bias else 0),
    )


def exact_cost_table(keys=("bert-base-uncased", "bert-large-uncased", "gpt2-xl")) -> list[dict]:
    """Table 9 of the paper: projection parameters per block, original vs exact absorbed."""
    rows = []
    for k in keys:
        b = profile(k).blocks[0]
        orig_w = 2 * b.d * b.H * b.dh + 2 * b.d * b.G * b.dh
        rows.append({"model": k, "d": b.d, "H": b.H, "original_weights": orig_w,
                     "exact_absorbed_weights": 2 * b.H * b.d * b.d,
                     "ratio": 2 * b.H * b.d * b.d / orig_w})
    return rows
