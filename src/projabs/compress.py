"""Baselines and combinations: magnitude pruning and post-training weight quantization.

Quantization is simulated ("fake quantization"): weights are rounded to the
target grid and stored back in floating point, which gives the accuracy of the
quantized model on any hardware. Storage is computed from the format, not from
the simulated tensors:

* INT8: symmetric, per output channel, one fp16 scale per channel.
* INT4 (NF4): the 16-level NormalFloat code of QLoRA (Dettmers et al., 2023),
  absmax scaling per group of 64 consecutive weights, one fp16 scale per group.

Pruning is unstructured magnitude pruning, per matrix, without retraining.
Sparse storage assumes a one-bit-per-position mask plus the surviving values.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

NF4_CODE = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0,
])

_SKIP = ("embed", "lm_head", "classifier", "pooler", "score", "wte", "wpe", "pre_classifier", "predictions",
         "qa_outputs", "shared", "word_embeddings")


def quantize_int8(W: torch.Tensor) -> torch.Tensor:
    """Symmetric per-row INT8 (rows = output channels of an nn.Linear weight)."""
    Wf = W.float()
    scale = Wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    scale = scale.half().float()
    return (torch.round(Wf / scale).clamp(-127, 127) * scale).to(W.dtype)


def quantize_nf4(W: torch.Tensor, group: int = 64) -> torch.Tensor:
    """NF4 with absmax scaling over groups of ``group`` consecutive weights."""
    Wf = W.float().reshape(-1)
    n = Wf.numel()
    pad = (-n) % group
    if pad:
        Wf = torch.cat([Wf, Wf.new_zeros(pad)])
    G = Wf.view(-1, group)
    absmax = G.abs().amax(dim=1, keepdim=True).clamp_min(1e-12).half().float()
    x = G / absmax
    code = NF4_CODE.to(x.device)
    idx = torch.bucketize(x, (code[1:] + code[:-1]) / 2)
    q = code[idx] * absmax
    return q.reshape(-1)[:n].view_as(W).to(W.dtype)


def magnitude_prune_(W: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Zero the ``sparsity`` fraction of smallest-magnitude entries, in place."""
    if sparsity <= 0:
        return W
    k = int(round(sparsity * W.numel()))
    if k == 0:
        return W
    thr = W.detach().abs().flatten().float().kthvalue(k).values
    W.data.masked_fill_(W.detach().abs().float() <= thr, 0)
    return W


def _target_matrices(model: nn.Module, extra: list[nn.Module] = ()):
    """(name, parameter) for every 2-D weight of the transformer stack, plus compact blocks."""
    out = []
    for name, m in model.named_modules():
        if any(t in name.lower() for t in _SKIP):
            continue
        is_lin = isinstance(m, nn.Linear) or type(m).__name__ == "Conv1D"
        if is_lin:
            out.append((name + ".weight", m.weight, type(m).__name__ == "Conv1D"))
    for i, blk in enumerate(extra):
        for n, p in blk.named_parameters():
            if p.dim() >= 2:
                out.append((f"compact{i}.{n}", p, False))
    return out


@dataclass
class StorageReport:
    total_params: int
    nonzero_params: int
    dense_fp16_bytes: int
    stored_bytes: int
    scheme: str

    def as_dict(self):
        return self.__dict__.copy()


@torch.no_grad()
def apply_pipeline(model: nn.Module, compact_blocks: dict | None = None, prune: float = 0.0,
                   quant: str | None = None, skip_names: set[str] | None = None) -> list[str]:
    """Prune and/or quantize in place: the stack's linear weights and the compact operators.

    When ``compact_blocks`` is given, the replaced attention projections of the
    original model are left untouched (they are no longer used); pass their
    names in ``skip_names`` (see :func:`replaced_weight_names`).
    """
    extra = list(compact_blocks.values()) if compact_blocks else []
    skip = skip_names or set()
    touched = []
    for name, W, conv1d in _target_matrices(model, extra):
        if name in skip or W.numel() == 0:  # rank-0 compact blocks have empty correction matrices
            continue
        if prune > 0:
            magnitude_prune_(W, prune)
        if quant == "int8":
            # per output channel: rows of nn.Linear weights, columns of GPT-2 Conv1D weights
            W.copy_(quantize_int8(W.T).T if conv1d else quantize_int8(W))
        elif quant == "nf4":
            W.copy_(quantize_nf4(W))
        elif quant not in (None, "none"):
            raise ValueError(quant)
        touched.append(name)
    return touched


def replaced_weight_names(model: nn.Module) -> set[str]:
    """Names of the attention projection weights that the compact form replaces."""
    from .extract import find_attention_sites

    names = set()
    mods = dict(model.named_modules())
    inv = {id(m): n for n, m in mods.items()}
    for s in find_attention_sites(model):
        a = s.attn
        cand = []
        for attr in ("query", "key", "value", "q_lin", "k_lin", "v_lin", "out_lin", "dense", "c_attn", "c_proj",
                     "query_key_value", "q_proj", "k_proj", "v_proj", "o_proj"):
            if hasattr(a, attr) and isinstance(getattr(a, attr), nn.Module):
                cand.append(getattr(a, attr))
        cand.append(s.out_proj)
        for m in cand:
            if id(m) in inv:
                names.add(inv[id(m)] + ".weight")
    return names


@torch.no_grad()
def storage(model: nn.Module, compact_blocks: dict | None = None, quant: str | None = None,
            sparse: bool = False) -> StorageReport:
    """Deployed parameter count and bytes.

    With ``compact_blocks``, the replaced projection weights and biases are
    subtracted and the compact operators added. Quantization applies to the
    stack's matrices; everything else (embeddings, norms, biases, heads) is
    counted at fp16.
    """
    extra = list(compact_blocks.values()) if compact_blocks else []
    replaced = replaced_weight_names(model) if compact_blocks else set()
    params = dict(model.named_parameters())
    seen: set[int] = set()
    total = nonzero = 0
    stored_bits = 0.0
    tm = _target_matrices(model, [])
    target = {n for n, _, _ in tm} - replaced
    conv = {n for n, _, c in tm if c}
    for n, p in params.items():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if compact_blocks and (n in replaced or (n.endswith(".bias") and n[:-5] + ".weight" in replaced)):
            continue
        total += p.numel()
        nz = int((p != 0).sum())
        nonzero += nz
        stored_bits += _bits(p, nz, quant if n in target else None, sparse and n in target, n in conv)
    for blk in extra:
        for _, p in blk.named_parameters():
            total += p.numel()
            nz = int((p != 0).sum())
            nonzero += nz
            stored_bits += _bits(p, nz, quant if p.dim() >= 2 else None, sparse and p.dim() >= 2)
    scheme = (quant or "fp16") + ("+sparse" if sparse else "")
    return StorageReport(total, nonzero, total * 2, int(stored_bits // 8), scheme)


def _bits(p: torch.Tensor, nonzero: int, quant: str | None, sparse: bool, conv1d: bool = False) -> float:
    n = p.numel()
    if quant == "int8":
        channels = (p.shape[1] if conv1d else p.shape[0]) if p.dim() >= 2 else 1
        per, overhead = 8, 16 * channels
    elif quant == "nf4":
        per, overhead = 4, 16 * -(-n // 64)
    else:
        per, overhead = 16, 0
    if sparse:
        return nonzero * per + n + overhead  # values + 1-bit mask
    return n * per + overhead
