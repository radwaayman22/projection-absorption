import math

import numpy as np
import pytest
import torch

from projabs import rope
from projabs.bench import OriginalBlock, benchmark_block
from projabs.compress import NF4_CODE, apply_pipeline, magnitude_prune_, quantize_int8, quantize_nf4, storage
from projabs.extract import find_attention_sites
from projabs.patch import InputRecorder, fit_compact


@pytest.mark.parametrize("key", ["pythia-160m", "qwen2.5-0.5b", "smollm-135m"])
def test_frequency_decomposition_is_exact(tiny, key):
    m = tiny(key)
    ids = torch.randint(5, 500, (1, 9))
    with InputRecorder(m) as rec, torch.no_grad():
        m(input_ids=ids)
    r = rec.records[0]
    s, w = r["site"], r["site"].weights()
    cos, sin = r["rope"]
    ref = rope.rope_scores(r["X"].double(), w.to(torch.float64), cos.double(), sin.double(), s.scale)
    base = m.config.rope_parameters["rope_theta"]
    fd = rope.frequency_decomposed_scores(r["X"], w, s.rope_dims, rope.inv_freq(s.rope_dims, base), s.scale)
    assert float((ref - fd).abs().max()) < 1e-6
    naive = rope.naive_absorption_error(r["X"], w, cos, sin, s.scale)
    assert naive["score_rel_err"] > 0.01


def test_quantizers():
    torch.manual_seed(0)
    W = torch.randn(32, 128)
    q8 = quantize_int8(W)
    step = W.abs().amax(1, keepdim=True) / 127
    assert torch.all((q8 - W).abs() <= step * 0.5 + 1e-3)
    q4 = quantize_nf4(W)
    g = W.reshape(-1, 64)
    absmax = g.abs().amax(1, keepdim=True).half().float()
    levels = (q4.reshape(-1, 64) / absmax)
    assert torch.all(torch.isclose(levels[..., None], NF4_CODE, atol=1e-5).any(-1))


def test_pruning_sparsity():
    W = torch.randn(50, 40)
    magnitude_prune_(W, 0.3)
    assert abs(float((W == 0).float().mean()) - 0.3) < 0.01


def test_storage_accounting(tiny):
    import copy

    m = copy.deepcopy(tiny("bert-base-uncased"))
    dense = storage(m)
    assert dense.stored_bytes == dense.dense_fp16_bytes == 2 * m.num_parameters()
    blocks = fit_compact(m, 4)
    comp = storage(m, blocks)
    d = find_attention_sites(m)[0].hidden_size
    H = find_attention_sites(m)[0].num_heads
    L = len(blocks)
    removed = L * (4 * d * d + 4 * d)
    added = L * (2 * d * d + 2 * d * 4 + 2 * H * 16 + H * d + d)
    assert comp.total_params == m.num_parameters() - removed + added
    apply_pipeline(m, blocks, prune=0.3, quant="int8")
    s = storage(m, blocks, quant="int8", sparse=True)
    assert s.nonzero_params < comp.total_params and s.stored_bytes < comp.stored_bytes


@pytest.mark.parametrize("G", [4, 2])
def test_original_block_decode(G):
    torch.manual_seed(0)
    b = OriginalBlock(32, 4, G, 8).eval()
    X = torch.randn(2, 7, 32)
    full = b(X, "eager", causal=True)
    c = b.init_cache(X[:, :-1])
    assert torch.allclose(b.decode_step(X[:, -1:], c, "eager")[:, 0], full[:, -1], atol=1e-5)
    assert torch.allclose(b(X, "sdpa", True), full, atol=1e-5)


def test_benchmark_runs():
    rows = benchmark_block(32, 4, 4, 8, r=4, T=16, warmup=1, runs=2)
    rows += benchmark_block(32, 4, 4, 8, r=4, T=16, mode="decode", warmup=1, runs=2)
    assert len(rows) == 6 and all(math.isfinite(r["median_ms"]) for r in rows)
    dec = {r["impl"]: r["cache_bytes"] for r in rows if r["mode"] == "decode"}
    assert dec["compact"] == 16 * (32 + 2 * 4 + 4) * 4  # batch 1, T 16, fp32: X, X Uq, X Uo, X bq_h
    assert dec["original-sdpa"] == 16 * (2 * 32) * 4
    assert np.isfinite(rope.rope_exact_cost(64, 4, 16, 16)["ratio"])
