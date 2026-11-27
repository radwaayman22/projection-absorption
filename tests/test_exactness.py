"""The hooks reproduce each model, and the exact absorbed form matches it."""

import pytest
import torch
from conftest import ALL, NON_ROPE, ROPE, hidden

from projabs import AttentionPatch, RopeNotAbsorbable, fit_compact, find_attention_sites
from projabs.attention import AbsorbedOperators


def _dev(model, batch, mode, **kw):
    with torch.no_grad():
        base = hidden(model(**batch))
        with AttentionPatch(model, mode, **kw):
            out = hidden(model(**batch))
    keep = batch["attention_mask"].bool()[..., None]
    return float(((out - base).abs() * keep).max()), float(base.abs().max())


@pytest.mark.parametrize("key", ALL)
def test_reference_reproduces_model(tiny, batch, key):
    err, scale = _dev(tiny(key), batch, "reference")
    assert err <= 1e-5 * max(1.0, scale)


@pytest.mark.parametrize("key", NON_ROPE)
def test_exact_form_matches(tiny, batch, key):
    err, scale = _dev(tiny(key), batch, "exact")
    assert err <= 1e-5 * max(1.0, scale)


@pytest.mark.parametrize("key", NON_ROPE)
def test_value_bias_is_needed(tiny, batch, key):
    err, _ = _dev(tiny(key), batch, "exact_no_value_bias")
    assert err > 1e-4


@pytest.mark.parametrize("key", NON_ROPE)
def test_query_bias_is_needed(tiny, batch, key):
    err, _ = _dev(tiny(key), batch, "exact_no_query_bias")
    assert err > 1e-5


@pytest.mark.parametrize("key", NON_ROPE)
def test_key_bias_is_inert_without_rope(tiny, batch, key):
    err, scale = _dev(tiny(key), batch, "reference_no_key_bias")
    assert err <= 1e-5 * max(1.0, scale)


@pytest.mark.parametrize("key", ["pythia-160m", "qwen2.5-0.5b"])
def test_key_bias_matters_under_rope(tiny, batch, key):
    # RoPE rotates the key bias, so the row-constant argument of Section 3.2.1 no longer applies
    err, _ = _dev(tiny(key), batch, "reference_no_key_bias")
    assert err > 1e-5


@pytest.mark.parametrize("key", sorted(ROPE))
def test_rope_blocks_refuse_absorption(tiny, key):
    with pytest.raises(RopeNotAbsorbable):
        AttentionPatch(tiny(key), "exact").apply()


@pytest.mark.parametrize("key", sorted(ROPE))
def test_naive_rope_absorption_is_not_exact(tiny, batch, key):
    err, _ = _dev(tiny(key), batch, "exact", rope_policy="drop")
    assert err > 1e-4


@pytest.mark.parametrize("key", NON_ROPE)
def test_full_rank_compact_equals_exact(tiny, batch, key):
    m = tiny(key)
    d = find_attention_sites(m)[0].hidden_size
    err, scale = _dev(m, batch, "compact", compact=fit_compact(m, rank=d))
    assert err <= 1e-4 * max(1.0, scale)


@pytest.mark.parametrize("key", ["bert-base-uncased", "gpt2"])
def test_float16_exactness(tiny, batch, key):
    m = tiny(key)
    m16 = type(m)(m.config).to(torch.float16).eval()
    m16.load_state_dict({k: v.half() for k, v in m.state_dict().items()})
    err, scale = _dev(m16, batch, "exact")
    assert err <= 5e-3 * max(1.0, scale)


def test_exact_form_size_is_H_over_2():
    from projabs.extract import AttnWeights

    H, d, dh = 12, 96, 8
    w = AttnWeights(torch.randn(H, d, dh), torch.randn(H, d, dh), torch.randn(H, d, dh), torch.randn(H, dh, d),
                    None, None, None, None)
    ops = AbsorbedOperators(w)
    assert ops.Mq.numel() + ops.Mo.numel() == H // 2 * w.num_params()
