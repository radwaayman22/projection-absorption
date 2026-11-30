import pytest
import torch

from projabs.attention import additive_mask, reference_attention
from projabs.patch import AttentionPatch, InputRecorder
from projabs.rope_hybrid import CompactHybridRope, HybridRopeOperators, hybrid_counts, hybrid_rope_attention

ROPE = ["pythia-160m", "qwen2.5-0.5b", "llama-3.2-1b", "smollm-135m"]


def _record(m, batch):
    with InputRecorder(m) as rec, torch.no_grad():
        m(**batch)
    return rec


@pytest.mark.parametrize("key", ROPE)
def test_hybrid_form_is_exact(tiny, key, batch):
    m = tiny(key)
    rec = _record(m, batch)
    keep = batch["attention_mask"].bool()[..., None]
    for r in rec.records:
        s, X, Y = r["site"], r["X"], r["Y"]
        w = s.weights()
        mask = additive_mask(rec.padding, X.shape[1], s.causal, X.device, X.shape[0])
        ops = HybridRopeOperators(w, s.rope_dims, dtype=torch.float64)
        out = hybrid_rope_attention(X.double(), ops, s.scale, tuple(t.double() for t in r["rope"]), mask.double())
        assert float(((out - Y.double()).abs() * keep).max()) < 1e-5


@pytest.mark.parametrize("key", ROPE)
def test_key_bias_matters_only_in_rotated_dims(tiny, key, batch):
    # the unrotated key bias is inert; the hybrid form drops it and stays exact (checked above).
    m = tiny(key)
    r = _record(m, batch).records[0]
    w = r["site"].weights()
    if w.bk is None:
        pytest.skip("no key bias")
    rho = r["site"].rope_dims
    w2 = w.to(torch.float64)
    w2.bk = w2.bk.clone()
    w2.bk[:, rho:] = 0
    X = r["X"].double()
    mask = additive_mask(None, X.shape[1], True, X.device, X.shape[0]).double()
    rp = tuple(t.double() for t in r["rope"])
    a = reference_attention(X, w.to(torch.float64), r["site"].scale, mask, None, rp)
    b = reference_attention(X, w2, r["site"].scale, mask, None, rp)
    assert float((a - b).abs().max()) < 1e-9


@pytest.mark.parametrize("key", ROPE)
def test_compact_hybrid_full_rank_is_exact_and_counts_match(tiny, key, batch):
    m = tiny(key)
    r = _record(m, batch).records[0]
    s, X = r["site"], r["X"].double()
    w = s.weights()
    mask = additive_mask(None, X.shape[1], True, X.device, X.shape[0]).double()
    rp = tuple(t.double() for t in r["rope"])
    ref = reference_attention(X, w.to(torch.float64), s.scale, mask, None, rp)
    full = CompactHybridRope.fit(w, s.rope_dims, s.hidden_size, s.scale, dtype=torch.float64)
    assert float((full(X, rp, mask) - ref).abs().max()) < 1e-6
    c = CompactHybridRope.fit(w, s.rope_dims, 4, s.scale)
    n = hybrid_counts(w.d, w.H, w.G, w.dh, s.rope_dims, 4, w.bq is not None, w.bk is not None,
                      w.bv is not None, w.bo is not None)
    assert c.num_params() == n.compact_params


@pytest.mark.parametrize("key", ROPE)
def test_patch_hybrid_policy(tiny, key, batch):
    m = tiny(key)
    with torch.no_grad():
        ref = m(**batch)
        with AttentionPatch(m, "exact", rope_policy="hybrid"):
            out = m(**batch)
    h = lambda o: o.last_hidden_state if getattr(o, "last_hidden_state", None) is not None else o.logits  # noqa: E731
    keep = batch["attention_mask"].bool()[..., None]
    assert float(((h(out) - h(ref)).abs() * keep).max()) < 1e-3
