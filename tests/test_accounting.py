import pytest
import torch
import transformers as tf
from torch.utils.flop_counter import FlopCounterMode

from projabs import accounting, registry
from projabs.attention import AbsorbedOperators, absorbed_attention
from projabs.compact import CompactAttention
from projabs.extract import find_attention_sites

# Parameter counts of the released checkpoints (millions), as listed on their model cards.
PUBLISHED_M = {"bert-base-uncased": 109.5, "bert-large-uncased": 335.1, "roberta-base": 124.6,
               "roberta-large": 355.4, "distilbert-base-uncased": 66.4, "albert-base-v2": 11.7,
               "albert-large-v2": 17.7, "gpt2": 124.4, "gpt2-medium": 354.8, "gpt2-large": 774.0,
               "gpt2-xl": 1557.6, "t5-small": 60.5, "t5-base": 222.9, "t5-large": 737.7, "pythia-160m": 162.3,
               "bloom-560m": 559.2, "qwen2.5-0.5b": 494.0, "llama-3.2-1b": 1235.8, "smollm-135m": 134.5}

BASE = {"BertModel": "BertModel", "GPT2LMHeadModel": "GPT2Model", "BloomForCausalLM": "BloomModel",
        "LlamaForCausalLM": "LlamaModel", "Qwen2ForCausalLM": "Qwen2Model", "GPTNeoXForCausalLM": "GPTNeoXModel",
        "DistilBertModel": "DistilBertModel", "RobertaModel": "RobertaModel", "T5ForConditionalGeneration": "T5Model"}


@pytest.mark.parametrize("key", sorted(PUBLISHED_M))
def test_total_params_match_release(key):
    p = accounting.profile(key)
    assert abs(p.total_params / 1e6 - PUBLISHED_M[key]) / PUBLISHED_M[key] < 0.005


@pytest.mark.parametrize("key", ["bert-base-uncased", "roberta-base", "distilbert-base-uncased", "gpt2",
                                 "bloom-560m", "pythia-160m", "qwen2.5-0.5b", "smollm-135m", "t5-small"])
def test_original_flops_match_counter(key):
    spec = registry.get(key)
    cfg = registry.tiny_config(key)
    cfg._attn_implementation = "eager"
    B = BASE[spec.lm_cls]
    kw = {"add_pooling_layer": False} if B in ("BertModel", "RobertaModel") else {}
    m = getattr(tf, B)(cfg, **kw).eval()
    T = 20
    ids = torch.randint(5, 500, (1, T))
    inp = {"input_ids": ids}
    if B == "T5Model":
        inp["decoder_input_ids"] = ids
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(**inp)
    prof = accounting.profile(key, model=getattr(tf, spec.lm_cls)(cfg))
    assert fc.get_total_flops() == accounting.report(key, T=T, prof=prof).flops_original


@pytest.mark.parametrize("r", [0, 4])
def test_compact_and_exact_flops_match_counter(r):
    cfg = registry.tiny_config("bert-base-uncased")
    m = tf.BertModel(cfg).eval()
    s = find_attention_sites(m)[0]
    b = accounting.profile("bert-base-uncased", model=m).blocks[0]
    T = 17
    X = torch.randn(1, T, s.hidden_size)
    c = CompactAttention.fit(s.weights(), r, s.scale)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        c(X)
    assert fc.get_total_flops() == accounting.compact_attn_flops(b, T, r)
    ops = AbsorbedOperators(s.weights())
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        absorbed_attention(X, ops, s.scale)
    assert fc.get_total_flops() == accounting.exact_attn_flops(b, T)


def test_lemma_3_1_ratio():
    rows = {r["model"]: r for r in accounting.exact_cost_table()}
    assert rows["bert-base-uncased"]["ratio"] == 6.0
    assert rows["bert-large-uncased"]["ratio"] == 8.0
    assert rows["gpt2-xl"]["ratio"] == 12.5


def test_compact_param_formula_matches_module():
    cfg = registry.tiny_config("gpt2")
    m = tf.GPT2Model(cfg)
    s = find_attention_sites(m)[0]
    b = accounting.profile("gpt2", model=tf.GPT2LMHeadModel(cfg)).blocks[0]
    for r in (0, 3, 8):
        assert CompactAttention.fit(s.weights(), r, s.scale).num_params() == accounting.compact_params(b, r)


def test_envelope_sign():
    assert accounting.report("gpt2").envelope_holds
    assert not accounting.report("llama-3.2-1b").envelope_holds
