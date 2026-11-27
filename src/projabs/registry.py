"""Checkpoints studied in the paper, with their published configurations.

Each entry records the Hugging Face Hub id and the configuration of the released
checkpoint. The configuration is reproduced here so that parameter, FLOP and
cache counts can be computed offline (by instantiating the architecture on the
``meta`` device), and so that randomly initialised copies of the real
architectures can be built for tests. When the Hub is reachable,
:func:`hub_config` fetches the released configuration instead, and
``scripts/run_accounting.py --check-hub`` compares the two.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import transformers as tf


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hub_id: str
    family: str
    kind: str  # "encoder" | "decoder" | "encoder-decoder"
    position: str  # "learned" | "alibi" | "rope" | "relative-bucket"
    config_cls: Callable[..., tf.PretrainedConfig]
    config_kwargs: dict[str, Any] = field(default_factory=dict)
    lm_cls: str = "AutoModel"  # class used for counting the released checkpoint
    gated: bool = False

    def config(self, **overrides) -> tf.PretrainedConfig:
        kw = dict(self.config_kwargs)
        kw.update(overrides)
        return self.config_cls(**kw)


_BERT_LARGE = dict(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096)
_ROBERTA = dict(vocab_size=50265, max_position_embeddings=514, type_vocab_size=1, pad_token_id=1, bos_token_id=0,
                eos_token_id=2, layer_norm_eps=1e-5)

REGISTRY: dict[str, ModelSpec] = {}


def _add(spec: ModelSpec) -> None:
    REGISTRY[spec.key] = spec


_add(ModelSpec("bert-base-uncased", "google-bert/bert-base-uncased", "BERT", "encoder", "learned", tf.BertConfig, {},
               "BertModel"))
_add(ModelSpec("bert-large-uncased", "google-bert/bert-large-uncased", "BERT", "encoder", "learned", tf.BertConfig,
               _BERT_LARGE, "BertModel"))
_add(ModelSpec("roberta-base", "FacebookAI/roberta-base", "RoBERTa", "encoder", "learned", tf.RobertaConfig, _ROBERTA,
               "RobertaModel"))
_add(ModelSpec("roberta-large", "FacebookAI/roberta-large", "RoBERTa", "encoder", "learned", tf.RobertaConfig,
               {**_ROBERTA, **_BERT_LARGE}, "RobertaModel"))
_add(ModelSpec("distilbert-base-uncased", "distilbert/distilbert-base-uncased", "DistilBERT", "encoder", "learned",
               tf.DistilBertConfig, {}, "DistilBertModel"))
_add(ModelSpec("albert-base-v2", "albert/albert-base-v2", "ALBERT", "encoder", "learned", tf.AlbertConfig,
               dict(vocab_size=30000, embedding_size=128, hidden_size=768, num_hidden_layers=12,
                    num_attention_heads=12, intermediate_size=3072, hidden_act="gelu_new",
                    hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0), "AlbertModel"))
_add(ModelSpec("albert-large-v2", "albert/albert-large-v2", "ALBERT", "encoder", "learned", tf.AlbertConfig,
               dict(vocab_size=30000, embedding_size=128, hidden_size=1024, num_hidden_layers=24,
                    num_attention_heads=16, intermediate_size=4096, hidden_act="gelu_new",
                    hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0), "AlbertModel"))
_add(ModelSpec("gpt2", "openai-community/gpt2", "GPT-2", "decoder", "learned", tf.GPT2Config, {}, "GPT2LMHeadModel"))
_add(ModelSpec("gpt2-medium", "openai-community/gpt2-medium", "GPT-2", "decoder", "learned", tf.GPT2Config,
               dict(n_embd=1024, n_layer=24, n_head=16), "GPT2LMHeadModel"))
_add(ModelSpec("gpt2-large", "openai-community/gpt2-large", "GPT-2", "decoder", "learned", tf.GPT2Config,
               dict(n_embd=1280, n_layer=36, n_head=20), "GPT2LMHeadModel"))
_add(ModelSpec("gpt2-xl", "openai-community/gpt2-xl", "GPT-2", "decoder", "learned", tf.GPT2Config,
               dict(n_embd=1600, n_layer=48, n_head=25), "GPT2LMHeadModel"))
_add(ModelSpec("t5-small", "google-t5/t5-small", "T5", "encoder-decoder", "relative-bucket", tf.T5Config,
               dict(d_model=512, d_kv=64, d_ff=2048, num_layers=6, num_heads=8, vocab_size=32128),
               "T5ForConditionalGeneration"))
_add(ModelSpec("t5-base", "google-t5/t5-base", "T5", "encoder-decoder", "relative-bucket", tf.T5Config,
               dict(d_model=768, d_kv=64, d_ff=3072, num_layers=12, num_heads=12, vocab_size=32128),
               "T5ForConditionalGeneration"))
_add(ModelSpec("t5-large", "google-t5/t5-large", "T5", "encoder-decoder", "relative-bucket", tf.T5Config,
               dict(d_model=1024, d_kv=64, d_ff=4096, num_layers=24, num_heads=16, vocab_size=32128),
               "T5ForConditionalGeneration"))
_add(ModelSpec("pythia-160m", "EleutherAI/pythia-160m", "Pythia", "decoder", "rope", tf.GPTNeoXConfig,
               dict(vocab_size=50304, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
                    intermediate_size=3072, max_position_embeddings=2048, use_parallel_residual=True,
                    tie_word_embeddings=False,
                    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25}),
               "GPTNeoXForCausalLM"))
_add(ModelSpec("bloom-560m", "bigscience/bloom-560m", "BLOOM", "decoder", "alibi", tf.BloomConfig,
               dict(vocab_size=250880, hidden_size=1024, n_layer=24, n_head=16), "BloomForCausalLM"))
_add(ModelSpec("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B", "Qwen2.5", "decoder", "rope", tf.Qwen2Config,
               dict(vocab_size=151936, hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                    num_attention_heads=14, num_key_value_heads=2, max_position_embeddings=32768,
                    tie_word_embeddings=True, rope_parameters={"rope_type": "default", "rope_theta": 1000000.0}),
               "Qwen2ForCausalLM"))
_add(ModelSpec("llama-3.2-1b", "meta-llama/Llama-3.2-1B", "Llama-3.2", "decoder", "rope", tf.LlamaConfig,
               dict(vocab_size=128256, hidden_size=2048, intermediate_size=8192, num_hidden_layers=16,
                    num_attention_heads=32, num_key_value_heads=8, head_dim=64, max_position_embeddings=131072,
                    tie_word_embeddings=True, rope_parameters={"rope_type": "default", "rope_theta": 500000.0}),
               "LlamaForCausalLM", gated=True))
_add(ModelSpec("smollm-135m", "HuggingFaceTB/SmolLM-135M", "SmolLM", "decoder", "rope", tf.LlamaConfig,
               dict(vocab_size=49152, hidden_size=576, intermediate_size=1536, num_hidden_layers=30,
                    num_attention_heads=9, num_key_value_heads=3, max_position_embeddings=2048,
                    tie_word_embeddings=True, rope_parameters={"rope_type": "default", "rope_theta": 10000.0}),
               "LlamaForCausalLM"))


def get(key: str) -> ModelSpec:
    if key in REGISTRY:
        return REGISTRY[key]
    for spec in REGISTRY.values():
        if spec.hub_id == key:
            return spec
    raise KeyError(f"unknown model {key!r}; known: {', '.join(REGISTRY)}")


def hub_config(key: str) -> tf.PretrainedConfig:
    """The released configuration, fetched from the Hub (needs network access)."""
    return tf.AutoConfig.from_pretrained(get(key).hub_id)


def tiny_config(key: str, layers: int = 2, hidden: int | None = None) -> tf.PretrainedConfig:
    """A small configuration of the same architecture, for tests and offline smoke runs.

    Head dimension, head count ratio (H/G), biases, positional scheme and module
    classes are those of the real checkpoint; only width, depth and vocabulary
    shrink.
    """
    spec = get(key)
    cfg = spec.config()
    n_heads = _heads(cfg)
    n_kv = getattr(cfg, "num_key_value_heads", None) or n_heads
    ratio = n_heads // n_kv
    heads = max(ratio * 2, 4) if ratio > 1 else 4
    kv = heads // ratio
    head_dim = 16
    d = hidden or heads * head_dim
    over: dict[str, Any] = {}
    name = type(cfg).__name__
    if name in ("BertConfig", "RobertaConfig"):
        over = dict(hidden_size=d, num_hidden_layers=layers, num_attention_heads=heads, intermediate_size=2 * d,
                    vocab_size=512, max_position_embeddings=130)
    elif name == "DistilBertConfig":
        over = dict(dim=d, n_layers=layers, n_heads=heads, hidden_dim=2 * d, vocab_size=512,
                    max_position_embeddings=130)
    elif name == "AlbertConfig":
        over = dict(hidden_size=d, embedding_size=32, num_hidden_layers=layers, num_attention_heads=heads,
                    intermediate_size=2 * d, vocab_size=512, max_position_embeddings=130)
    elif name == "GPT2Config":
        over = dict(n_embd=d, n_layer=layers, n_head=heads, vocab_size=512, n_positions=130)
    elif name == "T5Config":
        over = dict(d_model=d, d_kv=head_dim, d_ff=2 * d, num_layers=layers, num_heads=heads, vocab_size=512)
    elif name == "GPTNeoXConfig":
        over = dict(hidden_size=d, num_hidden_layers=layers, num_attention_heads=heads, intermediate_size=2 * d,
                    vocab_size=512, max_position_embeddings=256)
    elif name == "BloomConfig":
        over = dict(hidden_size=d, n_layer=layers, n_head=heads, vocab_size=512)
    elif name in ("Qwen2Config", "LlamaConfig"):
        over = dict(hidden_size=d, num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv,
                    intermediate_size=2 * d, vocab_size=512, max_position_embeddings=256, head_dim=head_dim)
    else:  # pragma: no cover
        raise ValueError(name)
    return spec.config(**over)


def _heads(cfg) -> int:
    for a in ("num_attention_heads", "n_head", "n_heads", "num_heads"):
        if getattr(cfg, a, None):
            return int(getattr(cfg, a))
    raise ValueError("no head count in config")
