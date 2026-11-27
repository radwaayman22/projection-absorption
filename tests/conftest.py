import pytest
import torch

from projabs.utils import load_model

ALL = ["bert-base-uncased", "roberta-base", "distilbert-base-uncased", "albert-base-v2", "gpt2", "bloom-560m",
       "pythia-160m", "qwen2.5-0.5b", "llama-3.2-1b", "smollm-135m"]
ROPE = {"pythia-160m", "qwen2.5-0.5b", "llama-3.2-1b", "smollm-135m"}
NON_ROPE = [k for k in ALL if k not in ROPE]


@pytest.fixture(scope="session")
def tiny():
    cache = {}

    def get(key, head="base", **kw):
        k = (key, head, tuple(sorted(kw.items())))
        if k not in cache:
            cache[k] = load_model(key, head=head, offline=True, **kw)
        return cache[k]

    return get


@pytest.fixture
def batch():
    torch.manual_seed(0)
    ids = torch.randint(5, 500, (2, 11))
    am = torch.ones_like(ids)
    am[1, 8:] = 0
    return {"input_ids": ids, "attention_mask": am}


def hidden(out):
    h = getattr(out, "last_hidden_state", None)
    return h if h is not None else out.logits
