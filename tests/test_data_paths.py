"""The data paths that normally read from the Hub, exercised with local stand-ins."""

import pytest
import torch
from datasets import Dataset, DatasetDict
from transformers import BertTokenizerFast

from projabs import AttentionPatch, glue
from projabs.lm import join_and_tokenize, perplexity
from projabs.utils import load_model, load_tokenizer, sample_batch

WORDS = ["the", "a", "cat", "dog", "sat", "on", "mat", "is", "not", "good", "bad", "film", "was", "very", "it"]


@pytest.fixture(scope="module")
def tok_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tok")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
    (d / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(vocab_file=str(d / "vocab.txt")).save_pretrained(d)
    return d


def _glue_like(task):
    (k1, k2), n, val = glue.TASKS[task]
    rows = {"idx": list(range(6)), k1: ["the cat sat on the mat"] * 3 + ["it was a very bad film"] * 3}
    if k2:
        rows[k2] = ["a dog is not good"] * 6
    rows["label"] = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0] if n == 1 else [i % n for i in range(6)]
    ds = Dataset.from_dict(rows)
    return DatasetDict({"train": ds, val: ds})


@pytest.mark.parametrize("task", list(glue.TASKS))
def test_tokenize_task_and_evaluate(task, tok_dir):
    tok = load_tokenizer(str(tok_dir))
    train, val = glue.tokenize_task(_glue_like(task), task, tok, max_length=16, max_eval=4)
    assert "labels" in train.column_names and "idx" not in train.column_names and len(val) == 4
    _, n, _ = glue.TASKS[task]
    m = load_model("bert-base-uncased", head="seq-cls", num_labels=n, offline=True)
    with AttentionPatch(m, "exact"):
        res = glue.evaluate(m, task, val, pad_id=tok.pad_token_id, batch_size=3)
    assert "score" in res


def test_sample_batch_and_lm_tokenization(tok_dir):
    b = sample_batch(str(tok_dir), offline=False, max_length=12)
    assert b["input_ids"].shape[0] == 8 and b["attention_mask"].shape == b["input_ids"].shape
    tok = load_tokenizer(str(tok_dir))
    ids = join_and_tokenize(["the cat sat", "", "on the mat"] * 30, tok, max_tokens=50)
    assert ids.numel() == 50
    m = load_model("gpt2", head="causal-lm", offline=True)
    assert perplexity(m, ids.clamp(max=499), window=20, stride=10)["tokens"] == 49


def test_saved_model_reloads(tmp_path):
    m = load_model("roberta-base", head="seq-cls", num_labels=3, offline=True)
    m.save_pretrained(tmp_path)
    r = load_model(str(tmp_path), head="seq-cls")
    ids = torch.randint(5, 500, (1, 7))
    with torch.no_grad():
        assert torch.allclose(m(input_ids=ids).logits, r(input_ids=ids).logits, atol=1e-6)
