import copy

import numpy as np
import pytest
import torch
from scipy import stats

from projabs import AttentionPatch, fit_compact
from projabs import glue
from projabs.lm import perplexity
from projabs.utils import load_model


def test_metrics_against_scipy():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.where(rng.random(200) < 0.8, y, 1 - y)
    m = glue.compute_metrics("cola", p, y)
    phi = np.corrcoef(p, y)[0, 1]
    assert abs(m["mcc"] - phi) < 1e-9
    f = glue.compute_metrics("mrpc", p, y)
    tp = ((p == 1) & (y == 1)).sum()
    prec, rec = tp / (p == 1).sum(), tp / (y == 1).sum()
    assert abs(f["f1"] - 2 * prec * rec / (prec + rec)) < 1e-9
    a, b = rng.random(50), rng.random(50)
    s = glue.compute_metrics("stsb", a, b)
    assert abs(s["pearson"] - stats.pearsonr(a, b)[0]) < 1e-9


@pytest.mark.parametrize("task", ["sst2", "stsb", "mnli"])
def test_finetune_and_evaluate_with_patch(task, tmp_path):
    _, n, _ = glue.TASKS[task]
    m = load_model("bert-base-uncased", head="seq-cls", num_labels=n, offline=True)
    tr, ev = glue.synthetic_task(task, vocab=500, n_train=16, n_eval=12)
    info = glue.finetune(m, tr, str(tmp_path), glue.TrainConfig(epochs=1, batch_size=8, lr=1e-3))
    assert info["train_seconds"] > 0
    m.eval()
    base = glue.predict(m, ev)
    with AttentionPatch(m, "exact"):
        ex = glue.predict(m, ev)
    if n == 1:
        assert np.allclose(base[0], ex[0], atol=1e-4)
    else:
        assert (base[0] == ex[0]).all()
    with AttentionPatch(m, "compact", compact=fit_compact(m, 4)):
        res = glue.evaluate(m, task, ev)
    assert "score" in res


def test_lora_merge_and_student(tmp_path):
    m = load_model("bert-base-uncased", head="seq-cls", num_labels=2, offline=True)
    pm = glue.lora_wrap(m, "bert", r=4)
    tr, ev = glue.synthetic_task("rte", vocab=500, n_train=16, n_eval=8)
    glue.finetune(pm, tr, str(tmp_path / "lora"), glue.TrainConfig(epochs=1, batch_size=8, lr=1e-3))
    merged = pm.merge_and_unload()
    assert merged.num_parameters() == m.num_parameters()
    teacher = load_model("bert-base-uncased", head="seq-cls", num_labels=2, offline=True, tiny_layers=4)
    student, keep = glue.make_student(teacher, 2)
    assert keep == [0, 3] and student.config.num_hidden_layers == 2
    glue.finetune(student, tr, str(tmp_path / "kd"), glue.TrainConfig(epochs=1, batch_size=8),
                  compute_loss=glue.distill_loss(teacher.eval()))


def test_perplexity_and_patch():
    m = load_model("gpt2", head="causal-lm", offline=True)
    ids = torch.randint(5, 500, (100,))
    a = perplexity(m, ids, window=40, stride=20)
    with AttentionPatch(m, "exact"):
        b = perplexity(m, ids, window=40, stride=20)
    assert a["tokens"] == 99 and abs(a["ppl"] - b["ppl"]) / a["ppl"] < 1e-4
    m2 = copy.deepcopy(m)
    with AttentionPatch(m2, "compact", compact=fit_compact(m2, 0)):
        c = perplexity(m2, ids, window=40, stride=20)
    assert np.isfinite(c["ppl"])
