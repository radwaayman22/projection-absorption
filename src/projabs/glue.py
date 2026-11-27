"""GLUE data, metrics, fine-tuning (full, LoRA, distillation) and evaluation.

Evaluation runs a plain loop over the validation split so that an
:class:`projabs.patch.AttentionPatch` applied around it is active for every batch.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats

TASKS = {
    # task: (text keys, num_labels, validation split)
    "cola": (("sentence", None), 2, "validation"),
    "sst2": (("sentence", None), 2, "validation"),
    "mrpc": (("sentence1", "sentence2"), 2, "validation"),
    "qqp": (("question1", "question2"), 2, "validation"),
    "stsb": (("sentence1", "sentence2"), 1, "validation"),
    "mnli": (("premise", "hypothesis"), 3, "validation_matched"),
    "qnli": (("question", "sentence"), 2, "validation"),
    "rte": (("sentence1", "sentence2"), 2, "validation"),
}


# ----------------------------------------------------------------------------- metrics

def compute_metrics(task: str, preds: np.ndarray, labels: np.ndarray) -> dict:
    """Standard GLUE metrics and the task score used for the GLUE average (in points)."""
    if task == "stsb":
        p = float(stats.pearsonr(preds, labels)[0])
        s = float(stats.spearmanr(preds, labels)[0])
        return {"pearson": p, "spearman": s, "score": 100 * (p + s) / 2}
    acc = float((preds == labels).mean())
    if task == "cola":
        mcc = _mcc(preds, labels)
        return {"mcc": mcc, "accuracy": acc, "score": 100 * mcc}
    if task in ("mrpc", "qqp"):
        f1 = _f1(preds, labels)
        return {"f1": f1, "accuracy": acc, "score": 100 * (f1 + acc) / 2}
    return {"accuracy": acc, "score": 100 * acc}


def _f1(p, y):
    tp = float(((p == 1) & (y == 1)).sum())
    fp = float(((p == 1) & (y == 0)).sum())
    fn = float(((p == 0) & (y == 1)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def _mcc(p, y):
    tp = float(((p == 1) & (y == 1)).sum())
    tn = float(((p == 0) & (y == 0)).sum())
    fp = float(((p == 1) & (y == 0)).sum())
    fn = float(((p == 0) & (y == 1)).sum())
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return 0.0 if den == 0 else (tp * tn - fp * fn) / den


def glue_average(scores: dict[str, float]) -> float:
    return float(np.mean([scores[t] for t in scores]))


# ----------------------------------------------------------------------------- data

def load_task(task: str, tokenizer, max_length: int = 128, max_eval: int | None = None,
              max_train: int | None = None):
    """Tokenised GLUE task from the Hub (``nyu-mll/glue``). Returns (train, validation)."""
    from datasets import load_dataset

    raw = load_dataset("nyu-mll/glue", task)
    return tokenize_task(raw, task, tokenizer, max_length, max_eval, max_train)


def tokenize_task(raw, task: str, tokenizer, max_length: int = 128, max_eval: int | None = None,
                  max_train: int | None = None):
    """Tokenise a GLUE ``DatasetDict`` (columns as on the Hub). Returns (train, validation)."""
    (k1, k2), _, val_split = TASKS[task]

    def tok(batch):
        args = (batch[k1],) if k2 is None else (batch[k1], batch[k2])
        return tokenizer(*args, truncation=True, max_length=max_length)

    train, val = raw["train"], raw[val_split]
    if max_train:
        train = train.select(range(min(max_train, len(train))))
    if max_eval:
        val = val.select(range(min(max_eval, len(val))))
    cols = [c for c in train.column_names if c != "label"]
    train = train.map(tok, batched=True, remove_columns=cols).rename_column("label", "labels")
    val = val.map(tok, batched=True, remove_columns=cols).rename_column("label", "labels")
    return train, val


def synthetic_task(task: str, vocab: int, n_train: int = 64, n_eval: int = 32, length: int = 16, seed: int = 0):
    """Random token data with the task's label space, for offline smoke runs."""
    from datasets import Dataset

    _, n_labels, _ = TASKS[task]
    rng = np.random.default_rng(seed)

    def make(n):
        ids = rng.integers(5, vocab, size=(n, length)).tolist()
        lab = rng.random(n).astype("float32") * 5 if n_labels == 1 else rng.integers(0, n_labels, n)
        return Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * length] * n,
                                  "labels": lab.tolist()})

    return make(n_train), make(n_eval)


def _collate(tokenizer_or_pad_id):
    pad_id = tokenizer_or_pad_id if isinstance(tokenizer_or_pad_id, int) else (tokenizer_or_pad_id.pad_token_id or 0)

    def collate(rows):
        L = max(len(r["input_ids"]) for r in rows)
        ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
        am = torch.zeros(len(rows), L, dtype=torch.long)
        tt = None
        if "token_type_ids" in rows[0]:
            tt = torch.zeros(len(rows), L, dtype=torch.long)
        for i, r in enumerate(rows):
            n = len(r["input_ids"])
            ids[i, :n] = torch.tensor(r["input_ids"])
            am[i, :n] = 1
            if tt is not None:
                tt[i, :n] = torch.tensor(r["token_type_ids"])
        out = {"input_ids": ids, "attention_mask": am}
        if tt is not None:
            out["token_type_ids"] = tt
        out["labels"] = torch.tensor([r["labels"] for r in rows])
        return out

    return collate


# ----------------------------------------------------------------------------- evaluation

@torch.no_grad()
def predict(model, dataset, pad_id: int = 0, batch_size: int = 64, device=None):
    device = device or next(model.parameters()).device
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, collate_fn=_collate(pad_id))
    preds, labels = [], []
    for batch in loader:
        y = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits.float().cpu()
        preds.append(logits.squeeze(-1) if logits.shape[-1] == 1 else logits.argmax(-1))
        labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def evaluate(model, task: str, dataset, pad_id: int = 0, batch_size: int = 64, device=None) -> dict:
    p, y = predict(model, dataset, pad_id, batch_size, device)
    return compute_metrics(task, p, y)


# ----------------------------------------------------------------------------- training

@dataclass
class TrainConfig:
    lr: float = 2e-5
    epochs: float = 3.0
    batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06  # passed as warmup_steps (a float in [0, 1) is a ratio in transformers 5)
    seed: int = 42
    fp16: bool = False
    bf16: bool = False


def _trainer_cls():
    from transformers import Trainer
    return Trainer


def finetune(model, train_ds, out_dir: str, cfg: TrainConfig, pad_id: int = 0, eval_ds=None, task=None,
             compute_loss=None) -> dict:
    """Fine-tune ``model`` with the Hugging Face Trainer. Returns wall-clock and log history."""
    from transformers import TrainingArguments, set_seed

    set_seed(cfg.seed)
    args = TrainingArguments(output_dir=out_dir, learning_rate=cfg.lr, num_train_epochs=cfg.epochs,
                             per_device_train_batch_size=cfg.batch_size, weight_decay=cfg.weight_decay,
                             warmup_steps=cfg.warmup_ratio, seed=cfg.seed, fp16=cfg.fp16, bf16=cfg.bf16,
                             save_strategy="no", report_to=[], logging_steps=50, remove_unused_columns=False,
                             dataloader_num_workers=0, dataloader_pin_memory=torch.cuda.is_available())
    Trainer = _trainer_cls()
    if compute_loss is not None:
        class _T(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                return compute_loss(model, inputs, return_outputs)
        Trainer = _T
    t0 = time.time()
    tr = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=_collate(pad_id))
    tr.train()
    return {"train_seconds": time.time() - t0, "log_history": tr.state.log_history}


def lora_wrap(model, family: str, r: int = 8, alpha: int = 16, dropout: float = 0.1):
    """LoRA on the query and value projections; the classifier head stays trainable."""
    from peft import LoraConfig, TaskType, get_peft_model

    targets = {"bert": ["query", "value"], "roberta": ["query", "value"], "distilbert": ["q_lin", "v_lin"],
               "albert": ["query", "value"]}[family]
    cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=r, lora_alpha=alpha, lora_dropout=dropout,
                     target_modules=targets)
    return get_peft_model(model, cfg)


def make_student(teacher, num_layers: int = 6):
    """A shallower copy of a BERT/RoBERTa classifier, initialised from evenly spaced teacher layers."""
    import copy

    import transformers as tf

    cfg = copy.deepcopy(teacher.config)
    L = cfg.num_hidden_layers
    keep = [round(i * (L - 1) / (num_layers - 1)) for i in range(num_layers)] if num_layers > 1 else [L - 1]
    cfg.num_hidden_layers = num_layers
    student = tf.AutoModelForSequenceClassification.from_config(cfg)
    sd = teacher.state_dict()
    new = {}
    for k, v in sd.items():
        if ".encoder.layer." in k:
            pre, rest = k.split(".encoder.layer.", 1)
            idx, tail = rest.split(".", 1)
            if int(idx) in keep:
                new[f"{pre}.encoder.layer.{keep.index(int(idx))}.{tail}"] = v
        else:
            new[k] = v
    missing, unexpected = student.load_state_dict(new, strict=False)
    if [m for m in missing if "position_ids" not in m]:
        raise RuntimeError(f"student init missing {missing}")
    return student, keep


def distill_loss(teacher, temperature: float = 2.0, alpha: float = 0.5):
    """Hinton et al. (2015) loss: alpha * task loss + (1 - alpha) * T^2 * KL(teacher || student)."""
    import torch.nn.functional as F

    def loss_fn(model, inputs, return_outputs):
        labels = inputs["labels"]
        out = model(**inputs)
        with torch.no_grad():
            t_logits = teacher(**{k: v for k, v in inputs.items() if k != "labels"}).logits
        if out.logits.shape[-1] == 1:
            kd = F.mse_loss(out.logits.squeeze(-1), t_logits.squeeze(-1))
        else:
            kd = F.kl_div(F.log_softmax(out.logits / temperature, -1), F.softmax(t_logits / temperature, -1),
                          reduction="batchmean") * temperature ** 2
        loss = alpha * out.loss + (1 - alpha) * kd
        del labels
        return (loss, out) if return_outputs else loss

    return loss_fn
