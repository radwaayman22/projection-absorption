"""Model loading, offline fallbacks, environment capture and result files."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import torch
import transformers as tf

from . import registry

# Plain English sentences used to record block inputs in the exactness and fit experiments.
SAMPLE_TEXT = [
    "The committee reviewed the proposal in detail and asked for a revised budget before the next meeting.",
    "Rivers carry sediment downstream, and over thousands of years the deposits build wide, fertile plains.",
    "She opened the window, listened to the rain on the roof, and decided the letter could wait until morning.",
    "A matrix that is the product of two thinner matrices can never have rank larger than the thinner of them.",
    "Prices rose sharply in the spring, but by the end of the year most of the increase had been reversed.",
    "The library keeps old maps in a cool room, where the light is low and the humidity is carefully controlled.",
    "When the experiment was repeated with a larger sample, the effect was smaller but still clearly present.",
    "Short sentences are easy to read.",
]


def hub_available(timeout: float = 3.0) -> bool:
    """True when huggingface.co can be reached (and offline mode is not forced)."""
    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("PROJABS_OFFLINE") == "1":
        return False
    try:
        import urllib.request

        urllib.request.urlopen("https://huggingface.co/api/models/openai-community/gpt2", timeout=timeout)
        return True
    except Exception:
        return False


def pick_device(device: str | None = None) -> str:
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_AUTO = {"base": "AutoModel", "seq-cls": "AutoModelForSequenceClassification", "causal-lm": "AutoModelForCausalLM"}


def load_model(name: str, head: str = "base", num_labels: int | None = None, offline: bool = False,
               dtype=torch.float32, device: str = "cpu", seed: int = 0, tiny_layers: int = 2):
    """Load a checkpoint (Hub id, registry key or local directory).

    With ``offline=True`` a randomly initialised *tiny* copy of the registry
    architecture is returned instead; such models are only for smoke tests and
    their numbers mean nothing.
    """
    auto = getattr(tf, _AUTO[head])
    kw = {}
    if num_labels is not None:
        kw["num_labels"] = num_labels
    if offline:
        cfg = registry.tiny_config(name, layers=tiny_layers)
        for k, v in kw.items():
            setattr(cfg, k, v)
        cfg._attn_implementation = "eager"
        torch.manual_seed(seed)
        model = auto.from_config(cfg)
        with torch.no_grad():  # random but non-zero biases, so bias handling is exercised
            for n, p in model.named_parameters():
                if n.endswith("bias") and p.dim() == 1:
                    p.normal_(0, 0.05)
    else:
        path = name if os.path.isdir(name) else _hub_id(name)
        model = auto.from_pretrained(path, dtype=dtype, attn_implementation="eager", **kw)
    return model.to(device=device, dtype=dtype).eval()


def load_tokenizer(name: str):
    path = name if os.path.isdir(name) else _hub_id(name)
    tok = tf.AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _hub_id(name: str) -> str:
    try:
        return registry.get(name).hub_id
    except KeyError:
        return name


def environment() -> dict:
    env = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": tf.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or "cpu",
    }
    try:
        import datasets

        env["datasets"] = datasets.__version__
    except ImportError:
        pass
    return env


class Results:
    """Append-only JSON-lines result file with the run environment in every row."""

    def __init__(self, path: str | Path, experiment: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.env = environment()
        self.rows: list[dict] = []

    def add(self, **row):
        row = {"experiment": self.experiment, **row}
        self.rows.append(row)
        with self.path.open("a") as f:
            f.write(json.dumps({**row, "env": self.env}, default=_jsonable) + "\n")
        return row


def _jsonable(o):
    if isinstance(o, torch.Tensor):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def read_results(path: str | Path):
    import pandas as pd

    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for r in rows:
        r.pop("env", None)
    return pd.DataFrame(rows)


def sample_batch(name: str, offline: bool, device: str = "cpu", max_length: int = 64, batch: int | None = None):
    """Tokenised :data:`SAMPLE_TEXT` for ``name`` (random ids when offline). Includes one padded row."""
    if offline:
        g = torch.Generator().manual_seed(0)
        n = batch or len(SAMPLE_TEXT)
        ids = torch.randint(5, 500, (n, 24), generator=g)
        am = torch.ones_like(ids)
        am[-1, 10:] = 0
        return {"input_ids": ids.to(device), "attention_mask": am.to(device)}
    tok = load_tokenizer(name)
    text = SAMPLE_TEXT[:batch] if batch else SAMPLE_TEXT
    enc = tok(text, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
