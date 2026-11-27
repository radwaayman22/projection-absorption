"""Language-model perplexity on WikiText-103 (strided sliding window)."""

from __future__ import annotations

import math

import torch


def load_wikitext_ids(tokenizer, split: str = "test", config: str = "wikitext-103-raw-v1",
                      max_tokens: int | None = None) -> torch.Tensor:
    """The split, joined with blank lines as in the Hugging Face perplexity guide, as one id tensor."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", config, split=split)
    return join_and_tokenize(ds["text"], tokenizer, max_tokens)


def join_and_tokenize(texts, tokenizer, max_tokens: int | None = None) -> torch.Tensor:
    ids = tokenizer("\n\n".join(texts), return_tensors="pt").input_ids[0]
    return ids[:max_tokens] if max_tokens else ids


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, window: int = 1024, stride: int = 512, device=None,
               max_windows: int | None = None) -> dict:
    """Perplexity with a sliding window: each window scores only the tokens not scored before.

    Every scored token sees at least ``window - stride`` tokens of context
    (except at the start of the text).
    """
    device = device or next(model.parameters()).device
    model.eval()
    nll, count, prev_end, n_win = 0.0, 0, 0, 0
    for begin in range(0, ids.numel(), stride):
        end = min(begin + window, ids.numel())
        trg_len = end - prev_end
        inp = ids[begin:end][None].to(device)
        labels = inp.clone()
        labels[:, :-trg_len] = -100
        out = model(input_ids=inp, labels=labels, use_cache=False)
        n = int((labels[:, 1:] != -100).sum())
        nll += float(out.loss) * n
        count += n
        prev_end = end
        n_win += 1
        if end == ids.numel() or (max_windows and n_win >= max_windows):
            break
    return {"ppl": math.exp(nll / count), "nll": nll / count, "tokens": count, "windows": n_win,
            "window": window, "stride": stride}
