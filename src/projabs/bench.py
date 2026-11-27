"""Latency and cache measurements for one attention block (Section 4.4 and Figure 9).

The block is benchmarked in isolation, with random weights of the checkpoint's
shapes, so the numbers isolate the attention arithmetic and memory traffic.
Three implementations are timed:

* ``original-eager``: the four projections with explicit matmuls,
* ``original-sdpa``: the same with ``torch.nn.functional.scaled_dot_product_attention``
  (the kernel a production model would use),
* ``compact``: :class:`projabs.compact.CompactAttention`.

Prefill processes ``T`` tokens; decode processes one token against a cache of
``T`` tokens. Timings are the median of ``runs`` repetitions after ``warmup``.
"""

from __future__ import annotations

import statistics
import time

import torch
import torch.nn.functional as F

from .compact import CompactAttention


class OriginalBlock(torch.nn.Module):
    def __init__(self, d, H, G, dh, bias=True, dtype=torch.float32, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.q = torch.nn.Linear(d, H * dh, bias=bias, **kw)
        self.k = torch.nn.Linear(d, G * dh, bias=bias, **kw)
        self.v = torch.nn.Linear(d, G * dh, bias=bias, **kw)
        self.o = torch.nn.Linear(H * dh, d, bias=bias, **kw)
        self.H, self.G, self.dh = H, G, dh
        self.scale = dh ** -0.5

    def _heads(self, x, n):
        B, T, _ = x.shape
        return x.view(B, T, n, self.dh).transpose(1, 2)

    def forward(self, X, impl="sdpa", causal=True):
        q, k, v = self._heads(self.q(X), self.H), self._heads(self.k(X), self.G), self._heads(self.v(X), self.G)
        return self._attend(q, k, v, impl, causal)

    def _attend(self, q, k, v, impl, causal):
        rep = self.H // self.G
        if rep > 1:
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        if impl == "sdpa":
            ctx = F.scaled_dot_product_attention(q, k, v, is_causal=causal and q.shape[2] > 1)
        else:
            s = (q @ k.transpose(-1, -2)).float() * self.scale
            if causal and q.shape[2] > 1:
                T = q.shape[2]
                s = s.masked_fill(torch.ones(T, T, dtype=torch.bool, device=s.device).triu(1), float("-inf"))
            ctx = torch.softmax(s, -1).to(q.dtype) @ v
        B, _, T, _ = ctx.shape
        return self.o(ctx.transpose(1, 2).reshape(B, T, -1))

    def init_cache(self, X):
        return {"k": self._heads(self.k(X), self.G), "v": self._heads(self.v(X), self.G)}

    def decode_step(self, x, cache, impl="sdpa"):
        cache["k"] = torch.cat([cache["k"], self._heads(self.k(x), self.G)], 2)
        cache["v"] = torch.cat([cache["v"], self._heads(self.v(x), self.G)], 2)
        return self._attend(self._heads(self.q(x), self.H), cache["k"], cache["v"], impl, causal=False)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _time(fn, warmup, runs, device):
    for _ in range(warmup):
        fn()
    _sync(device)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def cache_bytes(cache: dict) -> int:
    return sum(t.numel() * t.element_size() for t in cache.values())


@torch.inference_mode()
def benchmark_block(d, H, G, dh, r=8, batch=1, T=512, mode="prefill", dtype=torch.float32, device="cpu",
                    warmup=10, runs=100, impls=("original-eager", "original-sdpa", "compact"), causal=True,
                    seed=0) -> list[dict]:
    torch.manual_seed(seed)
    orig = OriginalBlock(d, H, G, dh, dtype=dtype, device=device).eval()
    comp = CompactAttention.random(d, H, r, dh ** -0.5, dtype=dtype, device=device).eval()
    X = torch.randn(batch, T, d, dtype=dtype, device=device)
    x = torch.randn(batch, 1, d, dtype=dtype, device=device)
    mask = None
    if causal:
        mask = torch.zeros(1, 1, T, T, device=device).masked_fill(
            torch.ones(T, T, dtype=torch.bool, device=device).triu(1), torch.finfo(torch.float32).min)
    rows = []
    for impl in impls:
        if mode == "prefill":
            if impl == "compact":
                fn = lambda: comp(X, mask)  # noqa: E731
            else:
                fn = lambda impl=impl: orig(X, impl.split("-")[1], causal)  # noqa: E731
            cb = None
        else:
            if impl == "compact":
                c0 = comp.init_cache(X)
                cb = cache_bytes(c0)

                def fn(c0=c0):
                    comp.decode_step(x, dict(c0))
            else:
                c0 = orig.init_cache(X)
                cb = cache_bytes(c0)

                def fn(impl=impl, c0=c0):
                    orig.decode_step(x, dict(c0), impl.split("-")[1])
        t = _time(fn, warmup, runs, device)
        rows.append({"d": d, "H": H, "G": G, "dh": dh, "r": r, "batch": batch, "T": T, "mode": mode,
                     "impl": impl, "dtype": str(dtype).replace("torch.", ""), "device": str(device),
                     "median_ms": 1000 * t, "cache_bytes": cb})
    return rows
