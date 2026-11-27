#!/usr/bin/env python
"""Prefill and decode latency of one attention block, original vs compact (Table 14, Figure 9).

Blocks use random weights with the checkpoint's shapes (from the registry), so
no download is needed. Use a GPU and float16 for numbers comparable to the
paper's protocol; CPU timings are valid but describe a different regime.

Examples
--------
python scripts/bench_latency.py --model gpt2-xl --device cuda --dtype float16
python scripts/bench_latency.py --model bert-large-uncased --batches 1 4 16 64 --seq 128 512 2048 --modes prefill
"""

import argparse

import torch

from projabs import accounting
from projabs.bench import benchmark_block
from projabs.utils import Results, pick_device

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64])
    ap.add_argument("--seq", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--modes", nargs="+", default=["prefill", "decode"], choices=["prefill", "decode"])
    ap.add_argument("--impls", nargs="+", default=["original-eager", "original-sdpa", "compact"])
    ap.add_argument("--dtype", choices=list(DTYPES), default="float32")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--out", default="results/latency.jsonl")
    a = ap.parse_args()
    device = pick_device(a.device)
    b = accounting.profile(a.model).blocks[0]
    causal = b.causal
    res = Results(a.out, "latency")
    for mode in a.modes:
        if mode == "decode" and not causal:
            print(f"{a.model} is an encoder: skipping decode")
            continue
        for T in a.seq:
            for B in a.batches:
                try:
                    rows = benchmark_block(b.d, b.H, b.G, b.dh, r=a.r, batch=B, T=T, mode=mode,
                                           dtype=DTYPES[a.dtype], device=device, warmup=a.warmup, runs=a.runs,
                                           impls=a.impls, causal=causal)
                except torch.OutOfMemoryError:
                    print(f"{mode} T={T} B={B}: out of memory")
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    continue
                by = {r["impl"]: r["median_ms"] for r in rows}
                for r in rows:
                    res.add(model=a.model, **r)
                ref = by.get("original-sdpa", by.get("original-eager"))
                print(f"{mode:7s} T={T:5d} B={B:3d}  " + "  ".join(f"{k} {v:8.3f} ms" for k, v in by.items())
                      + (f"   compact/original-sdpa {by['compact'] / ref:.2f}x" if "compact" in by and ref else ""))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
