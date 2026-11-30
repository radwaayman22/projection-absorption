#!/usr/bin/env python
"""Parameter, FLOP and KV-cache accounting for every checkpoint (Tables 9, 13 and the analytic ablations).

Counts come from the architecture instantiated on the ``meta`` device from the
configurations in ``projabs.registry`` (no download, no weights). With
``--check-hub`` the released configurations are fetched and compared.

Writes CSV files to ``--out-dir``:

* ``exact_cost.csv``      - Lemma 3.1: original vs exact absorbed projection weights per block
* ``models.csv``          - per checkpoint: parameters, FLOPs, KV cache, envelope (one rank, one T)
* ``rank_sweep.csv``      - parameter and FLOP reduction against the rank r
* ``seq_sweep.csv``       - FLOP reduction against the sequence length T
* ``head_sweep.csv``      - fixed d, varying head count H (BERT-base width)
* ``cache_sweep.csv``     - KV cache bytes against context length (decoders)
* ``rope_hybrid.csv``     - Table 21: the exact hybrid RoPE form and its compact version

Example: python scripts/run_accounting.py --T 512 --r 8 --kv-T 2048
"""

import argparse
import dataclasses
from pathlib import Path

import pandas as pd

from projabs import accounting, registry
from projabs.rope_hybrid import model_report as rope_hybrid_report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--kv-T", type=int, default=2048)
    ap.add_argument("--kv-batch", type=int, default=1)
    ap.add_argument("--ranks", type=int, nargs="+", default=[0, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--seq", type=int, nargs="+", default=[128, 256, 512, 1024, 2048, 4096])
    ap.add_argument("--out-dir", default="results/accounting")
    ap.add_argument("--check-hub", action="store_true", help="compare registry configs with the Hub")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(registry.REGISTRY) if a.models == ["all"] else a.models

    profiles = {k: accounting.profile(k) for k in keys}

    pd.DataFrame(accounting.exact_cost_table()).to_csv(out / "exact_cost.csv", index=False)

    rows = []
    for k in keys:
        p = profiles[k]
        r = accounting.report(k, T=a.T, r=a.r, kv_T=a.kv_T, kv_batch=a.kv_batch, prof=p)
        b = p.blocks[0]
        row = r.row()
        row.update(d=b.d, H=b.H, G=b.G, dh=b.dh, blocks=sum(x.uses for x in p.blocks),
                   attention=("MHA" if b.G == b.H else "MQA" if b.G == 1 else "GQA"),
                   position=registry.get(k).position)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "models.csv", index=False)

    mha = df[df.attention == "MHA"]
    summary = {"T": a.T, "r": a.r, "mha_checkpoints": len(mha),
               "mean_param_reduction": float(mha.param_reduction.mean()),
               "mean_flops_reduction": float(mha.flops_reduction.mean())}
    pd.DataFrame([summary]).to_csv(out / "summary.csv", index=False)

    sweep = []
    for k in keys:
        for rr in a.ranks:
            r = accounting.report(k, T=a.T, r=rr, prof=profiles[k])
            sweep.append({"model": k, "r": rr, "param_reduction": r.param_reduction,
                          "flops_reduction": r.flops_reduction, "attn_flops_reduction": r.attn_flops_reduction})
    pd.DataFrame(sweep).to_csv(out / "rank_sweep.csv", index=False)

    seq = []
    for k in keys:
        for T in a.seq:
            r = accounting.report(k, T=T, r=a.r, prof=profiles[k])
            seq.append({"model": k, "T": T, "flops_reduction": r.flops_reduction,
                        "attn_flops_reduction": r.attn_flops_reduction})
    pd.DataFrame(seq).to_csv(out / "seq_sweep.csv", index=False)

    base = profiles.get("bert-base-uncased") or accounting.profile("bert-base-uncased")
    heads = []
    for H in (3, 6, 12, 24):
        blocks = [dataclasses.replace(b, H=H, G=H, dh=b.d // H) for b in base.blocks]
        p = dataclasses.replace(base, blocks=blocks)
        for T in (128, 512, 2048):
            r = accounting.report("bert-base-uncased", T=T, r=a.r, prof=p)
            heads.append({"H": H, "dh": 768 // H, "T": T, "param_reduction": r.param_reduction,
                          "flops_reduction": r.flops_reduction, "attn_flops_reduction": r.attn_flops_reduction})
    pd.DataFrame(heads).to_csv(out / "head_sweep.csv", index=False)

    cache = []
    for k in keys:
        if not profiles[k].decoder_self_blocks:
            continue
        for T in (512, 2048, 8192, 32768):
            r = accounting.report(k, T=a.T, r=a.r, kv_T=T, kv_batch=a.kv_batch, prof=profiles[k])
            cache.append({"model": k, "context": T, "batch": a.kv_batch, "original_bytes": r.kv_original_bytes,
                          "exact_bytes": r.kv_exact_bytes, "compact_bytes": r.kv_compact_bytes,
                          "compact_over_original": r.kv_compact_bytes / r.kv_original_bytes})
    pd.DataFrame(cache).to_csv(out / "cache_sweep.csv", index=False)

    rope_rows = [rope_hybrid_report(k, r=a.r) for k in keys if registry.get(k).position == "rope"]
    if rope_rows:
        pd.DataFrame(rope_rows).to_csv(out / "rope_hybrid.csv", index=False)

    if a.check_hub:
        diffs = []
        for k in keys:
            hub = registry.hub_config(k).to_dict()
            loc = registry.get(k).config().to_dict()
            for f in sorted(set(hub) & set(loc)):
                if f.startswith("_") or f in ("transformers_version", "architectures", "torch_dtype", "dtype"):
                    continue
                if hub[f] != loc[f] and not (isinstance(hub[f], dict) or isinstance(loc[f], dict)):
                    diffs.append({"model": k, "field": f, "hub": hub[f], "registry": loc[f]})
            hp = accounting.profile(k, config=registry.hub_config(k)).total_params
            diffs.append({"model": k, "field": "TOTAL_PARAMS", "hub": hp, "registry": profiles[k].total_params})
        pd.DataFrame(diffs).to_csv(out / "hub_check.csv", index=False)

    cols = ["key", "attention", "d", "H", "G", "total_params", "param_reduction", "flops_reduction",
            "kv_original_bytes", "kv_compact_bytes", "envelope_holds"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df[cols].to_string(index=False, formatters={
            "total_params": lambda v: f"{v / 1e6:.1f}M", "param_reduction": "{:.1%}".format,
            "flops_reduction": "{:.1%}".format,
            "kv_original_bytes": lambda v: "-" if pd.isna(v) else f"{v / 2 ** 20:.0f} MiB",
            "kv_compact_bytes": lambda v: "-" if pd.isna(v) else f"{v / 2 ** 20:.0f} MiB"}))
    print(f"\nMHA mean (T={a.T}, r={a.r}): params -{summary['mean_param_reduction']:.1%}, "
          f"FLOPs -{summary['mean_flops_reduction']:.1%}  [{summary['mha_checkpoints']} checkpoints]")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
