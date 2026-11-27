#!/usr/bin/env python
"""Collect the result files into Markdown tables (``results/tables/*.md``).

Only measured rows are used; rows produced in offline smoke mode are dropped
unless ``--include-offline`` is given.

Example: python scripts/make_tables.py --results results
"""

import argparse
from pathlib import Path

import pandas as pd

from projabs.utils import read_results


def md(df: pd.DataFrame, floatfmt: dict | None = None) -> str:
    floatfmt = floatfmt or {}
    cols = list(df.columns)

    def cell(c, v):
        if isinstance(v, float):
            if pd.isna(v):
                return ""
            f = floatfmt.get(c)
            if f:
                return f.format(v)
            return f"{v:.3g}" if abs(v) < 1e-2 or abs(v) >= 1e4 else f"{v:.3f}"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(cell(c, r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def load(path, include_offline):
    if not Path(path).exists():
        return None
    df = read_results(path)
    if "offline" in df and not include_offline:
        df = df[df.offline != True]  # noqa: E712
    return df if len(df) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--include-offline", action="store_true")
    a = ap.parse_args()
    R = Path(a.results)
    out = R / "tables"
    out.mkdir(parents=True, exist_ok=True)
    written = []

    df = load(R / "exactness.jsonl", a.include_offline)
    if df is not None:
        s = df[df.kind == "summary"].drop_duplicates(["model", "dtype"], keep="last")
        cols = [c for c in ["model", "dtype", "layer_max_abs_reference", "layer_max_abs_exact",
                            "layer_max_abs_no_value_bias", "layer_max_abs_no_query_bias",
                            "layer_max_abs_no_key_bias", "final_hidden_max_abs_exact",
                            "naive_rope_score_rel_err_mean", "naive_rope_prob_tv_mean",
                            "freq_decomposed_score_max_abs", "rotated_energy_share_mean"] if c in s]
        (out / "exactness.md").write_text("# Exactness and bias ablation\n\n" + md(s[cols], {
            c: "{:.1e}" for c in cols if c.startswith(("layer_", "final_", "freq_"))}))
        written.append("exactness.md")

    df = load(R / "glue.jsonl", a.include_offline)
    if df is not None:
        df["rank"] = df["rank"].fillna(-1).astype(int)
        key = ["method", "variant", "rank"]
        per = df.groupby(key + ["task"]).score.agg(["mean", "std"]).reset_index()
        wide = per.pivot_table(index=key, columns="task", values="mean").reset_index()
        avg = df.groupby(key + ["seed"]).agg(score=("score", "mean"), n=("task", "nunique")).reset_index()
        ntask = df.task.nunique()
        avg = avg[avg.n == ntask].groupby(key).score.agg(["mean", "std"]).reset_index()
        avg = avg.rename(columns={"mean": "glue_avg", "std": "glue_std"})
        size = df.groupby(key).agg(params_M=("total_params", "mean"), nonzero_M=("nonzero_params", "mean"),
                                   stored_MiB=("stored_bytes", "mean")).reset_index()
        size[["params_M", "nonzero_M"]] /= 1e6
        size["stored_MiB"] /= 2 ** 20
        t = wide.merge(avg, on=key, how="left").merge(size, on=key)
        t["rank"] = t["rank"].replace(-1, "")
        (out / "glue.md").write_text(f"# GLUE ({ntask} tasks, mean over seeds)\n\n" + md(t))
        written.append("glue.md")

    df = load(R / "lm.jsonl", a.include_offline)
    if df is not None:
        df["rank"] = df["rank"].fillna(-1).astype(int)
        t = df.groupby(["model", "window", "variant", "rank"]).agg(
            ppl=("ppl", "last"), tokens=("tokens", "last"), params_M=("total_params", "last"),
            stored_MiB=("stored_bytes", "last")).reset_index()
        t["params_M"] /= 1e6
        t["stored_MiB"] /= 2 ** 20
        t["rank"] = t["rank"].replace(-1, "")
        (out / "lm.md").write_text("# Perplexity (WikiText-103)\n\n" + md(t))
        written.append("lm.md")

    df = load(R / "latency.jsonl", a.include_offline)
    if df is not None:
        t = df.pivot_table(index=["model", "mode", "T", "batch", "dtype", "device"], columns="impl",
                           values="median_ms", aggfunc="last").reset_index()
        if "compact" in t and "original-sdpa" in t:
            t["compact_over_sdpa"] = t["compact"] / t["original-sdpa"]
        (out / "latency.md").write_text("# Attention-block latency (median ms)\n\n" + md(t))
        written.append("latency.md")

    acc = R / "accounting" / "models.csv"
    if acc.exists():
        t = pd.read_csv(acc)
        t = t[["key", "attention", "position", "d", "H", "G", "total_params", "param_reduction", "flops_original",
               "flops_reduction", "kv_original_bytes", "kv_compact_bytes", "envelope_holds"]].copy()
        t["total_params"] = (t.total_params / 1e6).round(1)
        t["flops_original"] = (t.flops_original / 1e9).round(1)
        t["param_reduction"] = (100 * t.param_reduction).round(1)
        t["flops_reduction"] = (100 * t.flops_reduction).round(1)
        for c in ("kv_original_bytes", "kv_compact_bytes"):
            t[c] = (t[c] / 2 ** 20).round(1)
        t = t.rename(columns={"total_params": "params_M", "flops_original": "GFLOPs", "param_reduction": "params_%",
                              "flops_reduction": "FLOPs_%", "kv_original_bytes": "KV_MiB",
                              "kv_compact_bytes": "compact_cache_MiB"})
        (out / "accounting.md").write_text("# Parameters, FLOPs and cache\n\n" + md(t))
        written.append("accounting.md")

    for p in ("compact_fit.jsonl", "variants.jsonl"):
        df = load(R / p, a.include_offline)
        if df is not None:
            (out / p.replace(".jsonl", ".md")).write_text(f"# {p}\n\n" + md(df.drop(
                columns=[c for c in df.columns if c.endswith("spectrum")])))
            written.append(p.replace(".jsonl", ".md"))
    print("wrote " + ", ".join(str(out / w) for w in written) if written else "no results found")


if __name__ == "__main__":
    main()
