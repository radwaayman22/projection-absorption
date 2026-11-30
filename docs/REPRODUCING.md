# Reproducing the paper's tables and figures

Table and figure numbers refer to the revised manuscript. Every command writes to `results/`, and
`python scripts/make_tables.py` collects the results into `results/tables/*.md`.
Rows produced in offline smoke mode are marked `"offline": true` and excluded from the tables.

## Before you start

```bash
pip install -e ".[train,notebooks,dev]"
python -m pytest            # 145 tests, offline, a few minutes
hf auth login               # only needed for meta-llama/Llama-3.2-1B (gated)
```

Datasets come from the Hub: `nyu-mll/glue` and `Salesforce/wikitext` (`wikitext-103-raw-v1`).
Checkpoints are downloaded on first use and cached by `huggingface_hub` (set `HF_HOME` to move
the cache).

## Map of experiments

| Paper | Content | Command | Hardware |
|---|---|---|---|
| Table 8 | notation | - | - |
| Table 9, Lemma 3.1 | exact-form projection parameters vs original | `run_accounting.py` -> `exact_cost.csv` | none (no weights) |
| Table 10 | checkpoint configurations | `run_accounting.py` -> `models.csv` (`d, H, G, dh, total_params`) | none |
| Table 11 | exactness at fp32/fp16 and bias ablation | `run_exactness.py --models all --dtypes float32 float16` | CPU fine; GPU for fp16 speed |
| Table 12 | GLUE before / after compact form | `finetune_glue.py`, then `eval_glue.py --variants dense exact compact` | GPU |
| Table 13, Figures 7-8 | parameters and FLOPs, all checkpoints | `run_accounting.py --T 512 --r 8` -> `models.csv`, `summary.csv` | none |
| Table 14 | prefill / decode latency, KV cache | `bench_latency.py --model <m> --device cuda --dtype float16`; cache: `run_accounting.py` -> `cache_sweep.csv` | GPU |
| Table 15 | baselines under one protocol | `finetune_glue.py` (full and `--method lora`), `distill_glue.py`, `eval_glue.py --variants dense prune30 int8 compact compact+prune30+int8`, `eval_glue.py --methods lora8 distill6 --variants dense` | GPU |
| Table 16 | rank sweep | `eval_glue.py --variants compact --ranks 0 2 4 8 16 32 64` and `run_compact_fit.py` (captured energy) and `rank_sweep.csv` | GPU (eval), CPU (fit) |
| Table 17 | head granularity, sequence length, model size | `head_sweep.csv`, `seq_sweep.csv`, `models.csv`; measured prefill vs T: `bench_latency.py --seq 128 512 2048 4096` | none / GPU |
| Table 18 | INT8 / INT4 after merging | `eval_glue.py --variants int8 nf4 compact+int8 compact+nf4`; perplexity: `eval_lm.py --variants int8 nf4 compact+int8 compact+nf4` | GPU |
| Table 19 | combined pipeline | `eval_glue.py --variants compact+prune30+int8` (`total_params`, `nonzero_params`, `stored_bytes`) | GPU |
| Table 20 | GQA, sparse and linear attention | `run_variants.py` (sparse-mask exactness, linear-attention exactness and state size); cache envelope in `models.csv` / `cache_sweep.csv` | CPU |
| Table 21 | RoPE: exact hybrid form and its compact version | `run_accounting.py` -> `rope_hybrid.csv` (parameters, cache); exactness: `run_exactness.py --models pythia-160m qwen2.5-0.5b llama-3.2-1b smollm-135m`; perplexity: `eval_lm.py --model pythia-160m --variants dense exact compact --rope-policy hybrid --windows 2048 4096 8192` | none / GPU for 8k |
| Figure 9 | latency regime map | `bench_latency.py --batches 1 4 16 64`; plot in `notebooks/06` | GPU |
| Decoder perplexity (Section 4.2) | WikiText-103 | `eval_lm.py --model gpt2-xl --variants dense exact compact` (also gpt2-large, pythia-160m, bloom-560m) | GPU recommended |

## Protocol details

* **FLOPs**: forward pass, batch 1, `--T` tokens (512 by default), a multiply-add counts as
  2 FLOPs, all blocks counted (encoder, decoder and cross-attention for T5); embeddings,
  normalization, softmax and the LM head are excluded. The formulas equal PyTorch's
  `FlopCounterMode` on real forward passes (`tests/test_accounting.py`).
* **Parameters**: the denominator is the full released checkpoint (embeddings and heads
  included, tied weights counted once). The compact count replaces each block's four projections
  (and biases) with the compact operators.
* **KV cache**: values per token per layer are $2 G d_h$ (original), $d$ (+H with a query bias)
  for the exact form, and $d + 2r$ (+H) for the compact form; bytes at fp16 unless stated.
* **GLUE**: eight tasks (CoLA, SST-2, MRPC, QQP, STS-B, MNLI-m, QNLI, RTE), validation splits,
  standard metrics; the task score is MCC (CoLA), the mean of F1 and accuracy (MRPC, QQP), the
  mean of Pearson and Spearman (STS-B) and accuracy otherwise; the GLUE average is the mean of
  task scores. Fine-tuning defaults: 3 epochs, learning rate 2e-5 (LoRA 5e-4), batch 32,
  sequence length 128, seeds 1, 2, 3.
* **Perplexity**: sliding window (`--windows`, default 1024) with stride half the window; each
  token is scored once.
* **Latency**: median of 100 runs after 10 warm-up runs, one attention block with the
  checkpoint's shapes, implementations `original-eager`, `original-sdpa` and `compact`.
* **Quantization**: simulated (weights rounded to the grid, computation in floating point);
  storage computed from the format: INT8 per output channel with an fp16 scale; NF4 with
  absmax per group of 64 and an fp16 scale per group. Sparse storage counts the surviving values
  plus a one-bit mask.

## Compute budget

The analytic stages need no weights and run in seconds. Exactness, compact fit and perplexity
on the smaller checkpoints run on a CPU in minutes to hours. The GLUE grid (2 models x 8 tasks
x 3 seeds, plus LoRA and distillation) is dominated by MNLI and QQP and needs a GPU: plan for
several GPU-days on a single V100-class card. To check the pipeline on a budget, run
`--tasks rte mrpc stsb cola --seeds 1` first.

## Recording the environment

Every result row includes the environment (Python, PyTorch, Transformers, CUDA, device), so
tables can be traced back to the run that produced them.
