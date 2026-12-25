# Projection Absorption for Transformer Self-Attention

Reference implementation and experiment suite for the paper

> **Analytical Reduction of Redundancy in Transformer Architectures: A Mathematical Approach in Parameter Optimization**
> Radwa A. Rakha, Mahmoud M. Saafan, Sarah M. Ayyad

In self-attention, the query and key projections only appear in the product
$Q K^\top$, and the value and output projections are linear around the
attention weights. Per head, they can therefore be composed:

$$\widetilde W_Q^{(h)} = W_Q^{(h)} W_K^{(h)\top},\qquad \widetilde W_O^{(h)} = W_V^{(h)} W_O^{(h)} \qquad (d\times d).$$

This repository implements, tests and measures:

* **the exact absorbed form**: the identity above, with the bias terms derived (the query bias
  survives as $W_K^{(h)} b_Q^{(h)}$, the key bias cancels in the softmax, and the value bias folds
  into the output bias), checked against real Hugging Face checkpoints;
* **its cost**: materializing it multiplies the projection parameters by $H/2$ (Lemma 3.1);
* **the compact form**: a shared operator per layer plus a rank-$r$ correction per head, fitted
  in closed form, and its parameters, FLOPs, KV cache, latency and accuracy;
* **the comparisons**: magnitude pruning, INT8 and NF4 post-training quantization, LoRA,
  knowledge distillation, and the combined pipelines, all run under one protocol;
* **the limits**: grouped-query models (the cache envelope), RoPE (why a single absorbed
  operator cannot be exact, an exact frequency-decomposed form, and the exact hybrid form),
  block-sparse and linear attention.

Every number is produced by a script in `scripts/` and written to `results/`. Nothing is typed in
by hand.

## Install

Python 3.10+ and PyTorch 2.4+.

```bash
git clone https://github.com/radwaayman22/projection-absorption.git
cd projection-absorption
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[train,notebooks,dev]"
```

Install the PyTorch build that matches your hardware first if you need a specific CUDA version
(see https://pytorch.org/get-started/locally/). `meta-llama/Llama-3.2-1B` is gated on the Hub:
accept its license on the model page and run `hf auth login` before using it.

## Check that everything works (no download)

```bash
python -m pytest                   # 145 tests, CPU, a few minutes
python scripts/run_all.py smoke    # every script end to end on tiny random models
```

Both run entirely offline. They build randomly initialised *tiny copies of the real
architectures* (the same Hugging Face modules, weight layouts, biases and positional schemes) and
check, among other things, that:

* this package's implementation of each original attention block reproduces the Hugging Face
  model to float32 precision (BERT, RoBERTa, DistilBERT, ALBERT, GPT-2, BLOOM, Pythia, Qwen2,
  Llama, SmolLM),
* the exact absorbed form matches it, and the compact form at full rank equals the exact form,
* the parameter and FLOP formulas equal `torch.utils.flop_counter.FlopCounterMode` on real
  forward passes, and the parameter totals equal the published sizes of all 19 checkpoints,
* the compact decoder's incremental decoding equals its full forward pass,
* every script and notebook runs.

Smoke-mode numbers are **not results**. Scripts print a warning, and rows they write are marked
`"offline": true` and left out of the tables.

## Reproduce the experiments

```bash
python scripts/run_all.py analytic exact fit lm latency tables    # CPU is fine except long-context LM and latency
python scripts/run_all.py glue --fp16                             # GPU: fine-tuning, LoRA, distillation, all variants
```

or run the scripts one at a time:

| What | Command | Output |
|---|---|---|
| Parameters, FLOPs, KV cache, rank / sequence / head sweeps | `python scripts/run_accounting.py` | `results/accounting/*.csv` |
| Exactness and bias ablation (fp32 / fp16), RoPE analysis | `python scripts/run_exactness.py --models all` | `results/exactness.jsonl` |
| Compact fit: spectrum, captured energy, error bound, block error | `python scripts/run_compact_fit.py --model bert-large-uncased` | `results/compact_fit.jsonl` |
| GLUE fine-tuning (3 seeds), LoRA baseline | `python scripts/finetune_glue.py --model bert-large-uncased` (`--method lora`) | `models/glue/...` |
| Distillation baseline | `python scripts/distill_glue.py --teacher-root models/glue/bert-large-uncased/full` | `models/glue/...` |
| GLUE under every variant, rank sweep | `python scripts/eval_glue.py --root models/glue/bert-large-uncased --variants ...` | `results/glue.jsonl` |
| WikiText-103 perplexity, quantization, long-context RoPE | `python scripts/eval_lm.py --model gpt2-xl --variants ...` | `results/lm.jsonl` |
| Attention-block latency and cache | `python scripts/bench_latency.py --model gpt2-xl --device cuda --dtype float16` | `results/latency.jsonl` |
| Sparse and linear attention, GQA envelope | `python scripts/run_variants.py` | `results/variants.jsonl` |
| Markdown tables from all results | `python scripts/make_tables.py` | `results/tables/*.md` |

Every script has `--help`. [`docs/REPRODUCING.md`](docs/REPRODUCING.md) maps each table and figure
of the paper to its command, with hardware notes.

### Variants

Evaluation scripts take variant names built from `+`-separated steps, applied in order:

| Step | Meaning |
|---|---|
| `dense` | the checkpoint as released or fine-tuned |
| `exact` | exact absorbed form (identical outputs, $H/2\times$ the projection parameters) |
| `compact` | compact form at rank `--ranks r` |
| `pruneNN` | unstructured magnitude pruning of NN % of every stack matrix, no retraining |
| `int8`, `nf4` | post-training weight quantization (per-channel INT8; NF4 with group size 64) |

For example: `compact+nf4` or `compact+prune30+int8`.

## Notebooks

`notebooks/` walks through each part interactively. The notebooks detect whether the Hub is
reachable and fall back to smoke mode when it is not (or when `PROJABS_OFFLINE=1` is set);
`09_naive_merging_control` has an explicit `SMOKE` switch for the same check, so you can always
verify that it executes.

| Notebook | Content |
|---|---|
| `01_exact_identity` | identity, bias ablation, per-layer deviations, Lemma 3.1 |
| `02_parameter_flop_accounting` | all 19 checkpoints, rank and sequence-length sweeps, KV cache |
| `03_compact_form` | residual spectra, captured vs achieved energy, error-bound check, block error |
| `04_glue_evaluation` | fine-tune one task, evaluate every variant, LoRA baseline |
| `05_quantization_and_pipeline` | INT8 / NF4 / pruning, alone and combined with the compact form (perplexity) |
| `06_kv_cache_and_latency` | block latency (eager, SDPA, compact), measured vs analytic cache |
| `07_envelope_gqa_sparse_linear` | GQA/MQA envelope, block-sparse masks, linear attention |
| `08_rope` | naive absorption under RoPE, the exact frequency-decomposed form, the hybrid form |
| `09_naive_merging_control` | native vs absorbed text output, precision scaling, and the naive whole-matrix merge control on BERT-large-uncased |

```bash
jupyter lab notebooks/
```

## Using the package

```python
import torch
from transformers import AutoModel, AutoTokenizer
from projabs import AttentionPatch, fit_compact

tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
model = AutoModel.from_pretrained("google-bert/bert-base-uncased", attn_implementation="eager").eval()
batch = tok(["Absorption composes linear maps."], return_tensors="pt")

with torch.no_grad():
    dense = model(**batch).last_hidden_state
    with AttentionPatch(model, "exact"):                     # exact absorbed form
        exact = model(**batch).last_hidden_state
    with AttentionPatch(model, "compact", compact=fit_compact(model, rank=8)):
        compact = model(**batch).last_hidden_state
print((exact - dense).abs().max(), (compact - dense).abs().max())
```

`AttentionPatch` reroutes every attention block's computation through the chosen form for
full-sequence forward passes. It is a tool for measuring accuracy. Parameter counts come from
`projabs.accounting`, storage from `projabs.compress.storage`, and latency from the block-level
benchmark in `projabs.bench`.

## Repository layout

```
src/projabs/
  registry.py     the 19 checkpoints and their released configurations
  extract.py      locate attention blocks in HF models; read W_Q, W_K, W_V, W_O per head
  attention.py    reference attention and the exact absorbed form (bias handling)
  compact.py      compact form: closed-form fit, forward, incremental decoding, diagnostics
  patch.py        hook-based patching of HF models; block input recorder
  rope.py         RoPE: naive-absorption error, frequency-decomposed exact form, cost
  rope_hybrid.py  RoPE: exact hybrid form, its compact version, Table 21 counts
  accounting.py   parameters, FLOPs and KV cache from the instantiated architecture
  compress.py     magnitude pruning, INT8 / NF4 quantization, storage accounting
  pipeline.py     named variants (compact+prune30+int8, ...)
  glue.py         GLUE data, metrics, fine-tuning, LoRA, distillation, evaluation
  lm.py           WikiText-103 sliding-window perplexity
  bench.py        attention-block latency (prefill and decode)
  variants.py     block-sparse masks, linear attention
  experiments.py  routines shared by scripts and notebooks
scripts/          one CLI per experiment, plus run_all.py and make_tables.py
notebooks/        interactive walkthroughs (01-08)
tests/            pytest suite (offline)
docs/             reproduction guide and implementation notes
results/          experiment outputs (created by the scripts)
```

## Notes

* Supported families for exactness and evaluation: BERT, RoBERTa, DistilBERT, ALBERT, GPT-2,
  BLOOM, GPT-NeoX (Pythia), and Llama-style decoders (Llama, Qwen2, SmolLM). T5 is included in
  the parameter and FLOP accounting only.
* Tested with Python 3.13, PyTorch 2.15, Transformers 5.24, Datasets 5.2 and PEFT 0.22.
  The extraction code relies on Transformers 5 module layouts.
* Where the implementation makes a choice the paper's text leaves open, or measures a statement
  instead of assuming it, this is documented in
  [`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md).

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

MIT, see [`LICENSE`](LICENSE).
