# Implementation notes

This file records the choices the implementation makes, and the places where it *measures* a
statement rather than assuming it. Each item says where in the code to look.

## Conventions

* Per-head weights follow the paper: `Wq[h]` is `d x d_h` with `q_h = x Wq[h] + bq[h]`, and
  `Wo[h]` is the `d_h x d` row block of the output projection (`projabs/extract.py`). Key and
  value tensors are stored once per key/value group; query head `h` reads group `h // (H / G)`.
* The absorbed operators are formed in float64 and cast to the evaluation precision
  (`AbsorbedOperators`), so exactness measurements reflect the forward pass, not the products.

## Bias terms (`projabs/attention.py`)

* The query bias survives as `Wk[g(h)] bq[h]`, a column-dependent score term.
* The key bias is removed by the softmax *only without RoPE*. Under RoPE the key bias is rotated
  with the key, so its contribution is no longer constant along a row. The tests check both cases
  (`test_key_bias_is_inert_without_rope`, `test_key_bias_matters_under_rope`).
* The value bias passes through the attention weights and folds into the output bias:
  `bo + sum_h Wo[h]^T bv[g(h)]` (one `d`-vector per block).

## Compact form (`projabs/compact.py`)

* The fit (mean operator, shared basis from the stacked residuals, per-head `S_h`) uses only the
  weights. No calibration data enters it.
* A per-head *scalar* logit bias is not used. A constant added to every score of a head cancels
  in the softmax, so it cannot change the output.
* The query bias of the exact form is kept exactly (`H * d` values per block) and is counted in
  every parameter figure.
* Two energy figures are reported. `captured` is the share of the stacked residual energy in the
  top-`r` right singular subspace. `achieved` is the share reproduced by the two-sided correction
  `U S_h U^T`, which is what the compact block actually computes.
* Proposition 3.2 is *checked*, not assumed (`SideFit.bound_report`). With `P = U U^T`, the total
  error splits into two orthogonal parts: `sum_h ||M_h - Mhat_h||^2 = eps^2 + delta^2`, where
  `eps^2 = sum_h ||R_h (I - P)||^2` equals the singular-value tail `sum_{i>r} sigma_i^2` and
  `delta^2 = sum_h ||(I - P) R_h P||^2` is the left residual of the two-sided correction
  (`tests/test_compact.py::test_proposition_3_2_decomposition`). `run_compact_fit.py` and
  notebook 03 report both terms.

## Accounting (`projabs/accounting.py`)

* Architectures are instantiated on the `meta` device from the configurations in
  `projabs/registry.py`. `run_accounting.py --check-hub` compares those configurations with the
  released ones.
* FLOPs are the matmul FLOPs of the implementation that is actually run, checked against
  `FlopCounterMode`. Elementwise work (softmax, the sum of attention matrices over heads) is not
  counted, the same as for the original block.
* KV cache: the exact form caches the block input `X` (`d` values per token, plus `H` column-bias
  terms when there is a query bias). The compact form also caches `X U_q` and `X U_o`, giving
  `d + 2r (+H)`. Its decoding path is `CompactAttention.decode_step`, which is tested to equal the
  full forward pass.
* BLOOM-560m uses multi-head attention (16 key/value heads) with ALiBi. It is counted with the
  multi-head checkpoints.
* The cache condition is `2 G d_h > d + 2r (+H)`: the compact form caches `X`, `X U_q` and
  `X U_o`, plus `H` column-bias terms when the checkpoint has a query bias
  (`accounting.Report.envelope_holds`).
* The head-granularity sweep is analytic. Regrouping the heads of a trained checkpoint changes
  the function, so there is no accuracy column for it.

## RoPE (`projabs/rope.py`)

* A single absorbed operator cannot reproduce RoPE scores. `naive_absorption_error` measures the
  error when the rotation is dropped, and `--rope-policy drop` evaluates such models end to end.
* An exact absorbed form does exist. In the `rotate_half` pairing, dimension `j` pairs with
  `j + r/2` at frequency `theta_j`, so the score is
  `x_m^T P x_n + sum_j [cos(theta_j (m-n)) x_m^T C_j x_n + sin(theta_j (m-n)) x_m^T S_j x_n]`.
  That takes `r + 1` operators of size `d x d` per head. `frequency_decomposed_scores` builds it
  and the tests check it to about 1e-9, and `rope_exact_cost` counts it.
* The hybrid form of Section 3.4.2 (`projabs/rope_hybrid.py`) is exact for every RoPE checkpoint:
  the rotated coordinates keep their query and key projections, the unrotated coordinates are
  absorbed into one `d x d` operator per head, and the value-output side (never rotated) is
  absorbed as usual. The unrotated key bias is inert; the rotated one is kept. The tests check
  the form against the true block output on all four RoPE families, and `--rope-policy hybrid`
  runs it end to end (`exact` and `compact` variants). `rope_hybrid.model_report` gives the
  parameter and cache counts of Table 21 from the configuration alone.

## Evaluation (`projabs/patch.py`, `projabs/pipeline.py`)

* `AttentionPatch` captures each block's input with hooks and replaces the output of the block's
  output projection. The original modules still run and their result is discarded, so the patch
  measures accuracy only. Latency is measured separately per block (`projabs/bench.py`).
* The `reference` mode recomputes the *original* block with this package's code. It matching the
  unpatched model (tested for every supported family) is what validates weight reading, masks,
  ALiBi and RoPE handling.
* The patch handles full-sequence passes (classification, perplexity). Generation with a KV cache
  is not routed through it; it raises if asked to.
* Pruning and quantization act on the transformer stack's linear weights (and, for compact
  variants, on the compact operators). Embeddings, normalization, biases and task heads stay at
  fp16 in the storage count.

## Linear attention (`projabs/variants.py`)

* Value-output absorption is exact, and the query-key absorption is blocked by the feature map.
  The recurrent state per head grows from `d_h x d_h` to `d_h x d` (a factor of `H`).
  `linear_state_size` reports both.
* No linear-attention model is trained here. The script checks the algebra on the projections of
  a pre-trained block.

## T5

T5 is included in parameter and FLOP accounting. Its relative position bias is computed in the
first layer and passed to the others, and hooking that path is not implemented, so T5 is not
covered by exactness or end-to-end evaluation.
