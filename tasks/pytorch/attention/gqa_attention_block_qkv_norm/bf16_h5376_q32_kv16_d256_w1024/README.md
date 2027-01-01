# Sliding-window attention block of Gemma 4 31B, forward (bf16, hidden 5376, 32 query heads, 16 key/value heads of 256, window 1024)

## Census origin

- Subset `model`; model `gemma_4_31b` (`google/gemma-4-31B-it` at revision `842da3794eaa0b77d5f08bae87a17459d91ff475`,
  the `text_config` of its `config.json`); phase train; direction forward.
- Block: `Gemma4TextAttention` in its 50 `sliding_attention` layers (`model.layers.{0-4, 6-10, ..., 54-58}`),
  `src/transformers/models/gemma4/modeling_gemma4.py` lines 1150-1260 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these 50 blocks 30.6% of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 5376, 32 query and 16 key/value heads of 256, `sliding_window` 1024, `rms_norm_eps` 1e-6,
  default RoPE with `rope_theta` 1e4 over all 256 channels, no projection biases, attention scale 1.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                      [seq_len, 32 heads, 256]
k = hidden_states @ k_proj_weight^T                      [seq_len, 16 heads, 256]
v = hidden_states @ v_proj_weight^T                      [seq_len, 16 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight          per head, over its 256 channels; k likewise with k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                          per head, no weight
q = q * cos + rotate_half(q) * sin                       rotate_half(x) = [-x[128:], x[:128]]; k likewise
for the query at position p in head h (key/value head g = h // 2), over the keys j with p - 1024 < j <= p:
  a[p, h] = softmax_j(q[p, h] . k[j, g]) v[j, g]         scale 1: no 1/sqrt(256)
out = a @ o_proj_weight^T                                [seq_len, 5376]
```

Inputs: `hidden_states` `[batch, seq_len, 5376]`; `cos`, `sin` `[seq_len, 256]` (the model's sliding-attention rotary
tables, shared by the batch, the two halves of each row equal); `q_proj_weight` `[8192, 5376]`, `k_proj_weight` and
`v_proj_weight` `[4096, 5376]`, `o_proj_weight` `[5376, 8192]`, `q_norm_weight` and `k_norm_weight` `[256]`. Output:
`out` `[batch, seq_len, 5376]`. Every tensor is bfloat16; nothing is mutated. The epsilon and the scale are constants
of the task.

## Reference

`reference.py` computes each sequence in float64 as above, one block of 1024 queries at a time against the keys its
window reaches, the softmax written out as `exp(x - max) / sum`; nothing is rounded. Check: on GPU draws of this task's
generator (both seeds of 1 x 128, 3 x 135, 1 x 1025, 3 x 1028 with the `_edgekeysall` structure and 2 x 5793),
Transformers' `Gemma4TextAttention` (a sliding-attention layer, eager attention, its float32 casts promoted to float64)
matched it to at most 2.5e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Gemma4TextAttention.forward` (lines 1199-1260 with its decorator) on its training path with
the model's default "sdpa" attention and the helpers it calls, and builds the mask as
`create_sliding_window_causal_mask` builds it for "sdpa" without padding: none below 1024 tokens (causal SDPA), a
boolean sliding-window mask from 1024 tokens on. It rounds where the module rounds: bfloat16 projections, each head
normalized in float32, times its weight and rounded to bfloat16, the rotary embedding in bfloat16,
`scaled_dot_product_attention`, the bfloat16 output projection. No production kernel computes this block with its
projections, three norms, rotary embedding and window, so the port is the baseline: **the score is the speedup over
this PyTorch port.** From 1024 tokens on its attention scores every query against every key of its sequence and masks
all but the window, so its time grows with `seq_len^2`, the block's necessary work with `seq_len`.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.254 | 0.711 | 1.53 | 3.98 | 4.57 | 5.62 | 8.86 | 30.7 | 35.1 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 61 cases. Nine performance cases run from
128 to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192,
4 x 2048, 8 x 1024) and 32768 tokens two ways (8 x 4096, 4 x 8192). Correctness-only cases: both axes at their maximum
(8 x 8192); lengths below the window, at 1023 and just past it (1025 to 1050, 2049, 2050); token counts and sequence
lengths at every residue modulo 32, token counts at every residue modulo 4 in each power-of-two range from 128 up
(`[128, 256)` to `[32768, 65536]`); odd batches of short, mid-length and long sequences; odd multiples of every power
of two from 16 to 65536 tokens, those of 16 to 512 above 4096; full logits past 2^31 elements (2 x 5793; 1 x 8192 holds
exactly 2^31); long sequences whose last 64-, 128- and 256-row tiles hold 1 row, 6 rows or one row short of a full
tile alone (1 x 7937, 1 x 4102, 1 x 8191), and 1, 3 or 28 rows or one short in batches (7 x 6145, 6 x 7939,
2 x 7964, 7 x 8191); flattened batches one token past a multiple of 2048 (7 x 7607) and one short of a multiple of 256
(5 x 7219); and three `_edgekeysall` cases (3 x 1028, 3 x 2050, 3 x 8190; Inputs) that probe the window's edge at the
start and end of every query tile and the end of every key tile.

## Inputs

All drawn by `inputs.py`; scales follow per-tensor statistics of the trained checkpoint (`google/gemma-4-31B-it` at
the pinned revision, Apache-2.0, read once from its safetensors files).

- `cos`, `sin`: `Gemma4TextRotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` with 4 outlier channels at
  8 times the median scale, normalized to unit mean square, plus a component of norm 3 along a random direction `u`
  (the residual stream's mean), all times 48.2, the median RMS of the trained `input_layernorm` weights of the
  sliding-attention layers. Every projected head's sum of squares passes float16's range (at least 130000 on the
  scored draws).
- Weights: normal with standard deviations 0.016 (`q_proj`, `k_proj`), 0.0165 (`v_proj`) and 0.014 (`o_proj`);
  `q_norm_weight` and `k_norm_weight` are `m exp(0.1 z)` with `m` 1.0 and 0.125, near the checkpoint's per-layer
  constants (0.949 to 1.047 and 0.1196 to 0.1318 over the sliding-attention layers).
- Edge heads: in 4 random key/value heads (8 query heads), rotary pairs 80 and 54 (periods 1987 and 306 positions) of
  the queries and keys read `u` with phases that put their logit term's largest value at distance 1023.5, between the
  window's farthest key and the first key past it; pair 112 (which turns 0.32 rad over the window) reads `u` a quarter
  turn apart, a term `A sin(d theta)`. Over the queries that have a key at distance 1023
  (sequences of 1024 tokens or more), each edge head puts 0.37% to 16.1% of its mass on that key on average (uniform:
  0.098%).
- Self heads: the 4 query heads of 2 other key/value heads mix that head's key rows into their own (a share uniform on
  [0.3, 0.4]). They put 62.1% to 99.6% of a query's mass on its own key on average (other heads: 0.026% to
  6.2%).
- `_edgekeysall` cases (keyed on that suffix; cases added later do not carry it): the tokens at positions 1023 and 0
  modulo 1024 of sequences 0, 3, 6, ..., at 1022 and 1023 of sequences 1, 4, 7, ... and at 0 and 1 of sequences 2, 5,
  8, ... carry 2.5 times the ordinary component along `u`.
- Logits: the norms bound every logit by `256 x 1.0055084 x max(q_norm_weight) x max(k_norm_weight)` (1.0055084 =
  1 + 361/65536, the largest `cos^2 + sin^2` of the bfloat16 tables), 50.5 to 64.0 on the scored draws, below 88.7.
  The largest logit (float64 from the inputs, every row of every scored draw) is 15.67 to 30.47 per draw.

## Comparison

`out` uses `tolerance` with `atol` 0.15 and `rtol` 0 and no violations (each element within `0.15 + 2^-8 |y|` of the
reference), instead of the default `baseline_relative`, to opt out of its bias test: an implementation that normalizes
and rotates the queries and keys in float32 and rounds once exceeds that test's fallback allowance (`k` times the
baseline's mean error plus 5 times the candidate's error RMS over `sqrt(n)`) on 2 of the 122 scored draws at `k = 8`
(5 at `k = 2`), by up to 1.27 times. The rule: the baseline and every implementation tried (Transformers' eager attention with
bfloat16 logits; flash-style kernels with bfloat16 or float32 probabilities; fused projections; norms and rotary
embedding in float32 rounded once; float32 throughout) stays within the bound on the scored draws and 1210 fresh ones,
using at most 0.68 of `atol` (`max |err| - 2^-8 |y|`); and a single token row of the output zeroed or scaled by 0.8
exceeds the bound in every row of every one of those draws (the smallest row maximum `|y|` is 0.783).
