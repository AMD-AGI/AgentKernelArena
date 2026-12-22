# Sliding-window attention block of Gemma 3 27B, forward (bf16, hidden 5376, 32 query heads, 16 key/value heads of 128, scale 168^-0.5, window 1024)

## Census origin

- Subset `model`; model `gemma_3_27b` (`google/gemma-3-27b-it` at revision `005ad3404e59d6023443cb575daa05336842228a`,
  the `text_config` of its `config.json`, with `Gemma3TextConfig`'s defaults for the fields it omits); phase train;
  direction forward.
- Block: `Gemma3Attention` in its 52 `sliding_attention` layers (`model.layers.{0-4, 6-10, ..., 60-61}`),
  `src/transformers/models/gemma3/modeling_gemma3.py` lines 296-373 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these 52 blocks 19.6% of the model's training floor, 66% of it in the backward.
- Configuration: hidden size 5376, 32 query and 16 key/value heads of 128, `query_pre_attn_scalar` 168 (softmax scale
  168^-0.5), `sliding_window` 1024, `rms_norm_eps` 1e-6, default RoPE with theta 1e4 over all 128 channels, no
  projection biases. The query and key norms scale by `1 + weight`; the values are not normalized.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                       [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                       [seq_len, 16 heads, 128]
v = hidden_states @ v_proj_weight^T                       [seq_len, 16 heads, 128]
q = q * (mean(q^2) + 1e-6)^-0.5 * (1 + q_norm_weight)     per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                        rotate_half(x) = [-x[64:], x[:64]]; k likewise
for the query at position p in head h (key/value head g = h // 2), over the keys j with p - 1024 < j <= p:
  a[p, h] = softmax_j(168^-0.5 * q[p, h] . k[j, g]) v[j, g]
out = a @ o_proj_weight^T                                 [seq_len, 5376]
```

Inputs: `hidden_states` `[batch, seq_len, 5376]`; `cos`, `sin` `[seq_len, 128]` (the model's sliding-attention rotary
tables, shared by the batch, the two halves of each row equal); `q_proj_weight` `[4096, 5376]`, `k_proj_weight` and
`v_proj_weight` `[2048, 5376]`, `o_proj_weight` `[5376, 4096]`, `q_norm_weight` and `k_norm_weight` `[128]`. Output:
`out` `[batch, seq_len, 5376]`. Every tensor is bfloat16; nothing is mutated. The epsilon and the scale are constants
of the task.

## Reference

`reference.py` computes each sequence in float64 as above, one block of 1024 queries at a time against the keys its
window reaches, the softmax written out as `exp(x - max) / sum`; nothing is rounded. Check: on CPU draws of this task's
generator (seeds 0 and 1 of 1 x 130, 3 x 129, 2 x 1030 with the `_edgekeysall` structure and 1 x 2100), Transformers'
`Gemma3Attention` (layer 0, eager attention, its float32 casts promoted to float64) matched it to at most 2.3e-15 of
the largest output.

## Baseline

`baseline/kernel.py` ports `Gemma3Attention.forward` (lines 330-373) on its training path with the model's default
"sdpa" attention and the helpers it calls, and builds the mask as `create_sliding_window_causal_mask` builds it for
"sdpa" without padding: none below 1024 tokens (causal SDPA), a boolean sliding-window mask from 1024 tokens on. It
rounds where the module rounds: bfloat16 projections, each q and k head normalized in float32, times `1 + weight` and
rounded to bfloat16, the rotary embedding in bfloat16, `scaled_dot_product_attention`, the bfloat16 output projection.
No production kernel computes this block with its projections, offset norms, rotary embedding and window, so the port
is the baseline: **the score is the speedup over this PyTorch port.** From 1024 tokens on its attention scores every
query against every key of its sequence and masks all but the window, so its time grows with `seq_len^2`, the block's
necessary work with `seq_len`.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 1 x 8192 | 4 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.202 | 0.456 | 0.876 | 1.95 | 2.20 | 5.29 | 7.02 | 20.2 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 58 cases. Eight performance cases run from
128 to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens two ways (1 x 8192,
8 x 1024), 4 x 4096 and 4 x 8192. Correctness-only cases: both axes at their maximum (8 x 8192); lengths below the
window (128 to 1023), at 1024 and just past it (1025 to 1029); token counts at every residue modulo 32 overall and at
every residue modulo 4 within each power-of-two range from 128 up (`[128, 256)` to `[32768, 65536]`), lengths at every
residue modulo 16; odd batches of short, mid-length and long sequences (5 x 128 to 7 x 7753); sequences that end 1, 2 or
3 rows past a multiple of 256 rows, alone (1 x 1025, 1 x 1027, 1 x 2050, 1 x 4097, 1 x 4098, 1 x 4099) and in batches
(2 x 514, 3 x 4099, 5 x 4097, 5 x 4098, 6 x 6145, 7 x 4867), or one row short of a multiple of 1024 rows (2 x 1023) or
of 8192 rows (1 x 8191, 8 x 8191); lengths that are odd multiples of 64 rows, short and long, alone and in batches
(1 x 192, 3 x 320, 2 x 1088, 1 x 8128, 7 x 8128), and of 128 to 2048 rows (5 x 7040, 1 x 7936, 1 x 7680, 2 x 3072,
3 x 6144); last 128-row query tiles of 1 to 31 rows in 25 cases from 136 to 36870 tokens, in sequences below and above
2048 tokens; and three `_edgekeysall` cases (3 x 1029, 3 x 4099, 3 x 8192; Inputs) that probe the window's edge at the
start and end of every query tile and the end of every key tile. The largest timed case has 32768 tokens, the largest
checked one 65536.

## Inputs

All drawn by `inputs.py`. The checkpoint's license rules out statistics of its weights, so the weights are synthetic.

- `cos`, `sin`: `Gemma3RotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output at its initial weight (`1 + weight` = 1): normal, each channel scaled by
  `exp(0.25 z)`, unit mean square, plus a component of norm 3 along a random direction `u` (the residual stream's mean);
  in 4 random channels 1 in 32 tokens spike to 8 times the median channel scale.
- Weights: normal with standard deviation 0.02 (the configuration's `initializer_range`); `1 + q_norm_weight` and
  `1 + k_norm_weight` are `1.5 exp(0.1 z)`.
- Edge heads: in 2 random key/value heads (4 query heads), rotary pairs 20 and 27 (periods 112 and 306 positions) of
  the queries and keys read `u` with phases that put their logit term's largest value at distance 1023.5, between the
  window's farthest key and the first key past it; pair 56 (which turns 0.32 rad over the window) reads `u` a quarter
  turn apart, a term `A sin(d theta)`. Over the queries that have a key at distance 1023, each edge head puts 2.3% to
  4.0% of its mass on that key on average in sequences of 4096 tokens or more (uniform attention: 0.098%; the other
  heads at most 0.13%).
- Self heads: the 4 query heads of two other key/value heads mix that head's key rows into their own (a share uniform
  on [0.36, 0.44]) and put 39.7% to 95.0% of a query's mass on its own key on average (other heads: 0.02% to 6.0%).
- `_edgekeysall` cases (keyed on that suffix; cases added later do not carry it): the tokens at positions 1023 and 0
  modulo 1024 of sequences 0, 3, 6, ..., at 1022 and 1023 of sequences 1, 4, 7, ... and at 0 and 1 of sequences 2, 5,
  8, ... carry 2.5 times the ordinary component along `u`.
- The largest logit (float64 from the inputs, every row of every scored draw) is 13.107 to 18.767 per draw.

## Comparison

`out` uses `tolerance` with `atol` 0.15 and `rtol` 0 and no violations (each element within `0.15 + 2^-8 |y|` of the
float64 reference `y`, every element finite), instead of the default `baseline_relative`, to opt out of its bias test.
Many queries read the same strongly attended keys (a self head's own key, the edge heads' keys at the window's edge),
so an implementation that rounds the normalized and rotated queries and keys at other points than the module shares
their rounding errors across rows: on the 116 scored draws and 1752 fresh ones, the bias test rejected one that
normalizes and rotates in float32 and rounds once on 15 draws. The bound keeps two rules on those draws and 125 more
fresh draws of the largest cases: the baseline and every implementation tried that keeps the logits in float32
(bfloat16 or float32 probabilities, fused projections, norms and rotary embedding in float32 rounded once, float32
throughout) stays within it with its errors doubled (the largest `2 |err| - 2^-8 |y|` is 0.1381), and every token row
of the baseline's output, scaled by 0.8 or set to zero, fails it (on each such row the largest `|err| - 2^-8 |y|` is at
least 0.1698). The rule's set leaves out Transformers' eager attention, which rounds the logits to bfloat16: it stays
within the bound on every draw (its largest `|err| - 2^-8 |y|` is 0.0892), but not with its errors doubled.
