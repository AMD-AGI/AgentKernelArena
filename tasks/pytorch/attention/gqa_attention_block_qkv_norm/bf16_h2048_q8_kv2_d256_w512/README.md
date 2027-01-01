# Sliding-window attention block of Gemma 3n E4B, forward (bf16, hidden 2048, 8 query heads, 2 key/value heads of 256, window 512)

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`,
  its `text_config`); phase train; direction forward.
- Block: `Gemma3nTextAttention` (`src/transformers/models/gemma3n/modeling_gemma3n.py` lines 1162-1257 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 16 `sliding_attention` layers that
  compute their own keys and values (`model.layers.{0-3, 5-8, 10-13, 15-18}.self_attn`). The Census v2 training
  inventory (MI355X, batch 1, 4093 tokens) gives these blocks 6.61% of the model's training floor, 67% of it in the
  backward: the forward is 2.17%.
- Configuration: hidden size 2048, 8 query and 2 key/value heads of 256, `sliding_window` 512, `rms_norm_eps` 1e-6, the
  sliding layers' rotary base `rope_local_base_freq` 1e4, softmax scale 1 (`scaling`), no projection biases.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 8 heads, 256]
k = hidden_states @ k_proj_weight^T                  [seq_len, 2 heads, 256]
v = hidden_states @ v_proj_weight^T                  [seq_len, 2 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight      per head, over its 256 channels; k likewise with k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                      per head, no weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[128:], x[:128]]; k likewise
a[p, h] = softmax_j(q[p, h] . k[j, h // 4]) v[j, h // 4]   over the keys p - 511 <= j <= p (scale 1)
out = a @ o_proj_weight^T                            [seq_len, 2048]
```

Inputs: `hidden_states` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 256]` (the model's sliding-attention tables,
shared by the batch, equal halves); `q_proj_weight` `[2048, 2048]`, `k_proj_weight`, `v_proj_weight` `[512, 2048]`,
`o_proj_weight` `[2048, 2048]`, `q_norm_weight`, `k_norm_weight` `[256]`. Output: `out` `[batch, seq_len, 2048]`. Every
tensor is bfloat16; nothing is mutated. The epsilon, the window and the scale are constants of the operator.
`hidden_states` is the decoder layer's input RMS norm output, every token at about unit root mean square, as the cases
draw it.

## Reference

`reference.py` computes each sequence in float64: the projections, the three norms, the rotary embedding, the attention
one block of 1024 queries at a time over the keys its window reaches (softmax written out as `exp(x - max) / sum`) and
the output projection; nothing is rounded. Check: on seeds 11 and 12 of 1 x 130, 3 x 129, 1 x 512, 2 x 514 and 2 x 1023
(the last three straddle the window), Transformers' `Gemma3nTextAttention` in float64 (eager attention with the mask
`create_sliding_window_causal_mask` builds, float32 casts promoted) matched it to at most 3.4e-15 of the largest output
element.

## Baseline

`baseline/kernel.py` ports `Gemma3nTextAttention.forward` (lines 1200-1257, with its decorator) in a sliding-attention
layer with its own keys and values, on its training path with the default "sdpa" attention, and the helpers it calls
(`Gemma3nRMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`, `repeat_kv`, `sdpa_attention_forward`), with the mask
`create_sliding_window_causal_mask` builds for "sdpa": none below 512 tokens (causal SDPA with GQA inside it), from 512
tokens a boolean `[batch, 1, seq_len, seq_len]` window mask with the key/value heads repeated, where PyTorch's
memory-efficient attention computes every query-key pair and masks all but the window's. It runs bfloat16 projections,
each head normalized in float32 and rounded once to bfloat16, the rotary embedding in bfloat16 and a bfloat16 output
projection, and is bitwise reproducible. No production kernel computes this block with its projections, norms and rotary
embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 4 x 2048 | 1 x 8192 | 3 x 4096 | 2 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.154 | 0.227 | 0.253 | 0.460 | 1.08 | 1.27 | 2.20 | 2.72 | 4.13 | 6.93 | 8.00 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 71 cases. Eleven performance cases run from
128 to 32768 tokens: 1 x 128, 8 x 128, 1 x 512, 1 x 2048, the inventory point 1 x 4093, 4 x 2048, 1 x 8192, 3 x 4096,
2 x 8192, 8 x 4096 and 4 x 8192. Correctness-only cases: both axes at their maximum (8 x 8192); sequences one key
shorter and one to four keys longer than the window (2 x 511, 3 x 513, 8 x 516); long sequences ending in a 1-, 2-, 3-,
12-, 30- or 31-row tile, or one row short of a multiple of 64, 128 and 256 rows, alone and in batches up to the largest
such token counts (1 x 7937, 1 x 7938, 1 x 7948, 1 x 7966, 1 x 8191, 8 x 7937, 6 x 7169, 5 x 7939, 4 x 7967, 7 x 8191,
8 x 8191); sequence lengths that are odd multiples of 64 (1 x 192, 3 x 320, 1 x 8128, 8 x 8128) and of each power of two
from 128 to 2048 (5 x 384, 3 x 8064, 1 x 3840, 2 x 7680, 1 x 7168 and 3 x 6144 among them); lengths 1, 2 and 3 past a
multiple of 2048, and of 4096, alone and in batches (1 x 2049, 2 x 2050, 3 x 2051, 1 x 4097, 2 x 4098, 3 x 4099,
2 x 6145, 1 x 6147); short, mid-length and long sequences in odd and even batches whose sequence lengths and token
counts, with the performance cases', take every residue modulo 32, the token counts every residue modulo 4 within each
power-of-two range from 128 up; and odd multiples of 16 to 512 tokens above 4096. The largest timed case has 32768
tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`. Gemma 3n's checkpoint is under the Gemma license, so no statistics of its trained weights are
used: the projection weights take the configuration's `initializer_range`.

- `cos`, `sin`: `Gemma3nRotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output with its weight at its initialization (ones). Normal, each channel scaled
  by `exp(0.25 z)`, normalized to unit mean square, plus a component of norm 3 along a random direction `u` shared by
  every token (the residual stream's mean); in 4 random channels a random 1/32 of the tokens carry spikes of 8 times the
  median channel scale.
- Weights: normal with standard deviation 0.02. `q_norm_weight` is `exp(0.1 z)` and `k_norm_weight` `0.125 exp(0.1 z)`:
  with unit norm weights a random query-key pair's logit has a standard deviation of 16 and most rows are nearly
  one-hot; the product 0.125 brings it to about 2.
- Edge heads: in one random key/value head, two rotary pairs (40 and 54, periods 112 and 306 positions) of the key rows
  and of 2 of its 4 query heads' rows read `u` (a component of norm 1 added to their random entries) at phases that put
  the largest term of their logits at distance 511.5, between the window's farthest key and the first key past it.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): a logit is at most
  `256 R max(q_norm_weight) max(k_norm_weight)`, with `R` the tables' largest `cos^2 + sin^2` (at most 1 + 361/65536),
  49.3 to 65.7 per draw, and the largest logit (float64, every row of every scored draw) is 16.68, so no logit nears
  88.7, where `exp` overflows float32. Over the queries past the window of the draws longer than 600 tokens, the
  window's farthest key takes on average at least 0.86% of a row's mass in each edge head and at most 0.27% in the other
  heads (0.195% under uniform attention).

## Comparison

`out` uses `tolerance` with `atol` 0.07 and `rtol` 0 (every element within 0.07 + 2^-8 |reference|, no violation
admitted) instead of the default `baseline_relative`, to opt out of its bias test. Every query of a sequence reads the
same keys and values, so their rounding errors are shared by many output rows and reach the output's mean through
`o_proj_weight`'s column means; implementations that round the normalized keys and values at other points than the
baseline then trip the bias test on draws where the baseline does not (one rounding the projections into the norms once,
on 6 of 556 draws measured, past the fallback allowance at `k = 8` on one). The tolerance has no bias test. The rule:
`atol` is at least twice the largest error (beyond 2^-8 |reference|) of the baseline and of implementations that round
at fewer or other points (flash-style attention with the probabilities rounded to bfloat16 before or after their
normalization or kept in float32, the normalized and rotated queries and keys rounded once or kept in float32, float32
projections into the norms, a float32 attention output into the output projection, float32 throughout), over the 142
scored and 2802 other draws (twice the largest is 0.0639, the module's rounding on a fresh 8 x 8192 draw), and below the
change that scaling a token row by 0.8 makes at its largest element (at least 0.080; zeroing a row, at least 0.40), so
that one wrong token row fails at every size. Transformers' eager attention, which rounds the logits to bfloat16, is not
in that set: its errors stay within the bound on every one of those draws (0.67 of it at most), but not doubled.
