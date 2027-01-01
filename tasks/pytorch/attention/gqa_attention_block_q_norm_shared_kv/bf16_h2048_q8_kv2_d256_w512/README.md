# Sliding-window attention block of Gemma 3n E4B in the layers that reuse stored keys and values, forward (bf16, hidden 2048, 8 query heads over 2 stored key/value heads of 256, window 512)

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`,
  its `text_config`); phase train; direction forward.
- Block: `Gemma3nTextAttention` (`src/transformers/models/gemma3n/modeling_gemma3n.py` lines 1162-1257 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 12 `sliding_attention` layers that
  reuse the keys and values layer 18 stores (`kv_sharing_modes` "reuse", `model.layers.{20-23, 25-28, 30-33}.self_attn`:
  no `k_proj`, `v_proj`, `k_norm` or `v_norm`; the module reads `shared_kv_states["sliding_attention"]`). The Census v2
  training inventory (MI355X, batch 1, 4093 tokens) gives these blocks 4.06% of the model's training floor, 66% of it in
  the backward: the forward is 1.37%.
- Configuration: `sliding_window` 512, `rms_norm_eps` 1e-6, `rope_local_base_freq` 1e4, scale 1, no biases.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 8 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight      per head, over its 256 channels
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[128:], x[:128]]
a[p, h] = softmax_j(q[p, h] . k[h // 4, j]) v[h // 4, j]   over the keys p - 511 <= j <= p (scale 1)
out = a @ o_proj_weight^T                            [seq_len, 2048]
```

Inputs: `hidden_states` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 256]` (the model's sliding-attention tables,
shared by the batch, equal halves); `key_states` (`k`) and `value_states` (`v`) `[batch, 2, seq_len, 256]`, the stored
keys and values as the module receives them (normalized, the keys rotated), given contiguous; `q_proj_weight`
`[2048, 2048]`, `o_proj_weight` `[2048, 2048]`, `q_norm_weight` `[256]`. Output: `out` `[batch, seq_len, 2048]`. Every
tensor is bfloat16; nothing is mutated. The epsilon, the window and the scale are constants of the operator.
`hidden_states` is the decoder layer's input RMS norm output, every token at about unit root mean square, as the cases
draw it.

## Reference

`reference.py` computes each sequence in float64: the q projection, the query norm, the rotary embedding, the attention
one block of 1024 queries at a time over the given keys and values its window reaches (softmax written out as
`exp(x - max) / sum`) and the output projection; nothing is rounded. Check: on seeds 11 and 12 (drawn on the CPU) of
1 x 130, 3 x 129, 1 x 512, 2 x 514 and 2 x 1023, Transformers' `Gemma3nTextAttention` for layer 20 in float64 (eager
attention with the mask `create_sliding_window_causal_mask` builds, the keys and values passed as
`shared_kv_states["sliding_attention"]`, float32 casts promoted) matched it to at most 1.5e-15 of the largest output
element.

## Baseline

`baseline/kernel.py` ports `Gemma3nTextAttention.forward` (lines 1200-1257, with its decorator) in a sliding-attention
layer that reuses stored keys and values, on its training path with the default "sdpa" attention, and the helpers it
calls (`Gemma3nRMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`, `repeat_kv`, `sdpa_attention_forward`), with the
mask `create_sliding_window_causal_mask` builds for "sdpa": none below 512 tokens (causal SDPA with GQA inside it), from
512 tokens a boolean `[batch, 1, seq_len, seq_len]` window mask with the key/value heads repeated. It runs a bfloat16 q
projection, each query head normalized in float32 and rounded once to bfloat16, the rotary embedding in bfloat16 and a
bfloat16 output projection, and is bitwise reproducible. No production kernel computes this block with its projections,
norm and rotary embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 4 x 2048 | 1 x 8192 | 3 x 4096 | 2 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.0838 | 0.141 | 0.176 | 0.359 | 0.933 | 1.07 | 2.01 | 2.45 | 3.79 | 6.25 | 7.25 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 70 cases. Eleven performance cases run from
128 to 32768 tokens: 1 x 128, 8 x 128, 1 x 512, 1 x 2048, the inventory point 1 x 4093, 4 x 2048, 1 x 8192, 3 x 4096,
2 x 8192, 8 x 4096 and 4 x 8192. Correctness-only cases: 8 x 8192; sequences one key shorter and one and four keys
longer than the window; long sequences ending in a last tile of 1 to 3 rows, 4 to 31 rows or one row short of a multiple
of 64, 128 and 256 rows (1 x 7169, 1 x 7170, 1 x 7190, 1 x 8191; 6 x 6913, 7 x 5891, 8 x 5128, 7 x 8191, 8 x 8191);
sequence lengths one, two and three rows past a multiple of 512, 1024, 2048 and 4096, short and long, alone and in
batches; odd and even batches of short, mid-length and long sequences whose lengths and token counts take every residue
modulo 32, the token counts every residue modulo 4 in each power-of-two range from 128 up; token counts that are odd
multiples of every power of two from 16 to 65536, and of each from 32 to 2048 between 4096 and 8192 and between 32768
and 65536. The largest timed case has 32768 tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`. Gemma 3n's checkpoint is under the Gemma license, so no statistics of its trained weights are
used: the projection weights take the configuration's `initializer_range`.

- `cos`, `sin`: `Gemma3nRotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output with its weight at its initialization (ones). Normal, each channel scaled
  by `exp(0.25 z)`, normalized to unit mean square, plus a component of norm 3 along a random direction `u` shared by
  every token (the residual stream's mean); in 4 random channels a random 1/32 of the tokens carry spikes of 8 times the
  median channel scale.
- `key_states`, `value_states`: the storing layer's, from its own input drawn like `hidden_states` (same channel scales,
  mean direction and spike channels): its key and value projections (normal, standard deviation 0.02) rounded to
  bfloat16, each head RMS-normalized in float32, the keys times a key norm weight `0.125 exp(0.1 z)`, rounded to
  bfloat16, and the keys rotated with the same tables in bfloat16, as the module computes them.
- Weights: normal with standard deviation 0.02; `q_norm_weight` is `exp(0.1 z)`. The key norm weight is 0.125 times its
  initialization: with unit norm weights a random query-key logit has a standard deviation of 16 and most rows are
  nearly one-hot; 0.125 brings it to about 2.
- Edge heads: in one random key/value head, two rotary pairs (40 and 54, periods 112 and 306 positions) of the storing
  layer's key rows and of 2 of its 4 query heads' rows read `u` (a component of norm 1 added to their random entries) at
  phases that put the largest term of their logits at distance 511.5, between the window's farthest key and the first
  key past it.
- On the scored draws the largest logit (float64 from the inputs, over every row of every sequence and head) is 16.13,
  far below 88.7, where `exp` overflows float32. Over the queries at positions 511 and later of the draws longer than
  600 tokens, the window's farthest key takes on average at least 0.87% of a row's mass in each edge head and at most
  0.29% in the other heads (0.195% under uniform attention).

## Comparison

`out` uses `tolerance` with `atol` 0.06 and `rtol` 0 (every element within 0.06 + 2^-8 |reference|, no violation
admitted; the bound has no bias test) instead of the default `baseline_relative`. Under `baseline_relative` a violation
fraction small enough that one wrong token row fails at 65536 tokens (below 1.5e-5) leaves implementations that round at
other points than the baseline no room for twice their errors: on fresh draws they put up to 9.2e-5 of the output past
the `k = 4` bound. The tolerance keeps both rules. `atol` is at least twice the largest error (beyond 2^-8 |reference|)
of the baseline and of implementations that round at fewer or other points (flash-style attention with the probabilities
rounded to bfloat16 before or after their normalization or kept in float32, the normalized and rotated queries rounded
once or kept in float32, a float32 q projection into the norm, a float32 attention output into the output projection,
float32 throughout) over the 140 scored and 1190 other draws (twice the largest is 0.0372), and below the change that
scaling any token row by 0.8 makes at its largest element on every one of those draws (at least 0.080; zeroing a row, at
least 0.40), so that one wrong token row fails at every size. Transformers' eager attention, which rounds the logits to
bfloat16, is not in that set: its errors stay within the bound on every one of those draws (0.58 of it at most), but not
doubled.
