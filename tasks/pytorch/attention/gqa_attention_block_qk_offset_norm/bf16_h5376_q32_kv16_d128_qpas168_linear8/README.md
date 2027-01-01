# Global attention block of Gemma 3 27B, forward (bf16, hidden 5376, 32 query heads, 16 key/value heads of 128, scale 168^-0.5, linear RoPE x8)

## Census origin

- Subset `model`; model `gemma_3_27b` (`google/gemma-3-27b-it` at revision `005ad3404e59d6023443cb575daa05336842228a`,
  its `text_config`, with `Gemma3TextConfig`'s defaults for the fields it omits); phase train; direction forward.
- Block: `Gemma3Attention` (`src/transformers/models/gemma3/modeling_gemma3.py` lines 296-373 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the `full_attention` layers,
  `model.layers.{5, 11, ..., 59}.self_attn` (10 of the 62 layers). The Census v2 training inventory (MI355X, batch 1,
  4093 tokens) gives these 10 blocks 2.8% of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 5376, 32 query and 16 key/value heads of 128, `rms_norm_eps` 1e-6, softmax scale
  `query_pre_attn_scalar^-0.5` = 168^-0.5 (not `head_dim^-0.5`), linear RoPE (`rope_theta` 1e6, factor 8) over all 128
  channels, no projection biases, no logit softcapping, no sliding window.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                       [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                       [seq_len, 16 heads, 128]
v = hidden_states @ v_proj_weight^T                       [seq_len, 16 heads, 128]
q = q * (mean(q^2) + 1e-6)^-0.5 * (1 + q_norm_weight)     per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                        rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(168^-0.5 q[h] k[h // 2]^T, causal) v[h // 2]
out = a @ o_proj_weight^T                                 [seq_len, 5376]
```

Inputs: `hidden_states` `[batch, seq_len, 5376]`; `cos`, `sin` `[seq_len, 128]` (the model's full-attention rotary
tables at positions 0 .. seq_len - 1, shared by the batch, the two halves of each row equal); `q_proj_weight`
`[4096, 5376]`, `k_proj_weight` and `v_proj_weight` `[2048, 5376]`, `o_proj_weight` `[5376, 4096]`, `q_norm_weight` and
`k_norm_weight` `[128]` (the norms scale by `1 + weight`, Gemma's offset norm weight; the values are not normalized).
Output: `out` `[batch, seq_len, 5376]`. Every tensor is bfloat16; nothing is mutated. The epsilon and the scale are
constants of the block, not inputs. The task's domain is the input distributions under Inputs, on which every logit
(`168^-0.5 q . k`) stays below 21. How a kernel computes the function is free (fused projections, the norms and rotary
embedding in a projection's epilogue, flash attention).

## Reference

`reference.py` computes each sequence in float64: the projections, the RMS norms times `1 + weight`, the rotary
embedding with the given tables, the attention one block of 1024 queries at a time (softmax written out as
`exp(x - max) / sum`) and the output projection; nothing is rounded. Check: on seeds 11 and 12 of 1 x 128, 3 x 129,
2 x 300, 1 x 1025 and 2 x 2049 from this task's generator, Transformers' `Gemma3Attention` (layer 5, eager attention
with the causal mask, float32 casts promoted to float64) matched it to at most 4.3e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Gemma3Attention.forward` (lines 330-373 with its decorator) on its training path with the
default "sdpa" attention and the helpers it calls (`Gemma3RMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`,
`sdpa_attention_forward`): bfloat16 projections; each query and key head normalized in float32, times `1 + weight` in
float32 and rounded once to bfloat16; the rotary embedding in bfloat16; `scaled_dot_product_attention` with `is_causal`
and GQA (the mask `create_causal_mask` builds without padding is None); the bfloat16 output projection. No production
kernel computes this block with its projections, offset-weight norms and rotary embedding, so the port is the baseline:
**the score is the speedup over this PyTorch port.** It is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.201 | 0.459 | 0.698 | 1.29 | 1.87 | 1.92 | 2.64 | 8.33 | 10.0 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 54 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 4096 and 4 x 8192. Correctness-only cases: both axes at their maximum (8 x 8192, first); token counts at
every residue modulo 32, sequence lengths at every residue modulo 16, and token counts at every residue modulo 4 within
each power-of-two band from 128 up ([128, 256) to [32768, 65536]); long sequences whose last 64-, 128- and 256-row tiles
hold 1 row (1 x 7169, 8 x 6145), a few rows (1 x 7173, 7 x 7170) or one row short of a tile (1 x 8191, 7 x 7167); short
last 128-row tiles (1 to 31 rows) below and above 2048 tokens, alone and in batches; lengths 1, 2 or 3 past a multiple
of 512, 1024, 2048 and 4096, short (1 x 1025, 2 x 2050, 1 x 4097 to 1 x 4099) and in batches of 8; lengths one short of
144, 160, 192 and 256; odd batches of short, mid-length and long sequences; token counts above 4096 that are odd
multiples of 16 to 2048.

## Inputs

All drawn by `inputs.py`. Gemma 3's checkpoint is under the Gemma license, so the weights take the configuration's
`initializer_range` and the norm weights a synthetic spread, not trained statistics.

- `cos`, `sin`: `Gemma3RotaryEmbedding`'s full-attention tables (inverse frequencies `1e6^(-2i/128) / 8` in float32,
  rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.25 z)` (z standard normal),
  normalized to unit mean square, plus a component of norm 3 along a random unit direction `u` (the residual stream's
  mean direction); in 4 random channels a random 1/32 of the tokens carry spikes of 8 times the median channel scale.
- Weights: normal with standard deviation 0.02. `1 + q_norm_weight` and `1 + k_norm_weight` are `1.5 exp(0.1 z)`: their
  product, about 2.25, keeps a random query-key pair's logit at a standard deviation of about 2, and neither factor is
  near 1 or near its weight.
- Head roles, each in 4 random key/value heads and 1 of their 2 query heads: long-range heads (rotary pairs 20 and 26
  read `u` at phases that put the largest term of their logits at distance 3000), self heads (the query rows add `m`
  times the head's key rows, `m` uniform on [0.6, 0.9]) and slow heads (pairs 34 to 37, which turn 0.35 to 0.67 rad over
  8191 positions, read `u` a quarter turn apart in keys and queries, a logit term growing with distance).
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): the largest logit of a
  draw lies between 16.1 and 20.0; the self heads put 0.752 to 0.9997 of a query's mass on its own key (the mean over
  the queries of a draw; at most 0.065 in every other head); on the draws with sequences longer than 4000 tokens, of the
  mass of the queries at positions 4000 and later, the long-range heads put 0.664 to 0.876 on the keys 2000 to 4000
  positions back (0.342 to 0.495 under uniform attention) and the slow heads 0.439 to 0.630 on the oldest quarter of the
  keys (about 0.25 under uniform attention).

## Comparison

`out` uses `tolerance` with `atol` 0.125 and `rtol` 0 and no violations (each element within `0.125 + 2^-8 |y|` of the
reference `y`), instead of the default `baseline_relative`. Implementations that round at other points than the baseline
make errors independent of its own: the default bound (`k` 2, no violations) failed each one tried but float32
throughout on scored draws, and at `k = 8` Transformers' eager attention, which rounds the logits to bfloat16, failed 75
of the 108. Every query reads the same keys, so one that normalizes and rotates in float32 and rounds once shares a
rounding error across many rows: its mean error reached 0.93 of the bias test's fallback allowance at `k = 8`.

The rule: the baseline and every implementation tried stays within the bound on every draw with its errors doubled. They
are the eager module, float32 logits and softmax with probabilities rounded to bfloat16 for the product with the values
(normalized before or after it) or kept in float32, norms and rotary embedding rounded where the module rounds them or
once, fused projections, and float32 throughout. Over the 108 scored and 1356 fresh draws their largest
`2 |err| - 2^-8 |y|` is 0.1037 (the eager module; at most 0.074 for the others), 0.830 of `atol`. On every token row of
those draws some element of `y` is 1.02 or more in magnitude, so a row left zero or scaled by 0.8 fails the bound.
