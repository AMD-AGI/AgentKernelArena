# Full-attention block of Gemma 3n E4B, forward (bf16, hidden 2048, 8 query heads, 2 key/value heads of 256)

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`,
  its `text_config`); phase train; direction forward.
- Block: `Gemma3nTextAttention` (`src/transformers/models/gemma3n/modeling_gemma3n.py` lines 1162-1257 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the `full_attention` layers that compute
  their own keys and values, `model.layers.{4, 9, 14, 19}.self_attn` (layer 19 also hands its keys and values to the
  layers that reuse them, which does not change its output). The Census v2 training inventory (MI355X, batch 1, 4093
  tokens) gives these 4 blocks 1.09% of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 2048, 8 query and 2 key/value heads of 256, `rms_norm_eps` 1e-6, softmax scale 1.0 (the
  module's `scaling`), `rope_theta` 1e6 over all 256 channels, no projection biases, no sliding window.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                     [seq_len, 8 heads, 256]
k = hidden_states @ k_proj_weight^T                     [seq_len, 2 heads, 256]
v = hidden_states @ v_proj_weight^T                     [seq_len, 2 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight         per head, over its 256 channels; k likewise with k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                         per head, no weight
q = q * cos + rotate_half(q) * sin                      rotate_half(x) = [-x[128:], x[:128]]; k likewise
a[h] = softmax(q[h] k[h // 4]^T, causal) v[h // 4]      scale 1: no 1/sqrt(256)
out = a @ o_proj_weight^T                               [seq_len, 2048]
```

Inputs: `hidden_states` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 256]` (the model's full-attention rotary
tables at positions 0 .. seq_len - 1, shared by the batch, the two halves of each row equal); `q_proj_weight`
`[2048, 2048]`, `k_proj_weight` and `v_proj_weight` `[512, 2048]`, `o_proj_weight` `[2048, 2048]`, `q_norm_weight` and
`k_norm_weight` `[256]`. Output: `out` `[batch, seq_len, 2048]`. Every tensor is bfloat16; nothing is mutated. The
epsilon and the scale are constants of the block, not inputs. The norms bound every logit by 256 R max|`q_norm_weight`|
max|`k_norm_weight`|, R = 1 + 361/65536 the largest cos^2 + sin^2 of the bfloat16 tables (the longer cases' tables reach
it). The task's domain is norm weights that keep this bound at most 72 (on the scored draws it is at most 68.0), as
trained norm weights keep attention moderate (Inputs): there no logit, and no row's sum of `exp(logit)` over up to 8192
keys, leaves float32's range. How a kernel computes the function is free (fused projections, the norms and rotary
embedding in a projection's epilogue, flash attention).

## Reference

`reference.py` computes each sequence in float64: the three projections, the RMS norm of every query, key and value
head, the rotary embedding, the attention one block of 1024 queries at a time (softmax written out as
`exp(x - max) / sum`) and the output projection; nothing is rounded. Check: on seeds 11 and 12 of 1 x 128, 3 x 129,
2 x 300, 1 x 1025 and 2 x 2049 from this task's generator, Transformers' `Gemma3nTextAttention` (layer 4, eager
attention with the causal mask, float32 casts promoted to float64) matched it to at most 4.9e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Gemma3nTextAttention.forward` (lines 1200-1257 with its decorator) on its training path with
the default "sdpa" attention and the helpers it calls (`Gemma3nRMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`,
`sdpa_attention_forward`): bfloat16 projections; each query, key and value head normalized in float32, times its float32
weight (queries and keys) and rounded once to bfloat16; the rotary embedding in bfloat16; `scaled_dot_product_attention`
with `is_causal` and GQA (PyTorch's flash-attention kernel on the MI355X; the mask `create_causal_mask` builds without
padding is None); the bfloat16 output projection. No production kernel computes this block with its projections, three
norms and rotary embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.** It is
bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.154 | 0.229 | 0.366 | 0.697 | 0.752 | 0.873 | 1.35 | 3.75 | 4.27 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 62 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 4096 and 4 x 8192. Correctness-only cases: both axes at their maximum (8 x 8192, whose full logits pass
2^31 elements; 4 x 8192 holds exactly 2^31); token counts at every residue modulo 32, sequence lengths at every residue
modulo 16, and token counts at every residue modulo 4 within each power-of-two band from 128 up ([128, 256) to [32768,
65536]); long sequences whose last 64-, 128- and 256-row tiles hold 1 row (1 x 4097, 1 x 7425, 8 x 7169), a few rows
(1 x 7687, 6 x 7429) or one row short of a tile (1 x 7935, 7 x 7167); lengths one short of 144, 160, 192 and 256;
sequence lengths that are odd multiples of 64 (1 x 192, 3 x 320, 2 x 1088, 1 x 4160, 1 x 8128, 7 x 8128) and of each
power of two from 128 to 2048 (6 x 896, 1 x 4480; 2 x 2816; 1 x 2560, 3 x 7680; 5 x 3072; 3 x 6144); odd batches of
short, mid-length and long sequences; token counts above 4096 that are odd multiples of 16, 32, 64, 128, 256 and 512.

## Inputs

All drawn by `inputs.py`. Gemma 3n's checkpoint is under the Gemma license, so the weights take the configuration's
`initializer_range` and the hidden states the input norm's initialization, not trained statistics.

- `cos`, `sin`: `Gemma3nRotaryEmbedding`'s full-attention tables (inverse frequencies in float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.25 z)` (z standard normal),
  normalized to unit mean square, plus a component of norm 3 along a random unit direction `u` (the residual stream's
  mean direction); in 4 random channels a random 1/32 of the tokens carry spikes of 8 times the median channel scale.
- Weights: normal with standard deviation 0.02. `q_norm_weight` is `exp(0.1 z)` and `k_norm_weight` `0.125 exp(0.1 z)`:
  the product of the two, about 0.125, keeps a random query-key pair's logit at a standard deviation of about 2, as
  attention in a trained model stays moderate (with both weights at their initialization 1 it would be 16 and every row
  nearly one-hot).
- Long-range heads: in one random key/value head, rotary pairs 60 and 72 of the keys and of 2 of its 4 query heads read
  `u` at phases that put the largest term of their logits at distance 3000.
- Self heads: in the other key/value head, 2 of its 4 query heads add `m` times that head's key rows to their own (`m`
  uniform on [0.3, 0.5]), so a query puts a large share of its mass on its own key.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): the largest logit of a
  draw lies between 15.10 and 21.11; the two self heads put 0.414 to 0.999 of a query's mass on its own key (the mean
  over the queries of a draw; at most 0.067 in every other head), and on the draws with sequences longer than 4000
  tokens the two long-range heads put 0.682 to 0.888 of the mass of the queries at positions 4000 and later on the keys
  2000 to 4000 positions back (0.342 to 0.495 under uniform attention).

## Comparison

`out` uses `tolerance` with `atol` 0.055 and `rtol` 0 and no violations (each element within `0.055 + 2^-8 |y|` of the
reference), instead of the default `baseline_relative`, to opt out of its bias test. Every query reads the same keys and
values, so an implementation that rounds the normalized and rotated queries and keys at other points than the module, or
keeps the attention output in float32, shares one rounding error across many rows; that error reaches the output's mean
through `o_proj_weight`'s column means, and such an implementation reached 0.911 of the bias test's fallback allowance
at `k = 8` on a scored draw (4 x 8192) where the baseline's own mean error was small. The rule: the baseline and every
implementation tried that keeps the logits and softmax in float32 (probabilities rounded to bfloat16 for the product
with the values, normalized before or after it, or kept in float32; the norms and rotary embedding rounded where the
module rounds them or once; fused projections; float32 throughout) stays within the bound on every draw with its errors
doubled: over the 124 scored draws and 2688 fresh ones their largest `|err| - 2^-8 |y|` is 0.0239 (0.434 of `atol`).
Transformers' eager attention, which rounds the logits to bfloat16, is not in that set: it passes every draw (its
largest 0.0310, 0.564 of `atol`), but not with its errors doubled.
