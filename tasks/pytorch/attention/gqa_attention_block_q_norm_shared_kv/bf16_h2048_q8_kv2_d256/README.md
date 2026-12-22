# Full-attention block of Gemma 3n E4B over reused keys and values, forward (bf16, hidden 2048, 8 query heads, 2 stored key/value heads of 256)

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`,
  its `text_config`); phase train; direction forward.
- Block: `Gemma3nTextAttention` (`src/transformers/models/gemma3n/modeling_gemma3n.py` lines 1162-1257 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the `full_attention` layers that reuse the
  keys and values layer 19 stores, `model.layers.{24, 29, 34}.self_attn` (no key or value projection; line 1223 reads
  `shared_kv_states["full_attention"]`). The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these 3
  blocks 0.59% of the model's training floor, 67% of it in the backward.
- Configuration: hidden size 2048, 8 query heads of 256 over the 2 stored key/value heads, `rms_norm_eps` 1e-6, softmax
  scale 1.0 (the module's `scaling`), `rope_theta` 1e6 over all 256 channels, no projection biases, no sliding window.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                     [seq_len, 8 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight         per head, over its 256 channels
q = q * cos + rotate_half(q) * sin                      rotate_half(x) = [-x[128:], x[:128]]
a[h] = softmax(q[h] k[h // 4]^T, causal) v[h // 4]      k = key_states, v = value_states; scale 1: no 1/sqrt(256)
out = a @ o_proj_weight^T                               [seq_len, 2048]
```

Inputs: `hidden_states` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 256]` (the model's full-attention rotary
tables at positions 0 .. seq_len - 1, shared by the batch, the two halves of each row equal); `key_states` and
`value_states` `[batch, 2, seq_len, 256]`, the storing layer's normalized, rotated keys and its normalized values as
`shared_kv_states["full_attention"]` holds them (there a transposed view, here contiguous); `q_proj_weight`
`[2048, 2048]`, `o_proj_weight` `[2048, 2048]`, `q_norm_weight` `[256]`. Output: `out` `[batch, seq_len, 2048]`. Every
tensor is bfloat16; nothing is mutated. The epsilon and the scale are constants of the block, not inputs. The task's
domain is what `inputs.py` draws (Inputs), where attention stays moderate (on the scored draws the largest logit is
20.86): no logit, and no row's sum of `exp(logit)` over up to 8192 keys, leaves float32's range. How a kernel computes
the function is free (the norm and rotary embedding in the projection's epilogue, flash attention).

## Reference

`reference.py` computes each sequence in float64: the q projection, the RMS norm of every query head times
`q_norm_weight`, the rotary embedding, the attention over the given keys and values one block of 1024 queries at a time
(softmax written out as `exp(x - max) / sum`) and the output projection; nothing is rounded. Check: on seeds 11 and 12 of
1 x 128, 3 x 129, 2 x 300, 1 x 1025 and 2 x 2049 from this task's generator, Transformers' `Gemma3nTextAttention`
(layer 24, given the keys and values as `shared_kv_states`, eager attention with the causal mask, float32 casts promoted
to float64) matched it to at most 2.3e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Gemma3nTextAttention.forward` (lines 1200-1257 with its decorator) in a layer that reuses
keys and values, on its training path with the default "sdpa" attention and the helpers it calls
(`Gemma3nRMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`, `sdpa_attention_forward`): the bfloat16 q projection;
each query head normalized in float32, times its float32 weight and rounded once to bfloat16; the rotary embedding in
bfloat16; `scaled_dot_product_attention` with `is_causal` and GQA (PyTorch's flash-attention kernel on the MI355X; the
causal mask the model builds is None here); the bfloat16 output projection. No production kernel computes this block
with its projections, query norm and rotary embedding, so the port is the baseline: **the score is the speedup over this
PyTorch port.** It is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.083 | 0.141 | 0.266 | 0.576 | 0.569 | 0.689 | 1.18 | 3.24 | 3.76 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 68 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 4096 and 4 x 8192. Correctness-only cases: both axes at their maximum (8 x 8192, whose full logits pass
2^31 elements; 4 x 8192 holds exactly 2^31); token counts at every residue modulo 32, sequence lengths at every residue
modulo 16, and token counts at every residue modulo 4 in each power-of-two band from 128 up; long sequences whose last
64-, 128- and 256-row tiles hold 1 row (1 x 4097, 1 x 7425, 8 x 7169), a few rows (1 x 7687, 6 x 7429) or one row short
of a tile (1 x 7935, 7 x 7167); lengths 1, 2 or 3 past a multiple of 1024 (1 x 1025, 2 x 1026, 3 x 1027, 8 x 7169), 2048
(2 x 2049) and 4096 (1 x 4097, 1 x 4098, 8 x 4099); lengths one short of 144, 160, 192 and 256; odd batches of short,
mid-length and long sequences; token counts above 4096 that are odd multiples of 16, 32, 64, 128, 256 and 512.
Cases whose sequence length is an odd multiple of a power of two from 64 to 2048, performance cases included: of 64
(1 x 192, 3 x 320, 2 x 1088, 1 x 8128, 8 x 7872), 128 (1 x 128, 8 x 128, 6 x 896, 1 x 4480), 256 (2 x 2816, 1 x 7936),
512 (1 x 2560, 4 x 7680), 1024 (8 x 1024, 3 x 7168) and 2048 (1 x 2048, 2 x 2048, 4 x 2048, 3 x 6144).

## Inputs

All drawn by `inputs.py`. Gemma 3n's checkpoint is under the Gemma license, so the weights take the configuration's
`initializer_range` and the hidden states the input norm's initialization.

- `cos`, `sin`: `Gemma3nRotaryEmbedding`'s full-attention tables, rounded to bfloat16.
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.25 z)` (z standard normal),
  normalized to unit mean square, plus a component of norm 3 along a random unit direction `u` (the residual stream's
  mean direction); in 4 random channels a random 1/32 of the tokens carry spikes of 8 times the median channel scale.
- `key_states`, `value_states`: the storing layer's, from an input drawn like `hidden_states` (same channel scales,
  `u` and spike channels) whose normal part is 0.8 times this layer's plus 0.6 times an independent draw: its k and v
  projections (normal, standard deviation 0.02) in bfloat16, each head RMS-normalized in float32, the keys times a key
  norm weight `0.125 exp(0.1 z)`, rounded to bfloat16, the keys rotated in bfloat16, as the module computes them.
- Weights: normal with standard deviation 0.02. `q_norm_weight` is `exp(0.1 z)`: with the keys' norm weight it keeps a
  random query-key pair's logit at a standard deviation of about 2, as attention in a trained model stays moderate.
- Long-range heads: in one random key/value head, rotary pairs 60 and 72 of the keys and of 2 of its 4 query heads read
  `u` at phases that put the largest term of their logits at distance 3000.
- Self heads: in the other key/value head, 2 of its 4 query heads add `m` times the storing layer's key projection rows
  of that head to their own (`m` uniform on [0.4, 0.6]), so through the correlated inputs a query puts a large share of
  its mass on its own key.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): the largest logit of a
  draw lies between 15.5 and 20.9; the two self heads put 0.460 to 0.998 of a query's mass on its own key (the mean over
  the queries of a draw; at most 0.067 in every other head), and on the draws with sequences longer than 4000 tokens the
  two long-range heads put 0.701 to 0.896 of the mass of the queries at positions 4000 and later on the keys 2000 to
  4000 positions back (0.342 to 0.495 under uniform attention).

## Comparison

`out` uses `tolerance` with `atol` 0.042 and `rtol` 0 and no violations (each element within `0.042 + 2^-8 |y|` of the
reference), instead of the default `baseline_relative`, which does not fit: with their errors doubled, implementations
that keep the logits in float32 but round at other points than the baseline failed it at `k = 8` and a violation
fraction of 2e-5 on 94 of the 136 scored draws. Two rules set `atol`. The baseline and every implementation tried that keeps the logits and softmax in
float32 (probabilities rounded to bfloat16 for the product with the values, normalized before or after it, or kept in
float32; the query norm and rotary embedding rounded where the module rounds them or once; the attention output kept in
float32 for the output projection; float32 throughout) stay within the bound with their errors doubled on the 136
scored draws and 2774 fresh ones: their largest `2 |err| - 2^-8 |y|` is 0.0355 (0.845 of `atol`). And one wrong token
row fails at every size: the reference rounded to bfloat16 with any one row scaled by 0.8 puts some element of that row
at least 0.0501 past `2^-8 |y|` on every one of those draws, the largest sizes included, which a whole-output `sqnr`
could not see at 65536 tokens. Transformers' eager attention, which rounds the logits to bfloat16, is not in the doubled
set: it passes every draw, its largest `|err| - 2^-8 |y|` 0.0328 (0.78 of `atol`).
