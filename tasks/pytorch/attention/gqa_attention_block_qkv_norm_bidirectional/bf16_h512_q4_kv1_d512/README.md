# Full-attention block of EmbeddingGemma 2, forward (bf16, hidden 512, 4 query heads, 1 key/value head of 512, bidirectional)

## Census origin

- Subset `model`; model `embeddinggemma_2` (`google/embeddinggemma-2` at revision
  `f9972ac22e696a105c482202646979e33e4b5a1e`, the `text_config` of its `config.json`); phase train; direction forward.
- Block: `EmbeddingGemma2Attention` in the text encoder's 4 `full_attention` layers
  (`layers.{5, 11, 17, 23}.self_attn`), `src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py` lines
  309-389 (with its decorator) of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2
  training inventory (MI355X, encoders at batch 32 x 512 tokens) gives these 4 blocks 10.4% of the model's training
  floor, 69% of it in the backward.
- Configuration: hidden size 512, 4 query heads, `per_layer_config` head dim 512 and 1 key/value head, `rms_norm_eps`
  1e-6, default RoPE (`rope_theta` 1e6, all 512 channels), no biases, scale 1, no window. An encoder: every token
  attends to every token of its sequence (without padding, `create_bidirectional_mask` gives no mask).

## Interface

Per sequence of `seq_len` tokens (training: no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                     [seq_len, 4 heads, 512]
k = hidden_states @ k_proj_weight^T                     [seq_len, 1 head, 512]
v = hidden_states @ v_proj_weight^T                     [seq_len, 1 head, 512]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight         per head, over its 512 channels
k = k * (mean(k^2) + 1e-6)^-0.5 * k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                         no weight
q = q * cos + rotate_half(q) * sin                      rotate_half(x) = [-x[256:], x[:256]]; k likewise
a[h] = softmax(q[h] k^T) v                              every query head reads the one key/value head; scale 1,
                                                        over every key of the sequence (no causal mask)
out = a @ o_proj_weight^T                               [seq_len, 512]
```

Inputs: `hidden_states` `[batch, seq_len, 512]` (the layer's `input_layernorm` output); `cos`, `sin` `[seq_len, 512]`
(the model's full-attention tables, shared by the batch, the two halves of each row equal); `q_proj_weight`
`[2048, 512]`, `k_proj_weight`, `v_proj_weight` `[512, 512]`, `o_proj_weight` `[512, 2048]` (`[out, in]`);
`q_norm_weight`, `k_norm_weight` `[512]`. Output: `out` `[batch, seq_len, 512]`. Every tensor is bfloat16; nothing is
mutated. The epsilon and the scale are constants. The norms bound every logit by 512 R max|`q_norm_weight`|
max|`k_norm_weight`|, R = 1 + 361/65536 the largest cos^2 + sin^2 of the bfloat16 tables (reached from 131 positions);
the domain is norm weights that keep it at most 72, where no logit or row sum of `exp(logit)` leaves float32's range.
How a kernel computes the function is free (fused projections, flash attention, any tiling).

## Reference

`reference.py` computes each sequence in float64: the three projections, the RMS norm of every query, key and value head
(the queries and keys then times their weights), the rotary embedding, the attention one block of 1024 queries at a time
over every key (softmax written out as `exp(x - max) / sum`) and the output projection; nothing is rounded. Check: on
both scored draws of 1 x 128, 3 x 320, 7 x 149, 2 x 1026, 4 x 2048, 1 x 4097 and 1 x 8192, Transformers'
`EmbeddingGemma2Attention` (layer 5, eager attention, no mask, float32 casts promoted to float64) matched it to at most
4.4e-15 of the largest output, and `EmbeddingGemma2RotaryEmbedding` reproduced the drawn `cos` and `sin` bitwise.

## Baseline

`baseline/kernel.py` ports `EmbeddingGemma2Attention.forward` (lines 350-389) on its training path with Transformers'
`eager` attention and the functions it calls (`EmbeddingGemma2RMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`,
`repeat_kv`, `eager_attention_forward`, no mask): bfloat16 projections; each q, k and v head normalized in float32,
times its float32 weight (q and k) and rounded once to bfloat16; the rotary embedding in bfloat16; the key/value head
repeated for the 4 query heads; bfloat16 logits over every (query, key) pair of a sequence; the softmax in float32,
rounded to bfloat16; the probabilities times the values in bfloat16; the bfloat16 output projection. To bound memory the
attention runs on groups of sequences whose logits hold at most 2^30 elements. No production kernel computes this block
with its projections, three norms and rotary embedding, so the port is the baseline: **the score is the speedup over
this PyTorch port.** It is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 512 | 8 x 512 | 32 x 512 | 64 x 512 | 1 x 2048 | 4 x 2048 | 1 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.179 | 0.202 | 0.466 | 1.27 | 2.47 | 0.367 | 1.09 | 2.30 | 9.17 |

## Workloads

`batch` 1-64 sequences of `seq_len` 128-8192 tokens, 77 cases. Nine performance cases (above), from 128 to 32768 tokens.
Correctness-only cases: the axes' maxima with partial last tiles (up to 64 x 8191); attention logits just below and just
past 2^31 elements (8 x 8191, 9 x 7725); sequence lengths and token counts at every residue modulo 32, token counts at
every residue modulo 4 in each power-of-two band from [128, 256) to [32768, 65536), and last 128-token tiles of 1-3,
17-32, 33-63, 65-96 and 97-127 tokens, short and long; sequences whose last 64-, 128- and 256-row tiles hold 1 row, a
few rows or one row short of a tile, short and up to 8191 tokens, alone and in batches; sequences whose last 512- to
4096-row chunks hold 1 to 7 rows (lengths 513 to 7683, alone and in batches); sequence lengths that are odd multiples of
64, 128, 256, 512, 1024 and 2048 (192 to 8128); odd batches of short, mid-length and long sequences; two `_sharp` cases
(1 x 333, 8 x 7777; Inputs). The largest timed case has 32768 tokens, the largest checked one 524224.

## Inputs

All drawn by `inputs.py`; the scales are set beside per-tensor statistics of the trained checkpoint's full-attention
layers (`google/embeddinggemma-2` at the pinned revision, Apache-2.0).

- `cos`, `sin`: the model's full-attention tables (frequencies `1e6^(-2i / 512)`, i < 256), in bfloat16.
- `hidden_states`: the input RMS norm's output: normal, each channel scaled by `exp(0.25 z)` (z standard normal), unit
  mean square, plus a component of norm 3 along a random direction `u` (the residual stream's mean direction), all times
  3 (the trained `input_layernorm` weights' medians are 2.45 to 3.37); in 4 random channels a random 1/32 of the tokens
  carry spikes of 8 times the median channel scale.
- Weights: normal with standard deviations 0.043 (`q_proj`), 0.034 (`k_proj`), 0.045 (`v_proj`) and 0.0228 (`o_proj`)
  (trained: 0.0423-0.0461 for q, k and v, whose scale the norms remove; 0.0212-0.0231 for o); `q_norm_weight` and
  `k_norm_weight` are `m exp(0.1 z)` with the checkpoint's `m` (1.0 and 0.0625) and z limited to [-4, 4], which keeps
  the logit bound at most 72.
- Self heads: 2 random query heads mix the key rows into their own (a share uniform on [0.25, 0.32]) and put 16.9% to
  97.2% of a query's mass on its own key on average over a draw's queries (the other heads at most 1.1%; draws without
  `_sharp`), so a query that is not computed, a key that is left out and a query that reads another sequence's or
  another position's key each change some rows. The other 2 heads spread their mass over the whole sequence.
- `_sharp` cases: the first self head's query rows are its key rows, the second's are as drawn, and the norm weights are
  `exp(0.02 z)` in the ratio above, scaled to a logit bound of 71.5 (before bfloat16 rounding): that head's own-key
  logits near the domain's edge.
- Logits: the bound is 52.7 to 71.7 on the scored draws; the largest logit (float64 from the inputs, every row of every
  scored draw) is 11.424 to 16.354 per draw, 62.150 to 63.593 on the `_sharp` draws.

## Comparison

`out` uses `tolerance` with `atol` 0.125 and `rtol` 0 and no violations (each element within `0.125 + 2^-8 |y|` of the
reference) instead of the default `baseline_relative`. The baseline rounds the logits to bfloat16, as Transformers'
eager attention does, so implementations that keep them in float32 make independent errors of their own: under
`baseline_relative` at `k` 8 with no violations, the SDPA module and flash-style kernels fail 34 to 45 of the 154 scored
draws (largest errors 1.68 times that bound). The rule: the baseline and every implementation tried (Transformers' SDPA
module; flash-style kernels with float32 logits and softmax, the probabilities rounded to bfloat16 before or after their
normalization or kept in float32; the projections, norms and rotary embedding in float32 rounded once; a float32
attention output into a float32 output projection; float32 throughout) stays within the bound on every draw with its
errors doubled: over the 154 scored draws and 3292 fresh ones their largest `2 |err| - 2^-8 |y|` is 0.1056 (0.844 of
`atol`), the baseline's on a `_sharp` draw. Unlike a whole-output SQNR, the bound fails one zeroed token row at every
size: every row of every scored draw has an element of magnitude 0.343 or more.
