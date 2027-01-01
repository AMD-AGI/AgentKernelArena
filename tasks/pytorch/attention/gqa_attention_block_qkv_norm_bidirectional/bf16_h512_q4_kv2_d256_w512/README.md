# EmbeddingGemma 2 sliding-window attention block, forward (bf16, hidden 512, 4 query heads, 2 key/value heads of 256, window of 512 either way)

## Census origin

- Subset `model`; model `embeddinggemma_2` (`google/embeddinggemma-2` at revision
  `f9972ac22e696a105c482202646979e33e4b5a1e`, its `text_config`); phase train; direction forward.
- Block: `EmbeddingGemma2Attention` (`src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py` lines
  309-389, with its decorator, of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 20
  `sliding_attention` layers of the text encoder (`layers.{0-4, 6-10, 12-16, 18-22}.self_attn`). The Census v2 training
  inventory (MI355X, encoders at batch 32 x 512) gives these blocks 34.7% of the model's training floor, 68% of it in
  the backward: the forward is 11.2%.
- Configuration: `sliding_window` 512, `rms_norm_eps` 1e-6, rotary base 1e4, softmax scale 1, no biases. An encoder:
  every token attends to the tokens of its own sequence at most 512 positions away, before or after it (up to 1025
  keys); there is no causal mask.

## Interface

Per sequence of `seq_len` tokens (training: no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 4 heads, 256]
k = hidden_states @ k_proj_weight^T                  [seq_len, 2 heads, 256]
v = hidden_states @ v_proj_weight^T                  [seq_len, 2 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight      per head, over its 256 channels; k likewise with k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                      per head, no weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[128:], x[:128]]; k likewise
a[p, h] = softmax_j(q[p, h] . k[j, h // 2]) v[j, h // 2]   over the keys |j - p| <= 512 (scale 1)
out = a @ o_proj_weight^T                            [seq_len, 512]
```

Inputs: `hidden_states` `[batch, seq_len, 512]` (the layer's `input_layernorm` output); `cos`, `sin` `[seq_len, 256]`
(the model's sliding-attention tables, shared by the batch, equal halves); `q_proj_weight` `[1024, 512]`,
`k_proj_weight`, `v_proj_weight` `[512, 512]`, `o_proj_weight` `[512, 1024]`, `q_norm_weight`, `k_norm_weight` `[256]`.
Output: `out` `[batch, seq_len, 512]`. Every tensor is bfloat16; nothing is mutated. The epsilon, the window and the
scale are constants of the operator.

## Reference

`reference.py` computes each sequence in float64: the projections, the three norms, the rotary embedding, the attention
one block of 1024 queries at a time over the keys within 512 positions of the block, masked to `|j - p| <= 512` (softmax
written out as `exp(x - max) / sum`), and the output projection; nothing is rounded. Check: on both seeds of 1 x 128,
1 x 129, 2 x 511, 1 x 513, 3 x 514, 1 x 1025, 2 x 1536 and 1 x 4093, Transformers' `EmbeddingGemma2Attention` in float64
(eager attention with the mask `create_bidirectional_sliding_window_mask` builds, float32 casts promoted) matched it to
at most 9.4e-15 of the largest output element, and `EmbeddingGemma2RotaryEmbedding` reproduced `cos` and `sin` bitwise.

## Baseline

`baseline/kernel.py` ports `EmbeddingGemma2Attention.forward` (lines 350-389) on its training path with the model's
default "sdpa" attention, the helpers it calls and the mask `create_bidirectional_sliding_window_mask` builds for
"sdpa": none below 512 tokens, from 512 tokens a boolean `[batch, 1, seq_len, seq_len]` window mask, where PyTorch's
memory-efficient attention computes every query-key pair and masks all but the window's. It runs bfloat16 projections,
each head normalized in float32 and rounded once, the rotary embedding in bfloat16 and a bfloat16 output projection, and
is bitwise reproducible. No production kernel computes this block with its projections, norms and rotary embedding, so
the port is the baseline: **the score is the speedup over this PyTorch port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 512 | 32 x 128 | 8 x 512 | 1 x 2048 | 1 x 4093 | 4 x 2048 | 32 x 512 | 16 x 1024 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.152 | 0.229 | 0.287 | 0.349 | 0.403 | 0.715 | 0.724 | 0.844 | 0.995 | 1.52 | 2.57 | 4.52 |

## Workloads

`batch` 1-32 sequences of `seq_len` 128-8192 tokens, 83 cases. Twelve performance cases run from 128 to 32768 tokens
(the table above; 32 x 512 is the inventory point). Correctness-only cases: sequences shorter than the window's radius,
at it and just past it (2 x 511, 1 x 513, 3 x 514, 5 x 515, 1 x 1025, 13 x 1026), between one and two windows and
longer; lengths 1 to 7 rows past a multiple of 512, 1024, 2048 and 4096, short and long, alone and in batches (up to
21 x 4103, 25 x 6145, 23 x 7169); odd multiples of each power of two from 64 to 2048, short and long, alone and in
batches (1 x 192 to 2 x 8128); long sequences one row short of a 64-, 128- and 256-row tile (1 x 8191, 8 x 8191,
32 x 8191); `[batch, 4, seq_len, seq_len]` logits just below and at 2^31 elements (8 x 8191, 8 x 8192) and past it
(29 x 4608 and larger); lengths at every residue modulo 16 whose last 128-row tile holds 1-3, 17-32, 33-63, 65-96 or
97-127 rows, and token counts at every residue modulo 32 and modulo 4 within each power-of-two range from 128 up, odd
multiples of each power of two from 16 to 2048 between 4096 and 8192, and of 32 to 2048 from 131072 up. The largest
checked case has 262112 tokens.

## Inputs

All drawn by `inputs.py`; weight scales from per-tensor statistics of the trained checkpoint (Apache-2.0), synthetic
activations.

- `cos`, `sin`: `EmbeddingGemma2RotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the `input_layernorm` RMS norm (epsilon 1e-6; weight log-normal with median 5 and log-spread 0.35, 2
  channels at 40) of a synthetic residual stream: normal, each channel scaled by `exp(0.5 z)`, 4 outlier channels at 8
  times the median scale, normalized to unit mean square, plus a component of norm 3 along a random direction `u` shared
  by every token. The first and last token of every sequence (`<bos>`, `<eos>`) lie almost entirely on 3 channels each,
  which are quiet in every other token.
- Weights: normal with the checkpoint's median standard deviations over the sliding layers (`q_proj` 0.044, `k_proj` and
  `v_proj` 0.0445, `o_proj` 0.0317); `q_norm_weight` `exp(0.1 z)`, `k_norm_weight` `0.125 exp(0.1 z)` (checkpoint:
  0.94-1.04 and 0.120-0.132, equal over a layer's channels).
- Head roles, in a random order per draw (random weights give nearly uniform attention). Edge heads: rotary pairs 4, 6,
  .., 80 of one key/value head's keys and of both its query heads read `u` (60% of each head's square norm) at phases
  that put the largest logit at distance +512.5 in one query head and -512.5 in the other, between the window's farthest
  key on that side and the first key past it. In the other group, rotary pairs 100-127 of the keys read `<bos>`'s and
  `<eos>`'s directions and one query head reads `u` there (a sink head), and pairs 0, 2, .., 46 of the keys and of the
  other query head read `u` at phases that put the largest logit at distance +1 or -1.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): a logit is at most
  `256 R max(q_norm_weight) max(k_norm_weight)`, with `R` the tables' largest `cos^2 + sin^2` (at most 1 + 361/65536),
  49.9 to 66.4 per draw; the largest logit is 27.92, so none nears 88.7. In sequences longer than 600 tokens the key 512
  positions away on an edge head's side takes on average at least 16.5% of a row's mass, against at most 0.44% in the
  other heads (uniform attention: 0.098%); the sink head puts 30.6% to 94.8% of the mass of the queries within reach on
  `<bos>`.

## Comparison

`out` uses `tolerance` with `atol` 0.09 and `rtol` 0 (every element within 0.09 + 2^-8 |reference|, no violation
admitted) instead of the default `baseline_relative`, to opt out of its bias test: every query of a sequence reads the
same keys and values and every token carries the residual stream's shared component, so rounding errors of the
normalized keys and values reach many output rows alike, and implementations that round at other points than the
baseline trip the bias test on 36 of the 166 scored draws where the baseline does not (up to 2.79 times its threshold).
The rule: `atol` is at least twice the largest error beyond 2^-8 |reference| of the baseline and of implementations that
round at fewer or other points (flash-style attention with float32 logits and the probabilities rounded to bfloat16
before or after their normalization or kept in float32, queries and keys normalized and rotated in float32 and rounded
once, float32 projections into the norms, float32 throughout) over the 166 scored and 980 other draws (twice the largest
is 0.0884), and below the change that zeroing any token row makes at its largest element (at least 0.453 on those
draws), so that a zeroed token row fails at every size; a row scaled by 0.8 fails wherever its largest element exceeds
0.459, every row of the scored draws but one. Transformers' eager attention, which rounds the logits to bfloat16, is not
in that set: its errors reach 0.120 and exceed 0.09 on 99 of those 1146 draws (34 of the 166 scored).
