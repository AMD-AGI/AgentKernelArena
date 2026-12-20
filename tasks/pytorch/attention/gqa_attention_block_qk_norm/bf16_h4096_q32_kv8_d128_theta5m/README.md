# Attention block of Qwen3-VL-8B's text model, forward (bf16, hidden 4096, 32 query heads, 8 key/value heads of 128, theta 5e6)

## Census origin

- Subset `model`; model `qwen3_vl_8b` (`Qwen/Qwen3-VL-8B-Instruct` at revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, its `text_config`); phase train; direction forward.
- Block: `Qwen3VLTextAttention` (`model.language_model.layers.*.self_attn`,
  `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py` lines 464-535 with its decorator, of huggingface/transformers
  at `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  its 36 blocks 26.4% of the model's training floor, 68% of it in the backward.
- Configuration: `hidden_size` 4096, 32 query and 8 key/value heads of 128, `rms_norm_eps` 1e-6, no attention bias,
  `rope_theta` 5e6 with the interleaved multimodal RoPE, computed outside the block (`Qwen3VLTextRotaryEmbedding`, lines
  353-414): on text its three position axes are equal and the tables are default RoPE's. Image and video positions are
  not covered.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 8 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 8 heads, 128]
q = q * rsqrt(mean(q^2) + epsilon) * q_norm_weight   per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 4]^T / sqrt(128), causal) v[h // 4]
out = a @ o_proj_weight^T                            [seq_len, 4096]
```

Inputs: `hidden_states` `[batch, seq_len, 4096]`; `cos`, `sin` `[seq_len, 128]` (the model's tables for text, shared by
the batch, equal halves); `q_proj_weight` and `o_proj_weight` `[4096, 4096]`, `k_proj_weight` and `v_proj_weight`
`[1024, 4096]`, `q_norm_weight` and `k_norm_weight` `[128]`; `epsilon`, a float scalar (the configuration's 1e-6; some
cases use 2.0 or 0.25: the cases cover 1e-6 to 2.0). Output: `out` `[batch, seq_len, 4096]`. Every tensor is bfloat16;
nothing is mutated.

## Reference

`reference.py` follows `Qwen3VLTextAttention.forward` (lines 496-535 with its decorator, file and commit above) in
float64 per sequence, the softmax written out as `exp(x - max) / sum`; nothing is rounded. Check: on both draws of
1 x 128, 3 x 129, 7 x 131, 4 x 133 (`epsilon` 2.0) and 2 x 255, the pinned `Qwen3VLTextAttention` built from the model's
configuration and run in float64 (eager attention, the norm's float32 cast promoted) matched it to at most 2.2e-15 of
the largest output, and in bfloat16 with "sdpa" attention equalled the baseline bitwise.

## Baseline

`baseline/kernel.py` ports `Qwen3VLTextAttention.forward` on its training path with the default "sdpa" attention and the
helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `Qwen3VLTextRMSNorm.forward`, `sdpa_attention_forward`). No
production kernel computes this block with its projections, norms and rotation, so the port is the baseline: **the score
is the speedup over this PyTorch port.** It rounds where the module rounds: bfloat16 projections; each q and k head
normalized in float32, rounded to bfloat16, then multiplied by its norm weight in bfloat16; the rotation in bfloat16;
`scaled_dot_product_attention` (causal, grouped-query); the output projection. It is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.172 | 0.524 | 1.06 | 2.20 | 1.46 | 1.41 | 0.317 | 6.39 | 8.04 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens). Nine performance cases run from 128 to 32768
tokens: 1 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024), 8 x 128,
and 32768 tokens two ways (8 x 4096, 4 x 8192). The 57 correctness-only cases cover token counts at every residue modulo
16 at 917 tokens or fewer and lengths at every residue at 516 or fewer, one-token tails past 128- and 256-token blocks
(3 x 129, 1 x 257), tails of 15 to 255 tokens in each of two sequences (2 x 255), odd batches (7 x 131, 7 x 300,
3 x 5461, 7 x 4681), odd multiples of 32 to 512 and of 2048 tokens in [4096, 8192) and of 256, 4096 and 16384 above it,
the batch's attention logits just under and past 2^31 elements (2 x 5792, 2 x 5793), tails of 1 to 255 tokens past
multiples of 2 to 256 (1 x 511, 1 x 1535, 1 x 4095, 1 x 8191, 3 x 5461, 7 x 4681), both axes at their maximum (8 x 8192,
the largest checked case), and sequences of more than 2048 tokens whose last 64-, 128- and 256-row tiles hold 1 or 31
rows (1 x 2049, 1 x 2079, 1 x 7937, 3 x 2079, 5 x 2049, 2 x 4097, 8 x 3871, 8 x 7937; 1 x 2207, 1 x 8095 twice, 4 x 8095
and 8 x 8095 hold 31 past 64 and 128 only). Eleven are `_hotends` cases (Inputs): 7 x 8191, 5 x 3071, those with a 1-row
tail, 1 x 2207, one 1 x 8095, 3 x 2079 and 8 x 8095. Fourteen cases take `epsilon` 2.0 or 0.25 instead of the
configuration's 1e-6: every batch from 1 to 8, every power-of-two band of lengths and of token counts from 128 up,
8 x 8192, and 1 x 2079, 1 x 8095, 8 x 3871 and 4 x 8095. The largest timed case has 32768 tokens.

## Inputs

All drawn by `inputs.py`. The projection and norm weights follow per-tensor statistics of the trained checkpoint (pinned
revision, Apache-2.0; 9 of 36 layers, read once, not part of the task); the rest is synthetic.

- `cos`, `sin`: `Qwen3VLTextRotaryEmbedding`'s tables for text, computed in float32, rounded to bfloat16.
- `hidden_states`: the input RMS norm's output. Normal, channels scaled by `exp(0.25 z)`, unit mean square, 4 outlier
  channels spiking to 8 times the median scale on 1 in 32 tokens, a drifting context part (moving averages over 16, 128
  and 1024 tokens), and norm 3 along a mean direction `u`. Special tokens of half an ordinary norm lie on two groups of
  32 "massive" channels: a sink at position 0, and a top and a second marker (0.955 times the top's direction plus its
  own) at two random positions, in `[max(ceil(L/2), P), L - 1)` for a draw's first sequence (`P` the largest power of
  two from 64 with `P + 3 <= L`), else in `[max(64, min(256, L/4)), max(L/2, 80))`. Spike tokens carry norm 8 along
  `f_sink` (1 in 16 tokens after the first) or `f_marker` (1 in 16 tokens after both markers). In cases whose id ends in
  `_hotends` the first token and the last 16 tokens of every sequence are 32 times larger (the sink's value then 2.7 to
  4.0 times an ordinary token's median, per key/value head), a scale the per-head norms remove from their queries and
  keys but not from their values.
- Weights: normal with the checkpoint's standard deviations (0.025, 0.023, 0.028 and 0.025 for the q, k, v and o
  projections); `v_proj_weight` has no component along `u` or the spike directions and 0.2 times the usual on the
  massive channels (a special token's value is about a tenth of an ordinary one). The norm weights are `m exp(s z)` with
  the checkpoint's medians 1.72 and 1.86 and log spreads 0.29 and 0.40, 4 and 7 channels near zero. Each key/value head
  and its 4 query heads read one context group, so queries prefer recent keys.
- Heads: channels `c` and `c2` of rotary pairs 60-63 (turning at most 0.0043 rad over 8192 positions), where
  `k_norm_weight` is 8.5 and 10 and `q_norm_weight` 1.8, carry the sink's and the top marker's keys. In 4 "sink" heads
  the `f_sink` spike tokens' queries read the sink; in 4 "marker" heads the `f_marker` spike tokens' queries read the
  top marker, the second a few logits below, and the sink's own query points away from its key. The other 24 heads read
  the sink weakly.
- On the scored draws (logits in float64 from the inputs, every query row of every head): with the configuration's
  `epsilon` the largest logit per draw is 128.29 to 148.89, and 0.39% to 1.31% of the (head, query) rows have a logit
  past 88.7 (where `exp` overflows float32), all in the sink and marker heads; in the marker heads those rows'
  top-marker logit is 110.44 to 148.89, the second marker's 1.97 to 16.90 below it; the rows' maxima run from -145.25
  (the sink's own query in a marker head) to 148.89. No other head's logit passes 38.65, and with `epsilon` 2.0 or 0.25
  no logit passes 84.48.

## Comparison

`out` uses `sqnr` with `min_db` 33.8 instead of the default `baseline_relative`, an explicit opt-out of its element-wise
bound and its bias test. Many queries read the same few keys (the sink, the markers, recent keys), so a rounding of one
key or value is shared by many output rows: the mean error of implementations that round at other points than the
baseline reached 3.3 times the bias test's threshold, and three of them failed the test at every `k` up to 8 on a fresh
draw. The floor is at least 3 dB below the least accurate of the baseline and implementations that keep the logits and
softmax in float32 (probabilities rounded to bfloat16 for the product with the values or not, the norms and rotation
rounded once or where the module rounds, float32 projections, float32 throughout) over the scored draws and 4863 fresh
ones: the lowest read 36.88 dB, the baseline 36.92 dB. Transformers' eager attention is not in that set: it rounds
`q k^T` and the scaled logits to bfloat16, an error that grows with the logits that carry a row's mass, and falls below
the floor on 17 of those 4995 draws (3 scored: both of 6 x 8192, one of 1 x 8191), all of sequences of 6144 tokens or
more, down to 32.69 dB. SQNR is measured against the reference rounded to bfloat16.
