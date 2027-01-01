# Backward of the attention block of Qwen3-VL-8B's text model (bf16, hidden 4096, 32 query heads, 8 key/value heads of 128, theta 5e6)

## Census origin

- Subset `model`; model `qwen3_vl_8b` (`Qwen/Qwen3-VL-8B-Instruct` at revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, its `text_config`); phase train; direction backward.
- Block: `Qwen3VLTextAttention` (`model.language_model.layers.*.self_attn`,
  `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py` lines 464-535 with its decorator, of huggingface/transformers
  at `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  its 36 blocks 26.4% of the model's training floor, 68% of it in the backward.
- Configuration: `hidden_size` 4096, 32 query and 8 key/value heads of 128, `rms_norm_eps` 1e-6, no attention bias,
  `rope_theta` 5e6 with the interleaved multimodal RoPE, computed outside the block (`Qwen3VLTextRotaryEmbedding`, lines
  353-414): on text its three position axes are equal and the tables are default RoPE's. Image and video positions are
  not covered.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 8 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 8 heads, 128]
q = q * rsqrt(mean(q^2) + epsilon) * q_norm_weight   per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 4]^T / sqrt(128), causal) v[h // 4]
out = a @ o_proj_weight^T                            [seq_len, 4096]
```

Inputs: the forward's (`hidden_states` `[batch, seq_len, 4096]`; `cos`, `sin` `[seq_len, 128]`, the model's tables for
text, shared by the batch, equal halves; `q_proj_weight` and `o_proj_weight` `[4096, 4096]`, `k_proj_weight` and
`v_proj_weight` `[1024, 4096]`, `q_norm_weight` and `k_norm_weight` `[128]`; `epsilon`, a float scalar, the
configuration's 1e-6 or in some cases 2.0 or 0.25: the cases cover 1e-6 to 2.0) and `grad_out` `[batch, seq_len, 4096]`.
Outputs: the gradients of `sum(out * grad_out)` with respect to `hidden_states` and the six weights, `grad_<name>` in
each tensor's shape (weight gradients summed over the batch). Every tensor is bfloat16; nothing is mutated or saved from
the forward.

## Reference

`reference.py` follows `Qwen3VLTextAttention.forward` (lines 496-535 with its decorator, file and commit above) and runs
`torch.autograd.grad` through its float64 forward, one sequence at a time, the softmax written out as
`exp(x - max) / sum`; nothing is rounded. Check: on both draws of 1 x 128, 3 x 129, 7 x 131, 4 x 133 and 2 x 255, the
pinned module in float64 (eager attention, the norm's float32 cast promoted) matched every gradient to at most 2.7e-15
of its largest element; in bfloat16 with "sdpa" it equalled the baseline bitwise.

## Baseline

`baseline/kernel.py` ports `Qwen3VLTextAttention.forward` with the default "sdpa" attention and the helpers it calls,
and takes the backward with `torch.autograd.grad` through it up to the attention output; the output projection's
gradients are written out, without its forward output. No production kernel computes this block's backward with its
projections, norms and rotation, so the port is the baseline: **the score is the speedup over this PyTorch port.** It
rounds where the module rounds (bfloat16 projections, norms rounded before their weight, rotation,
`scaled_dot_product_attention` forward and backward, the three input gradients' bfloat16 sum) and is bitwise
reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.550 | 2.19 | 4.04 | 9.13 | 6.73 | 5.34 | 0.973 | 27.6 | 33.3 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens). Nine performance cases run from 128 to 32768
tokens: 1 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024), 8 x 128,
and 32768 tokens two ways (8 x 4096, 4 x 8192). The 57 correctness-only cases cover token counts at every residue modulo
16 at 917 tokens or fewer and lengths at every residue at 516 or fewer, tails past blocks of 2 to 256 tokens (1 x 511,
1 x 1535, 1 x 4095, 1 x 8191, 3 x 5461, 7 x 4681), odd batches, odd multiples of 32 to 512 and of 2048 tokens in [4096,
8192) and of 256, 4096 and 16384 above it, the batch's attention logits just under and past 2^31 elements (2 x 5792,
2 x 5793), both axes at their maximum (8 x 8192), the `_hardtail` cases (Inputs) 5 x 6003, 7 x 7001, 7 x 8185 and
8 x 8191, with tails of 3 to 248 tokens past multiples of 4 to 256, and sequences of more than 2048 tokens whose last
64-, 128- and 256-row tiles hold 1 or 31 rows (1 x 2049, 1 x 2079, 1 x 7937, 3 x 2079, 2 x 4097, 8 x 3871, and the
`_hardtail` cases 5 x 2049 and 8 x 7937; 1 x 8095, 4 x 8095 and 8 x 8095 hold 31 past 64 and 128 only). Fourteen cases
take `epsilon` 2.0 or 0.25 instead of the configuration's 1e-6: every batch from 1 to 8, every power-of-two band of
lengths and of token counts from 128 up, 8 x 8192, and 1 x 2079, 1 x 8095, 8 x 3871 and 4 x 8095. The largest timed case
has 32768 tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`. Weights follow per-tensor statistics of the trained checkpoint (pinned revision, Apache-2.0; 9
of 36 layers, read once, not part of the task); the rest is synthetic.

- `hidden_states`: the input RMS norm's output: normal, channels scaled by `exp(0.25 z)`, 4 outlier channels spiking to
  8 times the median scale on 1 in 32 tokens, a drifting context part (moving averages over 16, 128 and 1024 tokens),
  and norm 3 along a mean direction `u`. Special tokens of half an ordinary norm lie on two groups of 32 "massive"
  channels: a sink at position 0 and a top and a second marker (0.955 times the top's direction plus its own) at random
  positions, in `[max(ceil(L/2), P), L - 1)` for a draw's first sequence (`P` the largest power of two from 64 with
  `P + 3 <= L`), else in `[max(64, min(256, L/4)), max(L/2, 80))`. Spike tokens carry norm 8 along `f_sink` (1 in 16
  tokens after the first) or `f_marker` (1 in 16 tokens after both markers). `cos`, `sin`: the model's tables.
- Weights: normal with the checkpoint's standard deviations (q, k, v, o projections 0.025, 0.023, 0.028, 0.025);
  `v_proj_weight` is 0.2 times the usual on the massive channels and has no component along `u` or the spikes. Norm
  weights `m exp(s z)` with the checkpoint's medians 1.72 and 1.86, log spreads 0.29 and 0.40, and 4 and 7 channels near
  zero. Each key/value head and its query heads read one context group, so queries prefer recent keys.
- Heads: channels `c` and `c2` of rotary pairs 60-63 (turning at most 0.0043 rad over 8192 positions), with
  `k_norm_weight` 8.5 and 10 and `q_norm_weight` 1.8, carry the sink's and the top marker's keys. In 4 "sink" heads the
  `f_sink` spike tokens' queries read the sink; in 4 "marker" heads the `f_marker` spike tokens' queries read the top
  marker, the second a few logits below, and the sink's own query points away from its key. Other heads read the sink
  weakly.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling) or 2^-8 (a token-sum loss's), by a fair coin per draw, drawn last (2^-8 on 64 of the 132 scored draws, 14 of
  the 22 of 32768 tokens or more). In cases whose id ends in `_hardtail` the batch's last 16 tokens' rows are 32 times
  larger.
- On the scored draws (logits in float64 from the inputs, every query row of every head), with the configuration's
  `epsilon`: the largest logit per draw is 134.30 to 150.04; 0.37% to 1.57% of the (head, query) rows pass 88.7 (where
  `exp` overflows float32), all in the sink and marker heads, the marker heads' top-marker logits 111.38 to 150.04 with
  the second marker 1.63 to 17.19 below; row maxima run from -146.41 to 150.04; no other head's logit passes 42.84. With
  `epsilon` 2.0 or 0.25 no logit passes 84.80.

## Comparison

Every output uses `sqnr` against the reference rounded to bfloat16, with `min_db` 30.9 (`grad_hidden_states`), 30.9
(`grad_q_proj_weight`), 30.48 (`grad_k_proj_weight`), 34.3 (`grad_v_proj_weight`), 34.3 (`grad_o_proj_weight`), 28.5
(`grad_q_norm_weight`) and 29.8 (`grad_k_norm_weight`). An element-wise bound relative to the baseline's error does not
fit: implementations that round at other points make independent errors of the baseline's size, which the weight
gradients sum over every token; with their errors doubled more than 2e-5 of each larger output's elements exceed eight
times the baseline's error (3.9e-4 of `grad_q_proj_weight`'s, more than a column), and the norm-weight gradients have
128 elements. Each floor is at least 3 dB below the least accurate of the baseline and implementations with float32
logits and softmax (bfloat16 or float32 probabilities and softmax gradients, each form of FlashAttention-2's `D`, the
norms and rotation rounded once or where the module rounds, float32 projections, float32 throughout) over the scored
draws and 4688 fresh ones: lowest 33.90, 33.93, 33.48, 37.37, 37.37, 31.52 and 32.83 dB in that order. Transformers'
eager attention is not in that set: it rounds `q k^T` and the scaled logits to bfloat16 and falls below a floor on 112
of those 4820 draws (18 scored), all of sequences of 3001 tokens or more, by up to 1.42 dB. The `_hardtail` cases make a
partial block of tokens left out of a weight gradient show.
