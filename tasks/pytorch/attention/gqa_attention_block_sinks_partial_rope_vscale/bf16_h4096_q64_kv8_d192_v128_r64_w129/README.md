# MiMo-V2-Flash's sliding-window attention block, forward (bf16, hidden 4096, 64 query and 8 key/value heads, q/k heads of 192 and v heads of 128 channels, rotary over 64, window 129)

## Census origin

- Subset `model`; model `mimo_v2_flash` (`XiaomiMiMo/MiMo-V2-Flash` at revision
  `8b60b288e8325b7890fcdfe32bbb1d172c591a2d`); phase train; direction forward.
- Block: `MiMoV2FlashAttention` in its 39 `sliding_attention` layers (`model.layers.{1-4, 6-10, ..., 42-46}.self_attn`,
  `src/transformers/models/mimo_v2_flash/modeling_mimo_v2_flash.py` lines 334-406 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these blocks 45.2% of the model's training floor, 58.7% of it in the backward.
- Configuration: `hidden_size` 4096, `num_attention_heads` 64, `num_key_value_heads` 4 (doubled to 8 in sliding
  layers, which add the sinks), `head_dim` 192, `v_head_dim` 128, `attention_value_scale` 0.707,
  `partial_rotary_factor` 0.334 (64 rotary channels), `swa_rope_theta` 10000, `sliding_window_size` 128 (a window
  of 129 keys, the query's own included), no biases.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T           [seq_len, 64 heads, 192]
k = hidden_states @ k_proj_weight^T           [seq_len, 8 heads, 192]
v = (hidden_states @ v_proj_weight^T) * 0.707 [seq_len, 8 heads, 128]
per head, channels 0-63 only (64-191 pass through):
  q[:64] = q[:64] * cos + [-q[32:64], q[:32]] * sin;  k likewise
for the query at position p in head h (key/value head g = h // 8), over the keys j with p - 129 < j <= p:
  l_j = q[p, h] . k[j, g] / sqrt(192)
  a[p, h] = sum_j exp(l_j) v[j, g] / (exp(sinks[h]) + sum_j exp(l_j))
out = a @ o_proj_weight^T                     [seq_len, 4096]  (a: 64 heads of 128)
```

Inputs: `hidden_states` `[batch, seq_len, 4096]`; `cos`, `sin` `[seq_len, 64]` (the model's sliding-layer rotary
tables, shared by the batch); `q_proj_weight` `[12288, 4096]`, `k_proj_weight` `[1536, 4096]`, `v_proj_weight`
`[1024, 4096]`, `o_proj_weight` `[4096, 8192]`; `sinks` `[64]`, one logit per query head. Output: `out`
`[batch, seq_len, 4096]`. Every tensor is bfloat16; nothing is mutated. The scales 192^-0.5 and 0.707 are constants
of the operator. How a kernel computes the function is free (fused projections, flash attention over the window with
the sink folded into the normalizer, the value scale folded anywhere).

## Reference

`reference.py` follows `MiMoV2FlashAttention.forward` (lines 363-406 with its decorator, with `apply_rotary_pos_emb`,
lines 252-285, and `eager_attention_forward`, lines 300-331, of the file and commit above) in float64, blockwise over
the window, the softmax written as `exp(x - max) / sum`; nothing is rounded. Check: on the scored draws of 1 x 128,
3 x 129, 2 x 130, 7 x 131 and 1 x 4093, Transformers' `MiMoV2FlashAttention` (layer 1, eager attention) in float64,
with the mask `create_sliding_window_causal_mask` builds, matched it to at most 2.9e-15 of the largest output, and in
bfloat16 equalled the baseline bitwise.

## Baseline

`baseline/kernel.py` ports `MiMoV2FlashAttention.forward` (lines 363-406 with its decorator) with the model's default
eager attention (it supports neither SDPA nor flex attention), the helpers it calls and the mask
`create_sliding_window_causal_mask` builds for eager attention without padding. No production kernel computes this
block with its projections, partial rotary embedding, value scale, sinks and window: **the score is the speedup over
this PyTorch port.** It rounds where the module rounds: bfloat16 projections, value scale and rotary embedding,
bfloat16 logits of every query against every key of its sequence, the row maximum subtracted in bfloat16, bfloat16
probabilities and output projection. Its time grows with `seq_len^2`, the block's necessary work with `seq_len`. To
bound memory the attention runs in chunks whose logits hold at most 2^30 elements; every row still spans all keys of
its sequence and the sink.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.249 | 3.53 | 12.8 | 42.9 | 13.6 | 6.84 | 0.580 | 94.0 | 171 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens). Nine performance cases run from 128 to
32768 tokens: 1 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 128, and 32768 tokens two ways (8 x 4096, 4 x 8192). Correctness-only cases cover the window's edges
(3 x 129, one window; 2 x 130 and 7 x 131, one and two keys past it), token counts (at 1207 tokens or fewer) and
lengths at every residue modulo 16, tails of 15 to 255 tokens past tiles of 16 to 256 (2 x 255), odd batches of short
sequences, odd multiples of 16 to 512 tokens above 4096, full logits past 2^31 elements (3 x 4093), partial blocks of
3 to 255 tokens for dropped remainders (1 x 1207, 1 x 2943, 1 x 8191, 3 x 5781, 7 x 3849, 7 x 8137, 8 x 8191), and
both axes at their maximum (8 x 8192). Four add peak heads (Inputs): 1 x 1023, 8 x 257, 1 x 6143 and 8 x 8191, the
largest token count with a partial last tile. Ten `_seqtail` cases (Inputs) end every sequence 1 to 3 rows past a
multiple of 512, 1024, 2048 or 4096: 1 x 513, 1 x 1025, 7 x 1026, 2 x 2049, 4 x 2051, 1 x 4097, 1 x 4098, 1 x 4099,
5 x 6145 and 7 x 7169.

## Inputs

All drawn by `inputs.py`. Weight scales are the trained checkpoint's median per-layer standard deviations over 11 of
its sliding-attention layers (MIT; read once, not part of the task).

- `cos`, `sin`: `MiMoV2FlashRotaryEmbedding`'s sliding-layer tables (`10000^(-i/32)` inverse frequencies in float32,
  `[freqs, freqs]`, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` with 4 outlier channels at
  8 times the median scale, unit mean square; every token's component along a random direction `u` over 4 channels
  (the residual stream's mean direction) is `3 (1 + 0.1 z)`. Marker tokens, at position 0 of every sequence and then
  every 129 to 257 positions, lie almost entirely on 3 "massive" channels (norm `sqrt(4096)`).
- Weights: normal with standard deviations 0.02 (`q_proj`, `k_proj` before the temperatures below), 0.0165 (`v_proj`)
  and 0.017 (`o_proj`); `sinks` normal with mean 0.75 and standard deviation 0.55. The massive channels' columns are
  0.01 times the usual in the q, k and v projections.
- Head structure, read through `u` (other entries of rows given a role 0.3 times the usual): key temperatures
  log-uniform on [0.6, 2]; through channels 184-191 (not rotated) each query head's logit offset against its sink,
  uniform on [-15, 2]; in 3 key/value heads ("edge heads") rotary pair 12 (period 199) adds `A cos((129 - d) theta)`
  of the distance `d` (A from 4 to 8), largest at and just past the window's far end; in another, 3 query heads
  ("marker heads") read the marker keys (channels 182-183) at logits of 100 to 120, the group's other 5 heads at 0.02
  of their drawn values.
- Cases whose id ends in `_peak` add peak heads: in two more key/value groups (keys without temperature, sink
  offset -1 to 1) rotary pairs 0-7 read `u`, so a positional term of height 14 to 18 peaks one key past what a
  query sees, after its own key (self-peak heads) or past the window's far end (edge-peak heads). On their scored
  draws self-peak heads put 63.8% to 81.7% of their mass on the own key, edge-peak heads 62.6% to 74.0% on the
  farthest key from position 128 on (averaged over the queries; other heads at most 2.5% and 7.1%), at logits up to
  35.9.
- Cases whose id ends in `_seqtail` make every sequence's last token attend to its own key: 8 more channels (q and k
  projection columns 0.01 times the usual) form a direction `w`; channels 180-181 (not rotated) of every key head read
  `w`, those of its query heads read it, and every sequence's last token takes a component of 128 along `w`, a query
  term of about 40 to 48 on its own key, whose key and value only that query sees. On their scored draws that
  token's row norm is 142.0 to 144.2 (other tokens' at most 73.9), its own key's logit 11.3 to 53.7, leading the rest
  of its row by at least 9.8 in every head but the marker heads with a marker in the window (logit 77.5 or more), and
  each last output row's sum of squares is 32.9 to 98.0 times the case's mean row's.
- On the scored draws of 1 x 4093, 4 x 2048, 1 x 8192 and 8 x 128 (float64 logits, every query row): the largest
  logit per draw is 154.59 to 176.39, on a marker key; 2.73% to 4.56% of the (head, query) rows have a logit past
  88.7 (where `exp` overflows float32), all in the marker heads, their next logit at least 75.0 lower; no other logit
  passes 22.7. From position 129 on, edge heads put 45.8% to 99.1% of their keys' mass on the window's last 33 keys
  and 1.81% to 6.95% on its farthest (25.6% and 0.78% if uniform). The sink takes 0.01% to 92.8% of a head's mass
  (its softmax weight averaged over the queries), over 25% in 25 to 50 of the 64 heads per draw.

## Comparison

`out` uses `sqnr` with `min_db` 32.5 instead of the default `baseline_relative`, to opt out of its bias test. Every
value shares the mean direction `u`'s component and every query of a window reads the same few dominant keys, so a
correct implementation rounding values, rotated queries and keys or probabilities elsewhere than the module shares one
rounding error across many rows, which `o_proj_weight` carries into every row's mean (up to 1.13 times the bias test's
fallback allowance at `k = 8` on the scored draws). The floor is 3.2 dB below the least accurate correct implementation
measured (the module, float32 throughout, flash-style kernels rounding elsewhere), 35.745 dB over every scored draw and
5884 fresh draws; SQNR is measured against the reference rounded to bfloat16.
