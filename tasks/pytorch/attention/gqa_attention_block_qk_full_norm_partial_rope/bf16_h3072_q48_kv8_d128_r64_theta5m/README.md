# Attention block of MiniMax-M2.7, forward (bf16, hidden 3072, 48 query heads, 8 key/value heads of 128, rotary on 64, theta 5e6)

## Census origin

- Subset `model`; model `minimax_m2_7` (`MiniMaxAI/MiniMax-M2.7` at revision `0a6536713b0b03f3be97494e5cf8d22f668a3164`,
  `config.json`); phase train; direction forward.
- Block: `MiniMaxM2Attention` (`model.layers.*.self_attn`, `src/transformers/models/minimax_m2/modeling_minimax_m2.py`
  lines 276-338 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training
  inventory (MI355X, batch 1, 4093 tokens) gives its 62 blocks 18.2% of the model's training floor, 67% of it in the
  backward.
- Configuration: `hidden_size` 3072, 48 query and 8 key/value heads of 128, `rotary_dim` 64 (partial rotary factor 0.5),
  `rope_theta` 5e6, `rms_norm_eps` 1e-6, no attention bias. The query and key norms are `MiniMaxM2RMSNorm(6144)` and
  `MiniMaxM2RMSNorm(1024)`: each normalizes a token's whole projection, all heads at once, before the split into heads.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 6144]
k = hidden_states @ k_proj_weight^T                  [seq_len, 1024]
v = hidden_states @ v_proj_weight^T                  [seq_len, 8 heads, 128]
q = q * rsqrt(mean(q^2) + 1e-6) * q_norm_weight      over a token's 6144 channels; k likewise over its 1024
q[:64] = q[:64] * cos + rotate_half(q[:64]) * sin    per head of 128, rotate_half(y) = [-y[32:], y[:32]]; k likewise
a[h] = softmax(q[h] k[h // 6]^T / sqrt(128), causal) v[h // 6]
out = a @ o_proj_weight^T                            [seq_len, 3072]
```

Inputs: `hidden_states` `[batch, seq_len, 3072]`; `cos`, `sin` `[seq_len, 64]` (the model's tables, shared by the batch,
equal halves); `q_proj_weight` `[6144, 3072]`, `k_proj_weight` and `v_proj_weight` `[1024, 3072]`, `o_proj_weight`
`[3072, 6144]`, `q_norm_weight` `[6144]`, `k_norm_weight` `[1024]`. Output: `out` `[batch, seq_len, 3072]`. Every tensor
is bfloat16; nothing is mutated. The epsilon 1e-6 is a constant of the model, not an input.

## Reference

`reference.py` follows `MiniMaxM2Attention.forward` (lines 295-338 with its decorator, file and commit above) in float64
per sequence, the softmax written out as `exp(x - max) / sum`; nothing is rounded. Check: on both draws of 1 x 128,
3 x 143, 2 x 255 and 1 x 513, the pinned `MiniMaxM2Attention` built from the model's configuration and run in float64
("sdpa" attention, the norm's float32 cast promoted) matched it to at most 2.4e-15 of the largest output, and in
bfloat16 with "sdpa" attention equalled the baseline bitwise there and on both draws of 1 x 2048.

## Baseline

`baseline/kernel.py` ports `MiniMaxM2Attention.forward` on its training path with the default "sdpa" attention and the
helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `MiniMaxM2RMSNorm.forward`, `sdpa_attention_forward`). No
production kernel computes this block with its projections, whole-projection norms and partial rotation, so the port is
the baseline: **the score is the speedup over this PyTorch port.** It rounds where the module rounds: bfloat16
projections; each token's whole query and key normalized in float32, rounded to bfloat16, then multiplied by the norm
weight in bfloat16; the rotation in bfloat16; `scaled_dot_product_attention` (causal, grouped-query); the output
projection. It is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.207 | 0.383 | 0.641 | 1.35 | 2.97 | 1.88 | 1.82 | 8.53 | 10.9 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536), 57 cases. Nine timed cases run from 128 to 32768
tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 1 x 8192, 4 x 2048, 8 x 1024, 8 x 4096 and 4 x 8192.
The 48 correctness-only cases cover both axes at their maximum (8 x 8192); token counts at every residue modulo 32 and
at every residue modulo 4 within each power-of-two band from 128 up, lengths at every residue modulo 16; long sequences
whose last 64-, 128- and 256-row tiles hold 1 row, a few rows or one row short of a tile, alone and in batches
(1 x 7681, 6 x 7681, 1 x 7684, 5 x 7685, 1 x 7935, 8 x 8191); lengths 1 to 3 past multiples of 512 to 4096, short and
long, alone and batched (1 x 513, 7 x 514, 3 x 515, 3 x 1025, 1 x 1026, 1 x 1027, 5 x 2049 to 5 x 2051, 1 x 4097 to
1 x 4099, 8 x 4097 to 8 x 4099); lengths that are odd multiples of 64, short and long, alone and batched (1 x 192,
3 x 320, 2 x 1088, 4 x 6080, 1 x 8128), and of 128, 256, 512, 1024 and 2048 (5 x 384, 1 x 3840, 1 x 2560, 2 x 3072,
3 x 6144); last 128-row tiles of 1 to 31 rows below and above 2048 tokens; odd batches of short, mid-length and long
sequences; 13318 tokens past 32768 (6 x 7681); and attention logits `[batch, 48, seq_len, seq_len]` just under
(7 x 2462) and past (6 x 2750) 2^31 elements. The largest timed case has 32768 tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`. The checkpoint's license is neither Apache-2.0 nor MIT, so no trained weight statistics are
read: the projections take the configuration's `initializer_range`.

- `cos`, `sin`: `MiniMaxM2RotaryEmbedding`'s tables (theta 5e6 on 64 channels; float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, channels scaled by `exp(0.25 z)`, unit mean square, 4 outlier
  channels spiking to 8 times the median scale on 1 in 32 tokens, a drifting context part, and norm 3 along a mean
  direction `u`. Special tokens of half an ordinary norm lie on two groups of 32 "massive" channels: a sink at position
  0 and a top and a second marker (0.94 times the top's direction plus its own) at two random positions, in
  `[max(ceil(L/2), P), L - 1)` for a draw's first sequence (`P` the largest power of two from 64 with `P + 3 <= L`),
  else in `[max(64, min(256, L // 4)), max(L // 2, 80))`. Spike tokens carry norm 8 along `f_sink` (1 in 16 tokens after
  the first) or `f_marker` (1 in 16 tokens after both markers).
- Weights: normal with standard deviation 0.02; `v_proj_weight` is 0.2 times the usual on the massive channels. Each
  key/value head and its 6 query heads read one context group, so queries prefer recent keys. The norm weights are
  `exp(s z)` around their initialization value 1, with `s` 0.3 (query) and 0.4 (key), and 3 and 6 channels of every
  head's 128 uniform on [-0.05, 0.05].
- Heads: two of the unrotated channels 64-127 of every head, `c` and `c2`, carry the sink's and the top marker's keys
  (`k_norm_weight` 2.5 and 3.703125 there). In 3 "sink" heads the `f_sink` spike tokens' queries read the sink; in 3
  "marker" heads the `f_marker` spike tokens' queries read the top marker, the second a few logits below, and the sink's
  own query points away from its key (`q_norm_weight` 3.0 on `c` and `c2` of these 6 heads). The other 42 heads read the
  sink weakly.
- On the scored draws (logits in float64 from the inputs, every query row of every head): the largest logit per draw is
  112.72 to 130.44, and 0.21% to 0.64% of the (head, query) rows have a logit past 88.7 (where `exp` overflows float32),
  all in 6 heads per draw; on rows whose top key is a marker that logit is 100.44 to 130.44 and the other marker's 5.01
  to 12.18 below it; the rows' maxima run from -145.38 to 130.44; no other head's logit passes 17.34. In every draw the
  first sequence's largest logit lies on a key in `[max(ceil(L/2), P), L - 1)`.

## Comparison

`out` uses `tolerance` with `atol` 0.08, `rtol` 0 and no violations (each element within `0.08 + 2^-8 |y|` of the
float64 reference) instead of the default `baseline_relative`. That bound does not fit: implementations that round at
other points than the module make errors of the baseline's size at other elements, and with their errors doubled they
need `k` up to 16.2 (30.0 for Transformers' eager attention), past its largest `k` of 8; and its bias test, which an
error many rows share (one rounding of a sink's or marker's key or value) trips, fails the norms and rotation rounded
once at `k = 2` on two scored draws. The rule: the baseline and every implementation tried (Transformers' eager
attention, which rounds the logits to bfloat16; float32 logits and softmax with the probabilities rounded to bfloat16
before or after their normalization or kept in float32; norms and rotation rounded where the module rounds them or once;
float32 projections; one fused q/k/v projection; a float32 attention output into the output projection; float32
throughout) stays within the bound on every draw with its errors doubled: over the 114 scored and 580 fresh draws their
largest `2 |err| - 2^-8 |y|` is 0.0708 (eager attention; 0.0494 for the others). Every token row of every scored draw
has an element of magnitude 0.52 or more, so the baseline's output with any one row zeroed or scaled by 0.8 fails the
bound, at every case.
