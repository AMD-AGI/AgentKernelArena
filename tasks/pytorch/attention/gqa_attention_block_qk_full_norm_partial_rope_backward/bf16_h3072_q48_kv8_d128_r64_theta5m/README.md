# Attention block of MiniMax-M2.7, backward (bf16, hidden 3072, 48 query heads, 8 key/value heads of 128, rotary on 64, theta 5e6)

## Census origin

- Subset `model`; model `minimax_m2_7` (`MiniMaxAI/MiniMax-M2.7` at revision `0a6536713b0b03f3be97494e5cf8d22f668a3164`,
  `config.json`); phase train; direction backward.
- Block: `MiniMaxM2Attention` (`model.layers.*.self_attn`, `src/transformers/models/minimax_m2/modeling_minimax_m2.py`
  lines 276-338 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training
  inventory (MI355X, batch 1, 4093 tokens) gives its 62 blocks 18.2% of the model's training floor, 67% of it in the
  backward.
- Configuration: `hidden_size` 3072, 48 query and 8 key/value heads of 128, `rotary_dim` 64, `rope_theta` 5e6,
  `rms_norm_eps` 1e-6, no attention bias. The query and key norms are `MiniMaxM2RMSNorm(6144)` and
  `MiniMaxM2RMSNorm(1024)`: each normalizes a token's whole projection, all heads at once, before the split into heads.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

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
`[3072, 6144]`, `q_norm_weight` `[6144]`, `k_norm_weight` `[1024]`; `grad_out` `[batch, seq_len, 3072]`. Outputs:
`grad_hidden_states` and `grad_<name>` of the six parameters, the gradients of `sum(out * grad_out)` in each tensor's
shape, the weights' summed over the batch. Every tensor is bfloat16; nothing is mutated or saved from a forward: an
implementation recomputes what it needs. The epsilon 1e-6 is a constant of the model, not an input.

## Reference

`reference.py` differentiates the float64 forward of `MiniMaxM2Attention.forward` (lines 295-338 with its decorator,
file and commit above) per sequence with `torch.autograd.grad`, the softmax written out as `exp(x - max) / sum`, the
attention one block of 1024 queries at a time and the output projection's gradients written out; nothing is rounded.
Check: on both draws of 1 x 128, 3 x 143, 2 x 255, 1 x 513 and 4 x 191, the pinned `MiniMaxM2Attention` built from the
model's configuration, run in float64 ("sdpa" attention, the norm's float32 cast promoted) and differentiated with
`torch.autograd.grad`, matched every gradient to at most 4.9e-15 of its largest element.

## Baseline

`baseline/kernel.py` ports `MiniMaxM2Attention.forward` on its training path with the default "sdpa" attention and the
helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `MiniMaxM2RMSNorm.forward`, `sdpa_attention_forward`) up to the
output projection's input and differentiates it with `torch.autograd.grad`; the output projection's gradients are taken
as `F.linear`'s backward computes them, without its forward output. No production kernel computes this block's backward
with its projections, whole-projection norms and partial rotation, so the port is the baseline: **the score is the
speedup over this PyTorch port.** Its seven gradients equal those of the bfloat16 `MiniMaxM2Attention` ("sdpa")
differentiated with `torch.autograd.grad` bitwise on the check draws above, and it is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.617 | 1.18 | 2.86 | 5.51 | 12.4 | 8.96 | 6.93 | 37.8 | 45.9 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536), 57 cases. Nine timed cases run from 128 to 32768
tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 1 x 8192, 4 x 2048, 8 x 1024, 8 x 4096 and 4 x 8192.
The 48 correctness-only cases cover both axes at their maximum (8 x 8192); token counts at every residue modulo 32 and
at every residue modulo 4 within each power-of-two band from 128 up, lengths at every residue modulo 16; long sequences
whose last 64-, 128- and 256-row tiles hold 1 row, a few rows or one row short of a tile, alone and in batches; lengths
1 to 3 past multiples of 512 to 4096, short and long, alone and batched; lengths that are odd multiples of 64 (192 to
8128, alone and batched) and of 128, 256, 512, 1024 and 2048; last 128-row tiles of 1 to 31 rows below and above 2048
tokens; odd batches of short, mid-length and long sequences; 13318 tokens past 32768 (6 x 7681); and attention logits
`[batch, 48, seq_len, seq_len]` just under (7 x 2462) and past (6 x 2750) 2^31 elements. Ten are `_hardtail` cases
(Inputs): 1 x 7681, 1 x 7684, 1 x 7935, 5 x 6555, 5 x 7685, 6 x 7681, 8 x 4097, 8 x 4098, 8 x 4099 and 8 x 8191. The
largest timed case has 32768 tokens, the largest checked one 65536.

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
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling); in cases whose id ends in `_hardtail` the batch's last 16 token rows are 32 times larger; then a fair coin
  per draw multiplies it by 2^12 (a token-sum loss's magnitude; on 57 of the 114 scored draws, 8 of the 20 of 32768
  tokens or more); last, a random 1 in 64 of the tokens that are neither special tokens nor among the last 64 of their
  sequence get an exactly zero row (tokens left out of the loss).
- On the scored draws (logits in float64 from the inputs, every query row of every head): the largest logit per draw is
  113.20 to 131.95, and 0.26% to 0.71% of the (head, query) rows have a logit past 88.7, all in 6 heads per draw; on
  rows whose top key is a marker the other marker's logit is 5.42 to 12.43 below it; the rows' maxima run from -144.72
  to 131.95; no other head's logit passes 18.11.

## Comparison

Every output uses `sqnr` against the reference rounded to bfloat16, with `min_db` 35.2 (`grad_hidden_states`), 36.9
(`grad_q_proj_weight`), 34.5 (`grad_k_proj_weight`), 42.0 (`grad_v_proj_weight`), 42.0 (`grad_o_proj_weight`), 33.6
(`grad_q_norm_weight`) and 33.5 (`grad_k_norm_weight`), each norm weight's gradient on its own. An element-wise bound
relative to the baseline's error does not fit: implementations that round at other points make independent errors of the
baseline's size, and with their errors doubled they put more than 2e-5 of each of the five larger outputs' elements past
eight times the baseline's error (2.6e-4 of `grad_hidden_states`, 17 token rows' worth at 65536 tokens). So the floors
keep every implementation tried within its bound with its errors doubled, which a bound failing any one wrong token row
of a large case cannot. Each floor is at least 3 dB (2.99 dB for `grad_o_proj_weight`) below the least accurate of the
baseline and the implementations tried (Transformers' eager attention, with bfloat16 logits; float32 logits and softmax
with bfloat16 or float32 probabilities and softmax gradients and each form of FlashAttention-2's `D`; norms and rotation
rounded where the module rounds them or once; float32 projections, q, k and v; a float32 attention output; float32
throughout) over the 114 scored and 910 fresh draws: lowest 38.20, 39.97, 37.54, 45.07, 44.99, 36.63 and 36.54 dB in
that order (eager attention for the first five, float32 q, k and v with `D` from the bfloat16 output for the norm
weights).
