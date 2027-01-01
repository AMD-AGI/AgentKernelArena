# Backward of MiMo-V2-Flash's sliding-window attention block (bf16, hidden 4096, 64 query and 8 key/value heads, q/k heads of 192 and v heads of 128 channels, rotary over 64, window 129)

## Census origin

- Subset `model`; model `mimo_v2_flash` (`XiaomiMiMo/MiMo-V2-Flash` at revision
  `8b60b288e8325b7890fcdfe32bbb1d172c591a2d`); phase train; direction backward.
- Block: `MiMoV2FlashAttention` in its 39 `sliding_attention` layers (`model.layers.{1-4, 6-10, ..., 42-46}.self_attn`,
  `src/transformers/models/mimo_v2_flash/modeling_mimo_v2_flash.py` lines 334-406 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these blocks 45.2% of the model's training floor, 58.7% of it in the backward.
- Configuration: `hidden_size` 4096, `num_attention_heads` 64, `num_key_value_heads` 4 (doubled to 8 in sliding
  layers, which add the sinks), `head_dim` 192, `v_head_dim` 128, `attention_value_scale` 0.707,
  `partial_rotary_factor` 0.334 (64 rotary channels), `swa_rope_theta` 10000, `sliding_window_size` 128 (a window
  of 129 keys, the query's own included), no biases.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                        [seq_len, 64 heads, 192]
k = hidden_states @ k_proj_weight^T                        [seq_len, 8 heads, 192]
v = (hidden_states @ v_proj_weight^T) * 0.707              [seq_len, 8 heads, 128]
per head, channels 0-63 only (64-191 pass through):
  q[:64] = q[:64] * cos + [-q[32:64], q[:32]] * sin;  k likewise
for the query at position p in head h (key/value head g = h // 8), over the keys j with p - 129 < j <= p:
  l_j = q[p, h] . k[j, g] / sqrt(192)
  a[p, h] = sum_j exp(l_j) v[j, g] / (exp(sinks[h]) + sum_j exp(l_j))
out = a @ o_proj_weight^T                                  [seq_len, 4096]  (a: 64 heads of 128)
```

Inputs: the forward's (`hidden_states` `[batch, seq_len, 4096]`; `cos`, `sin` `[seq_len, 64]`; `q_proj_weight`
`[12288, 4096]`, `k_proj_weight` `[1536, 4096]`, `v_proj_weight` `[1024, 4096]`, `o_proj_weight` `[4096, 8192]`,
`sinks` `[64]`) and `grad_out` `[batch, seq_len, 4096]`. Outputs: the gradients of `sum(out * grad_out)` with
respect to `hidden_states` and the five parameters, `grad_<name>` in each tensor's shape (parameter gradients summed
over the batch). Every tensor is bfloat16; nothing is mutated. Nothing the forward saved is given. The sink's
gradient is `-sum over the batch's queries of P_sink * (dO . O)` (`P_sink` the sink's probability, `O` the attention
output, `dO` its gradient).

## Reference

`reference.py` runs `torch.autograd.grad` through a float64 port of `MiMoV2FlashAttention.forward` (lines 363-406
with its decorator, with `apply_rotary_pos_emb`, lines 252-285, and `eager_attention_forward`, lines 300-331, of the
file and commit above), blockwise over the window, the softmax written as `exp(x - max) / sum`; nothing is rounded.
Check: on the scored draws of 1 x 128, 3 x 129, 2 x 130, 7 x 131 and 1 x 4093, Transformers' `MiMoV2FlashAttention`
(layer 1, eager attention) in float64, differentiated with `torch.autograd.grad`, matched all six gradients to at most
2.6e-15 of each one's largest element, and in bfloat16 equalled the baseline bitwise.

## Baseline

`baseline/kernel.py` ports `MiMoV2FlashAttention.forward` (lines 363-406 with its decorator) with the model's default
eager attention and the mask `create_sliding_window_causal_mask` builds, and takes the backward with
`torch.autograd.grad`. No production kernel computes this block's backward with its projections, partial rotary
embedding, value scale, sinks and window: **the score is the speedup over this PyTorch port.** It recomputes what
the module's backward needs, rounding where the module rounds (bfloat16 throughout, logits of every query against
every key of its sequence); the output projection's weight gradient is written out as autograd computes it, without
its forward output. To bound memory the attention runs in
chunks whose logits hold at most 2^30 elements, each differentiated right after it runs; their key, value and sink
gradients add up in float32 and are rounded to bfloat16 once. Its time grows with `seq_len^2`, the block's necessary
work with `seq_len`.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.738 | 7.33 | 26.1 | 89.8 | 27.6 | 15.6 | 1.47 | 188 | 356 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens). Nine performance cases run from 128 to
32768 tokens: 1 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 128, and 32768 tokens two ways (8 x 4096, 4 x 8192). Correctness-only cases cover the window's edges
(3 x 129, one window; 2 x 130 and 7 x 131, one and two keys past it), token counts (at 1207 tokens or fewer) and
lengths at every residue modulo 16, tails of 15 to 255 tokens past tiles of 16 to 256 (2 x 255), odd batches of short
sequences, an odd multiple of every power of two from 16 to 65536 tokens, full logits past 2^31 elements (3 x 4093),
partial blocks of 3 to 511 tokens for dropped remainders (1 x 767, 1 x 1207, 1 x 1919, 1 x 4607, 1 x 8191,
3 x 5781, 7 x 3849), both axes at their maximum (8 x 8192), two `_hardtail` cases (7 x 8185 and 8 x 8191), and ten
`_seqtail` cases whose sequences end 1 to 3 rows past a multiple of 512, 1024, 2048 or 4096 (1 x 513, 1 x 1025,
7 x 1026, 2 x 2049, 4 x 2051, 1 x 4097, 1 x 4098, 1 x 4099, 5 x 6145 and 7 x 7169).

## Inputs

All drawn by `inputs.py`. Weight scales are the trained checkpoint's median per-layer standard deviations over 11 of
its sliding-attention layers (MIT; read once, not part of the task).

- `grad_out`, drawn first: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training
  without loss scaling). In cases whose id ends in `_hardtail` (keyed on that suffix; cases added later do not carry
  it) the batch's last 16 tokens' rows are 64 times larger, and in those ending in `_seqtail` every sequence's last
  token's row is 4 times larger (that token never a marker).
- `cos`, `sin`: `MiMoV2FlashRotaryEmbedding`'s sliding-layer tables (`10000^(-i/32)` inverse frequencies in float32,
  `[freqs, freqs]`, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` with 4 outlier channels at
  8 times the median scale, unit mean square; every token's component along a random direction `u` over 4 channels
  (the residual stream's mean direction) is `3 (1 + 0.1 z)`. Marker tokens, the first at position 32 to 96 of every
  sequence, then one every 129 to 257 positions, lie almost entirely on 3 "massive" channels (norm `sqrt(4096)`).
- Weights: normal with standard deviations 0.02 (`q_proj`, `k_proj` before the temperatures below), 0.0165 (`v_proj`)
  and 0.017 (`o_proj`); `sinks` normal with mean 0.75 and standard deviation 0.55. The massive channels' columns are
  0.01 times the usual in the q, k and v projections.
- Head structure, read through `u` (other entries of rows given a role 0.3 times the usual): key temperatures
  log-uniform on [0.6, 2]; through channels 184-191 (not rotated) each query head's logit offset against its sink,
  uniform on [-15, 2]; in 3 key/value heads ("edge heads") rotary pair 12 (period 199) adds `A cos((129 - d) theta)`
  of the distance `d` (A from 4 to 8), largest at and just past the window's far end; in another, 3 query heads
  ("marker heads") read the marker keys (channels 182-183) at logits of 100 to 120, the group's other 5 heads at 0.02
  of their drawn values; in another, 4 query heads ("self heads") add a multiple of the keys' content rows, giving the
  own key a logit 4 to 7 above the others (offset against the sink on [-1, 1]), so every key takes a share of the
  key and value gradients.
- On the scored draws of 1 x 4093, 4 x 2048, 1 x 8192 and 8 x 128 (float64 logits, every query row): the largest
  logit per draw is 141.56 to 177.97, on a marker key; 1.84% to 3.08% of the (head, query) rows have a logit past
  88.7, all in the marker heads, their next logit at least 78.9 lower; no other logit passes 21.8. From position 129
  on, edge heads put 47.4% to 98.9% of their keys' mass on the window's last 33 keys and 1.95% to 6.74% on its
  farthest (25.6% and 0.78% if uniform). Averaged over the queries, self heads give the own key 18.5% to 64.1% of
  their softmax weight, and the sink 0.01% to 94.7% of a head's, over 25% in 24 to 50 of the 64 heads per draw.

## Comparison

Every output uses `sqnr` against the reference rounded to bfloat16, with `min_db` 32 (`grad_hidden_states`), 31.5
(`grad_q_proj_weight`), 31.5 (`grad_k_proj_weight`), 34.5 (`grad_v_proj_weight`), 33 (`grad_o_proj_weight`) and 26.5
(`grad_sinks`). An element-wise bound relative to the baseline's error does not fit the five large gradients: where
the inputs make a gradient small by construction (the marker heads' one-hot rows, whose query gradient cancels to
rounding noise; heads whose sink takes nearly all of the mass; a sequence's last keys) the baseline's error is one
rounding sample and a correct implementation's another, many times larger: on the scored and 300 fresh 1 x 128 draws,
correct implementations rounding elsewhere than the module needed `k` up to 93.5, 2656, 30.0, 181 and 14.9 in that
order (the largest `(|err| - 2^-8 |y|) / max(|baseline err|, row RMS)`). `grad_sinks` uses `sqnr` as well, so that
its floor bounds the whole error, scale errors included. Each floor but `grad_sinks`'s is at least 3.1 dB below the
least accurate correct implementation over 4514 fresh draws and every scored draw (35.247, 34.919, 34.943, 37.643 and
36.527 dB in that order); `grad_sinks`'s is 2.2 dB below it (28.747 dB, on one fresh 1 x 4099 draw).
