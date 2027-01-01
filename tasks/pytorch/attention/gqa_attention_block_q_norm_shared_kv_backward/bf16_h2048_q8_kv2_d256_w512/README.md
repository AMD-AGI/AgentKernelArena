# Backward of the Gemma 3n E4B sliding-window attention block over stored keys and values (bf16, hidden 2048, 8 query heads, 2 key/value heads of 256, window 512)

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`,
  its `text_config`); phase train; direction backward.
- Block: `Gemma3nTextAttention` (`src/transformers/models/gemma3n/modeling_gemma3n.py` lines 1162-1257 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 12 `sliding_attention` layers that
  reuse the keys and values layer 18 stores (`kv_sharing_modes` "reuse", `model.layers.{20-23, 25-28, 30-33}.self_attn`:
  no `k_proj`, `v_proj`, `k_norm` or `v_norm`). The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these blocks 4.06% of the model's training floor, 66% of it in the backward (2.68%).

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 8 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight      per head, over its 256 channels
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[128:], x[:128]]
a[p, h] = softmax_j(q[p, h] . k[h // 4, j]) v[h // 4, j]   over the keys p - 511 <= j <= p (scale 1)
out = a @ o_proj_weight^T                            [seq_len, 2048]
```

Inputs: `hidden_states` and `grad_out` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 256]` (the model's tables,
shared by the batch, equal halves); `key_states` (`k`) and `value_states` (`v`) `[batch, 2, seq_len, 256]`, the stored
keys and values as the module receives them (normalized, the keys rotated), given contiguous; `q_proj_weight`,
`o_proj_weight` `[2048, 2048]`, `q_norm_weight` `[256]`. Outputs: the gradients of `sum(out * grad_out)` with respect to
`hidden_states`, `key_states`, `value_states` and the three parameters, `grad_<name>` in each tensor's shape (parameter
gradients summed over the batch). Every tensor is bfloat16; nothing is mutated; nothing the forward saved is given. The
epsilon, window and scale are constants. In training the stored keys and values receive the sum of every reading layer's
gradients; this task returns one layer's.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence at a time, the attention in blocks
of 1024 queries over the keys their window reaches, the output projection's gradients written out; nothing is rounded.
Check: on seeds 11 and 12 (CPU draws) of 1 x 130, 3 x 129, 1 x 512, 2 x 514 and 2 x 1023, Transformers'
`Gemma3nTextAttention` (layer 20) in float64 (eager attention, the mask `create_sliding_window_causal_mask` builds,
float32 casts promoted) differentiated with `torch.autograd.grad` matched all six gradients to at most 4.5e-15 of each
one's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma3nTextAttention.forward` (lines 1200-1257, with its decorator) on its training path
with the default "sdpa" attention, the helpers it calls and the mask `create_sliding_window_causal_mask` builds for
"sdpa" (none below 512 tokens, then a boolean window mask over every query-key pair). `run()` takes the backward with
`torch.autograd.grad` up to the attention output and writes the output projection's gradients out as `F.linear`'s
backward computes them (no forward output). It rounds where the module rounds and is bitwise reproducible. No production
kernel computes this block's backward with its projections, norm and rotary embedding: **the score is the speedup over
this PyTorch port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 4 x 2048 | 1 x 8192 | 3 x 4096 | 2 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.296 | 0.434 | 0.442 | 1.27 | 3.19 | 4.31 | 8.41 | 8.32 | 16.1 | 21.5 | 31.7 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 74 cases. The eleven performance cases are
the table's, 128 to 32768 tokens with the inventory point 1 x 4093. Correctness-only: 8 x 8192; sequences one key
shorter and one and four longer than the window; long sequences ending in a last tile of 1 to 3 rows, 4 to 31 rows or
one row short of a multiple of 64, 128 and 256 rows (1 x 7169, 1 x 7170, 1 x 7190, 1 x 8191; 6 x 6913, 7 x 5891,
8 x 5128, 7 x 8191, 8 x 8191); sequence lengths 1-3 rows past a multiple of 512, 1024, 2048 and 4096, short and long,
alone and batched; lengths and token counts at every residue modulo 32, token counts at every residue modulo 4 in each
power-of-two range from 128 up, and odd multiples of every power of two from 16 to 65536 tokens (of 32 to 2048 also
within 4096-8192 and 32768-65536); odd batches of short, mid-length and long sequences; and 1 x 136, 1 x 149, 1 x 150
and 1 x 157, short cases at residues modulo 32 only long cases held. 1 x 4099, 1 x 7169, 5 x 7379, 6 x 6913, 7 x 8191
and 8 x 8191 are `_tails` cases (Inputs).

## Inputs

All drawn by `inputs.py`. Gemma 3n's checkpoint is under the Gemma license, so no statistics of its trained weights are
used: the projection weights take the configuration's `initializer_range`.

- `cos`, `sin`: `Gemma3nRotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output (weight ones): normal, each channel scaled by `exp(0.25 z)`, normalized
  to unit mean square, plus a component of norm 3 along a random direction `u` shared by every token; in 4 random
  channels 1/32 of the tokens carry spikes of 8 times the median channel scale.
- `key_states`, `value_states`: the storing layer's, from its own input drawn alike: its key and value projections
  (standard deviation 0.02) rounded to bfloat16, each head RMS-normalized in float32, the keys times a key norm weight
  `0.25 exp(0.1 z)`, rounded to bfloat16, the keys rotated in bfloat16, as the module computes them.
- Weights: normal with standard deviation 0.02; `q_norm_weight` is `0.5 exp(0.1 z)`. With unit norm weights a query-key
  logit has a standard deviation of 16 and most rows are nearly one-hot; the product 0.125 of the two norm weights,
  split so that `q_norm_weight`'s mean is away from 1, brings it to about 2.
- Edge heads: in one random key/value head, rotary pairs 40 and 54 (periods 112 and 306 positions) of the storing
  layer's key rows and of 2 of its 4 query heads' rows read `u` (norm 1, added to their random entries) at phases that
  put the largest term of their logits at distance 511.5, between the window's farthest key and the first key past it.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling), times 2^12 (a token-sum loss's) on a fair coin drawn last. In `_tails` cases every sequence's last 16 token
  rows are 64 times larger.
- On the scored draws the largest logit (float64 from the inputs, over every row of every sequence and head) is 15.12,
  far below 88.7, where `exp` overflows float32. Over the queries at positions 511 and later of the draws longer than
  600 tokens, the window's farthest key takes on average at least 0.85% of a row's mass in each edge head and at most
  0.27% in the other heads (0.195% under uniform attention). 77 of the 148 draws take the token-sum magnitude (both of
  8 x 8191's, one of 7 x 8191's), both of 8 x 8192's the token-mean one.

## Comparison

`grad_hidden_states` uses `sqnr` with `min_db` 36 (against the reference rounded to bfloat16): each sequence's first
query sees only its own key, so its row is exactly zero in the reference, and implementations leave rounding noise there
that a per-element bound against the baseline's own noise cannot judge.

`grad_key_states` and `grad_value_states` use `baseline_relative` with `k = 8` and `max_violation_fraction` 3e-3 and
2e-3: each element within 8 times the larger of the baseline's error there and its error RMS over the row of 256
channels, plus 2^-8 |reference|, except that fraction of the elements, none past 16 times the bound, and the bias test.
A key near its sequence's end is read by few queries, so its gradient sums a few cancelling terms `P (dP - D)`, where
each implementation's error is an independent rounding sample, larger than the baseline's float32 sums rounded once. The
rule: with their errors doubled, the implementations listed last (Transformers' eager attention excepted) keep within
each fraction (at most 2.75e-3 and 1.71e-3 of the elements past `k = 4`, on 128-token draws), and as they are within
half of it (1.26e-3 and 3.20e-4 past `k = 8`); the eager attention needs 1.88e-3 and 7.72e-4. A dropped (zeroed) key or
value row exceeds 16 times the bound at every size.

The weight gradients use `sqnr`, at least 36 dB (`grad_q_proj_weight`), 35.4 dB (`grad_o_proj_weight`) and 33.5 dB
(`grad_q_norm_weight`, one row of 256 elements): at 128 tokens a weight gradient sums few tokens, and correct
implementations' errors are independent samples at every element.

Each floor is at least 3 dB below the least accurate of these implementations over the 148 scored and 5372 other draws
(lowest SQNRs of `grad_hidden_states` and the weight gradients 39.10, 39.01, 38.48 and 37.11 dB, in that order;
per-element peaks at most 6.8 times the bound): the baseline, flash-style attention with `D` from the float32 or
bfloat16 output or as `rowsum(P dP)`, probabilities and `dS` in bfloat16 or float32, the normalized and rotated queries
rounded once, float32 q projections, attention-output gradients or input-gradient products, float32 throughout, and
Transformers' eager attention (bfloat16 logits), the least accurate.
