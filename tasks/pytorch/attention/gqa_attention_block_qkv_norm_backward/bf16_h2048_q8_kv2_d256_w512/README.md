# Backward of the sliding-window attention block of Gemma 3n E4B (bf16, hidden 2048, 8 query heads, 2 key/value heads of 256, window 512)

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`,
  its `text_config`); phase train; direction backward.
- Block: `Gemma3nTextAttention` (`src/transformers/models/gemma3n/modeling_gemma3n.py` lines 1162-1257 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 16 `sliding_attention` layers that
  compute their own keys and values. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these blocks
  6.61% of the model's training floor, 67% of it in the backward (4.44%).
- Configuration: `sliding_window` 512, `rms_norm_eps` 1e-6, `rope_local_base_freq` 1e4, scale 1, no biases.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 8 heads, 256]
k = hidden_states @ k_proj_weight^T                  [seq_len, 2 heads, 256]
v = hidden_states @ v_proj_weight^T                  [seq_len, 2 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight      per head, over its 256 channels; k likewise with k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                      per head, no weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[128:], x[:128]]; k likewise
a[p, h] = softmax_j(q[p, h] . k[j, h // 4]) v[j, h // 4]   over the keys p - 511 <= j <= p (scale 1)
out = a @ o_proj_weight^T                            [seq_len, 2048]
```

Inputs: `hidden_states` and `grad_out` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 256]` (the model's tables,
shared by the batch, equal halves); `q_proj_weight` `[2048, 2048]`, `k_proj_weight`, `v_proj_weight` `[512, 2048]`,
`o_proj_weight` `[2048, 2048]`, `q_norm_weight`, `k_norm_weight` `[256]`. Outputs: the gradients of
`sum(out * grad_out)` with respect to `hidden_states` and the six parameters, `grad_<name>` in each tensor's shape
(parameter gradients summed over the batch). Every tensor is bfloat16; nothing is mutated; nothing the forward saved is
given. The epsilon, the window and the scale are constants. `hidden_states` is an RMS norm's output, every token at
about unit root mean square.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence at a time, the attention one block
of 1024 queries at a time over the keys its window reaches (softmax written out as `exp(x - max) / sum`), the output
projection's gradients written out; nothing is rounded. Check: on seeds 11 and 12 of 1 x 130, 3 x 129, 1 x 512, 2 x 514
and 2 x 1023, Transformers' `Gemma3nTextAttention` in float64 (eager attention, the mask
`create_sliding_window_causal_mask` builds, float32 casts promoted) differentiated with `torch.autograd.grad` matched
all seven gradients to at most 5.0e-15 of each one's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma3nTextAttention.forward` (lines 1200-1257, with its decorator) on its training path
with the default "sdpa" attention, the helpers it calls and the mask `create_sliding_window_causal_mask` builds for
"sdpa" (none below 512 tokens, then a boolean window mask over every query-key pair). `run()` takes the backward with
`torch.autograd.grad` up to the attention output and writes the output projection's gradients out as `F.linear`'s
backward computes them (no forward output). It rounds where the module rounds and is bitwise reproducible. No production
kernel computes this block's backward with its projections, norms and rotary embedding: **the score is the speedup over
this PyTorch port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 512 | 1 x 2048 | 1 x 4093 | 4 x 2048 | 1 x 8192 | 3 x 4096 | 2 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.514 | 0.709 | 0.691 | 1.60 | 3.70 | 5.00 | 9.20 | 9.18 | 17.2 | 23.3 | 33.6 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 73 cases. Eleven performance cases, 128 to
32768 tokens: 1 x 128, 8 x 128, 1 x 512, 1 x 2048, the inventory point 1 x 4093, 4 x 2048, 1 x 8192, 3 x 4096, 2 x 8192,
8 x 4096, 4 x 8192. Correctness-only: 8 x 8192; sequences one key shorter and one to four longer than the window; long
sequences ending in a 1-, 2-, 3-, 12-, 30- or 31-row tile or one row short of a multiple of 64, 128 and 256 rows, alone
and in batches up to the largest such token counts (7 x 8191, 8 x 8191); sequence lengths that are odd multiples of 64
(1 x 192, 3 x 320, 1 x 8128, 8 x 8128) and of each power of two from 128 to 2048 (5 x 384, 3 x 8064, 1 x 3840, 2 x 7680,
1 x 7168 and 3 x 6144 among them); lengths 1, 2 and 3 past a multiple of 2048, and of 4096, alone and in batches
(1 x 2049, 2 x 2050, 3 x 2051, 1 x 4097, 2 x 4098, 3 x 4099, 2 x 6145, 1 x 6147); odd and even batches of short,
mid-length and long sequences whose lengths and token counts, with the others', take every residue modulo 32, the token
counts every residue modulo 4 in each power-of-two range from 128 up; odd multiples of 16 to 2048 tokens between 4096
and 8192. 1 x 7937, 5 x 7939, 7 x 8191 and 8 x 8191 are `_tails` cases (Inputs).

## Inputs

All drawn by `inputs.py`. Gemma 3n's checkpoint is under the Gemma license, so no statistics of its trained weights are
used: the projection weights take the configuration's `initializer_range`.

- `cos`, `sin`: `Gemma3nRotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output (weight at its initialization, ones): normal, each channel scaled by
  `exp(0.25 z)`, normalized to unit mean square, plus a component of norm 3 along a random direction `u` shared by every
  token; in 4 random channels 1/32 of the tokens carry spikes of 8 times the median channel scale.
- Weights: normal with standard deviation 0.02. `q_norm_weight` is `0.5 exp(0.1 z)` and `k_norm_weight`
  `0.25 exp(0.1 z)`: with unit norm weights a query-key logit has a standard deviation of 16 and most rows are nearly
  one-hot; the product 0.125, split so that neither weight's mean is near 1, brings it to about 2.
- Edge heads: in one random key/value head, rotary pairs 40 and 54 (periods 112 and 306 positions) of the key rows and
  of 2 of its query heads' rows read `u` (norm 1, added to their random entries) at phases that put the largest term of
  their logits at distance 511.5, between the window's farthest key and the first key past it.
- Self heads: in the other key/value head, 2 of its 4 query heads take `sqrt(1 - m^2)` times their random rows plus `m`
  times the head's key rows (`m` uniform on [0.125, 0.22]), so that a query's own key carries much of its mass and every
  key, a sequence's last ones included, carries key and value gradient.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling), times 2^12 (a token-sum loss's) on a fair coin drawn last. In `_tails` cases (keyed on the suffix) every
  sequence's last 16 token rows are 64 times larger.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): a logit is at most
  `256 R max(q_norm_weight) max(k_norm_weight)`, with `R` the tables' largest `cos^2 + sin^2`, 50.5 to 65.8 per draw,
  and the largest logit is 15.90. Over the queries past the window of the draws longer than 600 tokens, the window's
  farthest key takes on average at least 0.86% of a row's mass in each edge head and at most 0.28% in the other heads
  (0.195% under uniform attention); the self heads put 6.0% to 66.5% of a query's mass on its own key on average (the
  other heads at most 0.42% on sequences of 4093 tokens or more). 65 of the 146 draws, one of 8 x 8192's two among
  them, take the token-sum magnitude.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction` 1e-5 (default `k = 2`, no
violation): implementations rounding at other points than the baseline make independent errors of similar size, and at
128 tokens rows that few queries or keys feed leave single elements whose error is an independent rounding sample. The
rule: the fraction admits fewer elements than a zeroed token row puts past the bound at every size (1342 at 65536
tokens, against at least 1619 on every draw measured), and the 2 elements the implementations below put past it on one
of 3002 draws of 1 x 128. Over the 146 scored and 7374 other draws, the baseline and implementations rounding at fewer
or other points (flash-style attention with `D` from the float32 or bfloat16 output or as `rowsum(P dP)`, probabilities
and `dS` in bfloat16 or float32, normalized and rotated queries and keys rounded once, float32 projections into the
norms, a fused input-gradient product, the module's rounding with flash-style attention, float32 throughout) stay within
1.42 times the bound and below 0.79 of the bias test's threshold.

The projection weight gradients use `sqnr` with `min_db` 34.5 (`grad_q_proj_weight`, `grad_k_proj_weight`) and 35
(`grad_v_proj_weight`, `grad_o_proj_weight`), the norm-weight gradients 32.5, against the reference rounded to bfloat16:
at 128 tokens a weight gradient sums few tokens and those implementations needed `k` up to 17.8; a norm weight's
gradient is one row of 256 elements. Each floor but `grad_k_norm_weight`'s is at least 3 dB below the least accurate of
them over the same draws, that one 2.6 dB (lowest SQNRs 39.09, 38.97, 40.28, 40.35, 35.63 and 35.15 dB in that order).
Transformers' eager attention, which rounds the logits to bfloat16, is not in that set: it stays above every floor on
those draws (lowest 37.33, 37.09, 37.60, 37.66, 34.30 and 34.58 dB) but put 9 elements of `grad_hidden_states` past its
bound on one 128-token draw.
