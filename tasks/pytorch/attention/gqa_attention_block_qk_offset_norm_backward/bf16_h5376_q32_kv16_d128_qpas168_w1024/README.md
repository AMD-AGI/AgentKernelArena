# Backward of the sliding-window attention block of Gemma 3 27B (bf16, hidden 5376, 32 query heads, 16 key/value heads of 128, scale 168^-0.5, window 1024)

## Census origin

- Subset `model`; model `gemma_3_27b` (`google/gemma-3-27b-it` at revision `005ad3404e59d6023443cb575daa05336842228a`,
  the `text_config` of its `config.json`, with `Gemma3TextConfig`'s defaults for the fields it omits); phase train;
  direction backward (the vector-Jacobian product of the block).
- Block: `Gemma3Attention` in its 52 `sliding_attention` layers (`model.layers.{0-4, 6-10, ..., 60-61}`),
  `src/transformers/models/gemma3/modeling_gemma3.py` lines 296-373 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these 52 blocks 19.6% of the model's training floor, 66% of it in the backward.
- Configuration: hidden size 5376, 32 query and 16 key/value heads of 128, `query_pre_attn_scalar` 168 (softmax scale
  168^-0.5), `sliding_window` 1024, `rms_norm_eps` 1e-6, default RoPE with theta 1e4 over all 128 channels, no
  projection biases. The query and key norms scale by `1 + weight`; the values are not normalized.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                       [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                       [seq_len, 16 heads, 128]
v = hidden_states @ v_proj_weight^T                       [seq_len, 16 heads, 128]
q = q * (mean(q^2) + 1e-6)^-0.5 * (1 + q_norm_weight)     per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                        rotate_half(x) = [-x[64:], x[:64]]; k likewise
for the query at position p in head h (key/value head g = h // 2), over the keys j with p - 1024 < j <= p:
  a[p, h] = softmax_j(168^-0.5 * q[p, h] . k[j, g]) v[j, g]
out = a @ o_proj_weight^T                                 [seq_len, 5376]
```

Inputs: the forward's (`hidden_states` `[batch, seq_len, 5376]`, `cos` and `sin` `[seq_len, 128]` shared by the batch,
`q_proj_weight` `[4096, 5376]`, `k_proj_weight` and `v_proj_weight` `[2048, 5376]`, `o_proj_weight` `[5376, 4096]`,
`q_norm_weight` and `k_norm_weight` `[128]`) and `grad_out` `[batch, seq_len, 5376]`. Outputs: the gradients of
`sum(out * grad_out)` with respect to `hidden_states` and the six parameters, `grad_<name>` in each tensor's shape
(parameter gradients summed over the batch). Every tensor is bfloat16; nothing is mutated; nothing the forward saved is
given. The epsilon and the scale are constants of the task.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence and block of 1024 queries at a time
(softmax written out as `exp(x - max) / sum`); nothing is rounded. Check: on CPU draws of this task's generator (seeds 0
and 1 of 1 x 130, 3 x 129, 2 x 1030 with the `_edgekeysall` structure and 1 x 2100), Transformers' `Gemma3Attention`
(layer 0, eager attention, its float32 casts promoted to float64), differentiated with `torch.autograd.grad`, matched
all seven gradients to at most 4.7e-15 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma3Attention.forward` (lines 330-373) on its training path with the default "sdpa"
attention, the helpers it calls and the mask `create_sliding_window_causal_mask` builds for "sdpa" (none below 1024
tokens, a boolean sliding-window mask from 1024 on), and takes the backward with `torch.autograd.grad` through the
forward up to the output projection's input; the output projection's two gradients are written out as autograd
computes them. The forward rounds where the module rounds (bfloat16 projections, each q and k head normalized in
float32, times `1 + weight` and rounded to bfloat16, the rotary embedding in bfloat16). No production kernel computes
this block's backward with its projections, offset norms, rotary embedding and window, so the port is the baseline:
**the score is the speedup over this PyTorch port.** From 1024 tokens on it scores every key of a sequence and masks
all but the window.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 1 x 8192 | 4 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.641 | 1.28 | 2.96 | 6.51 | 8.39 | 19.4 | 23.4 | 75.5 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 58 cases. Eight performance cases run from
128 to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens two ways (1 x 8192,
8 x 1024), 4 x 4096 and 4 x 8192. Correctness-only cases: both axes at their maximum (8 x 8192); lengths below the
window, at 1024 and just past it (1025 to 1029); token counts at every residue modulo 32 overall and modulo 4 within
each power-of-two range from 128 up (`[128, 256)` to `[32768, 65536]`), lengths at every residue modulo 16; odd batches
of short, mid-length and long sequences; sequences ending 1, 2 or 3 rows past a multiple of 256 rows, alone (1 x 1025 to
1 x 4099) and in batches (2 x 514 to 6 x 6145), or one row short of a multiple of 1024 (2 x 1023) or 8192 rows
(1 x 8191, 8 x 8191); lengths at odd multiples of 64 rows (1 x 192, 3 x 320, 2 x 1088, 1 x 8128, 7 x 8128) and of 128 to
2048 rows (5 x 7040, 1 x 7936, 1 x 7680, 2 x 3072, 3 x 6144); last 128-row query tiles of 1 to 31 rows in 25 cases from
136 to 36870 tokens; three `_edgekeysall` cases (3 x 1029, 3 x 4099, 3 x 8192; Inputs) probing the window's edge at the
start and end of every query tile and the end of every key tile; and two `_hardtail` cases, 8 x 8191 and 7 x 7753 (the
token count one short of a multiple of 256).

## Inputs

All drawn by `inputs.py`. The checkpoint's license rules out statistics of its weights, so the weights are synthetic.

- `cos`, `sin`: `Gemma3RotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output at its initial weight (`1 + weight` = 1): normal, each channel scaled by
  `exp(0.25 z)`, unit mean square, plus a component of norm 3 along a random direction `u` (the residual stream's mean);
  in 4 random channels 1 in 32 tokens spike to 8 times the median channel scale.
- Weights: normal with standard deviation 0.02 (the configuration's `initializer_range`); `1 + q_norm_weight` and
  `1 + k_norm_weight` are `1.5 exp(0.1 z)`.
- Edge heads: in 2 random key/value heads (4 query heads), rotary pairs 20 and 27 (periods 112 and 306 positions) of
  the queries and keys read `u` (norm 1.0) with phases that put their logit term's largest value at distance 1023.5,
  between the window's farthest key and the first key past it; pair 56 (0.32 rad over the window) reads `u` a quarter
  turn apart, a term `A sin(d theta)`. Over the queries that have a key at distance 1023, each edge head puts 1.11% to
  1.95% of its mass on that key on average from 4096 tokens on (uniform: 0.098%; other heads at most 0.13%).
- Self heads: the 4 query heads of two other key/value heads mix that head's key rows into their own (a share uniform
  on [0.36, 0.44]) and put 37.7% to 94.7% of a query's mass on its own key on average (other heads: 0.04% to 6.2%).
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss in bfloat16 training without loss scaling) or,
  on a fair coin per draw drawn after every other input, 2^-8 (a token-sum loss): 53 of the 116 scored draws.
- Suffix-keyed structure (cases added later do not carry it): `_edgekeysall` gives the tokens at positions 1023 and 0
  modulo 1024 of sequences 0, 3, 6, ..., 1022 and 1023 of sequences 1, 4, 7, ... and 0 and 1 of sequences 2, 5, 8, ...
  2.5 times the component along `u` and the queries at 1023, 1022 and 0 modulo 1024 there 4 times the `grad_out`;
  `_hardtail` gives the batch's last 256 tokens 16 times the `grad_out`.
- The largest logit (float64 from the inputs, every row of every scored draw) is 13.107 to 16.494 per draw.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction` 5e-6 (each element within
`8 max(|b - y|, r) + 2^-8 |y|` of the float64 reference `y`, `b` the baseline's output and `r` the RMS of its error over
the element's token row; at most 5e-6 of the elements past that, none past 16 times it; the bias test). The rule: the
baseline and every implementation tried that keeps the logits in float32 (flash-style cores with `D` from the float32 or
bfloat16 output or as `rowsum(P * dP)`, float32 cores, norms and rotary embedding in float32 rounded once, fused
projections, float32 throughout) stays within it with its errors doubled on the 116 scored and 2710 fresh draws: they
need up to 3 elements of a 1 x 128 draw, which the fraction admits, with bias below the threshold. On those draws a
token row set to zero fails the bound in every case, and a row scaled by 0.8 fails it in every case up to 36870 tokens
but not on every row from 54271 tokens, where the fraction admits more elements than the fewest such a row exceeds the
bound by: the bound keeps the doubled-error rule there. Transformers' eager attention (bfloat16 logits) is left out of
the set: it exceeds the fraction on 32 of those draws (`_edgekeysall` cases, 1 x 1025, 3 x 6144 and 7 x 8128).

The weight gradients use `sqnr` against the reference rounded to bfloat16, `min_db` 35.5 (q and k projections), 39
(v), 39.5 (o), 32.5 (`grad_q_norm_weight`) and 32 (`grad_k_norm_weight`), each norm weight's gradient on its own. Each
floor is at least 3 dB below the least accurate implementation of the same set over those draws (lowest 38.85, 38.59,
42.20, 42.59, 35.75 and 35.05 dB in that order). The eager module falls below the q, k, v and o floors on 6, 57, 590
and 698 of the 2826 draws.
