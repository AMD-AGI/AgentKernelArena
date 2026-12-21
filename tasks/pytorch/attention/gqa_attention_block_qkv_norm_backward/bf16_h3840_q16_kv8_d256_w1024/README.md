# Backward of the sliding-window attention block of Gemma 4 12B (bf16, hidden 3840, 16 query heads, 8 key/value heads of 256, window 1024)

## Census origin

- Subset `model`; model `gemma_4_12b` (`google/gemma-4-12B` at revision `1a2c7729392586f5ecddae8807ee2ef741eabb9a`,
  the `text_config` of its `config.json`); phase train; direction backward (the vector-Jacobian product of the block).
- Block: `Gemma4UnifiedTextAttention` in its 40 `sliding_attention` layers (`model.layers.{0-4, 6-10, ..., 42-46}`),
  `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` lines 330-440 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these 40 blocks 25.2% of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 3840, 16 query and 8 key/value heads of 256, `sliding_window` 1024, `rms_norm_eps` 1e-6,
  default RoPE with `rope_theta` 1e4 over all 256 channels, no projection biases, attention scale 1.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                      [seq_len, 16 heads, 256]
k = hidden_states @ k_proj_weight^T                      [seq_len, 8 heads, 256]
v = hidden_states @ v_proj_weight^T                      [seq_len, 8 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight          per head, over its 256 channels; k likewise with k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                          per head, no weight
q = q * cos + rotate_half(q) * sin                       rotate_half(x) = [-x[128:], x[:128]]; k likewise
for the query at position p in head h (key/value head g = h // 2), over the keys j with p - 1024 < j <= p:
  a[p, h] = softmax_j(q[p, h] . k[j, g]) v[j, g]         scale 1: no 1/sqrt(256)
out = a @ o_proj_weight^T                                [seq_len, 3840]
```

Inputs: the forward's (`hidden_states` `[batch, seq_len, 3840]`, `cos` and `sin` `[seq_len, 256]` shared by the batch,
`q_proj_weight` `[4096, 3840]`, `k_proj_weight` and `v_proj_weight` `[2048, 3840]`, `o_proj_weight` `[3840, 4096]`,
`q_norm_weight` and `k_norm_weight` `[256]`) and `grad_out` `[batch, seq_len, 3840]`. Outputs: the
gradients of `sum(out * grad_out)` with respect to `hidden_states` and the six parameters, `grad_<name>` in each
tensor's shape (parameter gradients summed over the batch). Every tensor is bfloat16; nothing is mutated; nothing the
forward saved is given. The epsilon and the scale are constants of the task.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence and block of 1024 queries at a time
(softmax written out as `exp(x - max) / sum`); nothing is rounded. Check: on CPU draws of this task's generator (seeds 0
and 1 of 1 x 130, 3 x 129 and 2 x 1030 with the `_edgekeysall` structure), Transformers' `Gemma4UnifiedTextAttention`
(layer 0, eager attention, its float32 casts promoted to float64), differentiated with `torch.autograd.grad`, matched
all seven gradients to at most 1.24e-14 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma4UnifiedTextAttention.forward` (lines 380-440, without its decorator) on its training
path with the model's default "sdpa" attention and the helpers it calls, with the mask
`create_sliding_window_causal_mask` builds for "sdpa" (none below 1024 tokens, a boolean sliding-window mask from 1024
on), and takes the backward with `torch.autograd.grad` through the forward up to the output projection's input; the
output projection's two gradients are written out as autograd computes them, without its forward output. The forward
rounds where the module rounds (bfloat16 projections, each head normalized in float32, times its weight and rounded to
bfloat16, the rotary embedding in bfloat16, `scaled_dot_product_attention`). No production kernel computes this
block's backward with its projections, three norms, rotary embedding and window, so the port is the baseline: **the
score is the speedup over this PyTorch port.** From 1024 tokens on it scores every key of a sequence and masks all
but the window.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.607 | 1.11 | 3.06 | 6.94 | 8.98 | 10.6 | 18.1 | 50.1 | 70.5 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 63 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways and 32768 tokens two
ways. Correctness-only cases: both axes at their maximum; lengths below the window, at 1023, 1024 and just past it;
token counts at every residue modulo 32 and at every residue modulo 4 in each power-of-two range from 128 up, lengths at
every residue modulo 16; odd batches; odd multiples of every power of two from 16 to 65536 tokens, those of 32 to 2048
both in `[4096, 8192)` and in `[32768, 65536]`; full logits past 2^31 elements (3 x 6691); long sequences ending 1, 3 or
6 rows past a 64-, 128- and 256-row tile or one short of a multiple of 256, alone (1 x 7937, 1 x 7939, 1 x 4102,
1 x 8191) and in batches (7 x 6145, 6 x 7939, 7 x 8191); three `_edgekeysall` cases (3 x 1028, 3 x 2050, 3 x 8190)
probing the window's edge at the start and end of every query tile and the end of every key tile; and two `_hardtail`
cases, 8 x 8191 (every sequence one short of a multiple of 256) and 7 x 7753 (the token count one short of a multiple of
256).

## Inputs

All drawn by `inputs.py`; weight scales follow per-tensor statistics of the trained checkpoint (`google/gemma-4-12B` at
the pinned revision, Apache-2.0, read once from its safetensors files).

- `cos`, `sin`: the model's sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output: normal, channels scaled by `exp(0.25 z)`, unit mean square, plus a
  component of norm 3 along a random direction `u`, all times 41 (the trained `input_layernorm` weights' median RMS);
  1 in 32 tokens of 4 channels spike to 8 times the median scale. Every head's sum of squares passes float16's range.
- Weights: normal with standard deviations 0.0163, 0.0161, 0.0165 and 0.0154 (q, k, v, o); both norm weights are
  `sqrt(0.125) exp(0.1 z)`, the trained product (1.0 times 0.125) split evenly.
- Edge heads: in 2 random key/value heads, rotary pairs 40 and 54 read `u` with phases whose logit term peaks at
  distance 1023.5, and the slow pair 112 (0.32 rad over the window) reads it a quarter turn apart; each pair's component
  along `u` has norm 1.0. They put 0.116% to 19.5% of a query's mass on its key at distance 1023 on average (uniform:
  0.098%; other heads' average at most 0.30%).
- Self heads: the 4 query heads of two other key/value heads mix their key rows into their own (a share uniform on
  [0.25, 0.32]) and put 38.7% to 95.8% of a query's mass on its own key on average (other heads: 0.13% to 4.0%).
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss in bfloat16 training without loss scaling) or,
  on a fair coin per draw drawn after every other input, 2^-8 (a token-sum loss); 63 of the 126 scored draws take 2^-8.
- Suffix-keyed structure (cases added later do not carry it): `_edgekeysall` gives the tokens at positions 1023 and 0
  modulo 1024 of sequences 0, 3, 6, ..., 1022 and 1023 of sequences 1, 4, 7, ... and 0 and 1 of sequences 2, 5, 8, ...
  2.5 times the component along `u` and the queries at 1023, 1022 and 0 modulo 1024 there 4 times the `grad_out`;
  `_hardtail` gives the batch's last 256 tokens 16 times the `grad_out`.
- Logits are below `256 x 1.0055084 x max(q_norm_weight) x max(k_norm_weight)` (1 + 361/65536 the tables' largest
  `cos^2 + sin^2`), 51.4 to 70.5 on the scored draws; the largest (float64, every row of every scored draw) is 13.55 to
  22.92 per draw.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction` 3e-5. The rule: the baseline and
every implementation tried that keeps the logits in float32 (flash-style cores with `D` from the float32 or bfloat16
output or as `rowsum(P * dP)`, float32 cores, norms and rotary embedding in float32 rounded once) stays within it on
every draw with its errors doubled; on the 126 scored and 304 fresh draws they need up to 2.64e-5 at `k = 8`, with bias
z at most 0.66 of the threshold. Transformers' eager attention, which rounds the logits to bfloat16, passes every draw
(at most 1.04e-6 admitted) but not with its errors doubled.

The weight gradients use `sqnr` against the reference rounded to bfloat16, `min_db` 31.5 (q and k projections), 35 (v),
35.5 (o), 28.5 (`grad_q_norm_weight`) and 27 (`grad_k_norm_weight`): with their errors doubled, correct implementations
need `k = 8` with up to 1.40e-3 of a projection weight gradient's elements admitted (the eager module) and 2 of a norm
weight gradient's 256. Each floor is at least 3 dB below the least accurate of the baseline, the eager module and the
implementations above over the scored draws and 304 fresh ones (the eager module on 116 of them): lowest 34.91, 34.61,
38.46, 38.56, 31.580 and 30.10 dB in that order; the baseline's lowest on the scored draws are 36.82, 36.59, 40.82,
41.11, 32.08 and 30.69 dB.
