# Backward of the sliding-window attention block of Gemma 4 31B (bf16, hidden 5376, 32 query heads, 16 key/value heads of 256, window 1024)

## Census origin

- Subset `model`; model `gemma_4_31b` (`google/gemma-4-31B-it` at revision `842da3794eaa0b77d5f08bae87a17459d91ff475`,
  the `text_config` of its `config.json`); phase train; direction backward (the vector-Jacobian product of the block).
- Block: `Gemma4TextAttention` in its 50 `sliding_attention` layers (`model.layers.{0-4, 6-10, ..., 54-58}`),
  `src/transformers/models/gemma4/modeling_gemma4.py` lines 1150-1260 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these 50 blocks 30.6% of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 5376, 32 query and 16 key/value heads of 256, `sliding_window` 1024, `rms_norm_eps` 1e-6,
  default RoPE with `rope_theta` 1e4 over all 256 channels, no projection biases, attention scale 1.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                      [seq_len, 32 heads, 256]
k = hidden_states @ k_proj_weight^T                      [seq_len, 16 heads, 256]
v = hidden_states @ v_proj_weight^T                      [seq_len, 16 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight          per head, over its 256 channels; k likewise with k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                          per head, no weight
q = q * cos + rotate_half(q) * sin                       rotate_half(x) = [-x[128:], x[:128]]; k likewise
for the query at position p in head h (key/value head g = h // 2), over the keys j with p - 1024 < j <= p:
  a[p, h] = softmax_j(q[p, h] . k[j, g]) v[j, g]         scale 1: no 1/sqrt(256)
out = a @ o_proj_weight^T                                [seq_len, 5376]
```

Inputs: the forward's (`hidden_states` `[batch, seq_len, 5376]`, `cos` and `sin` `[seq_len, 256]` shared by the batch,
`q_proj_weight` `[8192, 5376]`, `k_proj_weight` and `v_proj_weight` `[4096, 5376]`, `o_proj_weight` `[5376, 8192]`,
`q_norm_weight`, `k_norm_weight` `[256]`) and `grad_out` `[batch, seq_len, 5376]`. Outputs: the gradients of
`sum(out * grad_out)` with respect to `hidden_states` and the six parameters, `grad_<name>` in each tensor's shape
(parameter gradients summed over the batch). Every tensor is bfloat16; nothing is mutated; nothing the forward saved is
given. The epsilon and the scale are constants of the task.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence and block of 1024 queries at a time
(softmax written out as `exp(x - max) / sum`); nothing is rounded. Check: on GPU draws of this task's generator (both
seeds of 1 x 128, 3 x 135, 1 x 1025 and 3 x 1028 with the `_edgekeysall` structure), Transformers' `Gemma4TextAttention`
(a sliding-attention layer, eager attention, its float32 casts promoted to float64), differentiated with
`torch.autograd.grad`, matched all seven gradients to at most 1.1e-14 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma4TextAttention.forward` (lines 1199-1260 with its decorator) on its training path with
the default "sdpa" attention, the helpers it calls and the mask `create_sliding_window_causal_mask` builds for "sdpa"
(none below 1024 tokens, a boolean sliding-window mask from 1024 on), and takes the backward with `torch.autograd.grad`
through the forward up to the output projection's input; that projection's two gradients are written out as autograd
computes them, without its forward output. The forward rounds where the module rounds (bfloat16 projections, each head
normalized in float32, times its weight and rounded to bfloat16, bfloat16 rotary embedding, SDPA). No production kernel computes this block's backward with its projections,
three norms, rotary embedding and window, so the port is the baseline: **the score is the speedup over this PyTorch
port.** From 1024 tokens on it scores every key of a sequence and masks all but the window.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.883 | 2.00 | 5.89 | 13.8 | 18.1 | 21.5 | 39.4 | 104 | 155 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 72 cases. The nine performance cases are
those timed above (the inventory point 1 x 4093 among them). Correctness-only cases: both axes at their maximum; lengths
below, at and just past the window; token counts and sequence lengths at every residue modulo 32, token counts at every
residue modulo 4 in each power-of-two range from 128 up; odd batches; odd multiples of every power of two from 16 to
65536 tokens, those of 32 to 2048 in `[4096, 8192)` and `[32768, 65536]`; full logits past 2^31 elements (2 x 5793;
1 x 8192 holds exactly 2^31); long sequences whose last 64-, 128- and 256-row tiles hold 1 row, 6 rows or one short of a
full tile alone (1 x 7937, 1 x 4102, 1 x 8191), and 1, 3 or 28 rows or one short in batches (7 x 6145, 6 x 7939,
2 x 7964, 7 x 8191); a flattened batch one token past a multiple of 2048 (7 x 7607); three `_edgekeysall` cases
(3 x 1028, 3 x 2050, 3 x 8190) probing the window's edge at the start and end of every query tile and the end of every
key tile; and two `_hardtail` cases, 8 x 8191 (every sequence one short of a multiple of 256) and 7 x 7753 (the token
count one short of a multiple of 256).

## Inputs

All drawn by `inputs.py`; scales follow per-tensor statistics of the trained checkpoint (`google/gemma-4-31B-it` at
the pinned revision, Apache-2.0, read once from its safetensors files).

- `cos`, `sin`: the model's sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output: normal, channels scaled by `exp(0.25 z)`, unit mean square, plus a
  component of norm 3 along a random direction `u`, all times 48.2 (the trained `input_layernorm` weights' median RMS
  over the sliding-attention layers); 1 in 32 tokens of 4 channels spike to 8 times the median scale. Every head's sum
  of squares passes float16's range (at least 126000 on the scored draws).
- Weights: normal with standard deviations 0.016, 0.016, 0.0165 and 0.014 (q, k, v, o); both norm weights are
  `sqrt(0.125) exp(0.1 z)`, the trained product (1.0 times 0.125) split evenly.
- Edge heads: in 4 random key/value heads, rotary pairs 80 and 54 read `u` with phases whose logit term peaks at
  distance 1023.5, and the slow pair 112 (0.32 rad over the window) reads it a quarter turn apart; each pair's component
  along `u` has norm 1.0 (the forward's has 2.5). Over the queries that have a key at distance 1023, each edge head
  puts 0.16% to 17.9% of its mass on that key on average (uniform: 0.098%).
- Self heads: the 8 query heads of four other key/value heads mix their key rows into their own (a share uniform on
  [0.25, 0.32]) and put 37.5% to 95.8% of a query's mass on its own key on average (other heads: 0.029% to 6.2%).
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss in bfloat16 training without loss scaling) or,
  on a fair coin per draw drawn after every other input, 2^-8 (a token-sum loss); 81 of the 144 scored draws take
  2^-8.
- Suffix-keyed structure (cases added later do not carry it): `_edgekeysall` gives the tokens at positions 1023 and 0
  modulo 1024 of sequences 0, 3, 6, ..., 1022 and 1023 of sequences 1, 4, 7, ... and 0 and 1 of sequences 2, 5, 8, ...
  2.5 times the component along `u` and the queries at 1023, 1022 and 0 modulo 1024 there 4 times the `grad_out`;
  `_hardtail` gives the batch's last 256 tokens 16 times the `grad_out`.
- Logits are below `256 x 1.0055084 x max(q_norm_weight) x max(k_norm_weight)` (1 + 361/65536 the tables' largest
  `cos^2 + sin^2`), 50.1 to 68.0 on the scored draws; the largest (float64, every row of every scored draw) is
  13.97 to 22.64 per draw.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction` 6e-6, which admits fewer
elements than a token row scaled by 0.8 puts over the bound at the largest case. The rule: the baseline and every
implementation tried (Transformers' eager attention with bfloat16 logits; flash-style cores with `D` from the float32
or bfloat16 output or as `rowsum(P * dP)`; float32 cores; norms and rotary embedding in float32 rounded once; float32
throughout) stays within it on the 144 scored and 3077 fresh draws: the eager attention uses at most 0.41 of the
admitted elements, the others none, with bias z at most 0.78 of the threshold.

The weight gradients, which sum over every token, use `sqnr` against the reference rounded to bfloat16 instead, set per
output: `min_db` 32.5 (`grad_q_proj_weight`), 32 (`grad_k_proj_weight`), 35.5 (`grad_v_proj_weight`,
`grad_o_proj_weight`) and 29 (`grad_q_norm_weight`, `grad_k_norm_weight`), each at least 3 dB below the least accurate
of the baseline and the implementations above over the scored and fresh draws (lowest 35.7, 35.3, 39.0, 39.2, 32.3 and
32.2 dB in that order); the baseline's lowest on the scored draws are 37.8, 37.6, 42.0, 42.4, 34.5 and 32.8 dB.
