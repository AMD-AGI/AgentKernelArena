# Sliding-window attention block of Gemma 4 12B, forward (bf16, hidden 3840, 16 query heads, 8 key/value heads of 256, window 1024)

## Census origin

- Subset `model`; model `gemma_4_12b` (`google/gemma-4-12B` at revision `1a2c7729392586f5ecddae8807ee2ef741eabb9a`,
  the `text_config` of its `config.json`); phase train; direction forward.
- Block: `Gemma4UnifiedTextAttention` in its 40 `sliding_attention` layers (`model.layers.{0-4, 6-10, ..., 42-46}`),
  `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` lines 330-440 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these 40 blocks 25.2% of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 3840, 16 query and 8 key/value heads of 256, `sliding_window` 1024, `rms_norm_eps` 1e-6,
  default RoPE with `rope_theta` 1e4 over all 256 channels, no projection biases, attention scale 1.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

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

Inputs: `hidden_states` `[batch, seq_len, 3840]`; `cos`, `sin` `[seq_len, 256]` (the model's sliding-attention rotary
tables, shared by the batch, the two halves of each row equal); `q_proj_weight` `[4096, 3840]`, `k_proj_weight` and
`v_proj_weight` `[2048, 3840]`, `o_proj_weight` `[3840, 4096]`, `q_norm_weight` and `k_norm_weight` `[256]`. Output:
`out` `[batch, seq_len, 3840]`. Every tensor is bfloat16; nothing is mutated. The epsilon and the scale are constants
of the task.

## Reference

`reference.py` computes each sequence in float64 as above, one block of 1024 queries at a time against the keys its
window reaches, the softmax written out as `exp(x - max) / sum`; nothing is rounded. Check: on CPU draws of this task's
generator (seeds 0 and 1 of 1 x 130, 3 x 129 and 2 x 1030 with the `_edgekeysall` structure), Transformers'
`Gemma4UnifiedTextAttention` (layer 0, eager attention, its float32 casts promoted to float64) matched it to at most
3.2e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Gemma4UnifiedTextAttention.forward` (lines 380-440, without its decorator) on its training
path with the model's default "sdpa" attention and the helpers it calls, and builds the mask as
`create_sliding_window_causal_mask` builds it for "sdpa" without padding: none below 1024 tokens (causal SDPA), a
boolean sliding-window mask from 1024 tokens on. It rounds where the module rounds: bfloat16 projections, each head
normalized in float32, times its weight and rounded to bfloat16, the rotary embedding in bfloat16,
`scaled_dot_product_attention`, the bfloat16 output projection. No production kernel computes this block with its projections, three norms, rotary embedding and window,
so the port is the baseline: **the score is the speedup over this PyTorch port.** From 1024 tokens on its attention
scores every query against every key of its sequence and masks all but the window, so its time grows with
`seq_len^2`, the block's necessary work with `seq_len`.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.191 | 0.389 | 0.841 | 2.05 | 2.15 | 2.70 | 4.35 | 14.7 | 16.6 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 52 cases. Nine performance cases run from 128 to 32768 tokens: 1 x 128, 8 x 128,
1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024) and 32768 tokens two
ways (8 x 4096, 4 x 8192). Correctness-only cases: both axes at their maximum (8 x 8192); lengths below the window, at
1023, 1024 and just past it (1025 to 1033, 2049, 2050); token counts at every residue modulo 32 and at every residue
modulo 4 in each power-of-two range from 128 up (`[128, 256)` to `[32768, 65536]`), lengths at every residue modulo
16; odd batches; odd multiples of every power of two from 16 to 65536 tokens, those of 16 to 512 above 4096; full
logits past 2^31 elements (3 x 6691); long sequences ending 1, 3 or 6 rows past a 64-, 128- and 256-row tile or one
short of a multiple of 256, alone (1 x 7937, 1 x 7939, 1 x 4102, 1 x 8191) and in batches (7 x 6145, 6 x 7939,
7 x 8191); and three `_edgekeysall` cases (3 x 1028, 3 x 2050, 3 x 8190; Inputs) that probe the window's edge at the
start and end of every query tile and the end of every key tile. The largest timed
case has 32768 tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`. Weight scales follow per-tensor statistics of the trained checkpoint's attention parameters
(`google/gemma-4-12B` at the pinned revision, Apache-2.0; read once from its safetensors files).

- `cos`, `sin`: `Gemma4UnifiedTextRotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to
  bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` with 4 outlier channels at
  8 times the median scale, normalized to unit mean square, plus a component of norm 3 along a random direction `u`
  (the residual stream's mean), all times 41, the median RMS of the trained `input_layernorm` weights. Every projected
  head's sum of squares passes float16's range (at least 71002 on the scored draws).
- Weights: normal with standard deviations 0.0163 (`q_proj`), 0.0161 (`k_proj`), 0.0165 (`v_proj`) and 0.0154
  (`o_proj`); `q_norm_weight` and `k_norm_weight` are `m exp(0.1 z)` with the checkpoint's `m` (1.0 and 0.125).
- Edge heads: in 2 random key/value heads (4 query heads), rotary pairs 40 and 54 (periods 112 and 306 positions) of
  the queries and keys read `u` with phases that put their logit term's largest value at distance 1023.5, between the
  window's farthest key and the first key past it; pair 112 (which turns 0.32 rad over the window) reads `u` a quarter
  turn apart, a term `A sin(d theta)`. Over the queries that have a key at distance 1023, each edge head puts 2.29% to
  22.6% of its mass on that key on average (uniform attention: 0.098%; the other heads' average at most 0.36%).
- Self heads: the 2 query heads of one other key/value head mix that head's key rows into their own (a share uniform
  on [0.3, 0.4]), so they put 63.3% to 99.6% of a query's mass on its own key on average (other heads: 0.12% to 3.7%).
- `_edgekeysall` cases (keyed on that suffix; cases added later do not carry it): the tokens at positions 1023 and 0
  modulo 1024 of sequences 0, 3, 6, ..., at 1022 and 1023 of sequences 1, 4, 7, ... and at 0 and 1 of sequences 2, 5,
  8, ... carry 2.5 times the ordinary component along `u`.
- Logits: the norms bound every logit by `256 x 1.0055084 x max(q_norm_weight) x max(k_norm_weight)` (1.0055084 =
  1 + 361/65536, the largest `cos^2 + sin^2` of the bfloat16 tables), 51.4 to 66.0 on the scored draws, below 88.7.
  The largest logit (float64 from the inputs, every row of every scored draw) is 16.0 to 28.7 per draw.

## Comparison

`out` uses `tolerance` with `atol` 0.2 and `rtol` 0 and no violations (each element within `0.2 + 2^-8 |y|` of the
reference), instead of the default `baseline_relative`, to opt out of its bias test. Many queries read the same
strongly attended keys (a self head's own key, the edge heads' keys at the window's edge), so an implementation that
rounds the normalized and rotated queries and keys at other points than the module shares their rounding errors across
rows: on the scored draws and 288 fresh ones, the bias test rejected one that normalizes and rotates in float32 and
rounds once on 2 draws. The rule: the baseline and every implementation tried that keeps the logits in float32 (with
bfloat16 or float32 probabilities, fused projections, norms and rotary embedding in float32 rounded once, float32
throughout) stays within the bound on every draw with its errors doubled; their largest `|err| - 2^-8 |y|` is 0.0887
(0.443 of `atol`). Transformers' eager attention, which rounds the logits to bfloat16, is not in that set: it passes
every draw (its largest 0.107, 0.535 of `atol`), but not with its errors doubled.
