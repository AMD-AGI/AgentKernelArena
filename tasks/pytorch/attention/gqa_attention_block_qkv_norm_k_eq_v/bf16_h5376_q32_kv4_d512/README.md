# Full-attention block of Gemma 4 31B, forward (bf16, hidden 5376, 32 query heads, 4 key/value heads of 512, values from the keys)

## Census origin

- Subset `model`; model `gemma_4_31b` (`google/gemma-4-31B-it` at revision `842da3794eaa0b77d5f08bae87a17459d91ff475`,
  the `text_config` of its `config.json`); phase train; direction forward.
- Block: `Gemma4TextAttention` (`src/transformers/models/gemma4/modeling_gemma4.py` lines 1150-1260 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 10 `full_attention` layers
  (`model.layers.{5, 11, ..., 59}`), where `attention_k_eq_v` leaves out `v_proj`: the values are the key projection's
  output through `v_norm`. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these 10 blocks 9.2%
  of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 5376, 32 query and 4 key/value heads of 512, `rms_norm_eps` 1e-6, "proportional" RoPE
  with `rope_theta` 1e6 and `partial_rotary_factor` 0.25, no projection biases, attention scale 1, no window.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q     = hidden_states @ q_proj_weight^T                  [seq_len, 32 heads, 512]
k_raw = hidden_states @ k_proj_weight^T                  [seq_len, 4 heads, 512]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight          per head, over its 512 channels
k = k_raw * (mean(k_raw^2) + 1e-6)^-0.5 * k_norm_weight  per head
v = k_raw * (mean(k_raw^2) + 1e-6)^-0.5                  per head, no weight: the values are the normalized raw keys
q = q * cos + rotate_half(q) * sin                       rotate_half(x) = [-x[256:], x[:256]]; k likewise
a[h] = softmax(q[h] k[h // 8]^T, causal) v[h // 8]      scale 1: no 1/sqrt(512)
out = a @ o_proj_weight^T                                [seq_len, 5376]
```

Inputs: `hidden_states` `[batch, seq_len, 5376]`; `cos`, `sin` `[seq_len, 512]` (the model's full-attention rotary
tables, shared by the batch, equal halves; only channels 0-63 and 256-319 rotate); `q_proj_weight` `[16384, 5376]`,
`k_proj_weight` `[2048, 5376]`, `o_proj_weight` `[5376, 16384]`, `q_norm_weight`, `k_norm_weight` `[512]`. Output:
`out` `[batch, seq_len, 5376]`. Every tensor is bfloat16; nothing is mutated. The epsilon and the scale are constants
of the block, not inputs. The norms bound every logit by 512 R
max|`q_norm_weight`| max|`k_norm_weight`|, R = 1 + 361/65536 the largest cos^2 + sin^2 of the bfloat16 tables (the
longer cases' tables reach it). The task's domain is norm weights that keep this bound at most 72 (on the scored draws
it is at most 69.1), as trained norm weights keep attention moderate: there no logit, and no row's sum of
`exp(logit)` over up to 8192 keys, leaves float32's range. How a kernel computes the function is free.

## Reference

`reference.py` computes each sequence in float64: the q and k projections, the RMS norm of every query and key head
times its weight, the values as the RMS-normalized raw key heads, the rotary embedding, the attention one block of 1024
queries at a time (softmax written out as `exp(x - max) / sum`) and the output projection; nothing is rounded. Check:
on both scored draws of 1 x 128, 2 x 130, 7 x 143, 2 x 517, 3 x 1046 and 1 x 2048, Transformers' `Gemma4TextAttention`
(layer 5, eager attention with the causal mask, float32 casts promoted to float64) matched it to at most 2.3e-15 of the
largest output, and `Gemma4TextRotaryEmbedding` reproduced `cos` and `sin` bitwise.

## Baseline

`baseline/kernel.py` ports `Gemma4TextAttention.forward` (lines 1199-1260 with its decorator) on its training path with
the default "sdpa" attention and the helpers it calls (`Gemma4RMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`,
`repeat_kv`, `sdpa_attention_forward`): bfloat16 projections; each head normalized in float32, times its float32
weight (queries and keys) and rounded once to bfloat16; the rotary embedding in bfloat16; the key and value heads
repeated 8 times (a head dim of 512 keeps grouped-query attention out of SDPA) and `scaled_dot_product_attention` with
`is_causal` (PyTorch's flash-attention kernel on the MI355X; `create_causal_mask` gives no mask without padding); the
bfloat16 output projection. No production kernel computes this block with its projections, three norms and rotary
embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.** It is bitwise
reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.288 | 0.857 | 1.91 | 4.40 | 5.88 | 6.72 | 11.0 | 31.2 | 42.5 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens, 73 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 4096 and 4 x 8192. Correctness-only cases: both axes at their maximum (8 x 8192); token counts at every
residue modulo 32, sequence lengths at every residue modulo 16, and token counts at every residue modulo 4 within each
power-of-two band from 128 up ([128, 256) to [32768, 65536]); long sequences whose last 64-, 128- and 256-row tiles
hold 1 row (1 x 7937, 8 x 7169), a few rows (1 x 7943, 6 x 7429) or one row short of a tile (1 x 8191, 7 x 8191);
lengths 1 to 3 past a multiple of 2048 (1 x 2049, 2 x 2050, 3 x 2051, 1 x 6147, 2 x 6145) or of 4096
(1 x 4097, 3 x 4097, 1 x 4098, 2 x 4098, 1 x 4099), and of 512 or 1024 only (8 x 514, 2 x 1026, 8 x 7169, 3 x 7171);
lengths one short of 144, 160, 192 and 256; lengths that are odd multiples of 64 (1 x 192, 3 x 320, 2 x 1088,
7 x 8000, 1 x 8128), 128 (5 x 384, 1 x 4224), 256 (3 x 7936), 512 (3 x 2560, 1 x 4608), 1024 (1 x 7168) and 2048
(3 x 6144); odd batches of short, mid-length and long sequences; token counts above 4096 that are odd multiples of 16
to 2048; full logits `[batch, 32, seq_len, seq_len]` below 2^31 elements (1 x 8191), at 2^31 (1 x 8192) and past it
(2 x 8192 and larger). The largest timed case has 32768 tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`. Weight scales follow per-tensor statistics of the trained checkpoint's attention parameters
(`google/gemma-4-31B-it` at the pinned revision, Apache-2.0; read from its safetensors files, not part of the task).

- `cos`, `sin`: `Gemma4TextRotaryEmbedding`'s full-attention tables (inverse frequencies `1e6^(-2i/512)` for the
  first 64 of the 256 frequencies, 0 for the others; float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` (z standard normal) with 4
  outlier channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along a
  random direction `u` (the residual stream's mean), all times 43.7, the median RMS of the trained `input_layernorm`
  weights of the full-attention layers. Every projected head's sum of squares passes float16's range (at least
  815093 on the scored draws).
- Weights: normal with standard deviations 0.0154 (`q_proj`), 0.0163 (`k_proj`) and 0.0115 (`o_proj`), the checkpoint's
  medians; `q_norm_weight` and `k_norm_weight` are `m exp(0.1 z)`, z limited to [-4, 4], with the checkpoint's `m` (1.0
  and 0.0625; trained, every channel of a layer's norm weight is equal).
- Long-range heads: in one key/value head, the keys' rotary pairs (i, i + 256), i = 28, 33, ..., 63 (periods of 28
  to 188 positions), read `u` (a component of norm 1 added to their random entries), and those of 2 of its query heads
  (norm 2) at phases that put every pair's logit term at its largest at distance 3000 for one head, 6000 for the other.
- Self heads: 2 query heads of another key/value head mix that head's key rows into their own (a share uniform on
  [0.3, 0.4]), so that a query puts a large share of its mass on its own key.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): the largest logit of a
  draw lies between 13.5 and 17.9; the self heads put 0.599 to 0.999 of a query's mass on its own key (mean over a
  draw's queries past position 0; other heads at most 0.110); where sequences pass 3016 (6016) tokens, the long-range
  head of distance 3000 (6000) puts 0.185 to 0.343 (0.145 to 0.244) of the mass of the queries from position 3016
  (6016) on the 33 keys 2984 to 3016 (5984 to 6016) back (other heads at most 0.018 (0.008)).

## Comparison

`out` uses `tolerance` with `atol` 0.06, `rtol` 0 and no violations (each element within `0.06 + 2^-8 |y|` of the
reference) instead of the default `baseline_relative` with `k = 2`: implementations that round at other points than
the module make errors of the baseline's size at other elements, and with their errors doubled they needed `k` above 8
even at a violation fraction of 1e-6 on the scored draws (up to 9.422 with float32 logits, 19.9 for Transformers' eager
attention, whose logits are bfloat16). The rule: the baseline and every implementation tried that keeps the logits in
float32 (probabilities rounded to bfloat16 before or after their normalization, or kept in float32; a float32 attention
output into the output projection; norms and rotary embedding rounded where the module rounds them or once; one fused
q/k projection; float32 throughout) stays within the bound with its errors doubled on all but one of the 146 scored
and 2496 fresh draws: their largest `2 |err| - 2^-8 |y|` is 0.0576 on the others and 0.0616 on one fresh draw of
2 x 2050, for the one that keeps the probabilities in float32 (its `|err| - 2^-8 |y|` there is 0.03026). Transformers'
eager attention, which rounds the logits to bfloat16, is not in that set: it passes every draw (its largest
`|err| - 2^-8 |y|` is 0.0338) but not with its errors doubled (0.0702 on one fresh draw of 3 x 7171).
