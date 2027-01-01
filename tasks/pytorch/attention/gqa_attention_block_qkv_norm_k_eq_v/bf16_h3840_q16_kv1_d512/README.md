# Full-attention block of Gemma 4 12B, forward (bf16, hidden 3840, 16 query heads, 1 key/value head of 512, values from the keys)

## Census origin

- Subset `model`; model `gemma_4_12b` (`google/gemma-4-12B` at revision `1a2c7729392586f5ecddae8807ee2ef741eabb9a`,
  the `text_config` of its `config.json`); phase train; direction forward.
- Block: `Gemma4UnifiedTextAttention` in its 8 `full_attention` layers (`model.layers.{5, 11, ..., 47}`), which have
  `attention_k_eq_v`, `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` lines 330-440 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X,
  batch 1, 4093 tokens) gives these 8 blocks 7.1% of the model's training floor, 69% of it in the backward.
- Configuration: hidden size 3840, 16 query heads and `num_global_key_value_heads` 1 of `global_head_dim` 512, no
  value projection (the values are the key projection's output, normalized without a weight), `rms_norm_eps` 1e-6,
  "proportional" RoPE with `rope_theta` 1e6 and `partial_rotary_factor` 0.25, no projection biases, attention scale 1,
  no window.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q     = hidden_states @ q_proj_weight^T                  [seq_len, 16 heads, 512]
k_raw = hidden_states @ k_proj_weight^T                  [seq_len, 1 head, 512]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight          per head, over its 512 channels
k = k_raw * (mean(k_raw^2) + 1e-6)^-0.5 * k_norm_weight
v = k_raw * (mean(k_raw^2) + 1e-6)^-0.5                  no weight: the values are the normalized raw keys
q = q * cos + rotate_half(q) * sin                       rotate_half(x) = [-x[256:], x[:256]]; k likewise
a[h] = softmax(q[h] k^T, causal) v                       every query head reads the one key/value head; scale 1
out = a @ o_proj_weight^T                                [seq_len, 3840]
```

Inputs: `hidden_states` `[batch, seq_len, 3840]`; `cos`, `sin` `[seq_len, 512]` (the model's full-attention tables,
shared by the batch, the two halves of each row equal; only channels 0-63 and 256-319 rotate, the others have cos 1 and
sin 0); `q_proj_weight` `[8192, 3840]`, `k_proj_weight` `[512, 3840]`, `o_proj_weight` `[3840, 8192]`, `q_norm_weight`
and `k_norm_weight` `[512]`. Output: `out` `[batch, seq_len, 3840]`. Every tensor is bfloat16; nothing is mutated. The
epsilon and the scale are constants of the task. The norms bound every logit by 512 R max|`q_norm_weight`|
max|`k_norm_weight`|, R = 1 + 361/65536 the largest cos^2 + sin^2 of the bfloat16 tables (the longer cases' tables
reach it). The task's domain is norm weights that keep this bound at most 72: there no logit, and no row's sum of
`exp(logit)` over up to 8192 keys, leaves float32's range. How a kernel computes the function is free (fused
projections, the norms and rotary embedding in a projection's epilogue, the value normalization shared with the key's,
flash attention with any tiling).

## Reference

`reference.py` computes each sequence in float64: the q and k projections, the RMS norm of every query and key head
times its weight, the values as the normalized raw key head, the rotary embedding, the attention one block of 1024
queries at a time (softmax written out as `exp(x - max) / sum`) and the output projection; nothing is rounded. Check: on
CPU draws of this task's generator (seeds 11 and 12 of 1 x 130, 3 x 129, 2 x 300, 1 x 1025, 2 x 2049 and 2 x 133),
Transformers' `Gemma4UnifiedTextAttention` (layer 5, eager attention with the causal mask, float32 casts promoted to
float64) matched it to at most 3.8e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Gemma4UnifiedTextAttention.forward` (lines 380-440, without its decorator) on its training
path with the model's default "sdpa" attention and the helpers it calls (`Gemma4UnifiedRMSNorm.forward`, `rotate_half`,
`apply_rotary_pos_emb`, `sdpa_attention_forward`): bfloat16 projections; each query and key head normalized in float32,
times its float32 weight and rounded once to bfloat16, the values likewise without a weight; the rotary embedding in
bfloat16; `scaled_dot_product_attention` with `is_causal`, the key/value head repeated for the 16 query heads (the head
dim of 512 keeps GQA out of SDPA; the mask `create_causal_mask` builds without padding is None); the bfloat16 output
projection. No production kernel computes this block with its projections, three norms and rotary embedding, so the
port is the baseline: **the score is the speedup over this PyTorch port.** It is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.201 | 0.433 | 0.918 | 2.09 | 2.39 | 2.84 | 5.30 | 13.5 | 19.2 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 75 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 4096 and 4 x 8192. Correctness-only cases: both axes at their maximum (8 x 8192); sequence lengths and
token counts at every residue modulo 32, and token counts at every residue modulo 4 within each power-of-two band from
128 up ([128, 256) to [32768, 65536]); long sequences whose last 64-, 128- and 256-row tiles hold 1 row (1 x 4097,
1 x 7425, 8 x 7169), a few rows (1 x 7687, 6 x 7429) or one row short of a tile (1 x 7935, 7 x 7167); sequences whose
last 512- to 4096-row chunks hold 1 to 3 rows (2 x 1026, 1 x 4097, 1 x 4098, 1 x 4099, 8 x 7169, 3 x 7171); lengths one
short of 144, 160, 192 and 256; odd batches of short, mid-length and long sequences; token counts above 4096 that are
odd multiples of 16, 32, 64, 128, 256 and 512; sequence lengths that are odd multiples of 64, short and at the
largest, alone and in batches (1 x 192, 3 x 320, 2 x 1088, 1 x 8128, 8 x 8128), and of 128, 256, 512, 1024 and 2048
(up to 4480, 7936, 7680, 3072 and 6144). The largest timed case has 32768 tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`. Weight scales follow per-tensor statistics of the trained checkpoint's full-attention layers
(`google/gemma-4-12B` at the pinned revision, Apache-2.0; read once from its safetensors files).

- `cos`, `sin`: `Gemma4UnifiedTextRotaryEmbedding`'s full-attention tables (64 frequencies `1e6^(-2i / 512)`, the other
  192 zero; float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` (z standard normal) with 4
  outlier channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along a
  random direction `u` (the residual stream's mean direction), all times 41 (the median RMS of the trained
  `input_layernorm` weights). Every projected head's sum of squares passes float16's range (at least 5.7e5 on the
  scored draws).
- Weights: normal with standard deviations 0.0163 (`q_proj`, `k_proj`) and 0.0110 (`o_proj`); `q_norm_weight` and
  `k_norm_weight` are `m exp(0.1 z)` with the checkpoint's `m` (1.0 and 0.0625; trained, every channel of a layer has
  the same value) and z limited to [-4, 4], which keeps the logit bound at most 72.
- Self heads: 2 random query heads mix the key rows into their own (a share uniform on [0.25, 0.32]) and put 33.3% to
  98.7% of a query's mass on its own key on average (the other heads at most 5.9%). The other heads spread their mass
  over the causal prefix about as uniform attention does: on the draws with sequences of 2048 tokens or more, 85.7% or
  more of it lies more than 64 keys from the query (uniform attention: 85.9% at 2048 tokens, 95.4% at 8192).
- Logits: the bound is 53.4 to 69.4 on the scored draws; the largest logit (float64 from the inputs, every row of every
  scored draw) is 12.28 to 15.83 per draw.

## Comparison

`out` uses `tolerance` with `atol` 0.05 and `rtol` 0 and no violations (each element within `0.05 + 2^-8 |y|` of the
reference), instead of the default `baseline_relative`. An element-wise bound relative to the baseline's error does not
fit: implementations that round at other points than the baseline make independent errors of similar size (Transformers'
eager attention, which rounds the logits to bfloat16, needs `k` = 20.3 on the scored draws), and every query reads the
same keys and values, so their errors share a mean that takes correct implementations' bias z-score to 1.79 times the
bias test's threshold. The rule: the baseline and every implementation tried (the eager module, flash-style kernels
with float32 logits and bfloat16 or float32 probabilities, fused projections, norms and rotary embedding in float32
rounded once, a float32 attention output into a float32 output projection, float32 throughout) stays within the bound
on every draw with its errors doubled: over the 150 scored draws and 1540 fresh ones their largest
`2 |err| - 2^-8 |y|` is 0.04099 (0.819 of `atol`), the eager module's; the baseline's is 0.0374.
