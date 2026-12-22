# Attention block of GLM-4.7, forward (bf16, hidden 5120, 96 query heads, 8 key/value heads of 128, rotary on 64)

## Census origin

- Subset `model`; model `glm_4_7` (`zai-org/GLM-4.7` at revision `602d01efcdd332c5238ca4bcede555defbe83eb7`); phase
  train; direction forward.
- Block: `Glm4MoeAttention` (`model.layers.*.self_attn`, `src/transformers/models/glm4_moe/modeling_glm4_moe.py` lines
  174-250 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), in all 92 decoder layers. The
  Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these blocks 28.8% of the model's training floor
  (27.8% in the 89 MoE layers, 0.9% in the 3 dense ones), 67% of it in the backward.
- Configuration: `hidden_size` 5120, `num_attention_heads` 96, `num_key_value_heads` 8, `head_dim` 128,
  `partial_rotary_factor` 0.5 (64 rotary channels, the scenario's `r64`), `rope_theta` 1e6 without `rope_scaling`,
  `attention_bias` true (q, k and v projections; none on the output projection), `use_qk_norm` true, `rms_norm_eps`
  1e-5, no sliding window.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T + q_proj_bias      [seq_len, 96 heads, 128]
k = hidden_states @ k_proj_weight^T + k_proj_bias      [seq_len, 8 heads, 128];  v likewise with v_proj_*
q = q_norm_weight * q * rsqrt(mean(q^2) + 1e-5)        per head, over its 128 channels;  k likewise with k_norm_weight
q[:64] = q[:64] * cos + rotate_half(q[:64]) * sin,  rotate_half(x) = [-x[32:], x[:32]];  q[64:] unchanged;  k likewise
a[p, h] = softmax_j(q[p, h] . k[j, h // 12] / sqrt(128), j <= p) . v[:, h // 12]
out = a @ o_proj_weight^T                              [seq_len, 5120]
```

Inputs: `hidden_states` `[batch, seq_len, 5120]`; `cos`, `sin` `[seq_len, 64]` (the model's rotary tables, equal
halves, shared by the batch); the projections in `nn.Linear` layout, `q_proj_weight` `[12288, 5120]`, `k_proj_weight`
and `v_proj_weight` `[1024, 5120]`, `o_proj_weight` `[5120, 12288]`, with `q_proj_bias` `[12288]`, `k_proj_bias` and
`v_proj_bias` `[1024]`; `q_norm_weight`, `k_norm_weight` `[128]`. Output: `out` `[batch, seq_len, 5120]`. All
bfloat16, nothing mutated; the epsilon is a constant. How a kernel computes the function is free.

## Reference

`reference.py` follows `Glm4MoeAttention.forward` (lines 204-250 of the file and commit above) and computes each
sequence in float64: the three projections with their biases, the RMS norm of every query and key head (epsilon 1e-5,
then the weight), the rotary embedding of the first 64 channels with the given tables, the causal attention of each
block of 1024 queries (softmax written out as `exp(x - max) / sum`), and the output projection; nothing is rounded.
Check: on this generator's draws (seeds 11 and 12 of 4 x 1, 1 x 7, 1 x 128, 3 x 121 and 1 x 378),
Transformers' `Glm4MoeAttention` from the model's configuration, run in float64 on the CPU (float32 casts promoted)
with eager and "sdpa" attention, matched it to at most 8.4e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Glm4MoeAttention.forward` on its training path with the model's default "sdpa" attention
implementation and the helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `Glm4MoeRMSNorm.forward`,
`sdpa_attention_forward`). No production kernel computes this block with its biased projections, query/key norms and
partial rotary embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.** It rounds
where the module rounds: bfloat16 projections with the bias added in the product, each head normalized in float32 and
rounded to bfloat16 before the bfloat16 weight multiplies it, a bfloat16 rotary embedding,
`scaled_dot_product_attention` (causal, grouped-query, scale 1/sqrt(128); PyTorch's flash-attention kernel on the
MI355X) and a bfloat16 output projection. Four runs of every case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.262 | 0.443 | 1.15 | 2.56 | 6.06 | 4.08 | 11.6 | 22.4 |

## Workloads

`batch` 1-4 sequences of `seq_len` 1-8192 tokens (at most 32768 tokens), 48 cases. Eight performance cases run from
128 to 32768 tokens: 1 x 128, 4 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens two ways (1 x 8192,
4 x 2048), 2 x 8192 and 4 x 8192 (both axes at their maximum, the largest timed and checked case). Correctness-only
cases cover one query per sequence and short query runs (1 x 1, 4 x 1, 1 x 7, 4 x 4); token counts at every residue
modulo 32 and lengths at every residue modulo 16; token counts at every residue modulo 4 in each power-of-two range
from 128 up; an odd multiple of every power of two from 16 to 32768 tokens; odd batches of short, mid-length and long
sequences; long sequences whose last 64-, 128- and 256-row tiles hold 1 to 3 rows or one row short of a full tile,
alone and in batches, and shorter ones with 3 to 31 rows; lengths 1, 2 and 3 past a multiple of 512, 1024, 2048 and
4096; and logits of more than 2^31 elements per sequence (lengths from 4730).

## Inputs

All drawn by `inputs.py`. Weight, bias and norm-weight scales follow per-tensor summary statistics of the trained
checkpoint (`zai-org/GLM-4.7` at the pinned revision, MIT; read once and not part of the task).

- `cos`, `sin`: `Glm4MoeRotaryEmbedding`'s tables (inverse frequencies in float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output times 0.06 (the trained input-norm weights' scale). Normal, channels
  scaled by `exp(0.25 z)`, 4 outlier channels spiking to 8 times the median scale on 1 in 32 tokens, a context part
  drifting along the sequence and a component of norm 3 along a mean direction `u`. Special tokens of half an ordinary token's norm lie on two groups of 32 "massive"
  channels: the sink at position 0 of every sequence and, in sequences of 82 tokens or more, a top and a second marker
  (0.94 along the top marker's direction) at two random positions, in the first sequence in `[max(ceil(L / 2), B),
  L - 1)` (L the length, B the largest power of two from 64 with `B + 3 <= L`), in the others in
  `[max(64, min(256, L / 4)), max(L / 2, 80))`. Spike tokens carry norm 8 along `f_sink` (1 in 16 tokens) or
  `f_marker` (1 in 16 tokens after both markers).
- Weights: normal with standard deviations 0.016 (`q_proj`), 0.022 (`k_proj`), 0.033 (`v_proj`) and 0.023 (`o_proj`);
  `v_proj_weight` has no component along `u` or the spike directions and 0.2 times the usual on the massive channels,
  so the special tokens' values are about a tenth of a typical one. Biases: normal times `exp(0.3 z)` per element and
  `exp(0.35 z)` per head, with root mean squares 0.035 (`q`), 0.022 (`k`) and 0.007 (`v`), about half, a fifth and a
  twentieth of an ordinary token's projection. `q_norm_weight`, `k_norm_weight`: `1.3 exp(s z)` with `s` 0.3 and 0.35,
  3 and 4 channels near zero.
- Head structure: each key/value head and its query heads read the same drifting context group (queries with a strength
  uniform on [0, 0.12]). One channel each of two of the rotary pairs 29-31 (they turn by at most 0.03 rad over 8192
  positions) carries the sink and the markers in every key head (`k_norm_weight` 3.0 and 4.1875 there, `q_norm_weight`
  4.0). In 4 sink heads the query reads `f_sink` there, in 4 marker heads `f_marker`, so that the spike tokens' queries
  point at the sink's or the top marker's key; the other 88 heads read `u` on the sink channel with a strength uniform
  on [0, 0.2]. Rows whose largest logit passes 60 put at least 0.89 of their mass on that key.
- Logits (float64 from the inputs, every query row of every scored draw): in draws of 128 tokens or more the largest is
  117.0 to 141.0, never on the sink, the first sequence's largest on a key in its second half; 0.08% to 0.40% of the
  (head, query) rows have a maximum past 88.7 (where `exp` overflows float32); the row maxima span at least 211.0; and
  some rows have a second key above 88. In shorter draws the sink holds the largest logit. Heads without a logit past 60
  stay within 24.1. The norms bound every logit by `sqrt(128) x 1.0055084 x max(q_norm_weight) x max(k_norm_weight)`
  (1.0055084 = 1 + 361/65536, the tables' largest `cos^2 + sin^2`).

## Comparison

`out` uses `tolerance` with `atol` 0.02, `rtol` 0 and no violations (each element within `0.02 + 2^-8 |y|` of the
reference `y`) instead of the default `baseline_relative`, to drop that bound's bias test: an implementation that
normalizes and rotates the queries and keys in float32 and rounds once fails it on a scored draw (1 x 6146) even at
`k = 8` (the sink and the markers are keys that many queries read, so a rounding at other points than the module's can
be shared by many rows). The rule: the baseline's output with any one token row zeroed or scaled by 0.8 exceeds the
bound in that row on every scored draw (that row's largest `|err| - 2^-8 |y|` is at least 0.128 or 0.0257), and the
baseline and the implementations tried that keep the logits and the softmax in float32 (flash-style cores with bfloat16
probabilities, a float32 core, the norm and rotary embedding in float32 rounded once, a fused q/k/v projection, a
float32 output projection) stay within it with their errors doubled: `max(|err| - 2^-8 |y|)` is at most 0.0083 on the
scored draws and 0.0065 on 1210 fresh ones. Transformers' eager attention path, which rounds every logit to bfloat16
twice, stays within the bound (at most 0.0127) but not with its errors doubled; where the two rules part, the package
keeps the one-row rule.
