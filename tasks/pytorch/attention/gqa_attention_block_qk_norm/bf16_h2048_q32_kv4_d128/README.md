# Attention block of Qwen3-30B-A3B, forward (bf16, hidden 2048, 32 query heads, 4 key/value heads of 128)

## Census origin

- Subset `model`; models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`)
  and `qwen3_omni_30b_a3b` (`Qwen/Qwen3-Omni-30B-A3B-Instruct` at `26291f793822fb6be9555850f06dfe95f2d7e695`, the
  thinker's text model); phase train; direction forward.
- Block: `Qwen3MoeAttention` (`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines 121-191 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), in all 48 layers. Qwen3-Omni's
  `Qwen3OmniMoeThinkerTextAttention` (`src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py` lines
  1425-1499) is the same code with the same constants; its multimodal rotary embedding runs outside the block and gives
  the same tables for text. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives the block 29.2% of
  each model's training floor, 68% of it in the backward.
- Configuration: hidden size 2048, 32 query and 4 key/value heads of 128, `rms_norm_eps` 1e-6, `rope_theta` 1e6 without
  scaling, no projection biases, no sliding window.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 4 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 4 heads, 128]
q = q * rsqrt(mean(q^2) + epsilon) * q_norm_weight   per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 8]^T / sqrt(128), causal) v[h // 8]
out = a @ o_proj_weight^T                            [seq_len, 2048]
```

Inputs: `hidden_states` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 128]` (the model's rotary tables at positions
0 .. seq_len - 1, shared by the batch, the two halves of each row equal); `q_proj_weight` `[4096, 2048]`,
`k_proj_weight` and `v_proj_weight` `[512, 2048]`, `o_proj_weight` `[2048, 4096]`, `q_norm_weight` and `k_norm_weight`
`[128]`; `epsilon`, a float scalar in [1e-6, 2.0] (the configuration's 1e-6 unless a case sets another). Output: `out`
`[batch, seq_len, 2048]`. Every tensor is bfloat16; nothing is mutated.

## Reference

`reference.py` computes each sequence in float64: the projections, the RMS norm of every query and key head, the rotary
embedding, the attention one block of 1024 queries at a time (softmax written out as `exp(x - max) / sum`) and the
output projection; nothing is rounded. Check: on draws of this task's generator (seeds 11 and 12 of 1 x 128, 3 x 129
with `epsilon` 1.0, 2 x 1000 with 0.25, 1 x 4093 and 2 x 2048), Transformers' `Qwen3MoeAttention` and
`Qwen3OmniMoeThinkerTextAttention` run in float64 (eager attention, float32 casts promoted) matched it to at most
6.8e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Qwen3MoeAttention.forward` (lines 151-191 with its decorator) on its training path with the
model's default "sdpa" attention and the helpers it calls (`rotate_half`, `apply_rotary_pos_emb`,
`Qwen3MoeRMSNorm.forward`, `sdpa_attention_forward`): bfloat16 projections, each query and key head normalized in
float32 and rounded to bfloat16 before the bfloat16 weight multiplies it, the rotary embedding in bfloat16,
`scaled_dot_product_attention` (PyTorch's flash-attention kernel on the MI355X) and the bfloat16 output projection. No
production kernel computes this block with its projections, norms and rotary embedding, so the port is the baseline:
**the score is the speedup over this PyTorch port.** It is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.155 | 0.281 | 0.422 | 0.909 | 1.08 | 1.15 | 1.88 | 5.18 | 6.87 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 54 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), and 32768 tokens two ways (8 x 4096, 4 x 8192). Correctness-only cases: both axes at their maximum
(8 x 8192); single sequences and small batches of 129 to 143 tokens whose lengths and token counts take every residue
modulo 16; odd batches of short, mid-length and long sequences (3, 5 and 7 sequences); token counts that are odd
multiples of 32 to 2048 between 4096 and 8192; tails of 127 and 255 tokens; 2 x 5793, whose full [2, 32, 5793, 5793]
logits pass 2^31 elements; 7 x 8191 and 8 x 8191, the largest sizes with a partial last block of every power of two from
4 and from 16 tokens up to 256; sequences of 2049 to 8159 tokens ending in 1-31 rows past a 64-, 128- or 256-row tile:
1 x 2049, 1 x 2051 and 7 x 2055 (1, 3 and 7 rows), 1 x 7943 and 8 x 7943 (7 past 256) and 4 x 8071 (7 past 128), and the
longest length and largest token count with such a tail past 256 (1 x 7967, 8 x 7967), 128 (1 x 8095, 8 x 8095) and 64
(8 x 8159); and three `_marker` cases, 1 x 142, 7 x 7203 and 8 x 8192 (Inputs). Some correctness-only cases use
`epsilon` 0.25, 1.0 or 2.0 instead of 1e-6, at every batch size and in every power-of-two band of lengths. The largest
timed case has 32768 tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`. Weight scales follow summary statistics of the trained checkpoint's attention parameters
(`Qwen/Qwen3-30B-A3B` at the pinned revision, Apache-2.0; read once from the safetensors files, not part of the task).
Suffix-keyed structure is absent from cases added later.

- `cos`, `sin`: `Qwen3MoeRotaryEmbedding`'s tables (theta 1e6, float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` with 4 outlier channels at 8
  times the median scale, normalized to unit mean square, plus a component of norm 3 along a random direction `u` (the
  residual stream's mean). The first token of every sequence is an attention sink lying almost entirely on 3 random
  "massive" channels.
- Weights: normal with standard deviations 0.026 (`q_proj`), 0.025 (`k_proj`), 0.030 (`v_proj`) and 0.026 (`o_proj`);
  `q_norm_weight` and `k_norm_weight` are `m exp(s z)` (`z` standard normal clipped to [-3, 3]) with medians 1.7 and
  1.8, log spreads 0.3 and 0.35 and up to 4 and 6 channels near zero.
- Sink: channels 48-63 (the first half's 16 lowest-frequency ones) carry it, with weights `p` uniform on [0.5, 1.5]:
  every key head's rows there read the massive channels, `k_norm_weight` there being `3.5 sqrt(p)`, so the sink's key
  lies on them; every query head's rows there read `u` with strength `s p` (`s` uniform on [0, 0.35], on [1.5, 1.9] for
  3 strong heads), `q_norm_weight` there being `2.5 sqrt(p)`. `v_proj_weight`'s columns at the massive channels are 0.1
  times the usual (a small sink value).
- Self heads: 4 query heads of one key/value group mix that group's key rows into their own outside the sink channels
  (weight `m` uniform on [0.3, 0.5]) and do not read the sink, so a query puts a large share of its mass on its own
  key.
- `_marker` cases: in sequence `b` the token at `min(seq_len // 4 + 8 b, seq_len - 2)` becomes a marker, `a sqrt(2048)`
  times the sink's direction plus `sqrt(1 - a^2)` times its own state, and every 31st token after it a reader,
  `0.6 x + 0.8 sqrt(2048) u`, whose queries in the heads that read `u` lie almost wholly on the sink channels. `a` sets
  the median, over the strong heads' reader rows, of the sink's logit less the marker's to `min(9, max(3, m - 92))`, `m`
  the median of the sink's logits there.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): the largest logit of a
  draw lies between 75.9 and 125.0, in a strong head, and passes 88.7 (where `exp` overflows float32) in every draw but
  one (of 1 x 140); outside the `_marker` cases, the other heads' logits of keys other than the sink stay below 59.7. In
  each `_marker` draw, 222 to 134340 rows hold two logits past 88, the sink's and the marker's, 0.7 to 14.7 below it. On
  the draws of 1 x 4093, 4 x 2048, 1 x 8192 and 8 x 128 (a head's softmax weight, averaged over its queries and the
  sequences): strong heads put more than 0.99 on the sink, the others but the self heads 0 to 0.98, and self heads 0.16
  to 0.97 on the query's own key (other heads at most 0.05).

## Comparison

`out` uses `sqnr` with `min_db` 33.5, against the reference rounded to bfloat16, instead of the default
`baseline_relative`, to opt out of its bias test. Every query of a sequence reads the same sink key, so a rounding error
on it is shared by many rows, and the values share the residual stream's mean direction: errors that implementations
rounding the normalized and rotated queries and keys at different points make in common reach the output's mean. The
baseline's own error trips the bias threshold on scored draws (up to 11.52 times it, on a `_marker` draw), and a correct
implementation that normalizes and rotates in float32 and rounds once exceeded the fallback allowance at `k = 8` (1.93
times it) on a fresh 1 x 142 `_marker` draw. The floor is at least 3 dB below the least accurate of the baseline and
implementations that keep the logits and probabilities in float32 (probabilities rounded to bfloat16 for the product
with the values included) over the 108 scored draws and 1581 fresh ones (36.79 dB). Rounding the logits themselves to
bfloat16, as Transformers' eager attention does, costs about 4 dB and can fail this floor.
