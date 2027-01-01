# Attention block of Qwen3-32B, forward (bf16, hidden 5120, 64 query heads, 8 key/value heads of 128)

## Census origin

- Subset `model`; model `qwen3_32b` (`Qwen/Qwen3-32B` at revision `9216db5781bf21249d130ec9da846c4624c16137`); phase
  train; direction forward.
- Block: `Qwen3Attention` (`model.layers.*.self_attn`, all 64 layers full attention),
  `src/transformers/models/qwen3/modeling_qwen3.py` lines 202-273 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives this
  block 26.0% of the model's training floor, 68% of it in the backward.
- Configuration: `hidden_size` 5120, 64 query and 8 key/value heads of 128, `rms_norm_eps` 1e-6, `rope_theta` 1e6
  without `rope_scaling`, no attention biases, no sliding window.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 64 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 8 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 8 heads, 128]
q = q * rsqrt(mean(q^2) + epsilon) * q_norm_weight   per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 8]^T / sqrt(128), causal) v[h // 8]
out = a @ o_proj_weight^T                            [seq_len, 5120]
```

Inputs: `hidden_states` `[batch, seq_len, 5120]`; `cos`, `sin` `[seq_len, 128]` (the model's rotary tables at positions
0 .. seq_len - 1, shared by the batch; the two halves of each row are equal); `q_proj_weight` `[8192, 5120]`,
`k_proj_weight` and `v_proj_weight` `[1024, 5120]`, `o_proj_weight` `[5120, 8192]`, `q_norm_weight` and `k_norm_weight`
`[128]`; the scalar `epsilon` (`rms_norm_eps`, 1e-6 except in the `_eps` cases; the cases cover 1e-6 to 2.0). Output:
`out` `[batch, seq_len, 5120]`. Every tensor is bfloat16; nothing is mutated. How a kernel computes it is free.

## Reference

`reference.py` follows `Qwen3Attention.forward` (lines 233-273 of the file and commit above, with
`Qwen3RMSNorm.forward`, lines 59-64, and `apply_rotary_pos_emb`, lines 139-162) and computes each sequence in float64:
the projections, the RMS norm of every query and key head (epsilon, then the weight), the rotary embedding with the
given tables, the causal attention in blocks of 1024 queries (the softmax written out as `exp(x - max) / sum`), and the
output projection; nothing is rounded. Check: on both draws of 15 cases from 1 x 1 to 1 x 4093 (two `_eps` cases,
3 x 129 and 4 x 2048, included), Transformers' `Qwen3Attention` built from the model's configuration and run in float64
(its float32 casts promoted, eager attention with the causal mask) matched it to at most 5.4e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Qwen3Attention.forward` on its training path with the model's default "sdpa" attention and
the helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `Qwen3RMSNorm.forward` and `sdpa_attention_forward` of
`src/transformers/integrations/sdpa_attention.py`, lines 94-197). No production kernel computes this block with its
projections, norms and rotary embedding, so the port is the baseline: **the score is the speedup over this PyTorch
port.** It rounds where the module rounds: bfloat16 projections, each head normalized in float32 and rounded to bfloat16
before the bfloat16 weight multiplies it, bfloat16 rotary embedding, `scaled_dot_product_attention`, bfloat16 output
projection. It equals the bfloat16 module with attention implementation "sdpa" bitwise (both draws of 20 cases from
1 x 1 to 4 x 8192), and four runs of every scored draw are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 4 x 128 | 4 x 512 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.207 | 0.342 | 0.765 | 0.836 | 2.80 | 1.82 | 4.16 | 7.80 | 15.4 |

## Workloads

`batch` 1-4 sequences of `seq_len` 1-8192 tokens, at most 32768 tokens. 65 cases; the nine timed ones are the table
above, from 128 to 32768 tokens (4 x 8192, the largest checked size too). The correctness-only cases cover one token
(1 x 1, 4 x 1) and short runs of several sequences (4 x 2, 2 x 3, 4 x 8, 4 x 16, 3 x 33), sequence lengths and token
counts at every residue modulo 16 at 417 tokens or fewer (129 to 143 tokens, three sequences where the token residue
needs it), sequences one token past or short of a multiple of 128, 512, 1024, 4096 or 8192 (3 x 383, 2 x 513, 2 x 1025,
1 x 4097, 1 x 8191, 3 x 8191, 4 x 8191), one sequence whose `[64, seq_len, seq_len]` logits pass 2^31 elements
(1 x 5793), `epsilon` 0.25, 1.0 or 2.0 at every batch size and from 32 to 32768 tokens (4 x 8, 3 x 129, 2 x 513,
1 x 2079, 3 x 2079, 1 x 4097, 4 x 2048, 1 x 8095, 3 x 5461, 4 x 8095 and 4 x 8192), 3 x 100 without a sink
(`_nosink`), and sequences of 2055 to 8095 tokens 7, 15 or 31 past a multiple of 64 and 128, alone and in batches up
to 32380 tokens: 1 x 2079, 1 x 8095 and 4 x 8095 (31 past; 8095 is the longest length 1-31 past a multiple of 128) with
`epsilon` 1e-6 and 2.0, 3 x 2079 (31) with 2.0, 3 x 2055 and 2 x 4103 (7) and 1 x 7951 and 4 x 7951 (15) with 1e-6; all
but 8095 are as far past a multiple of 256. Further correctness-only cases have sequence lengths that are odd multiples
of 64 (1 x 192, 3 x 320, 2 x 1088, 1 x 8128 and 4 x 8128), 128 (3 x 384), 256 (1 x 3840), 512 (3 x 7680), 1024
(2 x 7168) and 2048 (1 x 6144).

## Inputs

All drawn by `inputs.py`. Weight scales and norm weights follow summary statistics of the trained checkpoint's attention
parameters (`Qwen/Qwen3-32B` at the pinned revision, Apache-2.0; 9 of its 64 layers, read once and not part of the
task).

- `cos`, `sin`: `Qwen3RotaryEmbedding`'s tables (theta 1e6, float32 rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` (z standard normal) with 4
  outlier channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along a
  random direction `u` shared by every token (the residual stream's mean direction). The first token of every sequence
  is an attention sink: its hidden state lies almost entirely on 3 random channels (in the `_nosink` case, keyed on the
  case id's suffix, it is an ordinary token).
- Weights: normal with standard deviations 0.020 (`q_proj`), 0.023 (`k_proj`), 0.026 (`v_proj`) and 0.023 (`o_proj`);
  `q_norm_weight` and `k_norm_weight` are `m exp(s z)` with medians 1.7 and 1.8 and log spreads 0.3 and 0.45, with 3 and
  5 channels uniform on [-0.05, 0.05].
- The sink, as in the checkpoint, where one low-frequency channel of `k_norm_weight` is 7.25 to 19.75 in 6 of the 9
  layers read: a channel `c` (48-63 or 112-127, which turn by at most 0.26 rad over 8192 positions) has
  `k_norm_weight[c]` 10 and `q_norm_weight[c]` 2; every key head's row `c` of `k_proj_weight` reads the sink's channels
  (its other entries 0.2 times the usual), so the sink's key lies almost entirely on `c`; every query head's row `c` of
  `q_proj_weight` reads `u` with a strength uniform on [0, 0.5], except 6 sink heads with 1.6 to 2.08 (its other entries
  0.3 times the usual). `v_proj_weight` has 0.01 times the usual weights on the sink's channels and no component along
  `u`, so the sink's value is small.
- On the scored draws with a sink (logits in float64 from the inputs, every query row): the largest logit reaches 145.8,
  on the sink in a sink head; in every draw of 128 tokens or more with `epsilon` 1e-6, 0.415% to 1.84% of the (head,
  query) rows pass 88.7 (where `exp` overflows float32), 0.00326% to 0.75% with the other epsilons (none in 3 x 129 with
  2.0), all in the sink heads, each with its next logit at least 39.0 lower; no other head's logit passes 59.6. On draws
  of 128 tokens or more the sink heads put 0.973 to 1.000 of their attention on the sink (mean over a head's queries),
  the other heads 0.005 to 0.907. In the `_nosink` case logits stay below 20.6 and key 0 takes 0.026 to 0.078 of a
  head's attention.

## Comparison

`out` uses `sqnr` instead of the default `baseline_relative` (`k = 2`, no violations), against the reference rounded to
bfloat16, with `min_db` 31.8. The baseline's error comes from the bfloat16 rounding of the projections and of the
normalized, rotated queries and keys, which the attention amplifies; a correct implementation that rounds at other
points errs as much at other elements. An element-wise bound relative to the baseline's error does not fit it: in short
sequences a token row's error comes from a few roundings, and correct implementations would need `k` of 15 or more (at a
fraction of at most 2e-5) to stay within such a bound with their errors doubled; those that round the normalized,
rotated queries and keys once also lean past the bias test's threshold on draws where the baseline does not. Over the
130 scored and 4596 fresh draws, the least accurate of the baseline and implementations with float32 logits and softmax
that round at other or fewer points (flash-style, probabilities rounded to bfloat16 before or after normalization; the
attention output kept in float32 for the output projection; the query and key projections, norms and rotary embedding in
float32, rounded once; float32 throughout) reads 34.295 dB on one fresh 1 x 7951 draw (the baseline 34.320 dB), 2.49
dB above the floor, and 34.86 dB or more on every other draw. One that rounds the logits to bfloat16, as Transformers'
eager attention does, reads up to 5.3 dB below the baseline and fails the floor on some long draws (two scored draws:
4 x 8192 seed 226841633 at 31.433 dB, 4 x 7951 seed 89939524 at 31.788 dB).
