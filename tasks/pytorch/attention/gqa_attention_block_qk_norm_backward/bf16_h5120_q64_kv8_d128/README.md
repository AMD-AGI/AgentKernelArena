# Backward of the attention block of Qwen3-32B (bf16, hidden 5120, 64 query heads, 8 key/value heads of 128)

## Census origin

- Subset `model`; model `qwen3_32b` (`Qwen/Qwen3-32B` at revision `9216db5781bf21249d130ec9da846c4624c16137`); phase
  train; direction backward.
- Block: `Qwen3Attention` (`self_attn` of all 64 layers), `src/transformers/models/qwen3/modeling_qwen3.py` lines
  202-273 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory
  (MI355X, batch 1, 4093 tokens) gives this block 26.0% of the model's training floor, 68% of it in the backward.
- Configuration: `hidden_size` 5120, 64 query and 8 key/value heads of 128, `rms_norm_eps` 1e-6, `rope_theta` 1e6
  without `rope_scaling`, no attention biases, no sliding window.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 64 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 8 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 8 heads, 128]
q = q * rsqrt(mean(q^2) + epsilon) * q_norm_weight   per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 8]^T / sqrt(128), causal) v[h // 8]
out = a @ o_proj_weight^T                            [seq_len, 5120]
```

Inputs: the forward's (`hidden_states`; `cos`, `sin` `[seq_len, 128]`, shared by the batch; `q_proj_weight`
`[8192, 5120]`, `k_proj_weight`, `v_proj_weight` `[1024, 5120]`, `o_proj_weight` `[5120, 8192]`, `q_norm_weight`,
`k_norm_weight` `[128]`; the scalar `epsilon`, 1e-6 except in the `_eps` cases; the cases cover 1e-6 to 2.0) and
`grad_out`. Outputs: the gradients of `sum(out * grad_out)` with respect to `hidden_states` and the six weights,
`grad_<name>` in each tensor's shape, summed over the batch. Every tensor is bfloat16; nothing is mutated, and nothing a
forward saved is given.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward of `Qwen3Attention.forward` (lines 233-273 of the
file and commit above, with `Qwen3RMSNorm.forward`, lines 59-64, and `apply_rotary_pos_emb`, lines 139-162), one
sequence at a time, the attention in blocks of 1024 queries; nothing is rounded. Check: on both draws of ten cases from
1 x 128 to 1 x 4093 (two `_eps` cases, 3 x 129 and 4 x 2048, included), Transformers' `Qwen3Attention` from the model's
configuration, run in float64 (float32 casts promoted, eager attention, causal mask), matched all seven gradients to at
most 1.2e-14 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `Qwen3Attention.forward` on its training path with the default "sdpa" attention and the
helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `Qwen3RMSNorm.forward`, and `sdpa_attention_forward` of
`src/transformers/integrations/sdpa_attention.py`, lines 94-197), and takes the backward with `torch.autograd.grad`. No
production kernel computes this whole block's backward, so the port is the baseline: **the score is the speedup over
this PyTorch port.** It recomputes only what the backward needs and writes the output projection's gradients out as
autograd computes them, without its forward output. It rounds where the module rounds; its outputs equal autograd
through the bfloat16 module with attention implementation "sdpa" bitwise (both draws of 15 cases from 1 x 128 to
4 x 8192), and four runs of every scored draw are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 4 x 128 | 4 x 512 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.743 | 1.12 | 2.69 | 3.94 | 12.7 | 7.57 | 17.0 | 32.8 | 65.2 |

## Workloads

`batch` 1-4 sequences of `seq_len` 128-8192 tokens (128 is the shortest training sample), at most 32768 tokens. 68
cases; the nine timed ones are the table above (4 x 8192 is the largest checked size too). Sequence lengths and token
counts take every residue modulo 16 at 417 tokens or fewer (128 to 143 tokens, three sequences where the token residue
needs it). The correctness-only cases add batches of two or three sequences, odd multiples of 32 to 2048 tokens in
[4096, 8192) and of 128 and 2048 in the upper half of the token range, 3 x 5465 (11 past a multiple of 2048), sequences
one token past or short of a multiple of 128, 256, 512, 1024 or 4096 (3 x 383, 2 x 513, 2 x 1025, 1 x 4097, 1 x 8191),
1 x 5793 (its `[64, seq_len, seq_len]` probabilities pass 2^31 elements), `epsilon` 0.25, 1.0 or 2.0 at every batch size
and from 128 to 32768 tokens (1 x 128, 3 x 129, 2 x 513, 1 x 2079, 3 x 2079, 1 x 4097, 4 x 2048, 1 x 8095, 3 x 5461,
4 x 8095 and 4 x 8192), and two cases whose last 4 tokens carry 64 times the gradient: of the batch in 3 x 8021
`_hardtail` (24063 tokens, 255 past a multiple of 256), of every sequence in 4 x 8191 `_seqtail` (sequences 255 past a
multiple of 256). Sequences of 2055 to 8095 tokens end 7, 15 or 31 past a multiple of 64 and 128, alone and in batches
up to 32380 tokens: 1 x 2079, 1 x 8095 and 4 x 8095 (31 past; 8095 is the longest length 1-31 past a multiple of 128)
with `epsilon` 1e-6 and 2.0, 3 x 2079 (31) with 2.0, 3 x 2055 and 2 x 4103 (7) and 1 x 7951 and 4 x 7951 (15) with
1e-6; all but 8095 are as far past a multiple of 256. Further correctness-only cases have sequence lengths that are odd
multiples of 64 (1 x 192, 3 x 320, 2 x 1088, 1 x 8128 and 4 x 8128), 128 (3 x 384), 256 (1 x 3840), 512 (3 x 7680), 1024
(2 x 7168) and 2048 (1 x 6144).

## Inputs

All drawn by `inputs.py`. Weight scales and norm weights follow summary statistics of the trained checkpoint's attention
parameters (`Qwen/Qwen3-32B` at the pinned revision, Apache-2.0; 9 of its 64 layers, read once and not part of the
task).

- `grad_out`, drawn first: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training
  without loss scaling). Keyed on the case id's suffix (cases added later carry neither), the rows of the batch's last 4
  tokens (`_hardtail`) or of every sequence's last 4 (`_seqtail`) are 64 times larger.
- `cos`, `sin`: `Qwen3RotaryEmbedding`'s tables (theta 1e6, float32 rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.25 z)` (z standard normal),
  normalized to unit mean square, with 4 outlier channels at 8 times the median scale on 1 in 32 tokens each, plus a
  component of norm 3 along a random direction `u` shared by every token. Each sequence's first token is an attention
  sink (half an ordinary token's norm, almost entirely on 16 random channels); a random 1 in 16 of the others (at least
  one per sequence) are spike tokens with a component of norm 8 along a direction `f` orthogonal to `u`.
- Weights: normal with standard deviations 0.020 (`q_proj`), 0.023 (`k_proj`), 0.026 (`v_proj`) and 0.023 (`o_proj`);
  `q_norm_weight` and `k_norm_weight` are `m exp(s z)` with medians 1.7 and 1.8 and log spreads 0.3 and 0.45, with 3 and
  5 channels uniform on [-0.05, 0.05].
- The sink, as in the checkpoint (one low-frequency `k_norm_weight` channel of 7.25 to 19.75 in 6 of 9 layers): a
  channel `c` (48-63 or 112-127) has `k_norm_weight[c]` 10 and `q_norm_weight[c]` 2; row `c` of every key head reads the
  sink's direction (other entries 0.2 times the usual); row `c` of every query head has 0.3 times the usual entries and,
  in 6 sink heads, reads `f` with 1.3 to 1.69. `v_proj_weight` has 0.01 times the usual weights on the sink's channels
  and no component along `u` or `f`.
- Self heads: each raw query of the 8 query heads of one random key/value head is a multiple of that head's raw key
  (rows other than `c`) plus its own random part, correlated 0.3 to 0.5 with it (uniform per head).
- On the scored draws (float64 logits from the inputs, every query row): the largest logit per draw is 103.6 to 162.9,
  on the sink in a sink head's spike-token row; 0.135% to 0.879% of the (head, query) rows pass 88.7 (where `exp`
  overflows float32), all in the sink heads, each with its next logit at least 61.7 lower; no other head's logit passes
  56.8. The self heads put 6.80% to 99.1% of their attention on the query's own key (mean over a head's queries; other
  heads at most 7.7%).

## Comparison

Every output uses `sqnr` instead of the default `baseline_relative`, against the reference rounded to bfloat16, with
`min_db` 28.6 (`grad_hidden_states`), 28.9 (`grad_q_proj_weight`), 28.1 (`grad_k_proj_weight`), 31.9
(`grad_v_proj_weight`), 31.8 (`grad_o_proj_weight`), 26.1 (`grad_q_norm_weight`) and 28.9 (`grad_k_norm_weight`). Each
gradient sums many attention terms that a correct implementation rounds at its own points, so its error at an element is
an independent sample, not a multiple of the baseline's. Each floor is at least 3 dB below the least accurate, over 2094
fresh and the 136 scored draws, of the baseline and implementations with float32 logits and softmax (flash-style:
probabilities rounded to bfloat16 before or after normalization, `D` from the float32 or bfloat16 output or
`rowsum(P * dP)`, float32 or module-rounded norms and rotary embedding): lowest SQNRs 31.644, 31.931, 31.116, 34.951,
34.874, 29.181 and 31.989 dB in that order. An implementation that rounds the logits to bfloat16, as Transformers' eager
attention does, reads about 3 dB lower and fails these floors on some draws. The `_hardtail` and `_seqtail` cases make a
dropped last partial block of the batch's or a sequence's tokens show in every gradient.