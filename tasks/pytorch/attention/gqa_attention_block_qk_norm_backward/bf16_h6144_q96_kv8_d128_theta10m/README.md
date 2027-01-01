# Attention block of Qwen3-Coder-480B-A35B, backward (bf16, hidden 6144, 96 query heads, 8 key/value heads of 128, theta 1e7)

## Census origin

- Subset `model`; model `qwen3_coder_480b_a35b` (`Qwen/Qwen3-Coder-480B-A35B-Instruct` at revision
  `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069`); phase train; direction backward.
- Block: `Qwen3MoeAttention` (`model.layers.*.self_attn`, `src/transformers/models/qwen3_moe/modeling_qwen3_moe.py`
  lines 121-191 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), in all 62 decoder layers.
  The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these blocks 25.0% of the model's training
  floor, 67% of it in the backward.
- Configuration: `hidden_size` 6144, `num_attention_heads` 96, `num_key_value_heads` 8, `head_dim` 128, `rms_norm_eps`
  1e-6, `rope_theta` 1e7 (the scenario's `theta10m`) without `rope_scaling`, no attention bias, no sliding window.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = q_norm_weight * rms_norm(hidden_states @ q_proj_weight^T)   per head of 128 (96 heads; epsilon)
k = k_norm_weight * rms_norm(hidden_states @ k_proj_weight^T)   per head of 128 (8 heads)
v = hidden_states @ v_proj_weight^T
q = q * cos + rotate_half(q) * sin, rotate_half(x) = [-x[64:], x[:64]];  k likewise
a[p, h] = softmax_j(q[p, h] . k[j, h // 12] / sqrt(128), j <= p) . v[:, h // 12]
out = a @ o_proj_weight^T
```

Inputs: the forward's, `hidden_states` `[batch, seq_len, 6144]`; `cos`, `sin` `[seq_len, 128]` (the model's rotary
tables, shared by the batch; the two halves of each row are equal); `q_proj_weight` `[12288, 6144]`, `k_proj_weight` and
`v_proj_weight` `[1024, 6144]`, `o_proj_weight` `[6144, 12288]`, `q_norm_weight` and `k_norm_weight` `[128]`; the float
scalar `epsilon` (1e-6 in the model); then `grad_out` `[batch, seq_len, 6144]`. Outputs: `grad_<name>`, the gradient of
`sum(out * grad_out)` with respect to `hidden_states` and each of the six parameters, in its tensor's shape (the
parameters' summed over the batch). Every tensor is bfloat16; nothing is mutated. Nothing the forward saved is given: an
implementation recomputes what it needs.

## Reference

`reference.py` computes `Qwen3MoeAttention.forward` (lines 152-191 of the file and commit above) in float64 and takes
its vector-Jacobian product with `torch.autograd.grad`, the attention per block of 512 queries; nothing is rounded.
Check: on this generator's draws (seeds 11 and 12 of 1 x 128, 3 x 129 with `epsilon` 2.0, 2 x 300 and 1 x 1000), the
gradients of Transformers' `Qwen3MoeAttention` from the model's configuration, run in float64 on the CPU (float32 casts
promoted) with eager and "sdpa" attention, matched it to at most 3.4e-14 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `Qwen3MoeAttention.forward` on its training path with the model's default "sdpa" attention
implementation and the helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `Qwen3MoeRMSNorm.forward`,
`sdpa_attention_forward`), and takes the backward with `torch.autograd.grad`. No production kernel computes this block's
backward with its projections, query/key norms and rotary embedding, so the port is the baseline: **the score is the
speedup over this PyTorch port.** It recomputes the projections, norms, rotary embedding and attention, and writes the
output projection's gradients as `F.linear`'s backward computes them, without the forward output. It rounds where the
module rounds (bfloat16 projections, norms rounded before the weight, rotary embedding, `scaled_dot_product_attention`
and its backward, PyTorch's flash-attention kernels on the MI355X), and autograd runs the backward of each step. Four
runs of every case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.944 | 5.79 | 11.4 | 25.8 | 19.6 | 15.6 | 2.17 | 82.0 | 99.5 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens). Nine performance cases run from 128 to 32768
tokens: 1 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024), 8 x 128,
and 32768 tokens two ways (8 x 4096, 4 x 8192). Correctness-only cases cover token counts at every residue modulo 16 at
1207 tokens or fewer and lengths at every residue but 4 there (that in 8 x 516), tails of 15 to 255 tokens past tiles of
16 to 256 (2 x 255), odd multiples of 32 and 64 above 4096 tokens, logits of more than 2^31 elements (1 x 8191,
3 x 4093), cases one token short of a multiple of 4 to 64 (1 x 1207, 1 x 2943, 3 x 5781, 7 x 3849), `_hardtail` cases
(Inputs) 7 x 8185, 8 x 8191 and 1 x 8190, both axes at their maximum (8 x 8192), sequences of 2051 to 8159 tokens ending
1 to 31 rows past a multiple of 64, 128 or 256, alone and in batches up to the largest such token counts (all
`_hardtail` but 8 x 2079 and, at `epsilon` 2.0, 1 x 4127 and 8 x 8095), sequences whose last 512- to 4096-row chunks
hold 1 to 3 rows (2 x 513, 1 x 1025, 7 x 1026, and `_hardtail` 5 x 2049, 1 x 4097, 6 x 4099, 7 x 7169), and lengths that
are odd multiples of 64 (1 x 192, 3 x 320, 8 x 8128), 256 (1 x 7936) and 512 (3 x 7680, at `epsilon` 1.5). Sixteen cases
take another `epsilon` (0.25 to 2.0), at every batch size and in every power-of-two band of token counts from 128 to
65536 (8 x 8192 included) and of lengths from 128 to 8192.

## Inputs

All drawn by `inputs.py`. The weights and norm weights are the forward task's: normal with the checkpoint's median
standard deviations (0.0147, 0.0198, 0.0226 and 0.0187 for the q, k, v and o projections), norm weights `1.5 exp(s z)`
with `s` 0.3 and 0.4 and 2 and 6 channels near zero. The special tokens and heads are the backward's.

- `cos`, `sin`: `Qwen3MoeRotaryEmbedding`'s tables (inverse frequencies in float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, channels scaled by `exp(0.25 z)`, 4 outlier channels spiking to
  8 times the median scale on 1 in 32 tokens, a context part drifting along the sequence (moving averages over 16, 128
  and 1024 tokens) and a component of norm 3 along a mean direction `u`. Special tokens lie on two groups of 32
  "massive" channels: the sink at position 0 of every sequence, and a top and a second marker at two random positions,
  in the first sequence in `[max(ceil(L / 2), B), L - 1)` (L the length, B the largest power of two from 64 with `B + 3
  <= L`), in the others in `[max(64, min(256, L / 4)), max(L / 2, 80))`. Spike tokens carry norm 8 along `f_sink` (1 in
  16 tokens) or `f_marker` (1 in 16 tokens after both markers).
- Head structure: each key/value head and its query heads read one context group (queries with a strength uniform on [0,
  0.12]), so queries prefer recent keys. One channel each of two of the rotary pairs 61-63 carries the sink and the
  markers in every key head (`k_norm_weight` 3.0 and 4.3125 there, `q_norm_weight` 4.0). In 4 sink heads the query reads
  `f_sink` there, in 4 marker heads `f_marker`, so spike tokens put nearly all their mass on the sink or the top marker;
  the other 88 heads read `u` on the sink channel (strength uniform on [0, 0.2]). `v_proj_weight` is 0.2 times the usual
  on the massive channels, so the special tokens' values are small.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling) or, on a fair coin per draw, 2^-8 (a token-sum loss's), drawn last. In cases whose id ends in `_hardtail` the
  batch's last 16 tokens' rows are 64 times larger.
- Logits (float64 from the inputs, every query row of every scored draw at `epsilon` 1e-6): the largest per draw is
  141.2 to 154.9, each sequence's largest on its top marker; 0.11% to 0.50% of the (head, query) rows have a maximum
  past 88.7; the row maxima range from -125.9 to 154.9, a span of at least 266 in every draw; every draw has rows whose
  second key is above 88 and 4.7 to 15.9 below their top. Inputs in this domain keep every logit within about 155 in
  magnitude.

## Comparison

Every output uses `sqnr` against the reference rounded to bfloat16, with `min_db` 31 (`grad_hidden_states`,
`grad_q_proj_weight`), 30.5 (`grad_k_proj_weight`), 34 (`grad_v_proj_weight`, `grad_o_proj_weight`) and 29.5
(`grad_q_norm_weight`, `grad_k_norm_weight`). An element-wise bound relative to the baseline's error does not fit: every
query after a marker or the sink reads the same dominant key, so a correct implementation that rounds elsewhere than the
module shares one rounding error across many rows, and where the inputs make a gradient small by construction (saturated
sink and marker rows, a sequence's last keys) the baseline's error is one rounding sample and a correct implementation's
another. The baseline's lowest SQNRs on the scored draws are 35.24, 35.83, 34.98, 38.18, 38.25, 34.79 and 35.39 dB in
that order. Each floor sits at least 3 dB below the least accurate of the baseline and the implementations tried that
keep the logits, the softmax and the attention backward's `dP` and `D` in float32 (flash-style cores with bfloat16 `P`
and `dS` operands and `D` from the float32 output, the bfloat16 output or `rowsum(P * dP)`; a float32 core; a float32
norm and rotary embedding; float32 throughout), over the scored draws and 7177 fresh ones (lowest 34.18, 34.32, 33.95,
37.38, 37.40, 31.74 and 32.30 dB, on single sequences of 4093 to 8191 tokens), except `grad_q_norm_weight`'s, 2.24 and
2.28 dB below on two fresh `_hardtail` draws of 1 x 4097, and `grad_k_norm_weight`'s, 2.80 dB below on one of 1 x 8190.
Transformers' eager attention path, which rounds every logit to bfloat16 twice, is not in that set: it falls below the
`grad_v_proj_weight` and `grad_o_proj_weight` floors on a scored draw of 8 x 7967 and below floors on rare fresh draws,
the one setting the first five figures above among them.
