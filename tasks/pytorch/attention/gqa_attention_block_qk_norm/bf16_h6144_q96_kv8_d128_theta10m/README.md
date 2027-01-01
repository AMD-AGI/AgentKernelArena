# Attention block of Qwen3-Coder-480B-A35B, forward (bf16, hidden 6144, 96 query heads, 8 key/value heads of 128, theta 1e7)

## Census origin

- Subset `model`; model `qwen3_coder_480b_a35b` (`Qwen/Qwen3-Coder-480B-A35B-Instruct` at revision
  `9d90cf8fca1bf7b7acca42d3fc9ae694a2194069`); phase train; direction forward.
- Block: `Qwen3MoeAttention` (`model.layers.*.self_attn`, `src/transformers/models/qwen3_moe/modeling_qwen3_moe.py`
  lines 121-191 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), in all 62 decoder layers.
  The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these blocks 25.0% of the model's training
  floor, 67% of it in the backward.
- Configuration: `hidden_size` 6144, `num_attention_heads` 96, `num_key_value_heads` 8, `head_dim` 128, `rms_norm_eps`
  1e-6, `rope_theta` 1e7 (the scenario's `theta10m`) without `rope_scaling`, no attention bias, no sliding window.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T      [seq_len, 96 heads, 128]
k = hidden_states @ k_proj_weight^T      [seq_len, 8 heads, 128];  v likewise with v_proj_weight
q = q_norm_weight * rms_norm(q), k = k_norm_weight * rms_norm(k)   per head, over its 128 channels (epsilon)
q = q * cos + rotate_half(q) * sin, rotate_half(x) = [-x[64:], x[:64]];  k likewise
a[p, h] = softmax_j(q[p, h] . k[j, h // 12] / sqrt(128), j <= p) . v[:, h // 12]
out = a @ o_proj_weight^T                [seq_len, 6144]
```

Inputs: `hidden_states` `[batch, seq_len, 6144]`; `cos`, `sin` `[seq_len, 128]` (the model's rotary tables, shared by
the batch; the two halves of each row are equal); `q_proj_weight` `[12288, 6144]`, `k_proj_weight` and `v_proj_weight`
`[1024, 6144]`, `o_proj_weight` `[6144, 12288]`, `q_norm_weight` and `k_norm_weight` `[128]`; the float scalar `epsilon`
(1e-6 in the model). Output: `out` `[batch, seq_len, 6144]`. Every tensor is bfloat16; nothing is mutated. How a kernel
computes the function is free (fused projections, flash attention).

## Reference

`reference.py` follows `Qwen3MoeAttention.forward` (lines 152-191 of the file and commit above) and computes each
sequence in float64: the three projections, the RMS norm of every query and key head (epsilon, then the weight), the
rotary embedding with the given tables, the causal attention of each block of 1024 queries (softmax written out as
`exp(x - max) / sum`), and the output projection; nothing is rounded. Check: on this generator's draws (seeds 11 and 12
of 1 x 128, 3 x 129 with `epsilon` 2.0, 2 x 300 and 1 x 1000), Transformers' `Qwen3MoeAttention` from the model's
configuration, run in float64 on the CPU (float32 casts promoted) with eager and "sdpa" attention, matched it to at most
2.9e-15 of the largest output.

## Baseline

`baseline/kernel.py` ports `Qwen3MoeAttention.forward` on its training path with the model's default "sdpa" attention
implementation and the helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `Qwen3MoeRMSNorm.forward`,
`sdpa_attention_forward`). No production kernel computes this block with its projections, query/key norms and rotary
embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.** It rounds where the module
rounds: bfloat16 projections, each head normalized in float32 and rounded to bfloat16 before the bfloat16 weight
multiplies it, a bfloat16 rotary embedding, `scaled_dot_product_attention` (causal, grouped-query, scale 1/sqrt(128);
PyTorch's flash-attention kernel on the MI355X) and a bfloat16 output projection. Four runs of every case's draws are
bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.251 | 1.18 | 2.79 | 6.25 | 4.30 | 4.20 | 0.693 | 19.3 | 23.8 |

## Workloads

`batch` 1-8 sequences of `seq_len` 1-8192 tokens (8192 the longest training sequence taken; at most 65536 tokens). Nine
performance cases run from 128 to 32768 tokens: 1 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways
(1 x 8192, 4 x 2048, 8 x 1024), 8 x 128, and 32768 tokens two ways (8 x 4096, 4 x 8192). Correctness-only cases cover
short sequences of 1 to 96 tokens alone and in batches of 2 to 8 (one query, short query runs, the first lengths with
markers), token counts and lengths at every residue modulo 16 at 1207 tokens or fewer, tails of 15 to 255 tokens past
tiles of 16 to 256 (2 x 255), odd multiples of 32 and 64 above 4096 tokens, logits of more than 2^31 elements (1 x 8191,
3 x 4093), cases one token short of a multiple of 4 to 64 placed for dropped remainders (1 x 1207, 1 x 2943, 3 x 5781,
7 x 3849), sequences whose last 512- to 4096-row chunks hold 1 to 7 rows (2 x 513, 1 x 1025, 7 x 1026, 6 x 2050,
4 x 2051, 2 x 4099, 4 x 4100, 1 x 4103), lengths that are odd multiples of 64 (1 x 192, 8 x 8128), 256 (1 x 7936) and
512 (3 x 7680, at `epsilon` 1.5), and both axes at their maximum (8 x 8192, the largest checked case). Eighteen cases
take another `epsilon` (0.25 to 2.0), at every batch size and in every power-of-two band of token counts from 2 to 65536
(8 x 8192 included) and of lengths from 2 to 8192. The largest timed case has 32768 tokens.

## Inputs

All drawn by `inputs.py`. Weight scales follow summary statistics of the trained checkpoint
(`Qwen/Qwen3-Coder-480B-A35B-Instruct` at the pinned revision, Apache-2.0; per-tensor statistics of 9 of its 62 layers,
read once and not part of the task).

- `cos`, `sin`: `Qwen3MoeRotaryEmbedding`'s tables (inverse frequencies in float32, rounded to bfloat16).
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)`, with 4 outlier channels at
  8 times the median scale, normalized to unit mean square, plus exactly 3 along a random direction `u` (the residual
  stream's mean direction) in every token. Three groups of 3 "massive" channels carry special tokens: the sink at
  position 0 of every sequence and, in sequences of 6 tokens or more, a top marker at a random position `p` in
  `[max(ceil(L / 2), B) + 1, L - 1)` and a second marker at `p - 1` (L the length, B the largest power of two from 64
  with `B + 3 <= L`, 0 below 67 tokens).
- Weights: normal with the checkpoint's median standard deviations, 0.0147 (`q_proj`), 0.0198 (`k_proj`), 0.0226
  (`v_proj`) and 0.0187 (`o_proj`); `v_proj_weight` has no component along `u` and 0.1 times the usual on the massive
  channels, so the special tokens' values are about a tenth of a typical one. `q_norm_weight` and `k_norm_weight` are
  `1.5 exp(s z)` with `s` 0.3 and 0.4, and 2 and 6 channels near zero.
- Head structure: one channel each of the rotary pairs 61, 62 and 63 (they turn by at most 0.002 rad over 8192
  positions) carries the sink, the top marker and the second marker in every key head (`k_norm_weight` 2.5, 4.3125 and
  3.984375 there, `q_norm_weight` 4.0; every query head reads those channels and their rotary partners at 0.3 times the
  usual). In 4 "sink" heads the query reads `u` on the sink channel (strength 0.9 to 1.1); in 4 "marker" heads it reads
  `u` on both marker channels and `-u` on the sink's; the other 88 heads read `u` on the sink channel with a strength
  uniform on [0, 0.2].
- Logits (float64 from the inputs, every query row of every scored draw of 128 tokens or more at `epsilon` 1e-6): the
  largest per draw is 115.6 to 119.8, each sequence's largest on its top marker; 3.7% to 6.2% of the (head, query) rows
  have a maximum past 88.7 (where `exp` overflows float32); the row maxima range from -111.2 to 119.8, a span of at
  least 226 in every draw; every draw has rows whose second key is above 88 and 6.0 to 11.9 below their top. Inputs in
  this domain keep every logit within about 120 in magnitude.

## Comparison

`out` uses `sqnr` with `min_db` 33 instead of the default `baseline_relative`, to opt out of its bias test. Every query
after a marker or the sink reads the same dominant key, so a correct implementation that rounds the queries, keys or
probabilities at other points than the module shares one rounding error across many rows, and that error reaches every
token's output through `o_proj_weight`'s column means: the output's errors are not independent, as the bias test
assumes. SQNR is measured against the reference rounded to bfloat16. The baseline reaches 38.09 to 52.00 dB on the
scored draws. The implementations tried that keep the logits and the softmax in float32 (flash-style cores that round
the probabilities to bfloat16 before the product with the values, as flash-attention kernels do; a float32 core; a
float32 norm and rotary embedding; float32 throughout) reach 38.03 dB or more there, 5 dB above the floor. On some
draws, rows of the other 88 heads reach logits of 20 or more among near-tied keys, whose split the bfloat16 rounding of
the queries and keys moves: over 7563 fresh draws the flash-style core, the least accurate of them on long sequences,
comes within 3 dB of the floor only on three single sequences, two of 8192 tokens and one of 7936, where the baseline
itself reads 35.71, 33.53 and 34.96 dB. Transformers' eager attention path, which rounds every logit to bfloat16 twice,
is not in that set: it reads 33.57 dB or more on the scored draws and falls below the floor on some of those fresh draws
(30.86 dB where the baseline reads 33.53).
