# Attention block of Phi-4, forward (bf16, hidden 5120, 40 query heads, 10 key/value heads of 128, theta 2.5e5)

## Census origin

- Subset `model`; model `phi_4` (`microsoft/phi-4` at revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`); phase train;
  direction forward.
- Block: `Phi3Attention` (`model.layers.*.self_attn`, `src/transformers/models/phi3/modeling_phi3.py` lines 189-253 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training inventory (MI355X,
  batch 1, 4093 tokens) gives the model's 40 such blocks 17.7% of its training floor, 63% of it in the backward.
- Configuration: `hidden_size` 5120, 40 query and 10 key/value heads of 128, `rope_theta` 2.5e5 without scaling over
  all 128 channels, no biases, attention dropout 0. The backward is the `gqa_attention_block_backward` task of the same
  scenario.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 40 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 10 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 10 heads, 128]
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 4]^T / sqrt(128), causal) v[h // 4]
out = a @ o_proj_weight^T                            [seq_len, 5120]
```

Inputs: `hidden_states` `[batch, seq_len, 5120]`; `cos`, `sin` `[seq_len, 128]`, the model's rotary tables at positions
0 .. seq_len - 1, shared by the batch (`Phi3RotaryEmbedding`: `inv_freq = 2.5e5^(-2i/128)` in float32, the angles
repeated over both halves, rounded to bfloat16); `q_proj_weight` `[5120, 5120]`, `k_proj_weight` and `v_proj_weight`
`[1280, 5120]` (the row blocks 0-5119, 5120-6399 and 6400-7679 of the module's fused `qkv_proj.weight`);
`o_proj_weight` `[5120, 5120]`. Output: `out` `[batch, seq_len, 5120]`. Every tensor is bfloat16; nothing is mutated.
The softmax scale `128^-0.5` is a constant of the operator. How the block is computed is free: one fused q/k/v
projection or three, the rotation fused into a projection, flash attention with any tiling and accumulation order.

## Reference

`reference.py` computes each sequence in float64: the three projections, the rotary embedding with the given tables,
causal attention one block of 1024 queries at a time (the softmax written out as `exp(x - max) / sum`), and the output
projection; nothing is rounded. It follows `Phi3Attention.forward` (lines 208-253) with `apply_rotary_pos_emb` (lines
159-186) of the file and commit above. Check: on CPU draws of this task's generator (1 x 128, 3 x 129, 2 x 143 and
2 x 300 tokens, two seeds each), Transformers' `Phi3Attention` in float64, with SDPA and with eager attention (its
softmax's float32 cast promoted to float64), matched `reference.py` to at most 5.3e-15 of the largest output element.

## Baseline

`baseline/kernel.py` ports `Phi3Attention.forward` on its training path with the model's default "sdpa" attention
implementation and the helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, and `sdpa_attention_forward` of
`src/transformers/integrations/sdpa_attention.py`, lines 94-197, on its path for this call: grouped-query attention
inside `scaled_dot_product_attention`, causal). The fused `qkv_proj` and its slicing are three `F.linear` calls on the
three row blocks. Every step runs in bfloat16, as the module does; `scaled_dot_product_attention` dispatches to
PyTorch's flash-attention kernel on the MI355X. No production kernel computes this block with its projections and
rotary embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.161 | 0.600 | 1.25 | 2.71 | 1.78 | 1.72 | 0.363 | 7.72 | 9.66 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (128 is the shortest training sample, 8192 the longest sequence
taken; at most 65536 tokens). `workloads.json` has 52 cases, all checked for correctness; 9 are also timed, from 128 to
32768 tokens: 1 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024),
8 x 128, and 32768 tokens two ways (8 x 4096, 4 x 8192). Across single and batched cases, the correctness-only cases
cover sequence lengths and token counts at every residue modulo 16 (nine lengths from 129 to 143 among them), one token
past a 128-query tile in several sequences (3 x 129), tails of 15 to 255 tokens past tiles of 16 to 256 (2 x 255,
1 x 767, 1 x 4607, 7 x 8191 and 8 x 8191 among them), odd batches of short sequences (7 x 131, 7 x 300), odd multiples
of 16 to 16384 tokens, sizes 31 tokens past a multiple of 2048 (3 x 693, 5 x 7379), the largest token count that is not
a multiple of 4 (7 x 8191), one sequence's `[40, seq_len, seq_len]` logits past 2^31 elements (from 7328 tokens),
sequences whose last chunk of 512, 1024, 2048 or 4096 rows holds 1 to 3 rows, short and long, alone and in batches
(1 x 513, 1 x 1025, 7 x 1026, 4 x 1027, 2 x 2049, 1 x 4097, 1 x 4098, 2 x 4099, 6 x 6145, 3 x 7171), and both axes at
their maximum (8 x 8192, the largest checked case). The largest timed case has 32768 tokens.

## Inputs

All drawn by `inputs.py`. The projection weights take the trained checkpoint's per-tensor standard deviations
(`microsoft/phi-4` at the pinned revision, MIT; medians over layers 0, 5, ..., 35 and 39 of the q, k and v row blocks of
`qkv_proj.weight` and of `o_proj.weight`: 0.017, 0.022, 0.0175 and 0.018); everything else is synthetic.

- `cos`, `sin`: `Phi3RotaryEmbedding`'s tables, computed in float32 and rounded to bfloat16 as the model does.
- `hidden_states`, the input RMS norm's output: normal, each channel scaled by `exp(0.25 z)`, 4 outlier channels that
  spike to 8 times the median scale on a random 1 in 32 tokens, plus a context part that drifts along the sequence
  (moving averages over 16, 128 and 1024 tokens mapped into the hidden space), all times 0.8, plus a component of
  exactly 6 along a random direction `u` in every token (the residual stream's mean direction).
- Local attention: each key/value head reads one context group, and its 4 query heads read the same group with a
  strength uniform on [0, 0.2] each, so queries favour the keys of recent tokens.
- Three channels of the 4 lowest-frequency rotation pairs (60-63, 124-127) carry structure. A row shift: every key reads
  `u` and every query head reads it with the opposite sign, so each head's logits carry a shift uniform on [-10, -6]. A
  sink: the first token of every sequence lies on 16 random channels with about 0.6 of an ordinary token's norm; every
  key head reads it, and 4 query heads give it a logit about 10 to 13 above the other keys; its value is about a tenth
  of an ordinary token's. Markers: two tokens per sequence hold a marker key, the second 0.962 times the first; in the
  first sequence both lie in its second half and past its first B keys (B the largest power of two from 64 with B + 3 <=
  seq_len), in the others in [max(64, min(256, seq_len // 4)), max(seq_len // 2, 80)). The top marker's value is about a
  tenth of an ordinary token's, the second's about an ordinary one. In 4 marker query heads, the last token of every
  sequence and a random 1 in 32 of the tokens after both markers read the markers: the top marker's logit is far beyond
  `exp`'s float32 range of 88.7, the second's about 9 below it. Other query heads read the marker channel at a tenth of
  their drawn weights.
- On the scored draws (logits in float64 from the inputs, every query row): the largest logit per draw is 219.1 to
  238.8, on a marker key; 0.0021% to 0.247% of the (head, query) rows have a logit past 88.7, all in the 4 marker
  heads, with the next logit 6.3 to 11.7 lower; no other row's largest logit passes 34.1, and no other head puts more
  than 0.23 of a row's mass on the markers.

## Comparison

`out` uses `sqnr` with `min_db` 35.5 (SQNR against the reference rounded to bfloat16) instead of the default
`baseline_relative`, to opt out of its bias test. The sink and the markers are keys that many queries read, and every
token carries the same shared component, so a rounding error in the rotated queries and keys or in the probabilities
is shared by many rows and reaches every token's output through `o_proj_weight` as an offset of each output channel.
An implementation that rounds those intermediates at other points than the module has another such offset, and the
bias test, whose allowance scales with the baseline's own mean error, can reject it on draws where the baseline's mean
error is small. The baseline's own SQNR on the scored draws is 39.2 to 42.3 dB; the floor is 3 dB below the lowest SQNR
measured for correct implementations that round at other points (Transformers' eager attention, with its bfloat16
logits and probabilities, the lowest).
