# Attention block of GLM-4.7, backward (bf16, hidden 5120, 96 query heads, 8 key/value heads of 128, rotary on 64)

## Census origin

- Subset `model`; model `glm_4_7` (`zai-org/GLM-4.7` at revision `602d01efcdd332c5238ca4bcede555defbe83eb7`); phase
  train; direction backward.
- Block: `Glm4MoeAttention` (`model.layers.*.self_attn`, `src/transformers/models/glm4_moe/modeling_glm4_moe.py` lines
  174-250 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), in all 92 decoder layers. The
  Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these blocks 28.8% of the model's training floor
  (27.8% in the 89 MoE layers, 0.9% in the 3 dense ones), 67% of it in the backward.
- Configuration: `hidden_size` 5120, `num_attention_heads` 96, `num_key_value_heads` 8, `head_dim` 128,
  `partial_rotary_factor` 0.5 (64 rotary channels, the scenario's `r64`), `rope_theta` 1e6 without `rope_scaling`,
  `attention_bias` true (q, k and v projections; none on the output projection), `use_qk_norm` true, `rms_norm_eps`
  1e-5, no sliding window.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T + q_proj_bias      [seq_len, 96 heads, 128]
k = hidden_states @ k_proj_weight^T + k_proj_bias      [seq_len, 8 heads, 128];  v likewise with v_proj_*
q = q_norm_weight * q * rsqrt(mean(q^2) + 1e-5)        per head, over its 128 channels;  k likewise with k_norm_weight
q[:64] = q[:64] * cos + rotate_half(q[:64]) * sin,  rotate_half(x) = [-x[32:], x[:32]];  q[64:] unchanged;  k likewise
a[p, h] = softmax_j(q[p, h] . k[j, h // 12] / sqrt(128), j <= p) . v[:, h // 12]
out = a @ o_proj_weight^T                              [seq_len, 5120]
```

Inputs: the forward's (`hidden_states` `[batch, seq_len, 5120]`; `cos`, `sin` `[seq_len, 64]`, equal halves, shared by
the batch; the projections in `nn.Linear` layout, `q_proj_weight` `[12288, 5120]`, `k_proj_weight` and `v_proj_weight`
`[1024, 5120]`, `o_proj_weight` `[5120, 12288]`, with `q_proj_bias` `[12288]`, `k_proj_bias` and `v_proj_bias` `[1024]`;
`q_norm_weight`, `k_norm_weight` `[128]`), then `grad_out` `[batch, seq_len, 5120]`. Outputs: `grad_<name>`, the
gradient of `sum(out * grad_out)` with respect to `hidden_states` and each of the nine parameters, in its tensor's
shape. All bfloat16, nothing mutated; the epsilon is a constant. Nothing the forward saved is given.

## Reference

`reference.py` computes `Glm4MoeAttention.forward` (lines 204-250 of the file and commit above) in float64 and takes
its vector-Jacobian product with `torch.autograd.grad`, the attention per block of 512 queries; nothing is rounded.
Check: on this generator's draws (seeds 11 and 12 of 1 x 128, 1 x 173, 4 x 131 and 3 x 135), the gradients of
Transformers' `Glm4MoeAttention` from the model's configuration, run in float64 on the CPU (float32 casts promoted)
with eager and "sdpa" attention, matched it to at most 2.2e-14 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `Glm4MoeAttention.forward` on its training path with the model's default "sdpa" attention
implementation and the helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `Glm4MoeRMSNorm.forward`,
`sdpa_attention_forward`), and takes the backward with `torch.autograd.grad`. No production kernel computes this block's
backward with its biased projections, query/key norms and partial rotary embedding, so the port is the baseline: **the
score is the speedup over this PyTorch port.** It recomputes the projections, norms, rotary embedding and attention
(rounding where the module rounds; PyTorch's flash-attention kernels on the MI355X) and writes the output projection's
gradients as `F.linear`'s backward computes them, without the forward output. Four runs of every case's draws are
bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.943 | 1.47 | 5.62 | 10.9 | 25.5 | 19.0 | 48.9 | 96.1 |

## Workloads

`batch` 1-4 sequences of `seq_len` 128-8192 tokens (at most 32768 tokens), 65 cases. Eight performance cases run from
128 to 32768 tokens: 1 x 128, 4 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens two ways (1 x 8192,
4 x 2048), 2 x 8192 and 4 x 8192 (both axes at their maximum, the largest timed and checked case). Correctness-only
cases cover token counts at every residue modulo 32 and lengths at every residue modulo 16; token counts at every
residue modulo 4 in each power-of-two range from 128 up; an odd multiple of every power of two from 16 to 32768 tokens,
and of each from 32 to 2048 in `[4096, 8192)` and `[16384, 32768]`; odd batches of short, mid-length and long sequences;
long sequences whose last 64-, 128- and 256-row tiles hold 1 to 3 rows or one row short of a full tile, alone and in
batches, and 31 rows (4 x 7967); lengths 1, 2 and 3 past a multiple of 512, 1024, 2048 and 4096; and logits of more than
2^31 elements per sequence. 23 cases are `_hardtail` (Inputs): one at most residues of the token count modulo 32, one at
each residue 1 to 3 modulo 4 in every power-of-two range from 4096 tokens up, and the largest sizes with a short last tile
(4 x 8191, 4 x 7967, 1 x 7937).

## Inputs

All drawn by `inputs.py`: the forward's inputs (scales from per-tensor summary statistics of the trained checkpoint,
`zai-org/GLM-4.7` at the pinned revision, MIT; read once, not part of the task; `cos`, `sin`: `Glm4MoeRotaryEmbedding`'s
tables), then `grad_out`.

- `hidden_states`: the input RMS norm's output times 0.06 (the trained input-norm weights' scale). Normal, channels
  scaled by `exp(0.25 z)`, 4 outlier channels spiking to 8 times the median scale on 1 in 32 tokens, a context part
  drifting along the sequence and a component of norm 3 along a mean direction `u`. Special tokens of half an ordinary
  token's norm lie on two groups of 32 "massive" channels: the sink at position 0 of every sequence, and a top and a
  second marker (0.94 along the top marker's direction) at two random positions, in the first sequence in
  `[max(ceil(L / 2), B), L - 1)` (B the largest power of two from 64 with `B + 3 <= L`), in the others in
  `[max(64, min(256, L / 4)), max(L / 2, 80))`. Spike tokens carry norm 8 along `f_sink` (1 in 16 tokens) or `f_marker`
  (1 in 16 tokens after both markers).
- Weights: normal with standard deviations 0.016 (`q_proj`), 0.022 (`k_proj`), 0.033 (`v_proj`) and 0.023 (`o_proj`);
  `v_proj_weight` has no component along `u` or the spike directions and 0.2 times the usual on the massive channels.
  Biases: normal times `exp(0.3 z)` per element and `exp(0.35 z)` per head, root mean squares 0.035 (`q`), 0.022 (`k`)
  and 0.007 (`v`). `q_norm_weight`, `k_norm_weight`: `1.3 exp(s z)` with `s` 0.3 and 0.35, 3 and 4 channels near zero.
- Head structure: each key/value head and its query heads read the same drifting context group. One channel each of two
  of the rotary pairs 29-31 carries the sink and the markers in every key head (`k_norm_weight` 3.0 and 4.1875 there,
  `q_norm_weight` 4.0); in 4 sink heads and 4 marker heads the spike tokens' queries point at the sink's or the top
  marker's key; the other 88 heads read `u` on the sink channel with a strength uniform on [0, 0.2].
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling) or, on a fair coin per draw drawn after every other input, 2^-8 (a token-sum loss's). In cases whose id ends
  in `_hardtail` (keyed on that suffix; cases added later do not carry it) the batch's last 16 tokens' rows are 64 times
  larger.
- Logits (float64 from the inputs, every query row of every scored draw): the largest per draw is 113.6 to 143.6, never
  on the sink, the first sequence's largest on a key in its second half; 0.07% to 0.37% of the (head, query) rows have a
  maximum past 88.7 (where `exp` overflows float32); the row maxima span at least 207.5; every draw has rows whose
  second key is above 88. Heads without a logit past 60 stay within 18.6.

## Comparison

Every output uses `sqnr` against the reference rounded to bfloat16, each with its own floor (`min_db`; in parentheses
the lowest SQNR of the baseline and the implementations tried that keep the logits, the softmax and the attention
backward's `dP` and `D` in float32, over the 130 scored and 3154 fresh draws): `grad_hidden_states` 33.5 (37.38),
`grad_q_proj_weight` 34.5 (37.96), `grad_q_proj_bias` 34 (37.08), `grad_k_proj_weight` 33.5 (37.42), `grad_k_proj_bias`
31.5 (34.71), `grad_v_proj_weight` 39 (43.15), `grad_v_proj_bias` 46.5 (49.82), `grad_o_proj_weight` 39 (43.20),
`grad_q_norm_weight` 31 (34.43), `grad_k_norm_weight` 31.5 (35.06): each floor at least 3 dB below. Those
implementations are flash-style cores with bfloat16 `P` and `dS` operands and `D` from the float32 output, the bfloat16
output or `rowsum(P * dP)`, a float32 core, the norms and rotary embedding in float32 rounded once, and float32
throughout. An element-wise bound relative to the baseline's error does not fit: where the inputs make a gradient small
by construction (the sink and marker heads' one-hot rows, a sequence's last keys) the baseline's error is one rounding
sample and another implementation's an independent one, and those implementations need `k` up to 115 (the largest
`(|err| - 2^-8 |y|) / max(|baseline err|, row RMS)`; `grad_v_proj_bias` only 2.6, and it keeps `sqnr` with the others).
Transformers' eager attention path, which rounds every logit to bfloat16 twice, is not in that set: on those draws it
stays above every floor, by 0.37 dB or more.
