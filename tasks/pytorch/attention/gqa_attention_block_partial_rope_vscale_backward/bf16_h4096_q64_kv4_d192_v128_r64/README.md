# MiMo-V2-Flash's full-attention block, backward (bf16, hidden 4096, 64 query and 4 key/value heads of 192, values of 128, rotary over 64)

## Census origin

- Subset `model`; model `mimo_v2_flash` (`XiaomiMiMo/MiMo-V2-Flash` at revision
  `8b60b288e8325b7890fcdfe32bbb1d172c591a2d`); phase train; direction backward.
- Block: `MiMoV2FlashAttention` in its 9 `full_attention` layers (`model.layers.{0, 5, 11, ..., 47}.self_attn`,
  `src/transformers/models/mimo_v2_flash/modeling_mimo_v2_flash.py` lines 334-406 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`). The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives
  these blocks 9.8% of the model's training floor, 62.1% of it in the backward.
- Configuration: values scaled by `attention_value_scale` 0.707, rotary over the first 64 of 192 channels
  (`partial_rotary_factor` 0.334, `rope_theta` 5000000); no biases, sinks or window. Training runs on bfloat16
  parameters (the checkpoint's fp8 is for inference).

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T           [seq_len, 64 heads, 192]
k = hidden_states @ k_proj_weight^T           [seq_len, 4 heads, 192]
v = (hidden_states @ v_proj_weight^T) * 0.707 [seq_len, 4 heads, 128]
per head, channels 0-63 only (64-191 pass through):
  q[:64] = q[:64] * cos + [-q[32:64], q[:32]] * sin;  k likewise
for the query at position p in head h (key/value head g = h // 16), over the keys j <= p:
  l_j = q[p, h] . k[j, g] / sqrt(192)
  a[p, h] = sum_j exp(l_j) v[j, g] / sum_j exp(l_j)
out = a @ o_proj_weight^T                     [seq_len, 4096]  (a: 64 heads of 128)
```

Inputs: the forward's (`hidden_states` `[batch, seq_len, 4096]`; `cos`, `sin` `[seq_len, 64]`; `q_proj_weight`
`[12288, 4096]`, `k_proj_weight` `[768, 4096]`, `v_proj_weight` `[512, 4096]`, `o_proj_weight` `[4096, 8192]`) and
`grad_out` `[batch, seq_len, 4096]`. Outputs: the gradients of `sum(out * grad_out)` with respect to `hidden_states`
and the four projection weights, `grad_<name>` in each tensor's shape (weight gradients summed over the batch). Every
tensor is bfloat16; nothing is mutated. Nothing the forward saved is given. The rotary tables get no
gradient.

## Reference

`reference.py` runs `torch.autograd.grad` through a float64 port of `MiMoV2FlashAttention.forward` (lines 363-406 with
its decorator, with `apply_rotary_pos_emb`, lines 252-285, and `eager_attention_forward`, lines 300-331, of the file and
commit above), one block of 512 queries at a time, the softmax written as `exp(x - max) / sum`; nothing is rounded.
Check: on the scored draws of 1 x 128, 1 x 145, 8 x 128, 1 x 4093, 4 x 2048 and 1 x 8192, `torch.autograd.grad` through
Transformers' `MiMoV2FlashAttention` (layer 0, eager attention, the mask `create_causal_mask` builds) in float64 matched
all five gradients to at most 6.4e-15 of each one's largest element, and in bfloat16 equalled the baseline bitwise up to
4 x 2048 tokens (at 1 x 8192 the module's one-product logits round differently).

## Baseline

`baseline/kernel.py` ports `MiMoV2FlashAttention.forward` (lines 363-406 with its decorator) with the model's default
eager attention and the mask `create_causal_mask` builds, and takes the backward with `torch.autograd.grad`. No
production kernel computes this block's backward with its projections, partial rotary embedding and value scale:
**the score is the speedup over this PyTorch port.** It recomputes what the module's backward needs, rounding where the
module rounds (bfloat16 throughout, logits of every query against every key of its sequence); `grad_o_proj_weight` is
written out as autograd computes it. The attention runs in chunks of at most 2^30 logits, each differentiated right
after it runs (key and value gradients summed in float32, rounded once), several sequences to a chunk only when
`seq_len` is a multiple of 64 (batched bfloat16 products of the logits' shape intermittently return wrong values at
other lengths in the scoring image).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.663 | 5.41 | 22.2 | 63.5 | 19.8 | 13.0 | 1.32 | 124 | 253 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 (at most 65536 tokens). Nine performance cases from 128 to 32768 tokens:
1 x 128, 1 x 2048, the inventory point 1 x 4093, 1 x 8192, 4 x 2048, 8 x 1024, 8 x 128, 8 x 4096 and 4 x 8192. The 45
correctness-only cases cover every residue of the token count modulo 32 and, in each power-of-two range from 128 to
65536 tokens, modulo 4; sequence lengths at every residue modulo 16; sequences 1, a few, 63, 127 or 255 rows past a
64-, 128- or 256-row tile from 6144 tokens per sequence and 1 to 3 rows past a multiple of 512 to 4096, short and long,
alone and in batches; sequence lengths that are odd multiples of 64 (192 to 8128 tokens) and of 128 to 2048, alone and
in batches; logits past 2^31 elements per sequence or only per batch; odd batches of short to long sequences; and both
axes at their maximum (8 x 8192, beside 8 x 8187).

## Inputs

All drawn by `inputs.py`. Weight scales are the trained checkpoint's median per-layer standard deviations over 11 of
its sliding-attention layers (MIT; read once, not part of the task).

- `grad_out`, drawn first: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training
  without loss scaling), except that the batch's last 16 tokens' rows are `f` times larger, `f` the largest power of
  two with `f^2 <= max(1, tokens / 16)`, so that a defect confined to the last tokens shows at every size. After every
  other input a fair coin multiplies it by 2^12 (a token-sum loss), and a random 1/64 of the tokens (none among a
  sequence's last 32, no marker or spike token) get zero rows, as tokens left out of the loss.
- `cos`, `sin`: `MiMoV2FlashRotaryEmbedding`'s full-layer tables (`5000000^(-i/32)`), rounded to bfloat16.
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` with 4 outlier channels at
  8 times the median scale, unit mean square; every token's component along a random direction `u` over 4 channels
  (the residual stream's mean direction) is `3 (1 + 0.1 z)`. One marker token per sequence, at position 32 to 96, lies
  almost entirely on 3 "massive" channels (norm `sqrt(4096)`). Two spike tokens per sequence lie on 4 quiet channels
  (scale below half the median): the second in the first half of the positions from `min(128, seq_len // 2)`, the top
  one 1 to 16 positions after it; in a case's first sequence the pair lies in the second half and past the first `B`
  keys (`B` the largest power of two from 64 with `B + 2 <= seq_len`). Markers and spikes carry `u` too.
- Weights: normal with standard deviations 0.02 (`q_proj`, `k_proj` before the temperatures below), 0.0165 (`v_proj`)
  and 0.017 (`o_proj`); the massive and spike channels' columns 0.01 times that in `q_proj` and in `k_proj`'s rows past
  the rotary channels, and 0.1 times in `v_proj` for the massive channels and the top spike's.
- Head structure, read through `u` (other entries of rows given a role 0.3 times the usual): key temperatures
  log-uniform on [0.6, 1.2]; through channels 184-191 (not rotated) each query head gives the marker key a logit `-o`
  against the other keys, `o` uniform on [-4, 2]; in 2 key/value heads (long-range heads) rotary pair 12 (period 2039)
  adds `A cos((D - d) theta)` of the distance `d` (`A` from 4 to 8, `D` from 384 to 1536); one query head (the marker
  head, its `o_proj` columns 0.1 times the usual) reads the marker key at a logit of 100 to 120; one (the spike head)
  reads the top spike at a logit `T` uniform on [160, 180] (1.5 T in a case's first sequence) and the second 9 below;
  in those two heads' groups, 6 query heads each (self heads, `o` on [-1, 1]) give a query's own key a logit 8 to 10
  above the others.
- On the scored draws (float64 logits from the bfloat16 inputs, every row) the largest logit per draw is 241.40 to
  377.34, on a spike key; 0.78% to 2.84% of the (head, query) rows pass 88.7; rows whose largest logit lies on an
  ordinary token stay below 22.1.

## Comparison

Every output uses `sqnr` against the reference rounded to bfloat16, with `min_db` 30.6 (`grad_hidden_states`), 29.9
(`grad_q_proj_weight`), 30 (`grad_k_proj_weight`), 34.4 (`grad_v_proj_weight`) and 33.7 (`grad_o_proj_weight`). An
element-wise bound relative to the baseline's error does not fit them: where a gradient is small by construction (rows
with nearly all their mass on one key, whose query gradient is a small difference; a sequence's last keys) the
baseline's error is one rounding sample and a correct implementation's another, many times larger. On the scored draws
of nine cases of 128 to 4093 tokens, correct implementations that round elsewhere than the module needed `k` up to 88.1,
182.9, 22.3, 20.6 and 6.9 (`(|err| - 2^-8 |y|) / max(|baseline err|, row RMS)`); twice that passes 8 for all five. Each
floor is at least 3 dB below the least accurate correct implementation over every scored draw and 1905 fresh draws, the
module (33.65, 32.92, 33.00, 37.41 and 36.71 dB in that order; flash-style kernels with float32 logits, `D` taken three
ways, and float32 throughout read higher). A pipeline that keeps the values in float32 but takes `D` from the bfloat16
output is left out: where a row's mass sits on one ordinary key (self heads at short lengths) its `D` carries the
output's rounding while `dP` does not, and on one fresh 1 x 1045 draw it read 27.11 and 28.33 dB in the first two
outputs.
