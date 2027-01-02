# Multi-head latent attention block of Kimi K2 and Kimi K2.5, forward (bf16, 64 heads, q_lora 1536, kv_lora 512, 128 + 64 / 128)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `kimi_k2` (`moonshotai/Kimi-K2-Instruct` at
  `fd1984e2b7a3350dbf7305fe73a4ede25c14de50`) and `kimi_k2_5` (`moonshotai/Kimi-K2.5` at
  `4d01dfe0332d63057c186e0b262165819efb6611`, its `text_config`), `DeepseekV3ForCausalLM` language models with the
  dimensions below and `rope_theta` 50000 with YaRN over 4096 original positions (`mscale` = `mscale_all_dim` = 1):
  factor 32, `beta_fast` 1, `beta_slow` 1 (Kimi K2), factor 64, `beta_fast` 32, `beta_slow` 1 (Kimi K2.5). In this
  block they differ only in the softmax scale and the rotary tables. Both latent norms keep `DeepseekV3RMSNorm`'s
  default epsilon, 1e-6.
- Block `DeepseekV3Attention` (`src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines 349-483 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in all 61 decoder layers, with the default
  `sdpa` attention. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these blocks 12.2% of each
  model's training floor, 70% of it in the backward.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions `0 .. seq_len - 1`):

```text
q = RMSNorm(x @ q_a_proj_weight^T; q_a_layernorm_weight) @ q_b_proj_weight^T    64 heads of [q_nope 128 | q_rot 64]
[c 512 | k_rot 64] = x @ kv_a_proj_with_mqa_weight^T;  c = RMSNorm(c; kv_a_layernorm_weight)
[k_nope 128 | v 128] = c @ kv_b_proj_weight^T                                    per head; one k_rot for every head
q_rot, k_rot rotated in interleaved pairs by cos, sin (rotated evens first, then odds)
o = softmax(softmax_scale * [q_nope | q_rot] . [k_nope | k_rot]^T over keys s <= t) @ v
out = [o of the 64 heads] @ o_proj_weight^T                                      [batch, seq_len, 7168]
```

Inputs: `hidden_states` `[batch, seq_len, 7168]`; `cos`, `sin` `[seq_len, 64]` (columns 32-63 repeat 0-31); the seven
weights in `nn.Linear` layout `[out, in]` (64 heads, `q_lora_rank` 1536, `kv_lora_rank` 512, head widths 128 + 64 and
128); the float32 scalar `softmax_scale`. RMSNorm is `w * bf16(x / sqrt(mean(x^2) + 1e-6))`. Output `out`. Every tensor
is bfloat16; nothing is mutated. `softmax_scale`
takes three values, each rounded to float32: Kimi K2's `192^-0.5 (0.1 ln 32 + 1)^2` (the default), Kimi K2.5's
`192^-0.5 (0.1 ln 64 + 1)^2` and `192^-0.5` (the module's scale without YaRN's mscale, which neither model uses, so
that a kernel reads the input); the domain is these three values (`inputs.py` refuses any other), and the batch holds
at most 32768 tokens. How a kernel computes the function is free (fused projections, flash attention, absorbed MLA
over the 512-wide latent).

## Reference

`reference.py` computes `DeepseekV3Attention.forward` in float64 from the bfloat16 inputs: both norms, the rotation
with the given tables, causal softmax attention written out as `exp(x - max) / sum`, one sequence and eight heads at a
time, and the output projection; nothing is rounded. Check: the pinned `DeepseekV3Attention`, built from each
model's configuration and run on the CPU in float64 (its norms' float32 casts promoted) with `self.scaling` set to the
input, matched it within 2.3e-15 of the largest output on seven draws from 1 x 128 to 1 x 1025, every scale among them;
with the module's own float64 scale they differ by the input's float32 rounding (up to 2.8e-8).

## Baseline

`baseline/kernel.py` ports `DeepseekV3Attention.forward` (lines 427-483) with `expand_kv`, `DeepseekV3RMSNorm` and
`apply_rotary_pos_emb_interleave` on the training path, and `sdpa_attention_forward` as the model calls it (causal
`scaled_dot_product_attention`); sources, lines and changes are in `task.yaml`. It rounds where the module rounds:
bfloat16 projections, norms, rotation, attention output and `out`. No production kernel computes this block with its
projections and norms, so the port is the baseline: **the score is the speedup over this PyTorch port.** Four runs of
every case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 4 x 2048 | 1 x 8192 | 16 x 2048 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.255 | 0.582 | 1.87 | 4.92 | 6.34 | 13.7 | 24.3 | 51.7 |

## Workloads

`batch` 1-16 sequences of `seq_len` 128-8192 tokens, at most 32768 tokens in all (a realistic per-device training
micro-batch, 4 x 8192; `inputs.py` refuses larger calls). Eight performance cases run from 128 to 32768 tokens: 1 x 128,
8 x 128, 1 x 2048, the inventory point 1 x 4093, 4 x 2048, 1 x 8192, and 32768 tokens two ways (16 x 2048, 4 x 8192,
the largest timed and checked size). The correctness-only cases cover every residue of the length modulo 16 and of the
token count modulo 32, every residue modulo 4 and a last 128-row tile of 1-3, 17-32, 33-63, 65-96 and 97-127 rows in
each power-of-two bucket of the token count (128 to 32768) and of the length, lengths 1 to 7 past multiples of 512,
1024, 2048 and 4096 (513 to 6145, alone and in batches of up to 13), lengths that are odd multiples of 64 to 2048 (192
to 6144, alone and in batches), last 64-, 128- and 256-row tiles of 1 to 255 rows at lengths 7937 to 8191, odd batches
(13 x 1025, 15 x 135), 31 tokens past a multiple of 2048 above 16384 tokens (3 x 6837), and one sequence on either side
of 2^31 logits (1 x 5792, 1 x 5793). Each `softmax_scale` value appears in every power-of-two bucket of the token count,
with one and several sequences, short and long.

## Inputs

All drawn by `inputs.py`. The checkpoints' licenses keep their weights out of the Census, so scales are synthetic: the
projections are normal with standard deviation 0.02 (the configurations' `initializer_range`), apart from the
structure below; the norm weights are `m exp(0.3 z)` with medians 0.6 (`q_a_layernorm`) and 1.6 (`kv_a_layernorm`).

- `cos`, `sin`: `DeepseekV3RotaryEmbedding`'s tables (float32, rounded to bfloat16): Kimi K2.5's with its scale,
  Kimi K2's with the other two.
- `hidden_states`: the input RMS norm's output: normal plus 0.7 times a vector every token shares, normalized per
  token, channels scaled by `exp(0.3 z)`; 4 channels carry spikes of 16 times the median scale on 1 in 64 tokens. Each
  sequence starts with a BOS token (a large component of its own) and holds two marker tokens at distinct positions in
  its second half, past the largest power-of-two block `B >= 64` with `B + 3 <= seq_len`; its last token and 1 in 32
  tokens after both markers are marker queries.
- Heads, built for the case's scale: in 4 marker heads a marker query's logit is about 205 on the top marker and about
  9 lower on the second; in 8 local heads rotary pairs 0-7 add `A sum cos(d theta)` (A from 9 to 12) for the key at
  distance `d`, so each query reads its own and the previous keys and the last queries read the last keys; in the
  other 52 heads the BOS token is a sink with a logit offset uniform on [-2, 8] ([-2, 2] in the local heads). The sink's
  and the top marker's values are a tenth of a typical value; every BOS key and value has a part of its own.
- On the scored draws (float64 logits from the inputs, every query row of every head): the largest logit per draw is
  205.01 to 215.52, in a marker head; 0.0010% to 0.149% of the (head, query) rows have a maximum past 88.7 (where `exp`
  overflows float32), all in the 4 marker heads, each with its next logit at least 8.1 lower; every other row's maximum
  is at most 23.4, and the lowest row maximum per draw is -9.33 to -1.79, so the rows' maxima span more than 192 and
  no constant shift keeps every row in range.

## Comparison

`out` uses `tolerance` with `atol` 0.08 and `rtol` 0 (each element within `0.08 + 2^-8 |y|` of the reference)
instead of the default `baseline_relative` with `k = 2`. The baseline rounds the projections, the normalized latents,
the rotated queries and keys, the attention output and `out` to bfloat16 (SQNR 40.29 to 42.76 dB against the reference
rounded to bfloat16 on the scored draws, largest `|err| - 2^-8 |y|` 0.0302). Implementations that round at other points
err as much at other elements, and those that normalize and rotate in float32 and round once exceed the bias test's
fallback allowance at `k = 8` on some draws (1.24 times it on a fresh 1 x 4097 draw), while an SQNR over the whole
output cannot see one wrong token row of a large case. The tolerance has no bias test and keeps the row rule: a zeroed
token row fails wherever its largest element exceeds 0.08, as every row of every scored draw does (the smallest row
maximum is 0.083).

The rule: `atol` is the smallest multiple of 0.01 at which implementations that keep the logits and softmax in float32
stay within the bound with their errors doubled on all 138 scored and 411 fresh draws: flash-style attention
(probabilities rounded to bfloat16 before or after normalization, or kept in float32), absorbed MLA over a float32
latent, a float32 attention output into the output projection, norms and rotation in float32 rounded once, and float32
throughout. Their largest `2 |err| - 2^-8 |y|` is 0.0705 (a fresh 1 x 128 draw). Transformers' eager attention, which
rounds the logits to bfloat16, is not in that set: it passes every draw measured (largest `|err| - 2^-8 |y|` 0.0506)
but not with its errors doubled (up to 0.1046, past 0.08 on 48 of the 549 draws).
