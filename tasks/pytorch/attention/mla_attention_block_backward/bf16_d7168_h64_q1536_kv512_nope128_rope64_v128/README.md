# Multi-head latent attention block of Kimi K2 and Kimi K2.5, backward (bf16, 64 heads, q_lora 1536, kv_lora 512, 128 + 64 / 128)

## Census origin

- Subset `model`, phase `train`, direction `backward` (the block's vector-Jacobian product). Models `kimi_k2`
  (`moonshotai/Kimi-K2-Instruct` at `fd1984e2b7a3350dbf7305fe73a4ede25c14de50`) and `kimi_k2_5` (`moonshotai/Kimi-K2.5`
  at `4d01dfe0332d63057c186e0b262165819efb6611`, its `text_config`), `DeepseekV3ForCausalLM` language models with the
  dimensions below and `rope_theta` 50000 with YaRN over 4096 original positions (`mscale` = `mscale_all_dim` = 1):
  factor 32, `beta_fast` 1, `beta_slow` 1 (Kimi K2), factor 64, `beta_fast` 32, `beta_slow` 1 (Kimi K2.5). In this
  block they differ only in the softmax scale and the rotary tables. Both latent norms keep `DeepseekV3RMSNorm`'s
  default epsilon, 1e-6.
- Block `DeepseekV3Attention` (`src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines 349-483 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in all 61 decoder layers, with the default
  `sdpa` attention. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these blocks 12.2% of each
  model's training floor, 70% of it in the backward.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions `0 .. seq_len - 1`):

```text
q = RMSNorm(x @ q_a_proj_weight^T; q_a_layernorm_weight) @ q_b_proj_weight^T    64 heads of [q_nope 128 | q_rot 64]
[c 512 | k_rot 64] = x @ kv_a_proj_with_mqa_weight^T;  c = RMSNorm(c; kv_a_layernorm_weight)
[k_nope 128 | v 128] = c @ kv_b_proj_weight^T                                    per head; one k_rot for every head
q_rot, k_rot rotated in interleaved pairs by cos, sin (rotated evens first, then odds)
o = softmax(softmax_scale * [q_nope | q_rot] . [k_nope | k_rot]^T over keys s <= t) @ v
out = [o of the 64 heads] @ o_proj_weight^T                                      [batch, seq_len, 7168]
```

Inputs: `hidden_states` `[batch, seq_len, 7168]`; `cos`, `sin` `[seq_len, 64]` (columns 32-63 repeat 0-31); the seven
weights in `nn.Linear` layout `[out, in]`; the float32 scalar `softmax_scale`; `grad_out` `[batch, seq_len, 7168]`.
Outputs: the gradients of `sum(out * grad_out)` with respect to `hidden_states` and the seven weights, `grad_<name>` in
each tensor's shape (weight gradients summed over the batch). Every tensor is bfloat16; nothing is mutated, and nothing
the forward saved is given. RMSNorm is `w * bf16(x / sqrt(mean(x^2) + 1e-6))`.
`softmax_scale` takes three values, each rounded to float32: Kimi K2's `192^-0.5 (0.1 ln 32 + 1)^2` (the default),
Kimi K2.5's `192^-0.5 (0.1 ln 64 + 1)^2` and `192^-0.5` (the module's scale without YaRN's mscale, which neither
model uses, so that a kernel reads the input); the domain is these three values (`inputs.py` refuses any other), and
the batch holds at most 32768 tokens.

## Reference

`reference.py` runs `torch.autograd.grad` through `DeepseekV3Attention.forward` in float64, one sequence at a time
(the attention of each eight heads recomputed in the backward, its softmax written out as `exp(x - max) / sum`), the
weight gradients summed over the sequences in float64; nothing is rounded. Check: the pinned `DeepseekV3Attention`,
built from each model's configuration, run on the CPU in float64 (its norms' float32 casts promoted) with
`self.scaling` set to the input and differentiated with `torch.autograd.grad`, matched all eight gradients within
3.5e-15 of each gradient's largest element on six draws from 1 x 128 to 7 x 323, every scale among them.

## Baseline

`baseline/kernel.py` ports `DeepseekV3Attention.forward` (lines 427-483) with its helpers and
`sdpa_attention_forward` (sources, lines and changes in `task.yaml`) up to the output projection's input, writes that
projection's gradients as autograd computes them for `F.linear`, and takes the rest of the backward with
`torch.autograd.grad`, rounding where the module rounds. It recomputes what the module's backward needs (the
projections, norms, rotation and attention output), not the block's output. No production kernel computes this block's
backward with its projections and norms, so the port is the baseline: **the score is the speedup over this PyTorch
port.** Four runs of every case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 4 x 2048 | 1 x 8192 | 16 x 2048 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.853 | 1.97 | 8.41 | 22.1 | 30.4 | 56.3 | 119 | 217 |

## Workloads

`batch` 1-16 sequences of `seq_len` 128-8192 tokens, at most 32768 tokens in all (a realistic per-device training
micro-batch, 4 x 8192; `inputs.py` refuses larger calls). Eight performance cases run from 128 to 32768 tokens: 1 x 128,
8 x 128, 1 x 2048, the inventory point 1 x 4093, 4 x 2048, 1 x 8192, and 32768 tokens two ways (16 x 2048, 4 x 8192,
the largest timed and checked size). The correctness-only cases cover every residue of the length modulo 16 and of the
token count modulo 32, every residue modulo 4 and a last 128-row tile of 1-3, 17-32, 33-63, 65-96 and 97-127 rows in
each power-of-two bucket of the token count and of the length, lengths 1 to 7 past multiples of 512 to 4096, lengths
that are odd multiples of 64 to 2048, last 64-, 128- and 256-row tiles of 1 to 255 rows at lengths 7937 to 8191, odd
batches, 3 x 6837 (31 tokens past a multiple of 2048), 1 x 5792 and 1 x 5793 (either side of 2^31 logits), each
`softmax_scale` value in every power-of-two bucket of the token count, and two `_hardtail` cases (Inputs), 7 x 4681
(32767 tokens, 255 past a multiple of 256) and 16 x 2047 (sequences 255 past a multiple of 256).

## Inputs

All drawn by `inputs.py`. The checkpoints' licenses keep their weights out of the Census, so scales are synthetic: the
projections are normal with standard deviation 0.02 (the configurations' `initializer_range`), apart from the
structure below; the norm weights are `m exp(0.3 z)` with medians 0.6 (`q_a_layernorm`) and 1.6 (`kv_a_layernorm`).

- `cos`, `sin`: `DeepseekV3RotaryEmbedding`'s tables (bfloat16): Kimi K2.5's with its scale, Kimi K2's otherwise.
- `hidden_states`: the input RMS norm's output (normal plus 0.7 times a vector every token shares, normalized per token,
  channels scaled by `exp(0.3 z)`, spikes of 16 times the median scale in 4 channels on 1 in 64 tokens). Each sequence
  starts with a BOS token and holds two marker tokens in its second half, past the largest power-of-two block
  `B >= 64` with `B + 3 <= seq_len`; its last token and 1 in 32 tokens after both markers are marker queries.
- Heads, built for the case's scale: in 4 marker heads a marker query's logit is about 205 on the top marker and about
  9 lower on the second; in 8 local heads rotary pairs 0-7 add `A sum cos(d theta)` (A from 9 to 12) for the key at
  distance `d`, so the last keys get gradient from the last queries; in the other 52 heads the BOS token is a sink
  with a logit offset uniform on [-2, 5] ([-2, 2] in the local heads). The sink's and the top marker's values are a
  tenth of a typical value; every BOS key and value has a part of its own.
- `grad_out`, drawn after every other input: normal with standard deviation 2^-20 (a token-mean loss's gradient in
  bfloat16 training without loss scaling) or, where a fair coin drawn after it says so, 2^-8 (a token-sum loss's); on
  the scored draws the largest cases hold both (4 x 8192 and 16 x 2048 the larger, 4 x 8095 and 16 x 2047 the
  smaller). Then a random 1 in 64 of the tokens at positions 1 to `seq_len - 65` of each sequence, BOS and markers
  aside, get zero rows (tokens left out of the loss). In cases whose id ends in `_hardtail` (keyed on that suffix;
  cases added later do not carry it) every sequence's last 256 rows are 32 times larger and its last 8 rows 128 times.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction` 1.5e-5 (3523 elements at 32768
tokens, half a token row) instead of `k = 2` with no violations: implementations that round at other points than the
baseline err as much at other elements. The fraction keeps the row rule: a token row zeroed or scaled by 0.8 fails at
every size (on the scored draws measured, a row scaled by 0.8 exceeds the bound in 4031 or more of its 7168 elements).
Implementations that keep the logits and softmax in float32 (flash-style with `D` from the bfloat16 or float32 output
or as `rowsum(P * dP)`, probabilities and their gradients rounded to bfloat16 for the products or not, norms and
rotation in float32 rounded once, float32 throughout) need at most 1.2e-7 of the elements past `k = 8` (largest
`(|err| - 2^-8 |y|) / max(|baseline err|, row RMS)` 11.05) and reach 0.559 of the bias test's fallback allowance, on
40 scored and 2288 fresh draws; with their errors doubled they would need up to 1.03e-4, which would admit such a row.

The weight gradients use `sqnr` against the reference rounded to bfloat16, with `min_db` 31.0
(`grad_q_a_proj_weight`), 32.4 (`grad_q_a_layernorm_weight`), 35.9 (`grad_q_b_proj_weight`), 41.2
(`grad_kv_a_proj_with_mqa_weight`), 41.5 (`grad_kv_a_layernorm_weight`), 42.7 (`grad_kv_b_proj_weight`) and 37.0
(`grad_o_proj_weight`): each sums every token's terms, so its error at an element is an independent sample for each
implementation, not a multiple of the baseline's. Each floor is at least 3 dB below the least accurate of those
implementations and the baseline over the same draws (lowest SQNRs 34.02, 35.42, 38.94, 44.26, 44.59, 45.76 and 40.03
dB in that order). The `_hardtail` cases make a dropped last partial block of the batch's or of each sequence's tokens
show in every weight gradient.
