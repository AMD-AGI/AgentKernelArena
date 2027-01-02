# Sparse MLA attention block with softmax scaling of Mistral Large 4, forward (bf16, hidden 6144, 64 heads, latent 512, 64 + 64 / 128, top 2048)

## Census origin

- Subset `model`; model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`); phase train; direction forward.
- Block: `MistralLarge4TextAttention` (`model.layers.*.self_attn`,
  `src/transformers/models/mistral_large4/modeling_mistral_large4.py` lines 330-495 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 54 layers with rotary embedding and their own latent (26 run
  their own indexer, 28 reuse the previous one's selection). The Census v2 training inventory (MI355X, 1 x 4093
  tokens) gives them 14.8% of the training floor: 5.4% the indexer (no backward), whose selection is `topk_indices`
  (split at lines 448-460), 9.4% the rest, 66% of it backward.
- Configuration: as in the title, no `q_lora_rank`, no bias, YaRN rope (`rope_theta` 1e4, `factor` 2048, 512
  original positions, `beta_fast` 32, `beta_slow` 1, no `mscale_all_dim`: scale `128^-0.5`), interleaved rotation,
  softmax scaling of the query (`MistralLarge4TextSoftmaxScaling`), `rms_norm_eps` 1e-5.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                                        [seq_len, 64, 64 nope | 64 rot]
[c | k_rot] = hidden_states @ kv_a_proj_with_mqa_weight^T                  [seq_len, 512 | 64]
[k_nope | v] = rms(c; kv_a_layernorm_weight) @ kv_b_proj_weight^T           [seq_len, 64, 64 | 128]
rms(x; w) = w * x * rsqrt(mean(x^2) + 1e-5)
rot(x)[i] = x[2i] cos[t, i] - x[2i+1] sin[t, i];  rot(x)[32 + i] = x[2i+1] cos[t, i] + x[2i] sin[t, i]   (i < 32)
f[s, h] = softmax_scaling_scale[h] * log(s + 1) + softmax_scaling_bias[h]
a[s, h] = softmax_t(128^-0.5 f[s, h] [q_nope | rot(q_rot)][s, h] . [k_nope[t, h] | rot(k_rot)[t]],  t in topk_indices[s], t <= s) . v[:, h]
out = [a of the 64 heads] @ o_proj_weight^T                                [seq_len, 6144]
```

`f` multiplies the whole query `[q_nope | rot(q_rot)]` of head `h` at position `s` of its sequence, after the
rotation; keys and values do not get it. Inputs: `hidden_states` `[batch, seq_len, 6144]`; `cos`, `sin`
`[seq_len, 64]` (the YaRN tables, columns 32-63 repeating 0-31, shared by the batch); `topk_indices` int32
`[batch, seq_len, min(2048, seq_len)]`, row `s` listing distinct positions in any order: for `s >= 2048`, 2048
positions `t <= s` (0, `s` and its neighbours not always among them); for `s < 2048`, 0 .. min(2048, seq_len) - 1
(those after `s` masked). Weights (`nn.Linear` layout): `q_proj_weight` `[8192, 6144]`, `softmax_scaling_scale`,
`softmax_scaling_bias` `[64]`, `kv_a_proj_with_mqa_weight` `[576, 6144]`, `kv_a_layernorm_weight` `[512]`,
`kv_b_proj_weight` `[12288, 512]`, `o_proj_weight` `[6144, 8192]`. Output `out` `[batch, seq_len, 6144]`. All
bfloat16 but the indices, nothing mutated; the epsilon and the softmax scale are constants. How a kernel computes the
function is free.

## Reference

`reference.py` follows `MistralLarge4TextAttention.forward` (lines 398-495 of the file and commit above) and computes
each sequence in float64: the projections, the RMS norm (epsilon 1e-5, then the weight), the interleaved rotation with
the given tables, the factor `f` on the query, the attention over the listed keys `t <= s` (`exp(x - max) / sum`) and
the output projection. Check: the pinned module of a RoPE layer with its own latent, given `topk_indices` as
`prev_topk_indices`, in float64 with SDPA attention (its float32 casts promoted), matched it to 2e-8 of the largest
output on the MI355X (both scored draws of 2 x 1026, 1 x 2049 and 1 x 4097; the float64 `torch.softmax` it calls errs
by about that on rows over 1024 keys), and in bfloat16 gave the baseline's output bitwise;
`MistralLarge4TextRotaryEmbedding`'s tables equal `cos` and `sin` bitwise.

## Baseline

`baseline/kernel.py` ports `MistralLarge4TextAttention.forward` on its training path with the default SDPA attention
and the helpers it calls (`MistralLarge4RMSNorm`, `MistralLarge4TextSoftmaxScaling`, `apply_rotary_pos_emb_interleave`,
`expand_kv`, `sdpa_attention_forward`), the index mask scattered from `topk_indices` and combined with the causal mask
as the module does. No production kernel computes this training block from a given selection, so **the score is the
speedup over this PyTorch port.** It rounds where the module does: bfloat16 projections and rotation, the norm in
float32 rounded before the weight, the factor in bfloat16 (`log(s + 1)`, `scale * log` and `+ bias` each rounded) and
the scaled query rounded; `scaled_dot_product_attention` scores every key under a `[seq_len, seq_len]` boolean mask.
Three runs of every case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, median of 3 runs, MI355X):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 8192 | 8 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.270 | 0.392 | 1.19 | 4.08 | 3.16 | 9.37 | 36.7 | 72.8 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 58 cases. Eight timed cases: 1 x 128, 4 x
128, 1 x 2048, 4 x 2048, the inventory point 1 x 4093, 1 x 8192, 4 x 8192 and 8 x 8192 (65536 tokens, the model's
per-device training micro-batch). Correctness-only cases cover lengths 1 to 3 past multiples of 512 to 4096, alone and
in batches; last 64-, 128- and 256-row tiles of 1 to 3, 17 to 63 or all but one rows; odd multiples (three or more) of
every power of two from 64 to 2048, per sequence and in the token count; odd batches; every residue of the token count
modulo 32, and modulo 4 in each power-of-two range from 128. Queries below 2048 attend all `s + 1` causal keys,
leaving 1 to 127 in a last 64- or 128-entry tile of their lists.

## Inputs

All drawn by `inputs.py`.

- `cos`, `sin`: `MistralLarge4TextRotaryEmbedding`'s tables (float32, built on the GPU from inverse frequencies built on
  the CPU, its learned `alpha` at its initial 0, rounded to bfloat16).
- `hidden_states`: normal with channel scales `exp(0.25 z)`, 4 outlier channels at 8 times the median scale on 1 in 32
  tokens, a shared component of norm 3 and a local part (64 channels carrying a causal moving average over 4 tokens).
  Special tokens lie along their own directions (norm `0.9 sqrt(6144)`): the sink at position 0 and a top and a second
  marker, in the first sequence in its second half past the largest power of two from 64 below `L - 2`, in the others
  in the first half.
- Weights: normal with standard deviations `1.5 / sqrt(6144)` times `exp(0.2 z)` per head (`q_proj`), `6144^-0.5`,
  `512^-0.5` and `8192^-0.5`; the norm weight `exp(0.3 z)`. `softmax_scaling_scale` is uniform on [-0.04, 0.2] and
  `softmax_scaling_bias` on [0.6, 1.4] per head (initialized to 0 and 1): `f` runs from 0.6-1.4 at position 0 to
  0.24-3.2 at 8191. Only this domain is tested.
- Heads: in 4 sink heads every query's logit for the sink is uniform on [6, 10] per head before `f`; in 4 marker
  heads about 112 for the top marker and 103.5 for the second at position `3 L / 4` (in proportion to `f` elsewhere)
  and about -90 for the sink in row 0; in 4 local heads about 8 for the token itself and 3/4, 1/2 and 1/4 of that for
  the previous three before `f`; the other 52 add a term uniform on [-2, 4] to the sink's. The sink's and the top
  marker's values are a tenth of an ordinary one in the heads that single them out.
- `topk_indices`: rows `s < 2048` list 0 .. min(2048, L) - 1 ascending, shuffled where `s mod 3 = 2`. Rows `s >= 2048`
  hold 2048 keys `t <= s` sampled without replacement in proportion to the block's dense attention weight averaged over
  the heads (float64, Gumbel top-k), the sink, `s` and the markers forced in unless the row's kind leaves them out (40%
  keep all, 20% leave out the sink, 20% `s` and its three predecessors, 20% the markers); each row shuffled.
- Logits (float64, listed causal keys, every scored draw): each sequence's largest is 113-137, in a marker head (never
  the sink's); in up to 4.4% of the (row, head) pairs the largest passes 88.7, where float32 `exp` overflows, the top
  key then holding at least 0.978 of the row's weight.

## Comparison

`out` uses `tolerance` with `atol` 0.06, `rtol` 0 and no violations (each element within `0.06 + 2^-8 |y|` of the
reference `y`) instead of the default `baseline_relative`, whose `k = 2` limit correct implementations rounding
elsewhere than the port (flash-style cores with bfloat16 probabilities, the absorbed form folding `kv_b_proj_weight`
into the queries and the attention output, a float32 core, the factor in float32 or on the logits) exceed on every
scored draw, by up to 6.5 times the port's error. Both rules hold: with any one token row of the baseline's output
zeroed or scaled by 0.8, that row exceeds the bound on every scored draw (its largest `|err| - 2^-8 |y|` is at least
0.621 or 0.121), and the baseline and those implementations stay within it (largest `|err| - 2^-8 |y|` 0.0337 on the
scored draws and 0.0335 on 305 fresh ones, at most 0.56 of the bound). Transformers' eager attention, rounding the
logits to bfloat16 before the softmax, is not held to it: it needs up to 0.074, exceeding the bound on 3 of the 116
scored draws (8 x 8192 on the first seed, 8 x 7939 and 3 x 7967 on the second).
