# Sparse MLA attention block of GLM-5.2, forward (bf16, hidden 6144, 64 heads, latents 2048 / 512, 192 + 64 / 256, top 2048)

## Census origin

- Subset `model`; model `glm_5_2` (`zai-org/GLM-5.2` at revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc`); phase
  train; direction forward.
- Block: `GlmMoeDsaAttention` (`model.layers.*.self_attn`, `src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py`
  lines 298-452 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in all 78 layers; 21
  run their own indexer, 57 reuse the previous one's selection. The Census v2 training inventory (MI355X, 1 x 4093
  tokens) gives the blocks 28.7% of the training floor: the indexer 4.7% (no backward), its selection being this task's
  `topk_indices` (the split is at lines 405-418), and the rest 24.0%, 69% of it in the backward.
- Configuration: `hidden_size` 6144, `num_attention_heads` 64 (`num_key_value_heads` 64), `q_lora_rank` 2048,
  `kv_lora_rank` 512, `qk_nope_head_dim` 192, `qk_rope_head_dim` 64, `v_head_dim` 256, `index_topk` 2048,
  `attention_bias` false, default rope with `rope_theta` 8e6 (no YaRN: scale `256^-0.5`), interleaved rotation; the
  latent norms keep `GlmMoeDsaRMSNorm`'s epsilon 1e-6.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = rms(hidden_states @ q_a_proj_weight^T; q_a_layernorm_weight) @ q_b_proj_weight^T     [seq_len, 64, 192 nope | 64 rot]
[c | k_rot] = hidden_states @ kv_a_proj_with_mqa_weight^T                              [seq_len, 512 | 64]
[k_nope | v] = rms(c; kv_a_layernorm_weight) @ kv_b_proj_weight^T                       [seq_len, 64, 192 | 256]
rms(x; w) = w * x * rsqrt(mean(x^2) + 1e-6)
rot(x)[i] = x[2i] cos[t, i] - x[2i+1] sin[t, i];  rot(x)[32 + i] = x[2i+1] cos[t, i] + x[2i] sin[t, i]   (i < 32)
a[s, h] = softmax_t(0.0625 [q_nope | rot(q_rot)][s, h] . [k_nope[t, h] | rot(k_rot)[t]],  t in topk_indices[s], t <= s) . v[:, h]
out = [a of the 64 heads] @ o_proj_weight^T                                             [seq_len, 6144]
```

Inputs: `hidden_states` `[batch, seq_len, 6144]`; `cos`, `sin` `[seq_len, 64]` (the model's rotary tables, columns
32-63 repeating 0-31, shared by the batch); `topk_indices` int32 `[batch, seq_len, min(2048, seq_len)]`, row `s` listing
distinct positions in any order: for `s >= 2048`, 2048 positions `t <= s` (position 0, `s` and its neighbours not
always among them); for `s < 2048`, every position 0 .. min(2048, seq_len) - 1 (those after `s` are masked). Weights in
`nn.Linear` layout: `q_a_proj_weight` `[2048, 6144]`, `q_a_layernorm_weight` `[2048]`, `q_b_proj_weight`
`[16384, 2048]`, `kv_a_proj_with_mqa_weight` `[576, 6144]`, `kv_a_layernorm_weight` `[512]`, `kv_b_proj_weight`
`[28672, 512]`, `o_proj_weight` `[6144, 16384]`. Output: `out` `[batch, seq_len, 6144]`. All bfloat16 but the indices,
nothing mutated; the epsilon and the softmax scale are constants. How a kernel computes the function is free.

## Reference

`reference.py` follows `GlmMoeDsaAttention.forward` (lines 370-452 of the file and commit above) and computes each
sequence in float64: the projections, both RMS norms (epsilon 1e-6, then the weight), the interleaved rotation with the
given tables, the attention over the listed keys `t <= s` (`exp(x - max) / sum`) and the output projection. Check: the pinned `GlmMoeDsaAttention` as a shared
layer, given `topk_indices` as `prev_topk_indices` and run in float64 with SDPA attention (its norms' float32 casts
promoted), matched it to 6.4e-16 of the largest output on the CPU (1 x 2049) and 1.8e-8 on the MI355X (both scored
draws of 1 x 2049, 2 x 1026 and 1 x 4097); `GlmMoeDsaRotaryEmbedding`'s tables equal `cos` and `sin` bitwise.

## Baseline

`baseline/kernel.py` ports `GlmMoeDsaAttention.forward` on its training path with the default SDPA attention and the
helpers it calls (`GlmMoeDsaRMSNorm`, `apply_rotary_pos_emb_interleave`, `expand_kv`, `sdpa_attention_forward`), the
index mask scattered from `topk_indices` and combined with the causal mask as the module builds them. No production
kernel computes this training block from a given selection, so **the score is the speedup over this PyTorch port.** It
rounds where the module rounds (bfloat16 projections and rotation, each norm in float32 rounded to bfloat16 before the
weight) and runs `scaled_dot_product_attention` with a `[seq_len, seq_len]` boolean mask, scoring every key. Four runs
of every case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 8192 | 8 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.308 | 0.476 | 2.23 | 7.70 | 6.38 | 14.3 | 56.9 | 114 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 44 cases. Eight performance cases run from
128 to 65536 tokens: 1 x 128, 4 x 128, 1 x 2048, 4 x 2048, the inventory point 1 x 4093, 1 x 8192, 4 x 8192 and 8 x 8192
(both axes at their maximum, the largest timed and checked case: 65536 tokens is the model's per-device training
micro-batch, which sets the size). Correctness-only cases cover lengths 1 to 3 past multiples of 512 to 4096, alone
and in batches; last 64-, 128- and 256-row tiles of 1 to 3, 17 to 63 or all but one rows; odd multiples (three or more)
of every power of two from 64 to 2048, per sequence and in the token count; odd batches; and token counts at 20
residues modulo 32. Queries below 2048 attend all `s + 1` causal keys, leaving 1 to 127 in a last 64- or 128-entry
tile of their lists.

## Inputs

All drawn by `inputs.py`.

- `cos`, `sin`: `GlmMoeDsaRotaryEmbedding`'s tables (float32, built on the CPU, rounded to bfloat16).
- `hidden_states`: the input norm's output. Normal with channel scales `exp(0.25 z)`, 4 outlier channels spiking to 8
  times the median scale on 1 in 32 tokens, a shared component of norm 3 and a local part (64 channels carrying a
  causal moving average over 4 tokens). Special tokens lie along their own directions (norm `0.9 sqrt(6144)`): the
  sink at position 0 and a top and a second marker, in the first sequence in its second half past the largest power of
  two from 64 below `L - 2`, in the others among the first half.
- Weights: normal with standard deviations `6144^-0.5`, `1.5 / sqrt(2048)` times `exp(0.2 z)` per head (`q_b_proj`),
  `512^-0.5` and `16384^-0.5`; norm weights `exp(0.3 z)`. Latent channels carry the query bias, the sink, the markers
  and the local part.
- Heads: in 4 sink heads every query's logit for the sink is uniform on [6, 10] per head; in 4 marker heads it is about
  112 for the top marker, 103.5 for the second and -90 for the sink; in 4 local heads a token's logit for itself is
  about 8 and for the previous three about 3/4, 1/2 and 1/4 of that; the other 52 heads add a term uniform on [-2, 4]
  to the sink's logit. The sink's and the top marker's values are a tenth of an ordinary one in the heads that single
  them out.
- `topk_indices` stands in for the trained indexer. Rows `s < 2048` list positions 0 .. min(2048, L) - 1 ascending,
  shuffled in rows with `s mod 3 = 2`. Rows `s >= 2048` hold 2048 keys `t <= s` sampled without replacement in
  proportion to the block's dense attention weight averaged over the heads (float64, Gumbel top-k), with the sink, `s`
  and the markers forced in unless the row's kind leaves them out: of these rows 40% keep all, 20% leave out the sink,
  20% `s` and its three predecessors and 20% the markers; each row shuffled.
- Logits (float64, listed causal keys, every scored draw): a sequence's largest is 114.5 to 121.8, never on the
  sink; 0.005% to 5.3% of its (head, query) rows peak past 88.7 (where `exp` overflows float32), often with a second key
  past it, and put at least 0.998 of their mass on the top key; the other rows peak at most at 19.9.

## Comparison

`out` uses `tolerance` with `atol` 0.05, `rtol` 0 and no violations (each element within `0.05 + 2^-8 |y|` of the
reference `y`) instead of the default `baseline_relative`: correct implementations that round elsewhere than the port
(a flash-style core with bfloat16 probabilities, the absorbed form that folds `kv_b_proj_weight` into the queries and
the attention output) exceed that bound's `k = 2` limit on both scored draws of 1 x 2049, 2 x 4099, 1 x 8191 and
3 x 625. Both rules hold: the baseline's output with any one token row zeroed or scaled by 0.8 exceeds the bound in
that row on every scored draw (that row's largest `|err| - 2^-8 |y|` is at least 0.399 or 0.0789), and the baseline
and the implementations tried that keep the logits and the softmax in float32 (flash-style cores with bfloat16
probabilities, the absorbed form, a float32 core) stay within it with their errors doubled: `max(|err| - 2^-8 |y|)` is
at most 0.0206 on the scored draws and 0.0234 on 676 fresh ones.
