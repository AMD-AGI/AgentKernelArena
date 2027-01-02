# Sparse MLA attention block of GLM-5.2, backward (bf16, hidden 6144, 64 heads, latents 2048 / 512, 192 + 64 / 256, top 2048)

## Census origin

- Subset `model`; model `glm_5_2` (`zai-org/GLM-5.2` at revision `cf457fa734ab149ffef225f80893eb38c6ff5cdc`); phase
  train; direction backward.
- Block: `GlmMoeDsaAttention` (`model.layers.*.self_attn`, `src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py`
  lines 298-452 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in all 78 layers; 21
  run their own indexer, 57 reuse the previous one's selection. The Census v2 training inventory (MI355X, 1 x 4093
  tokens) gives the blocks 28.7% of the training floor: the indexer 4.7% (under `no_grad`), its selection being this
  task's `topk_indices`, and the rest 24.0%, 69% of it in the backward computed here.
- Configuration: as in the title, `num_key_value_heads` 64, `attention_bias` false, default rope with `rope_theta` 8e6
  (no YaRN: scale `256^-0.5`), interleaved rotation; the latent norms' epsilon 1e-6.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = rms(hidden_states @ q_a_proj_weight^T; q_a_layernorm_weight) @ q_b_proj_weight^T     [seq_len, 64, 192 nope | 64 rot]
[c | k_rot] = hidden_states @ kv_a_proj_with_mqa_weight^T                              [seq_len, 512 | 64]
[k_nope | v] = rms(c; kv_a_layernorm_weight) @ kv_b_proj_weight^T                       [seq_len, 64, 192 | 256]
rms(x; w) = w * x * rsqrt(mean(x^2) + 1e-6)
rot(x)[i] = x[2i] cos[t, i] - x[2i+1] sin[t, i];  rot(x)[32 + i] = x[2i+1] cos[t, i] + x[2i] sin[t, i]   (i < 32)
a[s, h] = softmax_t(0.0625 [q_nope | rot(q_rot)][s, h] . [k_nope[t, h] | rot(k_rot)[t]],  t in topk_indices[s], t <= s) . v[:, h]
out = [a of the 64 heads] @ o_proj_weight^T                                             [seq_len, 6144]
```

Inputs: `hidden_states` `[batch, seq_len, 6144]`; `cos`, `sin` `[seq_len, 64]` (rotary tables, columns 32-63 repeating
0-31); `topk_indices` int32 `[batch, seq_len, min(2048, seq_len)]`, row `s` listing distinct positions in any order: for
`s >= 2048`, 2048 positions `t <= s` (position 0, `s` and its neighbours not always among them); for `s < 2048`, every
position 0 .. min(2048, seq_len) - 1 (those after `s` are masked); the seven weights in `nn.Linear` layout `[out, in]`;
`grad_out` `[batch, seq_len, 6144]`. Outputs: the gradients of `sum(out * grad_out)` with respect to `hidden_states` and
the seven weights, `grad_hidden_states` and `grad_<weight>`, each in its tensor's shape. All bfloat16 but the indices,
nothing mutated; `cos`, `sin` and `topk_indices` get no gradient, nothing the forward saved is given, and the epsilon
and the softmax scale are constants.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward of `GlmMoeDsaAttention.forward` (lines 370-452 of
the file and commit above): both RMS norms, the interleaved rotation with the given tables, the attention over the
listed keys `t <= s` (`exp(x - max) / sum`) and the output projection, one sequence at a time. Check: the pinned
module's float64 autograd gradients (norms' float32 casts promoted) agree within 1.3e-7 of each gradient's largest
element (MI355X, both scored draws of 1 x 2049, 2 x 1026 and 1 x 4097); its rotary tables equal `cos` and `sin`.

## Baseline

`baseline/kernel.py` ports `GlmMoeDsaAttention.forward` on its training path with the default SDPA attention and the
helpers it calls (`GlmMoeDsaRMSNorm`, `apply_rotary_pos_emb_interleave`, `expand_kv`, `sdpa_attention_forward`), the
index mask scattered from `topk_indices` and combined with the causal mask as the module builds them, up to
`o_proj`'s input; `run()` takes `o_proj`'s two gradient products directly and the rest with `torch.autograd.grad`,
rounding where the module and autograd round and scoring every key. No production kernel computes this training
block's backward from a given selection, so **the score is the speedup over this PyTorch port.** Four runs of every
case's draws are bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 8192 | 8 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 1.01 | 1.52 | 9.00 | 32.7 | 23.4 | 69.2 | 272 | 549 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 46 cases. Eight timed cases: 1 x 128, 4 x
128, 1 x 2048, 4 x 2048, the inventory point 1 x 4093, 1 x 8192, 4 x 8192 and 8 x 8192 (the largest case: 65536 tokens,
the model's per-device training micro-batch). Correctness-only cases cover lengths 1 to 3 past multiples of 512 to 4096,
alone and in batches; last 64-, 128- and 256-row tiles of 1 to 3, 17 to 63 or all but one rows; odd multiples (three or
more) of every power of two from 64 to 2048, per sequence and in the token count; odd batches; token counts at 20
residues modulo 32, and 4095 and 8191. Queries below 2048 leave 1 to 127 of their `s + 1` keys in a last 64- or
128-entry tile.

## Inputs

All drawn by `inputs.py`.

- `cos`, `sin`: `GlmMoeDsaRotaryEmbedding`'s tables (float32, built on the CPU, rounded to bfloat16).
- `hidden_states`: the input norm's output. Normal with channel scales `exp(0.25 z)`, 4 outlier channels spiking to 8
  times the median scale on 1 in 32 tokens, a shared component of norm 3 and a local part (64 channels carrying a
  causal moving average over 4 tokens). Special tokens lie along their own directions (norm `0.9 sqrt(6144)`): the
  sink at position 0 and a top marker followed by a second marker, in the first sequence in its second half past the
  largest power of two from 64 below `L - 2`, in the others among the first half.
- Weights: normal with standard deviations `6144^-0.5`, `1.5 / sqrt(2048)` times `exp(0.2 z)` per head (`q_b_proj`),
  `512^-0.5` and `16384^-0.5`; norm weights `exp(0.3 z)`. Latent channels carry the query bias (about 3 for every
  token, its norm weight 4), the sink, the markers and the local part.
- Heads: in 4 sink heads every query's logit for the sink is uniform on [6, 10] per head; in 4 marker heads it is about
  112 for the top marker, 103.5 for the second and -90 for the sink; in 4 local heads a token's logit for itself is
  about 8 and for the previous three about 3/4, 1/2 and 1/4 of that; the other 52 heads add a term uniform on [-2, 4]
  to the sink's logit. The sink's value is a tenth of an ordinary one in the sink and marker heads, and the top
  marker's value channel is zero in the marker heads (a three hundredth of an ordinary value remains): rows that put
  all their mass on one key (between the markers, the marker heads' row 0) then carry no more of the query-side
  gradients' error than others, as the bias's norm weight of 4 does for `grad_q_a_layernorm_weight`'s.
- `topk_indices` stands in for the trained indexer. Rows `s < 2048` list positions 0 .. min(2048, L) - 1 ascending,
  shuffled in rows with `s mod 3 = 2`. Rows `s >= 2048` hold 2048 keys `t <= s` sampled without replacement in
  proportion to the block's dense attention weight averaged over the heads (float64, Gumbel top-k), with the sink, `s`
  and the markers forced in unless the row's kind leaves them out: of these rows 40% keep all, 20% leave out the sink,
  20% `s` and its three predecessors and 20% the markers; each row shuffled.
- `grad_out`: normal times `2^-20` (a token-mean loss in bfloat16 without loss scaling) or `2^-8` (a token-sum loss),
  by a coin per draw, drawn last.
- Logits (float64, listed causal keys, every scored draw): a sequence's largest is 115.2 to 122.2, never on the sink;
  0.005% to 5.3% of its (head, query) rows peak past 88.7 and put at least 0.998 of their mass on the top key; the
  other rows peak at most at 22.9.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction` 1.25e-5 (0.8 of a token row at
65536 tokens), not `k = 2` without violations: implementations rounding elsewhere than the baseline err as much at other
elements. Flash-style implementations (float32 logits and softmax; `D` from the float32 or bfloat16 output or as
`rowsum(P * dP)`; `P` and `dS` in bfloat16 or float32; float32 values, norms or rotation; the absorbed form) and the
eager module need at most 6.1e-6 of the elements past `k = 8` (largest multiple of the bound 1.92) and reach 0.65 of the
bias test's limit, on 92 scored and 1599 fresh draws. It is kept over `sqnr`, which no zeroed or 0.8-scaled token row in
65536 could fail, while this bound counts at least 4601 of a zeroed row's 6144 elements and 687 of a scaled one's on
both scored draws of 8 x 8192, 8 x 7939, 4 x 8192, 1 x 8192 and 1 x 128.

The weight gradients use `sqnr` against the reference rounded to bfloat16, with `min_db` 33 (`grad_q_a_proj_weight`,
`grad_q_a_layernorm_weight`), 34 (`grad_q_b_proj_weight`), 33.5 (`grad_kv_a_proj_with_mqa_weight`,
`grad_kv_a_layernorm_weight`), 36.5 (`grad_kv_b_proj_weight`) and 35.5 (`grad_o_proj_weight`): each sums every token's
terms, so its error is not a multiple of the baseline's, and the latent norms' weights take `D`'s mean error. Each floor
is at least 3.2 dB below the least accurate of those implementations and the baseline over the same draws (lowest SQNRs
36.6, 36.5, 37.5, 37.1, 36.7, 39.7 and 39.1 dB in that order) and above the 29.5-31.1 dB that a uniform 3% scale error
of one gradient gives.
