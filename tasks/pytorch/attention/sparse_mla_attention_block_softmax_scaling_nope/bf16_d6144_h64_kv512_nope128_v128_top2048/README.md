# Sparse MLA attention block of Mistral Large 4 with softmax scaling on its NoPE layers, forward (bf16, hidden 6144, 64 heads, latent 512, 128 / 128, top 2048)

## Census origin

- Subset `model`; model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`, `config.json` `text_config`); phase train; direction forward.
- Block: `MistralLarge4TextAttention` (`model.layers.*.self_attn`,
  `src/transformers/models/mistral_large4/modeling_mistral_large4.py` lines 330-495 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) on the nine layers without rotary embedding that compute their own latent
  (3, 7, ..., 35, from `no_rope_layers` and `kv_source_layers`); all nine run their own indexer. The Census v2 training
  inventory (MI355X, 1 x 4093 tokens) gives these nine blocks 3.36% of the training floor: the indexer 1.85% (no
  backward), its selection being this task's `topk_indices` (the split is at lines 448-460), and the rest 1.51%, 66% of
  it in the backward.
- Configuration: `hidden_size` 6144, `num_attention_heads` and `num_key_value_heads` 64, no `q_lora_rank`,
  `kv_lora_rank` 512, `qk_nope_head_dim` and `qk_rope_head_dim` 64 (one 128-channel head without a rotary part on these
  layers), `v_head_dim` 128, `index_topk` 2048, `attention_bias` false, `rms_norm_eps` 1e-5; no `mscale_all_dim`, so the
  softmax scale is `128^-0.5`; `MistralLarge4TextSoftmaxScaling` per head.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                                             [seq_len, 64, 128]
c = hidden_states @ kv_a_proj_with_mqa_weight^T                                 [seq_len, 512]
[k | v] = rms(c; kv_a_layernorm_weight) @ kv_b_proj_weight^T                    [seq_len, 64, 128 | 128]
rms(x; w) = w * x * rsqrt(mean(x^2) + 1e-5)
f[s, h] = softmax_scaling_scale[h] * log(s + 1) + softmax_scaling_bias[h]
a[s, h] = softmax_t(128^-0.5 f[s, h] q[s, h] . k[t, h],  t in topk_indices[s], t <= s) . v[:, h]
out = [a of the 64 heads] @ o_proj_weight^T                                     [seq_len, 6144]
```

Inputs: `hidden_states` `[batch, seq_len, 6144]`; `topk_indices` int32 `[batch, seq_len, min(2048, seq_len)]`, row `s`
listing distinct positions in any order: for `s >= 2048`, 2048 positions `t <= s` (position 0, `s` and its neighbours
not always among them); for `s < 2048`, every position 0 .. min(2048, seq_len) - 1 (those after `s` are masked);
`softmax_scaling_scale` `[64]`, at least -0.05, and `softmax_scaling_bias` `[64]`, at least 0.7 (so `f > 0`). Weights in
`nn.Linear` layout: `q_proj_weight` `[8192, 6144]`, `kv_a_proj_with_mqa_weight` `[512, 6144]`, `kv_a_layernorm_weight`
`[512]`, `kv_b_proj_weight` `[16384, 512]`, `o_proj_weight` `[6144, 8192]`. Output: `out` `[batch, seq_len, 6144]`. All
bfloat16 but the indices, nothing mutated; the epsilon and the softmax scale are constants. How a kernel computes the
function is free.

## Reference

`reference.py` follows `MistralLarge4TextAttention.forward` (lines 398-495 of the file and commit above) on these layers
and computes each sequence in float64: the projections, the latent RMS norm (epsilon 1e-5, then the weight), the softmax
scaling where the module applies it (line 444: each head's whole 128-channel query times `f[s, h]`, before the
attention), the attention over the listed keys `t <= s` (`exp(x - max) / sum`) and the output projection. Check: the
pinned `MistralLarge4TextAttention` of layer 3, given `topk_indices` as `prev_topk_indices` (its indexer set aside) and
the mask `create_causal_mask` builds, run in float64 with SDPA attention (its norm's and softmax scaling's float32 casts
promoted), matched it to 6.4e-15 of the largest output on the CPU (both scored draws of 1 x 128, 2 x 253, 1 x 2051 and 2
x 4099).

## Baseline

`baseline/kernel.py` ports `MistralLarge4TextAttention.forward` on its training path for these layers with the default
SDPA attention and the helpers it calls (`MistralLarge4RMSNorm`, `MistralLarge4TextSoftmaxScaling`, `expand_kv`,
`sdpa_attention_forward`), the index mask scattered from `topk_indices` and combined with the causal mask as the module
builds them; the rotation does not run on these layers. No production kernel computes this training block from a given
selection, so **the score is the speedup over this PyTorch port.** It rounds where the module rounds (bfloat16
projections, the norm in float32 rounded to bfloat16 before the weight, the factor and the scaled query in bfloat16) and
runs `scaled_dot_product_attention` with a `[seq_len, seq_len]` boolean mask, scoring every key. The pinned module in
bfloat16 gives bitwise its output on the draws of the check above, and four runs of every case's draws are bitwise
equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 8192 | 8 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.207 | 0.319 | 1.07 | 3.74 | 2.97 | 8.87 | 35.4 | 70.4 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 49 cases. Eight performance cases run from
128 to 65536 tokens: 1 x 128, 4 x 128, 1 x 2048, 4 x 2048, the inventory point 1 x 4093, 1 x 8192, 4 x 8192 and 8 x 8192
(both axes at their maximum, the largest timed and checked case). Correctness-only cases cover lengths 1 to 3 past
multiples of 512 to 4096, alone and in batches; last 64-, 128- and 256-row tiles of 1 to 3, 4 to 16, 17 to 63 or all but
one rows; odd multiples (three or more) of every power of two from 64 to 2048; odd batches; token counts at every
residue modulo 32 and at every residue modulo 4 in each power-of-two range from 128. Queries below 2048 attend all
`s + 1` causal keys, leaving 1 to 127 in a last 64- or 128-entry tile of their lists.

## Inputs

All drawn by `inputs.py`.

- `hidden_states`: the input norm's output. Normal with channel scales `exp(0.25 z)`, 4 outlier channels spiking to 8
  times the median scale on 1 in 32 tokens, a shared component of norm 3 and a local part (64 channels carrying a causal
  moving average over 4 tokens). Special tokens lie along their own directions (norm `0.9 sqrt(6144)`): the sink at
  position 0 and a top and a second marker, in the first sequence in its second half past the largest power of two from
  64 below `L - 2`, in the others among the first half. Position 1 is a quiet token: its latent's mean square is 0.29 to
  1.25 times the epsilon.
- Weights: normal with standard deviations `1.5 / sqrt(6144)` times `exp(0.2 z)` per head (`q_proj`), `6144^-0.5`,
  `512^-0.5` and `8192^-0.5`; the norm weight `exp(0.3 z)`. Latent channels carry the query bias, the sink, the markers
  and the local part.
- Softmax scaling: `softmax_scaling_scale` uniform on [-0.04, 0.12] and `softmax_scaling_bias` on [0.75, 1.25] per head;
  in the 12 heads below, scale on [0, 0.12] and bias on [1, 1.25].
- Heads: in 4 sink heads every query's logit for the sink is uniform on [6, 10] per head; in 4 marker heads the last
  query's logit is about 112 for the top marker and 103.5 for the second, scaled by the factor's ratio at other queries,
  and the sink's is about -90 at row 0 and falls with the factor; in 4 local heads a token's logit for itself is about 8
  and for the previous three about 3/4, 1/2 and 1/4 of that; the other 52 heads add a term uniform on [-2, 4] to the
  sink's logit. The sink's and the top marker's values are a tenth of an ordinary one in the heads that single them out.
- `topk_indices` stands in for the trained indexer. Rows `s < 2048` list positions 0 .. min(2048, L) - 1 ascending,
  shuffled in rows with `s mod 3 = 2`. Rows `s >= 2048` hold 2048 keys `t <= s` sampled without replacement in
  proportion to the block's dense attention weight averaged over the heads (float64, softmax scaling included, Gumbel
  top-k), with the sink, `s` and the markers forced in unless the row's kind leaves them out: of these rows 40% keep
  all, 20% leave out the sink, 20% `s` and its three predecessors and 20% the markers; each row shuffled.
- Logits (float64, after the factor, listed causal keys, every scored draw): a draw's largest is 112.0 to 113.3, in a
  marker head; its rows' maxima span more than 202 (the lowest about -91); 0.1% to 64% of its queries have a head row
  peaking past 88.7 (where `exp` overflows float32), and some rows' second key is past 88 too, 7.2 to 8.6 below the top.

## Comparison

`out` uses `tolerance` with `atol` 0.1, `rtol` 0 and no violations (each element within `0.1 + 2^-8 |y|` of the
reference `y`) instead of the default `baseline_relative`: correct implementations that round elsewhere than the port
(the factor kept in float32, a flash-style core with bfloat16 probabilities, the absorbed form that folds
`kv_b_proj_weight` into the queries and the attention output) exceed that bound's `k = 2` limit on both scored draws of
1 x 2051, 4 x 2049, 8 x 1026, 2 x 4099, 1 x 8191, 3 x 625 and 5 x 1628. Both rules hold: the baseline's output with its
first, second or last token row zeroed or scaled by 0.8 exceeds the bound in that row on every scored draw (that row's
largest `|err| - 2^-8 |y|` is at least 1.11 or 0.222), and the baseline and the correct implementations tried, the
module's eager attention among them, stay within it with their errors doubled: `max(|err| - 2^-8 |y|)` is at most
0.0474 on the scored draws and 0.0471 on 130 fresh ones (0.0252 and 0.0243 without the eager attention).
