# Sparse MLA attention block of Mistral Large 4 with softmax scaling on its NoPE layers, backward (bf16, hidden 6144, 64 heads, latent 512, 128 / 128, top 2048)

## Census origin

- Subset `model`; model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`, `config.json` `text_config`); phase train; direction backward.
- Block: `MistralLarge4TextAttention` (`model.layers.*.self_attn`; huggingface/transformers
  `e41087b973a6542ad64f341b68ed8991b0318e22`, `src/transformers/models/mistral_large4/modeling_mistral_large4.py` lines
  330-495) on the nine layers without rotary embedding that compute their own latent (3, 7, ..., 35, from
  `no_rope_layers` and `kv_source_layers`), each running its own indexer. The Census v2 training inventory (MI355X, 1 x
  4093 tokens) gives these nine blocks 3.36% of the training floor: the indexer 1.85% (no backward; its selection is
  `topk_indices`, split at lines 448-460) and the rest 1.51%, 66% of it in the backward computed here.
- Configuration: `hidden_size` 6144, `num_attention_heads` and `num_key_value_heads` 64, no `q_lora_rank`,
  `kv_lora_rank` 512, `qk_nope_head_dim` and `qk_rope_head_dim` 64 (one 128-channel head without a rotary part on these
  layers), `v_head_dim` 128, `index_topk` 2048, `attention_bias` false, `rms_norm_eps` 1e-5; no `mscale_all_dim`, so the
  softmax scale is `128^-0.5`; `MistralLarge4TextSoftmaxScaling` per head.

## Interface

The forward, per sequence (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                                             [seq_len, 64, 128]
c = hidden_states @ kv_a_proj_with_mqa_weight^T                                 [seq_len, 512]
[k | v] = rms(c; kv_a_layernorm_weight) @ kv_b_proj_weight^T                    [seq_len, 64, 128 | 128]
rms(x; w) = w * x * rsqrt(mean(x^2) + 1e-5)
f[s, h] = softmax_scaling_scale[h] * log(s + 1) + softmax_scaling_bias[h]
a[s, h] = softmax_t(128^-0.5 f[s, h] q[s, h] . k[t, h],  t in topk_indices[s], t <= s) . v[:, h]
out = [a of the 64 heads] @ o_proj_weight^T                                     [seq_len, 6144]
```

Inputs: `hidden_states` and `grad_out` `[batch, seq_len, 6144]`; `topk_indices` int32 `[batch, seq_len, min(2048,
seq_len)]`, row `s` listing distinct positions in any order: for `s >= 2048`, 2048 positions `t <= s` (position 0, `s`
and its neighbours not always among them); for `s < 2048`, every position 0 .. min(2048, seq_len) - 1 (those after `s`
are masked); `softmax_scaling_scale` `[64]`, at least -0.05, and `softmax_scaling_bias` `[64]`, at least 0.7 (so `f >
0`); the weights in `nn.Linear` layout `[out, in]`. Outputs: the gradients of `sum(out * grad_out)` with respect to
`hidden_states` and the seven parameters, `grad_hidden_states` and `grad_<parameter>`, each in its tensor's shape. All
bfloat16 but the indices, nothing mutated; `topk_indices` gets no gradient, nothing the forward saved is given, and the
epsilon and the softmax scale are constants.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward of `MistralLarge4TextAttention.forward` (lines
398-495 of the file and commit above) on these layers, one sequence at a time: the projections, the latent RMS norm
(epsilon 1e-5, then the weight), the softmax scaling where the module applies it (line 444: each head's whole
128-channel query times `f[s, h]`, before the attention), the attention over the listed keys `t <= s` (`exp(x - max) /
sum`) and `o_proj`. Check: the pinned layer-3 module (`prev_topk_indices` given, the mask `create_causal_mask` builds,
SDPA attention, float64 with its float32 casts promoted) gave gradients within 4.8e-14 of each gradient's largest
element of the reference's on the CPU (both scored draws of 1 x 128, 2 x 253 and 1 x 2051).

## Baseline

`baseline/kernel.py` ports `MistralLarge4TextAttention.forward` on its training path for these layers with the default
SDPA attention and the helpers it calls (`MistralLarge4RMSNorm`, `MistralLarge4TextSoftmaxScaling`, `expand_kv`,
`sdpa_attention_forward`) and the index and causal masks as the module builds them, up to `o_proj`'s input; `run()`
takes `o_proj`'s two gradient products directly and the rest with `torch.autograd.grad`, rounding where the module and
autograd round. No production kernel computes this training block's backward from a given selection, so **the score is
the speedup over this PyTorch port.** The pinned module in bfloat16 gives bitwise its eight gradients on the check's
draws.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 8192 | 8 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.647 | 1.01 | 4.15 | 14.5 | 10.3 | 36.9 | 144 | 287 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 54 cases. Eight timed cases: 1 x 128, 4 x
128, 1 x 2048, 4 x 2048, the inventory point 1 x 4093, 1 x 8192, 4 x 8192 and 8 x 8192 (65536 tokens, both axes at
their maximum). Correctness-only cases cover lengths 1 to 3 past multiples of 512 to 4096, alone and
in batches; last 64-, 128- and 256-row tiles of 1 to 3, 4 to 16, 17 to 63 or all but one rows; odd multiples (three or
more) of every power of two from 64 to 2048; odd batches; token counts at every residue modulo 32 and at every residue
modulo 4 in each power-of-two range from 128. In the five `_hardtail` cases (2 x 2049, 5, 6 and 8 x 4097, 3 x 2112) the
batch's last 16 rows of `grad_out` are 64 times larger, so the last keys' and tokens' terms weigh in every weight
gradient. Queries below 2048 leave 1 to 127 of their `s + 1` keys in a last 64- or 128-entry tile.

## Inputs

All drawn by `inputs.py`.

- `hidden_states`: the input norm's output: normal with channel scales `exp(0.25 z)`, 4 outlier channels spiking to 8
  times the median scale on 1 in 32 tokens, a shared component of norm 3 and a local part (64 channels, a causal moving
  average over 4 tokens). Special tokens lie along their own directions (norm `0.9 sqrt(6144)`): the sink at position 0
  and a top then a second marker, in the first sequence past the largest power of two from 64 below `L - 2`, in the
  others in the first half.
- Weights: normal with standard deviations `1.5 / sqrt(6144)` times `exp(0.2 z)` per head (`q_proj`), `6144^-0.5`,
  `512^-0.5` and `8192^-0.5`; the norm weight `exp(0.3 z)`. Latent channels carry the query bias, the sink, the markers
  and the local part.
- Softmax scaling: scale uniform on [-0.04, 0.12] and bias on [0.75, 1.25] per head; [0, 0.12] and [1, 1.25] in the 12
  heads below.
- Heads: 4 sink heads give every query a logit uniform on [6, 10] for the sink; in 4 marker heads the last query's logit
  is about 112 for the top marker and 103.5 for the second (scaled by the factor's ratio at other queries) and about -90
  for the sink at row 0; in 4 local heads a token's logit is about 8 for itself and 3/4, 1/2 and 1/4 of that for the
  previous three; the other 52 heads add a term uniform on [-2, 4] to the sink's logit. In the sink and marker heads the
  sink's value is a tenth of an ordinary one and the top marker's a three-hundredth, so that no row with all its mass on
  one key dominates a gradient's error.
- `topk_indices` stands in for the trained indexer. Rows `s < 2048` list positions 0 .. min(2048, L) - 1 ascending,
  shuffled where `s mod 3 = 2`. Rows `s >= 2048` hold 2048 keys `t <= s` sampled without replacement in proportion to
  the block's dense attention weight averaged over the heads (float64, factor included, Gumbel top-k), with the sink,
  `s` and the markers forced in unless the row's kind leaves them out (40% keep all; 20% each leave out the sink, `s`
  and its three predecessors, or the markers); each row shuffled.
- `grad_out`: normal times `2^-20` (a token-mean loss in bfloat16 without loss scaling) or `2^-8` (a token-sum loss), by
  a coin per draw, drawn last.
- Logits (float64, after the factor, listed causal keys, every scored draw): a draw's largest is 112.1 to 113.3, in a
  marker head; 0.1% to 67% of its queries have a head row peaking past 88.7 (where `exp` overflows float32), the second
  key past 88 in some; the other rows peak at most at 34.3.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction` 6.4e-5, not `k = 2` without
violations: implementations rounding elsewhere than the baseline err as much at other elements. Flash-style
implementations (float32 logits and softmax, the rest rounded as the module does or in float32) need at most 3.2e-5 of
the elements past `k = 8`, 2.35 times the bound at most and 0.57 of the bias test's limit, on 108 scored and 108 fresh
draws. It is kept over `sqnr`, which no zeroed or 0.8-scaled token row in 65536 could fail: on both scored draws this
bound fails a zeroed row (the first, second or last of every sequence, or the batch's last alone) in every case, and the
batch's last row scaled by 0.8 in every case of at most 8208 tokens.

The parameter gradients use `sqnr` against the reference rounded to bfloat16, with `min_db` 34.5 (`grad_q_proj_weight`),
25.5 (`grad_softmax_scaling_scale`), 26 (`grad_softmax_scaling_bias`), 35 (`grad_kv_a_proj_with_mqa_weight`), 34.5
(`grad_kv_a_layernorm_weight`), 37 (`grad_kv_b_proj_weight`) and 38.5 (`grad_o_proj_weight`): each sums every token's
terms, so its error is not a multiple of the baseline's (in the softmax-scaling gradients the terms largely cancel).
Each floor is at least 3.0 dB below the least accurate of those implementations and the baseline over the same draws
(lowest SQNRs 37.9, 29.0, 29.3, 38.2, 37.6, 40.3 and 41.6 dB in that order) and above the 29.1-31.1 dB that a uniform 3%
scale error of a weight matrix's or the norm weight's gradient gives.
