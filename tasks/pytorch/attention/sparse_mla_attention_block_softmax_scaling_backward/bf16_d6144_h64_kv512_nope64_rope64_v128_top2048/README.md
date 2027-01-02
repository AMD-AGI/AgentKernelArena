# Sparse MLA attention block with softmax scaling of Mistral Large 4, backward (bf16, hidden 6144, 64 heads, latent 512, 64 + 64 / 128, top 2048)

## Census origin

- Subset `model`; model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`); phase train; direction backward.
- Block: `MistralLarge4TextAttention` (`model.layers.*.self_attn`,
  `src/transformers/models/mistral_large4/modeling_mistral_large4.py` lines 330-495 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 54 layers with rotary embedding and their own latent (26 run
  their own indexer, 28 reuse the previous one's selection). The Census v2 training inventory (MI355X, 1 x 4093
  tokens) gives them 14.8% of the training floor: 5.4% the indexer (under `no_grad`), whose selection is
  `topk_indices` (split at lines 448-460), 9.4% the rest, 66% of it in the backward computed here.
- Configuration: as in the title, no `q_lora_rank`, no bias, YaRN rope (no `mscale_all_dim`: scale `128^-0.5`),
  interleaved rotation, softmax scaling of the query, `rms_norm_eps` 1e-5. `MistralLarge4TextRotaryEmbedding` scales
  its frequencies by a trainable `alpha` with autograd on, so `cos` and `sin` get gradients.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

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

Inputs: the forward task's (`hidden_states` `[batch, seq_len, 6144]`; `cos`, `sin` `[seq_len, 64]`, columns 32-63
repeating 0-31; `topk_indices` int32 `[batch, seq_len, min(2048, seq_len)]`, row `s` listing distinct positions in any
order, for `s >= 2048` 2048 positions `t <= s`, for `s < 2048` 0 .. min(2048, seq_len) - 1; the seven weights in
`nn.Linear` layout), then `grad_out` `[batch, seq_len, 6144]`. Outputs: the gradients of `sum(out * grad_out)` with
respect to `hidden_states`, the seven weights, `cos` and `sin`, named `grad_<input>`, each in its tensor's shape
(`grad_cos`, `grad_sin` summed over the batch; their columns 32-63 are zero, as the module reads only 0-31). All
bfloat16 but the indices, nothing mutated; `topk_indices` gets no gradient, nothing the forward saved is given, and the
epsilon and the softmax scale are constants.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward of `MistralLarge4TextAttention.forward` (lines
398-495 of the file and commit above; the softmax as `exp(x - max) / sum`), one sequence at a time, summing the
weights' and tables' gradients in float64. Check: the pinned module's float64 autograd gradients (a RoPE layer with
its own latent, `topk_indices` as `prev_topk_indices`, SDPA attention, float32 casts promoted) agree within 7e-8 of
each gradient's largest element on the MI355X (both scored draws of 1 x 128, 2 x 1026, 1 x 2049 and 2 x 2049
`_hardtail`; its float64 `torch.softmax` errs by 2e-8 past 1024 keys), and in bfloat16 give the baseline's gradients
bitwise; `MistralLarge4TextRotaryEmbedding`'s tables equal `cos` and `sin` bitwise.

## Baseline

`baseline/kernel.py` ports `MistralLarge4TextAttention.forward` on its training path with the default SDPA attention
and the helpers it calls, the index mask scattered from `topk_indices` and combined with the causal mask as the module
builds them, up to `o_proj`'s input; `run()` takes `o_proj`'s two gradient products directly and the rest with
`torch.autograd.grad`, rounding where the module and autograd round (the factor in bfloat16, `log(s + 1)`, `scale *
log` and `+ bias` each rounded) and scoring every key. No production kernel computes this training block's backward
from a given selection, so **the score is the speedup over this PyTorch port.** Three runs of every case's draws are
bitwise equal.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, median of 3 runs, MI355X):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 8192 | 8 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.878 | 1.34 | 4.50 | 15.6 | 10.9 | 37.9 | 146 | 291 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 68 cases. Eight timed cases (the table
above; 1 x 4093 is the inventory point, 8 x 8192 the model's per-device training micro-batch). Correctness-only cases
cover lengths 1 to 3 past multiples of 512 to 4096, alone and in batches; last 64-, 128- and 256-row tiles of 1 to 3,
17 to 63 or all but one rows; odd multiples (three or more) of every power of two from 64 to 2048, per sequence and in
the token count; odd batches; every residue of the token count modulo 32, and modulo 4 in each power-of-two range from
128. In the seven `_hardtail` cases the batch's last 16 tokens carry 8 times the gradient, in `_headrows` (4 x 250)
each sequence's first 16 tokens 64 times.

## Inputs

All drawn by `inputs.py`.

- `cos`, `sin`: `MistralLarge4TextRotaryEmbedding`'s tables (GPU float32 from CPU frequencies, `alpha` at its initial 0,
  rounded to bfloat16).
- `hidden_states`: normal with channel scales `exp(0.25 z)`, 4 outlier channels at 8 times the median scale on 1 in 32
  tokens, a shared component of norm 3 and a local part (64 channels carrying a causal moving average over 4 tokens).
  Special tokens lie along their own directions (norm `0.9 sqrt(6144)`): the sink at position 0 and a top and, after
  it, a second marker, in the first sequence in its second half past the largest power of two from 64 below `L - 2`,
  in the others in the first half.
- Weights: normal with standard deviations `1.5 / sqrt(6144)` times `exp(0.2 z)` per head (`q_proj`), `6144^-0.5`,
  `512^-0.5` and `8192^-0.5`; the norm weight `exp(0.3 z)`. `softmax_scaling_scale` uniform on [-0.04, 0.2] and
  `softmax_scaling_bias` on [0.6, 1.4] per head: `f` runs from 0.6-1.4 at position 0 to 0.24-3.2 at 8191.
- Heads: in 4 sink heads every query's logit for the sink is uniform on [6, 10] per head before `f`; in 4 marker heads
  about 112 for the top marker and 103.5 for the second at position `3 L / 4` and about -90 for the sink in row 0; in
  4 local heads about 8 for the token itself and 3/4, 1/2 and 1/4 of that for the previous three; the other 52 add a
  term uniform on [-2, 4] to the sink's. In the heads that single them out the sink's value is a tenth of an ordinary
  one and the top marker's about a three hundredth.
- `topk_indices`: rows `s < 2048` list 0 .. min(2048, L) - 1 ascending, shuffled where `s mod 3 = 2`. Rows `s >= 2048`
  hold 2048 keys `t <= s` sampled without replacement in proportion to the block's dense attention weight averaged over
  the heads (Gumbel top-k), the sink, `s` and the markers forced in unless the row's kind leaves them out (40% keep
  all, 20% leave out the sink, 20% `s` and its three predecessors, 20% the markers); each row shuffled.
- `grad_out`: normal times `2^-20` (a token-mean loss in bfloat16 without loss scaling) or `2^-8` (a token-sum loss), by
  a coin per draw, times 8 or 64 on the rows the Workloads name.
- Logits (float64, listed causal keys, every scored draw): in up to 4.2% of the (row, head) pairs the largest passes
  88.7, where float32 `exp` overflows, the top key then holding at least 0.97 of the row's weight.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction` 1e-5 (0.66 of a token row at
65536 tokens), not `k = 2` without violations: implementations rounding elsewhere than the port err as much at other
elements. Flash-style implementations (float32 logits and softmax, or the logits from one bfloat16 product; `D` from
the float32 or bfloat16 output or as `rowsum(P * dP)`; `P` and `dS` in bfloat16 or float32; the factor in float32; a
float32 core; the absorbed form) need at most 4.6e-6 of the elements past `k = 8` (largest multiple of the bound 1.57)
and reach 0.56 of the bias test's limit, on 136 scored and over 860 fresh draws. It is kept over `sqnr`, which no zeroed
token row in 65536 could fail, while this bound rejects any one zeroed row on both scored draws of 8 x 8192, 8 x 7939,
1 x 8192 and 1 x 128. Transformers' eager attention, rounding the logits to bfloat16 before the softmax, is not held
to it: it fails 87 of the 136 scored draws (both draws of every case above 8192 tokens), 86 on this bound (up to
2.5e-4 of the elements).

The other gradients use `sqnr` against the reference rounded to bfloat16, with `min_db` 34, 27, 27, 34, 32, 36.5, 37,
33 and 33 in the order of `task.yaml`: each sums every token's terms, so its error is not a multiple of the
baseline's. Each floor is at least 3 dB below the least accurate of those implementations and the baseline over the
same draws (lowest SQNRs 37.5, 30.4, 30.1, 37.3, 35.1, 39.8, 40.5, 36.5 and 36.4 dB). On every scored draw each rejects a uniform 6% scale error of its
gradient, those of the four projections' weights, the norm weight and the tables a 3% one, and those of the
projections' weights their gradient GEMMs with float8 (e4m3) operands scaled per tensor or per 128 tokens.
Projections' weight gradients leaving out the batch's last `n mod 64`, `n mod 128` or `n mod 256` tokens fail on both
draws of at least 28 cases.
