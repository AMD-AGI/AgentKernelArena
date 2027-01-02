# Sparse MLA attention block of Mistral Large 4 on its NoPE layers that reuse a latent, backward (bf16, hidden 6144, 64 heads, latent 512, 128 / 128, softmax scaling, top 2048)

## Census origin

- Subset `model`; model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`); phase train; direction backward.
- Block: `MistralLarge4TextAttention` (`model.layers.*.self_attn`, lines 330-495 of
  `src/transformers/models/mistral_large4/modeling_mistral_large4.py` in huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) on the nine NoPE layers 39, 43, ..., 71, which reuse layer 35's normalized
  latent (`kv_sharing_modes` "reuse_but_indexer": no `kv_a` projection or norm of their own), so the latent's gradient
  flows back to layer 35. In the Census v2 training inventory (MI355X, 1 x 4093 tokens) these blocks take 3.30% of the
  training floor: their indexers 1.85% (under `no_grad`, split at lines 448-460; their selection is `topk_indices`) and
  the rest 1.45%, 66% of it in the backward computed here.
- Configuration (`text_config`): `hidden_size` 6144, 64 heads, no query LoRA, `kv_lora_rank` 512, query and key heads of
  128 unrotated channels (`qk_nope_head_dim` and `qk_rope_head_dim`, 64 each), `v_head_dim` 128, `index_topk` 2048,
  softmax scale `128^-0.5` (YaRN without `mscale_all_dim`), a softmax-scaling scale and bias per head.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T           [seq_len, 64, 128]
[k | v] = kv_latent @ kv_b_proj_weight^T      [seq_len, 64, 128 | 128]
f[h, s] = softmax_scaling_scale[h] * log(s + 1) + softmax_scaling_bias[h]
a[s, h] = softmax_t(128^-0.5 (f[h, s] q[s, h]) . k[t, h],  t in topk_indices[s], t <= s) . v[:, h]
out = [a of the 64 heads] @ o_proj_weight^T   [seq_len, 6144]
```

Inputs: `hidden_states` `[batch, seq_len, 6144]`; `kv_latent` `[batch, seq_len, 512]`, layer 35's normalized latent;
`topk_indices` int32 `[batch, seq_len, min(2048, seq_len)]`, row `s` listing distinct positions in any order: 2048
positions `t <= s` for `s >= 2048` (position 0, `s` and its neighbours not always among them), every position 0 ..
min(2048, seq_len) - 1 for `s < 2048` (those after `s` masked); the weights in `nn.Linear` layout, `q_proj_weight`
`[8192, 6144]`, `softmax_scaling_scale` and `softmax_scaling_bias` `[64]` (with `f` in [0.7, 2.5]), `kv_b_proj_weight`
`[16384, 512]`, `o_proj_weight` `[6144, 8192]`; `grad_out` `[batch, seq_len, 6144]`. Outputs: `grad_hidden_states`,
`grad_kv_latent` and `grad_<weight>`, the gradients of `sum(out * grad_out)`, each in its input's shape. All bfloat16
but the indices, nothing mutated; `topk_indices` gets no gradient, nothing the forward saved is given, and the softmax
scale is a constant.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward of `MistralLarge4TextAttention.forward` (lines
398-495) on this path, one sequence at a time: the key and value expansion of the latent, the factor `f[h, s]`, which
multiplies all 128 channels of head `h`'s query at position `s` before the `128^-0.5` scale (as
`MistralLarge4TextSoftmaxScaling.forward`, lines 134-141, does), the attention over the listed keys `t <= s`
(`exp(x - max) / sum`) and the output projection. Check: the pinned module of layer 39, given `kv_latent` as
`shared_kv_states["nope"]` and `topk_indices` as `prev_topk_indices`, run in float64 with SDPA (the factor's float32
logarithm promoted) and differentiated with `.backward()`, matched every gradient within 1.3e-13 of its largest element
on the CPU (1 x 128, 2 x 1027, 1 x 2049).

## Baseline

`baseline/kernel.py` ports `MistralLarge4TextAttention.forward` on this path (the shared latent, line 418; no rotation)
with the helpers it calls (the softmax scaling, `expand_kv`, `sdpa_attention_forward`) and the index mask built from
`topk_indices` and combined with the causal mask as the module builds them, up to `o_proj`'s input; `run()` takes
`o_proj`'s two gradient products directly (without the forward product) and the rest with `torch.autograd.grad`. It
rounds where the module and autograd round (bfloat16 projections and gradients, the logarithm in float32, the factor and
the scaled query in bfloat16) and differentiates `scaled_dot_product_attention` with a `[seq_len, seq_len]` boolean
mask, scoring every key. No production kernel computes this training block's backward from a given selection, so **the
score is the speedup over this PyTorch port.** Four runs of every case's first draw are bitwise equal, and ten of 8 x
8192.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X, median of three runs):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 8192 | 8 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.532 | 0.868 | 3.83 | 13.9 | 9.83 | 37.1 | 145 | 288 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens, 52 cases. Eight performance cases run from 128 to 65536 tokens, with
the inventory point 1 x 4093; the largest, 8 x 8192, is the model's per-device training micro-batch of 65536 tokens,
which sets the size. Correctness-only cases cover sequences 1 to 3 past multiples of 512 to 4096, alone and in batches;
last 64- and 128-row tiles of 1 to 3, 7, 19, 25, 29 or 63 rows and of all but one; odd multiples (three or more) of
every power of two from 64 to 2048; odd batches; token counts at residues 2 and 3 modulo 4 in every power-of-two range
from 128 up and at 21 residues modulo 32. Queries below 2048 leave 1 to 127 keys in a last 64- or 128-entry index tile.
In the `_hardtail` cases (2 x 2049, 5, 6 and 8 x 4097, 3 x 2112) `grad_out`'s last 16 token rows weigh 64 times more, so
that the last tokens count in every gradient; in 1 x 257 (`_hardhead`) its first 4, where `log(s + 1)` and `log(s)`
differ most.

## Inputs

All drawn by `inputs.py`.

- `hidden_states` (the input norm's output: channel scales `exp(0.25 z)`, outlier channels, a shared component, a local
  part; the sink at position 0 and two markers along their own directions), `kv_latent` (layer 35's latent as that layer
  computes it: a bfloat16 projection, its RMS norm with epsilon 1e-5 in float32, a norm weight `exp(0.3 z)`) and the
  weights (normal, standard deviations `1.5 / sqrt(6144)` times `exp(0.2 z)` per head, `512^-0.5` and `8192^-0.5`).
- Softmax scaling, per head: `softmax_scaling_bias` uniform on [0.7, 1.3], `softmax_scaling_scale`
  `(f - bias) / log(8192)` with `f` uniform on [0.7, 2.5], both rounded to bfloat16: the factor lies in [0.7, 2.5] at
  every position (0.699 to 2.496 on the scored draws).
- Heads (logits before the factor): 4 sink heads give every query a logit uniform on [6, 10] for the sink; 4 marker
  heads about 112 for the top marker, 103.5 for the second and -90 for the sink, divided by the head's smallest factor
  in the sequence; 4 local heads about 8 for a token itself and 3/4, 1/2, 1/4 of that for the previous three; the other
  52 add a term uniform on [-2, 4] to the sink's logit. The sink's value is a tenth of an ordinary one in the sink and
  marker heads and the top marker's zero in the marker heads, so that rows with all their mass on one key carry no more
  gradient error than others.
- `topk_indices` stands in for the trained indexer. Rows `s < 2048` list 0 .. min(2048, L) - 1, ascending unless
  `s mod 3 = 2` (shuffled). Rows `s >= 2048` hold 2048 keys sampled without replacement in proportion to the block's
  dense attention weight averaged over the heads (Gumbel top-k), with the sink, `s` and the markers forced in unless the
  row's kind leaves them out (40% keep all; 20% each leave out the sink, `s` and its three predecessors, or the
  markers), shuffled.
- `grad_out`: normal times `2^-20` (a token-mean loss, no loss scaling) or `2^-8` (a token-sum loss), by a coin per
  draw, drawn last; rows weighted as above in the `_hardtail` and `_hardhead` cases.
- Logits (float64, after the factor, over the listed causal keys): a sequence's largest is 123 to 321, on a marker, and
  its smallest -103 to -258; up to 5.4% of its (head, query) rows peak past 88.7, some with a second key past it, all
  with at least 0.9998 of their mass on the top key; the other rows peak at most at 39.7.

## Comparison

Each gradient uses `sqnr` against the reference rounded to bfloat16, with `min_db` 35 (`grad_hidden_states`), 37
(`grad_kv_latent`), 34.5 (`grad_q_proj_weight`), 24.25 (`grad_softmax_scaling_scale`), 25 (`grad_softmax_scaling_bias`),
37.75 (`grad_kv_b_proj_weight`) and 39.5 (`grad_o_proj_weight`): at least 3 dB below the least accurate of the baseline
and the correct implementations tried (flash-style, float32 logits and softmax, `P` and `dS` in bfloat16 or float32; the
absorbed form) on 104 scored and 492 fresh draws, whose lowest SQNRs are 38.14, 40.10, 37.74, 27.30, 28.00, 40.98 and
42.53 dB in that order. A uniform 3% scale error of one gradient (30.46 dB) fails every floor but the factor gradients',
which lie below the baseline's own 29.9 and 28.3 dB; a 6% error fails every floor on both scored draws of at least 20
cases. So do weight-gradient products on float8 operands, a weight gradient or `grad_kv_latent` leaving out the batch's
last `n mod W` tokens (`W` 16 to 256), and the factor taken at `log(s)` (1 x 257: `grad_softmax_scaling_scale` at 11.8
and 10.6 dB).

`grad_hidden_states` uses `sqnr`, not `baseline_relative`: the absorbed form exceeds that bound's `k = 8` limit on up to
2.2e-3 of the elements (1 x 257), and on more than 1.25e-5 of them in 452 of its 596 draws. The whole-output rule
applies: one token row zeroed or scaled by 0.8 among 65536 passes (the floor admits about 20 zeroed or 500 scaled
average rows), while the `_hardtail` and `_hardhead` rows weigh enough to count.
