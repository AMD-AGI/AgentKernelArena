# Sparse MLA attention block of Mistral Large 4 on its NoPE layers that reuse a latent, forward (bf16, hidden 6144, 64 heads, latent 512, 128 / 128, softmax scaling, top 2048)

## Census origin

- Subset `model`; model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at revision
  `6c0166e17ab8a3d504ff1553804abec9fb0993dc`); phase train; direction forward.
- Block: `MistralLarge4TextAttention` (`model.layers.*.self_attn`, lines 330-495 of
  `src/transformers/models/mistral_large4/modeling_mistral_large4.py` in huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) on the nine NoPE layers 39, 43, ..., 71, which reuse layer 35's normalized
  latent (`kv_sharing_modes` "reuse_but_indexer": no `kv_a` projection or norm of their own). In the Census v2 training
  inventory (MI355X, 1 x 4093 tokens) these blocks take 3.30% of the training floor: their indexers 1.85% (the split is
  at lines 448-460; the selection is `topk_indices`) and the rest 1.45%, 66% of it in the backward.
- Configuration (`text_config`): `hidden_size` 6144, 64 heads, no query LoRA, `kv_lora_rank` 512, query and key heads of
  128 unrotated channels (`qk_nope_head_dim` and `qk_rope_head_dim`, 64 each), `v_head_dim` 128, `index_topk` 2048,
  softmax scale `128^-0.5` (YaRN without `mscale_all_dim`), a softmax-scaling scale and bias per head.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T           [seq_len, 64, 128]
[k | v] = kv_latent @ kv_b_proj_weight^T      [seq_len, 64, 128 | 128]
f[h, s] = softmax_scaling_scale[h] * log(s + 1) + softmax_scaling_bias[h]
a[s, h] = softmax_t(128^-0.5 (f[h, s] q[s, h]) . k[t, h],  t in topk_indices[s], t <= s) . v[:, h]
out = [a of the 64 heads] @ o_proj_weight^T   [seq_len, 6144]
```

Inputs: `hidden_states` `[batch, seq_len, 6144]`; `kv_latent` `[batch, seq_len, 512]`, layer 35's normalized latent,
which the layer reads from `shared_kv_states["nope"]`; `topk_indices` int32 `[batch, seq_len, min(2048, seq_len)]`, row
`s` listing distinct positions in any order: 2048 positions `t <= s` for `s >= 2048` (position 0, `s` and its neighbours
not always among them), every position 0 .. min(2048, seq_len) - 1 for `s < 2048` (those after `s` masked). Weights in
`nn.Linear` layout: `q_proj_weight` `[8192, 6144]`, `softmax_scaling_scale` and `softmax_scaling_bias` `[64]` (with `f`
in [0.7, 2.5]), `kv_b_proj_weight` `[16384, 512]`, `o_proj_weight` `[6144, 8192]`. Output: `out`
`[batch, seq_len, 6144]`. All bfloat16 but the indices; nothing is mutated. How a kernel computes the function is free.

## Reference

`reference.py` follows `MistralLarge4TextAttention.forward` (lines 398-495) on this path in float64 per sequence: the
key and value expansion of the latent, the factor `f[h, s]`, which multiplies all 128 channels of head `h`'s query at
position `s` before the `128^-0.5` scale (as `MistralLarge4TextSoftmaxScaling.forward`, lines 134-141, does), the
attention over the listed keys `t <= s` (`exp(x - max) / sum`) and the output projection. Check: the pinned module of
layer 39, given `kv_latent` as `shared_kv_states["nope"]` and `topk_indices` as `prev_topk_indices`, run in float64 with
SDPA (the factor's float32 logarithm promoted), matched it within 1.8e-15 of the largest output on the CPU (1 x 128, 2 x
1027, 1 x 2049).

## Baseline

`baseline/kernel.py` ports `MistralLarge4TextAttention.forward` on this path (the shared latent, line 418; no rotation)
with the helpers it calls (the softmax scaling, `expand_kv`, `sdpa_attention_forward`) and the index mask built from
`topk_indices` and combined with the causal mask as the module builds them. No production kernel computes this training
block from a given selection, so **the score is the speedup over this PyTorch port.** It rounds where the module rounds
(bfloat16 projections, the logarithm in float32, the factor and the scaled query in bfloat16) and runs
`scaled_dot_product_attention` with a `[seq_len, seq_len]` boolean mask, scoring every key. Four runs of every case's
first draw are bitwise equal, and ten of 8 x 8192.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X, median of three runs):

| case | 1 x 128 | 4 x 128 | 1 x 2048 | 4 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 8192 | 8 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.171 | 0.281 | 0.980 | 3.55 | 2.79 | 8.76 | 35.3 | 70.2 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens, 46 cases. The eight performance cases run from 128 to 65536 tokens,
including the inventory point 1 x 4093; 8 x 8192, both axes at their maximum, is the largest case: 65536 tokens is the
model's per-device training micro-batch, which sets the size. Correctness-only cases cover sequences 1 to 3 past
multiples of 512 to 4096, alone and in batches; last 64- and 128-row tiles of 1 to 3, 7, 19, 25, 29 or 63 rows and of
all but one; odd multiples (three or more) of every power of two from 64 to 2048; odd batches; token counts at residues
2 and 3 modulo 4 in every power-of-two range from 128 up and at 19 residues modulo 32. Queries below 2048 leave 1 to 127
keys in the last 64- or 128-entry tile of their lists.

## Inputs

All drawn by `inputs.py`.

- `hidden_states`: the input norm's output. Normal with channel scales `exp(0.25 z)`, 4 outlier channels spiking to 8
  times the median scale on 1 in 32 tokens, a shared component of norm 3 and a local part (64 channels carrying a causal
  moving average over 4 tokens). Special tokens lie along their own directions (norm `0.9 sqrt(6144)`): the sink at
  position 0, a top and a second marker, in the first sequence in its second half past the largest power of two from 64
  below `L - 2`.
- `kv_latent`: layer 35's latent of the same tokens as that layer computes it: a bfloat16 projection (normal, standard
  deviation `6144^-0.5`, with channels reading the local part and the special directions), its RMS norm (epsilon 1e-5,
  in float32) times a norm weight `exp(0.3 z)` (2 to 4.3 on the special channels); neither is an input.
- Softmax scaling, per head: `softmax_scaling_bias` uniform on [0.7, 1.3], `softmax_scaling_scale`
  `(f - bias) / log(8192)` with `f` uniform on [0.7, 2.5], both rounded to bfloat16: the factor lies in [0.7, 2.5] at
  every position (0.699 to 2.498 on the scored draws).
- Weights: normal, standard deviations `1.5 / sqrt(6144)` times `exp(0.2 z)` per head, `512^-0.5` and `8192^-0.5`.
- Heads (logits before the factor): 4 sink heads give every query a logit uniform on [6, 10] for the sink; 4 marker
  heads about 112 for the top marker, 103.5 for the second and -90 for the sink, divided by the head's smallest factor
  in the sequence; 4 local heads about 8 for a token itself and 3/4, 1/2, 1/4 of that for the previous three; the other
  52 add a term uniform on [-2, 4] to the sink's logit. In the heads that single them out, the sink's and the top
  marker's values are a tenth of an ordinary one.
- `topk_indices` stands in for the trained indexer. Rows `s < 2048` list 0 .. min(2048, L) - 1, ascending unless
  `s mod 3 = 2` (shuffled). Rows `s >= 2048` hold 2048 keys sampled without replacement in proportion to the block's
  dense attention weight averaged over the heads (Gumbel top-k), with the sink, `s` and the markers forced in unless the
  row's kind leaves them out (40% keep all; 20% each leave out the sink, `s` and its three predecessors, or the
  markers), in a random order.
- Logits (float64, after the factor, over the listed causal keys): a sequence's largest is 128 to 387, on a marker, and
  its smallest -103 to -312; up to 5.4% of its (head, query) rows peak past 88.7 (where `exp` overflows float32), some
  with a second key past it, all with at least 0.9998 of their mass on the top key; the other rows peak at most at 38.2.

## Comparison

`out` uses `tolerance` with `atol` 0.05, `rtol` 0 and no violations (each element within `0.05 + 2^-8 |y|` of the
reference `y`) instead of the default `baseline_relative`: correct implementations that round elsewhere than the port (a
flash-style core with bfloat16 probabilities, the absorbed form that folds `kv_b_proj_weight` into the queries and the
attention output, a float32 factor) exceed that bound's `k = 2` limit on both scored draws of all 46 cases. Both rules
hold: the baseline's output with any one token row zeroed or scaled by 0.8 exceeds the bound in that row on every draw
(that row's largest `|err| - 2^-8 |y|` is at least 0.858 or 0.170 on 276 fresh draws), and the baseline and the
implementations tried that keep the logits and the softmax in float32 stay within it: `max(|err| - 2^-8 |y|)` is at most
0.0206 on the scored draws and 0.0283 on 276 fresh ones. The factor taken at `log(s)` for `log(s + 1)` needs at least
0.060 on both scored draws of 1 x 8191 and exceeds 0.05 on both of 26 cases. Logits rounded to bfloat16 (as in the
module's eager attention; their spacing is 2 past 256) err as much: up to 0.0541, past the bound on 4 of the 92 scored
draws.
