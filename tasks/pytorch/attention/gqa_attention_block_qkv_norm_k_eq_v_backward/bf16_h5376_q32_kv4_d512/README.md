# Full-attention block of Gemma 4 31B, backward (bf16, hidden 5376, 32 query heads, 4 key/value heads of 512, values from the keys)

## Census origin

- Subset `model`; model `gemma_4_31b` (`google/gemma-4-31B-it` at revision `842da3794eaa0b77d5f08bae87a17459d91ff475`,
  the `text_config` of its `config.json`); phase train; direction backward.
- Block: `Gemma4TextAttention` (`src/transformers/models/gemma4/modeling_gemma4.py` lines 1150-1260 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 10 `full_attention` layers
  (`model.layers.{5, 11, ..., 59}`), where `attention_k_eq_v` leaves out `v_proj`: the values are the key projection's
  output through `v_norm`. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these 10 blocks 9.2%
  of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 5376, 32 query and 4 key/value heads of 512, `rms_norm_eps` 1e-6, "proportional" RoPE
  with `rope_theta` 1e6 and `partial_rotary_factor` 0.25, no projection biases, attention scale 1, no window.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q     = hidden_states @ q_proj_weight^T                  [seq_len, 32 heads, 512]
k_raw = hidden_states @ k_proj_weight^T                  [seq_len, 4 heads, 512]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight          per head, over its 512 channels
k = k_raw * (mean(k_raw^2) + 1e-6)^-0.5 * k_norm_weight  per head
v = k_raw * (mean(k_raw^2) + 1e-6)^-0.5                  per head, no weight: the values are the normalized raw keys
q = q * cos + rotate_half(q) * sin                       rotate_half(x) = [-x[256:], x[:256]]; k likewise
a[h] = softmax(q[h] k[h // 8]^T, causal) v[h // 8]      scale 1: no 1/sqrt(512)
out = a @ o_proj_weight^T                                [seq_len, 5376]
```

Inputs: `hidden_states` and `grad_out` `[batch, seq_len, 5376]`; `cos`, `sin` `[seq_len, 512]` (the model's
full-attention rotary tables, shared by the batch, equal halves; only channels 0-63 and 256-319 rotate);
`q_proj_weight` `[16384, 5376]`, `k_proj_weight` `[2048, 5376]`, `o_proj_weight` `[5376, 16384]`, `q_norm_weight`,
`k_norm_weight` `[512]`. Outputs: the gradients of `sum(out * grad_out)` with respect to `hidden_states` and the five
parameters, `grad_<name>` in each tensor's shape (summed over the batch). Every tensor is bfloat16; nothing is mutated;
nothing the forward saved is given. The norms bound every logit by 512 R max|`q_norm_weight`| max|`k_norm_weight`|,
R = 1 + 361/65536 the largest cos^2 + sin^2 of the bfloat16 tables. The task's domain is norm weights that keep this
bound at most 72 (on the scored draws it is at most 69.4), as trained norm weights keep attention moderate: there no
logit, and no row's sum of `exp(logit)` over up to 8192 keys, leaves float32's range.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence at a time, the attention (softmax
written out as `exp(x - max) / sum`) one block of 1024 queries at a time and the output projection's gradients written
out; nothing is rounded. Check: on both scored draws of 1 x 128, 2 x 130, 7 x 143, 2 x 517, 3 x 1046 and 1 x 2048,
Transformers' `Gemma4TextAttention` (layer 5, eager attention with the causal mask, float32 casts promoted to float64)
matched all six gradients to at most 5.8e-15 of each one's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma4TextAttention.forward` (lines 1199-1260 with its decorator) on its training path with
the default "sdpa" attention and the helpers it calls (`Gemma4RMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`,
`repeat_kv`, `sdpa_attention_forward`) and takes the backward with `torch.autograd.grad` up to the output projection's
input, whose two gradients are written out as `F.linear`'s backward computes them. It recomputes the projections, norms,
rotary embedding and attention forward, rounding where the module rounds (PyTorch's flash-attention kernels on the
MI355X, the key and value heads repeated 8 times), and is bitwise reproducible. No production kernel computes this
block's backward with its projections, three norms and rotary embedding: **the score is the speedup over this PyTorch
port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 1.07 | 2.63 | 7.21 | 17.2 | 22.0 | 25.9 | 53.8 | 127 | 209 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens, 78 cases. Nine performance cases, 128 to 32768 tokens: 1 x 128,
8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024), 8 x 4096 and
4 x 8192. Correctness-only: 8 x 8192; token counts at every residue modulo 32, lengths at every residue modulo 16, and
token counts at every residue modulo 4 within each power-of-two band from 128 up ([128, 256) to [32768, 65536]); long
sequences whose last 64-, 128- and 256-row tiles hold 1 row (1 x 7937, 8 x 7169, 5 x 6913), a few rows (1 x 7943,
6 x 7429) or one row short of a tile (1 x 8191, 7 x 8191, 8 x 8191); lengths 1 to 3 past a multiple of 2048 (1 x 2049,
2 x 2050, 3 x 2051, 1 x 6147, 2 x 6145) or of 4096 (1 x 4097, 3 x 4097, 1 x 4098, 2 x 4098, 1 x 4099), and of 512 or
1024 only (8 x 514, 2 x 1026, 8 x 7169, 3 x 7171); `_hardtail` 8 x 8191, 7 x 8191 and 7 x 8189, the largest token counts
with a partial last block of 16 to 256, of 4 and of 8 tokens; odd multiples of 32 to 2048 tokens in [4096, 8192) and
[32768, 65536]; lengths one short of 144, 160, 192 and 256; odd batches; full logits below, at and past 2^31 elements.
The other correctness-only cases, but 8 x 8192 and the odd multiples above 32768 tokens, are `_seqtail` (`_seqtail32`
above 32768 tokens).

## Inputs

All drawn by `inputs.py`; weight scales follow the trained checkpoint's statistics (pinned revision, Apache-2.0).

- `cos`, `sin`: the model's full-attention tables, rounded to bfloat16.
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` (z standard normal),
  normalized to unit mean square, plus a component of norm 3 along a random direction `u` (the residual stream's mean);
  in 4 random channels a random 1/32 of the tokens carry spikes of 8 times the median channel scale; all times 43.7,
  the trained `input_layernorm` weights' median RMS. Every projected head's sum of squares passes float16's range (at
  least 812681 on the scored draws).
- Weights: normal with standard deviations 0.0154 (`q_proj`), 0.0163 (`k_proj`) and 0.0115 (`o_proj`), the
  checkpoint's medians. `q_norm_weight` and `k_norm_weight` are `0.25 exp(0.1 z)` each, z limited to [-4, 4]: the
  checkpoint's are constant per layer, about 1.0 and 0.0625, and the split keeps their product while neither weight's
  mean is near 1.
- Long-range heads: in one key/value head, the keys' rotary pairs (i, i + 256), i = 28, 33, ..., 63 (periods of 28
  to 188 positions), read `u` (a component of norm 1 added to their random entries), and those of 2 of its query heads
  (norm 2) at phases that put every pair's logit term at its largest at distance 3000 for one head, 6000 for the other.
  Self heads: 2 query heads of another key/value head mix that head's key rows into their own (a share uniform on
  [0.3, 0.4]).
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient without loss scaling), times 2^12 (a
  token-sum loss's) on a fair coin per draw (85 of the 156 scored draws); then a random 1/64 of the tokens, none at a
  sequence's first position or its last 32, and at least one per draw, get a zero row (tokens left out of the loss). In
  `_hardtail` cases the batch's last 256 tokens, and in `_seqtail` cases every sequence's last 4 tokens, carry 16 times
  the gradient, 32 times in `_seqtail32` cases (no zero rows there); this structure is keyed on the case-id suffix.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): the largest logit of a
  draw lies between 14.2 and 18.3; the self heads put 0.608 to 0.9992 of a query's mass on its own key (mean over a
  draw's queries past position 0; other heads at most 0.101); where sequences pass 3016 (6016) tokens, the long-range
  head of distance 3000 (6000) puts 0.158 to 0.354 (0.136 to 0.237) of the mass of the queries from position 3016
  (6016) on the 33 keys 2984 to 3016 (5984 to 6016) back (other heads at most 0.020 (0.009)).

## Comparison

Every output uses `sqnr`, against the reference rounded to bfloat16, with `min_db` 37.5 (`grad_hidden_states`), 37
(`grad_q_proj_weight`), 38 (`grad_k_proj_weight`), 41 (`grad_o_proj_weight`), 34 (`grad_q_norm_weight`) and 32
(`grad_k_norm_weight`). An element-wise bound relative to the baseline's error does not fit: implementations that round
at other points than the baseline make independent errors of its size, so with their errors doubled every output
needed `k` above 8 even at a violation fraction of 1e-6 (`grad_hidden_states` up to 18.8 with float32 logits and 27.3
with the bfloat16 logits of Transformers' eager attention on the scored draws; the weight gradients 11.1 to 44.7 with
float32 logits on those of 14 cases of 128 to 8192 tokens). Each floor lies below the least accurate of the baseline
and every implementation tried (float32 or bfloat16 logits; probabilities and their gradients in bfloat16 or float32;
`D` from the bfloat16 or float32 output or as `rowsum(P dP)`; norms and rotary embedding rounded where the module
rounds them or once; a fused q/k projection; float32 throughout) over the 156 scored and 1816 fresh draws, whose lowest
values are 40.230, 39.299, 41.447, 44.484, 35.124 and 35.142 dB, in the order above, all eager attention's; the floors
keep 3 dB from every value but eager attention's on two fresh draws of 1 x 6147 (1.1 dB for `grad_q_norm_weight`).
