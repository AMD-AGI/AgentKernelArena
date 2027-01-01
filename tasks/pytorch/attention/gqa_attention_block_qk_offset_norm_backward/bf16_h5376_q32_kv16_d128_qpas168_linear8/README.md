# Global attention block of Gemma 3 27B, backward (bf16, hidden 5376, 32 query heads, 16 key/value heads of 128, scale 168^-0.5, linear RoPE x8)

## Census origin

- Subset `model`; model `gemma_3_27b` (`google/gemma-3-27b-it` at revision `005ad3404e59d6023443cb575daa05336842228a`,
  its `text_config`, with `Gemma3TextConfig`'s defaults for the fields it omits); phase train; direction backward.
- Block: `Gemma3Attention` (`src/transformers/models/gemma3/modeling_gemma3.py` lines 296-373 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the `full_attention` layers,
  `model.layers.{5, 11, ..., 59}.self_attn` (10 of the 62 layers). The Census v2 training inventory (MI355X, batch 1,
  4093 tokens) gives these 10 blocks 2.8% of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 5376, 32 query and 16 key/value heads of 128, `rms_norm_eps` 1e-6, softmax scale
  `query_pre_attn_scalar^-0.5` = 168^-0.5, linear RoPE (`rope_theta` 1e6, factor 8) over all 128 channels, no projection
  biases, no logit softcapping, no sliding window.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                       [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                       [seq_len, 16 heads, 128]
v = hidden_states @ v_proj_weight^T                       [seq_len, 16 heads, 128]
q = q * (mean(q^2) + 1e-6)^-0.5 * (1 + q_norm_weight)     per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                        rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(168^-0.5 q[h] k[h // 2]^T, causal) v[h // 2]
out = a @ o_proj_weight^T                                 [seq_len, 5376]
```

Inputs: `hidden_states` and `grad_out` `[batch, seq_len, 5376]`; `cos`, `sin` `[seq_len, 128]` (the model's rotary
tables, shared by the batch); `q_proj_weight` `[4096, 5376]`, `k_proj_weight`, `v_proj_weight` `[2048, 5376]`,
`o_proj_weight` `[5376, 4096]`, `q_norm_weight`, `k_norm_weight` `[128]`. Outputs: the gradients of
`sum(out * grad_out)` with respect to `hidden_states` and the six parameters, `grad_<name>` in each tensor's shape
(parameter gradients summed over the batch). Every tensor is bfloat16; nothing is mutated. Nothing the forward saved is
given: an implementation recomputes what it needs. The task's domain is the input distributions under Inputs, on which
every logit (`168^-0.5 q . k`) stays below 21.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence at a time, the attention (softmax
written out as `exp(x - max) / sum`) one block of 1024 queries at a time; nothing is rounded. Check: on seeds 11 and 12
of 1 x 128, 3 x 129, 2 x 300, 1 x 1025 and 2 x 2049 from this task's generator, Transformers' `Gemma3Attention` (layer
5, eager attention with the causal mask, float32 casts promoted to float64) matched all seven gradients to at most
8.3e-15 of each one's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma3Attention.forward` (lines 330-373 with its decorator) on its training path with the
default "sdpa" attention and the helpers it calls and takes the backward with `torch.autograd.grad` up to the output
projection's input, whose two gradients are written out as `F.linear`'s backward computes them. No production kernel
computes this block's backward with its projections, offset-weight norms and rotary embedding, so the port is the
baseline: **the score is the speedup over this PyTorch port.** It recomputes the projections, norms, rotary embedding
and attention forward, rounding where the module rounds, and is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.644 | 1.29 | 2.54 | 4.91 | 6.57 | 7.90 | 10.4 | 33.6 | 38.8 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 68 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 4096 and 4 x 8192. Correctness-only cases: 8 x 8192 (first); token counts at every residue modulo 32,
sequence lengths at every residue modulo 16, and token counts at every residue modulo 4 within each power-of-two band
from 128 up; long sequences whose last 64-, 128- and 256-row tiles hold 1 row, a few rows or one row short of a tile,
alone and in batches; short last 128-row tiles below and above 2048 tokens; lengths 1, 2 or 3 past a multiple of 512 to
4096, short (1 x 1025, 2 x 2050, 1 x 4097 to 1 x 4099) and in batches of 8; 8 x 8191, 7 x 8191 and 7 x 8189, the largest
token counts with a partial last block of every width from 16 to 256 and of 4 and 8, all `_hardtail`; odd multiples of
32 to 2048 tokens in [4096, 8192) and in [32768, 65536]; lengths one short of 144, 160, 192 and 256; odd batches of
short, mid-length and long sequences. Every correctness-only case above 1024 tokens but 8 x 8192 and the `_hardtail`
cases, and 3 x 173, 1 x 538 and 3 x 191, is `_seqtail`.

## Inputs

All drawn by `inputs.py`. Gemma 3's checkpoint is under the Gemma license, so the weights take the configuration's
`initializer_range` and the norm weights a synthetic spread, not trained statistics.

- `cos`, `sin`: the model's full-attention tables (inverse frequencies `1e6^(-2i/128) / 8`), rounded to bfloat16.
- `hidden_states`: normal, each channel scaled by `exp(0.25 z)`, normalized to unit mean square, plus a component of
  norm 3 along a random unit direction `u` (the mean direction); in 4 channels 1/32 of the tokens carry spikes of 8
  times the median channel scale.
- Weights: normal with standard deviation 0.02; `1 + q_norm_weight` and `1 + k_norm_weight` are `1.5 exp(0.1 z)`, so a
  random query-key pair's logit has a standard deviation of about 2 and neither factor is near 1 or near its weight.
- Head roles, each in 4 random key/value heads and 1 of their 2 query heads: long-range heads (rotary pairs 20 and 26
  read `u` at phases that put the largest term of their logits at distance 3000), self heads (the query rows add `m`
  times the head's key rows, `m` uniform on [0.6, 0.9]; their value rows are a tenth of the others, so the key that
  dominates a row has a small value) and slow heads (pairs 34 to 37, which turn 0.35 to 0.67 rad over 8191 positions,
  read `u` a quarter turn apart in keys and queries, a logit term growing with distance).
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient without loss scaling), times 2^12 (a
  token-sum loss's) on a fair coin per draw (68 of the 136 scored draws); then a random 1/64 of the tokens, none at a
  sequence's first position or its last 32 and at least one per draw, get zero rows (tokens left out of the loss). In
  `_hardtail` cases the batch's last 256 tokens (no zero rows there), and in `_seqtail` cases every sequence's last 4
  tokens, carry 16 times the gradient; this structure is keyed on the case-id suffix.
- On the scored draws (float64 logits from the inputs, every row of every head): the largest logit of a draw lies
  between 16.1 and 19.7; the self heads put 0.715 to 0.9998 of a query's mass on its own key (the mean over the queries
  of a draw; at most 0.061 in every other head); on the draws with sequences longer than 4000 tokens, of the mass of the
  queries at positions 4000 and later, the long-range heads put 0.675 to 0.908 on the keys 2000 to 4000 positions back
  (0.342 to 0.495 under uniform attention) and the slow heads 0.422 to 0.638 on the oldest quarter of the keys (about
  0.25 under uniform attention).

## Comparison

Every output uses `sqnr`, against the reference rounded to bfloat16, with `min_db` 32.5 (`grad_hidden_states`,
`grad_q_proj_weight`, `grad_k_proj_weight`), 38.5 (`grad_v_proj_weight`), 33.5 (`grad_o_proj_weight`) and 30.5
(`grad_q_norm_weight`, `grad_k_norm_weight`). An element-wise bound relative to the baseline's error does not fit:
implementations that round at other points than the baseline make errors independent of its own, and on
`grad_hidden_states`, with their errors doubled, they needed violation fractions of up to 6.6e-3 (Transformers' eager
attention) and 2.2e-4 (norms rounded once) at `k = 8`, more than one token row of the largest cases. Each floor is at
least 3 dB below the least accurate of the baseline and the implementations tried: the eager module (bfloat16 logits),
float32 logits and softmax with `P` and `dS` in bfloat16 for the products and `D` from the bfloat16 or float32 output or
as `rowsum(P dP)`, norms and rotary embedding rounded once, a fused input-gradient product, float32 throughout. Over the
136 scored draws and 3618 fresh ones the lowest are 35.57, 35.65, 35.61, 41.69, 37.00, 33.98 and 33.61 dB in the order
of the outputs above, all the eager module's.
