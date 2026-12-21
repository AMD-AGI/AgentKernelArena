# Full-attention block of Gemma 3n E4B, backward (bf16, hidden 2048, 8 query heads, 2 key/value heads of 256)

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`,
  its `text_config`); phase train; direction backward.
- Block: `Gemma3nTextAttention` (`src/transformers/models/gemma3n/modeling_gemma3n.py` lines 1162-1257 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the `full_attention` layers that compute
  their own keys and values, `model.layers.{4, 9, 14, 19}.self_attn`. The Census v2 training inventory (MI355X, batch 1,
  4093 tokens) gives these 4 blocks 1.09% of the model's training floor, 68% of it in the backward.
- Configuration: hidden size 2048, 8 query and 2 key/value heads of 256, `rms_norm_eps` 1e-6, softmax scale 1.0,
  `rope_theta` 1e6 over all 256 channels, no projection biases, no sliding window.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                     [seq_len, 8 heads, 256]
k = hidden_states @ k_proj_weight^T                     [seq_len, 2 heads, 256]
v = hidden_states @ v_proj_weight^T                     [seq_len, 2 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight         per head, over its 256 channels; k likewise with k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                         per head, no weight
q = q * cos + rotate_half(q) * sin                      rotate_half(x) = [-x[128:], x[:128]]; k likewise
a[h] = softmax(q[h] k[h // 4]^T, causal) v[h // 4]      scale 1: no 1/sqrt(256)
out = a @ o_proj_weight^T                               [seq_len, 2048]
```

Inputs: `hidden_states` and `grad_out` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 256]` (the model's
full-attention rotary tables, shared by the batch, equal halves); `q_proj_weight` `[2048, 2048]`, `k_proj_weight`,
`v_proj_weight` `[512, 2048]`, `o_proj_weight` `[2048, 2048]`, `q_norm_weight`, `k_norm_weight` `[256]`. Outputs: the
gradients of `sum(out * grad_out)` with respect to `hidden_states` and the six parameters, `grad_<name>` in each
tensor's shape (parameter gradients summed over the batch). Every tensor is bfloat16; nothing is mutated. Nothing the
forward saved is given: an implementation recomputes what it needs. The norms bound every logit by 256 R
max|`q_norm_weight`| max|`k_norm_weight`|, R = 1 + 361/65536 the largest cos^2 + sin^2 of the bfloat16 tables (the
longer cases' tables reach it). The task's domain is norm weights that keep this bound at most 72 (on the scored draws
it is at most 65.1), as trained norm weights keep attention moderate (Inputs): there no logit, and no row's sum of
`exp(logit)` over up to 8192 keys, leaves float32's range.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence at a time, the attention (softmax
written out as `exp(x - max) / sum`) one block of 1024 queries at a time and the output projection's gradients written
out; nothing is rounded. Check: on seeds 11 and 12 of 1 x 128, 3 x 129, 2 x 300, 1 x 1025 and 2 x 2049 from this task's
generator, Transformers' `Gemma3nTextAttention` (layer 4, eager attention with the causal mask, float32 casts promoted
to float64) matched all seven gradients to at most 6.4e-15 of each one's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma3nTextAttention.forward` (lines 1200-1257 with its decorator) on its training path with
the default "sdpa" attention and the helpers it calls (`Gemma3nRMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`,
`sdpa_attention_forward`) and takes the backward with `torch.autograd.grad` up to the output projection's input, whose
two gradients are written out as `F.linear`'s backward computes them (its forward output is not computed). No production
kernel computes this block's backward with its projections, three norms and rotary embedding, so the port is the
baseline: **the score is the speedup over this PyTorch port.** It recomputes the projections, norms, rotary embedding
and attention forward, rounding where the module rounds (PyTorch's flash-attention kernels on the MI355X), and is
bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.511 | 0.706 | 1.39 | 2.86 | 2.82 | 3.48 | 6.33 | 14.5 | 18.1 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 73 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 4096 and 4 x 8192. Correctness-only cases: 8 x 8192 (full logits past 2^31 elements); token counts at
every residue modulo 32, sequence lengths at every residue modulo 16, and token counts at every residue modulo 4 within
each power-of-two band from 128 up ([128, 256) to [32768, 65536]); long sequences whose last 64-, 128- and 256-row tiles
hold 1 row (1 x 7937, 6 x 7425), a few rows (1 x 7683, 8 x 7172) or one row short of a tile (1 x 7935, 7 x 7423);
lengths 1, 2 or 3 past a multiple of 1024 (1 x 1025, 2 x 1026, 3 x 1027, 8 x 7169), 2048 (2 x 2049) and 4096 (1 x 4097,
1 x 4098, 8 x 4099), so that a last chunk of 512 to 4096 rows holds 1 to 3 rows; 8 x 8191 and 7 x 8191, the largest
token counts with a partial last block of every width from 16 to 256 and of 4 and 8, and 7 x 8189, all `_hardtail`; odd
multiples of 32 to 2048 tokens in [4096, 8192) and in [32768, 65536]; lengths one short of 144, 160, 192 and 256; odd
batches of short, mid-length and long sequences. The long partial-tile cases, the chunk-tail cases but 1 x 1025 and
2 x 1026, and every correctness-only case above 2048 tokens that is not `_hardtail` and whose token count is 2 or 3
modulo 4 or has a residue modulo 32 no case of at most 2048 tokens has, are `_seqtail`.

## Inputs

All drawn by `inputs.py`. Gemma 3n's checkpoint is under the Gemma license, so the weights take the configuration's
`initializer_range` and the hidden states the input norm's initialization, not trained statistics.

- `cos`, `sin`: `Gemma3nRotaryEmbedding`'s full-attention tables, rounded to bfloat16.
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.25 z)` (z standard normal),
  normalized to unit mean square, plus a component of norm 3 along a random unit direction `u` (the residual stream's
  mean direction); in 4 random channels a random 1/32 of the tokens carry spikes of 8 times the median channel scale.
- Weights: normal with standard deviation 0.02. `q_norm_weight` is `0.5 exp(0.1 z)` and `k_norm_weight`
  `0.25 exp(0.1 z)`: their product, about 0.125, keeps a random query-key pair's logit at a standard deviation of about
  2 (attention in a trained model stays moderate), and neither weight's mean is near 1.
- Long-range heads: in one random key/value head, rotary pairs 60 and 72 of the keys and of 2 of its 4 query heads read
  `u` at phases that put the largest term of their logits at distance 3000. Self heads: in the other key/value head, 2
  of its 4 query heads add `m` times that head's key rows to their own (`m` uniform on [0.3, 0.5]).
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient without loss scaling), times 2^12 (a
  token-sum loss's) on a fair coin per draw (73 of the 146 scored draws); then a random 1/64 of the tokens, none at a
  sequence's first position or its last 32, and at least one per draw, get a zero row (tokens left out of the loss). In
  `_hardtail` cases the batch's last 256 tokens, and in `_seqtail` cases every sequence's last 4 tokens, carry 16 times
  the gradient (no zero rows there); this structure is keyed on the case-id suffix.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): the largest logit of a
  draw lies between 14.4 and 21.1; the two self heads put 0.401 to 0.999 of a query's mass on its own key (the mean over
  the queries of a draw; at most 0.062 in every other head), and on the draws with sequences longer than 4000 tokens the
  two long-range heads put 0.710 to 0.893 of the mass of the queries at positions 4000 and later on the keys 2000 to
  4000 positions back (0.342 to 0.495 under uniform attention).

## Comparison

Every output uses `sqnr`, against the reference rounded to bfloat16, with `min_db` 35.5 (`grad_hidden_states`), 33.5
(`grad_q_proj_weight`, `grad_k_proj_weight`), 37.5 (`grad_v_proj_weight`, `grad_o_proj_weight`) and 32
(`grad_q_norm_weight`, `grad_k_norm_weight`). An element-wise bound relative to the baseline's error does not fit:
implementations rounding at other points than the baseline make independent errors of similar size, so with their errors
doubled they needed `k` above 8 at a violation fraction of 2e-5 for every output, and the norm weights' gradients failed
the bias test's fallback at `k = 8` on scored draws. Each floor is at least 3 dB below the least accurate of the
baseline and implementations with float32 logits and softmax (probabilities and their gradients in bfloat16 or float32;
`D` from the bfloat16 or float32 output or as `rowsum(P dP)`; norms and rotary embedding rounded where the module rounds
them or once; a fused input-gradient product; float32 throughout), over the 146 scored draws and 4846 fresh ones (lowest
40.600, 37.519, 37.278, 44.523, 44.518, 35.228 and 35.226 dB, in the order of the outputs above). Transformers' module
with eager attention, which rounds the logits to bfloat16, is not in that set: it passes every one of those draws, its
`grad_q_norm_weight` at 33.50 dB at its lowest.
