# Full-attention block of Gemma 3n E4B over reused keys and values, backward (bf16, hidden 2048, 8 query heads, 2 stored key/value heads of 256)

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`,
  its `text_config`); phase train; direction backward.
- Block: `Gemma3nTextAttention` (`src/transformers/models/gemma3n/modeling_gemma3n.py` lines 1162-1257 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the `full_attention` layers that reuse the
  keys and values layer 19 stores, `model.layers.{24, 29, 34}.self_attn` (no key or value projection; line 1223 reads
  `shared_kv_states["full_attention"]`). The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives these 3
  blocks 0.59% of the model's training floor, 67% of it in the backward.
- Configuration: hidden size 2048, 8 query heads of 256 over 2 stored key/value heads, `rms_norm_eps` 1e-6, softmax
  scale 1.0, `rope_theta` 1e6 over all 256 channels, no projection biases, no sliding window.

## Interface

The forward, per sequence (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                     [seq_len, 8 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight         per head, over its 256 channels
q = q * cos + rotate_half(q) * sin                      rotate_half(x) = [-x[128:], x[:128]]
a[h] = softmax(q[h] k[h // 4]^T, causal) v[h // 4]      k = key_states, v = value_states; scale 1: no 1/sqrt(256)
out = a @ o_proj_weight^T                               [seq_len, 2048]
```

Inputs: `hidden_states`, `grad_out` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 256]` (the model's
full-attention rotary tables, shared by the batch, equal halves); `key_states`, `value_states` `[batch, 2, seq_len,
256]` (the storing layer's normalized, rotated keys and normalized values, contiguous); `q_proj_weight`,
`o_proj_weight` `[2048, 2048]`, `q_norm_weight` `[256]`. Outputs: the gradients of `sum(out * grad_out)` with respect
to the inputs but `cos`, `sin` and `grad_out`, `grad_<name>` in each tensor's shape (parameter gradients summed over
the batch; `grad_key_states` and `grad_value_states` are this layer's share of what the stored keys and values
receive). Every tensor is bfloat16; nothing is mutated. Nothing the forward saved is given. The task's domain is what
`inputs.py` draws (Inputs), where attention stays moderate (on the scored draws the largest logit is 20.68): no logit,
and no row's sum of `exp(logit)` over up to 8192 keys, leaves float32's range.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence and one block of 1024 queries at a
time (softmax written out as `exp(x - max) / sum`); nothing is rounded. Check: on seeds 11 and 12 of 1 x 128, 3 x 129,
2 x 300, 1 x 1025 and 2 x 2049 from this task's generator, Transformers' `Gemma3nTextAttention` (layer 24, the keys and
values given as `shared_kv_states`, eager attention with the causal mask, float32 casts promoted to float64) matched
all six gradients to at most 6.8e-15 of each one's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma3nTextAttention.forward` (lines 1200-1257 with its decorator) in a layer that reuses
keys and values, on its training path with the default "sdpa" attention and the helpers it calls
(`Gemma3nRMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`, `sdpa_attention_forward`), and takes the backward
with `torch.autograd.grad` up to the output projection's input, whose two gradients are written out as `F.linear`'s
backward computes them. No production kernel computes this block's backward with its projections, query norm and
rotary embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.** It recomputes the
q projection, norm, rotary embedding and attention forward, rounding where the module rounds (PyTorch's
flash-attention kernels on the MI355X), and is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.293 | 0.436 | 1.07 | 2.42 | 2.22 | 2.86 | 5.72 | 12.5 | 15.8 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 73 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 4096 and 4 x 8192. Correctness-only cases: 8 x 8192 (full logits past 2^31 elements); token counts at
every residue modulo 32, sequence lengths at every residue modulo 16, and token counts at every residue modulo 4 in
each power-of-two band from 128 up; long sequences whose last 64-, 128- and 256-row tiles hold 1 row (1 x 7937,
6 x 7425), a few rows (1 x 7683, 8 x 7172) or one row short of a tile (1 x 7935, 7 x 7423); lengths 1, 2 or 3 past a
multiple of 1024 (1 x 1025, 2 x 1026, 3 x 1027, 8 x 7169), 2048 (2 x 2049) and 4096 (1 x 4097, 1 x 4098, 8 x 4099);
8 x 8191 and 7 x 8191, the largest token counts with a partial last block of every width from 16 to 256 and of 4 and 8,
and 7 x 8189, all `_hardtail`; odd multiples of 32 to 2048 tokens in [4096, 8192) and in [32768, 65536]; lengths one
short of 144, 160, 192 and 256; odd batches of short, mid-length and long sequences. 25 correctness-only cases, the long
partial-tile and most chunk-tail cases among them, are `_seqtail` (Inputs).

## Inputs

All drawn by `inputs.py`. Gemma 3n's checkpoint is under the Gemma license, so the weights take the configuration's
`initializer_range` and the hidden states the input norm's initialization.

- `cos`, `sin`: `Gemma3nRotaryEmbedding`'s full-attention tables, rounded to bfloat16.
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.25 z)` (z standard normal),
  normalized to unit mean square, plus a component of norm 3 along a random unit direction `u` (the residual stream's
  mean direction); in 4 random channels a random 1/32 of the tokens carry spikes of 8 times the median channel scale.
- `key_states`, `value_states`: the storing layer's, from an input drawn like `hidden_states` (same channel scales,
  `u` and spike channels) whose normal part is 0.8 times this layer's plus 0.6 times an independent draw: its k and v
  projections (normal, standard deviation 0.02) in bfloat16, each head RMS-normalized in float32, the keys times a key
  norm weight `0.25 exp(0.1 z)`, rounded to bfloat16, the keys rotated in bfloat16, as the module computes them.
- Weights: normal with standard deviation 0.02. `q_norm_weight` is `0.5 exp(0.1 z)`: with the keys' norm weight it
  keeps a random query-key pair's logit at a standard deviation of about 2, and its mean is not near 1.
- Long-range heads: in one random key/value head, rotary pairs 60 and 72 of the keys and of 2 of its 4 query heads read
  `u` at phases that put the largest term of their logits at distance 3000. Self heads: in the other, 2 query heads add
  `m` times the storing layer's key projection rows of that head to their own (`m` uniform on [0.4, 0.6]).
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss without loss scaling), times 2^12 (a token-sum
  loss) on a fair coin per draw (80 of the 146 scored draws); a random 1/64 of the tokens, none at a sequence's first
  position or its last 32, at least one per draw, get a zero row (tokens left out of the loss). In `_hardtail` cases the
  batch's last 256 tokens, and in `_seqtail` cases every sequence's last 4 tokens, carry 16 times the gradient (no zero
  rows there), keyed on the case-id suffix.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): the largest logit of a
  draw lies between 15.4 and 20.7; the two self heads put 0.428 to 0.997 of a query's mass on its own key (the mean
  over the queries of a draw; at most 0.063 in every other head), and on the draws with sequences longer than 4000
  tokens the two long-range heads put 0.694 to 0.901 of the mass of the queries at positions 4000 and later on the keys
  2000 to 4000 positions back (0.342 to 0.495 under uniform attention).

## Comparison

Every output uses `sqnr` (against the reference rounded to bfloat16) with `min_db` 35 (`grad_hidden_states`,
`grad_key_states`, `grad_q_proj_weight`), 38 (`grad_value_states`), 38.5 (`grad_o_proj_weight`) and 33.5
(`grad_q_norm_weight`). A bound relative to the baseline's error per element does not fit: implementations rounding at
other points make independent errors of similar size, and with their errors doubled they failed `baseline_relative` at
`k = 8` and a violation fraction of 2e-5 on scored draws for every output. Each floor is at least
3 dB below the least accurate of the baseline, Transformers' module with eager attention (bfloat16 logits) and
implementations with float32 logits and softmax (probabilities and their gradients in bfloat16 or float32; `D` from the
bfloat16 or float32 output or as `rowsum(P dP)`; norm and rotary embedding rounded where the module rounds them or
once; intermediate gradients or the attention output kept in float32 for the products; float32 throughout), over the
146 scored draws and 10100 fresh ones, where the least accurate, the eager module, reaches 38.194
(`grad_hidden_states`), 38.014 (`grad_key_states`), 41.365 (`grad_value_states`), 38.245 (`grad_q_proj_weight`),
41.895 (`grad_o_proj_weight`) and 36.760 dB (`grad_q_norm_weight`).
