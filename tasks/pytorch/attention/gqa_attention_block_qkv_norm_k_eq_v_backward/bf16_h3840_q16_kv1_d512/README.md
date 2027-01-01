# Backward of the full-attention block of Gemma 4 12B (bf16, hidden 3840, 16 query heads, 1 key/value head of 512, values from the keys)

## Census origin

- Subset `model`; model `gemma_4_12b` (`google/gemma-4-12B` at revision `1a2c7729392586f5ecddae8807ee2ef741eabb9a`,
  the `text_config` of its `config.json`); phase train; direction backward (the vector-Jacobian product of the block).
- Block: `Gemma4UnifiedTextAttention` in its 8 `full_attention` layers (`model.layers.{5, 11, ..., 47}`), which have
  `attention_k_eq_v`, `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` lines 330-440 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2 training inventory (MI355X,
  batch 1, 4093 tokens) gives these 8 blocks 7.1% of the model's training floor, 69% of it in the backward.
- Configuration: hidden size 3840, 16 query heads and `num_global_key_value_heads` 1 of `global_head_dim` 512, no
  value projection (the values are the key projection's output, normalized without a weight), `rms_norm_eps` 1e-6,
  "proportional" RoPE with `rope_theta` 1e6 and `partial_rotary_factor` 0.25, no projection biases, attention scale 1,
  no window.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q     = hidden_states @ q_proj_weight^T                  [seq_len, 16 heads, 512]
k_raw = hidden_states @ k_proj_weight^T                  [seq_len, 1 head, 512]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight          per head, over its 512 channels
k = k_raw * (mean(k_raw^2) + 1e-6)^-0.5 * k_norm_weight
v = k_raw * (mean(k_raw^2) + 1e-6)^-0.5                  no weight: the values are the normalized raw keys
q = q * cos + rotate_half(q) * sin                       rotate_half(x) = [-x[256:], x[:256]]; k likewise
a[h] = softmax(q[h] k^T, causal) v                       every query head reads the one key/value head; scale 1
out = a @ o_proj_weight^T                                [seq_len, 3840]
```

Inputs: the forward's (`hidden_states` `[batch, seq_len, 3840]`, `cos` and `sin` `[seq_len, 512]` shared by the batch,
the two halves of each row equal, `q_proj_weight` `[8192, 3840]`, `k_proj_weight` `[512, 3840]`, `o_proj_weight`
`[3840, 8192]`, `q_norm_weight` and `k_norm_weight` `[512]`) and `grad_out` `[batch, seq_len, 3840]`. Outputs: the
gradients of `sum(out * grad_out)` with respect to `hidden_states` and the five parameters, `grad_<name>` in each
tensor's shape (parameter gradients summed over the batch; `k_raw`'s gradient collects the key's and the value's).
Every tensor is bfloat16; nothing is mutated; nothing the forward saved is given. The epsilon and the scale are
constants of the task. The norms bound every logit by 512 R max|`q_norm_weight`| max|`k_norm_weight`|, R = 1 +
361/65536 the largest cos^2 + sin^2 of the bfloat16 tables; the task's domain is norm weights that keep this bound at
most 72, where no logit, and no row's sum of `exp(logit)` over up to 8192 keys, leaves float32's range.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence and block of 1024 queries at a time
(softmax written out as `exp(x - max) / sum`); nothing is rounded. Check: on CPU draws of this task's generator (seeds
11 and 12 of 1 x 130, 3 x 129, 2 x 300, 1 x 1025, 2 x 2049 `_seqtail` and 2 x 133 `_hardtail`), Transformers'
`Gemma4UnifiedTextAttention` (layer 5, eager attention, float32 casts promoted to float64), differentiated with
`torch.autograd.grad`, matched all six gradients to at most 5.6e-15 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `Gemma4UnifiedTextAttention.forward` (lines 380-440, without its decorator) on its training
path with the model's default "sdpa" attention and the helpers it calls, and takes the backward with
`torch.autograd.grad` through the forward up to the output projection's input; the output projection's two gradients
are written out as autograd computes them, without its forward output. The forward rounds where the module rounds
(bfloat16 projections, norms in float32 rounded once, rotary embedding in bfloat16, `scaled_dot_product_attention` with
`is_causal` over the repeated key/value head). No production kernel computes this block's backward with its
projections, three norms and rotary embedding, so the port is the baseline: **the score is the speedup over this
PyTorch port.** It is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.677 | 1.31 | 3.38 | 8.17 | 9.59 | 11.6 | 23.8 | 56.0 | 90.7 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 85 cases. Nine performance cases, those of
the table above (128 to 32768 tokens, with the inventory point 1 x 4093). Correctness-only cases: 8 x 8192; sequence
lengths and token counts at every residue modulo 32, and token counts at every residue modulo 4 within each power-of-two
band from 128 up ([128, 256) to [32768, 65536]); long sequences whose last 64-, 128- and 256-row tiles hold 1 row
(1 x 7937, 6 x 7425), a few rows (1 x 7683, 8 x 7172) or one row short of a tile (1 x 7935, 7 x 7423); sequences whose
last 512- to 4096-row chunks hold 1 to 3 rows (1 x 513, 2 x 1026, 2 x 4097, 1 x 4098, 1 x 4099, 6 x 6145, 3 x 7171);
8 x 8191 and 7 x 8191, the largest token counts with a partial last block of every width from 16 to 256 and of 4 and 8,
and 7 x 8189, all `_hardtail`; odd multiples of 32 to 2048 tokens in [4096, 8192) and in [32768, 65536]; lengths one
short of 144, 160, 192 and 256; odd batches; 1 x 200 and 6 x 5004 `_spreadnorm`. The long partial-tile and partial-chunk
cases, and every correctness-only case above 2048 tokens that is not `_hardtail` and whose token count is 2 or 3 modulo
4 or has a residue modulo 32 no case of at most 2048 tokens has, are `_seqtail`.

## Inputs

All drawn by `inputs.py`. Weight scales follow per-tensor statistics of the trained checkpoint's full-attention layers
(`google/gemma-4-12B` at the pinned revision, Apache-2.0, read once from its safetensors files).

- `cos`, `sin`: the model's full-attention tables (64 frequencies `1e6^(-2i / 512)`, the other 192 zero), in bfloat16.
- `hidden_states`: the input RMS norm's output: normal, channels scaled by `exp(0.25 z)` (z standard normal), unit mean
  square, plus a component of norm 3 along a random direction `u` (the residual stream's mean direction), all times 41
  (the trained `input_layernorm` weights' median RMS); 1 in 32 tokens of 4 channels spike to 8 times the median scale.
  Every projected head's sum of squares passes float16's range (at least 5.8e5 on the scored draws).
- Weights: normal with standard deviations 0.0163 (`q_proj`, `k_proj`) and 0.0110 (`o_proj`); both norm weights are
  `0.25 exp(0.1 z)`, z limited to [-4, 4]: the trained values (1.0 and 0.0625, every channel of a layer equal) split
  evenly, so neither lies near 1.
- Self heads: 2 random query heads mix the key rows into their own (a share uniform on [0.25, 0.32]) and put 21.4% to
  98.6% of a query's mass on its own key on average (the other heads at most 5.6%), so a sequence's last keys, which
  only its last queries read, carry key and value gradient; the other heads spread their mass over the causal prefix.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss without loss scaling), times 2^12 (a token-sum
  loss) on a fair coin per draw, drawn after every other input but the zero rows (96 of the 170 scored draws); then a
  random 1/64 of the tokens (none at a sequence's first position or its last 32, at least one per draw) get zero rows.
- Suffix-keyed structure (cases added later do not carry it): `_hardtail` gives the batch's last 256 tokens 16 times the
  `grad_out`, its last 4 tokens a further 4 times, and no zero rows; `_seqtail` gives every sequence's last 4 tokens 16
  times the `grad_out`; `_spreadnorm` sets both norm weights to two levels four times apart (0.36 where their z is
  positive, else 0.09; logit bound 66.5).
- Logits: the bound is 53.1 to 66.5 on the scored draws; the largest logit (float64 from the inputs, every row of every
  scored draw) is 11.84 to 16.04 per draw.

## Comparison

Every output uses `sqnr`, against the reference rounded to bfloat16, with `min_db` 37 (`grad_hidden_states`), 37
(`grad_q_proj_weight`), 37.5 (`grad_k_proj_weight`), 38.5 (`grad_o_proj_weight`), 36 (`grad_q_norm_weight`) and 36
(`grad_k_norm_weight`). An element-wise bound relative to the baseline's error does not fit: implementations rounding at
other points than the baseline make independent errors of similar size, so with their errors doubled the flash-style
kernels that take `D` from the bfloat16 output (FlashAttention-2's) needed 2.19e-4 of `grad_hidden_states`' elements
over the bound at `k = 8`, several token rows at the largest cases, and Transformers' eager attention, which rounds the
logits to bfloat16, needs `k` = 16.0 without doubling. Each floor is at least 3 dB below the least accurate of the
baseline, the eager module and implementations with float32 logits and softmax (probabilities and their gradients in
bfloat16 or float32; `D` from the float32 or bfloat16 output or as `rowsum(P dP)`; norms and rotary embedding rounded
where the module rounds them or once; float32 throughout), over the 170 scored draws and 1968 fresh ones. The eager
module is the least accurate on every output (lowest 40.511, 40.373, 40.735, 41.996, 39.638 and 39.087 dB in the order
above); the baseline's lowest on the scored draws are 42.768, 42.158, 43.336, 46.040, 41.390 and 40.253 dB.
