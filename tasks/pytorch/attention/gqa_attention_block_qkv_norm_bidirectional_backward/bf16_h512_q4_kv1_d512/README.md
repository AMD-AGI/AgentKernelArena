# Full-attention block of EmbeddingGemma 2, backward (bf16, hidden 512, 4 query heads, 1 key/value head of 512, bidirectional)

## Census origin

- Subset `model`; model `embeddinggemma_2` (`google/embeddinggemma-2` at revision
  `f9972ac22e696a105c482202646979e33e4b5a1e`, the `text_config` of its `config.json`); phase train; direction backward.
- Block: `EmbeddingGemma2Attention` in the text encoder's 4 `full_attention` layers
  (`layers.{5, 11, 17, 23}.self_attn`), `src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py` lines
  309-389 (with its decorator) of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. The Census v2
  training inventory (MI355X, encoders at batch 32 x 512 tokens) gives these 4 blocks 10.4% of the model's training
  floor, 69% of it in the backward.
- Configuration: hidden size 512, 4 query heads, `per_layer_config` head dim 512 and 1 key/value head, `rms_norm_eps`
  1e-6, default RoPE (`rope_theta` 1e6, all 512 channels), no biases, scale 1, no window. An encoder: every token
  attends to every token of its sequence (without padding, `create_bidirectional_mask` gives no mask).

## Interface

The vector-Jacobian product of the block's forward, per sequence of `seq_len` tokens (training: no padding, dropout 0,
positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                     [seq_len, 4 heads, 512]
k = hidden_states @ k_proj_weight^T                     [seq_len, 1 head, 512]
v = hidden_states @ v_proj_weight^T                     [seq_len, 1 head, 512]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight         per head, over its 512 channels
k = k * (mean(k^2) + 1e-6)^-0.5 * k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                         no weight
q = q * cos + rotate_half(q) * sin                      rotate_half(x) = [-x[256:], x[:256]]; k likewise
a[h] = softmax(q[h] k^T) v                              every query head reads the one key/value head; scale 1,
                                                        over every key of the sequence (no causal mask)
out = a @ o_proj_weight^T                               [seq_len, 512]
```

Inputs: the forward's (`hidden_states` `[batch, seq_len, 512]`; `cos`, `sin` `[seq_len, 512]`, shared by the batch;
`q_proj_weight` `[2048, 512]`, `k_proj_weight`, `v_proj_weight` `[512, 512]`, `o_proj_weight` `[512, 2048]`,
`[out, in]`; `q_norm_weight`, `k_norm_weight` `[512]`) and `grad_out` `[batch, seq_len, 512]`. Outputs: `grad_<name>`
for `hidden_states` and the six weights, in their shapes; the tables get none. Every tensor is bfloat16; nothing is
mutated or saved from a forward. The epsilon and the scale are constants. The norms bound every logit by 512 R
max|`q_norm_weight`| max|`k_norm_weight`|, R = 1 + 361/65536 the largest cos^2 + sin^2 of the bfloat16 tables (reached
from 131 positions); the domain is norm weights that keep it at most 72, where no logit or row sum of `exp(logit)`
leaves float32's range. How a kernel computes the gradients is free.

## Reference

`reference.py` takes `torch.autograd.grad` through the float64 forward, one sequence and one block of 1024 queries at a
time (softmax written out as `exp(x - max) / sum`); nothing is rounded. Check: on both scored draws of 1 x 128, 3 x 320,
7 x 149, 2 x 1026, 4 x 2048, 1 x 4097 and 1 x 8192, `torch.autograd.grad` through Transformers'
`EmbeddingGemma2Attention` (layer 5, eager attention, no mask, float32 casts promoted to float64) matched every output
to at most 7.6e-15 of its largest element.

## Baseline

`baseline/kernel.py` ports `EmbeddingGemma2Attention.forward` (lines 350-389) on its training path with Transformers'
`eager` attention and the functions it calls (`EmbeddingGemma2RMSNorm.forward`, `rotate_half`, `apply_rotary_pos_emb`,
`repeat_kv`, `eager_attention_forward`, no mask), and takes the backward with `torch.autograd.grad` through the forward
up to the output projection's input; that projection's two gradients are written out, without its forward output. The
forward rounds where the module rounds (bfloat16 projections, norms in float32 rounded once, bfloat16 rotary embedding
and logits, softmax in float32 rounded to bfloat16). The attention runs on groups of sequences whose logits hold at most
2^30 elements. No production kernel computes this block's backward with its projections, three norms and rotary
embedding, so the port is the baseline: **the score is the speedup over this PyTorch port.** It is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 512 | 8 x 512 | 32 x 512 | 64 x 512 | 1 x 2048 | 4 x 2048 | 1 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.497 | 0.584 | 1.32 | 3.63 | 6.71 | 1.06 | 2.97 | 6.28 | 24.1 |

## Workloads

`batch` 1-64 sequences of `seq_len` 128-8192 tokens, 77 cases. Nine performance cases (above), from 128 to 32768 tokens.
Correctness-only cases: the axes' maxima with partial last tiles (up to 64 x 8191); attention logits just below and just
past 2^31 elements (8 x 8191, 9 x 7725); sequence lengths and token counts at every residue modulo 32, token counts at
every residue modulo 4 in each power-of-two band from [128, 256) to [32768, 65536), and last 128-token tiles of 1-3,
17-32, 33-63, 65-96 and 97-127 tokens, short and long; sequences whose last 64-, 128- and 256-row tiles hold 1 row, a
few rows or one row short of a tile, short and up to 8191 tokens, alone and in batches; sequences whose last 512- to
4096-row chunks hold 1 to 7 rows (lengths 513 to 7683, alone and in batches); sequence lengths that are odd multiples of
64, 128, 256, 512, 1024 and 2048 (192 to 8128); odd batches of short, mid-length and long sequences; two `_sharp` cases
(1 x 333, 8 x 7777; Inputs). Every correctness-only case of 2048 tokens or more is `_seqtail` (Inputs). The largest
timed case has 32768 tokens, the largest checked one 524224.

## Inputs

All drawn by `inputs.py`; the scales are set beside per-tensor statistics of the trained checkpoint's full-attention
layers (`google/embeddinggemma-2` at the pinned revision, Apache-2.0).

- `cos`, `sin`: the model's full-attention tables (frequencies `1e6^(-2i / 512)`, i < 256), in bfloat16.
- `hidden_states`: the input RMS norm's output: normal, each channel scaled by `exp(0.25 z)` (z standard normal), unit
  mean square, plus a component of norm 3 along a random direction `u` (the residual stream's mean direction), all times
  3 (the trained `input_layernorm` weights' medians are 2.45 to 3.37); in 4 random channels a random 1/32 of the tokens
  carry spikes of 8 times the median channel scale.
- Weights: normal with standard deviations 0.043 (`q_proj`), 0.034 (`k_proj`), 0.045 (`v_proj`) and 0.0228 (`o_proj`)
  (trained: 0.0423-0.0461 for q, k and v, whose scale the norms remove; 0.0212-0.0231 for o); both norm weights are
  `0.25 exp(0.1 z)`, z limited to [-4, 4]: the trained values (1.0 and 0.0625) split evenly, the same product, so
  neither lies near 1.
- Self heads: 2 random query heads mix the key rows into their own (a share uniform on [0.25, 0.32]) and put 17.8% to
  97.3% of a query's mass on its own key on average over a draw's queries (the other heads at most 1.2%; draws without
  `_sharp`), so a sequence's last keys carry key and value gradient through its last queries. The other 2 heads spread
  their mass over the whole sequence.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss without loss scaling), times 2^12 (a token-sum
  loss) on a fair coin per draw drawn after every other input but the zero rows (77 of the 154 scored draws, 23 of the
  46 with 16384 tokens or more); then a random 1/64 of the tokens (none at a sequence's first position or its last 32,
  at least one per draw) get zero rows. In `_seqtail` cases every sequence's last 4 tokens carry 16 times that gradient,
  so each sequence's last queries and keys weigh more in the gradients' sums.
- `_sharp` cases: the first self head's query rows are its key rows, the second's are as drawn, and both norm weights
  are `exp(0.02 z)` scaled to a logit bound of 71.5 (before bfloat16 rounding): that head's own-key logits near the
  domain's edge.
- Logits: the bound is 51.8 to 71.7 on the scored draws; the largest logit (float64 from the inputs, every row of every
  scored draw) is 12.118 to 16.261 per draw, 62.392 to 63.603 on the `_sharp` draws.

## Comparison

Every output uses `sqnr`, against the reference rounded to bfloat16, with `min_db` 34 (`grad_hidden_states`), 31.5
(`grad_q_proj_weight`, `grad_k_proj_weight`), 37 (`grad_v_proj_weight`, `grad_o_proj_weight`) and 31
(`grad_q_norm_weight`, `grad_k_norm_weight`), instead of the default `baseline_relative`. Implementations that round
elsewhere make independent errors: under `baseline_relative` at `k` 8 with no violations they fail up to 13 of 24 scored
draws (12 cases) on `grad_q_proj_weight` (largest errors 4.58 times that bound), and the norm weights' gradients trip
its bias test. The rule: each floor is at least 3 dB below the least accurate of the baseline and every implementation
tried (the SDPA module; flash-style kernels with float32 logits, the probabilities in bfloat16 or float32, `D` from
either output or as `rowsum(P dP)`, `dS` in bfloat16; the projections, norms and rotary embedding in float32 rounded
once; float32 throughout), over the 154 scored draws and 11984 fresh ones. Their lowest are 37.232, 34.914, 34.911,
40.525, 40.623, 34.475 and 34.434 dB in the order above; the baseline's lowest on the scored draws are 37.308, 35.038,
35.042, 40.525, 40.623, 35.262 and 34.865 dB. The `_seqtail` cases give each sequence's last rows the weight a
whole-output SQNR needs to see its tail.
