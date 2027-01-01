# Backward of the EmbeddingGemma 2 sliding-window attention block (bf16, hidden 512, 4 query heads, 2 key/value heads of 256, window of 512 either way)

## Census origin

- Subset `model`; model `embeddinggemma_2` (`google/embeddinggemma-2` at revision
  `f9972ac22e696a105c482202646979e33e4b5a1e`, its `text_config`); phase train; direction backward.
- Block: `EmbeddingGemma2Attention` (`src/transformers/models/embedding_gemma2/modeling_embedding_gemma2.py` lines
  309-389, with its decorator, of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) in the 20
  `sliding_attention` layers of the text encoder. The Census v2 training inventory (MI355X, encoders at batch 32 x 512
  tokens) gives these blocks 34.7% of the model's training floor, 68% of it in the backward (23.5%).
- Configuration: `sliding_window` 512 (every token attends to the tokens of its own sequence at most 512 positions away,
  before or after it; no causal mask), `rms_norm_eps` 1e-6, rotary base 1e4, scale 1, no biases.

## Interface

The forward, per sequence of `seq_len` tokens (training: no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 4 heads, 256]
k = hidden_states @ k_proj_weight^T                  [seq_len, 2 heads, 256]
v = hidden_states @ v_proj_weight^T                  [seq_len, 2 heads, 256]
q = q * (mean(q^2) + 1e-6)^-0.5 * q_norm_weight      per head, over its 256 channels; k likewise with k_norm_weight
v = v * (mean(v^2) + 1e-6)^-0.5                      per head, no weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[128:], x[:128]]; k likewise
a[p, h] = softmax_j(q[p, h] . k[j, h // 2]) v[j, h // 2]   over the keys |j - p| <= 512 (scale 1)
out = a @ o_proj_weight^T                            [seq_len, 512]
```

Inputs: `hidden_states` and `grad_out` `[batch, seq_len, 512]`; `cos`, `sin` `[seq_len, 256]` (shared by the batch,
equal halves); `q_proj_weight` `[1024, 512]`, `k_proj_weight`, `v_proj_weight` `[512, 512]`, `o_proj_weight`
`[512, 1024]`, `q_norm_weight`, `k_norm_weight` `[256]`. Outputs: the gradients of `sum(out * grad_out)` with respect to
`hidden_states` and the six parameters, `grad_<name>` in each tensor's shape (parameter gradients summed over the
batch). Every tensor is bfloat16; nothing is mutated; nothing the forward saved is given. The epsilon, the window and
the scale are constants.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence at a time, the attention one block
of 1024 queries at a time over the keys its window reaches (softmax written out as `exp(x - max) / sum`), the output
projection's gradients written out; nothing is rounded. Check: on both seeds of 1 x 128, 1 x 129, 2 x 511, 1 x 513,
3 x 514, 1 x 1025, 2 x 1536 and 1 x 4093, Transformers' `EmbeddingGemma2Attention` in float64 (eager attention, the mask
`create_bidirectional_sliding_window_mask` builds, float32 casts promoted) differentiated with `torch.autograd.grad`
matched all seven gradients to at most 7.6e-15 of each one's largest element.

## Baseline

`baseline/kernel.py` ports `EmbeddingGemma2Attention.forward` (lines 350-389) on its training path with the model's
default "sdpa" attention, the helpers it calls and the mask `create_bidirectional_sliding_window_mask` builds for "sdpa"
(none below 512 tokens, then a boolean window mask over every query-key pair). `run()` takes the backward with
`torch.autograd.grad` up to the attention output and writes the output projection's gradients out as `F.linear`'s
backward computes them, without the block's output. It rounds where the module rounds and is bitwise reproducible. No
production kernel computes this block's backward with its projections and norms: **the score is the speedup over this
PyTorch port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 512 | 32 x 128 | 8 x 512 | 1 x 2048 | 1 x 4093 | 4 x 2048 | 32 x 512 | 16 x 1024 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.486 | 0.619 | 0.912 | 1.16 | 1.13 | 2.29 | 2.75 | 3.13 | 4.16 | 5.10 | 9.37 | 17.8 |

## Workloads

`batch` 1-32 sequences of `seq_len` 128-8192 tokens, 83 cases. Twelve performance cases run from 128 to 32768 tokens
(the table above; 32 x 512 is the inventory point). Correctness-only: sequences shorter than the window's radius, at it
and just past it, between one and two windows and longer; lengths 1 to 7 rows past a multiple of 512, 1024, 2048 and
4096, short and long, alone and in batches; odd multiples of each power of two from 64 to 2048, short and long; long
sequences one row short of a tile of 64, 128 and 256 rows (1 x 8191, 8 x 8191, 32 x 8191); and lengths at every residue
modulo 16, token counts at every residue modulo 32 and every residue modulo 4 within each power-of-two range from 128
up, odd multiples of each power of two from 16 to 2048 between 4096 and 8192 and of 32 to 2048 from 131072 up. 1 x 8191,
8 x 8191, 25 x 6145 and 23 x 7169 are `_tails` cases (Inputs). The largest checked case has 262112 tokens.

## Inputs

All drawn by `inputs.py`; weight scales from per-tensor statistics of the trained checkpoint (Apache-2.0), synthetic
activations.

- `cos`, `sin`: `EmbeddingGemma2RotaryEmbedding`'s sliding-attention tables (theta 1e4, float32, rounded to bfloat16).
- `hidden_states`: the `input_layernorm` RMS norm (epsilon 1e-6, weight log-normal with median 5 and log-spread 0.35) of
  a synthetic residual stream: normal, each channel scaled by `exp(0.25 z)`, normalized to unit mean square, plus a
  component of norm 3 along a random direction `u` shared by every token; 1/16 of the tokens carry a spike of norm
  sqrt(512) over 8 channels; `<bos>` and `<eos>` (each sequence's first and last token) lie almost entirely on 64
  channels each. Those channels are quiet in every other token.
- Weights: normal with the checkpoint's median standard deviations over the sliding layers (`q_proj` 0.044, `k_proj` and
  `v_proj` 0.0445, `o_proj` 0.0317); `q_norm_weight` `0.5 exp(0.1 z)` and `k_norm_weight` `0.25 exp(0.1 z)`, the
  checkpoint's product of the two (about 0.125), split so that neither weight's mean is near 1.
- Head roles, in a random order per draw: edge heads (both query heads of one key/value head) whose rotary pairs 4, 6,
  .., 80 read `u` at phases that put the largest logit at distance +512.5 in one and -512.5 in the other; in the other
  group a sink head that gives `<bos>` and `<eos>` logits of nominally 12-17 and 8-12, and a neighbour head whose
  largest logit lies at distance +1 or -1. These rows are added to the heads' random rows.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling), times 2^12 (a token-sum loss's) on a fair coin drawn after every other input. In `_tails` cases (keyed on
  the suffix) every sequence's last 16 token rows are 64 times larger.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): a logit is at most
  `256 R max(q_norm_weight) max(k_norm_weight)`, with `R` the tables' largest `cos^2 + sin^2` (at most 1 + 361/65536),
  50.2 to 67.2 per draw; the largest logit is 27.19. In sequences longer than 600 tokens the key 512 positions away on
  an edge head's side takes on average at least 23.3% of a row's mass, against at most 0.49% in the other heads (uniform
  attention: 0.098%); the sink head puts 12.8% to 78.5% of the mass of the queries within reach on `<bos>`. 80 of the
  166 draws take the token-sum magnitude, one of the two draws of each of the three largest cases among them.

## Comparison

`grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction` 8.3e-5 (default `k = 2`, no
violation): implementations rounding at other points than the baseline make independent errors of similar size, and a
token's row holds single elements many times its row's error RMS (zero violations would need `k` up to 28.1). The rule:
twice the largest violation fraction at `k = 8` of the baseline and of implementations that round at fewer or other
points (flash-style attention with `D = rowsum(dO * O)` from a float32 output, from a bfloat16 output whose
probabilities were rounded to bfloat16 before `P V`, as in FlashAttention-2, or as `rowsum(P * dP)`; `P` and `dS` in
bfloat16 or float32; the attention output's gradient kept in float32; queries and keys normalized and rotated in float32
and rounded once; float32 throughout) over the 166 scored draws and at least 1095 others each (4.13e-5, on a 1 x 3072
draw). It admits fewer elements than zeroing any one token row puts past the bound in every case of up to 6144 tokens
(at least 275 there on the scored draws).

The weight and norm-weight gradients use `sqnr` against the reference rounded to bfloat16, with `min_db` 36
(`grad_q_proj_weight`), 34.5 (`grad_k_proj_weight`), 39 (`grad_v_proj_weight`), 39.5 (`grad_o_proj_weight`), 32
(`grad_q_norm_weight`) and 31.5 (`grad_k_norm_weight`): a weight gradient's elements err independently of the baseline's
(an element-wise bound without violations would need `k` up to 18.2), and a norm weight's gradient is one row of 256.
Each floor is at least 3 dB below the least accurate of the implementations above over the same draws (lowest 39.21,
37.51, 42.30, 42.61, 35.22 and 34.67 dB in that order). Transformers' eager attention, which rounds the logits to
bfloat16, is not in that set: it fails `grad_hidden_states`' bound on 360 of 1261 such draws and falls below the
projection weight gradients' floors on up to 4 of them.
