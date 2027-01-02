# Mistral Large 4 sparse-attention indexer with softmax scaling, forward (bf16, 32 heads of 128, rope 64, top-2048)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at
  revision `6c0166e17ab8a3d504ff1553804abec9fb0993dc`, `config.json` `text_config`: `hidden_size` 6144, no
  `q_lora_rank`, `index_n_heads` 32, `index_head_dim` 128, `qk_rope_head_dim` 64, `index_topk` 2048, YaRN rotary
  embedding). 44 of the 72 decoder layers run their own indexer; this is the one of the 26 with RoPE (the other 18 skip
  the rotation).
- Block: `MistralLarge4TextIndexer` (`model.layers.*.self_attn.indexer`,
  `src/transformers/models/mistral_large4/modeling_mistral_large4.py` lines 187-275 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), called by `MistralLarge4TextAttention.forward` (lines 449-456) with the
  boolean causal mask of the default `sdpa` attention. In the Census v2 training inventory (MI355X, batch 1 x 4093
  tokens) it holds 5.4% of the training floor. It runs under `@torch.no_grad()`: training has no backward for it.

## Interface

- Inputs, all bfloat16: `hidden_states [batch, seq_len, 6144]` (the attention block's input), the YaRN tables `cos`,
  `sin [seq_len, 64]` at positions `0 .. seq_len - 1` (shared by the batch; columns 32-63 repeat 0-31), and weights in
  `nn.Linear` layout `[out, in]`: `q_input_norm_weight`, `q_input_norm_bias [6144]`, `wq_b_weight [4096, 6144]`,
  `softmax_scaling_scale`, `softmax_scaling_bias [32]`, `wk_weight [128, 6144]`, `k_norm_weight`, `k_norm_bias [128]`,
  `weights_proj_weight [32, 6144]` (bfloat16 in the bfloat16 model: its `_keep_in_fp32_modules` entry upcasts only
  float16 loads). Output `topk_indices [batch, seq_len, min(2048, seq_len)]`, int32; no mutable state. Per sequence,
  with `L(s) = log(s + 1)`:

```text
q          = LayerNorm(hidden_states; q_input_norm_weight, q_input_norm_bias, eps 1e-6) @ wq_b_weight^T
                                                                        [seq_len, 32 heads, 128]
q[s, h]   *= softmax_scaling_scale[h] * L(s) + softmax_scaling_bias[h]  all 128 channels, before the rotation
k          = LayerNorm(hidden_states @ wk_weight^T; k_norm_weight, k_norm_bias, eps 1e-6)   [seq_len, 128]
q[..., :64], k[..., :64]: pair (x[2i], x[2i+1]) becomes x[2i] cos_i - x[2i+1] sin_i in channel i
                          and x[2i+1] cos_i + x[2i] sin_i in channel 32 + i
w          = (hidden_states @ weights_proj_weight^T) * 32^-0.5                              [seq_len, 32]
score[s,t] = sum_h w[s,h] relu(128^-0.5 q[s,h] . k[t])                  for keys t <= s
topk_indices[s] = the min(2048, seq_len) keys t <= s with the largest score[s, t]
```

- A query at `s < 2048` keeps all its causal keys; the module's top-k fills the rest of its row with masked keys the
  attention never reads, and the task fixes such a row to `0 .. min(2048, seq_len) - 1`. A row's order is free
  (`element_order: any_in_full_rows`), and so is how a kernel selects.

## Reference

`reference.py` is `MistralLarge4TextIndexer.forward` in float64, one sequence and 128 query rows at a time; nothing is
rounded, `L(s)` included, and rows below 2048 are the filler. Check: Transformers' `MistralLarge4TextIndexer` from the
model's `config.json` with the task's weights, in bfloat16 as the model runs it and in float64, selected the reference's
keys in every scored row of both draws of eight cases (four `_posfactor`, two `_deep`, `_tight`, 1 x 8192).

## Baseline

`baseline/kernel.py` ports `MistralLarge4TextIndexer.forward` (lines 211-275, with `MistralLarge4TextSoftmaxScaling`
134-141 and `apply_rotary_pos_emb_interleave` 144-184) on its training path, with the parameters as arguments and
`position_ids` `arange(seq_len)[None]`. `run()` calls the module one sequence at a time with the boolean causal mask,
which bounds its float32 scores to one sequence without changing the computation, and writes the filler rows. Its
rounding points are upstream's: bfloat16 LayerNorms, projections, factor, scaled query and rotation, float32 scores.

No production kernel covers this block (production indexer kernels start from fp8 queries and keys, with no per-position
query factor). **The score is the speedup over this PyTorch port.** Times (the evaluator's cold-cache CUDA-graph timing,
MI355X, median of three runs):

| `batch x seq_len` | 1 x 320 | 1 x 3584 | 1 x 4093 | 2 x 4096 | 1 x 6144 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.299 | 3.37 | 4.28 | 8.38 | 8.43 | 14.8 | 29.1 | 58.1 |

## Workloads

Each case is `batch` sequences of `seq_len` tokens: 61 cases, 128 to 32768 tokens. A row is scored when its query sits
at position 2048 or later; with `seq_len <= 2048` every row is the filler whatever the inputs (25 cases).

- Eight timed cases (the table). The axes stop at a per-device training micro-batch, 4 x 8192 tokens, the largest case;
  1 x 4093 is the inventory point. The timed token counts span over 100 times, so the smallest, 1 x 320, is all filler.
- Among the 36 scored cases: `seq_len` 1 to 7 past 2048 and past 4096, alone and batched; odd multiples of 64 to 2048
  (2240, 2432, 2816, 3584, 5120, 6144); 8191 alone and batched, and 8137, 8107, 7193 and 6738 batched (last 128-row
  tiles of 73, 43, 25 and 82 rows). Batches 1 to 4; 1 x 128 is the axis minimum.
- The token count `batch x seq_len` takes every residue modulo 32, and modulo 4 in each power-of-two range from 128 to
  32767; in each range the last 128-row tile of the token count, and to 8191 that of `seq_len`, holds 1-3, 17-32, 33-63,
  65-96 and 97-127 rows.
- Seven `_posfactor` cases (`seq_len` 2366 to 8191), six `_deep` cases (2049 to 8191) and one `_tight` case
  (4 x 8190), described under Inputs.

## Inputs

All synthetic, drawn by `inputs.py`, so that every scored row has a selection clear of rounding that still depends on
every part of the computation:

- Keys: each token has one of 48 topics: a sink run of 128 to 384 tokens, then runs of 23 run topics (lognormal lengths,
  median 160) alternating with mixed segments of the others. A key's topic lives in its 64 unrotated channels;
  `k_norm_weight` is `exp(0.2 z)`, `k_norm_bias` has standard deviation about 0.24.
- `hidden_states` (channel scales `exp(0.5 z)`, 4 outlier channels at 16 times the median) yields those keys, head
  weights `exp(0.3 z)` in magnitude with both signs (2 heads 50 times smaller, with queries 50 times larger) and a query
  latent. `q_input_norm_weight` is `exp(0.3 z)`, `q_input_norm_bias` has standard deviation 0.3.
- Queries: through `wq_b_weight`, 10 topic heads favour chosen topics, 2 penalty heads push penalized topics down, 16
  ladder heads rank a boundary topic's keys by rotary products of query, key and distance, and 4 background heads give
  every key a small score.
- Softmax scaling: `softmax_scaling_scale` is uniform in [-0.03, 0.12] and `softmax_scaling_bias` in [0.8, 1.2], both
  negated in 4 heads (their queries negated alike): on the scored draws a factor's magnitude is 0.57 to 2.21. In
  `_posfactor` cases the ladder heads take (0.5, -3.1875) or (-0.5, 5.125) (one of them negated), factors rising or
  falling between 0.62 and 1.32 in magnitude over the scored positions, and two topic heads take factors `L(s) - 7.75`
  and `8.125 - L(s)` and a rotary product 1.5 times a ladder head's: each changes sign at a scored position (the
  module's is exactly 0 at `s` 2285-2357 and 3273-3484, where its `L(s)` rounds to 7.75 or 8.125).
- Selection: each scored query takes whole topics while they fit in 2048 keys (those it cannot leave out, then its own
  topic where a plan allows, then the rest) and the best of a boundary topic for the remainder; on the scored draws all
  but one of the 450,050 scored queries select their own key. In about a quarter of the queries, and at position 2048 of
  each odd-indexed sequence, the selection ends among negative scores.
- Margin: in float64, every selected key's score exceeds every left-out key's by `1.2e-2 (tau_a + tau_b)` (`3e-3` in the
  `_tight` case) plus the change in both keys' scores from each head's factor off by its largest rounding error under
  Comparison. `tau` is `128^-0.5 |k| sum_h |w_h| |q_h|` over the heads whose logit for that key is positive or within
  `1e-3 |q_h| |k|` of 0 (`q_h` with its factor). A row that falls short is redrawn; a rare row that stays short keeps a
  half, then a quarter, of its `tau` (no scored row needs it).
- `_deep` cases multiply `weights_proj_weight` by 2^100, a power of two: the selection and margin are unchanged.
- On both scored draws of every case the 2048th score of a scored row lies between -3.90 and 5.70 outside `_deep`
  (21% of the rows below 0) and between -3.77e30 and 7.21e30 in `_deep`; nonzero scores are 1.8e-7 to 38.6 in
  magnitude (up to 4.12e31 in `_deep`).
- `cos` and `sin`: `MistralLarge4TextRotaryEmbedding`'s YaRN `inv_freq` computed in float32 on the CPU (the learned
  `alpha` at its initial 0), then the angles, cosines and sines in float32, rounded to bfloat16.

## Comparison

`topk_indices` holds key positions, so it is compared exactly (`bound: exact`), each row as a set; the margin under
Inputs makes that well-posed. It covers in full the factor computed with `L(s)` in bfloat16, float16 or float32, then
rounded as the module rounds it, once, or not at all; the `tau` term covers the other roundings. The correct
implementations measured (the module with other head and accumulation orders or split-K projections, the factor on the
logit, float32 LayerNorms, `128^-0.5` or `|w_h|` folded into the query, float32 throughout), the baseline among them,
select the reference's keys in every scored row of both draws of every case, and each of them still would with its error
in every key's score grown 4.2 times (1.3 times in `_posfactor` and `_tight` cases).
