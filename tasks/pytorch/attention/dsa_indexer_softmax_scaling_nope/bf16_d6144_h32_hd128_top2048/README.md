# Mistral Large 4 sparse-attention indexer on NoPE layers, forward (bf16, 32 heads of 128, top-2048)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `mistral_large_4` (`mistralai/Mistral-Large-4-1T-A52B` at
  revision `6c0166e17ab8a3d504ff1553804abec9fb0993dc`, `config.json` `text_config`: `hidden_size` 6144, no
  `q_lora_rank`, `index_n_heads` 32, `index_head_dim` 128, `index_topk` 2048). `no_rope_layers` makes layers 3, 7, ...,
  71 NoPE layers, and all 18 run their own indexer, without the rotary embedding.
- Block: the indexer `MistralLarge4TextIndexer` (`model.layers.*.self_attn.indexer`,
  `src/transformers/models/mistral_large4/modeling_mistral_large4.py` lines 187-275 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`, with its `MistralLarge4TextSoftmaxScaling`, lines 134-141) of a NoPE
  layer, called by `MistralLarge4TextAttention.forward` (lines 449-456) with the boolean causal mask of the default
  `sdpa` attention. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) it holds 3.7% of Mistral Large
  4's training floor. It runs under `@torch.no_grad()`, so training has no backward for it.

## Interface

- Inputs, all bfloat16: `hidden_states [batch, seq_len, 6144]` (the attention block's input) and the parameters, weights
  in `nn.Linear` layout `[out, in]`: `q_input_norm_weight`, `q_input_norm_bias [6144]`, `wq_b_weight [4096, 6144]`,
  `softmax_scaling_scale`, `softmax_scaling_bias [32]`, `wk_weight [128, 6144]`, `k_norm_weight`, `k_norm_bias [128]`,
  `weights_proj_weight [32, 6144]`. Output `topk_indices [batch, seq_len, min(2048, seq_len)]`, int32; no mutable state.
  Per sequence, with positions `s` from 0:

```text
q          = LayerNorm(hidden_states; q_input_norm_weight, q_input_norm_bias, eps 1e-6) @ wq_b_weight^T
                                                                        [seq_len, 32 heads, 128]
q[s,h]    *= softmax_scaling_scale[h] log(s + 1) + softmax_scaling_bias[h]       (all 128 channels)
k          = LayerNorm(hidden_states @ wk_weight^T; k_norm_weight, k_norm_bias, eps 1e-6)   [seq_len, 128]
w          = (hidden_states @ weights_proj_weight^T) * 32^-0.5                              [seq_len, 32]
score[s,t] = sum_h w[s,h] relu(128^-0.5 q[s,h] . k[t])                  for keys t <= s
topk_indices[s] = the min(2048, seq_len) keys t <= s with the largest score[s, t]
```

- Nothing is rotated: on a NoPE layer the module skips the rotation and does not read the rotary tables. A query at `s <
  2048` keeps all its causal keys; the module's top-k fills the rest of its row with masked keys the attention never
  reads, and the task fixes such a row to `0 .. min(2048, seq_len) - 1`. A row's order is free (`element_order:
  any_in_full_rows`), and so is how a kernel selects.

## Reference

`reference.py` is `MistralLarge4TextIndexer.forward` of a NoPE layer in float64, one sequence and 128 query rows at a
time; nothing is rounded, and rows below 2048 are the filler. Check: Transformers' `MistralLarge4TextIndexer` (layer 3)
with the task's weights, in float64 and in bfloat16, selected the reference's keys in every scored row of both draws of
nine cases (two each `_posfactor`, `_negfactor` and `_deep`, and `_tight`).

## Baseline

`baseline/kernel.py` ports `MistralLarge4TextIndexer.forward` (lines 211-275) with
`MistralLarge4TextSoftmaxScaling.forward` (134-141) on a NoPE layer's training path: the parameters are arguments,
`nn.Linear` is `F.linear`, `nn.LayerNorm(eps=1e-6)` is `F.layer_norm` and the configuration is constants. `run()` calls
the module one sequence at a time with the boolean causal mask and writes the filler rows. Its rounding points are
upstream's: bfloat16 LayerNorms and projections; `log(s + 1)` in float32 rounded to bfloat16, the factor's product and
sum each rounded to bfloat16 and the query multiplied by it in bfloat16; float32 scores.

No production kernel covers this block: production indexers take fp8 queries and keys already projected, without a
per-position query factor. **The score is the speedup over this PyTorch port.** Times (the evaluator's cold-cache
CUDA-graph timing, MI355X, median of three runs):

| `batch x seq_len` | 1 x 320 | 1 x 3584 | 1 x 4093 | 2 x 4096 | 1 x 6144 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.230 | 3.21 | 4.12 | 8.09 | 8.19 | 14.5 | 28.9 | 57.9 |

## Workloads

Each case is `batch` sequences of `seq_len` tokens: 68 cases, 128 to 32768 tokens. A row is scored when its query sits
at position 2048 or later; with `seq_len <= 2048` every row is the filler whatever the inputs (23 cases).

- Eight timed cases (the table), up to a per-device training micro-batch, 4 x 8192 tokens, the largest case; 1 x 4093 is
  the inventory point. 1 x 320, all filler, is timed too.
- Among the 45 scored cases every residue modulo 16 of `seq_len` and of the token count; `seq_len` 1 to 8 past 4096
  (4097-4104) and 1 to 8 past other multiples of 512 (2049 to 7687), alone and batched; 9, 11, 12, 14 and 31 past 2048;
  8191 alone and batched; odd multiples of 64 to 2048 (2240, 2432, 2816, 3584, 5120, 6144); either side of 2^31 elements
  of the batch's `[batch, seq_len, 32, seq_len]` scores (2 x 5792, 2 x 5793). Batches 1 to 4. Five `_posfactor`, five
  `_negfactor` and five `_deep` cases, and one `_tight` case, 4 x 8190 (Inputs).
- In every power-of-two range of `seq_len` from 128 to 8191, lengths 1-3, 17-32, 33-63, 65-96 and 97-127 past a multiple
  of 128. The token count `batch x seq_len` takes every residue modulo 32, and every residue modulo 4 in each
  power-of-two range from 128 to 32767 tokens.

## Inputs

All synthetic, drawn by `inputs.py`; every draw has new weights. Random inputs leave the 2048th and 2049th scores closer
than the module's rounding, so every scored row gets a clear selection that depends on every part of the computation:

- Keys: each token has one of 48 topics, clustered along the sequence: a sink run of 128 to 384 tokens opens each
  sequence, then runs of 23 run topics (lognormal lengths, median 160) alternate with mixed segments of the other 24.
  `wk_weight @ x` adds a per-token mean and scale the LayerNorm removes. `k_norm_weight` is `exp(0.4 z)`, `k_norm_bias`
  has standard deviation 1.0.
- `hidden_states` is a post-norm activation (channel scales `exp(0.5 z)`, 4 outlier channels at 16 times the median)
  that yields those keys, head weights of magnitude `exp(0.3 z)` and both signs (2 heads 50 times smaller, their queries
  50 times larger) and each query's content, which `wq_b_weight` reads through `q_input_norm_weight` (`exp(0.3 z)`);
  `q_input_norm_bias` (standard deviation 0.3) adds a constant channel. 10 topic heads favour chosen topics, 2 penalty
  heads push penalized topics down, 16 ladder heads rank a boundary topic's keys by products of query and key content,
  and 4 background heads give every key a small score.
- Selection: each scored query takes whole topics while they fit in 2048 keys (its own topic first, so it selects its
  own key; then topics it cannot leave out, its run's, the previous run's and the sink's in 80%, 50% and 75% of the
  queries, then the rest) and the best of a boundary topic for the remainder. In about a quarter of the queries, and in
  the first scored query of each odd-indexed sequence (from 0) but of no even-indexed one, the selection ends among
  negative scores.
- Softmax scaling: `softmax_scaling_scale` is uniform in [-0.03, 0.12] and `softmax_scaling_bias` in [0.8, 1.2]. In
  `_posfactor` cases the 16 ladder heads alternate (scale, bias) (0.4375, -2.71875), a factor rising from 0.617 at
  position 2048 to 1.224 at 8191, and (-0.4375, 4.59375), falling from 1.258 to 0.651: the position decides the boundary
  topic's ranking. In `_negfactor` cases 16 heads (8 ladder, 1 penalty, 2 background, 5 topic) have their scale, bias
  and `wq_b_weight` rows negated: their factors are negative and the module's output is that of the draw before the
  negation.
- Margin: in float64, every selected key's score exceeds every left-out key's by `6e-3 (tau_a + tau_b)` (`2e-3` in the
  `_tight` case), with `tau = 128^-0.5 |k| sum_h |w_h| |f_h q_h|` over the heads whose logit for that key is positive or
  within `1e-3 |q_h| |k|` of 0, plus the change in both keys' scores from those heads' factors `f_h` off by the module's
  bfloat16 rounding of them; a row that falls short is redrawn.
- `_deep` cases multiply `weights_proj_weight` by 2^100, a power of two: the selection and margin are unchanged.
- On both draws of every case the 2048th score of a scored row lies between -6.69 and 6.82 outside `_deep` (about a
  quarter of the rows below 0) and between -8.12e30 and 7.71e30 in `_deep`, where in every case and draw some row's lies
  below -1.8e30; nonzero scores are at least 3.8e-9 in magnitude.

## Comparison

`topk_indices` holds key positions, so it is compared exactly (`bound: exact`), each row as a set. The margin under
Inputs makes that well-posed: the correct implementations measured (the module with other head and accumulation orders,
split-K projections, the LayerNorms or the query in float32 rounded once, the factor in float32 or applied to the logit
instead of the query, the head weights unrounded, `128^-0.5` folded into them, float32 throughout) select the
reference's keys in every scored row of both draws of every case, the baseline among them, and each of them still would
with its error in every key's score grown 3.4 times (1.6 times in the `_tight` case).
