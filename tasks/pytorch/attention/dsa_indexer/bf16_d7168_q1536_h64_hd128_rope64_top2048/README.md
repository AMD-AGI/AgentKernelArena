# DeepSeek-V3.2 sparse-attention indexer, forward (bf16, 64 heads of 128, q_lora 1536, top-2048)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `deepseek_v3_2` (`deepseek-ai/DeepSeek-V3.2` at revision
  `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6`, `config.json`: `hidden_size` 7168, `q_lora_rank` 1536,
  `index_n_heads` 64, `index_head_dim` 128, `qk_rope_head_dim` 64, `index_topk` 2048, `rope_theta` 10000, YaRN
  factor 40 over 4096 original positions, `beta_fast` 32, `beta_slow` 1, `mscale` 1); all 61 decoder layers have it.
- Block: the indexer `DeepseekV32Indexer` (`model.layers.*.self_attn.indexer`,
  `src/transformers/models/deepseek_v32/modeling_deepseek_v32.py` lines 147-242 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), called by `DeepseekV32Attention.forward` (lines 437-444) with the boolean
  causal mask of the default `sdpa` attention. In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) it
  holds 20.4% of DeepSeek-V3.2's training floor. It runs under `@torch.no_grad()`, so training has no backward for it.

## Interface

- Inputs, all bfloat16: `hidden_states [batch, seq_len, 7168]` (the attention block's input), `q_resid [batch,
  seq_len, 1536]` (`q_a_layernorm(q_a_proj(hidden_states))`), the model's YaRN tables `cos`, `sin [seq_len, 64]` at
  positions `0 .. seq_len - 1` (shared by the batch), and the weights in `nn.Linear` layout `[out, in]`:
  `wq_b_weight [8192, 1536]`, `wk_weight [128, 7168]`, `k_norm_weight`, `k_norm_bias [128]`, `weights_proj_weight
  [64, 7168]` (the non-strict `_keep_in_fp32_modules` leaves it bfloat16 in a bfloat16 model). Output
  `topk_indices [batch, seq_len, min(2048, seq_len)]`, int32; no mutable state. Per sequence:

```text
q          = q_resid @ wq_b_weight^T                                    [seq_len, 64 heads, 128]
k          = LayerNorm(hidden_states @ wk_weight^T; k_norm_weight, k_norm_bias, eps 1e-6)   [seq_len, 128]
q[..., :64], k[..., :64] rotated half-split: x[:32] cos - x[32:64] sin, x[32:64] cos + x[:32] sin
w          = (hidden_states @ weights_proj_weight^T) * 64^-0.5                              [seq_len, 64]
score[s,t] = sum_h w[s,h] relu(128^-0.5 q[s,h] . k[t])                  for keys t <= s
topk_indices[s] = the min(2048, seq_len) keys t <= s with the largest score[s, t]
```

- A query at `s < 2048` keeps all its causal keys; the module's top-k fills the rest of its row with masked keys the
  attention never reads, and the task fixes such a row to `0 .. min(2048, seq_len) - 1`. A row's order is free
  (`element_order: any_in_full_rows`), and so is how a kernel selects.

## Reference

`reference.py` is `DeepseekV32Indexer.forward` in float64, one sequence and 128 query rows at a time; nothing is
rounded, and rows below 2048 are the filler. Check: Transformers' `DeepseekV32Indexer` from the model's `config.json`
with the task's weights, in float64 (its `.float()` casts promoted) and in bfloat16, selected the reference's keys in
every scored row of both draws of eight cases (three `_deep`), and `inputs.py`'s tables equal
`DeepseekV32RotaryEmbedding`'s bitwise.

## Baseline

`baseline/kernel.py` ports `DeepseekV32Indexer.forward` (lines 178-242, with `rotate_half` 114-118 and
`apply_rotary_pos_emb` 121-144) on its training path: the parameters are arguments, `nn.Linear` is `F.linear`,
`nn.LayerNorm(128, eps=1e-6)` is `F.layer_norm` and the configuration is constants. `run()` calls the module one
sequence at a time with the boolean causal mask, which bounds its `[1, seq_len, 64, seq_len]` float32 scores to one
sequence without changing the computation, and writes the filler rows. Its rounding points are upstream's: bfloat16
projections, LayerNorm and rotation, float32 scores.

No production kernel covers this block: production indexer kernels take fp8 queries and keys already projected and
rotated and return float32 scores in serving layouts, while this block runs from bfloat16 hidden states and weights to a
causal top-2048 per training sequence. **The score is the speedup over this PyTorch port.** Times (the evaluator's
cold-cache CUDA-graph timing, MI355X):

| `batch x seq_len` | 1 x 320 | 1 x 3584 | 1 x 4093 | 2 x 4096 | 1 x 6144 | 1 x 8192 | 2 x 8192 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 0.266 | 5.47 | 6.98 | 13.7 | 14.7 | 25.2 | 50.4 | 101 |

## Workloads

Each case is `batch` sequences of `seq_len` tokens: 56 cases, 128 to 32768 tokens. A row is scored when its query sits
at position 2048 or later; with `seq_len <= 2048` every row is the filler whatever the inputs (17 cases).

- Eight timed cases (the table). The axes stop at a per-device training micro-batch, 4 x 8192 tokens, the largest case,
  timed and checked; 1 x 4093 is the inventory point. The framework asks the timed token counts to span 100 times, so
  the smallest timed case has at most 327 tokens, fewer than a scored row needs: 1 x 320 is timed and all filler.
- Among the scored cases every residue modulo 16 of `seq_len`, of the token count and of `seq_len - 2048`; `seq_len` 1,
  2 and 3 past multiples of 512 to 4096 (2049, 2051, 4097-4099, 6145, 6147, 7169) and 31 past multiples of 2048 (2079,
  6175), alone and batched; 8191 alone and batched and 7940, 7942 (last tiles of 4 and 6 rows near the maximum); odd
  multiples of 64 to 2048 (2240, 2432, 2816, 3584, 5120, 6144; `seq_len - 2048` is 3 times the power in the first five
  and 8192), and of 16 (5424); either side of 2^31 elements of the per-sequence score tensor (5792, 5793). Batches 1 to
  4. Eight `_deep` cases (Inputs), 2 x 2049 to 1 x 8191.
- The token count `batch x seq_len` takes every residue modulo 4 in each power-of-two range from 256 to 32767 tokens
  and 0, 2 and 3 in 128-255; twelve correctness-only cases (130 to 1536 tokens) fill the ranges below 2048.

## Inputs

All synthetic, drawn by `inputs.py`; every draw has new weights. Random inputs leave a row's 2048th and 2049th scores
closer than the module's rounding, so every scored row gets a clear selection that still depends on every part of the
computation:

- Keys: each token has one of 48 topics, clustered along the sequence: a sink run of 128 to 384 tokens opens each
  sequence, then runs of 23 run topics (lognormal lengths, median 160) alternate with mixed segments of the other 24.
  A key's topic lives in its 64 unrotated channels and its 64 rotated channels are random; `wk_weight @ x` adds a
  per-token mean and scale the LayerNorm removes. `k_norm_weight` is `exp(0.4 z)`, `k_norm_bias` has standard
  deviation 1.0.
- `hidden_states` is a post-norm activation (channel scales `exp(0.5 z)`, 4 outlier channels at 16 times the median)
  moved within the row space of `[wk_weight; weights_proj_weight]`, so that it yields those keys and head weights of
  magnitude `exp(0.3 z)` and both signs; 4 heads have weights 50 times smaller and queries 50 times larger.
- Queries: `q_resid` carries topic indicators, rotary content and background channels, spread over its 1536 channels by
  a random permutation (`wq_b_weight`'s columns permuted alike); through `wq_b_weight`, 20 topic heads favour chosen
  topics, 4 penalty heads push penalized topics down, 32 ladder heads rank a boundary topic's keys by rotary products of
  query, key and distance, and 8 background heads give every key a small score.
- Selection: each scored query takes whole topics while they fit in 2048 keys (its own topic first where a plan allows,
  so it selects its own key; then topics it cannot leave out, its run's, the previous run's and the sink's in 80%, 50%
  and 75% of the queries, then the rest) and the best of a boundary topic for the remainder. In a quarter of the
  queries, and in the first scored query of each odd-indexed sequence (from 0) but of no even-indexed one, the selection
  ends among negative scores.
- Margin: in float64, every selected key's score exceeds every left-out key's by `4e-3 (tau_a + tau_b)`, with
  `tau = 128^-0.5 |k| sum_h |w_h| |q_h|` over the heads whose logit for that key is positive or within
  `1e-3 |q_h| |k|` of 0; a row that falls short is redrawn.
- `_deep` cases multiply `weights_proj_weight` by 32768, a power of two: the selection and margin are unchanged.
- On both draws of every case the 2048th score of a scored row lies between -8.27 and 8.98 outside `_deep` (a quarter of
  the rows below 0) and between -2.78e5 and 2.81e5 in `_deep`; nonzero scores are at least 2.1e-8 in magnitude.
- `cos` and `sin` are `DeepseekV32RotaryEmbedding`'s float32 tables rounded to bfloat16, the same in every draw.

## Comparison

`topk_indices` holds key positions, so it is compared exactly (`bound: exact`), each row as a set. The margin under
Inputs makes that well-posed: the correct implementations measured (the module with other head and accumulation orders,
split-K projections, the LayerNorm and rotation in float32 rounded once, the scales folded into `q` or into the head
weights, float32 throughout) err in a key's score by at most `2.70e-3 tau`, so the margin keeps 1.48 times their error,
and all of them, the baseline among them, select the reference's keys in every scored row of both draws of every case.
