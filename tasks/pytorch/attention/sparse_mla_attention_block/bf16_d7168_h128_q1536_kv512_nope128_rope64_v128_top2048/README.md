# DeepSeek-V3.2 sparse MLA attention block, forward (bf16, 128 heads, q_lora 1536, kv_lora 512, 128 + 64 / 128, top 2048)

## Census origin

- Subset `model`; model `deepseek_v3_2` (`deepseek-ai/DeepSeek-V3.2` at revision
  `a7e62ac04ecb2c0a54d736dc46601c5606cf10a6`); phase train; direction forward.
- Block: `DeepseekV32Attention` (`model.layers.*.self_attn`, all 61 layers,
  `src/transformers/models/deepseek_v32/modeling_deepseek_v32.py` lines 336-479 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) after its indexer: the indexer's top-2048 selections (lines 437-444) are
  an input. The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives the block 41.4% of the model's
  training floor (`layers.3.self_attn` x58 39.4%, `layers.0.self_attn` x3 2.0%); the indexer has 20.4% and no backward,
  and the rest, which this task and its backward compute, 21.0%, 69% of it in the backward.
- Configuration: `hidden_size` 7168, 128 heads, `q_lora_rank` 1536, `kv_lora_rank` 512, `qk_nope_head_dim` 128,
  `qk_rope_head_dim` 64, `v_head_dim` 128, `index_topk` 2048, no biases, YaRN rotary (factor 40, original 4096
  positions, `mscale_all_dim` 1) applied to interleaved pairs.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q           = RMSNorm(hidden_states @ q_a_proj_weight^T; q_a_layernorm_weight) @ q_b_proj_weight^T
              per head [q_nope 128 | q_rot 64]
[c | k_rot] = hidden_states @ kv_a_proj_with_mqa_weight^T                [512 | 64], k_rot shared by the heads
[k_nope | v] = RMSNorm(c; kv_a_layernorm_weight) @ kv_b_proj_weight^T    per head [128 | 128]
q_rot, k_rot: pair i (x[2i], x[2i+1]) -> (x[2i] cos[t,i] - x[2i+1] sin[t,i], x[2i+1] cos[t,i] + x[2i] sin[t,i]),
              the rotated evens written first, then the odds
K(s)        = {t in topk_indices[b, s] : t <= s}
o_h[s]      = softmax over t in K(s) of 0.1352337788608801 * [q_nope | q_rot] . [k_nope[t] | k_rot[t]], times v[t]
out         = [o_1 .. o_128] @ o_proj_weight^T
```

Inputs: `hidden_states` `[batch, seq_len, 7168]`; `cos`, `sin` `[seq_len, 64]` (the model's YaRN tables, columns 32-63
repeating 0-31); `topk_indices` `[batch, seq_len, min(2048, seq_len)]` int32; `q_a_proj_weight` `[1536, 7168]`,
`q_a_layernorm_weight` `[1536]`, `q_b_proj_weight` `[24576, 1536]`, `kv_a_proj_with_mqa_weight` `[576, 7168]`,
`kv_a_layernorm_weight` `[512]`, `kv_b_proj_weight` `[32768, 512]`, `o_proj_weight` `[7168, 16384]`. Output: `out`
`[batch, seq_len, 7168]`. Every tensor but `topk_indices` is bfloat16; nothing is mutated. Both norms use epsilon 1e-6;
the scale is `192^-0.5 (0.1 ln 40 + 1)^2`. Row `s` of `topk_indices` lists distinct positions in any order: from `s >=
2048` on, 2048 positions `t <= s`, which need not include position 0 or `s`; below 2048, every position `0 .. min(2048,
seq_len) - 1`, those after `s` masked by causality, so such a query attends all `s + 1` causal keys. How a kernel
computes the block is free (fused projections, a sparse flash attention gathering the listed keys, absorbed MLA over the
576-wide latent, any accumulation order).

## Reference

`reference.py` computes `DeepseekV32Attention.forward` (lines 404-479 of the file and commit above, with the index mask
of lines 449-456) in float64: both norms, the rotation with the given tables, softmax attention of each query over its
listed causal keys (written out as `exp(x - max) / sum`), and the output projection; nothing is rounded. Check:
Transformers' `DeepseekV32Attention` built from the model's configuration in float64 on the CPU (SDPA attention, its
indexer returning the task's `topk_indices`) matched it to at most 7.0e-15 of the largest output on seeds 11 and 12 of 1
x 129, 3 x 300, 2 x 2049, 1 x 2600, 2 x 2050 and 1 x 4099, with bitwise equal rotary tables.

## Baseline

`baseline/kernel.py` ports `DeepseekV32Attention.forward` (lines 404-479 with `DeepseekV32RMSNorm` and
`apply_rotary_pos_emb_interleave`) on its training path with the default SDPA attention; the indexer call is replaced by
the `topk_indices` input, from which the boolean index mask is built as the module builds it and combined with the
causal mask. It rounds where the module rounds (bf16 projections, norms in float32 rounded to bf16, bf16 rotation,
`F.scaled_dot_product_attention` on bf16 operands). No production kernel computes this block with its projections,
norms, rotation and sparse selection, so the port is the baseline: **the score is the speedup over this PyTorch port.**
SDPA computes every query against every key of its sequence and masks all but the listed causal ones.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 320 | 1 x 768 | 1 x 2560 | 2 x 3072 | 1 x 7168 | 3 x 6144 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.588 | 1.30 | 8.28 | 22.9 | 45.4 | 99.9 | 234 |

## Workloads

`batch` 1-4 sequences of `seq_len` 129-8192 tokens, at most 32768 tokens: training micro-batches up to 4 x 8192. 42
cases. Seven performance cases run from 320 to 32768 tokens: 1 x 320, 1 x 768, 1 x 2560, 2 x 3072, 1 x 7168, 3 x 6144
and 4 x 8192. A per-device training micro-batch of 32768 tokens sets the largest; memory does not (the evaluator's peak
reserved memory there, with the baseline, is 28.7 GB). The cases together cover every residue of the token count modulo
32 and of `seq_len` modulo 4; last 128-row tiles of 1-3, 17-32, 33-63, 65-96 and 97-127 rows; `seq_len` 1, 2 and 3 past
a multiple of each of 512, 1024, 2048 and 4096 (515, 1027, 2049, 4097, 4098, 4099, 7681) and 7 past one of 512 (7687);
`seq_len` an odd multiple of 64, 128, 256, 512, 1024 or 2048 (320, 384, 768, 2560, 3072, 6144, 7168); and rows from 2048
on in 19 cases up to 3 x 7687 and 4 x 8192, the largest checked.

## Inputs

All drawn by `inputs.py`; weights are synthetic (normal, standard deviation `1/sqrt(fan_in)`, per-head query scales
`exp(0.25 g)`, norm weights `exp(0.3 g)`). `hidden_states` is a normalized residual stream with channel scales, 4
outlier channels and a BOS token at position 0 whose latent makes it an attention sink: every query's logit on it gains
a per-head offset in [-2, 12], and 100 in 4 heads. In 16 heads each query's logit on its own key exceeds its row's mean
by 11 to 14 on average. In the first sequence a marker past its midpoint and the last token make one logit of about 200,
the draw's largest. `topk_indices` stands in for the trained indexer: from position 2048 on, each row is a sample of
2048 keys without replacement in proportion to the block's head-averaged attention (Gumbel top-k); a quarter of those
rows leave out position 0 and another quarter `s`, `s - 1` and `s - 2`. Rows below 2048 are in ascending order with
probability 1/2, so their last partial tile of valid keys is followed by future positions; every other row is shuffled.

## Comparison

`out` uses `tolerance` with `atol` 0.14 and `rtol` 0 instead of the default `baseline_relative`. Its bias test fails
correct implementations: their mean error is shared through `o_proj` by every token and exceeded the test's threshold by
up to 20.8 times, and element-wise they needed up to 5.92 times the baseline's error where `k` is 2. Under `sqnr` one
zeroed row of a 32768-token output is about 45 dB below the signal, beyond any floor correct implementations meet,
whereas under this bound any row scaled by 0.8 errs by at least 0.34 beyond `u |y|` on every draw measured. `rtol` 0
leaves `u |y|` as the only relative term. The correct implementations measured (this port; float32 attention; bf16
probabilities before the value product; absorbed latent attention; float32 throughout) erred by at most 0.0906 beyond `u
|y|` over the scored draws and 0.0826 over 348 fresh draws, so the bound is at least 1.54 times their largest error.
