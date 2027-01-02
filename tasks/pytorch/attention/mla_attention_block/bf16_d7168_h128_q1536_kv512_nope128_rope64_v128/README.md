# DeepSeek-V3 multi-head latent attention block, forward (bf16, hidden 7168, 128 heads, q latent 1536, kv latent 512)

## Census origin

- Subset `model`; model `deepseek_v3` (`deepseek-ai/DeepSeek-V3` at revision
  `e815299b0bcbac849fa540c768ef21845365c9eb`); phase train; direction forward.
- Block: `DeepseekV3Attention` (`model.layers.*.self_attn`,
  `src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines 349-483 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`, with the default `sdpa` attention). The Census v2 training inventory
  (MI355X, batch 1, 4093 tokens) gives the model's 61 such blocks 25.9% of its training floor (24.7% in the 58 MoE
  layers, 1.3% in the 3 dense ones), 70% of it in the backward (the `mla_attention_block_backward` task of this
  scenario).
- Configuration: `hidden_size` 7168, 128 heads, `q_lora_rank` 1536, `kv_lora_rank` 512, head dims 128 + 64 (query and
  key) and 128 (value), no biases, `rope_interleave`, YaRN rotary scaling (factor 40, 4096 original positions, betas 32
  and 1, `mscale_all_dim` 1) on `rope_theta` 10000; both latent norms keep the default epsilon, 1e-6.

## Interface

Per sequence of `seq_len` tokens (training: no cache, no padding, dropout 0, positions 0 .. seq_len - 1):

```text
q   = RMSNorm(hidden_states @ q_a_proj_weight^T; q_a_layernorm_weight) @ q_b_proj_weight^T   [seq, 128, 128 nope | 64 rot]
ckv = hidden_states @ kv_a_proj_with_mqa_weight^T                                           [seq, 512 c | 64 k_rot]
kv  = RMSNorm(c; kv_a_layernorm_weight) @ kv_b_proj_weight^T                                [seq, 128, 128 k_nope | 128 v]
q_rot, k_rot rotated in interleaved pairs; k_rot is shared by the 128 heads
o[h] = softmax(0.1352337788608801 * [q_nope | q_rot][h] . [k_nope[h] | k_rot]^T, causal) v[h]
out = [o of the 128 heads] @ o_proj_weight^T                                               [seq, 7168]
```

Inputs: `hidden_states` `[batch, seq_len, 7168]`; `cos`, `sin` `[seq_len, 64]` (the model's YaRN tables at positions 0
.. seq_len - 1, columns 32-63 repeating 0-31); the weights in `nn.Linear` layout: `q_a_proj_weight` `[1536, 7168]`,
`q_a_layernorm_weight` `[1536]`, `q_b_proj_weight` `[24576, 1536]` (192 rows a head), `kv_a_proj_with_mqa_weight`
`[576, 7168]`, `kv_a_layernorm_weight` `[512]`, `kv_b_proj_weight` `[32768, 512]` (256 rows a head, keys first),
`o_proj_weight` `[7168, 16384]`. Output: `out` `[batch, seq_len, 7168]`. All bfloat16; nothing is mutated. The rotation
turns pair `(x[2i], x[2i+1])` of position `t` by the angle of `cos[t, i]`, `sin[t, i]` and writes the rotated evens
first, then the odds; each norm is `x * rsqrt(mean(x^2) + 1e-6)` times its weight. The softmax scale (`192^-0.5` times
the YaRN mscale squared) and the epsilon are constants. How the block is computed is free (fused or absorbed
projections, any attention tiling and accumulation order).

## Reference

`reference.py` computes each sequence in float64: both low-rank projections with their RMS norms, the interleaved
rotation with the given tables, causal attention a few heads at a time (the softmax written out as
`exp(x - max) / sum`), and the output projection; nothing is rounded. It follows `DeepseekV3Attention.forward` (lines
427-483) with `DeepseekV3RMSNorm.forward` (lines 47-52), `apply_rotary_pos_emb_interleave` (lines 310-346) and
`DeepseekV3Attention.expand_kv` (lines 407-424) of the file and commit above. Check: on CPU draws of this task's
generator (1 x 128, 3 x 129 and 2 x 300 tokens, two seeds each), Transformers' `DeepseekV3Attention` in float64 with
SDPA and with eager attention (its float32 casts promoted to float64) matched `reference.py` to at most 7.4e-15 of the
largest output element.

## Baseline

`baseline/kernel.py` ports `DeepseekV3Attention.forward` on its training path with the default "sdpa" attention
(`sdpa_attention_forward` of `src/transformers/integrations/sdpa_attention.py`, lines 94-197, on its path for this call:
no mask, causal) and the helpers above. Every step runs in bfloat16 as the module does; `scaled_dot_product_attention`
runs PyTorch's fused attention. No production kernel computes this block with its projections, so the port is the
baseline: **the score is the speedup over this PyTorch port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.312 | 3.26 | 8.76 | 26.1 | 12.0 | 8.44 | 0.901 | 62.4 | 102 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (the shortest training sample to the longest sequence taken; the
largest case, 8 x 8192 (65536 tokens), is a large per-device training micro-batch for this model). `workloads.json` has
66 cases, all checked for correctness; 9 are also timed, from 128 to 32768 tokens: 1 x 128, 1 x 2048, the inventory
point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024), 8 x 128, and 32768 tokens two ways (8 x 4096,
4 x 8192). The correctness-only cases cover sequences whose last chunk of 512 to 4096 rows holds 1 to 7 rows (1025 to
6147 tokens, alone and in batches), lengths that are odd multiples of 64 to 2048 (192 to 8128 tokens, alone and in
batches), last 64-, 128- and 256-row tiles of 1 row, 3 rows and one row short of the tile at the longest lengths
(6 x 6145, 1 x 6147, 5 x 7939, 1 x 8191, 7 x 8191), lengths and token counts at every residue modulo 32 (single
sequences of 145 to 624 tokens among them), token counts at every residue modulo 4 in each power-of-two range from 128
up, odd batches of short and mid-length sequences, a sequence's logits past 2^31 elements (from 4097 tokens), and both
axes at their maximum (8 x 8192).

## Inputs

All drawn by `inputs.py`; every value is synthetic (the checkpoint's license admits only its configuration).

- `cos`, `sin`: `DeepseekV3RotaryEmbedding`'s YaRN tables, rounded to bfloat16 as the model passes them to every layer.
- `hidden_states`, the input RMS norm's output: normal, plus 0.7 times a normal vector every token shares (the residual
  stream's mean) and a context part drifting along the sequence (a 16-token moving average in a random 64-wide
  subspace); scaled to unit RMS, each channel by `exp(0.25 z)`, and 4 outlier channels spike to 8 times the median scale
  on a random 1 in 32 tokens. Every sequence's first token (BOS) and a random 1 in 16 of the others (spike tokens) add a
  large component along a fixed direction each.
- Weights: normal with standard deviation `1/sqrt(fan_in)` (each head's query rows scaled by `exp(0.1 z)`);
  `q_a_layernorm_weight` is `0.6 exp(0.3 z)`, `kv_a_layernorm_weight` `1.6 exp(0.3 z)`. Head structure lies along random
  latent directions (whole latent channels for the self heads): every head reads the BOS key as a sink (logit offset
  uniform on [-2, 6], its value a tenth of a typical one's size); in 4 extreme heads spike queries give the BOS key a
  logit near 100; through the shared rotary key the other heads put a peak uniform on [0, 6] on a query's recent keys,
  and in 8 self heads queries and keys share a token's own content, raising a query's own key by 5 to 9.
- The first sequence of every draw holds a marker key past its first half and past its first B keys (B the largest power
  of two from 64 with B + 3 <= seq_len), which its last token reads with a logit of 200 in the extreme heads, and a
  runner-up key 9 below it in the extreme head where they are closest; the marker's value is small like the sink's.
- On the scored draws (logits in float64 from the inputs, every row): the largest logit per draw is 199.0 to 205.9, on
  the marker; 0.139% to 0.342% of the (head, query) rows have a logit past 88.7, all in the extreme heads, each with its
  next logit at least 8.99 lower; no other head's logit passes 29.8; every draw's row maxima span more than 202. From
  position 128 on, the self heads put 2.0% to 64.4% of their mass on the query's own key, the other heads' medians 1.8%
  to 25.0% on its 16 most recent keys, and the sink's largest share of a head's mass (the mean over its queries) is 5.9%
  to 70.5% per draw.

## Comparison

`out` uses `tolerance` with `atol` 0.09 and `rtol` 0 (each element within `0.09 + 2^-8 |y|` of the reference) instead of
the default `baseline_relative` with `k` 2. The baseline rounds the projections, the normalized latents, the rotated
queries and keys, the attention output and `out` to bfloat16 (largest `|err| - 2^-8 |y|` 0.0374 on the scored draws).
Implementations that round at other points err as much at other elements; one that normalizes and rotates in float32 and
rounds once exceeds the bias test's fallback allowance at `k` 8 on a scored draw (1.46 times it), while an SQNR over the
whole output cannot see one wrong token row of a large case. The tolerance has no bias test and keeps the row rule: a
zeroed token row fails wherever its largest element exceeds 0.09, as every row of every scored draw does (the smallest
row maximum is 0.573), and a row scaled by 0.8 fails too (its largest `0.2 |y| - 2^-8 |y|` is at least 0.112 on every
row of every scored draw).

The rule: `atol` is the smallest multiple of 0.01 at which implementations that keep the logits and softmax in float32
stay within the bound with their errors doubled on all 132 scored and 364 fresh draws: a float32 attention core,
bfloat16 probabilities in the `P V` product, absorbed MLA over the 512-wide latent, norms and rotation in float32
rounded once, and float32 throughout. Their largest `2 |err| - 2^-8 |y|` is 0.0887 (a scored 1 x 2106 draw).
Transformers' eager attention, which rounds the logits to bfloat16, is not in that set: it passes every draw measured
(largest `|err| - 2^-8 |y|` 0.0526) but not with its errors doubled (up to 0.1075, past 0.09 on 98 of the 496 draws).
