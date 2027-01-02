# DeepSeek-V3 multi-head latent attention block, backward (bf16, hidden 7168, 128 heads, q latent 1536, kv latent 512)

## Census origin

- Subset `model`; model `deepseek_v3` (`deepseek-ai/DeepSeek-V3` at revision
  `e815299b0bcbac849fa540c768ef21845365c9eb`); phase train; direction backward.
- Block: `DeepseekV3Attention` (`model.layers.*.self_attn`,
  `src/transformers/models/deepseek_v3/modeling_deepseek_v3.py` lines 349-483 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`, with the default `sdpa` attention). The Census v2 training inventory
  (MI355X, batch 1, 4093 tokens) gives the model's 61 such blocks 25.9% of its training floor (24.7% in the 58 MoE
  layers, 1.3% in the 3 dense ones), 70% of it in the backward; the forward is the `mla_attention_block` task of the
  same scenario.
- Configuration: `hidden_size` 7168, 128 heads, `q_lora_rank` 1536, `kv_lora_rank` 512, head dims 128 + 64 (query and
  key) and 128 (value), no biases, `rope_interleave`, YaRN rotary scaling (factor 40, 4096 original positions, betas 32
  and 1, `mscale_all_dim` 1) on `rope_theta` 10000; both latent norms keep the default epsilon, 1e-6.

## Interface

The vector-Jacobian product of `DeepseekV3Attention`'s forward, the `mla_attention_block` task of this scenario: the
query latent `RMSNorm(hidden_states @ q_a_proj_weight^T)` and its `q_b_proj` (128 heads of 128 nope + 64 rotary
channels), the kv latent `[c 512 | k_rot 64] = hidden_states @ kv_a_proj_with_mqa_weight^T` with `RMSNorm(c)` and its
`kv_b_proj` (128 key + 128 value channels a head), `q_rot` and the shared `k_rot` rotated in interleaved pairs by the
tables, causal softmax attention with scale 0.1352337788608801 (`192^-0.5` times the YaRN mscale squared), and `o_proj`.
Inputs: the forward's (`hidden_states` `[batch, seq_len, 7168]`; `cos`, `sin` `[seq_len, 64]`; the seven weights in
`nn.Linear` layout, `q_a_proj_weight` `[1536, 7168]`, `q_a_layernorm_weight` `[1536]`, `q_b_proj_weight`
`[24576, 1536]`, `kv_a_proj_with_mqa_weight` `[576, 7168]`, `kv_a_layernorm_weight` `[512]`, `kv_b_proj_weight`
`[32768, 512]`, `o_proj_weight` `[7168, 16384]`) and `grad_out` `[batch, seq_len, 7168]`, the gradient of the output.
Outputs: `grad_hidden_states` and `grad_<weight>` for each of the seven weights, in its shape; the tables get none. All
bfloat16; nothing is mutated. The norms' epsilon (1e-6) and the softmax scale are constants. Nothing the forward saves
is given: an implementation recomputes what it needs, and how is free (fused projections, absorbed MLA, flash attention
with any tiling, recomputation and accumulation order).

## Reference

`reference.py` takes `torch.autograd.grad` through a float64 forward, one sequence at a time (the weight gradients
summed over sequences in float64), recomputing each few heads' attention in the backward; nothing is rounded. The
forward follows `DeepseekV3Attention.forward` (lines 427-483) with `DeepseekV3RMSNorm.forward` (lines 47-52),
`apply_rotary_pos_emb_interleave` (lines 310-346) and `DeepseekV3Attention.expand_kv` (lines 407-424) of the file and
commit above. Check: on CPU draws of this task's generator (1 x 128 and 3 x 129 tokens, two seeds each), the gradients
of Transformers' `DeepseekV3Attention` in float64 with SDPA and with eager attention (its norms' and softmax's float32
casts promoted to float64) matched `reference.py` to at most 6.8e-15 of each gradient's largest element.

## Baseline

`baseline/kernel.py` ports `DeepseekV3Attention.forward` with the default "sdpa" attention and the helpers above, runs
it in bfloat16 as the module does up to the attention output that `o_proj` reads, and takes the backward with
`torch.autograd.grad`; `o_proj`'s two gradients are written out as `F.linear`'s backward computes them, without the
projection's forward output, which no gradient needs. No production kernel computes this block's backward with its
projections, norms and rotary embedding, so the port is the baseline: **the score is the speedup over this PyTorch
port.**

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 1 x 2048 | 1 x 4093 | 1 x 8192 | 4 x 2048 | 8 x 1024 | 8 x 128 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 1.13 | 15.6 | 42.4 | 112 | 59.2 | 32.6 | 3.08 | 323 | 438 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (128 is the shortest training sample and 8192 the longest sequence
taken; the largest case, 8 x 8192 = 65536 tokens, is a large per-device training micro-batch for this model).
`workloads.json` has 73 cases, all checked for correctness; 9 are also timed, from 128 to 32768 tokens: 1 x 128,
1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048, 8 x 1024), 8 x 128, and 32768 tokens
two ways (8 x 4096, 4 x 8192). The correctness-only cases cover sequences whose last chunk of 512 to 4096 rows holds 1
to 7 rows (1025 to 6147 tokens, alone and in batches), lengths that are odd multiples of 64 to 2048 (192 to 8128 tokens,
alone and in batches), last 64-, 128- and 256-row tiles of 1 row, 3 rows and one row short of the tile at the longest
lengths (6 x 6145, 1 x 6147, 5 x 7939, 1 x 8191, 7 x 8191), lengths and token counts at every residue modulo 32 (single
sequences of 145 to 624 tokens among them), token counts at every residue modulo 4 in each power-of-two range from 128
up, odd batches of short and mid-length sequences, one sequence's `[128, seq_len, seq_len]` logits past 2^31 elements
(from 4097 tokens), both axes at their maximum (8 x 8192), and seven `_hardtail` cases, whose batch's last 16 tokens
carry 64 times the gradient (Inputs): 7 x 8185 and 8 x 8191, and, because under the causal mask only a sequence's last
queries read its last keys, 2 x 2049 (1 token past a multiple of 512, 1024 and 2048), 5, 6 and 8 x 4097 (1 token past a
multiple of every chunk width from 512 to 4096) and 3 x 2112 (an odd multiple of 64).

## Inputs

All drawn by `inputs.py`, with the forward task's generator for the forward inputs; every value is synthetic (the
checkpoint's license admits its configuration only).

- `cos`, `sin`: `DeepseekV3RotaryEmbedding`'s YaRN tables, rounded to bfloat16 as the model passes them to every layer.
- `hidden_states`: the input RMS norm's output, normal with a shared mean component, a context part drifting along the
  sequence, per-channel scales `exp(0.25 z)`, 4 outlier channels spiking to 8 times the median scale on 1 in 32 tokens,
  BOS and 1 in 16 spike tokens. Weights: normal, standard deviation `1/sqrt(fan_in)`; norm weights `0.6 exp(0.3 z)`
  (query latent) and `1.6 exp(0.3 z)` (kv latent), so neither mean is near 1. Along random latent directions (whole
  channels for the self heads), every head reads the BOS key as a sink (logit offset uniform on [-2, 6], its value a
  tenth of a typical one); in 4 extreme heads spike queries give it a logit near 100; the other heads put a rotary peak
  uniform on [0, 6] on a query's recent keys, and in 8 self heads a query's own key gets 5 to 9 more.
- The first sequence holds a marker key past its first half and past its first B keys (B the largest power of two from
  64 with B + 3 <= seq_len), which its last token reads with a logit of 200 in the extreme heads, and a runner-up key 9
  below it; that token's `grad_out` row is turned toward the marker's value less the runner-up's.
- `grad_out`: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training without loss
  scaling); in cases whose id ends in `_hardtail` (keyed on that suffix) the batch's last 16 tokens' rows are 64 times
  larger; a fair coin per draw multiplies the whole tensor by 2^12 (a token-sum loss; 72 of the 146 scored draws, both
  draws of 8 x 8192 and one of each of 7 x 8191 and 7 x 8185 among them); last, a random 1 in 64 of the tokens other
  than each sequence's first and last 16 get zero rows.

## Comparison

Every output uses `sqnr` (against the reference rounded to bfloat16) instead of the default `baseline_relative`, with
`min_db` 30.5 (`grad_hidden_states`), 31 (`grad_q_a_proj_weight`, `grad_q_a_layernorm_weight` and
`grad_q_b_proj_weight`), 36.5 (`grad_kv_a_proj_with_mqa_weight`), 34.5 (`grad_kv_a_layernorm_weight`), 36.5
(`grad_kv_b_proj_weight`) and 38 (`grad_o_proj_weight`). An element-wise bound relative to the baseline's error does not
fit. The baseline's fused attention backward keeps its softmax and score gradients in float32; correct implementations
that round elsewhere err at single elements far past the baseline's error there and over its row: Transformers' eager
attention, with bfloat16 logits and probabilities, up to 37.9 times in `grad_hidden_states` (past the 16-fold peak any
admitted element may reach), and flash-style kernels with bfloat16 probabilities and score gradients and
`D = rowsum(dO * O)` from their output up to 44.3 times in `grad_kv_b_proj_weight`. So `grad_hidden_states` keeps the
whole-output rule rather than a per-row one. Many rows put most of their mass on one key (the sink, a self head's own
key, the extreme heads' spike rows), where the query gradient is a small difference with an independent rounding sample
per implementation. Each floor is at least 3 dB below the lowest SQNR of those implementations (eager attention;
flash-style with `D` from the bfloat16 or float32 output or as `rowsum(P * dP)`, and with float32 probabilities) over
the scored draws and 537 fresh ones: 33.89, 34.10, 33.80, 34.37, 39.70, 37.91, 39.70 and 41.49 dB in the order above,
except `grad_q_a_layernorm_weight`'s, 2.80 dB below eager attention on a fresh draw of 5 x 4097 (`_hardtail`). The
floors were set before the cases at 2049, 4097 and 2112 tokens were added and were kept, as no correct implementation
fails them; a 3 dB margin there would need 30.8. Each floor rejects a uniform 3% scale error of its output alone, and
the `_hardtail` cases make a reduction that leaves out the batch's last partial block of tokens show in every weight
gradient.
