# Backward of the attention block of Qwen3-30B-A3B (bf16, hidden 2048, 32 query heads, 4 key/value heads of 128)

## Census origin

- Subset `model`; models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`)
  and `qwen3_omni_30b_a3b` (`Qwen/Qwen3-Omni-30B-A3B-Instruct` at `26291f793822fb6be9555850f06dfe95f2d7e695`, the
  thinker's text model); phase train; direction backward.
- Block: `Qwen3MoeAttention` (`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines 121-191 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`), in all 48 layers; Qwen3-Omni's
  `Qwen3OmniMoeThinkerTextAttention` (`modeling_qwen3_omni_moe.py` lines 1425-1499) is the same code with the same
  constants (its rotary embedding gives the same tables for text). The Census v2 training inventory (MI355X, batch 1,
  4093 tokens) gives the block 29.2% of each model's training floor, 68% of it in the backward.
- Configuration: hidden size 2048, 32 query and 4 key/value heads of 128, `rms_norm_eps` 1e-6, `rope_theta` 1e6 without
  scaling, no projection biases, no sliding window.

## Interface

The forward, per sequence of `seq_len` tokens (training: no cache, no padding, positions 0 .. seq_len - 1):

```text
q = hidden_states @ q_proj_weight^T                  [seq_len, 32 heads, 128]
k = hidden_states @ k_proj_weight^T                  [seq_len, 4 heads, 128]
v = hidden_states @ v_proj_weight^T                  [seq_len, 4 heads, 128]
q = q * rsqrt(mean(q^2) + epsilon) * q_norm_weight   per head, over its 128 channels; k likewise with k_norm_weight
q = q * cos + rotate_half(q) * sin                   rotate_half(x) = [-x[64:], x[:64]]; k likewise
a[h] = softmax(q[h] k[h // 8]^T / sqrt(128), causal) v[h // 8]
out = a @ o_proj_weight^T                            [seq_len, 2048]
```

Inputs: `hidden_states` and `grad_out` `[batch, seq_len, 2048]`; `cos`, `sin` `[seq_len, 128]` (the model's tables,
shared by the batch, equal halves); `q_proj_weight` `[4096, 2048]`, `k_proj_weight`, `v_proj_weight` `[512, 2048]`,
`o_proj_weight` `[2048, 4096]`, `q_norm_weight`, `k_norm_weight` `[128]`; `epsilon`, a float scalar in [1e-6, 2.0] (1e-6
unless a case sets another). Outputs: the gradients of `sum(out * grad_out)` with respect to `hidden_states` and the six
parameters, `grad_<name>` in each tensor's shape (parameter gradients summed over the batch). Every tensor is bfloat16;
nothing is mutated. Nothing the forward saved is given: an implementation recomputes what it needs.

## Reference

`reference.py` runs `torch.autograd.grad` through the float64 forward, one sequence at a time, the attention (softmax
written out as `exp(x - max) / sum`) one block of 1024 queries at a time and the output projection's gradients written
out; nothing is rounded. Check: on seeds 11 and 12 of 1 x 128, 3 x 129, 2 x 1000, 1 x 4093 and 2 x 2048 (`epsilon` 1e-6
to 1.0), both Transformers modules in float64 (eager attention, float32 casts promoted), matched all seven gradients to
at most 6.8e-15 of each one's largest element.

## Baseline

`baseline/kernel.py` ports `Qwen3MoeAttention.forward` (lines 151-191 with its decorator) on its training path with the
default "sdpa" attention and the helpers it calls (`rotate_half`, `apply_rotary_pos_emb`, `Qwen3MoeRMSNorm.forward`,
`sdpa_attention_forward`) and takes the backward with `torch.autograd.grad` up to the output projection's input, whose
two gradients are written out as `F.linear`'s backward computes them (its forward output is not computed). No
production kernel computes this block's backward with its projections, norms and rotary embedding, so the port is the
baseline: **the score is the speedup over this PyTorch port.** It recomputes the projections, norms, rotary embedding
and attention forward, rounding where the module rounds, and is bitwise reproducible.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph time, MI355X):

| case | 1 x 128 | 8 x 128 | 1 x 2048 | 1 x 4093 | 8 x 1024 | 4 x 2048 | 1 x 8192 | 8 x 4096 | 4 x 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms | 0.509 | 0.830 | 2.10 | 3.64 | 4.57 | 6.01 | 8.20 | 23.7 | 29.7 |

## Workloads

`batch` 1-8 sequences of `seq_len` 128-8192 tokens (at most 65536 tokens), 55 cases. Nine performance cases run from 128
to 32768 tokens: 1 x 128, 8 x 128, 1 x 2048, the inventory point 1 x 4093, 8192 tokens three ways (1 x 8192, 4 x 2048,
8 x 1024), 8 x 4096 and 4 x 8192. Correctness-only cases: 8 x 8192; sequences of 129 to 143 tokens whose lengths and
token counts take every residue modulo 16; odd batches of short, mid-length and long sequences; odd multiples of 32 to
2048 tokens between 4096 and 8192; tails of 127 and 255 tokens; 2 x 5793, whose full logits pass 2^31 elements; 7 x 8191
and 8 x 8191 (`_hardtail`) with a partial last block of every power of two from 4 and from 16 up to 256 tokens;
sequences of 2049 to 8159 tokens ending in 1-31 rows past a 64-, 128- or 256-row tile: 1 x 2049, 1 x 2051 and 7 x 2055
(1, 3 and 7 rows), 1 x 7943 and 8 x 7943 (7 past 256) and 4 x 8071 (7 past 128), and the longest length and largest
token count with such a tail past 256 (1 x 7967, 8 x 7967), 128 (1 x 8095, 8 x 8095) and 64 (8 x 8159), all but
1 x 2049, 1 x 2051 and 4 x 8071 `_hardtail`; and three `_marker` cases, 1 x 142, 7 x 7203 and 8 x 8192. Some
correctness-only cases use `epsilon` 0.25, 1.0 or 2.0, at every batch size and in every power-of-two band of lengths.
The largest timed case has 32768 tokens, the largest checked one 65536.

## Inputs

All drawn by `inputs.py`; weight scales follow summary statistics of the trained checkpoint's attention parameters
(`Qwen/Qwen3-30B-A3B` at the pinned revision, Apache-2.0). Suffix-keyed structure is absent from cases added later.

- `grad_out`, drawn first: normal with standard deviation 2^-20 (a token-mean loss's gradient in bfloat16 training
  without loss scaling); in `_hardtail` cases the batch's last 16 token rows are 64 times larger.
- `hidden_states`: the input RMS norm's output. Normal, each channel scaled by `exp(0.5 z)` with 4 outlier channels at 8
  times the median scale, normalized to unit mean square, plus a component of norm 3 along a random direction `u` (the
  residual stream's mean). The first token of every sequence is an attention sink lying almost entirely on 3 random
  "massive" channels.
- Weights: normal with standard deviations 0.026 (`q_proj`), 0.025 (`k_proj`), 0.030 (`v_proj`) and 0.026 (`o_proj`);
  `q_norm_weight` and `k_norm_weight` are `m exp(s z)` (`z` standard normal clipped to [-3, 3]) with medians 1.7 and
  1.8, log spreads 0.3 and 0.35 and up to 4 and 6 channels near zero.
- Sink: channels 48-63 (the first half's 16 lowest-frequency ones) carry it, with weights `p` uniform on [0.5, 1.5]:
  every key head's rows there read the massive channels, `k_norm_weight` there being `3.5 sqrt(p)`, so the sink's key
  lies on them; every query head's rows there read `u` with strength `s p` (`s` uniform on [0, 0.35], on [1.5, 1.9] for
  3 strong heads), `q_norm_weight` there being `2.5 sqrt(p)`. `v_proj_weight`'s columns at the massive channels are 0.1
  times the usual (a small sink value).
- Self heads: 4 query heads of one key/value group mix that group's key rows into their own outside the sink channels
  (weight `m` uniform on [0.3, 0.5]) and do not read the sink, so a query puts a large share of its mass on its own
  key and a sequence's last keys carry key and value gradient.
- `_marker` cases: in sequence `b` the token at `min(seq_len // 4 + 8 b, seq_len - 2)` becomes a marker, `a sqrt(2048)`
  times the sink's direction plus `sqrt(1 - a^2)` times its own state, and every 31st token after it a reader,
  `0.6 x + 0.8 sqrt(2048) u`, whose queries in the heads that read `u` lie almost wholly on the sink channels. `a` sets
  the median, over the strong heads' reader rows, of the sink's logit less the marker's to `min(9, max(3, m - 92))`, `m`
  the median of the sink's logits there.
- On the scored draws (float64 logits from the inputs, every row of every sequence and head): the largest logit of a
  draw lies between 89.3 and 123.3, in a strong head, past 88.7 (where `exp` overflows float32) in every draw; outside
  the `_marker` cases, the other heads' logits of keys other than the sink stay below 63.1. In each `_marker` draw,
  269 to 114167 rows hold two logits past 88, the sink's and the marker's, 1.5 to 17.6 below it. On the draws of
  1 x 4093, 4 x 2048, 1 x 8192 and 8 x 128 (a head's softmax weight, averaged over its queries and the sequences):
  strong heads put more than 0.99 on the sink, the others but the self heads 0 to 0.99, and self heads 0.16 to 0.96 on
  the query's own key (other heads at most 0.05).

## Comparison

Every output uses `sqnr`, against the reference rounded to bfloat16, with `min_db` 31.5 (`grad_hidden_states`), 30.8
(`grad_q_proj_weight`), 30 (`grad_k_proj_weight`), 37 (`grad_v_proj_weight`), 33.5 (`grad_o_proj_weight`), 28
(`grad_q_norm_weight`) and 28.5 (`grad_k_norm_weight`). An element-wise bound relative to the baseline's error does not
fit: the baseline rounds the normalized and rotated queries and keys to bfloat16 several times, so its logits err in
proportion to their size, and a correct implementation rounding at other points makes an independent error of similar
size (`grad_hidden_states` needed `k` above 8), which the weight gradients sum over every token.
Each floor is at least 3 dB below the least accurate of the baseline and implementations that keep the logits and
probabilities in float32 (probabilities and their gradients rounded to bfloat16 for the matrix products included), over
the 110 scored draws and 4652 fresh ones (lowest SQNRs 34.93, 33.84, 33.21, 40.12, 36.81, 31.17 and 31.93 dB, in order).
Rounding the logits themselves to bfloat16, as Transformers' eager attention does, costs about 3 dB and can fail these
floors.
