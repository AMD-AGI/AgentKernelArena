# Qwen3-Next-80B-A3B routed experts, backward, one 2-way expert-parallel rank (bf16, 256 of 512 experts, top-10)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `qwen3_next_80b_a3b`: `Qwen/Qwen3-Next-80B-A3B-Instruct`
  at revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7` (`hidden_size` 2048, `moe_intermediate_size` 512,
  `num_experts` 512, `num_experts_per_tok` 10, `norm_topk_prob` true, `hidden_act` "silu").
- Block: the routed experts `Qwen3NextExperts` (`model.layers.*.mlp.experts`,
  `src/transformers/models/qwen3_next/modeling_qwen3_next.py` lines 788-825 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`); this task is its vector-Jacobian product on one rank of 2-way expert
  parallelism (256 experts). In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the routed experts
  hold 28.7% of the model's training floor, 68% of it in the backward.

## Interface

- Inputs (T = `num_tokens`): `hidden_states [T, 2048]`, `w13 [256, 1024, 2048]` (the rank's `gate_up_proj`, gate
  rows first), `w2 [256, 2048, 512]` (`down_proj`), `grad_out [T, 2048]`, all bfloat16; `topk_weights [T, 10]`
  float32; `topk_ids [T, 10]` int32: an on-rank slot's expert id 0-255 (distinct within a token), or the off-rank id
  256 (`num_experts`, the input's `empty_id`) for a slot routed to the other rank, whose finite weight counts for
  nothing.
- Outputs: `grad_hidden_states [T, 2048]`, `grad_w13`, `grad_w2` (bfloat16, the weights' shapes) and
  `grad_topk_weights [T, 10]` float32; no mutable state. Per on-rank pair (`e = topk_ids[t, k]`,
  `w = topk_weights[t, k]`), with `[gate | up] = hidden_states[t] @ w13[e]^T` and `a = silu(gate) * up`:

```text
g                        = (grad_out[t] @ w2[e]) * w
grad_up = g * silu(gate),  grad_gate = g * up * silu'(gate)
grad_hidden_states[t]   += [grad_gate | grad_up] @ w13[e]       (summed over the token's on-rank slots)
grad_w13[e]             += [grad_gate | grad_up]^T hidden_states[t]
grad_w2[e]              += w * grad_out[t]^T a
grad_topk_weights[t, k]  = grad_out[t] . (a @ w2[e]^T)
```

- Off-rank slots get a zero `grad_topk_weights`, tokens without an on-rank slot a zero `grad_hidden_states` row and
  experts without rows zero weight gradients. Nothing the forward saved is given. This is a rank in Transformers'
  `AllReduceEP` view; `AllToAllEP` hands a rank the same on-rank pairs, so a default-routing case of T tokens is one
  rank of a group whose 2 ranks hold T/2 tokens each.

## Reference

`reference.py` takes `torch.autograd.grad` through `Qwen3NextExperts.forward` (lines 801-825) in float64, one expert
at a time; nothing is rounded. Check: Transformers' own `Qwen3NextExperts` with 256 experts (eager; its loop skips the
off-rank id), in float64 with `.backward(grad_out)`, matched it to 6.2e-15 of each gradient's largest value or better
on both draws of six cases from 128 to 65533 tokens (collapsed, `_local`, `_sparse`, `_blocktail` among them).

## Baseline

`baseline/kernel.py` is the backward autograd takes, given float32 routing weights, through Transformers' default
experts implementation, `grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines 424-537, with
`_grouped_linear` at 386-421 and `_default_apply_gate` at 568-579) and its expert-parallel handling of off-rank
slots, written out at autograd's rounding points: it recomputes the gate/up and down products (the routing weight's
gradient reads the down product), rounds the down product's gradient, `grad_out` times the routing weight, to
bfloat16, runs bfloat16 GEMMs with float32 accumulation and autograd's SiLU-and-mul backward, sums each weight
gradient per expert in float32 and rounds it once, and adds each token's slot rows of `grad_hidden_states` with one
bfloat16 `index_put_` in expert order. No production kernel computes this backward, so **the score is the speedup
over this port**. `torch._grouped_mm` cannot be captured in a CUDA graph on ROCm, so each grouped product is a
`torch.bmm` over blocks of the expert-sorted rows (every expert padded to whole blocks, the block count fixed at the
most any routing needs); it gathers one expert's weights per block, so its time is not Transformers' speed.

Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `num_tokens` | 128 | 512 | 2048 | 4093 | 8192 | 12288 (`_local`) | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 9.22 | 10.5 | 13.0 | 15.7 | 19.3 | 22.7 | 26.2 | 35.6 |

## Workloads

`num_tokens` is the expert-parallel group's micro-batch, batch x sequence flattened (sequence 128-8192), from 128 to
65536 tokens. The 52 cases:

- Eight performance cases (also checked): 128, 512, 2048, 4093 (the inventory point), 8192, 12288 (`_local`), 16384
  and 32768 tokens. The largest checked case is the axis maximum, 65536.
- Across all cases: every residue of the token count modulo 16 below 9300 tokens, an odd count in every power-of-two
  range, odd multiples of every power of two from 16 to 65536 and of 32 to 2048 within [4096, 8192), one short of
  144, 160, 192 and 256, one past 128 and 8192, and tails past half a 128- and a 256-token tile in every factor-of-4
  range of the timed sizes.
- Stresses, each in a small case and one of 63488 tokens or more: a collapsed router (`_collapsed`), a more
  confident one (`_peaked`), 16 of the rank's experts without rows (`_sparse`), routing that favours the rank
  (`_local`), zero `grad_out` rows (`_masked`) and exposed low-energy units (`_exposed`). `_blocktail` (65533 tokens)
  sets every expert's row count: 8 of the rank's experts get none, the others 256 q + r rows, r cycling over 1, 255,
  127, 63, 31, 2, 3, 7, 15, 129, 65, 33 and 17. `_hardtail` cases (65535, 65281 and 65283 tokens: a last block of
  B - 1, 1 and 3 tokens for every B from 4 to 256) make the last 256 tokens' `grad_out` rows 16 times larger.

## Inputs

All synthetic, drawn by `inputs.py`.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.25 z)`, unit mean
  square, plus a common component of norm 16 every token shares. One token in 256 (at least one) is a spike token (4
  channels at 16 times the median scale); one in 1024 (at least one) holds +-45.25 in one channel, which each
  expert's super-weight unit reads with gate and up rows of +-7 (its `w2` column 2048 times smaller); meeting a
  positive super gate on the rank its activation passes float16's range (on 102 of the 104 scored draws).
- `w13`, `w2`: normal with standard deviation 1/sqrt(fan-in), except per expert 2 units with gate rows 32 times
  larger and up rows and `w2` columns 32 times smaller (some |gate| past 88.7 on every scored draw) and 4 units with
  gate rows 5 times larger and up rows 5 times smaller (gates over SiLU's near tails).
- `topk_ids`, `topk_weights`: `Qwen3NextTopKRouter` in float64 over all 512 experts (softmax over the logits, the top
  10, renormalized to sum to one, largest first; router rows of standard deviation 2/sqrt(2048) times `exp(0.2 z)`
  per expert), then the rank's local ids: without a stress 4.42 to 5.63 of a token's 10 slots are on the rank on
  average per scored draw. `_collapsed` points 4 of the rank's experts' router rows along a shared component of norm
  14 in every token; `_peaked` doubles the router's scale; `_sparse` zeroes 16 of the rank's experts' router rows;
  `_local` raises the rank's logits by about 1.5 (7.95 to 8.39 on-rank slots per token, all 10 for 9.9% to 17.4% of
  the tokens); `_blocktail` deals its row counts to the tokens in turn, weights the softmax of the chosen logits.
- `grad_out`: normal, per-token scales `exp(0.5 z)`, root mean square 2^-20 (a token-mean loss without loss scaling),
  2^12 times larger (a token-sum loss) in the 24 cases `TOKEN_SUM_CASES` in `inputs.py` lists; massive tokens' rows
  2^-17 times smaller. `_masked` zeroes the rows of the last floor(T/32) tokens (at least 16) and of floor(T/64) (at
  least 8) earlier on-rank tokens; `_exposed` bands the near-tail units' gates at 4.25, 4.75, -5.5 and -7.5 and adds
  cold massive tokens (see `task.yaml`), so that the weight gradients' SQNR sees them.

## Comparison

All four outputs use `sqnr` instead of the default `baseline_relative`: `grad_hidden_states` 40.5 dB, `grad_w13`
41.5, `grad_w2` 42.5 and `grad_topk_weights` 42. Correct implementations that round at other points than the
baseline put single elements far past the default allowance (twice the baseline's error there or its row's RMS):
12.8 times the baseline's error in `grad_hidden_states` (slot rows added in bfloat16 in another order), 40.6 in
`grad_topk_weights`, 73.8 in `grad_w2` and 2441 in `grad_w13` (SiLU-and-mul and its backward in float32, rounded
once). With their errors doubled no `k` up to 8 keeps `grad_hidden_states` or `grad_topk_weights` within a fraction
of 2e-5; at 128 tokens an expert's weight gradients sum about 2.5 rows. Each floor is at least 3.4 dB below the
least accurate correct implementation over 1226 draws (both scored draws of every case and named fresh draws of every
case, most at 128 to 1000 tokens): 43.94, 46.33, 46.06 and 45.45 dB. Those implementations round where the module
rounds or once per fused step, add slot rows in several orders, apply the routing weight before or after the down
product's gradient, or keep float32 throughout. The baseline reads 44.73 to 45.87, 46.66 to 47.41, 46.56 to 47.01 and
47.18 to 49.06 dB on the scored draws, against the reference rounded to each output's dtype.
