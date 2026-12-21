# Routed experts of Qwen3-30B-A3B and Qwen3-Omni-30B-A3B, backward (bf16, 128 experts, top-8, hidden 2048, intermediate 768)

## Census origin

- Subset `model`, phase `train`, direction `backward`. Models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`) and `qwen3_omni_30b_a3b` (`Qwen/Qwen3-Omni-30B-A3B-Instruct` at
  `26291f793822fb6be9555850f06dfe95f2d7e695`, its thinker's `text_config`). Both `config.json` give `hidden_size` 2048,
  `moe_intermediate_size` 768, `num_experts` 128, `num_experts_per_tok` 8, `norm_topk_prob` true and `hidden_act`
  "silu"; each of their 48 decoder layers has an MoE block, none a shared expert.
- Block: the routed experts `Qwen3MoeExperts` (`src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` lines 210-247
  of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) of `Qwen3MoeSparseMoeBlock`; Qwen3-Omni's
  thinker runs the same code as `Qwen3OmniMoeThinkerTextExperts`
  (`src/transformers/models/qwen3_omni_moe/modeling_qwen3_omni_moe.py` lines 1301-1340).
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the routed experts hold 49.7% of each model's
  training floor, 68.7% of it in their backward (34.2% of the floor). The router is its own task (its top-8 choice can
  flip under rounding); this one takes `topk_ids` as given and returns the gradient of `topk_weights`.

## Interface

```text
[gate | up] = hidden_states[t] @ w13[e].T          e = topk_ids[t, k]; gate the first 768 outputs, up the last 768
a = silu(gate) * up;  y = a @ w2[e].T;  out[t] = sum over k of topk_weights[t, k] * y      (the forward)
```

- Inputs (T = `num_tokens`, 128 to 65536): the forward's `hidden_states [T, 2048]`, `w13 [128, 1536, 2048]`
  (`gate_up_proj`) and `w2 [128, 2048, 768]` (`down_proj`), bfloat16, `topk_weights [T, 8]` float32 and
  `topk_ids [T, 8]` int32 (a token's 8 ids are distinct), and `grad_out [T, 2048]` bfloat16, the loss's gradient of
  `out`. Nothing the forward saved is given.
- Outputs, each in its input's dtype and layout: `grad_hidden_states [T, 2048]`, `grad_w13`, `grad_w2` and
  `grad_topk_weights [T, 8]`. Every (token, slot) pair contributes; an expert without rows gets zero weight gradients.
  No mutable state.
- In the bfloat16 model the router hands the experts bfloat16 weights; the operator takes them in float32, as the
  `fused_moe` forward does.

## Reference

`reference.py` takes `torch.autograd.grad` through `Qwen3MoeExperts.forward` (lines 223-247 of the class at 210-247) in
float64, one expert at a time; nothing is rounded. Check: the pinned `Qwen3MoeExperts` and
`Qwen3OmniMoeThinkerTextExperts` (eager, float64, `.backward(grad_out)` on MI355X) agree with it to below 6e-15 of the
largest value of each output (`grad_topk_weights` exactly) on both draws of the 132-, 1161- (peaked), 2734- (collapsed)
and 4093-token cases.

## Baseline

`baseline/kernel.py` is the backward autograd takes, given float32 routing weights, through Transformers' default
experts implementation for `Qwen3MoeExperts`, `grouped_mm_experts_forward` (`src/transformers/integrations/moe.py` lines
424-537), written out with autograd's dtypes and rounding points. It recomputes the gate/up product, the activation and
the down product (the routing weights' gradient reads the down product's output) and nothing else of the forward;
bfloat16 GEMMs give the input gradients, per-expert float32 sums rounded once the weight gradients, and a token's 8
hidden-state gradient rows are added in bfloat16 in the expert-sorted order, as autograd's index backward does.

No production MoE backward kernel exists in this repository, so the baseline is PyTorch. `torch._grouped_mm` with an
offsets tensor copies the offsets to the host on ROCm and cannot be captured in a CUDA graph, so each grouped product is
a `torch.bmm` over fixed-size blocks of the expert-sorted rows, each expert's rows padded to whole blocks. **The score
is the speedup over this port.** Measured times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `num_tokens` | 128 | 2048 | 4093 | 8192 | 16384 | 32768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (ms) | 7.16 | 11.9 | 13.3 | 19.4 | 24.3 | 38.3 |

## Workloads

`num_tokens` is a training micro-batch, batch x sequence length (sequence 128-8192) flattened (the experts act on each
token alone): 1 x 128 to 8 x 8192. Six timed cases: 128, 2048, the inventory point 4093, 8192, 16384 and 32768 (the
largest timed). 38 more are correctness-only, up to the axis maximum, 65536 tokens with a collapsed router (the largest
checked, first). Across the 44 cases:

- every residue of the token count modulo 16 below 10000 tokens, every residue modulo 4 in each power-of-two bucket from
  1024 up (the last ending at 65536), an odd count in each power-of-two bucket from 1024 up, and odd multiples of every
  power of two from 16 to the axis maximum, those from 32 to 2048 in both 4096-8191 and 32768-65536;
- 65535 (`_hardtail`: 255 past a multiple of 256, the last 256 tokens' `grad_out` rows 8 times larger), 65317 (37 past a
  multiple of 256) and 2079 (31 past 2048);
- the router kinds of Inputs at a small and a large size: collapsed at 2734 and 65536 tokens, peaked at 1161 and 32896,
  sparse at 271 and 32800; `_exposed` structure at 4099 and 33024.

## Inputs

Drawn by `inputs.py` (details in its docstring); weights take the configs' `initializer_range` 0.02. Ranges below are
over both draws of every case.

- `hidden_states`: the post-attention RMS norm's output, normal with per-channel scales `exp(0.25 z)`, unit mean square,
  plus a common component of norm 16 every token shares. One token in 256 is a spike token (4 channels at 16 times the
  median scale) and one in 1024 a massive token (one channel at +-45.25).
- `w13`, `w2`: normal with standard deviation 0.02. Per expert, 3 units have gate rows 32 times larger (gates past
  +-88.7, largest |gate| per draw 317.2 to 320.4), their up rows and `w2` columns 32 times smaller; 6 units have gate
  rows 5 times larger (SiLU's near tails), their up rows 5 times smaller; a super-weight unit holds +-7 in the massive
  channel, its `w2` column 2048 times smaller. Where a massive token meets a super gate of its sign the activation
  reaches about 1.0e5, past float16's maximum: 3 to 308 activations per draw.
- `topk_ids`, `topk_weights`: `Qwen3MoeTopKRouter` in float64 on the generated hidden states (logits with a standard
  deviation of about 2). Without a router stress the busiest expert gets 2.12 to 4.00 times the mean load. `_collapsed`:
  4 experts read the hidden states' common component and are in at least 99.9% of the tokens' top 8; `_peaked`: logits
  with twice the spread; `_sparse`: 16 experts (0-3, 124-127 and a run of 8) are never chosen. From 4096 tokens, 11
  experts get row counts of 1, 2, 3, 31, 33, 63, 65, 127, 129, 255 and 0 modulo 256: their smallest-weight slots move to
  other experts, keeping their weights.
- `grad_out`: normal, per-token scales `exp(0.5 z)`, root mean square 2^-20 (a token-mean loss in bfloat16 training), or
  2^-8 (a token-sum loss) by a fair coin per draw (38 of the 88 scored draws, 8 of the 24 from 32768 tokens up); one
  token in 8 a further 2^-20 smaller, the massive tokens 2^-17; one token in 1024 (at least 2) exactly zero, a token
  left out of the loss.
- `_exposed`: the near-tail units' gates sit in narrow bands, seen by the weight gradients; cold massive tokens get an
  ordinary token's `grad_out` row, the other massive tokens a row raised so their super-unit activations reach
  `grad_w2`, and the confidently predicted tokens a row raised so their slots reach `grad_topk_weights`.

## Comparison

- `grad_hidden_states` uses `baseline_relative` with `k = 8` and `max_violation_fraction = 2.29e-5` (6 elements at 128
  tokens, 3073, 1.5 token rows, at 65536). The baseline adds a token's 8 rows in bfloat16 in the expert-sorted order;
  other orders and float32 sums err elsewhere. Over both scored draws of every case and 466 fresh draws (60 per case up
  to 300 tokens): implementations adding the rows in float32 (with the module's or a fused activation's rounding, the
  routing weight applied before or after rounding, split weight-gradient sums, or float32 throughout) stay within the
  bound with their errors doubled (at most 3.9e-6 of a draw's elements need more than `k / 2`); those adding them in
  bfloat16 (Transformers' default module and eager loop, fused kernels in slot order or its reverse) pass with their own
  errors, not doubled (at most 7.7e-6 need more than `k`). Every one's largest error stays below 1.9 times the bound and
  its mean error below 0.75 of the bias threshold.
- `grad_w13` uses `sqnr` with a minimum of 42.3 dB, `grad_w2` and `grad_topk_weights` 43.2 dB, against the reference
  rounded to the output's dtype. At 128 to 140 tokens 3 to 7 experts get a single row: there a weight-gradient row is
  one token's terms, and an element-wise bound compares the relative errors of two scalars at points of cancellation (a
  nearly cancelling `grad_out[t] @ w2[e]`, a gate near the zero of `silu'`); a row of `grad_topk_weights` holds only 8
  float32 sums. Each floor sits at least 3 dB below the least accurate of the implementations above on every one of
  those draws (46.49, 46.47 and 46.68 dB); the baseline reads at least 46.61, 46.62 and 47.41 dB on the scored draws.
