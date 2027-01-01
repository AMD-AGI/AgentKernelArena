# bfloat16 GEMM (NT), N=151936, K=2048: the Qwen3-30B-A3B language-model head in training

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `qwen3_30b_a3b` (`Qwen/Qwen3-30B-A3B` at revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`) and `qwen3_next_80b_a3b` (`Qwen/Qwen3-Next-80B-A3B-Instruct` at
  revision `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`); both `config.json` give `hidden_size` 2048, `vocab_size`
  151936, `tie_word_embeddings` false (the head is a weight of its own, not the token embeddings) and no final logit
  softcapping.
- Block `lm_head (torch.nn.Linear)`: `nn.Linear(hidden_size, vocab_size, bias=False)`, built at line 587 of
  `src/transformers/models/qwen3_moe/modeling_qwen3_moe.py` (huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) and applied at lines 646-647 of `Qwen3MoeForCausalLM.forward`;
  `Qwen3NextForCausalLM` builds it the same way (`modeling_qwen3_next.py` line 1136, applied at lines 1195-1196). In
  training `logits_to_keep` is 0, so every position's logits are computed.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `lm_head` holds 2.97% of Qwen3-30B-A3B's
  training floor and 0.96% of Qwen3-Next-80B-A3B's, one third of it in this forward.

## Interface

```text
out = a @ b.T        a [m, 2048] (bfloat16), b [151936, 2048] (bfloat16, row-major), out [m, 151936] (bfloat16)
```

The interface of the `gemm_a16w16` operator: `a` is the final norm's hidden states of `m` tokens (batch and
sequence flattened), `b` is `lm_head.weight` as Transformers stores it, and `out` the logits, accumulated in float32
or better and rounded to bfloat16 once. There is no bias and no mutable state; `m` is the only varying axis.

## Reference

`reference.py` computes `a @ b.T` in float64 from the bfloat16 inputs and returns it unrounded. Checked once
against `Qwen3MoeForCausalLM.forward` and `Qwen3NextForCausalLM.forward` of the pinned files in float64 (each built
from its model's config, the decoder replaced by a stub returning this task's hidden states, `lm_head` given this
task's weight, `logits_to_keep` 0): bitwise equal on generated inputs of 128 and 131 tokens.

## Baseline

`baseline/kernel.py` is the module's own call: `nn.Linear` without a bias is `F.linear(input, weight)`, the product
`input @ weight.T`, written as `torch.mm(a, b.T, out=out)` so the product goes straight into the output. ROCm PyTorch
runs it as one hipBLASLt bfloat16 GEMM with float32 accumulation, each logit rounded once. AITER's Triton A16W16 GEMM
(`_gemm_a16_w16_kernel` of ROCm/aiter with its gfx950 default configuration) computes the same function but measured
1.17x to 1.84x slower than this call at each of nine sizes from 128 to 16384 tokens, so the module's call is the
baseline and **the score is the speedup over it**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline |
| ---: | ---: |
| 128 | 0.140 ms |
| 512 | 0.288 ms |
| 1024 | 0.540 ms |
| 2048 | 1.08 ms |
| 4093 | 2.09 ms |
| 8192 | 4.26 ms |
| 14336 | 7.43 ms |

## Workloads

`m` is a training micro-batch on one device, batch x sequence length flattened (batch 1-64, sequence 128-8192):
the head treats every token alone. The axis runs from 128 to 16384 tokens (2 x 8192). The 59 cases:

- Seven performance cases, 128, 512, 1024, 2048, 4093 (the inventory point, batch 1 x 4093), 8192 and 14336
  (7 x 2048), which are also checked.
- 52 correctness-only cases: every residue of `m` modulo 32; every residue modulo 4 in each power-of-two bucket
  from 128 to the axis maximum; counts 1, 2 and 3 past multiples of 64 to 4096, short (129-131, 513-515,
  2049-2051, 4097-4099) and large (12289-12291); odd multiples of every power of two from 16 to 16384, those of 64
  to 2048 both below 8192 tokens and from 8192 up; an odd size in every bucket; 16383, one short of the
  maximum, a partial last tile of every power-of-two height from 16 to 256; and 14134 and 14135, the largest
  token count whose `[m, 151936]` output stays under 2^31 elements and one more.
- The vocabulary, 151936 = 593.5 x 256, leaves a partial tile of output columns for tiles of 256 and wider in
  every case; `k` = 2048 has no reduction tail.

The largest timed case is 14336 tokens and the largest checked case 16384, which runs first.

## Inputs

All drawn by `inputs.py`.

- `a` is the final RMS norm's output, synthetic: a residual stream drawn normal, each channel scaled by
  `exp(0.5 z)` (z standard normal) and 4 random outlier channels at 16 times the median scale, each token
  normalized to unit mean square, as the norm does, and multiplied by 2.84, the median of Qwen3-30B-A3B's trained
  final norm weight (`model.norm.weight`). On the scored draws each token's root mean square, after the bfloat16
  rounding, lies between 2.835 and 2.845, and the largest |a| of a draw between 75 and 102.5.
- `b` follows summary statistics of Qwen3-30B-A3B's trained `lm_head.weight` (the checkpoint is Apache-2.0):
  2560 rows (160 random blocks of 16 consecutive rows) and the last 336 rows of the bfloat16 tensor in
  `model-00016-of-00016.safetensors` at the pinned revision, read by HTTP range requests; the task holds no weight
  values. Each row is a shared mean row (normal times `exp(0.4 z)` per channel, root mean square 0.0069) plus an
  own part, normal, each column scaled by `exp(0.06 z)` and each row by `0.0259 exp(0.124 z)`; one row in 51, at
  random, is untrained, with an own part of root mean square 0.0065, so it nearly equals the mean row. The
  checkpoint's untrained rows past the tokenizer's entries sit at the end of the vocabulary; the generator scatters
  them, so the partial last column tile carries ordinary logits. Qwen3-Next-80B-A3B's head takes the same draws.
- The logits, in float64 from the bfloat16 inputs, have a root mean square of 3.39 to 3.57 per draw (3.33 to 3.65
  over the last 128 columns, the partial 256-wide tile) and a largest magnitude of 21.5 to 30.9.

## Comparison

`out` uses `sqnr` with `min_db: 83` instead of the operator default, `baseline_relative` with `k` 2. The default
bound holds about 17 float64 copies of the output while it compares: at 16384 tokens those alone take 339 GB,
more than the device holds. `sqnr` needs less than half of that.

The evaluator's `sqnr` measures the output against the reference rounded to bfloat16; the baseline reads 88.69 to
89.95 dB on the scored draws. A correct implementation accumulates in float32 or better and rounds each logit once
to nearest, so it differs from the rounded reference only where its accumulation order flips a rounding. The floor
sits at least 3 dB below every correct implementation measured: float32 accumulation in several orders and splits
of `k` into float32 partials, hipBLASLt and Triton GEMMs, each rounding once, read at least 86.4 dB on both draws
of every case and on 380 named fresh draws. One token row left zero or scaled by 0.8 reads 56.6 dB or less on
every scored draw, the largest cases included, and fails.
