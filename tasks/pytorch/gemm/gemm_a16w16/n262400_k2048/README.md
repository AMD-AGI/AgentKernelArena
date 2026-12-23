# Language-model head of Gemma 3n E4B in training (bf16 GEMM, N = 262400, K = 2048)

`out = a @ b.T`: the logits of every token of a training micro-batch, from the final norm's hidden states
`a [m, 2048]` and the head's weight `b [262400, 2048]`, all bfloat16, accumulated in float32 or better and rounded
once. How a kernel computes it is free (tiling, split over K, accumulation order) as long as the result is the same
function to the precision under Comparison.

## Census origin

- Subset `model`; model `gemma_3n_e4b` (`google/gemma-3n-E4B-it` at revision
  `c1221e9c62e34a43ab7ffacd1be0ea71f126ef10`, `config.json` `text_config`: `hidden_size` 2048, `vocab_size` 262400,
  bfloat16). Phase `train`, direction forward.
- Block: `lm_head (torch.nn.Linear)` of `Gemma3nForCausalLM`, `nn.Linear(hidden_size, vocab_size, bias=False)`
  (`src/transformers/models/gemma3n/modeling_gemma3n.py` line 1799, huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`), applied in `forward` (lines 1807-1865) at line 1849 to every position
  (`logits_to_keep` 0 in training). The head is tied to the token embeddings: `_tied_weights_keys` (line 1789) maps
  `lm_head.weight` to `model.embed_tokens.weight`, and `tie_word_embeddings` is the config class's default, true.
  The final logit softcapping (`final_logit_softcapping` 30, lines 1850-1853) follows the head and is not part of it.
- Census v2 training inventory (MI355X, batch 1 x 4093 tokens): `lm_head` holds 3.6% of Gemma 3n E4B's training
  floor, two thirds of it in the backward and one third in this forward.
- Operator `gemm_a16w16`, the dense bfloat16 NT GEMM; this scenario has the head's constants, `n` 262400 and
  `k` 2048.

## Interface

- Inputs: `a [m, 2048]` bfloat16 (the hidden states), `b [262400, 2048]` bfloat16 (the weight, row-major as
  Transformers stores `lm_head.weight`). Output: `out [m, 262400]` bfloat16. No bias and no state.
- `m`, the micro-batch's token count, is the only varying axis (81 to 9216); `n` and `k` are constants.

## Reference

`reference.py` multiplies in float64 from the bfloat16 inputs (1024 rows of `a` at a time) and returns the logits
unrounded. Check: `Gemma3nForCausalLM.forward` of the pinned file, its decoder replaced by a stub returning the
task's hidden states and its `lm_head` given `b`, run in float64 with `logits_to_keep` 0, gave head outputs
(captured before the softcapping) bitwise equal to `reference.py` on both draws of 81, 4093, 8185 and 9216 tokens.

## Baseline

`baseline/kernel.py` is the head as the model runs it: `nn.Linear.forward` without a bias is `F.linear(a, b)`, the
product `a @ b.T`, written as `torch.mm(a, b.T, out=out)` so the logits go straight into the output. ROCm PyTorch
runs it as one hipBLASLt bfloat16 GEMM with float32 accumulation, each logit rounded once; it is bitwise equal to
`F.linear` on every scored draw and bitwise reproducible. The production implementation of this layer in training
is this PyTorch call, so it is the baseline and **the score is the speedup over it**; AITER's Triton GEMM of this
operator computes these shapes but takes longer than hipBLASLt at every timed size.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline |
| ---: | ---: |
| 81 | 0.223 ms |
| 128 | 0.233 ms |
| 512 | 0.485 ms |
| 1024 | 0.927 ms |
| 2048 | 1.85 ms |
| 4093 | 3.59 ms |
| 8192 | 7.33 ms |

A case's work is `2 x m x 262400 x 2048` FLOPs (4.40e12 at 4093 tokens) and its traffic the 1.07 GB weight, the
hidden states and the `m x 262400 x 2` bytes of logits.

## Workloads

`m` is a training micro-batch of Gemma 3n E4B on one device, batch x sequence length flattened (the head treats
every token alone), from one 81-token sample to 9216 tokens (for example 18 x 512). The 64 cases:

- Seven performance cases, also checked: 81, 128, 512, 1024, 2048, 4093 (the inventory point, batch 1 x 4093) and
  8192 tokens.
- 57 correctness-only cases from 96 to 9216 tokens: every residue of `m` modulo 32 below 5100 tokens; every
  residue modulo 4 in [81, 128) and in each power-of-two bucket from 128 up (the last, 8192 to 9216,
  included); counts 1 to 3 past multiples of 64 to 8192 (129-131, 1025, 4097-4099, 8193-8195); odd multiples of
  every power of two from 16 to 8192 (96, 144, 192, 256, 4096, 6144, 8704, 8960, 9088, 9152, 9184, 9216 and the
  performance sizes), those of 64 to 2048 both below and above half the axis maximum; partial last tiles of 127
  and 255 rows (127, 255 and 8959 tokens); and 8184 and 8185 tokens, where the `[m, 262400]` output passes 2^31
  elements in the last row; the 15 cases from 8185 tokens up put rows past that point.
- The largest checked case is 9216 tokens and runs first; the largest timed case is 8192.

The vocabulary, 262400 = 1025 x 256, leaves a partial tile of 256 columns for tiles 512 wide or wider in every
case; the width 2048 is a multiple of every usual tile depth.

## Inputs

Both tensors come from `inputs.py`. The checkpoint's license (Gemma terms) is neither Apache-2.0 nor MIT, so no
trained statistics are used.

- `a` is the final RMS norm's output: a residual stream drawn normal, each channel scaled by `exp(0.5 z)` (`z`
  standard normal) and 4 random outlier channels at 16 times the median scale; each token is normalized to unit
  mean square, as the norm does, times the norm weight at its initialization (1). On the scored draws its largest
  magnitude is 25.125 to 35.75 per draw.
- `b` is normal with standard deviation 0.02, the config's `initializer_range`, as Transformers initializes the
  embedding table. Every row is drawn, the padding row too, which the initialization zeroes.
- The logits (`a @ b.T` in bfloat16) have a root mean square of 0.9046 to 0.9058 and a largest magnitude of 4.71875
  to 6.375 per draw.

## Comparison

`out` uses `sqnr` with `min_db: 83.5` instead of the operator default, `baseline_relative` with `k = 2`. The default
compares through about 17 float64 copies of the output, more than twice the device memory `sqnr` takes, and at 262400
logits per token the largest cases, 8192 tokens and up, would not fit the device under it. The evaluator's `sqnr`
compares the output with the reference rounded to bfloat16, over the whole output, and fails any non-finite element: an
implementation that accumulates in float32 and rounds each logit once differs from it only where its order of
accumulation flips a rounding. The rule is a floor at least 3 dB below the least accurate correct implementation on
every draw run. Implementations that accumulate in float32 in other orders (down to one step of `k` at a time), split
`k` into float32 partials, or run another GEMM kernel (hipBLASLt with the operands swapped, a Triton GEMM) scored
86.60 dB or more on the 128 scored draws and on 1140 named fresh draws of 96 to 12800 tokens, the baseline
88.45 dB or more; the floor sits 3.1 dB below. Every token row holds about `1/m` of the output's energy, so one
wrong row (zeroed, or scaled by 0.8) scores at most 53.7 dB, at 9216 tokens, and fails at every size.
