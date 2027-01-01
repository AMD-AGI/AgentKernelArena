# bf16 GEMM, N=128256, K=4096: the Llama 3.1 8B language-model head in training

## Census origin

- Subset `model`, phase `train`, direction `forward`. Models `llama_3_1_8b` (`meta-llama/Llama-3.1-8B-Instruct` at
  revision `0e9e39f249a16976918f6564b8830bc894c89659`) and `llama_3_2_11b_vision`
  (`meta-llama/Llama-3.2-11B-Vision-Instruct` at revision `9eb2daaa8597bf192a8b0e73f848f3a102794df5`, its
  `text_config`): `hidden_size` 4096, `vocab_size` 128256, `tie_word_embeddings` false, so `lm_head.weight` is a
  parameter of its own, not the token embedding table.
- Block `lm_head (torch.nn.Linear)`: built in `LlamaForCausalLM.__init__` as
  `nn.Linear(config.hidden_size, config.vocab_size, bias=False)` (`src/transformers/models/llama/modeling_llama.py`
  line 422 of huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`) and applied in its `forward` at
  lines 470-471 with `logits_to_keep` 0, as in training, so every position gets logits. `MllamaForCausalLM`
  (`models/mllama/modeling_mllama.py`) builds the same head at line 1171 and applies it at lines 1248-1249; the
  `.float()` it then applies to the logits is outside the block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `lm_head` holds 4.8% of the training floor of
  either model, 67% of it in the backward.

## Interface

```text
out = a @ b^T      a [m, 4096]       the final norm's hidden states of m tokens
                   b [128256, 4096]  lm_head.weight, one row per vocabulary entry
                   out [m, 128256]   the logits
```

All three are bfloat16; there is no bias and no mutable state. This is the operator `gemm_a16w16` (NT layout,
`a [m, k]`, `b [n, k]`, `out [m, n]`) at `n` 128256 and `k` 4096. The batch and sequence axes are flattened into `m`,
from 128 to 18432 tokens.

## Reference

`reference.py` forms `a @ b^T` in float64 from the bfloat16 inputs, rows of `a` in chunks, and returns it unrounded.
Checked once against `LlamaForCausalLM` and `MllamaForCausalLM` of the pinned files, each with its decoder replaced
by a stub that returns the task's hidden states and its `lm_head` given `b`, run in float64: the head's output was
bitwise equal to `reference.py` on both scored draws of 128, 4093 and 16744 tokens.

## Baseline

`baseline/kernel.py` is the module's call, `F.linear(a, b)` without a bias, written as `torch.mm(a, b.T, out=out)` so
that the product lands in the preallocated output: bitwise equal to `F.linear` on every scored draw, and bitwise
repeatable (four runs of every scored draw). On ROCm it is one hipBLASLt GEMM with float32 accumulation and one
rounding to bfloat16. **The score is the speedup over it.**

AITER's Triton `gemm_a16w16` kernel, the production kernel of this operator's other scenarios, is not the baseline:
at the timed sizes it took 1.13 to 1.87 times as long as this call (the evaluator's timing on MI355X, both scored
draws of each timed case).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline |
| ---: | ---: |
| 128 | 0.241 ms |
| 512 | 0.432 ms |
| 1024 | 0.761 ms |
| 2048 | 1.60 ms |
| 4093 | 3.19 ms |
| 8192 | 6.38 ms |
| 16384 | 12.3 ms |

## Workloads

`m` is a training micro-batch of either model on one device, batch x sequence length flattened (batch 1-64,
sequence 128-8192); the head treats every token alone. The 88 cases:

- Seven performance cases, 128, 512, 1024, 2048, 4093 (the inventory point, batch 1 x 4093), 8192 and 16384
  tokens, which are also checked.
- 81 correctness-only cases: every residue of `m` modulo 32; every residue modulo 4 in each power-of-two bucket from
  128 tokens up; in every such bucket, `m` 1, 2 or 3, 33 to 63 and 65 to 96 past a multiple of 128 and one short of
  the bucket's end (18431 in the last), so that each bucket has last tiles of 1, 2 or 3 rows for every power-of-two
  tile up to 128 (up to 256 from 256 tokens up), last 128-row tiles of 33 to 63 and of 65 to 96 rows and last tiles
  of tile - 1 rows for every power-of-two tile up to 256; from 256 tokens up, also 33 to 63 and 224 to 254 rows past
  a multiple of 256; in the four buckets below 2048 tokens, 17 to 32 rows past a multiple of 128 (and of 256 from
  256 tokens up); 1, 2 and 3 tokens past a multiple of 4096 (4097-4099 and 12289-12291); odd multiples of 32 to
  2048 below 8192 tokens and from 17408 tokens up; and 16743 and 16744 tokens, on either side of the token count at
  which `out` passes 2^31 elements. Every case from 16744 tokens up has logits past that point.

The largest checked case is 18432 tokens (for example 3 x 6144) and runs first; the largest timed case is 16384.

## Inputs

`inputs.py` draws both operands:

- `a` stands for the final RMS norm's output: a residual stream drawn normal, each of the 4096 channels scaled by
  `exp(0.5 z)` (z standard normal) and 4 random outlier channels at 16 times the median scale, each token normalized
  to unit mean square as the norm does. The norm weight keeps its initial value, one: the checkpoints' licenses (the
  Llama 3.1 and 3.2 community licenses) are not Apache-2.0 or MIT, so no trained statistics are used.
- The last 8 rows of `a` are then scaled by `sqrt(m / 40)`, so that their logits hold about a sixth of the output's
  energy at every size (16.6% to 17.6% on the scored draws): an error confined to a case's last rows, where every
  partial last tile and every remainder of a chunked loop lies, weighs on the whole output's SQNR at every size.
- `a` is rounded to bfloat16; the other rows' largest magnitude is 29.875 to 46.5 per scored draw.
- `b` is normal with standard deviation 0.02, the config's `initializer_range`, as Transformers initializes an
  `nn.Linear` weight, for the same reason.
- The logits of the other rows (in float64 from the bfloat16 inputs) have a root mean square of 1.279 to 1.281 and a
  largest magnitude of 6.71 to 9.14 per scored draw; the last rows' reach 146.0. Neither operand has a mean, so no
  offset is shared by a token's logits or by a vocabulary entry's.

## Comparison

`out` uses `sqnr` with `min_db = 81`, measured against the reference rounded to bfloat16. The default
`baseline_relative` comparison holds more than a dozen float64 copies of the output at once, more device memory than
an `[m, 128256]` output past 2^31 elements leaves; `sqnr` needs a few. The baseline rounds the float32 sum of each
output once, and so does any implementation that accumulates in float32: it differs from the bfloat16-rounded
reference only where its float32 sum lands on the other side of a rounding midpoint. Such implementations (other GEMM
kernels and tilings, split-K with float32 partial sums, float32 GEMMs, and on cases up to 255 tokens a sequential
float32 loop over `k`) read 84.71 to 90.65 dB on the scored draws and 432 fresh ones, the baseline 86.82 to 88.73
dB; the floor lies 3.71 dB below the lowest. One token row zeroed or scaled by 0.8 fails the floor at every case
size, and so does a whole-row rounding error confined to the last rows (a last row rounded toward zero reads 64.72 dB
at most).
