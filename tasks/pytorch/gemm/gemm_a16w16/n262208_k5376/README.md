# bfloat16 GEMM (NT), N=262208, K=5376: the Gemma 3 27B language-model head, forward

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `gemma_3_27b`: `google/gemma-3-27b-it` at revision
  `005ad3404e59d6023443cb575daa05336842228a`, whose `text_config` gives `hidden_size` 5376 and leaves `vocab_size`
  (262208), `tie_word_embeddings` (true) and `final_logit_softcapping` (none) at `Gemma3TextConfig`'s defaults.
- Block `lm_head (torch.nn.Linear)` of `Gemma3ForCausalLM` (`src/transformers/models/gemma3/modeling_gemma3.py` of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`): `nn.Linear(hidden_size, vocab_size,
  bias=False)`, built at line 583 of `Gemma3ForCausalLM.__init__` (lines 579-587) and applied at line 633 of
  `Gemma3ForCausalLM.forward` (lines 591-649) to every position (`logits_to_keep` 0, as in training). The head is
  tied to the token embeddings (`_tied_weights_keys`, line 573): `lm_head.weight` is `model.embed_tokens.weight`.
  The config sets no final logit softcapping, so the head's output is the logits.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `lm_head` holds 3.0% of Gemma 3 27B's
  training floor, two thirds of it in the backward; this forward is about 1.0%.

## Interface

```text
out = a @ b^T        a [m, 5376]: the final norm's hidden states, one row per token
                     b [262208, 5376]: lm_head.weight, one row per vocabulary entry
                     out [m, 262208]: the logits
```

All three are bfloat16, row-major; there is no bias and no mutable state. `m` (tokens) is the only varying axis.

## Reference

`reference.py` computes `a @ b^T` in float64 from the bfloat16 inputs (2048 rows of `a` at a time) and returns it
unrounded. Checked once against `Gemma3ForCausalLM.forward` of the pinned file, built from the Gemma 3 27B text config
with its decoder replaced by a stub that returns the task's hidden states (as batch x sequence) and its `lm_head`
given the task's weight, run in float64: its head output is bitwise equal to `reference.py` on both draws of all 51
cases.

## Baseline

`baseline/kernel.py` is the head of the pinned file as a function of the hidden states and the weight (source and
changes in `task.yaml`): `nn.Linear.forward` without a bias is `F.linear(input, weight)`, which `run()` writes as
`torch.mm(a, b.T, out=out)`, one hipBLASLt bfloat16 GEMM with float32 accumulation that rounds each logit once, into
the preallocated output. It is bitwise equal to the bfloat16 module (the reference check's forward in bfloat16) on
every scored draw, and four runs of every scored draw gave bitwise-equal outputs.

**The score is the speedup over this PyTorch call.** AITER's Triton `gemm_a16w16` kernel (ROCm/aiter at
`652f2d4b768239aefd515c929e84817681ff598d`, with its gfx950 default configuration) is not the baseline: from 128 to
8192 tokens it took 1.29 to 1.90 times this call's time (the evaluator's timing on MI355X, both in one run).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline (`torch.mm`) |
| ---: | ---: |
| 81 | 0.457 ms |
| 128 | 0.507 ms |
| 512 | 1.21 ms |
| 1024 | 2.25 ms |
| 2048 | 4.41 ms |
| 4093 | 8.51 ms |
| 8192 | 16.3 ms |

## Workloads

`m` is the token count of a Gemma 3 27B training micro-batch on one device, batch x sequence length flattened, since
the head treats every token alone: from one 81-token sample to 8704 tokens. The 51 cases:

- Seven performance cases, 81, 128, 512, 1024, 2048, 4093 (the inventory point, batch 1 x 4093) and 8192 tokens,
  which are also checked.
- 44 correctness-only cases. With the performance cases they give `m` every residue modulo 32 and every residue modulo 4
  in each power-of-two range from 128 up (the last one 8192 to 8704), and a last 128-row tile of more than 32 rows in
  each power-of-two range from 64 up; one, two and three tokens past a multiple of 64 below 600 tokens (513, 130 and
  579, past 512, 128 and 576) and past 4096 and 8192, and so past a multiple of every power of two up to 4096 and 8192;
  odd multiples of 64 to 2048 at small sizes (192, 768 and the powers of two from 128 to 2048) and again above 4352
  tokens (6144, 7168, 8256, 8320, 8448, 8704), and of 16 and 32; tails of more than half a 128- and a 256-row tile in
  each factor-of-4 span of the performance sizes; 8698, a short tail just below the axis maximum; and 8190 and 8191, the
  most tokens whose logits stay under 2^31 elements and one more, whose last row passes 2^31 elements (12 more cases lie
  further past it).
- The vocabulary, 262208 = 2048 x 128 + 64, leaves a partial tile of 64 logit columns for any tile width from 128
  to 2048 in every case; the width, 5376 = 21 x 256, leaves a reduction tail for tile depths of 512 and more.

The largest timed case is 8192 tokens and the largest checked one 8704 (batch 2 x 4352), which runs first.

## Inputs

`inputs.py` draws, in this order (the checkpoint's license is neither Apache-2.0 nor MIT, so no trained statistics
are used):

- `a`, the final RMS norm's output: normal, each of the 5376 channels scaled by `exp(0.5 z)` (z standard normal), 4
  random outlier channels set to 16 times the median scale; each token normalized to unit mean square, as the norm does,
  times the norm's `1 + weight` at its initialization (weight zero), 1. Its largest magnitude is 30.5 to 47.25 per
  scored draw.
- `b`, `lm_head.weight`: normal with standard deviation 0.02, the config's `initializer_range`, as Transformers
  initializes the embedding table. Every row is drawn, the padding row too.

On the scored draws (in float64 from the bfloat16 inputs) the logits have a root mean square of 1.465 to 1.467 and
a largest magnitude between 7.81 and 9.94 per draw.

## Comparison

`out` uses `sqnr` with `min_db: 81` instead of the operator default, `baseline_relative` with `k = 2`. The reason is
memory: that bound keeps about 17 float64 tensors the size of the output while it compares, 310 GB for those tensors
alone at 8704 tokens, more than the device holds; `sqnr` takes about 70 bytes per logit.

The evaluator's `sqnr` is 20 log10(||r|| / ||out - r||) over the elements where both `out` and `r` are finite, `r` the
reference rounded to bfloat16; a non-finite element where `r` is finite fails too. The baseline, which rounds each logit
once after float32 accumulation, measures 86.9 to 87.6 dB on the scored draws; it differs from `r` only where its sum
lands on the other side of a rounding boundary. Implementations that accumulate in float32 in other orders and round
each logit once (other GEMM kernels, a Triton GEMM, split-K with float32 partials, a float32 GEMM of the upcast
operands) measured 84.2 dB or more over the scored draws and 1536 fresh ones; 81 dB is at least 3.2 dB below every one
of them. One token's row of logits off by 20% lowers the SQNR of the largest case to at most 53.4 dB.
