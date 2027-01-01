# Backward of the bfloat16 GEMM (NT), N=262208, K=5376: the Gemma 3 27B language-model head

## Census origin

- Subset `model`, phase `train`, direction `backward`. Model `gemma_3_27b`: `google/gemma-3-27b-it` at revision
  `005ad3404e59d6023443cb575daa05336842228a`, whose `text_config` gives `hidden_size` 5376 and leaves `vocab_size`
  (262208), `tie_word_embeddings` (true) and `final_logit_softcapping` (none) at `Gemma3TextConfig`'s defaults.
- Block `lm_head (torch.nn.Linear)` of `Gemma3ForCausalLM` (`src/transformers/models/gemma3/modeling_gemma3.py` of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`): `nn.Linear(hidden_size, vocab_size,
  bias=False)`, built at line 583 of `Gemma3ForCausalLM.__init__` (lines 579-587) and applied at line 633 of
  `Gemma3ForCausalLM.forward` (lines 591-649) to every position (`logits_to_keep` 0, as in training). The head is
  tied to the token embeddings (`_tied_weights_keys`, line 573): `grad_b` is the head's share of the embedding
  table's gradient, to which autograd adds the embedding lookup's outside this block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `lm_head` holds 3.0% of Gemma 3 27B's
  training floor, two thirds of it (about 2.0%) in this backward.

## Interface

```text
forward:   out = a @ b^T          a [m, 5376], b [262208, 5376] (lm_head.weight), out [m, 262208]
backward:  grad_a = grad_out @ b        [m, 5376]
           grad_b = grad_out^T @ a      [262208, 5376]
```

Inputs `a`, `b` and `grad_out` (the loss's gradient of the logits, `[m, 262208]`), outputs `grad_a` and `grad_b`;
all bfloat16, row-major, with the forward operator's names and layouts. There is no mutable state; `m` (tokens) is
the only varying axis.

## Reference

`reference.py` computes both products in float64 from the bfloat16 inputs, 2048 tokens of `grad_out` at a time, and
returns them unrounded. Checked once against `torch.autograd.grad` through `Gemma3ForCausalLM.forward` of the pinned
file (decoder replaced by a stub returning the task's hidden states, as batch x sequence; `lm_head` given the task's
weight; the task's `grad_out` as the logits' gradient) in float64: both gradients agree with `reference.py` within 1e-15
of each output's largest magnitude on both draws of the 32 cases up to 8192 tokens.

## Baseline

`baseline/kernel.py` is the backward of the pinned head as a function of `a`, `b` and `grad_out` (source and changes in
`task.yaml`): autograd's backward of `F.linear(input, weight)` without a bias is `grad_input = grad_output @ weight` and
`grad_weight = grad_output^T @ input`, which `run()` writes as two `torch.mm` calls into the preallocated outputs,
hipBLASLt bfloat16 GEMMs with float32 accumulation that round each element once. It is bitwise equal to
`torch.autograd.grad` through the bfloat16 module (the reference check in bfloat16) on every scored draw, and four runs
of every scored draw gave bitwise-equal outputs. No production kernel computes this backward, so **the score is the
speedup over these two PyTorch calls**. Neither product needs the forward's logits, and the baseline recomputes nothing.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline (two `torch.mm`) |
| ---: | ---: |
| 128 | 1.33 ms |
| 512 | 2.64 ms |
| 1024 | 4.71 ms |
| 2048 | 8.73 ms |
| 4093 | 17.1 ms |
| 8192 | 33.2 ms |
| 12800 | 57.4 ms |

## Workloads

`m` is the token count of a Gemma 3 27B training micro-batch on one device, batch x sequence length flattened
(sequence 128-8192), since the head treats every token alone: 128 to 24576 tokens. The 52 cases:

- Seven performance cases, 128, 512, 1024, 2048, 4093 (the inventory point, batch 1 x 4093), 8192 and 12800 tokens,
  which are also checked.
- 45 correctness-only cases. With the performance cases they give `m` every residue modulo 32 and every residue modulo 4
  in each power-of-two range from 128 up (the last one 16384 to 24576), and a last 128-row tile of more than 32 rows in
  each of these ranges; one, two and three tokens past a multiple of 64 below 600 tokens (513, 130 and 579, past 512,
  128 and 576) and past 4096 and 20480, and so past a multiple of every power of two up to 4096; odd multiples of 64 to
  2048 at small sizes (192, 768 and the powers of two from 128 to 2048) and again from 12288 up (12352, 12416, 12544,
  12800, 13312, 14336), and of 16, 32 and 8192; tails of more than half a 128- and a 256-row tile in each factor-of-4
  range of the performance sizes; 24556, a short tail just below the axis maximum; and 8190 and 8191, the most tokens
  whose `grad_out` stays under 2^31 elements and one more (21 more cases lie further past it).
- The vocabulary, 262208 = 2048 x 128 + 64, leaves a partial tile of 64 rows of `b` and `grad_b` (and of
  `grad_out`'s columns) for any tile width from 128 to 2048 in every case.

The largest timed case is 12800 tokens and the largest checked one 24576 (batch 3 x 8192), which runs first.

## Inputs

`inputs.py` draws, in this order (the checkpoint's license is neither Apache-2.0 nor MIT, so no trained statistics
are used):

- `a`, the final RMS norm's output: normal, each of the 5376 channels scaled by `exp(0.25 z)` (z standard normal),
  each token normalized to unit mean square, as the norm does, times the norm's `1 + weight` at its initialization
  (weight zero), 1; no outlier channels, so that no few channels carry each frequent label's row of `grad_b`. Its
  largest magnitude is 6.875 to 13.4375 per scored draw.
- `b`, `lm_head.weight`: normal with standard deviation 0.02, the config's `initializer_range`. Every row is drawn.
- `grad_out`, the gradient of Transformers' causal-LM loss (`ForCausalLMLoss`: bfloat16 logits upcast to float32, then
  cross-entropy) with respect to these inputs' logits `a @ b^T`: `(softmax - onehot(label)) x scale`, in float32 from
  the bfloat16 logits, rounded to bfloat16. Each label (the next token) follows a Zipf law, probability proportional to
  1 / rank, over a random ranking of the vocabulary; the last token's label lies in the vocabulary's last 64 rows (past
  2048 x 128), and the token before it takes the last of those rows (262207), the one before that the first (262144).
  The label's probability is `p = sigmoid(z)`, z normal with mean -1 and standard deviation 2, at most 1/2 at the first
  and last three tokens; `max(1, m // 8)` of the other tokens are confident predictions, whose `1 - p` is 2^20 times
  smaller; the other probabilities keep the logits' softmax, scaled to sum to `1 - p`.
- The loss scale is 2^-12 (a token mean over 4096 tokens) or, on a fair coin drawn after the gradient, 1 (a token
  sum): 51 of the 104 scored draws take the larger, the largest case one draw of each.
- Last, `max(1, m // 1024)` tokens, at random but never among the first and last three, end a packed document and
  have no label (`ignore_index`): their rows of `grad_out` are zero.

## Comparison

`grad_a` uses the operator default. `grad_b` uses `sqnr` with `min_db: 77` instead, for memory: `baseline_relative`
keeps about 17 float64 tensors the size of the output while it compares, about 190 GB for the 1.41e9 elements of
`grad_b`, where `sqnr` takes about 100 GB.

The evaluator's `sqnr` is 20 log10(||r|| / ||grad_b - r||) over the elements where both are finite, `r` the
reference rounded to bfloat16; a non-finite element where `r` is finite fails too. The baseline, which rounds each
element once after float32 accumulation over the tokens, measures 81.9 to 115.7 dB on the scored draws: it differs
from `r` only where its sum lands on the other side of a rounding boundary, which longer sums do more often.
Implementations that accumulate in float32 in other orders and round each element once (other GEMM kernels, a
Triton GEMM, split-K with float32 partials, sums of float32 products over chunks of 1024 to 4096 tokens) measured
80.2 dB or more over the scored draws and 814 fresh ones; 77 dB is at least 3.2 dB below every one of them.
Leaving out the contribution of the first or the last token (whose labels are at most 1/2 likely), or zeroing the row
of the vocabulary's last entry or of entry 262144, lowers the SQNR to at most 46.5 dB.
