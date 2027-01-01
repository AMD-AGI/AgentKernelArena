# Forward of the Gemma 4 31B language-model head (bf16 NT GEMM, vocabulary 262144, hidden 5376)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `gemma_4_31b`: `google/gemma-4-31B-it` at revision
  `842da3794eaa0b77d5f08bae87a17459d91ff475`, whose `config.json` (`text_config`) gives `hidden_size` 5376,
  `vocab_size` 262144 and `final_logit_softcapping` 30. `tie_word_embeddings` is true: the head's weight is the token
  embedding table (`model.embed_tokens.weight`).
- Block `lm_head (torch.nn.Linear)` of `Gemma4ForCausalLM` in `src/transformers/models/gemma4/modeling_gemma4.py` of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`: built at line 1866 of `__init__` (lines
  1862-1869) as `nn.Linear(config.hidden_size, config.vocab_size, bias=False)`, tied by `_tied_weights_keys` (line
  1855), and applied at line 1928 of `forward` (lines 1874-1946). In training `logits_to_keep` is 0, so every position's
  logits are computed. The softcapping at lines 1929-1932 follows the head and is not part of this task.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `lm_head` holds 2.4% of Gemma 4 31B's training
  floor, 67% of it in the backward.

## Interface

```text
out = a @ b^T        a [m, 5376] the final norm's hidden states, b [262144, 5376] lm_head.weight
                     out [m, 262144] the logits of every position
```

All tensors are bfloat16, row-major; there is no bias and no mutable state. This is the `gemm_a16w16` operator's NT
layout and naming (`a [m, k]`, `b [n, k]`, `out [m, n]`), with `b` stored `[vocab, hidden]` as Transformers stores
`lm_head.weight`. `m` (the micro-batch's tokens, batch x sequence flattened) is the only varying axis, 81 to 8704.

## Reference

`reference.py` computes `a @ b^T` in float64 from the bfloat16 inputs and returns it unrounded. Checked against the
pinned `Gemma4ForCausalLM.forward` (decoder replaced by a stub returning the task's hidden states as batch x
sequence, `logits_to_keep` 0, the head's output captured by a forward hook before the softcapping) run in float64:
bitwise equal on both scored draws of 81, 255, 4093, 8193 and 8704 tokens.

## Baseline

`baseline/kernel.py` is the head of the pinned file as a function of the hidden states and the weight: `nn.Linear`
without a bias is `F.linear(input, weight)`, the product `input @ weight.T`, which `run()` writes straight into the
output with `torch.mm(a, b.T, out=out)`. It is one hipBLASLt bfloat16 GEMM with float32 accumulation, each logit
rounded once to bfloat16. It is bitwise equal to the bfloat16 module (the same stubbed forward in bfloat16) on the
same draws, and bitwise repeatable (four runs of every case).

AITER's Triton A16W16 GEMM (`_gemm_a16_w16_kernel`, ROCm/aiter at `652f2d4b768239aefd515c929e84817681ff598d`, with
its gfx950 default configuration) computes this operator but is not the baseline: at the seven performance sizes it
took 1.18 to 2.02 times the module's time (the evaluator's timing on MI355X). **The score is the speedup over this
PyTorch port** of the module.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline |
| ---: | ---: |
| 81 | 0.451 ms |
| 128 | 0.485 ms |
| 768 | 1.65 ms |
| 1536 | 3.16 ms |
| 3072 | 6.29 ms |
| 4093 | 8.54 ms |
| 8192 | 16.9 ms |

## Workloads

`m` is a training micro-batch of Gemma 4 31B on one device, batch x sequence length flattened (the head treats every
token alone), from one 81-token sample to 8704 tokens (for example 17 x 512). There are 54 cases: seven performance
cases, 81, 128, 768, 1536, 3072, 4093 (the inventory point, batch 1 x 4093) and 8192 tokens, which are also checked,
and 47 correctness-only cases. Together they hold:

- every residue of `m` modulo 32, every residue modulo 4 in each power-of-two bucket from 128 tokens up, and an odd
  size in every bucket;
- sizes 1, 2 and 3 past a multiple of 128 (129-131), of 4096 (4097-4099) and of 8192 (8193-8195), so past a multiple
  of every power of two from 64 to 4096, at short and at the largest sizes;
- in every power-of-two bucket of `m`, a size whose last 128-row tile holds more than 32 rows (`m` modulo 128 above
  32: 81, 192, 300, 1000, 1240, 2683, 8191 and 8447 among others);
- odd multiples of 32 to 2048 both below and above 4352 tokens (128, 160, 192, 768, 1536, 2048, 3072, 6144, 7168,
  8448, 8576, 8640, 8672 and 8704) and of 16 (7184);
- one row short of a multiple of every tile from 16 to 256 (255 and 8447) and from 16 to 4096 (8191), tails of more
  than half a 128- and a 256-row tile in each factor-of-4 span of the performance sizes, and 8698, 58 past a multiple
  of 64, just below the axis maximum;
- the logits of 8192 tokens are exactly 2^31 elements; the ten cases from 8193 tokens up put rows past that point.

The largest checked case is 8704 tokens and runs first; the largest timed case is 8192.

## Inputs

`inputs.py` draws, in this order:

- `a`, standing for the final RMS norm's output: a synthetic residual stream, normal, each of the 5376 channels scaled
  by `exp(0.5 z)` (z standard normal), except 4 random outlier channels set to 16 times the median scale; each token is
  normalized to unit mean square, as the norm does, and multiplied by 6.28, the median of the trained final norm
  weight (`model.language_model.norm.weight`); rounded to bfloat16. Its largest magnitude is 188 to 304 per draw.
- `b` follows per-tensor summary statistics of Gemma 4 31B's trained embedding table (the checkpoint is Apache-2.0;
  2560 rows in 160 random blocks of 16 and the first and last 512 rows of `model.language_model.embed_tokens.weight`
  in `model-00001-of-00002.safetensors` at the pinned revision, read by HTTP range requests; no weight values are in
  the task). Each trained row is a shared mean row (normal times `exp(0.77 z)` per channel, root mean square 0.0030)
  plus a row of its own, normal with each column scaled by `exp(0.064 z)` and each row by `0.0150 exp(0.067 z)`. One
  row in 23 (11397 rows), at random, is untrained: a vector shared by all of them (0.824 in one random channel other
  than `a`'s outlier channels, root mean square 0.0067 elsewhere, correlated with the mean row) plus an own part of
  root mean square 0.00027. The checkpoint holds its untrained rows at both ends of the vocabulary and among the
  others; here they are scattered.
- On the scored draws the logits (in float64 from the bfloat16 inputs) have a root mean square of 6.93 to 7.64 and a
  largest magnitude of 39.4 to 53.1 per draw.

## Comparison

`out` uses `sqnr` with `min_db: 80` instead of the operator default (`baseline_relative`, `k = 2`). The default
bound's comparison holds about 17 float64 copies of the output at once; with logits 262144 wide that is about 290 GB
at 8192 tokens, more than the device holds beside the evaluator's other copies. `sqnr` takes the whole output's
signal-to-noise ratio against the reference rounded to bfloat16, so an implementation that accumulates in float32
and rounds each logit once to nearest differs from it only where its accumulation order flips a rounding.

The baseline scores 86.77 to 87.48 dB over the scored draws (55.53 to 55.67 dB against the unrounded float64
reference). Correct implementations that round at other points ran on both scored draws of every case and on 712
fresh draws: a float32 GEMM of the bfloat16 operands, the transposed product, split-K with float32 partials, a Triton
GEMM, and float32 accumulation one K step at a time in both orders (cases up to 300 tokens). The least accurate of
them scored 83.989 dB; 80 dB lies 3.989 dB below it. One token row of `out` zeroed, or scaled by 0.8, is an error of
about 1/m (or 0.04/m) of the output's energy and fails the bound on every scored draw of every case (53.8 dB at
most).
