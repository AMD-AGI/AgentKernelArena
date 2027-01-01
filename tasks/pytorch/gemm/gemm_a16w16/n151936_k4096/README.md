# bfloat16 GEMM (NT), N=151936, K=4096: Qwen3-VL-8B's language-model head in training

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `qwen3_vl_8b`: `Qwen/Qwen3-VL-8B-Instruct` at revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, whose `config.json` (`text_config`) gives `hidden_size` 4096 and
  `vocab_size` 151936. `tie_word_embeddings` is false, so `lm_head.weight` is a parameter of its own, not the token
  embedding table.
- Block `lm_head` (`torch.nn.Linear`) of `Qwen3VLForConditionalGeneration` in
  `src/transformers/models/qwen3_vl/modeling_qwen3_vl.py` of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`: built at line 1253 of `__init__` (lines 1250-1255) as
  `nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)` and applied at lines
  1358-1359 of `forward` (lines 1286-1372), `slice_logits_to_keep(hidden_states, logits_to_keep)` then
  `self.lm_head(hidden_states)`. In training `logits_to_keep` is 0, so every position's logits are computed. The
  module applies no logit softcapping; the loss is computed outside the block.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) the head holds 4.92% of Qwen3-VL-8B's
  training floor, 67% of it in the backward.

## Interface

```text
out = a @ b^T        a [m, 4096]: the final norm's hidden states, one row per token
                     b [151936, 4096] = lm_head.weight, one row per vocabulary entry
                     out [m, 151936]: the logits of every token
```

All tensors are bfloat16; the head has no bias. There is no mutable state. `m`, the only varying axis, is the
micro-batch's tokens, batch x sequence length flattened, since the head treats every token alone.

## Reference

`reference.py` computes `a @ b^T` in float64 from the bfloat16 inputs, 2048 rows at a time, and returns it
unrounded. Checked against the pinned `Qwen3VLForConditionalGeneration.forward`, built from the Qwen3-VL-8B config
with its decoder (`model.model`) replaced by a stub that returns the task's hidden states as batch x sequence and
run in float64 with `logits_to_keep` 0: its logits equal `reference.py` exactly on both scored draws of 128
(1 x 128), 4093 (1 x 4093) and 16384 (2 x 8192) tokens.

## Baseline

`baseline/kernel.py` is the head of the pinned file as a function of the hidden states and the weight (source and
changes in `task.yaml`): `nn.Linear.forward` without a bias is `F.linear(input, weight)`, the product
`input @ weight.T`, which `run()` writes straight into the output with `torch.mm(a, b.T, out=out)`. It is one
hipBLASLt bfloat16 GEMM with float32 accumulation that rounds each logit once to bfloat16, bitwise equal to the
bfloat16 module (the same check in bfloat16) on those draws. Its SQNR against the reference rounded to bfloat16 is
87.19 to 88.13 dB over the scored draws.

**The score is the speedup over this PyTorch baseline.** AITER's Triton `gemm_a16w16` kernel (ROCm/aiter at
`652f2d4b768239aefd515c929e84817681ff598d`, with its default gfx950 configuration, as the operator's Triton
scenarios vendor it) is not the baseline: at 128 to 16384 tokens it took 1.13 to 1.88 times this baseline's time
(the evaluator's timing on MI355X).

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | 128 | 512 | 2048 | 4093 | 8192 | 14336 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.228 ms | 0.508 ms | 1.98 ms | 3.84 ms | 7.67 ms | 13.3 ms |

## Workloads

`m` is a training micro-batch of Qwen3-VL-8B on one device (batch 1-64, sequence 128-8192), from 128 tokens, the
shortest training sequence, to 16384 (2 x 8192). Of the 55 cases, six are performance cases, 128, 512, 2048, 4093
(the inventory point, batch 1 x 4093), 8192 and 14336 tokens, which are also checked; the other 49 are
correctness-only. The largest timed case is 14336 tokens; the largest checked case, the axis maximum 16384, runs
first. 26 cases have 8192 tokens or more. Together the cases hold:

- every residue of `m` modulo 32, and every residue modulo 4 in each power-of-two bucket from 128 (the last is
  [8192, 16384]);
- in each bucket, a count more than 32 past a multiple of 128 (192, 321, 578, 1091, 4093, 8191, 14134);
- counts 1, 2 and 3 past a multiple of 64 below 1100 tokens (321, 578, 1091) and past a multiple of 4096 below 8192
  (4097-4099) and above (12289, 12290, 8195), and one short of a multiple of 256 (255, 8191, 16383);
- odd multiples of each power of two from 64 to 2048 below 8192 (192, 128, 256, 512, 1024, 2048) and above (16320,
  16256, 16128, 15872, 15360, 14336);
- both sides of the point where `out` passes 2^31 elements (14134 and 14135 tokens); 15 cases lie past it.

The vocabulary, 151936 = 593.5 x 256, is a multiple of 128 but not of 256, so 256-wide column tiles end in a
partial tile; `k` = 4096 is a multiple of every usual tile.

## Inputs

`inputs.py` draws, in this order:

- `a`, the final RMS norm's output: normal, each of the 4096 channels scaled by `exp(0.5 z)` (z standard normal),
  except 4 random outlier channels set to 16 times the median scale; scales normalized to a unit mean square;
  rounded to bfloat16.
- `b` from summary statistics of the trained `lm_head.weight` (the checkpoint is Apache-2.0), read from 2560 rows
  (160 random blocks of 16 consecutive rows) of the bfloat16 tensor in `model-00004-of-00004.safetensors` at the
  pinned revision by HTTP range requests; the task holds no weight values. Each row is a shared mean row plus a row
  of its own. The mean row is normal times `exp(0.5 z)` per channel, scaled to root mean square 0.0060. The own part
  is normal, each column scaled by `exp(0.05 z)` and each row by `0.0249 exp(0.136 z)`, except one row in 30, at
  random, whose own part has root mean square 0.0045, as the checkpoint's rarely trained tokens nearly equal the
  mean row. Rounded to bfloat16.
- On the scored draws the logits (the reference rounded to bfloat16) have a root mean square of 1.63 to 1.67 per
  draw and a largest magnitude of 11.0 to 16.0 per draw.

## Comparison

`out` uses `sqnr` with `min_db: 80` instead of the operator default, `baseline_relative` with `k = 2`.

The reason is memory. `baseline_relative` holds about 20 float64 copies of the output while it compares (about 160
bytes of device memory per logit, measured at 4093 and 8192 tokens), so at the cases past 2^31 output elements,
14135 tokens and more, it needs over 340 GB, more than the device holds. The `sqnr` comparison needs far less.

The evaluator's `sqnr` measures the output against the reference rounded to bfloat16, so an implementation that
accumulates in float32 and rounds each logit once to nearest differs from it only where its accumulation order
moves a logit across a rounding boundary. The floor follows the rule of staying at least 3 dB below the least
accurate correct implementation measured: implementations that round each logit once after float32 accumulation in
other kernels and orders (other GEMM kernels, a float32 GEMM, split-K with float32 partials, K chunks summed in
reverse order, and, up to 266 tokens, one K step at a time in either order) read 84.83 dB or more over the scored
draws and 1444 fresh draws (128 to 16384 tokens), so 80 dB leaves at least 4.8 dB. The baseline reads 87.09 dB or
more on the same draws. A computation that moves each logit by about a bfloat16 unit (bfloat16 partial sums, a
second rounding through float16, round toward zero, a uniform scale of 1 + 2^-9) reads 57 dB or less, a 16 x 16
tile of zeroed logits at most 71.2 dB, and one token's row of logits zeroed or scaled by 0.8 at most 57.1 dB, on
every scored draw, at 16384 tokens too.
