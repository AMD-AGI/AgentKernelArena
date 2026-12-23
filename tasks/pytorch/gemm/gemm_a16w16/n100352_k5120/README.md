# bfloat16 NT GEMM: the Phi-4 language-model head (n 100352, k 5120)

## Census origin

- Subset `model`, phase `train`, direction `forward`. Model `phi_4`: `microsoft/phi-4` at revision
  `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, whose `config.json` gives `hidden_size` 5120, `vocab_size` 100352,
  `torch_dtype` bfloat16 and `tie_word_embeddings` false, so `lm_head.weight` is a parameter of its own.
- Block `lm_head (torch.nn.Linear)`: `nn.Linear(config.hidden_size, config.vocab_size, bias=False)` built in
  `Phi3ForCausalLM.__init__` (`src/transformers/models/phi3/modeling_phi3.py` line 426 of huggingface/transformers at
  `e41087b973a6542ad64f341b68ed8991b0318e22`) and applied at lines 474-475 of `Phi3ForCausalLM.forward` (lines
  434-487). In training `logits_to_keep` is 0, so every position's logits are computed from the final norm's output.
- In the Census v2 training inventory (MI355X, batch 1 x 4093 tokens) `lm_head` holds 2.6% of Phi-4's training floor,
  67% of it in the backward; this task is the forward.

## Interface

```text
out = a @ b^T        a [m, 5120] hidden states, b [100352, 5120] = lm_head.weight, out [m, 100352] logits
```

All three are bfloat16; there is no bias and no mutable state. `m`, the tokens of a training micro-batch (batch x
sequence length, flattened: the head treats every token alone), is the only varying axis. The operator is
`gemm_a16w16` with its NT layout: `b` is row-major `[n, k]`, as Transformers stores `lm_head.weight`.

## Reference

`reference.py` computes `a @ b^T` in float64 from the bfloat16 inputs and returns it unrounded. Checked once against
`Phi3ForCausalLM.forward` of the pinned file in float64 (built from the Phi-4 config with one decoder layer, the
decoder replaced by a stub that returns the task's hidden states, `lm_head` given the task's weight,
`logits_to_keep` 0): bitwise equal on both scored draws of 128, 4093 and 21400 tokens.

## Baseline

`baseline/kernel.py` is the head's own call: `nn.Linear.forward` without a bias is `F.linear(input, weight)`, the
product `input @ weight.T`, written as `torch.mm(a, b.T, out=out)` so that the logits go straight into the output. It
is eager PyTorch, which ROCm runs as one hipBLASLt bfloat16 GEMM with float32 accumulation, each logit rounded once.
It is bitwise equal to the bfloat16 module and bitwise reproducible (four runs of every scored draw). The production
implementation of this layer in training is that call: AITER's Triton bfloat16 GEMM computes the same logits but ran
slower than it at every timed size on MI355X, so **the score is the speedup over this PyTorch call**.

Measured baseline times (the evaluator's amortized cold-cache CUDA-graph timing, MI355X):

| `m` | baseline |
| ---: | ---: |
| 128 | 0.203 ms |
| 768 | 0.617 ms |
| 1536 | 1.12 ms |
| 3072 | 2.21 ms |
| 4093 | 3.13 ms |
| 6144 | 4.46 ms |
| 12288 | 8.96 ms |
| 24576 | 19.0 ms |

## Workloads

`m` runs from 128 tokens (batch 1 x sequence 128) to 24576 (for example 3 x 8192). The 65 cases:

- Eight performance cases, also checked: 128, 768, 1536, 3072, 4093 (the inventory point, batch 1 x 4093), 6144,
  12288 and 24576 tokens.
- 57 correctness-only cases. With the performance cases they hold every residue of `m` modulo 32 and every residue
  modulo 4 in each power-of-two bucket from 128 (the last one `[16384, 24576]`), and in each bucket a last 128-row
  tile of 65 to 96 rows and one of 97 to 127 rows; token counts 1, 2 and 3 past a multiple of 64 and 128 (129-131) and
  of every power of two from 64 to 4096, short (4097-4099) and large (20481-20483); an odd multiple of each power of
  two from 64 to 2048, short (192 to 6144) and large (21504 to 23872); 21399 and 21400 tokens, the most whose logits
  stay under 2^31 elements and one more, with every case from 21400 up past that point; and 8191, 16383 and 24575, one
  short of 8192, 16384 and the axis maximum, with partial last tiles of tile - 1 rows for every power-of-two tile up
  to 4096 (8191) and up to 8192 (the other two).
- The vocabulary, 100352 = 49 x 2048, leaves no partial column tile for power-of-two tile widths up to 2048 (tiles
  192 wide leave 128 last columns); `k` = 5120 has no tail for tile depths up to 1024.

The largest timed and the largest checked case is 24576 tokens; it runs first, and every case from 8192 tokens up
follows a small one.

## Inputs

All drawn by `inputs.py`; the figures are measured on the scored draws (both seeds of every case).

- `a` is the final RMS norm's output, synthetic: a residual stream drawn normal, each channel scaled by `exp(0.5 z)`
  (z standard normal) and 4 random outlier channels set to 16 times the median scale; each token is normalized to
  unit mean square, as the norm does, and multiplied by 1.96, the median of the trained final norm weight
  (`model.norm.weight`). Its root mean square is 1.96 and its largest magnitude 60.75 to 94 per draw.
- `b` follows per-tensor summary statistics of Phi-4's trained `lm_head.weight` (the checkpoint is MIT): 2560 rows
  (160 random blocks of 16 consecutive rows) and the last 512 rows of the bfloat16 tensor in
  `model-00006-of-00006.safetensors` at the pinned revision, and `model.norm.weight` from the same file, read by HTTP
  range requests; the task holds no weight values. Each row is a shared mean row (normal, each channel scaled by
  `exp(0.12 z)`, root mean square 0.0039) plus a row of its own, normal with each column scaled by `exp(0.033 z)` and
  each row by `0.0178 exp(0.109 z)`; 250 rows (one in 400), at random, are untrained, with an own part of root mean
  square 0.005, so they nearly equal the mean row. The checkpoint keeps its unused tokens at the end of the
  vocabulary; here they are scattered, so the last column tile holds ordinary logits.
- The logits have a root mean square of 2.57 to 2.62 per draw (2.52 to 2.69 over the last 128 columns) and a largest
  magnitude of 15 to 22.375.

## Comparison

`out` uses `sqnr` with `min_db: 80` instead of the default `baseline_relative`. The default bound holds about 17
float64 copies of the output while it compares, about 150 bytes per logit: at 100352 logits per token, neither a
3 x 8192 micro-batch nor the 2^31-element point of the logits would fit in device memory. `sqnr` takes about 70.

The evaluator's `sqnr` measures the output against the reference rounded to bfloat16, over the whole output. A
correct implementation accumulates in float32 or better, in any order or split, and rounds each logit once to
nearest: it differs from the rounded reference only where its sum lands on the other side of a rounding boundary.
The baseline reads 86.68 to 87.84 dB on the scored draws. Correct implementations that accumulate in other orders
(another GEMM kernel, a Triton GEMM, float32 split-K partials, float32 accumulation over short K chunks, a float32
GEMM of the upcast operands) read at least 84.0 dB over the scored draws and 2380 fresh ones, so the floor sits
4.0 dB below the least accurate of them. Rounding every logit a second time (bfloat16 split-K partials,
rounding toward zero, double rounding through float16) or a scale error of 2^-9 leaves at most 57 dB and fails. So does
one wrong token row at every size: a row of zeros, or one scaled by 0.8, leaves at most 58.1 dB.
