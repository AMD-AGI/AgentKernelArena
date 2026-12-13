# Forward of the Phi-4 SwiGLU MLP (bf16, hidden 5120, intermediate 17920)

The feed-forward block of Phi-4, `Phi3MLP` in Hugging Face Transformers, in the forward of a training step:

```text
[gate | up] = x @ w_up^T             x [n_tokens, 5120], w_up [35840, 5120] (gate rows first)
h           = up * silu(gate)        [n_tokens, 17920]
out         = h @ w_down             w_down [17920, 5120] = down_proj.weight^T
```

`x`, `w_up`, `w_down` and `out` are bfloat16. How a kernel computes it is free: one fused kernel or several, any
tiling, split or accumulation order, as long as the result is the same function to the precision below.

## Census origin

- Model: `phi_4` (`microsoft/phi-4` at revision `2db69c1c3e91a05d2c64a3185acfbaf36f744e25`, `config.json`):
  `hidden_size` 5120, `intermediate_size` 17920, `hidden_act` "silu", 40 decoder layers.
- Block: `model.layers.*.mlp`, class `Phi3MLP`, `src/transformers/models/phi3/modeling_phi3.py` lines 49-64 of
  huggingface/transformers at `e41087b973a6542ad64f341b68ed8991b0318e22`. In training the decoder layer applies
  it to the post-attention RMS norm's output; its dropout (`resid_pdrop` 0) is outside the block.
- The Census v2 training inventory (MI355X, batch 1, 4093 tokens) gives this block 62.8% of Phi-4's training
  floor, 67% of it in the backward. This task is the forward; the backward is
  `tasks/pytorch/gemm/ff_a16w16_fused_gated_backward/bf16_silu_h5120_i17920`.
- The block has no discrete selection, so it is not split.
- Operator: `ff_a16w16_fused_gated`, whose existing scenario (`tasks/triton/gemm/ff_a16w16_fused_gated/`) computes the
  same function. This scenario keeps its interface (`x`, the stacked gate/up weight `w_up` with the gate rows first,
  `w_down` stored `[intermediate, hidden]`, the transpose of `down_proj.weight`; output `out`) with Phi-4's constants.
  The gate rows `w_up[:17920]` and up rows `w_up[17920:]` are those `up_states.chunk(2, dim=-1)` splits. The compare
  bound is calibrated for this baseline (see Comparison override).

## Reference

`reference.py` is `Phi3MLP.forward` in float64: the gate/up product, SiLU, the product with `up` and the down
product, 8192 tokens at a time (the MLP acts on each token alone). Nothing is rounded. The largest case takes 1.5 s
per draw on one MI355X.

Reference check (the check script is not part of the task): on the GPU, on this task's own generated inputs (both
draws of 128, 129, 1000, 4093, 12279, 61395, 122790 and 196608 tokens), Transformers' own `Phi3MLP` built from the
Phi-4 config, given the task's weights and run in float64, matched `reference.py` to at most 2.3e-15 of the largest
output.

## Baseline

`baseline/kernel.py` is `Phi3MLP.forward` of the pinned file as a function of the input and the two weights
(`nn.Linear` calls as `F.linear`, `ACT2FN["silu"]` as `F.silu`), with `down_proj.weight` passed as the transposed
view of `w_down`, and `run()` copies the result into the output. It is eager PyTorch in bfloat16: two GEMMs with
float32 accumulation and bfloat16 outputs, SiLU and the product rounded to bfloat16. It is bitwise equal to
Transformers' bfloat16 module given the same transposed view as `down_proj.weight` (every case and draw of the
reference check). With a contiguous `down_proj.weight` other GEMM kernels run at some sizes and the roundings
differ; that module passes this task's bound (table below).

**The score is the speedup over this PyTorch port.** No production kernel is vendored; the `baseline_relative`
bound is relative to this port's error (SQNR 48.3 to 48.5 dB against the float64 reference).

Measured baseline (the evaluator's `baseline performance` action in a rendered workspace, amortized cold-cache CUDA
graphs, MI355X): 0.149 ms at 128 tokens, 1.86 ms at 4093, 29.4 ms at 65536 and 89.4 ms at 196608. The roofline floor
(`src/roofline`, operator model `ff_a16w16_fused_gated`: the gate/up and down products, 6 x n_tokens x 5120 x 17920
FLOPs at the bf16 matrix peak, or the weights' bytes at 128 tokens) is 0.07 ms at 128 tokens, 0.90 ms at 4093 and
43.0 ms at 196608 tokens, 37% (512 tokens) to 50% of the baseline time over the ten performance cases.

## Workloads

`n_tokens` is a training micro-batch, batch x sequence length, flattened because nothing depends on sequence
boundaries. Ten performance cases run from 128 to 196608 tokens (1536x): 128, 512, 2048, the inventory point 4093,
8192, 16384, 32768, 65536, 131072 and 196608. Every one takes the baseline far above 10 us. Correctness-only cases:

- 129 and 1000 tokens, and 12279 (3 x 4093): neither powers of two nor multiples of 16; 12279 also leaves a partial
  8192-token chunk.
- 59918 and 61395 (15 x 4093): the largest token count whose `[n_tokens, 35840]` gate/up product stays under 2^31
  elements, and one above it with a tail.
- 119837 and 122790 (30 x 4093): the same for the `[n_tokens, 17920]` gated intermediate.

An implementation that indexes those buffers with 32-bit element offsets, or switches to another path past them,
is checked on both sides, not only on the powers of two.

- Axis minimum 128: the shortest training sample (batch 1 x sequence 128).
- Axis maximum 196608 (batch 24 x 8192, or 48 x 4096), the first case, so that the evaluator starts it with an empty
  allocator; each other case from 59918 tokens up follows a case of at most 4093 tokens, since the evaluator builds a
  case's data before it frees the previous one's. Batches up to 64 x 8192 = 524288 tokens are left out because the
  evaluator does not fit them. On the candidate path (the baseline standing in for a candidate, the bias test's
  fallback forced; inputs and float64 references of two draws, the baseline's outputs and the float64 comparison
  temporaries), run in workload order, the correctness check peaked at 167.5 GB allocated
  (`torch.cuda.max_memory_allocated`) at 196608 tokens and graph timing at 174.3 GB allocated, 265.9 GB reserved
  (43.3 GB of the 309 GB device left unreserved). Batch 32 x 8192 (262144 tokens), probed on the same path with the
  first case's seeds, peaked at 222.5 GB allocated in correctness, over the 200 GB budget of the 288 GB device.

## Inputs

All drawn by `inputs.py`.

- `x` is the post-attention RMS norm's output: normal, each channel scaled by `exp(0.5 z)`, z standard normal, and 4
  random outlier channels at 16 times the median scale, normalized to unit mean square. The outlier channels have a
  standard deviation of about 12 and values beyond 40.
- `w_up` is normal with standard deviation 1/sqrt(5120), each row scaled by `exp(0.2 z)`, so gate and up have a
  standard deviation of 1.04. A random 1/512 of the gate rows (35 of 17920) are 32 times larger: those units' gate
  pre-activations have a standard deviation of 31 to 36 and reach |gate| > 88.7, where `exp(|gate|)` overflows
  float32, in every case and draw measured (60 to 83 elements at 128 and 129 tokens, 26000 to 29000 at 61395;
  largest |gate| 132 to 245). SiLU is therefore checked deep in both saturated tails.
- `w_down` is normal with standard deviation 1/sqrt(17920), except the 35 large units' rows (columns of
  `down_proj.weight`), which are 4 times smaller, so those units carry 14 to 18% of the output's variance instead of
  most of it. The output has an RMS of about 0.72.

The per-row spread of `w_up` and the smaller `w_down` rows follow summary statistics of the trained checkpoint
(MIT): at the pinned revision, rows sampled from `gate_up_proj` and `down_proj` of layers 0, 10, 20, 30 and 39
(768 gate rows, 768 up rows and 256 `down_proj` rows each, read by HTTP range from the safetensors). The trained
gate rows' RMS spreads from 0.6 to 2.9 times its median (99th percentile 1.2 to 1.7 times), the up rows' less;
`down_proj`'s column RMS ranges from 0.16 to 5 times its median. The weights' overall scale (standard deviation
0.016 to 0.021 for `gate_up_proj`) is normalized here to unit-variance projections. The post-attention norm weights
of all 40 layers are nearly uniform (log-standard deviation 0.07 to 0.16) with a few channels 5 to 19 times below the
median, so the per-channel spread of `x` comes from the residual stream, which the checkpoint does not give; it stays
synthetic. No weight values are in the task.

## Comparison override

`out` uses `baseline_relative` with `k = 4` and `max_violation_fraction = 1e-4` (the operator default is `k = 2` with
no violations; the AITER-based scenario uses `k = 8`). The baseline's error comes from bfloat16 rounding of the
gate/up product, of SiLU, of the gated product and of the output. A correct implementation that rounds elsewhere has
an error of the same size but not at the same elements, so under `k = 2` some of its elements exceed twice the
baseline's local error. Measured on MI355X with the evaluator's comparison on the task's inputs, both draws of 128,
129, 1000, 4093, 12279, 61395, 122790 and 196608 tokens (rows marked * on 128, 4093, 61395 and 196608), as the worst
violation fraction and peak multiple of the bound:

| Implementation | SQNR (dB) | default `k = 2` | `k = 4`, `max_violation_fraction = 1e-4` |
| --- | ---: | --- | --- |
| Transformers `Phi3MLP` in bf16, `down_proj.weight` the transposed view of `w_down` (bitwise the baseline) | 48.3-48.5 | passes: 0, 0.50 | passes: 0, 0.25 |
| Transformers `Phi3MLP` in bf16, contiguous `down_proj.weight` | 48.3-48.4 | fails 2/16: 2.0e-7, 1.09 | passes: 0, 0.77 |
| float32 gate/up products, `h` rounded once to bf16, bf16 down product | 52.6 | fails 13/16: 1.5e-6, 1.25 | passes: 0, 0.75 |
| bf16 gate/up outputs, SiLU-and-mul in float32 rounded once | 49.1-49.2 | fails: 4.3e-4, 2.14 | passes: 9.9e-10, 1.08 |
| SiLU in bf16 steps (sigmoid, `gate * sigmoid`, `up * ...`, each rounded) | 47.9-48.0 | fails: 1.9e-3, 2.18 | passes: 3.2e-8, 1.12 |
| down product split over K into 2 bf16 partials summed in float32 * | 50.6 | fails: 2.1e-4, 2.30 | passes: 4.8e-8, 1.16 |
| the same with 4 bf16 partials * | 50.8 | fails: 2.0e-4, 2.42 | passes: 1.3e-8, 1.22 |
| `h` staged in float16 * | 55.3-55.4 | passes: 0, 0.53 | passes: 0, 0.34 |
| float32 throughout, output rounded once | 55.6 | passes: 0, 0.33 | passes: 0, 0.20 |
| float32 evaluation of the reference (the QA calibration probe) | 55.6 | passes: 0, 0.33 | passes: 0, 0.20 |
| wrong: output scaled by 1.008 | 41.9 | fails | fails: at least 3.8e-3 |
| wrong: gate/up products accumulated in bf16 over 20 K-chunks of 256 | 40.6-41.0 | fails | fails: at least 3.6e-2 |
| wrong: down product accumulated in a bf16 output, 140 bf16 partials of 128 units added in random order | 36.7-37.1 | fails | fails: at least 0.11 |
| wrong: `h` quantized to fp8 e4m3 with a per-token scale | 31.8-31.9 | fails | fails: at least 0.42 |
| wrong: the last 128 intermediate units left out | 18.8-22.9 | fails | fails: at least 0.76, peak at least 28 |
| wrong: hard-swish instead of SiLU | 21.8-22.1 | fails | fails: at least 0.80 |
| wrong: GELU (tanh) instead of SiLU | 16.7-16.9 | fails | fails: at least 0.89 |
| wrong: gate clamped to [-20, 20] | 11.9-13.4 | fails | fails: at least 0.88, peak at least 86 |
| wrong: gate clamped to [-7, 7] | 8.9-10.6 | fails | fails: at least 0.93, peak at least 110 |
| wrong: SiLU set to 0 where \|gate\| > 30 | 8.2-9.8 | fails | fails: at least 0.92 |
| wrong: SiLU as `g exp(g) / (1 + exp(g))` in float32 | NaN | fails | fails: non-finite |
| wrong: gate and up swapped | 1.8-1.9 | fails | fails: at least 0.98 |

The chosen bound passes every correct implementation tried with at least 2000 times margin on the violation fraction;
the worst admitted element is 1.22 times its bound. `k = 4` without admitted violations fails the bf16-step SiLU in
8 of 16 draws and both split-K variants in 4 or 5 of 8, on 1 to 28 elements; `k = 3` admits them only with 9
times margin (up to 1.1e-5). It rejects every wrong implementation in every case and draw, on violation fractions at
least 38 times the admitted one. `k = 6` would admit the 0.8% output scale in 12 of 16 draws (up to 8.5e-5), and
`k = 8` would bring the bf16 K-chunk accumulation within 2 to 4 times the admitted fraction.

The bf16-output accumulation row emulates how AITER's fused kernel (the baseline of the Triton scenario) combines
its partial products, with bf16 atomic adds. Against Transformers' float32-accumulated down product it is 11 dB less
accurate and fails at every allowed `k` (at least 2% of the elements at `k = 8`); this task treats it as reduced
precision. A kernel must accumulate each output element in float32 (or round at most a few partials to bf16, as the
split-K rows do).

## Known limits

- An error no larger than the bf16 roundings the bound admits passes: a uniform output scale error of 0.8% is
  rejected (above), but 0.4% and 0.6% pass in 6 of 8 draws (128, 4093, 61395 and 196608 tokens; at most 2.4e-5),
  since the outputs' mean is about zero and the bias check does not catch a scale.
- `max_violation_fraction` is a fraction of all elements, so the number of admitted elements grows with the size
  (about 100000 at 196608 tokens): a defect confined to a few output elements, each within 16 times the bound, passes at
  large sizes.
- Timing and correctness stop at 196608 tokens (see Workloads).
