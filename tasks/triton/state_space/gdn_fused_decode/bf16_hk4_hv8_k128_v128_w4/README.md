# Gated DeltaNet decode step, Qwen3-Next-80B TP4: 4 key heads, 8 value heads, head size 128

Three of every four Qwen3-Next layers are Gated DeltaNet (linear-attention) layers. Per decode step
each one turns its input projections into the input of its output projection through a causal
depthwise convolution with a rolling 3-column history, a gated delta-rule update of a float32
128 x 128 state per value head, and a per-head RMSNorm gated by SiLU(z). The convolution history
and the state live in per-sequence pool slots and are updated in place.

- **Baseline:** the four Triton launches SGLang v0.5.18 makes for this step on MI355X:
  - split the projections, stored per key head as [q | k | v | z] and [b | a] (the checkpoint's
    layout), into q|k|v, z, b and a;
  - the convolution update (one program per sequence and 256 channels), which shifts the history
    and appends the new q|k|v column;
  - the packed recurrent update (one single-warp program per sequence, value head and 32 value
    rows), which reads q, k and v from the convolved row and updates the state in place;
  - the gated RMSNorm, 32 rows (one value head each) per program.

  Intermediates round to bfloat16 between launches, and the recurrent kernel rounds `beta` to
  bfloat16. The convolution kernel rounds each of its four tap products to bfloat16 before adding
  it to its float32 sum, because both operands are bfloat16.
- **Scenario:**
  - Standard normal projections and convolution history, convolution taps N(0, 0.5), a state
    N(0, 0.1), and norm weights N(1, 0.1).
  - `A_log` in [0, 2.7) and standard normal `dt_bias`, as in the GDN recurrent decode task.
    This gate draw is not calibrated to trained weights: the median per-step decay `exp(g)` is
    about 0.08 and about half of the (sequence, head) pairs decay below 0.1 (`g < -9` in some), so
    there the incoming state hardly affects the result. Trained layers keep their state much
    longer, so an error on the state path weighs less here than it would in production.
  - Distinct pool slots for every sequence, with every 16th sequence padded (slot -1), the same
    generator as the GDN recurrent decode task. A CUDA-graph-padded batch pads at the end; per
    row the kernels behave the same. The padded rows are always rows 15, 31, ..., so the cases do
    not tell an implementation that reads the slot from one that infers padding from the row index.
- **Workloads:**
  - The 10 decode CUDA-graph batches Qwen3-Next serving ran, 1-256 sequences (48 among them), are
    all timed; batch 256 carried 45.1% of the served work.
  - Unaligned batches of 3, 37, 100, 333, 1000 and 4099 sequences and the declared maximum of
    8192 are correctness-only.
  - Each sequence reads and writes its 512 KB state.
- **Comparison:**
  - `conv_state` is exact. The new history is the old one shifted by a column plus the
    projection's own bfloat16 values, with no arithmetic.
  - `ssm_state` keeps the calibrated override of the Qwen3.5 GDN decode task: `baseline_relative`
    with `k: 8` and `max_violation_fraction: 0.001`. The recurrent kernel and the state, gate and
    head distributions are the same as there; only the head counts and the projection layout
    differ. Its default bound fails correct float32 implementations: the baseline's error is
    mostly its bfloat16 `beta`, except in the rows where that rounding happens to be exact.
  - `out` uses `max_violation_fraction: 0.005` with the default `k`. The norm divides each head
    by its RMS, but where `exp(g)` is tiny and `q` is almost orthogonal to `k`, the elements of
    `o` still come from near-total cancellation, so an implementation that rounds one
    intermediate differently from the baseline puts a few elements just past twice the
    baseline's error. The bound therefore follows the baseline's rounding points element by
    element and not only its accuracy: an implementation has to keep all of them or remove all
    of them. Measured on MI355X on variants of the baseline, over the checks a candidate faces
    (the two correctness draws of every case and the fully checked draws of the timed runs,
    277 checks):
    - Every intermediate in float32 (the convolution products, the convolved row, `beta` and the
      recurrent output): 0.43x the baseline's RMS error and no element over the bound in any
      draw. It passes, also at the default 0.0001.
    - `beta` kept in float32 (the formula in `task.yaml`), alone or together with the recurrent
      output kept in float32 before the norm: 0.99x and 0.90x the baseline's RMS error, with
      0.06% and 0.03% of the elements over the bound on average and peaks up to 3.0x the bound.
      The Qwen3.5 GDN decode task's 0.0001 rejects them in 236 and 215 of the 277 checks. At
      0.005 one `out` check still fails for the first (6 of the 1024 elements of one batch-1
      draw, 0.59%) and none for the second, and one `ssm_state` check fails for both (the bias
      test of one batch-64 draw), so they are still not accepted.
    - Only the convolution products in float32: 0.80x the baseline's RMS error, but `out` fails
      6 checks and `ssm_state` 32. Over more draws, up to 2.6% of the elements of a batch-1
      `out` are over the bound, and single `ssm_state` rows reach 540x their bound.

    Elements over the bound must still stay within 16x of it.
  - The `ssm_state` values are carried over from that task and were not re-measured for this
    one. The QA audit's wrong-implementation controls are all rejected, and its float32
    calibration probe passes.
