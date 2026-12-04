# Gated DeltaNet decode step, Qwen3.5-397B TP4: 4 key heads, 16 value heads, head size 128

Three of every four Qwen3.5 layers are Gated DeltaNet (linear-attention) layers. Per decode step
each one turns its input projections into the input of its output projection through a causal
depthwise convolution with a rolling 3-column history, a gated delta-rule update of a float32
128 x 128 state per value head, and a per-head RMSNorm gated by SiLU(z). The convolution history
and the state live in per-sequence pool slots and are updated in place.

- **Baseline:** the four Triton launches SGLang v0.5.18 makes for this step on MI355X:
  - split the packed qkvz/ba projections into q|k|v, z, b and a;
  - the convolution update (one program per sequence and 256 channels), which shifts the history
    and appends the new q|k|v column;
  - the packed recurrent update (one single-warp program per sequence, value head and 32 value
    rows), which reads q, k and v from the convolved row and updates the state in place;
  - the gated RMSNorm, up to 4 rows (one value head each) per program.

  Intermediates round to bfloat16 between launches, and the kernel rounds `beta` to bfloat16.
- **Scenario:**
  - Standard normal projections and convolution history, convolution taps N(0, 0.5), a state
    N(0, 0.1), and norm weights N(1, 0.1).
  - `A_log` in [0, 2.7) and standard normal `dt_bias`, as in the GDN recurrent decode task. Some
    heads therefore decay almost completely (`g < -9`).
  - Distinct pool slots for every sequence, with every 16th sequence padded (slot -1). A
    CUDA-graph-padded batch pads at the end; per row the kernels behave the same.
- **Workloads:**
  - The decode CUDA-graph batches Qwen3.5 serving ran, 1-256 sequences, are all timed. Batches of
    3, 37, 100, 333 and 1000 sequences (odd and unaligned) are correctness-only.
  - Batch 4096 is the largest the recurrent kernel can launch: its grid's second dimension is
    batch x 16 value heads, and the GPU allows at most 65536 there.
  - Each sequence reads and writes its 1 MB state, so batch 16 moves about 34 MB in four launches
    (the GPU audit measured the Qwen3-Next version of this chain at 28 us there).
- **Comparison:**
  - `conv_state` is exact. The new history is the old one shifted by a column plus the
    projection's own bfloat16 values, with no arithmetic.
  - `ssm_state` keeps the calibrated override of the GDN recurrent decode task: `baseline_relative`
    with `k: 8` and `max_violation_fraction: 0.001`. The recurrent kernel and the state, gate and
    head distributions are the same as there; only the head counts differ. Its default bound fails
    correct float32 implementations: the baseline's error is mostly its bfloat16 `beta`, except in
    the rows where that rounding happens to be exact.
  - `out` keeps that task's `max_violation_fraction: 0.0001` with the default `k`. The norm divides
    each head by its RMS, but where `exp(g)` is tiny and `q` is almost orthogonal to `k`, the
    elements of `o` still come from near-total cancellation.
  - Both fractions are carried over, not re-measured for this chain. The GPU audit should repeat
    the controls with them.
