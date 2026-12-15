# Gated DeltaNet prefill pass, Qwen3-Next-80B TP4: 4 key heads, 8 value heads, head size 128

Three of every four Qwen3-Next layers are Gated DeltaNet (linear-attention) layers. Per prefill
pass each one turns the input projections of a packed batch of prompts into the input of its output
projection. The path runs through a causal depthwise convolution over each sequence (continuing
from its cached 3-column history), then a chunked gated delta-rule recurrence over a float32
128 x 128 state per value head, then a per-head RMSNorm gated by SiLU(z). Both the convolution
history and the state live in per-sequence pool slots and are updated in place.

- **Baseline:** the Triton launches SGLang v0.5.18 makes for this pass on MI355X:
  - split the qkvz/ba projections, grouped per key head in the checkpoint, into q|k|v, z, b and a;
  - the causal convolution (one program per sequence, 8 tokens and 256 channels), which also
    writes each sequence's new history;
  - split the convolved row into q, k and v, then compute the gates (`g` in float32, `beta`
    rounded to bfloat16);
  - the chunked delta rule in 64-token chunks: L2 norms of q and k, the chunk-local cumulative sum
    of `g`, the fused KK^T triangular solve (autotuned), the WY recomputation of `w` and `u`, the
    recurrence across chunks (one program per sequence, value head and 32 value rows, which
    updates the state pool in place), and the output kernel;
  - the gated RMSNorm (`FusedRMSNormGated`, which Qwen3-Next uses on ROCm), written straight into
    `out`.

  Intermediates round to bfloat16 between launches.
- **Host-side values:**
  - SGLang builds FLA's chunk tables (which chunk of which sequence each program handles) on the
    host from the sequence lengths. That would need a device-to-host copy inside the timed call,
    so one small Triton kernel builds them on the device instead. Its tables are padded to
    `ceil(tokens / 64) + sequences` entries, an upper bound on the chunk count. Programs on padded
    entries point past their sequence's last chunk, so every chunk kernel masks them out.
  - The convolution's grid needs the longest sequence, which SGLang reads from the host-side
    extend lengths. Here it is the scalar `max_seq_len`, set by each case.
- **Scenario:**
  - Standard normal projections and convolution history, convolution taps N(0, 0.5), and norm
    weights N(1, 0.1). `A_log` in [0, 2.7) and standard normal `dt_bias`, as in the decode task.
    This gate draw is not calibrated to trained weights: the median per-token decay `exp(g)` is
    about 0.08, so a state decays by many orders of magnitude within one 64-token chunk. What a
    state held more than about a chunk earlier, including a continuing sequence's cached state,
    hardly affects the outputs, so carrying the state across chunks is only weakly tested.
    Trained layers keep their state much longer.
  - Sequence lengths are ragged but deterministic: sequence i weighs 1 + (7 i) % 5 and the last
    takes the remainder. Every other sequence, from the first, continues a cached prefix: it
    starts from its convolution history and from a state drawn N(0, 0.1). The rest start from
    zeros, as freshly allocated slots do.
    This alternation is fixed rather than drawn, because the boundary cases below depend on which
    sequences are fresh; the cases therefore do not tell an implementation that reads
    `has_initial_state` from one that assumes the alternation.
  - Each sequence gets a distinct slot in a pool of `2 * sequences + 1` slots. The unused slots
    must come back unchanged.
- **Workloads:**
  - The 16 prefill passes Qwen3-Next serving ran most, all timed: single prompts of 1024-16384
    tokens and one of 6 tokens, and packed batches of 2-15 sequences totalling 7168-16384 tokens.
    The 16384-token passes carried 46.5% (one prompt) and 29.0% (two sequences) of the served work.
  - Seven correctness cases cover the boundaries: one token, a continuing 3-token prompt (as long
    as the convolution history), unaligned sequences shorter than one chunk, unaligned multi-chunk
    sequences, a short sequence packed before a long one, and two packs whose fresh sequences have
    1-2 tokens, so a fresh history is zero-filled rather than taken from the slot.
  - Four more correctness cases pack 17, 20, 33 and 64 ragged sequences. Served batches had at
    most 15, but the interface allows up to 64, so these check the per-sequence tables and launch
    grids beyond 16 sequences.
  - The smallest performance case, a 6-token prompt, runs about a dozen launches and clears the
    4 us timing floor.
- **Comparison:**
  - `conv_state` is exact. The new history is made of the old history's and the projection's own
    bfloat16 values, with no arithmetic.
  - `ssm_state` and `out` keep the decode task's calibrated overrides. `ssm_state` uses
    `baseline_relative` with `k: 8` and `max_violation_fraction: 0.001`; its default bound fails
    correct float32 implementations because most of the baseline's error comes from its bfloat16
    `beta`. `out` uses `max_violation_fraction: 0.0001` with the default `k`. Where `exp(g)` is
    tiny and `q` is almost orthogonal to `k`, elements of the head output still come from
    near-total cancellation before the norm.
  - The chunked recurrence adds bfloat16 rounding of its own (`w`, `u`, the per-chunk states and
    the new values are stored in bfloat16), so these fractions are carried over, not re-measured
    for this chain. The QA audit's wrong-implementation controls are all rejected with them, and
    its float32 calibration probe passes.
