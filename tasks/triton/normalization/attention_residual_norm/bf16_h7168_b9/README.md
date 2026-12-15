# Attention-residual aggregation, Kimi-K3: hidden 7168, 9-row snapshot bank

Kimi-K3 replaces the plain residual stream with an aggregation point before each attention and MLP
block: every token mixes its running residual prefix with its snapshots of earlier blocks' prefixes
(a softmax over RMSNorm-scored rows), and the mixture, RMSNorm-ed, is the block's input. The bank
holds up to 8 snapshots per token (`n_valid` of them valid); some layers also fold the pending
residual add into the prefix (`has_addend`, written back over `prefix_sum`) or snapshot the prefix
into the next bank row (`write_bank`).

- **Baseline:** SGLang's single-kernel ROCm aggregation, as SGLang v0.5.18 (commit `71de97b2`)
  runs it for Kimi-K3 MXFP4 at tensor parallel 8 on MI355X. One program per token holds the whole
  valid bank of that token as a [next_pow2(n_valid), 8192] float32 register tile, so scoring and
  mixing share one read; the pending add and the bank snapshot ride on the prefix row it already
  loads. `n_valid` is a compile-time constant (one compiled variant per row count). Vendored from
  `python/sglang/kernels/ops/kimi_k3/attn_res_hip.py` with the output RMSNorm always on.
- **Scenario:** prefix, addend and bank rows are standard normal bfloat16; the score weight (the
  score RMSNorm weight times the score projection) is N(0, 0.02) float32, so the row scores have a
  standard deviation near 1.7 and the softmax is neither uniform nor one-hot; the output weight is
  N(1, 0.1) bfloat16. The scores stay within a few units in every case (no workload axis can
  raise them), so the softmax's stability at large scores is not exercised. All rows are unit
  scale and independent, while a served bank holds correlated snapshots of one growing residual
  stream. The scores and both norms are scale-invariant, so a sum of squares that overflows or
  loses precision at larger magnitudes is not exercised either.
  The deployment never combines a pending add with a bank write; two
  correctness-only cases do, so the bank row is checked to hold the prefix after the add. The traced
  serving run wrote the bank with at most 7 valid rows; the interface also allows a write with 8
  (into bank row 8, the last of the 9), so four correctness-only cases do that, one together with a
  pending add.
- **Workloads:** the decode shapes Kimi-K3 serving ran are correctness-only: 1-256 tokens with 1 or
  4-8 valid rows and 32-256 tokens with 2 or 3 valid rows, in the read, add and write modes (the
  trace has no write with 8 valid rows). Those token counts are all powers of two, so 23 more
  correctness-only cases of 37, 99 or 255 tokens give every row count an odd token count in each
  mode; they check the last tokens of a batch that no tile size divides. Also correctness-only
  are 3, 77, 333, 1000 and 4099 tokens,
  the four writes into bank row 8 above, and three cases with `eps = 0.01`, one per mode: at the
  default `1e-5`, `eps` is below bfloat16 resolution for these inputs, so those three cases are the
  ones that check it. The performance cases are prefill chunks of 640-8192 tokens across row counts
  and modes. The decode shapes have not yet been validated as timed cases, so this version only
  checks them; timing them is planned for a later revision of the task.
- **Bounds:** `out` uses the default `baseline_relative` bound. `prefix_sum` and `bank` are
  compared exactly: the materialized prefix is the float32 sum of two bfloat16 values rounded once,
  and the snapshot is a copy of it, so any correct implementation reproduces them bit for bit, and
  later layers read those exact bits.
