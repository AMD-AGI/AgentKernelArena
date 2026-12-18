# bf16 GEMM, N=37984, K=6144: the LM head of Qwen3-Coder-480B at TP4

Dense bfloat16 matrix multiplication in the NT layout, `out = a @ b.T`, with `a[m, 6144]` activations,
a `[37984, 6144]` row-major weight `b` and a `[m, 37984]` bfloat16 output. It is the last layer of every
decode step: each running request's final hidden state is projected onto this GPU's quarter of the
151936-token vocabulary. Qwen3-Coder-480B runs it at tensor parallel 4 on MI355X; the FP8 checkpoint
keeps the LM head in bfloat16.

- **Baseline:** PyTorch (`baseline.language: pytorch`). SGLang v0.5.18 computes the logits with
  `torch.matmul(hidden_states, lm_head.weight.T)`, so the production implementation of this layer is
  that PyTorch call and there is no kernel source to vendor. ROCm PyTorch runs it as a hipBLASLt
  GEMM. The timed baseline is therefore the hipBLASLt of the image the task runs in, which is a
  newer ROCm release than the one in the SGLang v0.5.18 serving image.
- **Scenario:** standard normal hidden states; weights normal with standard deviation 0.02, the
  scale of a trained embedding.
- **Workloads:** the LM-head row counts that carried at least 0.05% of the work in Qwen3-Coder
  serving are timed: 1, 2, 4, 8, 16, 32, 48, 64, 128, 232 and 256 rows. Even one row streams the
  whole 467 MB weight. Row counts the server ran more rarely (6, 7, 9, 10 and 15; under 0.05% of the
  served work each) are checked for correctness and not timed. 3, 25, 41, 49, 90, 100, 150, 200 and
  255 rows are correctness-only as well.
- **Bounds:** default `baseline_relative` against a float64 reference.
