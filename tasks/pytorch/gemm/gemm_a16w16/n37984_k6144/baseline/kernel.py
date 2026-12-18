"""Qwen3-Coder-480B LM head at TP4 as SGLang v0.5.18 runs it: one bfloat16 GEMM, out = a @ b^T.

SGLang's LogitsProcessor._compute_lm_head (python/sglang/srt/layers/logits_processor.py) calls
torch.matmul(hidden_states, lm_head.weight.T) for this unquantized bfloat16 head; ROCm PyTorch runs
it as a hipBLASLt GEMM. The production implementation is this PyTorch call, so it is the baseline.
"""
import torch


def run(*, a, b, out):
    torch.matmul(a, b.T, out=out)
