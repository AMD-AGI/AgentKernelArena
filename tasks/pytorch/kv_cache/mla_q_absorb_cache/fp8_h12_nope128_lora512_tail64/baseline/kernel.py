"""Kimi-K3 MLA query absorption, key concatenation and FP8 latent cache write at TP8, as SGLang v0.5.18 runs it.

The bfloat16 branch of rocm_absorb_q_bmm
(python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_rocm.py: torch.bmm,
which ROCm PyTorch runs as a hipBLASLt GEMM), the absorbed core's concatenations and
MLATokenToKVPool.set_kv_buffer's FP8 cast and indexed store (python/sglang/srt/mem_cache/memory_pool.py).
The production implementation of this step is these PyTorch calls, so they are the baseline. The new
query and key tensors are copied to the outputs.
"""
import torch

NOPE, TAIL, RANK = 128, 64, 512
W_SCALE = 1.0  # attn.w_scale of an unquantized bfloat16 w_kc


def run(*, query, latent, key_tail, w_kc, cache_locations, kv_cache, q_cat, key):
    attn_w_kc = w_kc.transpose(1, 2)  # SGLang keeps w_kc as [heads, nope, rank]
    q_nope, q_pe = query.split([NOPE, TAIL], dim=-1)
    q_nope_out = torch.bmm(
        q_nope.to(torch.bfloat16).transpose(0, 1),
        attn_w_kc.to(torch.bfloat16) * W_SCALE,
    ).transpose(0, 1)
    q_cat.copy_(torch.cat([q_nope_out, q_pe], dim=-1))
    k = torch.cat([latent.unsqueeze(1), key_tail.unsqueeze(1)], dim=-1)
    kv_cache.view(torch.uint8)[cache_locations] = k.to(torch.float8_e4m3fn).view(torch.uint8).view(-1, RANK + TAIL)
    key.copy_(k.view(-1, RANK + TAIL))
