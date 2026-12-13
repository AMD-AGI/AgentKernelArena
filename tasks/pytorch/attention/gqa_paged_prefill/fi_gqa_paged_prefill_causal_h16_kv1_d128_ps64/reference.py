"""Float64 evaluation of the FlashInfer Trace definition `gqa_paged_prefill_causal_h16_kv1_d128_ps64`.

The computation is the definition's reference (flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c,
definitions/gqa_paged/gqa_paged_prefill_causal_h16_kv1_d128_ps64.json, Apache-2.0) with torch.float32 and torch.bfloat16 replaced by torch.float64 and
the floating inputs promoted to float64, so the outputs are returned unrounded. max_qo_len and
max_kv_len, which the task adds, are checked against the tables.
"""
import torch
import math

CHUNK_Q = 512  # chunk query tokens to bound peak memory for large prefills


@torch.no_grad()
def _definition(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, sm_scale):
    total_q, num_qo_heads, head_dim = q.shape
    num_pages, page_size, num_kv_heads, _ = k_cache.shape
    batch_size = int(qo_indptr.shape[0]) - 1

    # Check constants
    assert num_qo_heads == 16
    assert num_kv_heads == 1
    assert head_dim == 128
    assert page_size == 64

    device = q.device
    output = torch.zeros((total_q, num_qo_heads, head_dim), dtype=torch.float64, device=device)
    lse = torch.full((total_q, num_qo_heads), -float("inf"), dtype=torch.float64, device=device)

    gqa_ratio = num_qo_heads // num_kv_heads
    q_f32 = q.to(torch.float64)
    k_cache_f32 = k_cache.to(torch.float64)
    v_cache_f32 = v_cache.to(torch.float64)

    for b in range(batch_size):
        qs = int(qo_indptr[b].item())
        qe = int(qo_indptr[b + 1].item())
        kvs = int(kv_indptr[b].item())
        kve = int(kv_indptr[b + 1].item())
        last_len = int(kv_last_page_len[b].item())
        if qs >= qe or kvs >= kve:
            continue

        page_ids = kv_indices[kvs:kve].to(torch.long)
        num_full_pages = len(page_ids) - 1

        if num_full_pages > 0:
            k_full = k_cache_f32[page_ids[:num_full_pages]].reshape(-1, num_kv_heads, head_dim)
            v_full = v_cache_f32[page_ids[:num_full_pages]].reshape(-1, num_kv_heads, head_dim)
        else:
            k_full = torch.empty(0, num_kv_heads, head_dim, device=device)
            v_full = torch.empty(0, num_kv_heads, head_dim, device=device)
        k_tokens = torch.cat([k_full, k_cache_f32[page_ids[-1], :last_len]], dim=0)
        v_tokens = torch.cat([v_full, v_cache_f32[page_ids[-1], :last_len]], dim=0)

        num_kv = k_tokens.shape[0]
        num_q = qe - qs
        delta = num_kv - num_q

        k_exp = k_tokens.permute(1, 0, 2).repeat_interleave(gqa_ratio, dim=0)
        v_exp = v_tokens.permute(1, 0, 2).repeat_interleave(gqa_ratio, dim=0)
        kv_pos = torch.arange(num_kv, device=device)

        for chunk_start in range(0, num_q, CHUNK_Q):
            chunk_end = min(chunk_start + CHUNK_Q, num_q)
            q_chunk = q_f32[qs + chunk_start:qs + chunk_end]

            logits = torch.einsum("qhd,hkd->hqk", q_chunk, k_exp) * sm_scale

            q_pos = torch.arange(chunk_start, chunk_end, device=device).unsqueeze(1)
            mask = kv_pos.unsqueeze(0) > q_pos + delta
            logits.masked_fill_(mask.unsqueeze(0), float("-inf"))

            lse[qs + chunk_start:qs + chunk_end] = (
                torch.logsumexp(logits, dim=-1) / math.log(2.0)
            ).permute(1, 0)

            attn = torch.softmax(logits, dim=-1)
            output[qs + chunk_start:qs + chunk_end] = torch.einsum(
                "hqk,hkd->qhd", attn, v_exp
            ).to(torch.float64)

    return output, lse


def _check_maxima(qo_indptr, kv_indptr, kv_last_page_len, max_qo_len, max_kv_len):
    queries = (qo_indptr[1:] - qo_indptr[:-1]).long()
    counts = (kv_indptr[1:] - kv_indptr[:-1]).long()
    keys = torch.where(counts > 0, (counts - 1) * 64
                       + kv_last_page_len[:counts.shape[0]].long(), 0)
    if int(queries.max()) != max_qo_len or int(keys.max()) != max_kv_len:
        raise ValueError(f"max_qo_len={max_qo_len}, max_kv_len={max_kv_len} are not the tables' "
                         f"{int(queries.max())}, {int(keys.max())}")


def reference(*, q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, sm_scale, max_qo_len, max_kv_len):
    _check_maxima(qo_indptr, kv_indptr, kv_last_page_len, max_qo_len, max_kv_len)
    output, lse = _definition(q.double(), k_cache.double(), v_cache.double(), qo_indptr, kv_indptr, kv_indices, kv_last_page_len, sm_scale)
    return {"output": output, "lse": lse}
