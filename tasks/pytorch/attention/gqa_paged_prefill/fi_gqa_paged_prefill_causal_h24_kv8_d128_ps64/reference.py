"""Float64 evaluation of the FlashInfer Trace definition `gqa_paged_prefill_causal_h24_kv8_d128_ps64`.

The computation is the definition's reference (flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c,
definitions/gqa_paged/gqa_paged_prefill_causal_h24_kv8_d128_ps64.json, Apache-2.0) with torch.float32 and torch.bfloat16 replaced by torch.float64,
so the outputs are returned unrounded; as in the definition, q and each sequence's gathered pages are converted (to
float64), not the whole cache. Its softmax is written as exp(logits - max) / sum, the same function (ROCm's float64
torch.softmax errs by about 3e-6 relative on rows of more than 1024 keys). The tables are checked against the
definition's constraints (qo_indptr and kv_indptr end at total_q and num_kv_indices), against the task's domain (both
start at 0 and never fall, a last page holds 1 to page_size tokens, and every sequence with queries has at least as
many keys as queries, so every row sees at least one key), and max_qo_len and max_kv_len, which the task adds,
against the tables' maxima.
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
    assert num_qo_heads == 24
    assert num_kv_heads == 8
    assert head_dim == 128
    assert page_size == 64

    device = q.device
    output = torch.zeros((total_q, num_qo_heads, head_dim), dtype=torch.float64, device=device)
    lse = torch.full((total_q, num_qo_heads), -float("inf"), dtype=torch.float64, device=device)

    gqa_ratio = num_qo_heads // num_kv_heads
    q_f32 = q.to(torch.float64)
    # Do NOT convert the full cache to float32 up front — num_pages can be 80k+
    # which would require ~43 GB. Convert per-sequence after gathering.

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
            k_full = k_cache[page_ids[:num_full_pages]].to(torch.float64).reshape(-1, num_kv_heads, head_dim)
            v_full = v_cache[page_ids[:num_full_pages]].to(torch.float64).reshape(-1, num_kv_heads, head_dim)
        else:
            k_full = torch.empty(0, num_kv_heads, head_dim, dtype=torch.float64, device=device)
            v_full = torch.empty(0, num_kv_heads, head_dim, dtype=torch.float64, device=device)
        k_tokens = torch.cat([k_full, k_cache[page_ids[-1], :last_len].to(torch.float64)], dim=0)
        v_tokens = torch.cat([v_full, v_cache[page_ids[-1], :last_len].to(torch.float64)], dim=0)

        num_kv = k_tokens.shape[0]
        num_q = qe - qs
        delta = num_kv - num_q

        # Avoid materializing full KV-expanded tensors — for sequences with 80k+
        # KV tokens, repeat_interleave(gqa_ratio) creates ~935 MB tensors per
        # cache that exceed worker memory.  Compute attention per KV-head group
        # instead, keeping peak memory proportional to one head's KV tokens.
        k_heads = k_tokens.permute(1, 0, 2)  # [num_kv_heads, num_kv, head_dim]
        v_heads = v_tokens.permute(1, 0, 2)  # [num_kv_heads, num_kv, head_dim]
        kv_pos = torch.arange(num_kv, device=device)

        for chunk_start in range(0, num_q, CHUNK_Q):
            chunk_end = min(chunk_start + CHUNK_Q, num_q)
            q_chunk = q_f32[qs + chunk_start:qs + chunk_end]  # [cq, num_qo_heads, head_dim]

            q_pos = torch.arange(chunk_start, chunk_end, device=device).unsqueeze(1)
            causal_mask = kv_pos.unsqueeze(0) > q_pos + delta  # [cq, num_kv]

            out_chunk = torch.zeros(
                chunk_end - chunk_start, num_qo_heads, head_dim,
                dtype=torch.float64, device=device,
            )
            lse_chunk = torch.full(
                (chunk_end - chunk_start, num_qo_heads), -float("inf"),
                dtype=torch.float64, device=device,
            )

            for kv_h in range(num_kv_heads):
                q_start = kv_h * gqa_ratio
                q_end = q_start + gqa_ratio
                q_group = q_chunk[:, q_start:q_end, :]  # [cq, gqa_ratio, head_dim]
                k_head = k_heads[kv_h]  # [num_kv, head_dim]
                v_head = v_heads[kv_h]  # [num_kv, head_dim]

                logits = torch.einsum("qhd,kd->qhk", q_group, k_head) * sm_scale  # [cq, gqa_ratio, num_kv]
                logits.masked_fill_(causal_mask.unsqueeze(1), float("-inf"))  # [cq, 1, num_kv] broadcasts

                lse_chunk[:, q_start:q_end] = torch.logsumexp(logits, dim=-1) / math.log(2.0)

                peak = logits.amax(dim=-1, keepdim=True)
                weights = torch.exp(logits - peak)
                attn = weights / weights.sum(dim=-1, keepdim=True)  # [cq, gqa_ratio, num_kv]
                out_chunk[:, q_start:q_end, :] = torch.einsum("qhk,kd->qhd", attn, v_head)

            lse[qs + chunk_start:qs + chunk_end] = lse_chunk
            output[qs + chunk_start:qs + chunk_end] = out_chunk.to(torch.float64)

    return output, lse


def _check_tables(q, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, max_qo_len, max_kv_len):
    page_size = 64
    qo, kv = qo_indptr.long().cpu(), kv_indptr.long().cpu()
    last = kv_last_page_len.long().cpu()[:kv.shape[0] - 1]
    queries, counts = qo[1:] - qo[:-1], kv[1:] - kv[:-1]
    keys = torch.where(counts > 0, (counts - 1) * page_size + last, 0)
    problems = []
    if qo.shape[0] < 2 or int(qo[0]) != 0 or int(qo[-1]) != q.shape[0] or bool((queries < 0).any()):
        problems.append("qo_indptr must rise from 0 to total_q")
    if int(kv[0]) != 0 or int(kv[-1]) != kv_indices.shape[0] or bool((counts < 0).any()):
        problems.append("kv_indptr must rise from 0 to num_kv_indices")
    if bool(((counts > 0) & ((last < 1) | (last > page_size))).any()):
        problems.append("a last page must hold 1 to page_size tokens")
    if bool(((queries > 0) & (keys < queries)).any()):
        problems.append("a sequence with queries needs at least as many keys as queries")
    if not problems and (int(queries.max()) != max_qo_len or int(keys.max()) != max_kv_len):
        problems.append(f"max_qo_len={max_qo_len}, max_kv_len={max_kv_len} are not the tables' "
                        f"{int(queries.max())}, {int(keys.max())}")
    if problems:
        raise ValueError("; ".join(problems))


def reference(*, q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, sm_scale, max_qo_len, max_kv_len):
    _check_tables(q, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, max_qo_len, max_kv_len)
    output, lse = _definition(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, sm_scale)
    return {"output": output, "lse": lse}
