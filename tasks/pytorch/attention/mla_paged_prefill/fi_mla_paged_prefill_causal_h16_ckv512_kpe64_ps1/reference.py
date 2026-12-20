"""Float64 evaluation of the FlashInfer Trace definition `mla_paged_prefill_causal_h16_ckv512_kpe64_ps1`.

The computation is the definition's reference (flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c,
definitions/mla_paged/mla_paged_prefill_causal_h16_ckv512_kpe64_ps1.json, Apache-2.0) with torch.float32 and torch.bfloat16 replaced by torch.float64 and
the floating inputs promoted to float64, so the outputs are returned unrounded; its softmax is written as
exp(logits - max) / sum, the same function (ROCm's float64 torch.softmax errs by about 2e-6 relative on rows of more
than 1024 keys). The tables are checked against the definition's constraints (qo_indptr and kv_indptr end at
total_q and num_kv_indices), against the task's domain (both start at 0 and never fall, and every sequence with
queries has at least as many keys as queries, so every row sees at least one key), and max_qo_len and max_kv_len,
which the task adds, against the tables' maxima.
"""
import torch
import math


@torch.no_grad()
def _definition(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale):
    total_q, num_qo_heads, head_dim_ckv = q_nope.shape
    head_dim_kpe = q_pe.shape[-1]
    page_size = ckv_cache.shape[1]
    len_indptr = qo_indptr.shape[0]
    batch_size = len_indptr - 1
    num_kv_indices = kv_indices.shape[0]

    # Check constants
    assert num_qo_heads == 16
    assert head_dim_ckv == 512
    assert head_dim_kpe == 64
    assert page_size == 1

    # Check constraints
    assert total_q == qo_indptr[-1].item()
    device = q_nope.device

    Kc_all = ckv_cache.squeeze(1).to(torch.float64)  # [num_pages, head_dim_ckv]
    Kp_all = kpe_cache.squeeze(1).to(torch.float64)  # [num_pages, head_dim_kpe]

    output = torch.zeros(
        (total_q, num_qo_heads, head_dim_ckv), dtype=torch.float64, device=device
    )
    lse = torch.full(
        (total_q, num_qo_heads), -float("inf"), dtype=torch.float64, device=device
    )

    for b in range(batch_size):
        q_start = int(qo_indptr[b].item())
        q_end = int(qo_indptr[b + 1].item())

        page_beg = int(kv_indptr[b].item())
        page_end = int(kv_indptr[b + 1].item())

        if q_start >= q_end or page_beg >= page_end:
            # No queries or KV for this batch element
            continue

        kv_len = page_end - page_beg
        pages = kv_indices[page_beg:page_end]

        # Since page_size=1, pages are token indices
        tok_idx = pages[:kv_len].to(torch.long)
        Kc = Kc_all[tok_idx]  # [kv_len, head_dim_ckv]
        Kp = Kp_all[tok_idx]  # [kv_len, head_dim_kpe]

        q_nope_batch = q_nope[q_start:q_end].to(torch.float64)  # [q_len, num_heads, head_dim_ckv]
        q_pe_batch = q_pe[q_start:q_end].to(torch.float64)  # [q_len, num_heads, head_dim_kpe]

        q_len = q_end - q_start

        for i in range(q_len):
            qn = q_nope_batch[i]  # [num_heads, head_dim_ckv]
            qp = q_pe_batch[i]  # [num_heads, head_dim_kpe]

            logits = (qn @ Kc.T) + (qp @ Kp.T)  # [num_heads, kv_len]
            logits_scaled = logits * sm_scale

            # Apply causal mask
            prefix_len = kv_len - q_len  # Number of previously cached tokens
            query_abs_pos = prefix_len + i  # Absolute position of current query
            
            causal_mask = torch.arange(kv_len, device=logits_scaled.device) > query_abs_pos
            logits_scaled.masked_fill_(causal_mask.unsqueeze(0), -float("inf"))

            # Compute 2-base LSE
            lse[q_start + i] = torch.logsumexp(logits_scaled, dim=-1) / math.log(2.0)

            peak = logits_scaled.amax(dim=-1, keepdim=True)
            weights = torch.exp(logits_scaled - peak)
            attn = weights / weights.sum(dim=-1, keepdim=True)  # [num_heads, L_tokens]
            out = attn @ Kc  # [num_heads, head_dim_ckv]
            output[q_start + i] = out.to(torch.float64)

    return output, lse


def _check_tables(q_nope, qo_indptr, kv_indptr, kv_indices, max_qo_len, max_kv_len):
    page_size = 1
    qo, kv = qo_indptr.long().cpu(), kv_indptr.long().cpu()
    queries, counts = qo[1:] - qo[:-1], kv[1:] - kv[:-1]
    keys = counts * page_size
    problems = []
    if qo.shape[0] < 2 or int(qo[0]) != 0 or int(qo[-1]) != q_nope.shape[0] or bool((queries < 0).any()):
        problems.append("qo_indptr must rise from 0 to total_q")
    if kv.shape[0] != qo.shape[0] or int(kv[0]) != 0 or int(kv[-1]) != kv_indices.shape[0] or bool((counts < 0).any()):
        problems.append("kv_indptr must rise from 0 to num_kv_indices")
    if not problems and bool(((queries > 0) & (keys < queries)).any()):
        problems.append("a sequence with queries needs at least as many keys as queries")
    if not problems and (int(queries.max()) != max_qo_len or int(keys.max()) != max_kv_len):
        problems.append(f"max_qo_len={max_qo_len}, max_kv_len={max_kv_len} are not the tables' "
                        f"{int(queries.max())}, {int(keys.max())}")
    if problems:
        raise ValueError("; ".join(problems))


def reference(*, q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, max_qo_len, max_kv_len):
    _check_tables(q_nope, qo_indptr, kv_indptr, kv_indices, max_qo_len, max_kv_len)
    output, lse = _definition(q_nope.double(), q_pe.double(), ckv_cache.double(), kpe_cache.double(), qo_indptr, kv_indptr, kv_indices, sm_scale)
    return {"output": output, "lse": lse}
