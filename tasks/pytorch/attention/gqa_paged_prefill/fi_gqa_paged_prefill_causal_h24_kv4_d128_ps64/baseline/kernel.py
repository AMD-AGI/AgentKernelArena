# The FlashInfer Trace definition `gqa_paged_prefill_causal_h24_kv4_d128_ps64` (flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c,
# definitions/gqa_paged/gqa_paged_prefill_causal_h24_kv4_d128_ps64.json, field "reference", Apache-2.0), rewritten so a graph can capture it: the reference's
# float32 math over tiles of query rows, each tile of one sequence against that sequence's keys
# padded to max_kv_len, instead of its per-sequence host loop.
import math

import torch

PAGE_SIZE = 64


def run(*, q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, kv_last_page_len, sm_scale, max_qo_len, max_kv_len, output, lse):
    heads, width = q.shape[1], q.shape[2]
    kv_heads, value_width = k_cache.shape[-2], v_cache.shape[-1]
    group = heads // kv_heads
    key_rows, value_rows = k_cache.reshape(-1, kv_heads, width), v_cache.reshape(-1, kv_heads, value_width)
    total_q = q.shape[0]
    batch = qo_indptr.shape[0] - 1
    if batch < 1 or max_kv_len < 1 or total_q < 1:  # no sequence or no key: no row sees a key
        output.zero_()
        lse.fill_(float("-inf"))
        return
    device = qo_indptr.device
    q_start = qo_indptr[:-1].long()
    q_len = qo_indptr[1:].long() - q_start
    key_pos = torch.arange(max_kv_len, device=device)
    page_start = kv_indptr[:-1].long()
    page_count = kv_indptr[1:].long() - page_start
    kv_len = torch.where(page_count > 0,
                         (page_count - 1) * PAGE_SIZE + kv_last_page_len[:batch].long(), 0)
    entry = (page_start[:, None] + key_pos[None, :] // PAGE_SIZE).clamp(max=kv_indices.shape[0] - 1)
    key_index = kv_indices.long()[entry] * PAGE_SIZE + key_pos[None, :] % PAGE_SIZE
    tile = max(1, min(64, max_qo_len, 1 << int(math.log2(max(1, total_q // batch)))))
    tiles_per_seq = (q_len + tile - 1) // tile
    tile_end = tiles_per_seq.cumsum(0)
    n_tiles = (total_q + tile - 1) // tile + batch
    ids = torch.arange(n_tiles, device=device)
    tile_seq = torch.searchsorted(tile_end, ids, right=True).clamp(max=batch - 1)
    local = ((ids - (tile_end - tiles_per_seq)[tile_seq]) * tile)[:, None] + torch.arange(tile, device=device)
    row_ok = (ids < tile_end[-1])[:, None] & (local < q_len[tile_seq][:, None])
    rows = torch.where(row_ok, q_start[tile_seq][:, None] + local, total_q)
    seen = (local + 1 + (kv_len - q_len)[tile_seq][:, None]).clamp(min=0).minimum(kv_len[tile_seq][:, None])
    visible = torch.where(row_ok, seen, 0)
    out = torch.zeros(total_q + 1, heads, value_width, device=device)
    log_sum = torch.full((total_q + 1, heads), float("-inf"), device=device)
    per_chunk = max(1, min((1 << 26) // (heads * tile * max_kv_len),
                           (1 << 26) // (max_kv_len * kv_heads * (width + value_width))))
    for start in range(0, n_tiles, per_chunk):
        stop = min(start + per_chunk, n_tiles)
        count = stop - start
        index = key_index[tile_seq[start:stop]]
        query_rows = rows[start:stop].clamp(max=total_q - 1)
        queries = q[query_rows].float().view(count, tile, kv_heads, group, width)
        logits = torch.einsum("ctkgd,cjkd->ckgtj", queries, key_rows[index].float()) * sm_scale
        hidden = key_pos[None, None, :] >= visible[start:stop][:, :, None]
        logits.masked_fill_(hidden[:, None, None], float("-inf"))
        peak = logits.amax(-1, keepdim=True)
        peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
        weights = torch.exp(logits - peak)
        total = weights.sum(-1).permute(0, 3, 1, 2)
        acc = torch.einsum("ckgtj,cjkd->ctkgd", weights, value_rows[index].float())
        found = total > 0
        result = torch.where(found[..., None], acc / torch.where(found, total, 1.0)[..., None], 0.0)
        top = peak.squeeze(-1).permute(0, 3, 1, 2)
        rows_lse = torch.where(found, (top + torch.log(torch.where(found, total, 1.0))) / math.log(2.0),
                               float("-inf"))
        target = rows[start:stop].reshape(-1)
        out.index_copy_(0, target, result.reshape(-1, heads, value_width))
        log_sum.index_copy_(0, target, rows_lse.reshape(-1, heads))
    output.copy_(out[:total_q])
    lse.copy_(log_sum[:total_q])
