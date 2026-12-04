"""High-precision MLA chunked-prefill reference (float64), used only for correctness."""
import torch


def _rows(cache, index):
    """cache[index]; CPU torch cannot index FP8 tensors, so the rows' bytes are gathered instead."""
    return cache.view(torch.uint8)[index].view(cache.dtype)


def reference(*, q, k, kv_cache, qo_indptr, kv_indptr, kv_indices, softmax_scale):
    tokens, num_heads, _ = q.shape
    rank = 512
    q_bounds, kv_bounds = qo_indptr.tolist(), kv_indptr.tolist()
    out = torch.empty(tokens, num_heads, rank, dtype=torch.float64, device=q.device)
    for r in range(len(q_bounds) - 1):
        lo, hi = q_bounds[r], q_bounds[r + 1]
        past = _rows(kv_cache, kv_indices[kv_bounds[r]:kv_bounds[r + 1]]).double()
        keys = torch.cat([past, k[lo:hi].double()])  # [prefix + fresh, 576]
        values = keys[:, :rank]
        cached = past.shape[0]
        # Fresh token j sees the whole prefix and the request's fresh tokens 0..j.
        for start in range(lo, hi, 512):
            stop = min(start + 512, hi)
            scores = torch.einsum("qhd,kd->hqk", q[start:stop].double(), keys) * float(softmax_scale)
            own = torch.arange(start - lo, stop - lo, device=q.device)[:, None] + cached
            scores.masked_fill_(torch.arange(keys.shape[0], device=q.device)[None, :] > own, float("-inf"))
            out[start:stop] = torch.einsum("hqk,kd->qhd", torch.softmax(scores, dim=-1), values)
    return out
