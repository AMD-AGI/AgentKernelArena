"""High-precision MLA decode reference (float64), used only for correctness."""
import torch


def _rows(cache, index):
    """cache[index]; CPU torch cannot index FP8 tensors, so the rows' bytes are gathered instead."""
    return cache.view(torch.uint8)[index].view(cache.dtype)


def reference(*, q, kv_cache, kv_indptr, kv_indices, num_kv_splits, softmax_scale):
    batch, num_heads, _ = q.shape
    rank = 512
    bounds = kv_indptr.tolist()
    out = torch.empty(batch, num_heads, rank, dtype=torch.float64, device=q.device)
    for b in range(batch):
        kv = _rows(kv_cache, kv_indices[bounds[b]:bounds[b + 1]]).double()
        scores = (q[b].double() @ kv.T) * float(softmax_scale)
        out[b] = torch.softmax(scores, dim=-1) @ kv[:, :rank]
    return out
