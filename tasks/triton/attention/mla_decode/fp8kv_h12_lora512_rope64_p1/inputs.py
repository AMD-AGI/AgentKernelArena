"""Generator for the ragged KV index structure of a Kimi-K3 MLA decode batch."""
import torch

# SGLang's Triton backend for MLA on MI355X: 256 compute units, and a split cap of
# max(8, min(next_pow2(256), next_pow2(cdiv(1048576, 32)))) = 256.
MAX_KV_SPLITS = 256
DEVICE_CORE_COUNT = 256


def _cdiv(a, b):
    return -(-a // b)


def _num_kv_splits(lens, n_heads, n_kv_heads):
    """get_num_kv_splits_triton with num_group 1, in the same float32 arithmetic."""
    max_len = int(lens.max())
    min_len = int(lens.min())
    if max_len * 8 < min_len * 10:
        min_len = max_len
    splits_1 = min(_cdiv(max_len, min_len), MAX_KV_SPLITS)
    chunk_1 = _cdiv(max_len, splits_1)
    ext = torch.tensor(max_len, dtype=torch.float32) / 64.0
    cores = int((DEVICE_CORE_COUNT * torch.clamp(torch.log2(ext), min=1.0)).to(torch.int32))
    group = n_heads // n_kv_heads
    block_h = min(16, group) if group > 1 else 16
    grid = lens.numel() * (n_heads if group == 1 else _cdiv(n_heads, block_h))
    splits_2 = min(_cdiv(cores, grid), MAX_KV_SPLITS)
    chunk_2 = _cdiv(max_len, splits_2)
    return torch.maximum(-(-lens // chunk_1), -(-lens // chunk_2)).to(torch.int32)


def make_inputs(case, inputs, generator, device):
    a = case["axes"]
    batch, ctx, pool = a["batch"], a["ctx"], a["pool"]
    if batch * ctx > pool:
        raise ValueError(f"batch {batch} * ctx {ctx} exceeds the {pool}-token cache")
    low = max(1, ctx // 2)
    lens = torch.randint(low, ctx + 1, (batch,), generator=generator, device=device, dtype=torch.int64)
    lens[0] = ctx  # the longest sequence defines ctx
    indptr = torch.zeros(batch + 1, dtype=torch.int32, device=device)
    indptr[1:] = torch.cumsum(lens, 0).to(torch.int32)
    # Row 0 is SGLang's padding slot; the tokens sit in scattered rows 1..pool and only the
    # first indptr[-1] indices are read.
    indices = (torch.randperm(pool, generator=generator, device=device) + 1).to(torch.int64)
    return {"kv_indptr": indptr, "kv_indices": indices,
            "num_kv_splits": _num_kv_splits(lens, a["num_heads"], 1)}
