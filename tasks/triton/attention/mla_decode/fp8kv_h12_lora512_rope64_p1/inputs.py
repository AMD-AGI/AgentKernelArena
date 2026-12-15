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


# At softmax_scale >= 1 the logits pass the float32 exp range (88.7), and the baseline's FP8
# query rounding (a logit error of about softmax_scale) decides near-ties between random tokens
# wrongly, so a random multi-token context is no accuracy anchor there. For those cases every
# multi-token context is made decisive: its tokens are exchanged for unused cache rows, chosen
# one by one so that for every head the largest logit leads the second largest by more than this
# margin, and are then put in random order. The result is the leading token's latent row
# exactly, whichever implementation computes it.
DECISIVE_MARGIN = 100.0
DECISIVE_CANDIDATES = 4096  # unused cache rows examined per sequence
DECISIVE_MAX_CTX = 1024


def _rows(cache, index):
    """cache[index]; CPU torch cannot index FP8 tensors, so the rows' bytes are gathered instead."""
    return cache.view(torch.uint8)[index].view(cache.dtype)


def _make_decisive(inputs, lens, indptr, indices, generator):
    multi = (lens > 1).nonzero().flatten().tolist()
    if not multi:
        return indices
    longest = int(lens.max())
    spare = int(indptr[-1])  # indices from here on are not read by the batch
    candidates = min(DECISIVE_CANDIDATES, (indices.numel() - spare) // len(multi))
    if longest > DECISIVE_MAX_CTX:
        raise ValueError(f"softmax_scale >= 1 needs contexts of at most {DECISIVE_MAX_CTX} tokens")
    if candidates < 2 * longest:
        raise ValueError(f"softmax_scale >= 1 needs {2 * longest} unused cache rows per multi-token "
                         f"sequence, and {candidates} are left")
    q = inputs["q"].float()
    cache = inputs["kv_cache"]
    scale = float(inputs["softmax_scale"])
    for seq in multi:
        start, length = int(indptr[seq]), int(lens[seq])
        heads = q[seq].T
        logits = scale * (_rows(cache, indices[spare:spare + candidates]).float() @ heads)
        top = scale * (_rows(cache, indices[start:start + 1]).float() @ heads)[0]
        free = torch.ones(candidates, dtype=torch.bool, device=indices.device)
        for position in range(start + 1, start + length):
            # A row is acceptable if no head's logit comes within the margin of that head's leader;
            # if no free row is, the one that comes closest to it is taken.
            margin = (logits - top).abs().amin(dim=1).masked_fill(~free, -1.0)
            above = (margin > DECISIVE_MARGIN).nonzero().flatten()
            pick = int(above[0] if above.numel() else margin.argmax())
            free[pick] = False
            top = torch.maximum(top, logits[pick])
            replaced = indices[position].clone()
            indices[position] = indices[spare + pick]
            indices[spare + pick] = replaced
        order = torch.randperm(length, generator=generator, device=indices.device)
        indices[start:start + length] = indices[start:start + length][order]
        spare += candidates
    return indices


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
    if float(inputs["softmax_scale"]) >= 1.0:
        indices = _make_decisive(inputs, lens, indptr, indices, generator)
    return {"kv_indptr": indptr, "kv_indices": indices,
            "num_kv_splits": _num_kv_splits(lens, a["num_heads"], 1)}
