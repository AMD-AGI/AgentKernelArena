"""An FP8 token pool and the ragged page lists of one decode batch.

As in SGLang's AITER attention backend, the cache is a token pool ``[slots, kv_heads, head_size]`` and
each sequence's tokens are listed in CSR form: the slots of sequence ``s`` are
``kv_indices[kv_indptr[s]:kv_indptr[s + 1]]``, in token order. The pool is handed out in allocation
pages of PAGE slots (32 slots per allocation page; page 0 is the padding page) and a sequence's tokens fill whole
pages. Pages are dealt in random order, as in a pool that requests have been taking pages from and
returning them to, so a sequence's slots are not one contiguous run.

SGLang's backend passes unit FP8 scales. Here each of k_scale and v_scale is 0.5 or 2, and the cache
holds the keys and values divided by its scale, so a kernel that ignores a scale fails. The kernel's
work does not depend on the scale values.
"""
import torch

PAGE = 32


def decode_lengths(num_seqs, longest):
    """Context lengths above a quarter of `longest` and up to all of it, spread deterministically."""
    span = longest - longest // 4
    return [longest - (i * 2654435761) % span for i in range(num_seqs)]


def fill_cache(key_cache, value_cache, k_scale, v_scale, generator):
    """Keys standard normal (clipped to +-3); values correlated with the keys, so a query's best
    matching tokens carry similar values and the outputs do not average out to zero. The cache stores
    them divided
    by its scale."""
    for start in range(0, key_cache.shape[0], 1 << 18):
        rows = slice(start, min(key_cache.shape[0], start + (1 << 18)))
        shape = key_cache[rows].shape
        keys = torch.randn(shape, generator=generator, device=key_cache.device)
        noise = torch.randn(shape, generator=generator, device=key_cache.device)
        key_cache[rows] = (keys.clamp(-3, 3) / k_scale).to(key_cache.dtype)
        value_cache[rows] = ((0.75 * keys + 0.5 * noise).clamp(-3, 3) / v_scale).to(value_cache.dtype)


def paged(lengths, num_slots, capacity, generator):
    """kv_indptr and kv_indices (padded with 0 to `capacity` entries): each sequence takes whole pages,
    dealt from a random order of the pool's pages (page 0 is never used)."""
    device = lengths.device
    pages = (lengths + PAGE - 1) // PAGE
    first_page = pages.cumsum(0) - pages
    kv_indptr = torch.zeros(lengths.numel() + 1, dtype=torch.int64, device=device)
    kv_indptr[1:] = lengths.cumsum(0)
    order = torch.randperm(num_slots // PAGE - 1, generator=generator, device=device) + 1
    sequence = torch.repeat_interleave(torch.arange(lengths.numel(), device=device), lengths)
    offset = torch.arange(int(kv_indptr[-1]), device=device) - kv_indptr[sequence]
    slots = order[first_page[sequence] + offset // PAGE] * PAGE + offset % PAGE
    kv_indices = torch.zeros(capacity, dtype=torch.int32, device=device)
    kv_indices[:slots.numel()] = slots.to(torch.int32)
    return kv_indptr.to(torch.int32), kv_indices


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    pool = (axes["num_slots"], axes["num_kv_heads"], axes["head_size"])
    scales = 2.0 ** (2 * torch.randint(0, 2, (2,), generator=generator, device=device) - 1).float()
    k_scale, v_scale = scales[:1].clone(), scales[1:].clone()
    key_cache = torch.empty(pool, device=device, dtype=torch.float8_e4m3fn)
    value_cache = torch.empty(pool, device=device, dtype=torch.float8_e4m3fn)
    fill_cache(key_cache, value_cache, k_scale, v_scale, generator)
    lengths = torch.tensor(decode_lengths(axes["num_seqs"], axes["max_seq_len"]), device=device)
    # The same set of lengths in every draw (the same work), in a random order.
    lengths = lengths[torch.randperm(lengths.numel(), generator=generator, device=device)]
    kv_indptr, kv_indices = paged(lengths, axes["num_slots"], axes["num_indices"], generator)
    return {"key_cache": key_cache, "value_cache": value_cache, "kv_indptr": kv_indptr,
            "kv_indices": kv_indices, "k_scale": k_scale, "v_scale": v_scale}
