"""Generator for the request layout of a Kimi-K3 chunked-prefill MLA batch."""
import torch


def make_inputs(case, inputs, generator, device):
    a = case["axes"]
    tokens, requests, prefix, pool = a["tokens"], a["requests"], a["prefix"], a["pool"]
    if requests > tokens:
        raise ValueError(f"{requests} requests need at least as many fresh tokens, got {tokens}")
    if requests * prefix > pool:
        raise ValueError(f"{requests} requests * {prefix} cached tokens exceed the {pool}-token cache")
    # The fresh tokens are split as evenly as possible, the first tokens % requests one longer.
    base, extra = divmod(tokens, requests)
    lengths = torch.tensor([base + (i < extra) for i in range(requests)], dtype=torch.int64)
    qo_indptr = torch.zeros(requests + 1, dtype=torch.int32)
    qo_indptr[1:] = torch.cumsum(lengths, 0).to(torch.int32)
    kv_indptr = torch.arange(requests + 1, dtype=torch.int32) * prefix
    # Row 0 is SGLang's padding slot; each request's prefix sits in scattered rows 1..pool.
    kv_indices = (torch.randperm(pool, generator=generator, device=device)[:requests * prefix] + 1).to(torch.int64)
    return {"qo_indptr": qo_indptr.to(device), "kv_indptr": kv_indptr.to(device), "kv_indices": kv_indices}
