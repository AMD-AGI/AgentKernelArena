"""Packed prefill sequences of the Qwen3-Next GDN prefill task and their state-pool slots."""
import torch


def prefill_lengths(tokens, sequences):
    """Ragged but deterministic lengths summing to `tokens`: sequence i weighs 1 + (7 i) % 5."""
    weights = [1 + (7 * i) % 5 for i in range(sequences)]
    out = [tokens * w // sum(weights) for w in weights]
    out[-1] += tokens - sum(out)
    return out


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    lengths = prefill_lengths(axes["tokens"], axes["sequences"])
    if min(lengths) < 1 or max(lengths) != case["scalars"]["max_seq_len"]:
        raise ValueError(f"case {case['id']}: lengths {lengths} do not match max_seq_len")
    count = len(lengths)
    query_start_loc = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    slots = torch.randperm(axes["pool_slots"], generator=generator, device=device)[:count].to(torch.int32)
    # Every other sequence continues a cached prefix (chunked prefill); the rest start fresh.
    has_initial_state = torch.arange(count, device=device) % 2 == 0
    shape = (axes["pool_slots"], axes["num_heads"], axes["head_dim"], axes["head_dim"])
    ssm_state = 0.1 * torch.randn(shape, generator=generator, device=device)
    # A fresh sequence's slot holds zeros, as the pool hands it out.
    ssm_state[slots[~has_initial_state].long()] = 0
    return {"ssm_state": ssm_state, "query_start_loc": query_start_loc.to(device), "cache_indices": slots,
            "has_initial_state": has_initial_state}
