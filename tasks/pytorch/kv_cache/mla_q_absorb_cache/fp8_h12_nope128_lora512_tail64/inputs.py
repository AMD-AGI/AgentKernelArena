"""Distinct cache slots for the batch's tokens."""
import torch


def make_inputs(case, inputs, generator, device):
    tokens, slots = case["axes"]["tokens"], case["axes"]["cache_slots"]
    if tokens >= slots:
        raise ValueError(f"{tokens} tokens need as many distinct cache slots; the cache has {slots - 1}")
    slots = torch.randperm(slots - 1, generator=generator, device=device)[:tokens] + 1
    return {"cache_locations": slots.to(torch.int64)}
