"""High-precision attention-residual aggregation reference (float64), used only for correctness."""
import torch


def reference(*, prefix_sum, addend, bank, score_weight, output_weight, n_valid, has_addend, write_bank, eps):
    # The materialized prefix is stored as bfloat16 and must match bit for bit: the float32 sum of two
    # bfloat16 values, rounded once.
    prefix = (prefix_sum.float() + addend.float()).to(prefix_sum.dtype) if has_addend else prefix_sum.clone()
    rows = torch.cat([bank[:, :n_valid].double(), prefix.double()[:, None]], 1)  # [T, n + 1, H]
    normed = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + float(eps))
    probs = torch.softmax((normed * score_weight.double()).sum(-1), -1)
    mixed = (probs[..., None] * rows).sum(1)
    out = mixed * torch.rsqrt(mixed.pow(2).mean(-1, keepdim=True) + float(eps)) * output_weight.double()
    bank = bank.double()
    if write_bank:
        bank[:, n_valid] = prefix.double()
    return {"out": out, "prefix_sum": prefix.double(), "bank": bank}
