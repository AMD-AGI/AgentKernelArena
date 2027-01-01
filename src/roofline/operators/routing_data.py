"""Routed weights counted from the generated routing: only experts or groups that receive rows are read."""
from __future__ import annotations

from typing import Any

from ..generated import register_data_model
from ..interface import CaseShapes
from . import Estimate, model_for
from .gemm import add_product, mm
from .moe import _expert_bytes, is_off_rank


def _with_used_experts(operator: str, experts_axis: str, used):
    static = model_for(operator)

    def estimate(shapes: CaseShapes, inputs: dict[str, Any]) -> Estimate:
        result = static.estimate(shapes)  # FLOPs do not depend on the routing
        experts = shapes.symbols[experts_axis]
        count = used(inputs)
        total = 0
        for tensor in shapes.inputs:
            if tensor.role == "weight" and tensor.shape and tensor.shape[0] == experts:
                total += tensor.nbytes // experts * count
            elif not (tensor.mutable or tensor.role == "state" or tensor.maybe_padded):
                total += tensor.nbytes
        result.bytes_override = total + sum(t.nbytes for t in shapes.outputs)
        result.notes = [n for n in result.notes if not n.startswith("bytes:")]
        result.notes.append(f"data_dependent: {count} of {experts} experts or groups receive rows")
        return result
    return estimate


def _routed_pairs(backward: bool, w1: str = "w13", w2: str = "w2", w1_rows_axis: int = 1, w2_inner_axis: int = 2):
    """Only pairs routed to one of the task's experts (id < num_experts) run the two products, and only the experts
    that receive one are read: fused_moe_zero_experts, whose zero expert's pair is the token's hidden state, weighted,
    and fused_moe, fused_moe_clamped, fused_moe_backward, fused_moe_clamped_backward and
    fused_moe_biased_clamped_swiglu_backward, whose expert-parallel scenarios mark a slot routed to another rank with
    the id num_experts. The backward counts fused_moe_backward's products for those pairs: the gate/up product
    recomputed with its input and weight gradients, and the down product's input and weight gradients. ``w1`` has its
    gate/up rows on ``w1_rows_axis`` and ``w2`` its intermediate width on ``w2_inner_axis`` (GPT-OSS stores both
    input-major)."""
    def estimate(shapes: CaseShapes, inputs: dict[str, Any]) -> Estimate:
        experts, hidden = shapes.symbols["num_experts"], shapes.symbols["hidden_size"]
        routed = [v for v in _flat(inputs["topk_ids"].tolist()) if 0 <= int(v) < experts]
        pairs, used = len(routed), len({int(v) for v in routed})
        result = Estimate(notes=[f"data_dependent: {pairs} routed pairs, {used} of {experts} experts receive rows"])
        first, second = shapes.tensor(w1), shapes.tensor(w2)
        stage1 = 2 * pairs * first.shape[w1_rows_axis] * hidden
        stage2 = 2 * pairs * hidden * second.shape[w2_inner_axis]
        if backward:
            add_product(shapes, result, mm("1", "1", "1", "hidden_states", w1), 3 * stage1)
            add_product(shapes, result, mm("1", "1", "1", "grad_out", w2), 2 * stage2)
        else:
            add_product(shapes, result, mm("1", "1", "1", "hidden_states", w1), stage1)
            add_product(shapes, result, mm("1", "1", "1", "hidden_states", w2), stage2)
        result.bytes_override = _expert_bytes(shapes, experts, used)
        return result
    return estimate


def _off_rank_aware(operator: str, on_rank=None):
    """A scenario of one expert-parallel rank (moe.is_off_rank: its topk_ids declare an empty_id) counts its on-rank
    pairs; any other counts every pair and reads the experts that receive one."""
    every_pair = _with_used_experts(operator, "num_experts", _distinct_ids("topk_ids"))
    on_rank = on_rank or _routed_pairs(False)

    def estimate(shapes: CaseShapes, inputs: dict[str, Any]) -> Estimate:
        return (on_rank if is_off_rank(shapes) else every_pair)(shapes, inputs)
    return estimate


def _distinct_ids(name: str):
    return lambda inputs: len({int(v) for v in _flat(inputs[name].tolist()) if int(v) >= 0})


def _nonempty(name: str):
    return lambda inputs: sum(1 for v in inputs[name].tolist() if int(v) > 0)


def _nonempty_spans(name: str):
    """Groups with at least one row, from cumulative row offsets."""
    def count(inputs):
        offsets = [int(v) for v in inputs[name].tolist()]
        return sum(1 for start, end in zip(offsets, offsets[1:]) if end > start)
    return count


def _flat(values):
    for value in values:
        if isinstance(value, list):
            yield from _flat(value)
        else:
            yield value


register_data_model("grouped_gemm", "routing_data/grouped_gemm@v1",
                    _with_used_experts("grouped_gemm", "num_groups", _nonempty("group_sizes")))
register_data_model("jagged_dense_bmm_broadcast_add", "routing_data/jagged_dense_bmm_broadcast_add@v1",
                    _with_used_experts("jagged_dense_bmm_broadcast_add", "n_groups", _nonempty_spans("seq_offsets")))
register_data_model("fused_moe", "routing_data/fused_moe@v2", _off_rank_aware("fused_moe"))
register_data_model("fused_moe_clamped", "routing_data/fused_moe_clamped@v1", _off_rank_aware("fused_moe_clamped"))
register_data_model("fused_moe_biased_clamped_swiglu_backward",
                    "routing_data/fused_moe_biased_clamped_swiglu_backward@v2",
                    _off_rank_aware("fused_moe_biased_clamped_swiglu_backward",
                                    _routed_pairs(True, "gate_up_proj", "down_proj", w1_rows_axis=2, w2_inner_axis=1)))
for _operator in ("fused_moe_tkw1", "fused_moe_mxfp8", "fused_moe_fp8_blockscale", "fused_moe_mxfp4",
                  "fused_moe_a16w4", "fused_moe_a8w4", "fused_moe_wna16", "fused_moe_mxfp4_gemm",
                  "fused_moe_biased_clamped_swiglu"):
    register_data_model(_operator, f"routing_data/{_operator}@v1",
                        _with_used_experts(_operator, "num_experts", _distinct_ids("topk_ids")))
register_data_model("fused_moe_backward", "routing_data/fused_moe_backward@v1", _routed_pairs(True))
register_data_model("fused_moe_clamped_backward", "routing_data/fused_moe_clamped_backward@v1", _routed_pairs(True))
register_data_model("fused_moe_zero_experts", "routing_data/fused_moe_zero_experts@v1", _routed_pairs(False))
register_data_model("fused_moe_zero_experts_backward", "routing_data/fused_moe_zero_experts_backward@v1",
                    _routed_pairs(True))
