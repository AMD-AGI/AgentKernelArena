"""Routed mixture-of-experts layers (Tier 3 work, bounded without the routing data).

Every generator of these tasks routes each token to ``top_k`` distinct experts (``topk`` over the
router logits), so whatever the routing:

- FLOPs: ``n_tokens * top_k`` token-expert pairs each run stage 1 (``rows(w1) x hidden``) and
  stage 2 (``hidden x intermediate``): ``2 * T * k * (rows(w1) * H + H * I)``.
- Bytes: hidden states, routing ids and weights and the output are touched whole; at least
  ``top_k`` distinct experts are used, so at least ``top_k`` experts' slices of every
  per-expert weight tensor are read. Other experts may be skipped entirely.

Weights stored input-major (``fused_moe_biased_clamped_swiglu``, GPT-OSS's ``gate_up_proj`` [E, H, 2I]) take
``rows(w1)`` from their last axis. Per-expert biases are per-expert weights like the matrices; adding them is an
epilogue and costs no FLOPs. ``fused_moe_clamped`` (DeepSeek-V4's experts: ``fused_moe``'s weights, with gate and up
clamped before the SiLU and the product) counts ``fused_moe``'s products; the clamps are elementwise.

Each stage is charged at the peak of its lowest-precision operand, the faster peak. Where the
operator quantizes its activations before the products (MXFP4, MXFP8 or fp8, as the task
description states), the model gives the activations' bits after that quantization.

The backward (``fused_moe_backward``, given the forward's inputs and ``grad_out``) recomputes stage 1
(gate and up enter every gradient elementwise) and takes the input and weight gradients of both
stages: ``2 * T * k * (3 * rows(w1) * H + 2 * H * I)``. Stage 2's forward product is left out: the
routing weights' gradient is ``grad_out[t] @ w2[e] . a``, the dot product of a gradient every
implementation forms with the activation. Its bytes are the forward's, with the gradients of all
experts' weights written whole (zero for experts without rows). The GPT-OSS backward
(``fused_moe_biased_clamped_swiglu_backward``, input-major weights) counts the same products: its routing
weights' gradient adds ``grad_out[t] . down_proj_bias[e]``, and its bias gradients are row sums. DeepSeek-V4's
backward (``fused_moe_clamped_backward``, ``fused_moe_backward``'s interface with gate and up clamped before the SiLU
and the product) counts ``fused_moe_backward``'s products: the clamps and their masks are elementwise.

A ``fused_moe``, ``fused_moe_clamped``, ``fused_moe_backward``, ``fused_moe_clamped_backward`` or
``fused_moe_biased_clamped_swiglu_backward`` scenario of one expert-parallel rank takes the rank's local routing: a slot whose expert is on another rank has the id ``num_experts``,
which its ``topk_ids`` declare as their ``empty_id``, and is no pair of the rank. Without the routing any slot may be
off-rank, so only the activations, routing and output (for the backward, the output gradient and the gradients of all
experts' weights, written whole) are counted; the routing-data model counts the on-rank pairs. Other operators, and
scenarios whose ``topk_ids`` declare no ``empty_id``, take every slot as a pair.

``fused_moe_zero_experts`` (LongCat-Flash) adds zero-computation experts, ids ``num_experts`` and up,
whose output is the token's own hidden state: a pair routed to one needs no product and no weights.
Any pair may be routed to one, so without the routing nothing is counted but the activations,
routing and output; the routing-data model counts the routed experts' pairs and weights. Its backward
(``fused_moe_zero_experts_backward``) counts ``fused_moe_backward``'s products for the routed experts'
pairs only; a zero expert's pair adds ``topk_weights * grad_out`` to its token's gradient and a dot
product to the routing weight's, elementwise work. Without the routing it counts the activations,
routing, output gradient and the gradients of all experts' weights, written whole.
"""
from __future__ import annotations

from ..interface import CaseShapes, Tensor
from . import Estimate, OperatorModel, register
from .attention import _first
from .gemm import add_product, mm


def _expert_bytes(shapes: CaseShapes, experts: int, used: int) -> int:
    """Per-expert weights for ``used`` experts, other unpadded inputs whole, outputs whole. A per-expert weight is a
    weight declared with ``num_experts`` as its first axis; a tensor whose first extent merely equals the expert count
    (the routing weights when num_tokens == num_experts) is not one."""
    total = 0
    for tensor in shapes.inputs:
        if tensor.role == "weight" and tensor.expressions and tensor.expressions[0] == "num_experts":
            total += tensor.nbytes // experts * used
        elif not (tensor.mutable or tensor.role == "state" or tensor.maybe_padded):
            total += tensor.nbytes
    return total + sum(t.nbytes for t in shapes.outputs)


def _logical_rows(tensor: Tensor, axis: int = 1) -> int:
    return tensor.shape[axis]


# The operators with expert-parallel scenarios: one rank's local routing, whose topk_ids declare the off-rank id
# num_experts as their empty_id.
OFF_RANK_OPERATORS = ("fused_moe", "fused_moe_clamped", "fused_moe_backward", "fused_moe_clamped_backward",
                      "fused_moe_biased_clamped_swiglu_backward")


def is_off_rank(shapes: CaseShapes) -> bool:
    """Whether the case is one expert-parallel rank's local routing: an operator of OFF_RANK_OPERATORS whose topk_ids
    declare num_experts, the id of a slot routed to another rank, as their empty_id."""
    if shapes.operator not in OFF_RANK_OPERATORS:
        return False
    ids = next((t for t in shapes.inputs if t.name == "topk_ids"), None)
    return ids is not None and ids.empty_id is not None and ids.empty_id == shapes.symbols["num_experts"]


def _off_rank(shapes: CaseShapes) -> Estimate:
    """One expert-parallel rank's local routing: any slot may be off-rank, so no product and no expert's weights."""
    result = Estimate(notes=["routed_pairs_data_dependent: off-rank slots", "bytes: no expert's weights"])
    result.bytes_override = _expert_bytes(shapes, shapes.symbols["num_experts"], 0)
    return result


def two_stage(w1: str, w2: str, *, w1_rows_axis: int = 1, **bits: int):
    def estimate(shapes: CaseShapes) -> Estimate:
        if is_off_rank(shapes):
            return _off_rank(shapes)
        tokens = _first(shapes, "num_tokens", "n_tokens")
        top_k = _first(shapes, "top_k", "topk")
        hidden = shapes.symbols["hidden_size"]
        inter = _first(shapes, "intermediate_size", "inter_size")
        experts = shapes.symbols["num_experts"]
        pairs = tokens * top_k
        result = Estimate(notes=["routed_pairs_fixed_by_axes"])
        stage1 = 2 * pairs * _logical_rows(shapes.tensor(w1), w1_rows_axis) * hidden
        add_product(shapes, result, mm("1", "1", "1", "hidden_states", w1, **bits), stage1)
        add_product(shapes, result, mm("1", "1", "1", "hidden_states", w2, **bits), 2 * pairs * hidden * inter)
        result.bytes_override = _expert_bytes(shapes, experts, min(top_k, experts))
        result.notes.append("bytes: top_k experts' weights")
        return result
    return estimate


def two_stage_backward(w1: str, w2: str, *, w1_rows_axis: int = 1):
    def estimate(shapes: CaseShapes) -> Estimate:
        if is_off_rank(shapes):
            return _off_rank(shapes)
        tokens, top_k = shapes.symbols["num_tokens"], shapes.symbols["top_k"]
        hidden, inter = shapes.symbols["hidden_size"], shapes.symbols["intermediate_size"]
        experts = shapes.symbols["num_experts"]
        pairs = tokens * top_k
        result = Estimate(notes=["routed_pairs_fixed_by_axes"])
        stage1 = 2 * pairs * _logical_rows(shapes.tensor(w1), w1_rows_axis) * hidden
        # stage 1 recomputed, then its input and weight gradients
        add_product(shapes, result, mm("1", "1", "1", "hidden_states", w1), 3 * stage1)
        # stage 2's input and weight gradients
        add_product(shapes, result, mm("1", "1", "1", "grad_out", w2), 2 * 2 * pairs * hidden * inter)
        result.bytes_override = _expert_bytes(shapes, experts, min(top_k, experts))
        result.notes.append("bytes: top_k experts' weights")
        return result
    return estimate


def zero_experts(shapes: CaseShapes) -> Estimate:
    """fused_moe_zero_experts and its backward without the routing: every pair may be a zero expert's (no product,
    no weights read)."""
    result = Estimate(notes=["routed_pairs_data_dependent", "bytes: no expert's weights"])
    result.bytes_override = _expert_bytes(shapes, shapes.symbols["num_experts"], 0)
    return result


def single_stage(shapes: CaseShapes) -> Estimate:
    """fused_moe_mxfp4_gemm: one routed GEMM, a[T, H] against b[e, I, H] for each of the T * k pairs."""
    tokens, top_k = shapes.symbols["n_tokens"], shapes.symbols["topk"]
    hidden, inter, experts = (shapes.symbols[n] for n in ("hidden_size", "intermediate_size", "num_experts"))
    result = Estimate(notes=["routed_pairs_fixed_by_axes", "bytes: top_k experts' weights"])
    add_product(shapes, result, mm("1", "1", "1", "a", "b"), 2 * tokens * top_k * inter * hidden)
    result.bytes_override = _expert_bytes(shapes, experts, min(top_k, experts))
    return result


MODELS = {
    "fused_moe": two_stage("w13", "w2"),
    "fused_moe_tkw1": two_stage("w13", "w2"),
    "fused_moe_mxfp8": two_stage("w13", "w2", hidden_states=8),           # tokens quantized to MXFP8
    "fused_moe_fp8_blockscale": two_stage("w1", "w2", hidden_states=8),   # tokens quantized to fp8
    "fused_moe_mxfp4": two_stage("w1", "w2", hidden_states=4),            # tokens quantized to MXFP4
    "fused_moe_a16w4": two_stage("w1", "w2"),                             # bfloat16 tokens, not quantized
    # fp8 / MXFP8 tokens against MXFP4 weights. TraceLens's class for this kernel charges the FP4 matrix
    # peak; nothing shows the product needs the slower 8-bit rate, so the faster peak is used.
    "fused_moe_a8w4": two_stage("w1", "w2", hidden_states=4),
    "fused_moe_wna16": two_stage("w13_qweight", "w2_qweight", w13_qweight=4, w2_qweight=4),
    "fused_moe_mxfp4_gemm": single_stage,
    "fused_moe_backward": two_stage_backward("w13", "w2"),
    "fused_moe_clamped": two_stage("w13", "w2"),
    "fused_moe_clamped_backward": two_stage_backward("w13", "w2"),
    "fused_moe_biased_clamped_swiglu": two_stage("gate_up_proj", "down_proj", w1_rows_axis=2),  # [E, H, 2I]
    "fused_moe_biased_clamped_swiglu_backward": two_stage_backward("gate_up_proj", "down_proj", w1_rows_axis=2),
    "fused_moe_zero_experts": zero_experts,
    "fused_moe_zero_experts_backward": zero_experts,
}
for _name, _function in MODELS.items():
    register(_name, OperatorModel(f"moe/{_name}", 1, _function))
