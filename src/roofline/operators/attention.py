"""Attention with shapes fixed by the case (Tier 2).

Per (query, key) pair a head needs QKᵀ (2*d FLOPs) and PV (2*d FLOPs) in the forward pass;
masked pairs need neither. Counts:

- Causality is not an axis of the task contract (some references fix it with a module constant).
  A scenario whose description says "non-causal" counts every pair ``S^2``; every other scenario
  of a causal-capable operator counts the causal pairs ``S(S+1)/2``.
- Varlen batches: with ``T`` tokens split into ``b`` sequences the causal pairs
  ``sum L_i(L_i+1)/2`` are smallest when the lengths are equal, ``T^2/(2b) + T/2``.
- The backward pass needs five products per pair: recomputing QKᵀ (P is not an input),
  dV = Pᵀ dO, dP = dO Vᵀ, dQ = dS K and dK = dSᵀ Q.
- Softmax, scaling and masking are vector work and ignored.
"""
from __future__ import annotations

from ..bytes_model import G2_UNCOUNTED_ROLES, generic_bytes
from ..interface import CaseShapes
from . import Estimate, OperatorModel, register
from .gemm import add_product, mm

CAUSAL_NOTE = "causal_pairs_counted"
DENSE_WEIGHTS_NOTE = "bytes: dense projection weights counted whole"
CSA_PROJECTION_WEIGHTS = ("q_a_proj_weight", "q_b_proj_weight", "kv_proj_weight", "o_a_proj_weight", "o_b_proj_weight")


def count_dense_weights(shapes: CaseShapes, estimate: Estimate, names: tuple[str, ...]) -> None:
    """Bytes: the generic rule's count plus the named weights, whole. An index input selects rule G2, which counts
    no weight because a routed or paged one may be read in part; the calling model's docstring says why every
    implementation reads each of these whole. Weights absent from the task, or already counted (rule G1), are
    skipped."""
    counted = generic_bytes(shapes)
    extra = 0
    if counted.rule == "G2":
        extra = sum(t.nbytes for t in shapes.inputs
                    if t.name in names and not t.maybe_padded and (t.mutable or t.role in G2_UNCOUNTED_ROLES))
    estimate.bytes_override = counted.bytes + extra
    estimate.notes.append(DENSE_WEIGHTS_NOTE)


def causal_pairs(length: int) -> int:
    return length * (length + 1) // 2


def is_non_causal(shapes: CaseShapes) -> bool:
    return "non-causal" in shapes.description


def self_attention_pairs(shapes: CaseShapes, length: int) -> tuple[int, str]:
    """(query, key) pairs of one sequence attending to itself, and the note that says which count."""
    if is_non_causal(shapes):
        return length * length, "all_pairs_counted: non-causal scenario"
    return causal_pairs(length), CAUSAL_NOTE


def no_sliding_window(shapes: CaseShapes) -> None:
    """For a model that counts full or causal pairs: a ``sliding_window`` axis would make its floor exceed the true
    bound, so such a scenario raises until its operator's model counts the window's pairs."""
    if "sliding_window" in shapes.symbols:
        raise ValueError(f"{shapes.task_id}: the {shapes.operator} model counts full or causal pairs and does not "
                         "support a sliding_window axis")


def window_pairs(length: int, window_left: int) -> int:
    """Pairs (i, j) with i - window_left <= j <= i, 0 <= j, i < length."""
    full = min(length, window_left + 1)
    return causal_pairs(full) + (length - full) * (window_left + 1)


def bidirectional_window_pairs(length: int, radius: int) -> int:
    """Pairs (i, j) with |i - j| <= radius, 0 <= i, j < length."""
    if length <= radius:
        return length * length
    return length * (2 * radius + 1) - radius * (radius + 1)


def _first(shapes: CaseShapes, *names: str) -> int:
    for name in names:
        if name in shapes.symbols:
            return shapes.symbols[name]
    raise KeyError(f"{shapes.task_id}: none of {names} is an axis")


def _charge(shapes: CaseShapes, estimate: Estimate, flops: int, a: str = "q", b: str = "k|v") -> None:
    add_product(shapes, estimate, mm("1", "1", "1", a, b), flops)


def flash_attention_fwd(shapes: CaseShapes) -> Estimate:
    heads, dim = _first(shapes, "n_heads", "num_heads"), shapes.symbols["head_dim"]
    if "seq_len" in shapes.symbols or "seqlen" in shapes.symbols:
        per_sequence, note = self_attention_pairs(shapes, _first(shapes, "seq_len", "seqlen"))
        estimate = Estimate(notes=[note])
        pairs = shapes.symbols["batch"] * per_sequence
    else:
        tokens, batch = shapes.symbols["n_tokens"], shapes.symbols["batch"]
        estimate = Estimate(notes=[CAUSAL_NOTE, "varlen_equal_split_lower_bound"])
        pairs = tokens * tokens // (2 * batch) + tokens // 2
    _charge(shapes, estimate, 4 * dim * heads * pairs)
    return estimate


def sage_attention_fwd(shapes: CaseShapes) -> Estimate:
    """SageAttention quantizes inside the operator, as its description states: Q and K to int8 (v1) or
    MXFP4 (v2), V to fp8. QKᵀ is charged in the Q/K format and PV in fp8."""
    heads, dim = _first(shapes, "n_heads", "num_heads"), shapes.symbols["head_dim"]
    pairs = shapes.symbols["batch"] * causal_pairs(shapes.symbols["seqlen"])
    qk_key = "matrix_fp4" if "MXFP4" in shapes.description else "matrix_int8"
    estimate = Estimate(notes=[CAUSAL_NOTE, f"in_operator_quantization: qk {qk_key}, pv matrix_fp8"])
    estimate.add_matrix(qk_key, 2 * dim * heads * pairs)
    estimate.add_matrix("matrix_fp8", 2 * dim * heads * pairs)
    return estimate


def sliding_window_attention(shapes: CaseShapes) -> Estimate:
    heads, dim = shapes.symbols["n_heads"], shapes.symbols["head_dim"]
    pairs = shapes.symbols["batch"] * window_pairs(shapes.symbols["seq_len"], int(shapes.scalars["window_left"]))
    estimate = Estimate()
    _charge(shapes, estimate, 4 * dim * heads * pairs)
    return estimate


def gqa_attention_block_sinks(shapes: CaseShapes) -> Estimate:
    """Attention block with sinks per sequence: the q, k and v projections, attention over the (query, key) pairs a
    query sees, the causal pairs within its ``sliding_window`` keys when the scenario has that axis (QKᵀ and PV for
    every query head; key/value heads shared by a group of query heads do not reduce that work), and the output
    projection. The biases, the rotary embedding and the sinks (one more softmax term per row, without a value) are
    vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["sliding_window_pairs_counted"])
        pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1)
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size + 2 * kv_size", "hidden_size", "hidden_states", "q_proj_weight"))
    _charge(shapes, estimate, 4 * dim * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size", "hidden_states", "o_proj_weight"))
    return estimate


def gqa_attention_block(shapes: CaseShapes) -> Estimate:
    """Attention block without query/key norms (Llama) per sequence: the q, k and v projections, attention over the
    causal (query, key) pairs (QKᵀ and PV for every query head; key/value heads shared by a group of query heads do not
    reduce that work), and the output projection. The rotary embedding is vector work. The products are those of
    ``gqa_attention_block_sinks``, which counts the same projections and pairs."""
    return gqa_attention_block_sinks(shapes)


def gqa_attention_block_qkv_norm(shapes: CaseShapes) -> Estimate:
    """Attention block with per-head q, k and v norms (Gemma 4) per sequence: the q, k and v projections, attention
    over the (query, key) pairs a query sees, the causal pairs within its ``sliding_window`` keys when the scenario has
    that axis (QKᵀ and PV for every query head; key/value heads shared by a group of query heads do not reduce that
    work), and the output projection. The norms and the rotary embedding are vector work. The products are those of
    ``gqa_attention_block_sinks``, which counts the same projections and pairs."""
    return gqa_attention_block_sinks(shapes)


def gqa_attention_block_qk_offset_norm(shapes: CaseShapes) -> Estimate:
    """Attention block with per-head q and k norms that scale by 1 + weight (Gemma 3) per sequence: the q, k and v
    projections, attention over the (query, key) pairs a query sees, the causal pairs within its ``sliding_window``
    keys when the scenario has that axis (QKᵀ and PV for every query head; key/value heads shared by a group of query
    heads do not reduce that work), and the output projection. The norms, the softmax scale and the rotary embedding
    are vector work. The products are those of ``gqa_attention_block_sinks``, which counts the same projections and
    pairs."""
    return gqa_attention_block_sinks(shapes)


def gqa_attention_block_qkv_norm_bidirectional(shapes: CaseShapes) -> Estimate:
    """Encoder attention block with per-head q, k and v norms (EmbeddingGemma 2) per sequence: the q, k and v
    projections, attention over the (query, key) pairs a query sees, the pairs at most ``sliding_window`` apart either
    way when the scenario has that axis (the bidirectional window) and otherwise every pair of the sequence when its
    description says non-causal, as an encoder's does (QKᵀ and PV for every query head; key/value heads shared by a
    group of query heads do not reduce that work), and the output projection. The norms and the rotary embedding are
    vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["bidirectional_window_pairs_counted"])
        pairs = bidirectional_window_pairs(length, shapes.symbols["sliding_window"])
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size + 2 * kv_size", "hidden_size", "hidden_states", "q_proj_weight"))
    _charge(shapes, estimate, 4 * dim * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size", "hidden_states", "o_proj_weight"))
    return estimate


def gqa_attention_block_qkv_norm_bidirectional_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the encoder attention block with per-head q, k and v norms (EmbeddingGemma 2) per sequence: the q, k
    and v projections again (the rotated queries and keys and the normalized values enter every attention gradient) and
    their input and weight gradients; over the (query, key) pairs the forward counts (those at most ``sliding_window``
    apart either way when the scenario has that axis, otherwise every pair of a non-causal sequence), QKᵀ and PV again
    (the probabilities enter every attention gradient, and the attention output enters the output projection's weight
    gradient) and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q, for every query head
    (key/value heads shared by a group of query heads do not reduce that work); and the output projection's input and
    weight gradients, not its forward. The norms' and the rotary embedding's gradients and the softmax gradient are
    vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["bidirectional_window_pairs_counted"])
        pairs = bidirectional_window_pairs(length, shapes.symbols["sliding_window"])
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size + 2 * kv_size", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size + 2 * kv_size", "grad_out", "q_proj_weight"))
    add_product(shapes, estimate, mm("q_size + 2 * kv_size", "hidden_size", rows, "grad_out", "hidden_states"))
    _charge(shapes, estimate, 12 * dim * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "q_size", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "q_size", rows, "grad_out", "hidden_states"))
    return estimate


def gqa_attention_block_q_norm_shared_kv(shapes: CaseShapes) -> Estimate:
    """Attention block of a layer that reuses an earlier layer's keys and values (Gemma 3n's KV-shared layers) per
    sequence: the q projection, attention over the (query, key) pairs a query sees, the causal pairs within its
    ``sliding_window`` keys when the scenario has that axis (QKᵀ and PV for every query head; key/value heads shared by
    a group of query heads do not reduce that work), and the output projection. There is no key or value projection:
    the keys and values are inputs. The norm and the rotary embedding are vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["sliding_window_pairs_counted"])
        pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1)
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size", "hidden_size", "hidden_states", "q_proj_weight"))
    _charge(shapes, estimate, 4 * dim * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size", "hidden_states", "o_proj_weight"))
    return estimate


def gqa_attention_block_qk_norm_qkv_bias_partial_rope(shapes: CaseShapes) -> Estimate:
    """Attention block with q, k and v biases, per-head q and k norms and a partial rotary embedding (GLM-4.7) per
    sequence: the q, k and v projections, causal attention (QKᵀ and PV for every query head over its causal pairs;
    key/value heads shared by a group of query heads do not reduce that work), and the output projection. The biases,
    the norms and the rotary embedding are vector work. The products are those of ``gqa_attention_block_sinks``, which
    counts the same projections and pairs."""
    return gqa_attention_block_sinks(shapes)


def gqa_attention_block_qk_full_norm_partial_rope(shapes: CaseShapes) -> Estimate:
    """Attention block with one q norm over all query heads of a token, one k norm over all its key heads and a partial
    rotary embedding (MiniMax-M2) per sequence: the q, k and v projections, causal attention (QKᵀ and PV for every query
    head over its causal pairs; key/value heads shared by a group of query heads do not reduce that work), and the
    output projection. The norms and the rotary embedding are vector work. The products are those of
    ``gqa_attention_block_sinks``, which counts the same projections and pairs."""
    return gqa_attention_block_sinks(shapes)


def gqa_attention_block_qkv_norm_k_eq_v(shapes: CaseShapes) -> Estimate:
    """Attention block with per-head q and k norms whose values are the normalized key projection (Gemma 4's
    attention_k_eq_v layers) per sequence: the q and k projections (there is no value projection), causal attention
    (QKᵀ and PV for every query head over its causal pairs; key/value heads shared by a group of query heads do not
    reduce that work), and the output projection. The norms and the rotary embedding are vector work."""
    no_sliding_window(shapes)
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    pairs, note = self_attention_pairs(shapes, length)
    estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size + kv_size", "hidden_size", "hidden_states", "q_proj_weight"))
    _charge(shapes, estimate, 4 * dim * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size", "hidden_states", "o_proj_weight"))
    return estimate


def gqa_attention_block_sinks_partial_rope_vscale(shapes: CaseShapes) -> Estimate:
    """Attention block with a partial rotary embedding and scaled values per sequence (MiMo-V2-Flash), with sinks in
    the operator that has them: the q, k and v projections, attention over the (query, key) pairs a query sees, the
    causal pairs within its ``sliding_window`` keys when the scenario has that axis (QKᵀ over ``head_dim`` and PV over
    ``v_head_dim`` channels for every query head; key/value heads shared by a group of query heads do not reduce that
    work), and the output projection. The rotary embedding, the value scale and the sinks are vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads = shapes.symbols["num_attention_heads"]
    dim, v_dim = shapes.symbols["head_dim"], shapes.symbols["v_head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["sliding_window_pairs_counted"])
        pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1)
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size + k_size + v_size", "hidden_size", "hidden_states",
                                     "q_proj_weight"))
    _charge(shapes, estimate, 2 * (dim + v_dim) * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "hidden_size", "o_size", "hidden_states", "o_proj_weight"))
    return estimate


def bert_attention_block(shapes: CaseShapes) -> Estimate:
    """BERT-style encoder attention block per sequence: the q, k and v projections, QKᵀ and PV for every head over the
    (query, key) pairs of the sequence (all of them when the description says non-causal, as an encoder's does), and
    the output projection. Merging a head's query and key maps (or value and output maps) would cost hidden_size
    instead of head_dim per pair, so the direct products are counted. The biases, the softmax, the residual add and the
    LayerNorm are vector work."""
    no_sliding_window(shapes)
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    pairs, note = self_attention_pairs(shapes, length)
    estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "3 * hidden_size", "hidden_size", "hidden_states", "query_weight"))
    _charge(shapes, estimate, 4 * dim * heads * batch * pairs, "hidden_states", "query_weight")
    add_product(shapes, estimate, mm(rows, "hidden_size", "hidden_size", "hidden_states", "dense_weight"))
    return estimate


def bert_attention_block_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the BERT-style encoder attention block per sequence: the q, k and v projections again (q and k
    enter every attention gradient, v the probability gradient) and their input and weight gradients; over every
    (query, key) pair the forward counts, QKᵀ and PV again (the probabilities enter every attention gradient, and the
    attention output enters the output projection) and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and
    dK = dSᵀ Q, for every head; and the output projection again (the post-LayerNorm's gradient needs its input, the
    projection plus the residual) with its input and weight gradients. The bias gradients (sums over the tokens), the
    LayerNorm's gradients and the softmax gradient are vector work."""
    no_sliding_window(shapes)
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    pairs, note = self_attention_pairs(shapes, length)
    estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "3 * hidden_size", "hidden_size", "hidden_states", "query_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "3 * hidden_size", "grad_out", "query_weight"))
    add_product(shapes, estimate, mm("3 * hidden_size", "hidden_size", rows, "grad_out", "hidden_states"))
    _charge(shapes, estimate, 12 * dim * heads * batch * pairs, "hidden_states", "query_weight")
    add_product(shapes, estimate, mm(rows, "hidden_size", "hidden_size", "hidden_states", "dense_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "hidden_size", "grad_out", "dense_weight"))
    add_product(shapes, estimate, mm("hidden_size", "hidden_size", rows, "grad_out", "hidden_states"))
    return estimate


def encoder_attention_block_rope(shapes: CaseShapes) -> Estimate:
    """Encoder attention block with rotary embeddings (ModernBERT) per sequence: the fused q, k and v projection, QKᵀ
    and PV for every head over the (query, key) pairs a query sees, and the output projection. A scenario with a
    ``sliding_window`` axis counts the pairs at most that far apart either way (the bidirectional window); one without
    counts every pair of the sequence when its description says non-causal, as an encoder's does. The rotary
    embedding prevents merging a head's query and key maps, and merging its value and output maps would cost
    hidden_size instead of head_dim per token, so the direct products are counted. The rotary embedding and the
    softmax are vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["bidirectional_window_pairs_counted"])
        pairs = bidirectional_window_pairs(length, shapes.symbols["sliding_window"])
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "3 * hidden_size", "hidden_size", "hidden_states", "wqkv_weight"))
    _charge(shapes, estimate, 4 * dim * heads * batch * pairs, "hidden_states", "wqkv_weight")
    add_product(shapes, estimate, mm(rows, "hidden_size", "hidden_size", "hidden_states", "wo_weight"))
    return estimate


def encoder_attention_block_rope_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the encoder attention block with rotary embeddings (ModernBERT) per sequence: the fused q, k and v
    projection again (the rotated queries and keys and the values enter every attention gradient) and its input and
    weight gradients; over the (query, key) pairs the forward counts (those at most ``sliding_window`` apart either way
    when the scenario has that axis, otherwise every pair of a non-causal sequence), QKᵀ and PV again (the
    probabilities enter every attention gradient, and the attention output enters the output projection's weight
    gradient; reassociating that gradient through the probabilities costs hidden_size instead of head_dim per pair)
    and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q, for every head; and the output
    projection's input and weight gradients, not its forward. The rotary embedding's gradient and the softmax gradient
    are vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["bidirectional_window_pairs_counted"])
        pairs = bidirectional_window_pairs(length, shapes.symbols["sliding_window"])
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "3 * hidden_size", "hidden_size", "hidden_states", "wqkv_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "3 * hidden_size", "grad_out", "wqkv_weight"))
    add_product(shapes, estimate, mm("3 * hidden_size", "hidden_size", rows, "grad_out", "hidden_states"))
    _charge(shapes, estimate, 12 * dim * heads * batch * pairs, "hidden_states", "wqkv_weight")
    add_product(shapes, estimate, mm(rows, "hidden_size", "hidden_size", "grad_out", "wo_weight"))
    add_product(shapes, estimate, mm("hidden_size", "hidden_size", rows, "grad_out", "hidden_states"))
    return estimate


def csa_attention_block(shapes: CaseShapes) -> Estimate:
    """DeepSeek-V4 compressed-sparse-attention block over given compressed entries and indexer selections, per
    sequence: the q_a, q_b and kv projections, QKᵀ and PV of every query head over the keys a query sees (the causal
    keys within its ``sliding_window`` and the ``min(index_topk, (t + 1) // compress_rate)`` compressed entries the
    indexer lists for the query at position t, as the task description states; the one key/value head shared by every
    query head does not reduce that work), and the grouped and final output projections. The RMS norms between the
    projections prevent merging them; the norms, the rotary embedding, its inverse on the output and the sinks are
    vector work.

    Bytes: the selections are an index input, so rule G2 counts no weight; but every implementation reads the five
    projection weights whole: every query needs q_a, q_b, o_a (each head group's) and o_b, and the keys of the
    sliding window, the query's own token at least, need kv. They are counted on top of G2's bytes; the norm
    weights, the rotary tables and the sinks are not."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    rate, top_k = shapes.symbols["compress_rate"], shapes.symbols["index_topk"]
    selected = sum(min(top_k, n // rate) for n in range(1, length + 1))
    pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1) + selected
    estimate = Estimate(notes=["sliding_window_pairs_counted", "selected_compressed_entries_counted"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_lora_rank", "hidden_size", "hidden_states", "q_a_proj_weight"))
    add_product(shapes, estimate, mm(rows, "q_size", "q_lora_rank", "hidden_states", "q_b_proj_weight"))
    add_product(shapes, estimate, mm(rows, "head_dim", "hidden_size", "hidden_states", "kv_proj_weight"))
    _charge(shapes, estimate, 4 * dim * heads * batch * pairs, "hidden_states", "q_b_proj_weight")
    add_product(shapes, estimate, mm(rows, "o_size", "o_group_size", "hidden_states", "o_a_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "o_size", "hidden_states", "o_b_proj_weight"))
    count_dense_weights(shapes, estimate, CSA_PROJECTION_WEIGHTS)
    return estimate


def hca_attention_block(shapes: CaseShapes) -> Estimate:
    """DeepSeek-V4 heavily-compressed-attention block with its compressor, per sequence: the q_a, q_b and kv
    projections; the compressor's kv and gate projections of the tokens of every complete window of compress_rate
    tokens (the last seq_len mod compress_rate tokens form no entry and need neither; the gate weighs the kv
    projection per channel, so the pooling cannot precede the projections); QKᵀ and PV of every query head over the
    keys a query sees (the causal keys within its ``sliding_window`` and the entries w < (t + 1) // compress_rate of
    the query at position t; the one key/value head shared by every query head does not reduce that work); and the
    grouped and final output projections. The RMS norms between the projections prevent merging them; the norms, the
    pooling softmax, the rotary embedding, its inverse on the output and the sinks are vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    rate, hidden = shapes.symbols["compress_rate"], shapes.symbols["hidden_size"]
    entries = sum(n // rate for n in range(1, length + 1))
    pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1) + entries
    estimate = Estimate(notes=["sliding_window_pairs_counted", "causal_compressed_entries_counted"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_lora_rank", "hidden_size", "hidden_states", "q_a_proj_weight"))
    add_product(shapes, estimate, mm(rows, "q_size", "q_lora_rank", "hidden_states", "q_b_proj_weight"))
    add_product(shapes, estimate, mm(rows, "head_dim", "hidden_size", "hidden_states", "kv_proj_weight"))
    pooled_rows = batch * rate * (length // rate)
    for name in ("compressor_kv_proj_weight", "compressor_gate_proj_weight"):
        add_product(shapes, estimate, mm("1", "head_dim", "hidden_size", "hidden_states", name),
                    2 * pooled_rows * dim * hidden)
    _charge(shapes, estimate, 4 * dim * heads * batch * pairs, "hidden_states", "q_b_proj_weight")
    add_product(shapes, estimate, mm(rows, "o_size", "o_group_size", "hidden_states", "o_a_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "o_size", "hidden_states", "o_b_proj_weight"))
    return estimate


def swa_attention_block(shapes: CaseShapes) -> Estimate:
    """DeepSeek-V4 sliding-window attention block (a sliding_attention layer, without compressor), per sequence: the
    q_a, q_b and kv projections, QKᵀ and PV of every query head over the causal keys within its ``sliding_window``
    (the one key/value head shared by every query head does not reduce that work), and the grouped and final output
    projections. The RMS norms between the projections prevent merging them; the norms, the rotary embedding, its
    inverse on the output and the sinks are vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1)
    estimate = Estimate(notes=["sliding_window_pairs_counted"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_lora_rank", "hidden_size", "hidden_states", "q_a_proj_weight"))
    add_product(shapes, estimate, mm(rows, "q_size", "q_lora_rank", "hidden_states", "q_b_proj_weight"))
    add_product(shapes, estimate, mm(rows, "head_dim", "hidden_size", "hidden_states", "kv_proj_weight"))
    _charge(shapes, estimate, 4 * dim * heads * batch * pairs, "hidden_states", "q_b_proj_weight")
    add_product(shapes, estimate, mm(rows, "o_size", "o_group_size", "hidden_states", "o_a_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "o_size", "hidden_states", "o_b_proj_weight"))
    return estimate


def csa_attention_block_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the DeepSeek-V4 compressed-sparse-attention block over given compressed entries and indexer
    selections, per sequence: the q_a, q_b and kv projections again (the norms' gradients need their inputs, and the
    queries and the keys, which are also the values, enter every attention gradient) with their input and weight
    gradients; over the pairs csa_attention_block counts, QKᵀ and PV again (the probabilities enter every attention
    gradient, and the attention output enters o_a's weight gradient) and the attention gradients dP = dO Vᵀ,
    dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q, for every query head; the grouped o_a projection again (its output is
    o_b's input, which o_b's weight gradient needs; reassociating that gradient through the attention output costs
    more) with its input and weight gradients; and o_b's input and weight gradients, not its forward. The norms'
    and the rotary embedding's gradients, the softmax gradient and the sink gradient (a sum over the queries) are
    vector work.

    Bytes: as in csa_attention_block, the five projection weights are counted whole on top of G2's bytes: the input
    gradients need every one of them (their weight gradients are outputs, which G2 counts)."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    rate, top_k = shapes.symbols["compress_rate"], shapes.symbols["index_topk"]
    selected = sum(min(top_k, n // rate) for n in range(1, length + 1))
    pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1) + selected
    estimate = Estimate(notes=["sliding_window_pairs_counted", "selected_compressed_entries_counted"])
    rows = "batch * seq_len"
    for out, width, weight in (("q_lora_rank", "hidden_size", "q_a_proj_weight"),
                               ("q_size", "q_lora_rank", "q_b_proj_weight"),
                               ("head_dim", "hidden_size", "kv_proj_weight"),
                               ("o_size", "o_group_size", "o_a_proj_weight")):
        add_product(shapes, estimate, mm(rows, out, width, "hidden_states", weight))
        add_product(shapes, estimate, mm(rows, width, out, "grad_out", weight))
        add_product(shapes, estimate, mm(out, width, rows, "grad_out", "hidden_states"))
    _charge(shapes, estimate, 12 * dim * heads * batch * pairs, "hidden_states", "q_b_proj_weight")
    add_product(shapes, estimate, mm(rows, "o_size", "hidden_size", "grad_out", "o_b_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "o_size", rows, "grad_out", "hidden_states"))
    count_dense_weights(shapes, estimate, CSA_PROJECTION_WEIGHTS)
    return estimate


def _dsv4_block_backward_projections(shapes: CaseShapes, estimate: Estimate) -> None:
    """The projections of a DeepSeek-V4 attention block's backward: q_a, q_b and kv again with their input and weight
    gradients, o_a again with both gradients, and o_b's two gradients (see csa_attention_block_backward)."""
    rows = "batch * seq_len"
    for out, width, weight in (("q_lora_rank", "hidden_size", "q_a_proj_weight"),
                               ("q_size", "q_lora_rank", "q_b_proj_weight"),
                               ("head_dim", "hidden_size", "kv_proj_weight"),
                               ("o_size", "o_group_size", "o_a_proj_weight")):
        add_product(shapes, estimate, mm(rows, out, width, "hidden_states", weight))
        add_product(shapes, estimate, mm(rows, width, out, "grad_out", weight))
        add_product(shapes, estimate, mm(out, width, rows, "grad_out", "hidden_states"))
    add_product(shapes, estimate, mm(rows, "o_size", "hidden_size", "grad_out", "o_b_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "o_size", rows, "grad_out", "hidden_states"))


def hca_attention_block_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the DeepSeek-V4 heavily-compressed-attention block with its compressor, per sequence: the q_a, q_b,
    kv, o_a and o_b products of csa_attention_block_backward; the compressor's kv and gate projections of the tokens
    of every complete window again (the entries enter the attention gradients, and the pooling's backward needs both
    the kv values and the gate weights) with their input and weight gradients; and over the pairs
    hca_attention_block counts (the window's causal keys and the entries w < (t + 1) // compress_rate), QKᵀ and PV
    again and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q, for every query head. The
    norms', the rotary embedding's and the pooling softmax's gradients, the softmax gradient and the sink and
    position-bias gradients (sums over the queries and windows) are vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    rate, hidden = shapes.symbols["compress_rate"], shapes.symbols["hidden_size"]
    entries = sum(n // rate for n in range(1, length + 1))
    pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1) + entries
    estimate = Estimate(notes=["sliding_window_pairs_counted", "causal_compressed_entries_counted"])
    _dsv4_block_backward_projections(shapes, estimate)
    pooled_rows = batch * rate * (length // rate)
    for name in ("compressor_kv_proj_weight", "compressor_gate_proj_weight"):
        for operand in ("hidden_states", "grad_out", "grad_out"):
            add_product(shapes, estimate, mm("1", "head_dim", "hidden_size", operand, name),
                        2 * pooled_rows * dim * hidden)
    _charge(shapes, estimate, 12 * dim * heads * batch * pairs, "hidden_states", "q_b_proj_weight")
    return estimate


def swa_attention_block_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the DeepSeek-V4 sliding-window attention block (a sliding_attention layer, without compressor), per
    sequence: the q_a, q_b, kv, o_a and o_b products of csa_attention_block_backward, and over the causal pairs within
    ``sliding_window`` QKᵀ and PV again and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q,
    for every query head. The norms', the rotary embedding's and the softmax's gradients and the sink gradient are
    vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1)
    estimate = Estimate(notes=["sliding_window_pairs_counted"])
    _dsv4_block_backward_projections(shapes, estimate)
    _charge(shapes, estimate, 12 * dim * heads * batch * pairs, "hidden_states", "q_b_proj_weight")
    return estimate


def gqa_attention_block_sinks_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the attention block with sinks per sequence: the q, k and v projections again (the rotated queries
    and keys and the values enter every attention gradient) and their input and weight gradients; over the (query,
    key) pairs the forward counts, QKᵀ and PV again (the probabilities enter every attention gradient, and the
    attention output enters the output projection's weight gradient; reassociating that gradient through the
    probabilities costs hidden_size instead of head_dim per pair) and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO,
    dQ = dS K and dK = dSᵀ Q, for every query head; and the output projection's input and weight gradients, not its
    forward. The bias and sink gradients (sums over the tokens), the rotary embedding and the softmax gradient are
    vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["sliding_window_pairs_counted"])
        pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1)
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size + 2 * kv_size", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size + 2 * kv_size", "grad_out", "q_proj_weight"))
    add_product(shapes, estimate, mm("q_size + 2 * kv_size", "hidden_size", rows, "grad_out", "hidden_states"))
    _charge(shapes, estimate, 12 * dim * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "q_size", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "q_size", rows, "grad_out", "hidden_states"))
    return estimate


def gqa_attention_block_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the attention block without query/key norms (Llama) per sequence: the q, k and v projections again
    (the rotated queries and keys and the values enter every attention gradient) and their input and weight
    gradients; over the causal (query, key) pairs, QKᵀ and PV again and the attention gradients dP = dO Vᵀ,
    dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q, for every query head; and the output projection's input and weight
    gradients, not its forward. The rotary embedding's gradient and the softmax gradient are vector work. The products
    are those of ``gqa_attention_block_sinks_backward``, which counts the same projections and pairs."""
    return gqa_attention_block_sinks_backward(shapes)


def gqa_attention_block_partial_rope_vscale_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the attention block with a partial rotary embedding and scaled values (MiMo-V2-Flash) per sequence,
    with sinks and a sliding window in the scenarios that have them: the q, k and v projections again (the rotated
    queries and keys and the scaled values enter every attention gradient) and their input and weight gradients; over
    the (query, key) pairs the forward counts, QKᵀ over ``head_dim`` and PV over ``v_head_dim`` again (the
    probabilities enter every attention gradient, and the attention output enters the output projection's weight
    gradient) and the attention gradients dP = dO Vᵀ and dV = Pᵀ dO over ``v_head_dim`` and dQ = dS K and dK = dSᵀ Q
    over ``head_dim``, for every query head; and the output projection's input and weight gradients, not its forward.
    The sink gradient (a sum over the queries), the rotary embedding, the value scale and the softmax gradient are
    vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads = shapes.symbols["num_attention_heads"]
    dim, v_dim = shapes.symbols["head_dim"], shapes.symbols["v_head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["sliding_window_pairs_counted"])
        pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1)
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    projected = "q_size + k_size + v_size"
    add_product(shapes, estimate, mm(rows, projected, "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", projected, "grad_out", "q_proj_weight"))
    add_product(shapes, estimate, mm(projected, "hidden_size", rows, "grad_out", "hidden_states"))
    _charge(shapes, estimate, 6 * (dim + v_dim) * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "o_size", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "o_size", rows, "grad_out", "hidden_states"))
    return estimate


def gqa_attention_block_qkv_norm_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the attention block with per-head q, k and v norms (Gemma 4) per sequence: the q, k and v
    projections again (the norms' gradients need their inputs, and the normalized, rotated queries and keys and the
    normalized values enter every attention gradient) and their input and weight gradients; over the (query, key)
    pairs the forward counts, QKᵀ and PV again and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and
    dK = dSᵀ Q, for every query head; and the output projection's input and weight gradients, not its forward. The
    norms' and the rotary embedding's gradients and the softmax gradient are vector work. The products are those of
    ``gqa_attention_block_sinks_backward``, which counts the same projections and pairs."""
    return gqa_attention_block_sinks_backward(shapes)


def gqa_attention_block_q_norm_shared_kv_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the attention block of a layer that reuses an earlier layer's keys and values (Gemma 3n's
    KV-shared layers) per sequence: the q projection again (the norm's gradient needs its input, and the normalized,
    rotated queries enter every attention gradient) and its input and weight gradients; over the (query, key) pairs
    the forward counts, the causal pairs within its ``sliding_window`` keys when the scenario has that axis, QKᵀ and
    PV again and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q, for every query head (the
    key and value gradients of a group's query heads add up into the given keys' and values' gradients); and the
    output projection's input and weight gradients, not its forward. There is no key or value projection. The norm's
    and the rotary embedding's gradients and the softmax gradient are vector work."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    if "sliding_window" in shapes.symbols:
        estimate = Estimate(notes=["sliding_window_pairs_counted"])
        pairs = window_pairs(length, shapes.symbols["sliding_window"] - 1)
    else:
        pairs, note = self_attention_pairs(shapes, length)
        estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size", "grad_out", "q_proj_weight"))
    add_product(shapes, estimate, mm("q_size", "hidden_size", rows, "grad_out", "hidden_states"))
    _charge(shapes, estimate, 12 * dim * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "q_size", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "q_size", rows, "grad_out", "hidden_states"))
    return estimate


def gqa_attention_block_qk_offset_norm_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the attention block with per-head q and k norms that scale by 1 + weight (Gemma 3) per sequence: the
    q, k and v projections again (the norms' gradients need their inputs, and the normalized, rotated queries and keys
    and the values enter every attention gradient) and their input and weight gradients; over the (query, key) pairs
    the forward counts, the causal pairs within its ``sliding_window`` keys when the scenario has that axis, QKᵀ and PV
    again and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q, for every query head; and the
    output projection's input and weight gradients, not its forward. The norms' and the rotary embedding's gradients,
    the softmax scale and the softmax gradient are vector work. The products are those of
    ``gqa_attention_block_sinks_backward``, which counts the same projections and pairs."""
    return gqa_attention_block_sinks_backward(shapes)


def gqa_attention_block_qk_norm_qkv_bias_partial_rope_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the attention block with q, k and v biases, per-head q and k norms and a partial rotary embedding
    (GLM-4.7) per sequence: the q, k and v projections again (the norms' gradients need their inputs, and the
    normalized, rotated queries and keys and the values enter every attention gradient) and their input and weight
    gradients; over the causal pairs, QKᵀ and PV again and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K
    and dK = dSᵀ Q, for every query head; and the output projection's input and weight gradients, not its forward. The
    bias gradients (sums over the tokens), the norms' and the rotary embedding's gradients and the softmax gradient are
    vector work. The products are those of ``gqa_attention_block_sinks_backward``, which counts the same projections
    and pairs."""
    return gqa_attention_block_sinks_backward(shapes)


def gqa_attention_block_qk_full_norm_partial_rope_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the attention block with one q norm over all query heads of a token, one k norm over all its key
    heads and a partial rotary embedding (MiniMax-M2) per sequence: the q, k and v projections again (the norms'
    gradients need their inputs, and the normalized, rotated queries and keys and the values enter every attention
    gradient) and their input and weight gradients; over the causal pairs, QKᵀ and PV again and the attention gradients
    dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q, for every query head; and the output projection's input and
    weight gradients, not its forward. The norms' and the rotary embedding's gradients and the softmax gradient are
    vector work. The products are those of ``gqa_attention_block_sinks_backward``, which counts the same projections
    and pairs."""
    return gqa_attention_block_sinks_backward(shapes)


def gqa_attention_block_qkv_norm_k_eq_v_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the attention block whose values are the normalized key projection (Gemma 4's attention_k_eq_v
    layers) per sequence: the q and k projections again (there is no value projection; the norms' gradients need their
    inputs, and the normalized, rotated queries and keys and the values enter every attention gradient) and their input
    and weight gradients; over the causal pairs, QKᵀ and PV again (the probabilities enter every attention gradient,
    and the attention output enters the output projection's weight gradient; reassociating that gradient through the
    probabilities costs hidden_size instead of head_dim per pair) and the attention gradients dP = dO Vᵀ, dV = Pᵀ dO,
    dQ = dS K and dK = dSᵀ Q, for every query head; and the output projection's input and weight gradients, not its
    forward. The key projection's output receives the key's and the value's gradients, which add before its input and
    weight gradients. The norms' and the rotary embedding's gradients and the softmax gradient are vector work."""
    no_sliding_window(shapes)
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    pairs, note = self_attention_pairs(shapes, length)
    estimate = Estimate(notes=[note])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size + kv_size", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size + kv_size", "grad_out", "q_proj_weight"))
    add_product(shapes, estimate, mm("q_size + kv_size", "hidden_size", rows, "grad_out", "hidden_states"))
    _charge(shapes, estimate, 12 * dim * heads * batch * pairs, "hidden_states", "q_proj_weight")
    add_product(shapes, estimate, mm(rows, "q_size", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "q_size", rows, "grad_out", "hidden_states"))
    return estimate


def dsa_indexer(shapes: CaseShapes) -> Estimate:
    """Indexer of DeepSeek sparse attention (DeepseekV32Indexer): per sequence, every query's head-weighted relu
    scores against its causal keys, and the index_topk keys with the largest.

    A query at position s < index_topk keeps every causal key whatever the scores, so its row of the output is fixed
    and needs no product; when seq_len <= index_topk the whole output is fixed and is only written. Otherwise the last
    query reads every key: the key projection for every token, the query and head-weight projections for the queries
    at positions index_topk .. seq_len - 1, and q . k for each head over their causal pairs. The LayerNorm, the
    rotation, the relu, the head-weighted sum (index_n_heads MACs per pair through the relu, not a matrix product) and
    the top-k are vector work. Bytes: the generic count less the q_resid rows of the fixed queries, which need not be
    read (only the output when every row is fixed)."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    topk, heads, dim = (shapes.symbols[n] for n in ("index_topk", "index_n_heads", "index_head_dim"))
    estimate = Estimate(notes=["fixed_rows_of_queries_with_at_most_index_topk_keys_not_counted"])
    if length <= topk:
        estimate.bytes_override = sum(t.nbytes for t in shapes.outputs)
        return estimate
    scored = batch * (length - topk)
    add_product(shapes, estimate, mm("batch * seq_len", "index_head_dim", "hidden_size", "hidden_states", "wk_weight"))
    add_product(shapes, estimate, mm("1", "q_size", "q_lora_rank", "q_resid", "wq_b_weight"),
                2 * scored * shapes.value("q_size") * shapes.value("q_lora_rank"))
    add_product(shapes, estimate, mm("1", "index_n_heads", "hidden_size", "hidden_states", "weights_proj_weight"),
                2 * scored * heads * shapes.value("hidden_size"))
    pairs = batch * (causal_pairs(length) - causal_pairs(topk))
    _charge(shapes, estimate, 2 * dim * heads * pairs, "q_resid", "hidden_states")
    q_resid = shapes.tensor("q_resid")
    estimate.bytes_override = generic_bytes(shapes).bytes - q_resid.nbytes // length * topk
    return estimate


def dsa_indexer_softmax_scaling(shapes: CaseShapes) -> Estimate:
    """Indexer of Mistral Large 4's sparse attention (MistralLarge4TextIndexer): dsa_indexer's products, with each
    scored query projected from the LayerNorm of its hidden state (hidden_size -> q_size) instead of from a query
    latent. The LayerNorm, the per-head log-position query scale, the rotation (none on the NoPE layers, which have
    no rotary tables and the same model), the relu, the head-weighted sum and the top-k are vector work. Every
    hidden_states row is read for the keys, so the bytes are the generic count (only the output when every row is
    fixed)."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    topk, heads, dim = (shapes.symbols[n] for n in ("index_topk", "index_n_heads", "index_head_dim"))
    estimate = Estimate(notes=["fixed_rows_of_queries_with_at_most_index_topk_keys_not_counted"])
    if length <= topk:
        estimate.bytes_override = sum(t.nbytes for t in shapes.outputs)
        return estimate
    scored = batch * (length - topk)
    hidden = shapes.value("hidden_size")
    add_product(shapes, estimate, mm("batch * seq_len", "index_head_dim", "hidden_size", "hidden_states", "wk_weight"))
    add_product(shapes, estimate, mm("1", "q_size", "hidden_size", "hidden_states", "wq_b_weight"),
                2 * scored * shapes.value("q_size") * hidden)
    add_product(shapes, estimate, mm("1", "index_n_heads", "hidden_size", "hidden_states", "weights_proj_weight"),
                2 * scored * heads * hidden)
    pairs = batch * (causal_pairs(length) - causal_pairs(topk))
    _charge(shapes, estimate, 2 * dim * heads * pairs, "hidden_states", "hidden_states")
    return estimate


def csa_compressor_indexer(shapes: CaseShapes) -> Estimate:
    """Compressor and lightning indexer of DeepSeek-V4 compressed sparse attention (DeepseekV4CSACompressor), per
    sequence of seq_len tokens with n = seq_len // compress_rate entries.

    Entry w pools the first halves (Ca) of the kv and gate projections of the compress_rate tokens before its window
    and the second halves (Cb) of its own window's, so a correct implementation projects the Cb halves of the
    n * compress_rate pooled tokens and the Ca halves of the (n - 1) * compress_rate tokens that feed a later entry;
    the last seq_len mod compress_rate tokens form no entry. The main compressor does that at 2 * head_dim columns,
    the indexer's at 2 * index_head_dim. A query at position t sees the entries w < (t + 1) // compress_rate; while
    there are at most index_topk of them its row lists all of them whatever the scores, so only the queries from
    position compress_rate * index_topk + compress_rate - 1 on need the indexer: their query and head-weight
    projections and q . k for each head over their visible entries, and the indexer's compressor when any query is
    scored. The pooling, norms, rotations, relu, the head-weighted sum (index_n_heads MACs per pair through the relu,
    not a matrix product) and the top-k are vector work. Bytes: the generic count less what fixed rows need not read:
    the q_residual rows of the unscored queries, the cos and sin rows no entry or scored query reads, and, when no
    query is scored, the indexer's weights and the hidden_states rows past the last entry."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    rate, topk = shapes.symbols["compress_rate"], shapes.symbols["index_topk"]
    heads, index_dim = shapes.symbols["index_n_heads"], shapes.symbols["index_head_dim"]
    hidden = shapes.symbols["hidden_size"]
    entries = length // rate
    first_scored = rate * topk + rate - 1
    scored = max(0, length - first_scored)
    estimate = Estimate(notes=["fixed_rows_of_queries_with_at_most_index_topk_entries_not_counted"])
    # Cb of every pooled token, Ca of those before the last window; none when the sequence is shorter than a window.
    pooled_rows = batch * rate * max(2 * entries - 1, 0)
    for name, half in (("kv_proj_weight", "head_dim"), ("gate_proj_weight", "head_dim")):
        add_product(shapes, estimate, mm("1", half, "hidden_size", "hidden_states", name),
                    2 * pooled_rows * shapes.value(half) * hidden)
    unread = shapes.tensor("q_residual").nbytes // length * (length - scored)
    rows_read = {rate * w for w in range(entries)} | set(range(first_scored, length))
    table = shapes.tensor("cos")
    unread += 2 * table.nbytes // length * (length - len(rows_read))
    if scored:
        for name in ("indexer_kv_proj_weight", "indexer_gate_proj_weight"):
            add_product(shapes, estimate, mm("1", "index_head_dim", "hidden_size", "hidden_states", name),
                        2 * pooled_rows * index_dim * hidden)
        add_product(shapes, estimate, mm("1", "index_q_size", "q_lora_rank", "q_residual", "indexer_q_b_proj_weight"),
                    2 * batch * scored * shapes.value("index_q_size") * shapes.value("q_lora_rank"))
        add_product(shapes, estimate, mm("1", "index_n_heads", "hidden_size", "hidden_states",
                                         "indexer_scorer_weights_proj_weight"), 2 * batch * scored * heads * hidden)
        pairs = batch * sum((t + 1) // rate for t in range(first_scored, length))
        _charge(shapes, estimate, 2 * index_dim * heads * pairs, "q_residual", "hidden_states")
    else:
        unread += sum(t.nbytes for t in shapes.inputs if t.name.startswith("indexer_"))
        unread += shapes.tensor("hidden_states").nbytes // length * (length - rate * entries)
    estimate.bytes_override = generic_bytes(shapes).bytes - unread
    return estimate


def flash_attention_bwd(shapes: CaseShapes) -> Estimate:
    heads, dim = shapes.symbols["n_heads"], shapes.symbols["head_dim"]
    per_sequence, note = self_attention_pairs(shapes, shapes.symbols["seqlen"])
    pairs = shapes.symbols["batch"] * per_sequence
    estimate = Estimate(notes=[note, "bytes: saved o and lse excluded (a kernel may recompute them)"])
    _charge(shapes, estimate, 5 * 2 * dim * heads * pairs, "q", "do")
    estimate.bytes_override = (sum(t.nbytes for t in shapes.inputs if t.name not in ("o", "lse"))
                               + sum(t.nbytes for t in shapes.outputs))
    return estimate


def causal_self_attention(shapes: CaseShapes) -> Estimate:
    """minGPT block: QKV projection, causal attention over E = heads * head_dim, output projection."""
    batch, length, embed = (shapes.symbols[n] for n in ("batch", "seq_len", "n_embd"))
    estimate = Estimate()
    add_product(shapes, estimate, mm("batch * seq_len", "3 * n_embd", "n_embd", "x", "c_attn_weight"))
    _charge(shapes, estimate, 4 * embed * batch * causal_pairs(length), "x", "c_attn_weight")
    add_product(shapes, estimate, mm("batch * seq_len", "n_embd", "n_embd", "x", "c_proj_weight"))
    return estimate


def vision_attention_block(shapes: CaseShapes) -> Estimate:
    """Self-attention over hw positions, unmasked, with input and output projections."""
    batch, positions, embed = (shapes.symbols[n] for n in ("batch", "hw", "embed_dim"))
    estimate = Estimate()
    add_product(shapes, estimate, mm("batch * hw", "3 * embed_dim", "embed_dim", "x", "in_proj_weight"))
    _charge(shapes, estimate, 4 * embed * batch * positions * positions, "x", "in_proj_weight")
    add_product(shapes, estimate, mm("batch * hw", "embed_dim", "embed_dim", "x", "out_proj_weight"))
    return estimate


def nonlocal_attention_dot(shapes: CaseShapes) -> Estimate:
    """Non-local block: E = elu(qᵀk)/n, y = v E, out = W_g y + b_g.

    Each pair of linear maps can be formed in either order, and the cheaper one is counted, with the
    cost of forming a merged weight included:
    - the energy from projected q and k, or as xᵀ (W_qᵀ W_k) x;
    - the value and output maps applied one after the other, or merged into one C x C map W_g W_v.
    The biases add only matrix-vector work, which is not counted. A merged order may fail the
    tolerance on some cases, but a kernel can choose per case and no per-case result is recorded, so
    the floor counts the cheaper order everywhere and errs low.
    """
    batch, channels, positions, qk = (shapes.symbols[n] for n in ("batch", "channels", "hw", "qk_channels"))
    projected = 2 * 2 * batch * positions * channels * qk + 2 * batch * positions * positions * qk
    merged_energy = (2 * channels * channels * qk + 2 * batch * positions * channels * channels
                     + 2 * batch * positions * positions * channels)
    aggregate = 2 * batch * positions * positions * channels
    separate = 2 * 2 * batch * positions * channels * channels
    merged_maps = 2 * channels ** 3 + 2 * batch * positions * channels * channels
    estimate = Estimate()
    if merged_energy < projected:
        estimate.notes.append("merged_energy_weight_counted")
    if merged_maps < separate:
        estimate.notes.append("merged_value_output_maps_counted")
    _charge(shapes, estimate, min(projected, merged_energy) + aggregate + min(separate, merged_maps),
            "x", "query_weight")
    return estimate


for _name, _function in {
    "flash_attention_fwd": flash_attention_fwd, "sage_attention_fwd": sage_attention_fwd,
    "sliding_window_attention": sliding_window_attention, "flash_attention_bwd": flash_attention_bwd,
    "gqa_attention_block_sinks": gqa_attention_block_sinks, "csa_attention_block": csa_attention_block,
    "gqa_attention_block": gqa_attention_block,
    "gqa_attention_block_qkv_norm": gqa_attention_block_qkv_norm,
    "gqa_attention_block_qk_offset_norm": gqa_attention_block_qk_offset_norm,
    "gqa_attention_block_qkv_norm_k_eq_v": gqa_attention_block_qkv_norm_k_eq_v,
    "gqa_attention_block_qkv_norm_bidirectional": gqa_attention_block_qkv_norm_bidirectional,
    "gqa_attention_block_qkv_norm_bidirectional_backward": gqa_attention_block_qkv_norm_bidirectional_backward,
    "gqa_attention_block_q_norm_shared_kv": gqa_attention_block_q_norm_shared_kv,
    "gqa_attention_block_qk_norm_qkv_bias_partial_rope": gqa_attention_block_qk_norm_qkv_bias_partial_rope,
    "gqa_attention_block_qk_full_norm_partial_rope": gqa_attention_block_qk_full_norm_partial_rope,
    "csa_attention_block_backward": csa_attention_block_backward,
    "hca_attention_block": hca_attention_block, "swa_attention_block": swa_attention_block,
    "hca_attention_block_backward": hca_attention_block_backward,
    "swa_attention_block_backward": swa_attention_block_backward,
    "bert_attention_block": bert_attention_block, "bert_attention_block_backward": bert_attention_block_backward,
    "encoder_attention_block_rope": encoder_attention_block_rope,
    "encoder_attention_block_rope_backward": encoder_attention_block_rope_backward,
    "gqa_attention_block_sinks_backward": gqa_attention_block_sinks_backward,
    "gqa_attention_block_backward": gqa_attention_block_backward,
    "gqa_attention_block_qkv_norm_backward": gqa_attention_block_qkv_norm_backward,
    "gqa_attention_block_qk_offset_norm_backward": gqa_attention_block_qk_offset_norm_backward,
    "gqa_attention_block_q_norm_shared_kv_backward": gqa_attention_block_q_norm_shared_kv_backward,
    "gqa_attention_block_qkv_norm_k_eq_v_backward": gqa_attention_block_qkv_norm_k_eq_v_backward,
    "gqa_attention_block_qk_norm_qkv_bias_partial_rope_backward":
        gqa_attention_block_qk_norm_qkv_bias_partial_rope_backward,
    "gqa_attention_block_qk_full_norm_partial_rope_backward": gqa_attention_block_qk_full_norm_partial_rope_backward,
    "gqa_attention_block_sinks_partial_rope_vscale": gqa_attention_block_sinks_partial_rope_vscale,
    "gqa_attention_block_partial_rope_vscale": gqa_attention_block_sinks_partial_rope_vscale,
    "gqa_attention_block_sinks_partial_rope_vscale_backward": gqa_attention_block_partial_rope_vscale_backward,
    "gqa_attention_block_partial_rope_vscale_backward": gqa_attention_block_partial_rope_vscale_backward,
    "dsa_indexer": dsa_indexer, "csa_compressor_indexer": csa_compressor_indexer,
    "dsa_indexer_softmax_scaling": dsa_indexer_softmax_scaling,
    "dsa_indexer_softmax_scaling_nope": dsa_indexer_softmax_scaling,
    "causal_self_attention": causal_self_attention, "vision_attention_block": vision_attention_block,
    "nonlocal_attention_dot": nonlocal_attention_dot,
}.items():
    register(_name, OperatorModel(f"attention/{_name}", 1, _function))
