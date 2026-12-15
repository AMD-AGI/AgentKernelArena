"""Composite blocks and chunked state-space products with fixed totals (Tier 2).

Chunk boundaries (``cu_chunk_seqlens``) come from the generated inputs, but the token total is
an axis. A per-chunk cost quadratic in the chunk length is smallest when the ``n_chunks`` chunks
are equally long (convexity), so ``sum n_c^2 >= T^2 / n_chunks`` bounds every split.
Work that only some chunks do (the inter-chunk state term of a chunk that continues a sequence)
is counted as zero.
"""
from __future__ import annotations

from ..bytes_model import generic_bytes
from ..interface import CaseShapes
from . import Estimate, OperatorModel, attention, register
from .attention import causal_pairs, count_dense_weights, no_sliding_window
from .gemm import add_product, mm, products

# The dense projections of an MLA block (either query form; kv_a is absent where the latent is an input).
MLA_PROJECTION_WEIGHTS = ("q_a_proj_weight", "q_b_proj_weight", "q_proj_weight", "kv_a_proj_with_mqa_weight",
                          "kv_b_proj_weight", "o_proj_weight")


def mingpt_block(shapes: CaseShapes) -> Estimate:
    """LN -> causal self-attention (QKV, scores, PV, projection) -> LN -> MLP (4E hidden)."""
    batch, length, embed = (shapes.symbols[n] for n in ("batch", "seq_len", "n_embd"))
    estimate = Estimate()
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "3 * n_embd", "n_embd", "x", "c_attn_weight"))
    add_product(shapes, estimate, mm("1", "1", "1", "x", "c_attn_weight"), 4 * embed * batch * causal_pairs(length))
    add_product(shapes, estimate, mm(rows, "n_embd", "n_embd", "x", "attn_proj_weight"))
    add_product(shapes, estimate, mm(rows, "4 * n_embd", "n_embd", "x", "c_fc_weight"))
    add_product(shapes, estimate, mm(rows, "n_embd", "4 * n_embd", "x", "mlp_proj_weight"))
    return estimate


def mamba2_mixer(shapes: CaseShapes) -> Estimate:
    """Mamba-2 mixer: the in and out projections, and the cheaper exact form of the scan per sequence.

    y[t] = sum_{s <= t} exp(A (dt[s+1] + ... + dt[t])) dt[s] (C[t]·B[s]) x[s] per head, over a sequence of T tokens.
    Quadratically it costs, per causal pair, C·B per group (n_groups * state_size MACs) and the weighted x per head
    (num_heads * head_dim). A chunked scan with chunks of Q tokens does that pair work within its chunks,
    T (Q + 1) / 2 pairs, plus, per head, a rank-1 state update for each token outside the last chunk and a state read
    for each token outside the first, 2 (T - Q) * num_heads * head_dim * state_size MACs: affine in Q, so at least
    its value at Q = 1 or Q = T. The count is the quadratic form or 2 (T - 1) * num_heads * head_dim * state_size,
    whichever is smaller, which is below both ends and below the token-by-token recurrence. The convolution, gates
    and norm are vector work.
    """
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, head_dim, groups, state = (shapes.symbols[n] for n in ("num_heads", "head_dim", "n_groups", "state_size"))
    estimate = Estimate(notes=["scan_cheaper_of_quadratic_and_recurrent"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "projection_size", "hidden_size", "hidden_states", "in_proj_weight"))
    scan = min(causal_pairs(length) * (groups * state + heads * head_dim), 2 * (length - 1) * heads * head_dim * state)
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "in_proj_weight"), 2 * batch * scan)
    add_product(shapes, estimate, mm(rows, "hidden_size", "intermediate_size", "hidden_states", "out_proj_weight"))
    return estimate


def mamba2_mixer_backward(shapes: CaseShapes) -> Estimate:
    """Mamba-2 mixer backward: the input projection again (z, x, B, C and dt enter every gradient), the input and
    weight gradients of both projections, and the scan's forward and backward in the cheaper exact form.

    The output projection's forward is not needed, but the scan output y is: the gated norm's gradient needs it.
    Quadratically, per causal pair, the forward costs C·B per group and the weighted x per head, and the backward the
    gradients of the pair weights and of x per head and of C and B per group: 3 (n_groups * state_size + num_heads *
    head_dim) MACs. A chunked scan with chunks of Q tokens does that pair work within its chunks, plus, per head, the
    state update and the gradients of x and B through it for each token outside the last chunk, and the state read
    and the gradients of C and of the state for each token outside the first, 6 (T - Q) * num_heads * head_dim *
    state_size MACs: affine in Q, as in mamba2_mixer, so the count is the smaller end. The convolution, gates, norm
    and the time-step and decay gradients are vector work.
    """
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, head_dim, groups, state = (shapes.symbols[n] for n in ("num_heads", "head_dim", "n_groups", "state_size"))
    estimate = Estimate(notes=["scan_cheaper_of_quadratic_and_recurrent"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "projection_size", "hidden_size", "hidden_states", "in_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "projection_size", "hidden_states", "in_proj_weight"))
    add_product(shapes, estimate, mm("projection_size", "hidden_size", rows, "hidden_states", "in_proj_weight"))
    scan = min(3 * causal_pairs(length) * (groups * state + heads * head_dim),
               6 * (length - 1) * heads * head_dim * state)
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "in_proj_weight"), 2 * batch * scan)
    add_product(shapes, estimate, mm(rows, "intermediate_size", "hidden_size", "grad_out", "out_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "intermediate_size", rows, "grad_out", "hidden_states"))
    return estimate


def kimi_delta_attention(shapes: CaseShapes) -> Estimate:
    """Kimi delta attention (KimiLinearDeltaAttention): the projections and the cheaper exact form of the gated delta
    rule per sequence.

    Per token: q, k and v (hidden -> qkv_dim each), the forget gate's and the output gate's low-rank pairs (hidden ->
    head_dim -> qkv_dim; the rank-head_dim factorization is the cheaper form), b_proj (hidden -> num_heads) and o_proj
    (qkv_dim -> hidden). The delta rule, per head over a sequence of T tokens with a [head_dim x head_dim] state, is
    counted as in mamba2_mixer: quadratically, each causal pair costs at least the decay-weighted q·k and the weighted
    update in the output (2 head_dim MACs); a chunked evaluation with chunks of Q tokens does that pair work within
    its chunks plus a state update for each token outside the last chunk and a state read for each token outside the
    first, 2 (T - Q) head_dim^2 MACs: affine in Q, so the count is the quadratic form or 2 (T - 1) head_dim^2,
    whichever is smaller. The delta rule's k·k products, its triangular solve and the state's correction S^T k are
    left out, so the count is below every exact form. The convolution, norms and gates are vector work.
    """
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_heads"], shapes.symbols["head_dim"]
    estimate = Estimate(notes=["scan_cheaper_of_quadratic_and_recurrent"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "3 * qkv_dim", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "2 * head_dim + num_heads", "hidden_size", "hidden_states",
                                     "b_proj_weight"))
    add_product(shapes, estimate, mm(rows, "2 * qkv_dim", "head_dim", "hidden_states", "g_b_proj_weight"))
    scan = min(causal_pairs(length) * 2 * dim, 2 * (length - 1) * dim * dim)
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "q_proj_weight"), 2 * batch * heads * scan)
    add_product(shapes, estimate, mm(rows, "hidden_size", "qkv_dim", "hidden_states", "o_proj_weight"))
    return estimate


def kimi_delta_attention_backward(shapes: CaseShapes) -> Estimate:
    """Kimi delta attention backward: every projection but o_proj again (q, k, v, the decays, beta and the output
    gate enter every gradient), the input and weight gradients of every projection, and the delta rule's forward and
    backward in the cheaper exact form.

    o_proj's forward is not needed, but the delta rule's output is: the gated norm's gradient and o_proj's weight
    gradient need it. The low-rank pairs are counted in their factored form (hidden -> head_dim -> qkv_dim), as in
    kimi_delta_attention. Quadratically, per causal pair, the forward costs the decay-weighted q·k and the weighted
    update (2 head_dim MACs) and the backward the gradients of the pair weight, of the update, of q and of k (4
    head_dim): 6 head_dim MACs. A chunked rule with chunks of Q tokens does that pair work within its chunks, plus, per
    head, the state update and the gradients of k and of the update through it for each token outside the last chunk,
    and the state read and the gradients of q and of the state for each token outside the first, 6 (T - Q) head_dim^2
    MACs: affine in Q, as in mamba2_mixer_backward, so the count is the smaller end. The k·k products, the triangular
    solves and the correction S^T k of the delta rule, and their gradients, are left out. The convolution, norms,
    gates and the decay and beta gradients are vector work.
    """
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_heads"], shapes.symbols["head_dim"]
    estimate = Estimate(notes=["scan_cheaper_of_quadratic_and_recurrent"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "3 * qkv_dim", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "3 * qkv_dim", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm("3 * qkv_dim", "hidden_size", rows, "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "2 * head_dim + num_heads", "hidden_size", "hidden_states",
                                     "b_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "2 * head_dim + num_heads", "hidden_states",
                                     "b_proj_weight"))
    add_product(shapes, estimate, mm("2 * head_dim + num_heads", "hidden_size", rows, "hidden_states",
                                     "b_proj_weight"))
    add_product(shapes, estimate, mm(rows, "2 * qkv_dim", "head_dim", "hidden_states", "g_b_proj_weight"))
    add_product(shapes, estimate, mm(rows, "head_dim", "2 * qkv_dim", "hidden_states", "g_b_proj_weight"))
    add_product(shapes, estimate, mm("2 * qkv_dim", "head_dim", rows, "hidden_states", "g_b_proj_weight"))
    rule = min(3 * causal_pairs(length) * 2 * dim, 6 * (length - 1) * dim * dim)
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "q_proj_weight"), 2 * batch * heads * rule)
    add_product(shapes, estimate, mm(rows, "qkv_dim", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "qkv_dim", rows, "grad_out", "hidden_states"))
    return estimate


def mamba_mixer_bcdt_norm(shapes: CaseShapes) -> Estimate:
    """Mamba selective-scan mixer with RMS-normalized time step, B and C (JambaMambaMixer): its four projections.

    in_proj (hidden -> 2 * intermediate), x_proj (intermediate -> time_step_rank + 2 * state_size), dt_proj
    (time_step_rank -> intermediate) and out_proj (intermediate -> hidden). The convolution and SiLU between in_proj
    and x_proj, the norm between x_proj and dt_proj, and the scan and gate between dt_proj and out_proj keep any two
    of them from merging. The scan's decay exp(A[i, n] dt[t, i]) differs per channel and state, so no matrix product
    replaces the recurrence: its few multiply-adds per channel, state and token, the convolution, norms and gate are
    vector work.
    """
    estimate = Estimate()
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "projection_size", "hidden_size", "hidden_states", "in_proj_weight"))
    add_product(shapes, estimate, mm(rows, "x_proj_size", "intermediate_size", "hidden_states", "x_proj_weight"))
    add_product(shapes, estimate, mm(rows, "intermediate_size", "time_step_rank", "hidden_states", "dt_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "intermediate_size", "hidden_states", "out_proj_weight"))
    return estimate


def mamba_mixer_bcdt_norm_backward(shapes: CaseShapes) -> Estimate:
    """JambaMambaMixer backward: the in, x and time-step projections again, and the input and weight gradients of
    all four projections.

    The scan needs x, the time step, B and C, and the gate's gradient needs z and the scan output, so the forward
    up to the scan is recomputed: in_proj, x_proj and dt_proj (the convolution and norms between them keep any two
    from merging). The output projection's forward is not needed. Each projection's input gradient and weight
    gradient is a product of the forward's size. The scan's forward and backward (a decay per channel and state, so
    no matrix product replaces them), the convolution, norms, softplus and gate are vector work.
    """
    estimate = Estimate()
    rows = "batch * seq_len"
    for m, k, weight in (("projection_size", "hidden_size", "in_proj_weight"),
                         ("x_proj_size", "intermediate_size", "x_proj_weight"),
                         ("intermediate_size", "time_step_rank", "dt_proj_weight")):
        add_product(shapes, estimate, mm(rows, m, k, "hidden_states", weight))
        add_product(shapes, estimate, mm(rows, k, m, "hidden_states", weight))
        add_product(shapes, estimate, mm(m, k, rows, "hidden_states", weight))
    add_product(shapes, estimate, mm(rows, "intermediate_size", "hidden_size", "grad_out", "out_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "intermediate_size", rows, "grad_out", "hidden_states"))
    return estimate


def gated_deltanet(shapes: CaseShapes) -> Estimate:
    """Gated DeltaNet block (Qwen3NextGatedDeltaNet): the qkvz and ba input projections, the output projection, and
    the cheaper exact form of the gated delta rule per sequence.

    Per value head, o_t = S_t^T q_t with S_t = exp(g_t) (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T over a
    sequence of T tokens. Quadratically (no state formed) every causal pair costs q·k once per key head (the decays
    and beta are per-pair scalars, so the product is shared by the value heads that read the key head) and the
    weighted update per value head: num_k_heads * head_k_dim + num_v_heads * head_v_dim MACs; the strict-pair k·k
    products and the triangular solve that form also needs are left out. A chunked rule with chunks of Q tokens does
    that pair work within its chunks, plus, per value head, a state read for each token outside the first chunk and
    a rank-1 state update for each token outside the last, 2 (T - Q) * head_k_dim * head_v_dim MACs (the delta term
    S^T k and the triangular solves left out): affine in Q, so the count is the quadratic form or
    2 (T - 1) * num_v_heads * head_k_dim * head_v_dim, whichever is smaller. The convolution, norms and gates are
    vector work.
    """
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    k_heads, v_heads, k_dim, v_dim = (shapes.symbols[n] for n in ("num_k_heads", "num_v_heads", "head_k_dim",
                                                                   "head_v_dim"))
    estimate = Estimate(notes=["delta_rule_cheaper_of_quadratic_and_recurrent"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "qkvz_size + ba_size", "hidden_size", "hidden_states",
                                     "in_proj_qkvz_weight"))
    rule = min(causal_pairs(length) * (k_heads * k_dim + v_heads * v_dim), 2 * (length - 1) * v_heads * k_dim * v_dim)
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "in_proj_qkvz_weight"), 2 * batch * rule)
    add_product(shapes, estimate, mm(rows, "hidden_size", "value_dim", "hidden_states", "out_proj_weight"))
    return estimate


def gated_deltanet_backward(shapes: CaseShapes) -> Estimate:
    """Gated DeltaNet block backward: the qkvz and ba input projections again (q, k, v, z, b and a enter every
    gradient), the input and weight gradients of both input projections and of the output projection, and the gated
    delta rule's forward and backward in the cheaper exact form.

    The output projection's forward is not needed, but the rule's output o is: the gated norm's gradient and the
    output projection's weight gradient need it. Quadratically, per causal pair, the forward costs q·k per key head
    and the weighted update per value head, as in gated_deltanet, and the backward the pair weights' gradient and the
    update's gradient per value head and the gradients of q and k per key head (the per-value-head pair gradients of
    a key head are summed as scalars first): 3 (num_k_heads * head_k_dim + num_v_heads * head_v_dim) MACs. A chunked
    rule with chunks of Q tokens does that pair work within its chunks, plus, per value head, the state read and the
    gradients of q and of the state through it for each token outside the first chunk, and the rank-1 state update
    and the gradients of k and of the update through it for each token outside the last, 6 (T - Q) * head_k_dim *
    head_v_dim MACs: affine in Q, so the count is the smaller end. The delta rule's k·k products, its triangular
    solves and the delta term S^T k are left out of both forms. The convolution, norms, gates and the decay and beta
    gradients are vector work.
    """
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    k_heads, v_heads, k_dim, v_dim = (shapes.symbols[n] for n in ("num_k_heads", "num_v_heads", "head_k_dim",
                                                                   "head_v_dim"))
    estimate = Estimate(notes=["delta_rule_cheaper_of_quadratic_and_recurrent"])
    rows = "batch * seq_len"
    projected = "qkvz_size + ba_size"
    add_product(shapes, estimate, mm(rows, projected, "hidden_size", "hidden_states", "in_proj_qkvz_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", projected, "hidden_states", "in_proj_qkvz_weight"))
    add_product(shapes, estimate, mm(projected, "hidden_size", rows, "hidden_states", "in_proj_qkvz_weight"))
    rule = min(3 * causal_pairs(length) * (k_heads * k_dim + v_heads * v_dim),
               6 * (length - 1) * v_heads * k_dim * v_dim)
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "in_proj_qkvz_weight"), 2 * batch * rule)
    add_product(shapes, estimate, mm(rows, "value_dim", "hidden_size", "grad_out", "out_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "value_dim", rows, "grad_out", "hidden_states"))
    return estimate


def gqa_attention_block_qk_norm(shapes: CaseShapes) -> Estimate:
    """Attention block per sequence: the q, k and v projections, causal attention (QKᵀ and PV for every query head
    over its causal pairs; key/value heads shared by a group of query heads do not reduce that work) and the output
    projection. The per-head q/k norms and the rotary embedding are vector work."""
    no_sliding_window(shapes)
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    estimate = Estimate(notes=[attention.CAUSAL_NOTE])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size + 2 * kv_size", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "q_proj_weight"),
                4 * dim * heads * batch * causal_pairs(length))
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size", "hidden_states", "o_proj_weight"))
    return estimate


def gqa_attention_block_qk_norm_backward(shapes: CaseShapes) -> Estimate:
    """Attention block backward per sequence: the q, k and v projections again (the normalized, rotated queries and
    keys and the values enter every attention gradient), QKᵀ and PV again over the causal pairs of every query head
    (the probabilities enter every attention gradient, and the attention output enters the output projection's weight
    gradient; reassociating that gradient through the probabilities costs hidden_size instead of head_dim per pair),
    the attention gradients dP = dO Vᵀ, dV = Pᵀ dO, dQ = dS K and dK = dSᵀ Q per query head over its causal pairs,
    and the input and weight gradients of the q/k/v and output projections. The output projection's forward is not
    needed. The norms, the rotary embedding and the softmax gradient are vector work."""
    no_sliding_window(shapes)
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, dim = shapes.symbols["num_attention_heads"], shapes.symbols["head_dim"]
    estimate = Estimate(notes=[attention.CAUSAL_NOTE])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_size + 2 * kv_size", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_size + 2 * kv_size", "grad_out", "q_proj_weight"))
    add_product(shapes, estimate, mm("q_size + 2 * kv_size", "hidden_size", rows, "grad_out", "hidden_states"))
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "q_proj_weight"),
                12 * dim * heads * batch * causal_pairs(length))
    add_product(shapes, estimate, mm(rows, "q_size", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "q_size", rows, "grad_out", "hidden_states"))
    return estimate


def mla_attention_block(shapes: CaseShapes) -> Estimate:
    """Multi-head latent attention (DeepseekV3Attention): projections, causal attention per sequence, output.

    Per token: q_a (hidden -> q_lora), q_b (q_lora -> heads * (nope + rope)), kv_a (hidden -> kv_lora + rope) and
    o_proj (heads * v -> hidden); the RMS norms between them prevent merging these maps. Keys and values come from
    the kv_lora latent in either of two forms, chosen independently for each:
    - expanded: kv_b_proj maps every token's latent to heads * nope key and heads * v value columns, then each causal
      pair and head costs nope + rope MACs (scores) and v MACs (values);
    - absorbed: the query's nope part is mapped into the latent (heads * nope * kv_lora per token) and each pair and
      head costs kv_lora + rope MACs; the attention output over the latent is mapped back (heads * kv_lora * v per
      token) after kv_lora MACs per pair and head.
    The per-token cost of a side is the same in both forms, so the cheaper per-pair form is counted (the expanded one
    whenever kv_lora exceeds nope and v).
    """
    no_sliding_window(shapes)
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, kv_lora = shapes.symbols["num_heads"], shapes.symbols["kv_lora_rank"]
    nope, rope, v_dim = (shapes.symbols[n] for n in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
    estimate = Estimate(notes=[attention.CAUSAL_NOTE])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_lora_rank", "hidden_size", "hidden_states", "q_a_proj_weight"))
    add_product(shapes, estimate, mm(rows, "q_proj_size", "q_lora_rank", "hidden_states", "q_b_proj_weight"))
    add_product(shapes, estimate, mm(rows, "kv_a_size", "hidden_size", "hidden_states", "kv_a_proj_with_mqa_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "attn_size", "hidden_states", "o_proj_weight"))
    tokens, pairs = batch * length, batch * causal_pairs(length)
    keys = tokens * heads * nope * kv_lora + pairs * heads * min(nope + rope, kv_lora + rope)
    values = tokens * heads * v_dim * kv_lora + pairs * heads * min(v_dim, kv_lora)
    if kv_lora < max(nope, v_dim):
        estimate.notes.append("absorbed_latent_form_counted")
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "kv_b_proj_weight"), 2 * (keys + values))
    return estimate


def sparse_mla_attention_block(shapes: CaseShapes) -> Estimate:
    """MLA attention block over the indexer's given selections (DeepseekV32Attention with its topk_indices an input).

    The query at position t attends min(t + 1, index_topk) keys: every causal key below index_topk, and from there on
    the index_topk listed ones (all causal). q_a, q_b and o_proj are needed for every query. Keys and values come from
    the kv_lora latent in the expanded or the absorbed form of mla_attention_block. kv_a and the expansion are needed
    only for the keys some query attends, which include the first min(seq_len, index_topk) tokens of a sequence (the
    query at that position minus one attends them all); the absorbed form needs its per-token products for every
    query instead. So min(seq_len, index_topk) tokens per sequence are counted for kv_a and for the per-token part of
    each side, with the cheaper per-pair form.

    Bytes: topk_indices is an index input, so rule G2 counts no weight; but every implementation reads the dense
    projection weights whole, so they are counted on top of G2's bytes. Every query needs q_a, q_b and o_proj; the
    keys some query attends (at least one per sequence) need kv_a; and kv_b is needed whole in either form (the
    expansion maps the latent through all of it; the absorbed form maps q_nope through its key rows and the latent
    output through its value rows). The norm weights and the rotary tables are not counted.
    """
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, kv_lora, top_k = shapes.symbols["num_heads"], shapes.symbols["kv_lora_rank"], shapes.symbols["index_topk"]
    nope, rope, v_dim = (shapes.symbols[n] for n in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
    estimate = Estimate(notes=["selected_keys_counted", "keys_of_the_first_index_topk_queries_counted"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_lora_rank", "hidden_size", "hidden_states", "q_a_proj_weight"))
    add_product(shapes, estimate, mm(rows, "q_proj_size", "q_lora_rank", "hidden_states", "q_b_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "attn_size", "hidden_states", "o_proj_weight"))
    units = batch * min(length, top_k)
    add_product(shapes, estimate, mm("1", "kv_a_size", "hidden_size", "hidden_states", "kv_a_proj_with_mqa_weight"),
                2 * units * shapes.value("kv_a_size") * shapes.value("hidden_size"))
    pairs = batch * (causal_pairs(min(length, top_k)) + max(length - top_k, 0) * top_k)
    keys = units * heads * nope * kv_lora + pairs * heads * min(nope + rope, kv_lora + rope)
    values = units * heads * v_dim * kv_lora + pairs * heads * min(v_dim, kv_lora)
    if kv_lora < max(nope, v_dim):
        estimate.notes.append("absorbed_latent_form_counted")
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "kv_b_proj_weight"), 2 * (keys + values))
    count_dense_weights(shapes, estimate, MLA_PROJECTION_WEIGHTS)
    return estimate


def sparse_mla_attention_block_softmax_scaling(shapes: CaseShapes) -> Estimate:
    """Mistral Large 4's MLA attention block over the indexer's given selections (MistralLarge4TextAttention with its
    topk_indices an input): sparse_mla_attention_block's products with one query projection, q_proj, in place of
    the query LoRA. The per-head log-position query scale is vector work. The same model covers the block's NoPE
    layers (no qk_rope_head_dim axis: no rotary part, so kv_a_size is kv_lora_rank) and those that reuse an earlier
    layer's normalized latent (kv_latent an input: no kv_a projection, and the expansion is needed for the same
    keys). Bytes: q_proj, kv_a (where present), kv_b and o_proj counted whole on top of G2's, as in
    sparse_mla_attention_block."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, kv_lora, top_k = shapes.symbols["num_heads"], shapes.symbols["kv_lora_rank"], shapes.symbols["index_topk"]
    nope, v_dim = shapes.symbols["qk_nope_head_dim"], shapes.symbols["v_head_dim"]
    rope = shapes.symbols.get("qk_rope_head_dim", 0)
    estimate = Estimate(notes=["selected_keys_counted", "keys_of_the_first_index_topk_queries_counted"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_proj_size", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "attn_size", "hidden_states", "o_proj_weight"))
    units = batch * min(length, top_k)
    if any(t.name == "kv_a_proj_with_mqa_weight" for t in shapes.inputs):
        add_product(shapes, estimate, mm("1", "kv_a_size", "hidden_size", "hidden_states", "kv_a_proj_with_mqa_weight"),
                    2 * units * shapes.value("kv_a_size") * shapes.value("hidden_size"))
    pairs = batch * (causal_pairs(min(length, top_k)) + max(length - top_k, 0) * top_k)
    keys = units * heads * nope * kv_lora + pairs * heads * min(nope + rope, kv_lora + rope)
    values = units * heads * v_dim * kv_lora + pairs * heads * min(v_dim, kv_lora)
    if kv_lora < max(nope, v_dim):
        estimate.notes.append("absorbed_latent_form_counted")
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "kv_b_proj_weight"), 2 * (keys + values))
    count_dense_weights(shapes, estimate, MLA_PROJECTION_WEIGHTS)
    return estimate


def sparse_mla_attention_block_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the MLA attention block over the indexer's given selections (DeepseekV32Attention with its
    topk_indices an input): mla_attention_block_backward's products over sparse_mla_attention_block's pairs.

    q_a and q_b are recomputed and each has an input and a weight gradient, and o_proj has its two gradients, for
    every query. kv_a (recomputed, with its two gradients) and the per-token part of the keys and values (the
    expansion with its two gradients, or the absorption of q_nope and the mapping back of the latent output with
    theirs) are counted for the first min(seq_len, index_topk) tokens of a sequence, which some query attends, as in
    the forward model. Per selected pair and head: the scores, the gradients of q and k, the value product, the
    gradient of P and that of the values, in the cheaper per-pair form; the scores once, as in
    mla_attention_block_backward.

    Bytes: the dense projection weights counted whole on top of G2's, as in sparse_mla_attention_block: the input
    gradients need every one of them (their weight gradients are outputs, which G2 counts).
    """
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, kv_lora, top_k = shapes.symbols["num_heads"], shapes.symbols["kv_lora_rank"], shapes.symbols["index_topk"]
    nope, rope, v_dim = (shapes.symbols[n] for n in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
    estimate = Estimate(notes=["selected_keys_counted", "keys_of_the_first_index_topk_queries_counted"])
    rows = "batch * seq_len"
    for out, width, weight in (("q_lora_rank", "hidden_size", "q_a_proj_weight"),
                               ("q_proj_size", "q_lora_rank", "q_b_proj_weight")):
        add_product(shapes, estimate, mm(rows, out, width, "hidden_states", weight))
        add_product(shapes, estimate, mm(rows, width, out, "grad_out", weight))
        add_product(shapes, estimate, mm(out, width, rows, "grad_out", "hidden_states"))
    add_product(shapes, estimate, mm(rows, "attn_size", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "attn_size", rows, "grad_out", "hidden_states"))
    units = batch * min(length, top_k)
    add_product(shapes, estimate, mm("1", "kv_a_size", "hidden_size", "hidden_states", "kv_a_proj_with_mqa_weight"),
                3 * 2 * units * shapes.value("kv_a_size") * shapes.value("hidden_size"))
    pairs = batch * (causal_pairs(min(length, top_k)) + max(length - top_k, 0) * top_k)
    keys = 3 * (units * heads * nope * kv_lora + pairs * heads * min(nope + rope, kv_lora + rope))
    values = 3 * (units * heads * v_dim * kv_lora + pairs * heads * min(v_dim, kv_lora))
    if kv_lora < max(nope, v_dim):
        estimate.notes.append("absorbed_latent_form_counted")
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "kv_b_proj_weight"), 2 * (keys + values))
    count_dense_weights(shapes, estimate, MLA_PROJECTION_WEIGHTS)
    return estimate


def sparse_mla_attention_block_softmax_scaling_backward(shapes: CaseShapes) -> Estimate:
    """Backward of Mistral Large 4's MLA attention block over the indexer's given selections
    (MistralLarge4TextAttention with its topk_indices an input): sparse_mla_attention_block_backward's products with
    one query projection, q_proj, in place of the query LoRA, as in sparse_mla_attention_block_softmax_scaling.

    q_proj is recomputed and has an input and a weight gradient, and o_proj has its two gradients, for every query.
    kv_a (recomputed, with its two gradients) and the per-token part of the keys and values (the expansion with its two
    gradients, or the absorption of the scaled q_nope and the mapping back of the latent output with theirs) are
    counted for the first min(seq_len, index_topk) tokens of a sequence, which some query attends. Per selected pair
    and head: the scores once, the gradients of q and k, the value product, the gradient of P and that of the values,
    in the cheaper per-pair form. The per-head log-position query scale, the rotation and their gradients (those of
    the rotary tables included) are vector work. The same model covers the NoPE layers (no qk_rope_head_dim axis) and
    those that reuse an earlier layer's normalized latent (kv_latent an input: no kv_a projection; its gradient is
    the expansion's input gradient). Bytes: the dense projection weights present counted whole on top of G2's, as in
    sparse_mla_attention_block_backward."""
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, kv_lora, top_k = shapes.symbols["num_heads"], shapes.symbols["kv_lora_rank"], shapes.symbols["index_topk"]
    nope, v_dim = shapes.symbols["qk_nope_head_dim"], shapes.symbols["v_head_dim"]
    rope = shapes.symbols.get("qk_rope_head_dim", 0)
    estimate = Estimate(notes=["selected_keys_counted", "keys_of_the_first_index_topk_queries_counted"])
    rows = "batch * seq_len"
    add_product(shapes, estimate, mm(rows, "q_proj_size", "hidden_size", "hidden_states", "q_proj_weight"))
    add_product(shapes, estimate, mm(rows, "hidden_size", "q_proj_size", "grad_out", "q_proj_weight"))
    add_product(shapes, estimate, mm("q_proj_size", "hidden_size", rows, "grad_out", "hidden_states"))
    add_product(shapes, estimate, mm(rows, "attn_size", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "attn_size", rows, "grad_out", "hidden_states"))
    units = batch * min(length, top_k)
    if any(t.name == "kv_a_proj_with_mqa_weight" for t in shapes.inputs):
        add_product(shapes, estimate, mm("1", "kv_a_size", "hidden_size", "hidden_states", "kv_a_proj_with_mqa_weight"),
                    3 * 2 * units * shapes.value("kv_a_size") * shapes.value("hidden_size"))
    pairs = batch * (causal_pairs(min(length, top_k)) + max(length - top_k, 0) * top_k)
    keys = 3 * (units * heads * nope * kv_lora + pairs * heads * min(nope + rope, kv_lora + rope))
    values = 3 * (units * heads * v_dim * kv_lora + pairs * heads * min(v_dim, kv_lora))
    if kv_lora < max(nope, v_dim):
        estimate.notes.append("absorbed_latent_form_counted")
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "kv_b_proj_weight"), 2 * (keys + values))
    count_dense_weights(shapes, estimate, MLA_PROJECTION_WEIGHTS)
    return estimate


def mla_attention_block_backward(shapes: CaseShapes) -> Estimate:
    """Backward of the MLA attention block (DeepseekV3Attention): every product's input and weight gradients, and the
    forward products whose outputs the backward needs.

    q_a, q_b and kv_a are recomputed (the norms' gradients need their inputs, attention needs q and the latent) and
    each has an input and a weight gradient: 3 products per token. o_proj has its two gradients; its output is not
    needed. Keys and values come from the kv_lora latent in the expanded or the absorbed form of mla_attention_block,
    chosen per side: per token, the expansion (or the absorption of q_nope, or the mapping back of the latent output)
    and its input and weight gradients, 3 * heads * nope * kv_lora for the keys and 3 * heads * v * kv_lora for the
    values in either form; per causal pair and head, the scores, the gradients of q and k, and the value product, the
    gradient of P and that of the values, 3 * (nope + rope) and 3 * v MACs expanded or 3 * (kv_lora + rope) and
    3 * kv_lora absorbed, so the cheaper per-pair form is counted. The scores are counted once: an implementation can
    keep a query block's whole row of P from the forward into the backward. The attention output is counted because
    o_proj's weight gradient needs it; the softmax's row term can come from P and its gradient instead.
    """
    no_sliding_window(shapes)
    batch, length = shapes.symbols["batch"], shapes.symbols["seq_len"]
    heads, kv_lora = shapes.symbols["num_heads"], shapes.symbols["kv_lora_rank"]
    nope, rope, v_dim = (shapes.symbols[n] for n in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
    estimate = Estimate(notes=[attention.CAUSAL_NOTE])
    rows = "batch * seq_len"
    for out, width, weight in (("q_lora_rank", "hidden_size", "q_a_proj_weight"),
                               ("q_proj_size", "q_lora_rank", "q_b_proj_weight"),
                               ("kv_a_size", "hidden_size", "kv_a_proj_with_mqa_weight")):
        add_product(shapes, estimate, mm(rows, out, width, "hidden_states", weight))
        add_product(shapes, estimate, mm(rows, width, out, "grad_out", weight))
        add_product(shapes, estimate, mm(out, width, rows, "grad_out", "hidden_states"))
    add_product(shapes, estimate, mm(rows, "attn_size", "hidden_size", "grad_out", "o_proj_weight"))
    add_product(shapes, estimate, mm("hidden_size", "attn_size", rows, "grad_out", "hidden_states"))
    tokens, pairs = batch * length, batch * causal_pairs(length)
    keys = 3 * (tokens * heads * nope * kv_lora + pairs * heads * min(nope + rope, kv_lora + rope))
    values = 3 * (tokens * heads * v_dim * kv_lora + pairs * heads * min(v_dim, kv_lora))
    if kv_lora < max(nope, v_dim):
        estimate.notes.append("absorbed_latent_form_counted")
    add_product(shapes, estimate, mm("1", "1", "1", "hidden_states", "kv_b_proj_weight"), 2 * (keys + values))
    return estimate


def _mhc(weight: str, mixes: str, rows: str = "tokens", streams: str = "residual", products: int = 1):
    def estimate(shapes: CaseShapes) -> Estimate:
        """Only the mix projection of the hc_mult residual streams counts; the stream mixing is vector work.
        The projection weight is float32 and the residual bfloat16; the product is charged at the
        residual's 16-bit peak, as TraceLens's mHC classes charge it. A backward (``products=3``) recomputes
        the projection, whose mixes set the gates' and the Sinkhorn's derivatives, and adds its input and
        weight gradients, products of the same size."""
        result = Estimate()
        product = mm(rows, mixes, "hc_hidden", streams, weight, **{weight: 16})
        flops = 2 * shapes.value(rows) * shapes.value(mixes) * shapes.value("hc_hidden")
        add_product(shapes, result, product, products * flops)
        return result
    return estimate


def _square_sum_lower_bound(total: int, parts: int) -> int:
    return total * total // parts


def ssd_bmm_chunk(shapes: CaseShapes) -> Estimate:
    """out[c, g] = C_c B_cᵀ over each chunk's n_c tokens: 2 * n_c^2 * dstate per group."""
    tokens, chunks = shapes.symbols["n_tokens"], shapes.symbols["n_chunks"]
    flops = 2 * shapes.symbols["ngroups"] * shapes.symbols["dstate"] * _square_sum_lower_bound(tokens, chunks)
    estimate = Estimate(notes=["equal_chunk_split_lower_bound"])
    add_product(shapes, estimate, mm("1", "1", "1", "C", "B"), flops)
    return estimate


def ssd_chunk_scan(shapes: CaseShapes) -> Estimate:
    """Intra-chunk causal product (weights x x) per head; the inter-chunk C·state term is not counted."""
    tokens, chunks = shapes.symbols["n_tokens"], shapes.symbols["n_chunks"]
    pairs = tokens * tokens // (2 * chunks) + tokens // 2
    flops = 2 * shapes.symbols["num_heads"] * shapes.symbols["head_dim"] * pairs
    estimate = Estimate(notes=["equal_chunk_split_lower_bound", "inter_chunk_term_not_counted"])
    add_product(shapes, estimate, mm("1", "1", "1", "cb", "x"), flops)
    # Bytes: x, C, D and out whole; of the chunk-padded inputs only each chunk's real tokens, and of
    # cb only the causal triangle; states are skipped (the last chunk's state is never read, and a
    # chunk that starts a sequence reads none).
    whole = sum(shapes.tensor(n).nbytes for n in ("x", "C", "D", "out"))
    cb = shapes.tensor("cb")
    triangle = shapes.symbols["num_groups"] * pairs * (cb.nbytes // max(1, _count(cb.shape)))
    per_token = sum(shapes.symbols["num_heads"] * tokens * (shapes.tensor(n).nbytes // _count(shapes.tensor(n).shape))
                    for n in ("dt", "dA_cumsum"))
    estimate.bytes_override = whole + triangle + per_token
    estimate.notes.append("bytes: chunk padding, the causal half of cb and states excluded")
    return estimate


def _count(shape: tuple[int, ...]) -> int:
    count = 1
    for extent in shape:
        count *= extent
    return count


def fused_bmm_rope_kv_cache(shapes: CaseShapes) -> Estimate:
    """Per q head: q_nope (quantized to fp8 in the kernel) times w_kᵀ; rope and the cache write are bytes.

    Bytes beyond the generic rule: every head's w_k and its scale are operands of the product, and
    each token writes one [k_nope | rotated k_pe] row into the cache (the generator draws the slots
    without replacement). The cos / sin tables are read only at the tokens' positions and stay out.
    """
    estimate = Estimate(notes=["bytes: w_k and one cache row per token added to G2"])
    add_product(shapes, estimate, mm("num_q_heads * n_tokens", "kv_lora_dim", "qk_nope_head_dim", "w_k", "w_k"))
    cache = shapes.tensor("kv_cache")
    row_bytes = cache.nbytes // max(1, cache.shape[0])
    estimate.bytes_override = (generic_bytes(shapes).bytes + shapes.tensor("w_k").nbytes
                               + shapes.tensor("w_k_scale").nbytes + shapes.symbols["n_tokens"] * row_bytes)
    return estimate


def gather_kv_b_proj(shapes: CaseShapes) -> Estimate:
    """Every gathered latent row (total_kv of them) is projected by the (proj_rows x kv_lora) weight."""
    estimate = Estimate(notes=["bytes: gathered k_buffer rows only"])
    add_product(shapes, estimate, mm("total_kv", "proj_rows", "kv_lora_dim", "k_buffer", "kv_proj_weight"))
    # Only the total_kv rows named by kv_indices are read from the (much larger) block pool. The
    # per-request offsets (metadata) are not counted: output row i depends only on kv_indices[i].
    k_buffer = shapes.tensor("k_buffer")
    row_bytes = k_buffer.nbytes // max(1, k_buffer.shape[0] * k_buffer.shape[1])
    others = sum(t.nbytes for t in shapes.inputs
                 if t.name != "k_buffer" and t.role != "metadata" and not t.maybe_padded)
    estimate.bytes_override = (shapes.symbols["total_kv"] * row_bytes + others
                               + sum(t.nbytes for t in shapes.outputs))
    return estimate


def jagged_dense_bmm(shapes: CaseShapes) -> Estimate:
    """out[rows of group g] = jagged rows @ dense[g] + bias[g]; the row total is an axis.

    A group with no rows needs no dense or bias read. The rows are in some group, so at least one
    group's weights are read; the generated offsets say how many groups have rows
    (``routing_data``).
    """
    estimate = Estimate(notes=["bytes: one group's dense weights and bias"])
    add_product(shapes, estimate, mm("total_rows", "n", "k", "jagged", "dense"))
    groups = shapes.symbols["n_groups"]
    per_group = (shapes.tensor("dense").nbytes + shapes.tensor("bias").nbytes) // groups
    estimate.bytes_override = (shapes.tensor("jagged").nbytes + shapes.tensor("seq_offsets").nbytes + per_group
                               + sum(t.nbytes for t in shapes.outputs))
    return estimate


# The embedded-Gaussian non-local block differs from the dot-product one only in the energy
# nonlinearity (softmax over j instead of elu / n): the same products are necessary. Registered here
# so attention.py is untouched.
register("nonlocal_attention_gaussian",
         OperatorModel("attention/nonlocal_attention_gaussian", 1, attention.nonlocal_attention_dot))

for _name, _function in {
    "jagged_dense_bmm_broadcast_add": jagged_dense_bmm,
    "mingpt_block": mingpt_block, "mamba2_mixer": mamba2_mixer, "mamba2_mixer_backward": mamba2_mixer_backward,
    "kimi_delta_attention": kimi_delta_attention, "kimi_delta_attention_backward": kimi_delta_attention_backward,
    # GLM-5.3's safe forget gate (-5 sigmoid instead of the softplus) is vector work: the same products.
    "kimi_delta_attention_safe_gate": kimi_delta_attention,
    "kimi_delta_attention_safe_gate_backward": kimi_delta_attention_backward,
    "mamba_mixer_bcdt_norm": mamba_mixer_bcdt_norm,
    "mamba_mixer_bcdt_norm_backward": mamba_mixer_bcdt_norm_backward,
    "gated_deltanet": gated_deltanet, "gated_deltanet_backward": gated_deltanet_backward,
    "gqa_attention_block_qk_norm": gqa_attention_block_qk_norm,
    "gqa_attention_block_qk_norm_backward": gqa_attention_block_qk_norm_backward,
    "mla_attention_block": mla_attention_block,
    "mla_attention_block_backward": mla_attention_block_backward,
    "sparse_mla_attention_block": sparse_mla_attention_block,
    "sparse_mla_attention_block_backward": sparse_mla_attention_block_backward,
    "sparse_mla_attention_block_softmax_scaling": sparse_mla_attention_block_softmax_scaling,
    "sparse_mla_attention_block_softmax_scaling_nope": sparse_mla_attention_block_softmax_scaling,
    "sparse_mla_attention_block_softmax_scaling_nope_shared_kv": sparse_mla_attention_block_softmax_scaling,
    "sparse_mla_attention_block_softmax_scaling_backward": sparse_mla_attention_block_softmax_scaling_backward,
    "sparse_mla_attention_block_softmax_scaling_nope_backward": sparse_mla_attention_block_softmax_scaling_backward,
    "sparse_mla_attention_block_softmax_scaling_nope_shared_kv_backward":
        sparse_mla_attention_block_softmax_scaling_backward,
    "mhc_fused_post_pre": _mhc("fn", "mix_dim"),
    "mhc_fused_post_pre_rmsnorm": _mhc("proj_weight", "mixes"),
    # The pre block alone (DeepseekV4HyperConnection): the same projection, then the Sinkhorn and the collapse.
    "mhc_pre": _mhc("fn", "mix_dim", rows="n_tokens", streams="hidden_streams"),
    "mhc_pre_backward": _mhc("fn", "mix_dim", rows="n_tokens", streams="hidden_streams", products=3),
    # Gemma 3n's AltUp steps (Gemma3nTextAltUp.predict, .correct): only the router projection, hidden -> 4 per token,
    # of the active stream (predict) or of the layer output (correct) counts; the 4 x 4 coefficient projection and
    # the stream mixing are vector work, as mhc_pre's stream mixing.
    "altup_predict": products(mm("n_tokens", "altup_num_inputs", "hidden_size", "hidden_states",
                                 "modality_router_weight")),
    "altup_correct": products(mm("n_tokens", "altup_num_inputs", "hidden_size", "activated",
                                 "modality_router_weight")),
    # Gemma 3n's LAuReL block: the low-rank pair, hidden -> laurel_rank -> hidden per token, cheaper than the merged
    # hidden x hidden map; the norm and the residual add are vector work.
    "laurel_block": products(mm("n_tokens", "laurel_rank", "hidden_size", "hidden_states", "linear_left_weight"),
                             mm("n_tokens", "hidden_size", "laurel_rank", "hidden_states", "linear_right_weight")),
    # Their backwards recompute the router projection (its modalities set the coefficients and tanh's derivative) and
    # add its input and weight gradients, products of the same size; the per-token 4 x 4 products stay vector work.
    "altup_predict_backward": products(*3 * [mm("n_tokens", "altup_num_inputs", "hidden_size", "hidden_states",
                                                "modality_router_weight")]),
    "altup_correct_backward": products(*3 * [mm("n_tokens", "altup_num_inputs", "hidden_size", "activated",
                                                "modality_router_weight")]),
    # LAuReL's backward recomputes both products (the norm's VJP needs r, the right weight's gradient the rank-64
    # intermediate) and adds each product's input and weight gradients: six products of the same size.
    "laurel_block_backward": products(*3 * [
        mm("n_tokens", "laurel_rank", "hidden_size", "hidden_states", "linear_left_weight"),
        mm("n_tokens", "hidden_size", "laurel_rank", "hidden_states", "linear_right_weight")]),
    "ssd_bmm_chunk": ssd_bmm_chunk, "ssd_chunk_scan": ssd_chunk_scan,
    "fused_bmm_rope_kv_cache": fused_bmm_rope_kv_cache, "gather_kv_b_proj": gather_kv_b_proj,
}.items():
    register(_name, OperatorModel(f"composite/{_name}", 1, _function))
