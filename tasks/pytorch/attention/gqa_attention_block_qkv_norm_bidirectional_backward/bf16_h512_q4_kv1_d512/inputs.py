"""Inputs of EmbeddingGemma 2's full-attention block in a training step of its text encoder, and the output gradient.

The rotary tables are EmbeddingGemma2RotaryEmbedding's for full_attention layers (default RoPE, theta 1e6, over all 512
channels of a head) at positions 0 .. seq_len - 1, computed in float32 and rounded to bfloat16, as
EmbeddingGemma2TextModel passes them to every full-attention layer.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.25 z), z standard normal,
normalized to unit mean square, plus a component of norm 3 along a random direction u shared by every token (the
residual stream's mean direction), all times 3 (the trained input_layernorm weights of the full-attention layers have
medians 2.45 to 3.37). In 4 random channels a random 1/32 of the tokens carry spikes, normal with 8 times the median
channel scale (token-sparse, so that the weight gradients' rows stay even).

The projections are normal with standard deviations 0.043 (q), 0.034 (k), 0.045 (v) and 0.0228 (o); the trained
checkpoint's full-attention layers have 0.0423 to 0.0461 for q, k and v, whose scale the norms remove, and 0.0212 to
0.0231 for o. q_norm_weight and k_norm_weight are 0.25 exp(0.1 z) each, z standard normal limited
to [-4, 4]: the checkpoint's 1.0 and 0.0625 (trained, every channel of a layer has about the same value) split evenly,
the same product, so that neither lies near 1, where a backward that leaves the weight out of its norm's mean term
passes. Every logit stays below 512 * R * max(q_norm_weight) * max(k_norm_weight) <= 72, where R = 1 + 361/65536 is
the largest cos^2 + sin^2 of the bfloat16 rotary tables.

Self heads: random weights give diffuse attention. 2 random query heads mix the key rows into their own query rows (a
share uniform on [0.25, 0.32]), so that a query puts a large share of its mass on its own key: a query that is not
computed, a key that is left out and a query that reads another sequence's or another position's key all change the
self heads' rows. The other 2 heads spread their mass over the whole sequence.

In the cases whose id contains _sharp, the first self head's query rows are its key rows (share 1) and the second's are
left as drawn (share 0), and the norm weights are exp(0.02 z) (the same z) in the ratio Q_NORM : K_NORM, scaled so that
512 * R * max(q_norm_weight) * max(k_norm_weight) is 71.5 before their bfloat16 rounding: that head's own-key logits
come near the domain's edge of 72. No random number is drawn for it.

grad_out is normal with standard deviation 2^-20, the gradient a token-mean loss leaves in the residual stream of a
bfloat16 training run without loss scaling, times 2^12 (a token-sum loss's) on a fair coin per draw, drawn after every
other input but the zero rows; then a random 1/64 of the tokens, none at a sequence's first position or its last 32 and
at least one per draw, get zero rows (tokens left out of the loss). In the cases whose id ends in _seqtail, every
sequence's last 4 tokens carry 16 times that gradient (no random number is drawn for it), so that each sequence's last
queries, and its last keys, which those queries read most, weigh more in the gradients' sums.
"""
import torch

ROPE_THETA = 1000000.0  # rope_parameters["full_attention"]["rope_theta"]
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_FRACTION = 1 / 32  # of the tokens, per spike channel
SPIKE_SCALE = 8.0  # times the median channel scale
SHARED_NORM = 3.0
HIDDEN_RMS = 3.0  # the trained input_layernorm weights' medians are 2.45 to 3.37 in the full-attention layers
WEIGHT_STD = {"q_proj_weight": 0.043, "k_proj_weight": 0.034, "v_proj_weight": 0.045, "o_proj_weight": 0.0228}
Q_NORM = 0.25  # the checkpoint's 1.0 and 0.0625 split evenly: the same product, neither near 1
K_NORM = 0.25
NORM_SPREAD = 0.1
NORM_Z_LIMIT = 4.0  # keeps 512 * R * max(q_norm_weight) * max(k_norm_weight) at most 72
SELF_HEADS = 2
SELF_RANGE = (0.25, 0.32)  # share of a self head's query rows taken from the key rows
TABLE_R = 1 + 361 / 65536  # the largest cos^2 + sin^2 of the bfloat16 rotary tables
SHARP_BOUND = 71.5  # _sharp cases: 512 * TABLE_R * max(q_norm_weight) * max(k_norm_weight), near the domain's 72
SHARP_SPREAD = 0.02  # _sharp cases: the norm weights' log spread
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, on a fair coin per draw
QUIET_FRACTION = 1 / 64  # tokens left out of the loss: zero output-gradient rows
QUIET_GUARD = 32  # no zero rows in each sequence's last QUIET_GUARD tokens
SEQ_TAIL = 4  # _seqtail cases: every sequence's last SEQ_TAIL tokens carry SEQ_SCALE times the output gradient
SEQ_SCALE = 16.0


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """EmbeddingGemma2RotaryEmbedding.forward for full_attention at positions 0 .. length - 1: [length, dim] cos and
    sin in bfloat16 (attention scaling 1)."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[0].to(torch.bfloat16), emb.sin()[0].to(torch.bfloat16)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    shared = _unit(hidden, generator, device)
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    spiked = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    hits = torch.rand(batch, length, SPIKE_CHANNELS, generator=generator, device=device) < SPIKE_FRACTION
    spikes = torch.randn(batch, length, SPIKE_CHANNELS, generator=generator, device=device)
    states[..., spiked] = torch.where(hits, spikes.mul_(SPIKE_SCALE * scale.median()), states[..., spiked])
    del hits, spikes
    hidden_states = states.add_(SHARED_NORM * shared).mul_(HIDDEN_RMS).to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])

    # Self heads: query rows that read their own token's key.
    readers = torch.randperm(heads, generator=generator, device=device)[:SELF_HEADS].tolist()
    shares = torch.rand(SELF_HEADS, generator=generator, device=device).mul_(SELF_RANGE[1] - SELF_RANGE[0])
    shares += SELF_RANGE[0]
    group = heads // kv_heads
    sharp = "_sharp" in case["id"]
    for i, (h, c) in enumerate(zip(sorted(readers), shares.tolist())):
        if sharp:
            # _sharp: the first self head's query rows are its key rows, the second's are left as drawn.
            c = 1.0 if i == 0 else 0.0
        g = h // group
        rows = slice(h * dim, (h + 1) * dim)
        key_rows = weights["k_proj_weight"][g * dim:(g + 1) * dim]
        weights["q_proj_weight"][rows] = ((1 - c * c) ** 0.5 * weights["q_proj_weight"][rows]
                                          + c * key_rows * (WEIGHT_STD["q_proj_weight"] / WEIGHT_STD["k_proj_weight"]))

    z = torch.randn(2, dim, generator=generator, device=device).clamp_(-NORM_Z_LIMIT, NORM_Z_LIMIT)
    q_norm = z[0].mul(NORM_SPREAD).exp_().mul_(Q_NORM)
    k_norm = z[1].mul(NORM_SPREAD).exp_().mul_(K_NORM)
    if sharp:
        # Nearly constant norm weights (as trained), in the ratio above, scaled so that the logit bound is SHARP_BOUND.
        q_norm = z[0].mul(SHARP_SPREAD).exp_()
        k_norm = z[1].mul(SHARP_SPREAD).exp_()
        scale = (SHARP_BOUND / (dim * TABLE_R * float(q_norm.max()) * float(k_norm.max()) * Q_NORM * K_NORM)) ** 0.5
        q_norm.mul_(Q_NORM * scale)
        k_norm.mul_(K_NORM * scale)
    cos, sin = rotary_tables(length, dim, device)

    grad_out = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if case["id"].endswith("_seqtail"):
        grad_out[:, -SEQ_TAIL:] *= SEQ_SCALE
    # The loss's reduction, a fair coin per draw, then the tokens left out of the loss.
    if float(torch.rand(1, generator=generator, device=device)) < 0.5:
        grad_out *= TOKEN_SUM_SCALE
    quiet = torch.rand(batch, length, generator=generator, device=device) < QUIET_FRACTION
    quiet[:, :1] = False
    quiet[:, -QUIET_GUARD:] = False
    if not bool(quiet.any()):
        quiet[0, length // 2] = True
    grad_out[quiet] = 0
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
