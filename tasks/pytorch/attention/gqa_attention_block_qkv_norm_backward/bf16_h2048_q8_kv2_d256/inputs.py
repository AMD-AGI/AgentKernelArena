"""Inputs of Gemma 3n E4B's full-attention block in a training step (the full-attention layers that compute their own
keys and values), and the output gradient.

The rotary tables are Gemma3nRotaryEmbedding's for full_attention layers (default RoPE, theta 1e6, over all 256
channels) at positions 0 .. seq_len - 1, computed in float32 and rounded to bfloat16 as the model passes them to every
full-attention layer.

hidden_states is the input RMS norm's output, with the norm's weight at its initialization (ones; the checkpoint's
license keeps its statistics out of the Census): normal, each channel scaled by exp(0.25 z), z standard normal,
normalized to unit mean square, plus a component of norm 3 along a random direction u shared by every token (the
residual stream's mean direction). In 4 random channels a random 1/32 of the tokens carry spikes, normal with 8 times
the median channel scale (token-sparse, so that the weight gradients' rows stay even).

The projections are normal with the config's initializer_range, 0.02. q_norm_weight is 0.5 exp(0.1 z) and
k_norm_weight 0.25 exp(0.1 z): their product, about 0.125, keeps a random query-key pair's logit at a standard deviation
of about 2, as attention in a trained model stays moderate (with both at their initialization 1 it would be 16 and
nearly every row one-hot); with neither weight's mean near 1, a norm backward that leaves the weight out of its mean term
(mean(dy * xhat) for mean(w * dy * xhat)) fails. Every logit stays below 256 * R * max(q_norm_weight) *
max(k_norm_weight), where R = 1 + 361/65536 is the bfloat16 rotary tables' largest cos^2 + sin^2, below 88.7, where exp
overflows float32.

Long-range heads: in 1 random key/value head, two rotary pairs (i, i + 128) of the keys and of 2 of its 4 query heads
read u (a component of norm 1 added to their random entries) at fixed phases (pair 60, period 4080 positions, and pair
72, period 14900) that put the largest term of their logits at distance 3000, so these heads favour keys 2000 to 4000
positions back, and a query closer than that to the start of its sequence favours the oldest keys.

Self heads: in the other key/value head, 2 of its 4 query heads add m times that head's key rows to their own query
rows (m uniform on [0.3, 0.5]), so a query puts a large share of its mass on its own key and a sequence's last keys,
which only its last queries read, carry key and value gradient.

grad_out is normal with standard deviation 2^-20, the gradient a token-mean loss leaves in the residual stream of a
bfloat16 training run without loss scaling, times 2^12 (a token-sum loss's) on a fair coin per draw, drawn after every
other input; then a random 1/64 of the tokens, none at a sequence's first position or its last 32 and at least one per
draw, get zero rows (tokens left out of the loss).

In the cases whose id ends in _hardtail, the batch's last 256 tokens (counted over the flattened batch) carry 16 times
that gradient and no zero rows, so that a partial block of 1 to 255 tokens left out of the end of the batch shows in the
weight gradients at the largest sizes. In the cases whose id ends in _seqtail, every sequence's last 4 tokens carry 16
times that gradient, so that each sequence's last queries, and its last keys, weigh more in the gradients' sums. Neither
structure draws a random number."""
import math

import torch

ROPE_THETA = 1000000.0  # rope_parameters["full_attention"]["rope_theta"]
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_FRACTION = 1 / 32  # of the tokens, per spike channel
SPIKE_SCALE = 8.0  # times the median channel scale
SHARED_NORM = 3.0
WEIGHT_STD = 0.02  # initializer_range
Q_NORM = 0.5
K_NORM = 0.25
NORM_SPREAD = 0.1
EDGE_KV_HEADS = 1
EDGE_QUERY_HEADS = 2  # of the edge key/value head's query heads
EDGE_PAIRS = (60, 72)  # rotary pairs with periods 4080 and 14900 positions
EDGE_STRENGTH = 1.0  # norm of an edge row's component along u, added to its random entries
EDGE_DISTANCE = 3000.0
SELF_KV_HEADS = 1
SELF_QUERY_HEADS = 2  # of the self key/value head's query heads
SELF_MIX = (0.3, 0.5)  # share of the key rows mixed into a self head's query rows
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, on a fair coin per draw
QUIET_FRACTION = 1 / 64  # tokens left out of the loss: zero output-gradient rows
QUIET_GUARD = 32  # no zero rows in each sequence's last QUIET_GUARD tokens
HARD_TAIL = 256  # _hardtail cases: the batch's last HARD_TAIL tokens carry HARD_SCALE times the output gradient
HARD_SCALE = 16.0
SEQ_TAIL = 4  # _seqtail cases: every sequence's last SEQ_TAIL tokens carry SEQ_SCALE times the output gradient
SEQ_SCALE = 16.0


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """Gemma3nRotaryEmbedding.forward for full_attention at positions 0 .. length - 1: [length, dim] cos and sin
    in bfloat16 (attention scaling 1)."""
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    positions = torch.arange(length, device=device)[None]
    freqs = positions[..., None].float() * inv_freq.to(device=device, dtype=torch.float)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos()[0].to(torch.bfloat16), emb.sin()[0].to(torch.bfloat16)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads, kv_heads, dim = axes["num_attention_heads"], axes["num_key_value_heads"], axes["head_dim"]
    group, half = heads // kv_heads, dim // 2

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale /= scale.square().mean().sqrt()
    shared = _unit(hidden, generator, device)
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    spiked = torch.randperm(hidden, generator=generator, device=device)[:SPIKE_CHANNELS]
    hits = torch.rand(batch, length, SPIKE_CHANNELS, generator=generator, device=device) < SPIKE_FRACTION
    spikes = torch.randn(batch, length, SPIKE_CHANNELS, generator=generator, device=device)
    states[..., spiked] = torch.where(hits, spikes.mul_(SPIKE_SCALE * scale.median()), states[..., spiked])
    del hits, spikes
    hidden_states = states.add_(SHARED_NORM * shared).to(torch.bfloat16)
    del states

    weights = {}
    for name, shape in (("q_proj_weight", (heads * dim, hidden)), ("k_proj_weight", (kv_heads * dim, hidden)),
                        ("v_proj_weight", (kv_heads * dim, hidden)), ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD)

    edge = torch.randperm(kv_heads, generator=generator, device=device)[:EDGE_KV_HEADS].tolist()
    for g in edge:
        readers = torch.randperm(group, generator=generator, device=device)[:EDGE_QUERY_HEADS].tolist()
        rows = {"k_proj_weight": [g], "q_proj_weight": [g * group + j for j in readers]}
        for pair in EDGE_PAIRS:
            theta = ROPE_THETA ** (-2 * pair / dim)
            phase_k = float(torch.rand(1, generator=generator, device=device)) * 2 * math.pi
            # q . k over the pair is |z_q| |z_k| cos(d theta + phase_q - phase_k) at distance d: largest at d = 3000.
            phases = {"k_proj_weight": phase_k, "q_proj_weight": phase_k - EDGE_DISTANCE * theta}
            for name, row_heads in rows.items():
                for h in row_heads:
                    for channel, part in ((pair, math.cos), (pair + half, math.sin)):
                        weights[name][h * dim + channel].add_(EDGE_STRENGTH * part(phases[name]) * shared)

    # Self heads: query rows that read their own token's key.
    own = [g for g in range(kv_heads) if g not in edge][:SELF_KV_HEADS]
    for g in own:
        readers = torch.randperm(group, generator=generator, device=device)[:SELF_QUERY_HEADS].tolist()
        mix = torch.rand(SELF_QUERY_HEADS, generator=generator, device=device).mul_(SELF_MIX[1] - SELF_MIX[0])
        mix += SELF_MIX[0]
        for j, m in zip(readers, mix.tolist()):
            h = g * group + j
            weights["q_proj_weight"][h * dim:(h + 1) * dim].add_(m * weights["k_proj_weight"][g * dim:(g + 1) * dim])

    q_norm = torch.randn(dim, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(Q_NORM)
    k_norm = torch.randn(dim, generator=generator, device=device).mul_(NORM_SPREAD).exp_().mul_(K_NORM)
    cos, sin = rotary_tables(length, dim, device)

    grad_out = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if case["id"].endswith("_hardtail"):
        grad_out.view(-1, hidden)[-HARD_TAIL:] *= HARD_SCALE
    if case["id"].endswith("_seqtail"):
        grad_out[:, -SEQ_TAIL:] *= SEQ_SCALE
    # The loss's reduction, a fair coin per draw, then the tokens left out of the loss.
    if float(torch.rand(1, generator=generator, device=device)) < 0.5:
        grad_out *= TOKEN_SUM_SCALE
    quiet = torch.rand(batch, length, generator=generator, device=device) < QUIET_FRACTION
    quiet[:, :1] = False
    quiet[:, -QUIET_GUARD:] = False
    if case["id"].endswith("_hardtail"):
        quiet.view(-1)[-HARD_TAIL:] = False
    if not bool(quiet.any()):
        quiet[0, length // 2] = True
    grad_out[quiet] = 0
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16),
            "grad_out": grad_out.to(torch.bfloat16)}
