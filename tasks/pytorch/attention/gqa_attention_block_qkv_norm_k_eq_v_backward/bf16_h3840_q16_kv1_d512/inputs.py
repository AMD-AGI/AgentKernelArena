"""Inputs of Gemma 4 12B's full-attention block (attention_k_eq_v) in a training step, and the output gradient.

The rotary tables are Gemma4UnifiedTextRotaryEmbedding's for full_attention layers ("proportional" RoPE, theta 1e6,
partial rotary factor 0.25 of the 512 channels) at positions 0 .. seq_len - 1, computed in float32 and rounded to
bfloat16 as the model passes them to every full-attention layer: the first 64 of the 256 frequencies are 1e6^(-2i /
512), the other 192 are zero, so channels 64-255 and 320-511 have cos 1 and sin 0 at every position.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.25 z), z standard normal,
normalized to unit mean square, plus a component of norm 3 along a random direction u shared by every token (the
residual stream's mean direction), all times 41, the median RMS of the trained input_layernorm weights over the 48
layers. In 4 random channels a random 1/32 of the tokens carry spikes, normal with 8 times the median channel scale
(token-sparse, so that the weight gradients' rows stay even). The q and k norms make the block independent of the
scale of 41, but every projected head's sum of squares passes float16's range (65504).

The projections are normal with the trained checkpoint's median standard deviations in the full-attention layers (q
0.0163, k 0.0163, o 0.0110). q_norm_weight and k_norm_weight are 0.25 exp(0.1 z) each, z standard normal limited to
[-4, 4]: the checkpoint's 1.0 and 0.0625 (trained, every channel of a layer has the same value) split evenly, the same
product, so that neither lies near 1, where a backward that leaves the weight out of its norm's mean term passes. Every
logit stays below 512 * R * max(q_norm_weight) * max(k_norm_weight) <= 72, where R = 1 + 361/65536 is the largest
cos^2 + sin^2 of the bfloat16 rotary tables.

In the cases whose id ends in _spreadnorm, both norm weights take two levels four times apart instead, 0.36 on the
channels where their z is positive and 0.09 elsewhere (rounded to bfloat16; the logit bound is 66.5), so that a norm
backward that puts another weight in its projection term (the other norm's, or the mean weight) changes the input and
projection gradients measurably.

Self heads: random weights give diffuse attention. 2 random query heads mix the key rows into their own query rows (a
share uniform on [0.25, 0.32]), so that a query puts a large share of its mass on its own key and a sequence's last
keys, which only its last queries read, carry key and value gradient.

grad_out is normal with standard deviation 2^-20, the gradient a token-mean loss leaves in the residual stream of a
bfloat16 training run without loss scaling, times 2^12 (a token-sum loss's) on a fair coin per draw, drawn after every
other input but the zero rows; then a random 1/64 of the tokens, none at a sequence's first position or its last 32 and
at least one per draw, get zero rows (tokens left out of the loss).

In the cases whose id ends in _hardtail, the batch's last 256 tokens (counted over the flattened batch) carry 16 times
that gradient, its last 4 tokens a further 4 times, and no zero rows, so that a partial block of 1 to 255 tokens left
out of the end of the batch shows in the weight gradients at the largest sizes, the key projection's included (the last
keys are read by the last queries only). In the cases whose id ends in _seqtail, every sequence's last 4 tokens carry 16
times that gradient, so that each sequence's last queries, and its last keys, weigh more in the gradients' sums. Neither
structure draws a random number.
"""
import torch

ROPE_THETA = 1000000.0  # rope_parameters["full_attention"]["rope_theta"]
PARTIAL_ROTARY_FACTOR = 0.25
CHANNEL_SPREAD = 0.25
SPIKE_CHANNELS = 4
SPIKE_FRACTION = 1 / 32  # of the tokens, per spike channel
SPIKE_SCALE = 8.0  # times the median channel scale
SHARED_NORM = 3.0
HIDDEN_RMS = 41.0  # median over the 48 layers of the trained input_layernorm weights' RMS
WEIGHT_STD = {"q_proj_weight": 0.0163, "k_proj_weight": 0.0163, "o_proj_weight": 0.0110}
Q_NORM = 0.25  # the checkpoint's 1.0 and 0.0625 split evenly: the same product, neither near 1
K_NORM = 0.25
NORM_SPREAD = 0.1
NORM_Z_LIMIT = 4.0  # keeps 512 * R * max(q_norm_weight) * max(k_norm_weight) at most 72
SELF_HEADS = 2
SELF_RANGE = (0.25, 0.32)  # share of a self head's query rows taken from the key rows
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's, on a fair coin per draw
QUIET_FRACTION = 1 / 64  # tokens left out of the loss: zero output-gradient rows
QUIET_GUARD = 32  # no zero rows in each sequence's last QUIET_GUARD tokens
HARD_TAIL = 256  # _hardtail cases: the batch's last HARD_TAIL tokens carry HARD_SCALE times the output gradient,
HARD_SCALE = 16.0
HARD_END = 4  # and its last HARD_END tokens a further HARD_END_SCALE times
HARD_END_SCALE = 4.0
SEQ_TAIL = 4  # _seqtail cases: every sequence's last SEQ_TAIL tokens carry SEQ_SCALE times the output gradient
SEQ_SCALE = 16.0
SPREAD_NORM = (0.36, 0.09)  # _spreadnorm cases: norm weights on the channels with z > 0 and z <= 0


def _unit(n, generator, device):
    u = torch.randn(n, generator=generator, device=device)
    return u / u.norm()


def rotary_tables(length, dim, device):
    """Gemma4UnifiedTextRotaryEmbedding.forward for full_attention ("proportional" RoPE) at positions 0 .. length - 1:
    [length, dim] cos and sin in bfloat16 (attention scaling 1)."""
    rope_angles = int(PARTIAL_ROTARY_FACTOR * dim // 2)
    inv_freq_rotated = 1.0 / (ROPE_THETA ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.int64).to(
        dtype=torch.float) / dim))
    inv_freq = torch.cat((inv_freq_rotated, torch.zeros(dim // 2 - rope_angles, dtype=torch.float32)))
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
                        ("o_proj_weight", (hidden, heads * dim))):
        weights[name] = torch.randn(shape, generator=generator, device=device).mul_(WEIGHT_STD[name])

    # Self heads: query rows that read their own token's key.
    readers = torch.randperm(heads, generator=generator, device=device)[:SELF_HEADS].tolist()
    shares = torch.rand(SELF_HEADS, generator=generator, device=device).mul_(SELF_RANGE[1] - SELF_RANGE[0])
    shares += SELF_RANGE[0]
    group = heads // kv_heads
    for h, c in zip(sorted(readers), shares.tolist()):
        g = h // group
        rows = slice(h * dim, (h + 1) * dim)
        key_rows = weights["k_proj_weight"][g * dim:(g + 1) * dim]
        weights["q_proj_weight"][rows] = ((1 - c * c) ** 0.5 * weights["q_proj_weight"][rows]
                                          + c * key_rows * (WEIGHT_STD["q_proj_weight"] / WEIGHT_STD["k_proj_weight"]))

    z = torch.randn(2, dim, generator=generator, device=device).clamp_(-NORM_Z_LIMIT, NORM_Z_LIMIT)
    q_norm = z[0].mul(NORM_SPREAD).exp_().mul_(Q_NORM)
    k_norm = z[1].mul(NORM_SPREAD).exp_().mul_(K_NORM)
    if case["id"].endswith("_spreadnorm"):
        # Two levels four times apart, by the sign of the same z: no random number is drawn.
        q_norm = torch.where(z[0] > 0, SPREAD_NORM[0], SPREAD_NORM[1])
        k_norm = torch.where(z[1] > 0, SPREAD_NORM[0], SPREAD_NORM[1])
    cos, sin = rotary_tables(length, dim, device)

    grad_out = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if case["id"].endswith("_hardtail"):
        grad_out.view(-1, hidden)[-HARD_TAIL:] *= HARD_SCALE
        grad_out.view(-1, hidden)[-HARD_END:] *= HARD_END_SCALE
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
