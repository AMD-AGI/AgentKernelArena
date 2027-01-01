"""Inputs of Gemma 4 12B's full-attention block (attention_k_eq_v) in a training step.

The rotary tables are Gemma4UnifiedTextRotaryEmbedding's for full_attention layers ("proportional" RoPE, theta 1e6,
partial rotary factor 0.25 of the 512 channels) at positions 0 .. seq_len - 1, computed in float32 and rounded to
bfloat16 as the model passes them to every full-attention layer: the first 64 of the 256 frequencies are 1e6^(-2i /
512), the other 192 are zero, so channels 64-255 and 320-511 have cos 1 and sin 0 at every position.

hidden_states is the input RMS norm's output: normal, each channel scaled by exp(0.5 z), z standard normal, with 4
random outlier channels at 8 times the median scale, normalized to unit mean square, plus a component of norm 3 along
a random direction u shared by every token (the residual stream's mean direction), all times 41, the median RMS of the
trained input_layernorm weights over the 48 layers. The q and k norms make the block's output independent of that
scale, but every projected head's sum of squares passes float16's range (65504).

The projections are normal with the trained checkpoint's median standard deviations in the full-attention layers (q
0.0163, k 0.0163, o 0.0110). q_norm_weight and k_norm_weight are m exp(0.1 z) with the checkpoint's m (1.0 and 0.0625;
trained, every channel of a layer has the same value) and z standard normal limited to [-4, 4], so that every logit
stays below 512 * R * max(q_norm_weight) * max(k_norm_weight) <= 72, where R = 1 + 361/65536 is the largest
cos^2 + sin^2 of the bfloat16 rotary tables.

Self heads: random weights give diffuse attention. 2 random query heads mix the key rows into their own query rows (a
share uniform on [0.25, 0.32]), so that a query puts a large share of its mass on its own key, a sequence's last keys
matter to its last queries, and a query that reads another sequence's keys or another position's key changes its
output. The other heads spread their mass over the causal prefix, most of it far from the query.
"""
import torch

ROPE_THETA = 1000000.0  # rope_parameters["full_attention"]["rope_theta"]
PARTIAL_ROTARY_FACTOR = 0.25
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0  # times the median channel scale
SHARED_NORM = 3.0
HIDDEN_RMS = 41.0  # median over the 48 layers of the trained input_layernorm weights' RMS
WEIGHT_STD = {"q_proj_weight": 0.0163, "k_proj_weight": 0.0163, "o_proj_weight": 0.0110}
Q_NORM = 1.0
K_NORM = 0.0625
NORM_SPREAD = 0.1
NORM_Z_LIMIT = 4.0  # keeps 512 * R * max(q_norm_weight) * max(k_norm_weight) at most 72
SELF_HEADS = 2
SELF_RANGE = (0.25, 0.32)  # share of a self head's query rows taken from the key rows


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
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    scale[outliers] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    shared = _unit(hidden, generator, device)
    states = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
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
    cos, sin = rotary_tables(length, dim, device)
    return {"hidden_states": hidden_states, "cos": cos, "sin": sin,
            **{name: w.to(torch.bfloat16) for name, w in weights.items()},
            "q_norm_weight": q_norm.to(torch.bfloat16), "k_norm_weight": k_norm.to(torch.bfloat16)}
