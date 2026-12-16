"""High-precision Qwen3-Next Gated DeltaNet decode-step reference (float64), used only for correctness."""
import torch

SEQUENCES_PER_STEP = 32  # bounds the float64 state temporaries
SOFTPLUS_THRESHOLD = 20.0
L2_EPS = 1e-6
NORM_EPS = 1e-6


def reference(*, projected_qkvz, projected_ba, conv_state, ssm_state, ssm_state_indices, conv_weight, A_log,
              dt_bias, norm_weight):
    B = projected_qkvz.shape[0]
    HV, V, K = ssm_state.shape[1:]
    conv_dim = conv_state.shape[1]
    H = (conv_dim - HV * V) // (2 * K)
    rep = HV // H
    device = projected_qkvz.device
    out = torch.zeros(B, HV, V, dtype=torch.float64, device=device)
    next_conv = conv_state.double().clone()
    final = ssm_state.double().clone()
    slots = ssm_state_indices.long()
    weight = conv_weight.double()
    for start in range(0, B, SEQUENCES_PER_STEP):
        rows = torch.arange(start, min(start + SEQUENCES_PER_STEP, B), device=device)
        rows = rows[slots[rows] >= 0]
        if rows.numel() == 0:
            continue
        n = rows.numel()
        # Per key head: [q (K) | k (K) | v (rep x V) | z (rep x V)] and [b (rep) | a (rep)].
        groups = projected_qkvz[rows].double().reshape(n, H, -1)
        gq, gk, gv, gz = groups.split((K, K, rep * V, rep * V), -1)
        mixed = torch.cat([gq.reshape(n, -1), gk.reshape(n, -1), gv.reshape(n, -1)], -1)
        z = gz.reshape(n, HV, V)
        b, a = (t.reshape(n, HV) for t in projected_ba[rows].double().reshape(n, H, 2 * rep).split(rep, -1))
        window = torch.cat([conv_state[slots[rows]].double(), mixed[..., None]], -1)  # [n, conv_dim, width]
        pre = (window * weight).sum(-1)
        convolved = pre * torch.sigmoid(pre)
        next_conv[slots[rows]] = window[..., 1:]
        q = convolved[:, :H * K].reshape(-1, H, K).repeat_interleave(rep, dim=1)       # [n, HV, K]
        k = convolved[:, H * K:2 * H * K].reshape(-1, H, K).repeat_interleave(rep, dim=1)
        v = convolved[:, 2 * H * K:].reshape(-1, HV, V)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + L2_EPS) * K ** -0.5
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + L2_EPS)
        gate = a + dt_bias.double()
        softplus = torch.where(gate <= SOFTPLUS_THRESHOLD, torch.log1p(torch.exp(gate)), gate)
        decay = torch.exp(-torch.exp(A_log.double()) * softplus)                        # exp(g), [n, HV]
        beta = torch.sigmoid(b)
        state = ssm_state[slots[rows]].double() * decay[:, :, None, None]              # [n, HV, V, K]
        delta = (v - (state * k[:, :, None, :]).sum(-1)) * beta[:, :, None]
        state = state + delta[..., None] * k[:, :, None, :]
        core = (state * q[:, :, None, :]).sum(-1)                                       # [n, HV, V]
        final[slots[rows]] = state
        normed = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + NORM_EPS) * norm_weight.double()
        out[rows] = normed * z * torch.sigmoid(z)
    return {"out": out.reshape(B, HV * V), "conv_state": next_conv, "ssm_state": final}
