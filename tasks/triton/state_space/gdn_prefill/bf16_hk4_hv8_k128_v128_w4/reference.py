"""High-precision Qwen3-Next Gated DeltaNet prefill reference (float64), used only for correctness."""
import torch

SOFTPLUS_THRESHOLD = 20.0
L2_EPS = 1e-6
NORM_EPS = 1e-6


def reference(*, projected_qkvz, projected_ba, conv_state, ssm_state, query_start_loc, cache_indices,
              has_initial_state, max_seq_len, conv_weight, A_log, dt_bias, norm_weight):
    T = projected_qkvz.shape[0]
    HV, V, K = ssm_state.shape[1:]
    conv_dim, history = conv_state.shape[1:]
    H = (conv_dim - HV * V) // (2 * K)
    rep = HV // H
    out = torch.zeros(T, HV, V, dtype=torch.float64, device=projected_qkvz.device)
    next_conv = conv_state.double().clone()
    final = ssm_state.double().clone()
    weight = conv_weight.double()
    width = weight.shape[1]
    # Per key head: [q (K) | k (K) | v (rep x V) | z (rep x V)] and [b (rep) | a (rep)].
    groups = projected_qkvz.double().reshape(T, H, -1)
    gq, gk, gv, gz = groups.split((K, K, rep * V, rep * V), -1)
    mixed = torch.cat([gq.reshape(T, -1), gk.reshape(T, -1), gv.reshape(T, -1)], -1)
    z = gz.reshape(T, HV, V)
    b, a = (t.reshape(T, HV) for t in projected_ba.double().reshape(T, H, 2 * rep).split(rep, -1))
    gate = a + dt_bias.double()
    softplus = torch.where(gate <= SOFTPLUS_THRESHOLD, torch.log1p(torch.exp(gate)), gate)
    decay = torch.exp(-torch.exp(A_log.double()) * softplus)                         # exp(g), [T, HV]
    beta = torch.sigmoid(b)
    bounds = query_start_loc.tolist()
    for i, (slot, initial) in enumerate(zip(cache_indices.tolist(), has_initial_state.tolist())):
        start, end = bounds[i], bounds[i + 1]
        length = end - start
        prior = conv_state[slot].double() if initial else torch.zeros_like(next_conv[slot])
        window = torch.cat([prior, mixed[start:end].T], 1)                             # [conv_dim, 3 + L]
        next_conv[slot] = window[:, -history:]
        pre = sum(weight[:, j:j + 1] * window[:, j:j + length] for j in range(width)).T
        convolved = pre * torch.sigmoid(pre)                                            # [L, conv_dim]
        q = convolved[:, :H * K].reshape(length, H, K).repeat_interleave(rep, dim=1)  # [L, HV, K]
        k = convolved[:, H * K:2 * H * K].reshape(length, H, K).repeat_interleave(rep, dim=1)
        v = convolved[:, 2 * H * K:].reshape(length, HV, V)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + L2_EPS) * K ** -0.5
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + L2_EPS)
        state = ssm_state[slot].double().clone()                                        # [HV, V, K]
        for t in range(length):
            state *= decay[start + t][:, None, None]
            delta = (v[t] - torch.einsum("hvk,hk->hv", state, k[t])) * beta[start + t][:, None]
            state += delta[..., None] * k[t][:, None, :]
            out[start + t] = torch.einsum("hvk,hk->hv", state, q[t])
        final[slot] = state
    normed = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + NORM_EPS) * norm_weight.double()
    return {"out": (normed * z * torch.sigmoid(z)).reshape(T, HV * V), "conv_state": next_conv,
            "ssm_state": final}
