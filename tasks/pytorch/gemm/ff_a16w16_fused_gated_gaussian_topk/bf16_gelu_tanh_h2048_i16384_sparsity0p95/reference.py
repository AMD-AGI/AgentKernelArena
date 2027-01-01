"""Float64 reference of the Gemma 3n activation-sparse gated MLP (Gemma3nTextMLP.forward of layers 0-9, with
_gaussian_topk), used only for correctness.

The MLP acts on each token alone, so it runs a chunk of tokens at a time to bound the float64 intermediates.
"""
import math

import torch

CHUNK_TOKENS = 4096
GELU_TANH_SCALE = math.sqrt(2.0 / math.pi)
GELU_TANH_CUBIC = 0.044715
# Normal(0, 1).icdf(0.95) in float32 is 1.6448536; the module casts it to the input's dtype, bfloat16: 1.6484375.
STD_MULTIPLIER = 1.6484375


def _gelu_tanh(g):
    # ACT2FN["gelu_pytorch_tanh"]: 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3)))
    return 0.5 * g * (1.0 + torch.tanh(GELU_TANH_SCALE * (g + GELU_TANH_CUBIC * g * g * g)))


def _gaussian_topk(gate, std_multiplier):
    # relu(gate - (mean + std_multiplier * std)), mean and population std over the intermediate axis of each token
    mean = gate.mean(-1, keepdim=True)
    std = (gate - mean).square().mean(-1, keepdim=True).sqrt()
    return torch.relu(gate - (mean + std * std_multiplier))


def _forward(x, w_up, w_down, std_multiplier):
    intermediate = w_down.shape[0]
    w_gate64 = w_up[:intermediate].double()  # gate_proj.weight
    w_up64 = w_up[intermediate:].double()  # up_proj.weight
    w_down64 = w_down.double()  # down_proj.weight^T
    out = torch.empty(x.shape, dtype=w_down64.dtype, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        x64 = x[rows].double()
        active = _gaussian_topk(x64 @ w_gate64.T, std_multiplier)
        out[rows] = (_gelu_tanh(active) * (x64 @ w_up64.T)) @ w_down64
        del x64, active
    return out


def reference(*, x, w_up, w_down):
    return _forward(x, w_up, w_down, STD_MULTIPLIER)
