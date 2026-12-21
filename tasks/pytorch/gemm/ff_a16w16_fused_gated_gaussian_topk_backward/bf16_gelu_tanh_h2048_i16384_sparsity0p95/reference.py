"""Float64 reference of the Gemma 3n activation-sparse gated MLP backward (the vector-Jacobian product of
Gemma3nTextMLP in layers 0-9, with _gaussian_topk), used only for correctness.

torch.autograd.grad through the float64 forward, a chunk of tokens at a time: the MLP acts on each token alone (the
cutoff's statistics are taken over each token's own gates), so grad_x is computed per chunk and the weight gradients
add up over the chunks. The gradient flows through the cutoff's mean and standard deviation, as in the module.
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


def _gaussian_topk(gate):
    # relu(gate - (mean + std_multiplier * std)), mean and population std over the intermediate axis of each token
    mean = gate.mean(-1, keepdim=True)
    std = (gate - mean).square().mean(-1, keepdim=True).sqrt()
    return torch.relu(gate - (mean + std * STD_MULTIPLIER))


def _forward(x, w_gate, w_up, w_down):
    # gate_proj, up_proj, down_proj; w_down is stored [intermediate, hidden], the transpose of down_proj.weight
    return (_gelu_tanh(_gaussian_topk(x @ w_gate.T)) * (x @ w_up.T)) @ w_down


def reference(*, x, w_up, w_down, grad_out):
    intermediate = w_down.shape[0]
    w_up64 = w_up.double().requires_grad_()
    w_down64 = w_down.double().requires_grad_()
    grad_x = torch.empty(x.shape, dtype=w_up64.dtype, device=x.device)
    grad_w_up = torch.zeros(w_up.shape, dtype=w_up64.dtype, device=x.device)
    grad_w_down = torch.zeros(w_down.shape, dtype=w_up64.dtype, device=x.device)
    with torch.enable_grad():
        for start in range(0, x.shape[0], CHUNK_TOKENS):
            rows = slice(start, start + CHUNK_TOKENS)
            x64 = x[rows].double().requires_grad_()
            out = _forward(x64, w_up64[:intermediate], w_up64[intermediate:], w_down64)
            gx, gw_up, gw_down = torch.autograd.grad(out, (x64, w_up64, w_down64), grad_out[rows].double())
            grad_x[rows] = gx
            grad_w_up += gw_up
            grad_w_down += gw_down
            del x64, out, gx, gw_up, gw_down
    return {"grad_x": grad_x, "grad_w_up": grad_w_up, "grad_w_down": grad_w_down}
