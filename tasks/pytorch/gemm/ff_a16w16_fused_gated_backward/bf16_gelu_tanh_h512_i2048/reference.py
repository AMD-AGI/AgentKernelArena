"""Float64 reference of the EmbeddingGemma 2 gated MLP backward (the vector-Jacobian product of EmbeddingGemma2MLP), used only for
correctness.

torch.autograd.grad through the float64 forward (EmbeddingGemma2MLP.forward), a chunk of tokens at a time: the MLP acts on each
token alone, so grad_x is computed per chunk and the weight gradients add up over the chunks. w_up stacks
gate_proj.weight over up_proj.weight; w_down is down_proj.weight transposed.
"""
import math

import torch

CHUNK_TOKENS = 8192
GELU_TANH_SCALE = math.sqrt(2.0 / math.pi)
GELU_TANH_CUBIC = 0.044715


def _gelu_tanh(g):
    # ACT2FN["gelu_pytorch_tanh"]: 0.5 g (1 + tanh(sqrt(2 / pi) (g + 0.044715 g^3)))
    return 0.5 * g * (1.0 + torch.tanh(GELU_TANH_SCALE * (g + GELU_TANH_CUBIC * g * g * g)))


def _forward(x, w_gate, w_up, w_down):
    # gate_proj, up_proj, down_proj; w_down is stored [intermediate, hidden], the transpose of down_proj.weight
    return (_gelu_tanh(x @ w_gate.T) * (x @ w_up.T)) @ w_down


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
