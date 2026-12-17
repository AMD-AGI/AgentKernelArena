"""Float64 reference of the Jamba Reasoning 3B gated MLP backward (the vector-Jacobian product of JambaMLP), used only
for correctness.

torch.autograd.grad through the float64 forward (JambaMLP.forward), a chunk of tokens at a time: the MLP acts on each
token alone, so grad_x is computed per chunk and the weight gradients add up over the chunks. w_up stacks
gate_proj.weight over up_proj.weight; w_down is down_proj.weight transposed.
"""
import torch
from torch.nn import functional as F

CHUNK_TOKENS = 8192


def _forward(x, w_up, w_down):
    gate_weight, up_weight = w_up.chunk(2, dim=0)
    h = F.silu(x @ gate_weight.T) * (x @ up_weight.T)  # act_fn(gate_proj(x)) * up_proj(x)
    return h @ w_down  # down_proj; w_down is stored [intermediate, hidden]


def reference(*, x, w_up, w_down, grad_out):
    w_up64 = w_up.double().requires_grad_()
    w_down64 = w_down.double().requires_grad_()
    grad_x = torch.empty(x.shape, dtype=w_up64.dtype, device=x.device)
    grad_w_up = torch.zeros(w_up.shape, dtype=w_up64.dtype, device=x.device)
    grad_w_down = torch.zeros(w_down.shape, dtype=w_up64.dtype, device=x.device)
    with torch.enable_grad():
        for start in range(0, x.shape[0], CHUNK_TOKENS):
            rows = slice(start, start + CHUNK_TOKENS)
            x64 = x[rows].double().requires_grad_()
            out = _forward(x64, w_up64, w_down64)
            gx, gw_up, gw_down = torch.autograd.grad(out, (x64, w_up64, w_down64), grad_out[rows].double())
            grad_x[rows] = gx
            grad_w_up += gw_up
            grad_w_down += gw_down
            del x64, out, gx, gw_up, gw_down
    return {"grad_x": grad_x, "grad_w_up": grad_w_up, "grad_w_down": grad_w_down}
