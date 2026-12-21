"""Float64 reference of the BGE encoders' feed-forward block backward (the vector-Jacobian product of Transformers
BertIntermediate, then BertOutput with the block's input as the residual, in training; XLMRobertaIntermediate and
XLMRobertaOutput are the same code), used only for correctness.

torch.autograd.grad through the float64 forward: per token, the up projection with its bias; the exact GELU, x * Phi(x)
with the normal CDF written as erfc(-x / sqrt(2)) / 2 (the same function as (1 + erf(x / sqrt(2))) / 2, without its
cancellation in the negative tail); the down projection with its bias; the residual input added; and the LayerNorm
over the 1024 channels (biased variance, the epsilon input inside the square root) with its weight and bias. The block
acts on each token alone, so it runs a chunk of tokens at a time to bound the float64 intermediates: grad_x is written
per chunk and the parameter gradients add up over the chunks. Nothing is rounded.
"""
import math

import torch

CHUNK_TOKENS = 16384


def reference(*, x, w_up, b_up, w_down, b_down, layer_norm_weight, layer_norm_bias, epsilon, grad_out):
    parameters = [t.double().requires_grad_() for t in (
        w_up, b_up, w_down, b_down, layer_norm_weight, layer_norm_bias)]
    w1, b1, w2, b2, gamma, beta = parameters
    grad_x = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    totals = [torch.zeros_like(t) for t in parameters]
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        with torch.enable_grad():
            residual = x[rows].double().requires_grad_()
            pre = residual @ w1.T + b1  # intermediate.dense
            hidden = pre * 0.5 * torch.erfc(pre * -math.sqrt(0.5))  # GELU, exact
            y = hidden @ w2.T + b2 + residual  # output.dense, then the residual
            centered = y - y.mean(-1, keepdim=True)
            variance = centered.square().mean(-1, keepdim=True)
            out = centered * torch.rsqrt(variance + epsilon) * gamma + beta  # output.LayerNorm
        grad_residual, *grads = torch.autograd.grad(out, (residual, *parameters), grad_out[rows].double())
        grad_x[rows] = grad_residual
        for total, grad in zip(totals, grads):
            total += grad
        del residual, pre, hidden, y, centered, variance, out, grad_residual, grads
    return (grad_x, *totals)
