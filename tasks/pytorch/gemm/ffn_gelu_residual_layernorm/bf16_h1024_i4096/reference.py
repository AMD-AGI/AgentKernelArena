"""Float64 reference of the BGE encoders' feed-forward block forward (Transformers BertIntermediate, then BertOutput with
the block's input as the residual; XLMRobertaIntermediate and XLMRobertaOutput are the same code), used only for
correctness.

Per token: the up projection with its bias; the exact GELU, x * Phi(x) with the normal CDF written as erfc(-x / sqrt(2))
/ 2 (the same function as (1 + erf(x / sqrt(2))) / 2, without its cancellation in the negative tail); the down
projection with its bias; the residual input added; and the LayerNorm over the 1024 channels (biased variance, the
epsilon input inside the square root) with its weight and bias. Nothing is rounded. The block acts on each token alone,
so it runs a chunk of tokens at a time to bound the float64 intermediate.
"""
import math

import torch

CHUNK_TOKENS = 16384


def reference(*, x, w_up, b_up, w_down, b_down, layer_norm_weight, layer_norm_bias, epsilon):
    w1, b1, w2, b2 = (t.double() for t in (w_up, b_up, w_down, b_down))
    gamma, beta = layer_norm_weight.double(), layer_norm_bias.double()
    out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[0], CHUNK_TOKENS):
        rows = slice(start, start + CHUNK_TOKENS)
        residual = x[rows].double()
        pre = residual @ w1.T + b1  # intermediate.dense
        hidden = pre * 0.5 * torch.erfc(pre * -math.sqrt(0.5))  # GELU, exact
        del pre
        y = hidden @ w2.T + b2 + residual  # output.dense, then the residual
        del hidden
        centered = y - y.mean(-1, keepdim=True)
        variance = centered.square().mean(-1, keepdim=True)
        out[rows] = centered * torch.rsqrt(variance + epsilon) * gamma + beta  # output.LayerNorm
    return out
