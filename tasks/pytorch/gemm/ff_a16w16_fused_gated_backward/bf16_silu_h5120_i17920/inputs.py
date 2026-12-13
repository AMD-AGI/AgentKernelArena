"""Draws the stacked gate and up weight, with a few large gate units, and the output gradient at one of two magnitudes.

Most rows of w_up are normal with standard deviation 1/sqrt(hidden_size), so gate and up have unit variance. A random
1/512 of the gate rows (35 of 17920) are 32 times larger: those units' gate pre-activations have standard deviation
32 and reach both saturated tails of SiLU, beyond |gate| = 88.7 where exp(|gate|) overflows float32.

grad_out is normal with standard deviation GRAD_STD = 2^-20, the gradient a token-mean loss leaves in bf16 training
without loss scaling. A fair coin, the generator's last draw, multiplies it by TOKEN_SUM_SCALE = 2^12 (a token-sum
loss's magnitude) on about half of the draws. grad_out's normals are drawn first, then w_up, then the coin; x and
w_down (declared normal in task.yaml) are drawn by the evaluator before this generator runs.
"""
import torch

OUTLIER_FRACTION = 512  # one gate row in OUTLIER_FRACTION is an outlier unit
OUTLIER_SCALE = 32.0
GRAD_STD = 2.0 ** -20
TOKEN_SUM_SCALE = 2.0 ** 12


def make_inputs(case, inputs, generator, device):
    tokens, hidden_size, up_size = case["axes"]["n_tokens"], case["axes"]["hidden_size"], case["axes"]["up_size"]
    intermediate_size = up_size // 2
    grad_out = torch.randn(tokens, hidden_size, generator=generator, device=device, dtype=torch.float32)
    grad_out = grad_out.mul_(GRAD_STD).to(torch.bfloat16)
    w_up = torch.randn(up_size, hidden_size, generator=generator, device=device, dtype=torch.float32)
    w_up.mul_(hidden_size ** -0.5)
    rows = torch.randperm(intermediate_size, generator=generator, device=device)[:intermediate_size // OUTLIER_FRACTION]
    w_up[rows] *= OUTLIER_SCALE
    if torch.randint(0, 2, (), generator=generator, device=device).item():  # the coin: a token-sum loss
        grad_out.mul_(TOKEN_SUM_SCALE)
    return {"w_up": w_up.to(torch.bfloat16), "grad_out": grad_out}
