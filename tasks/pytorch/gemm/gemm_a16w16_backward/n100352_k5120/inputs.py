"""Hidden states, lm_head weight and logit gradient of the Phi-4 language-model head, for its backward.

a is the final RMS norm's output: a synthetic residual stream (normal, each channel scaled by exp(CHANNEL_SPREAD z),
z standard normal, except OUTLIER_CHANNELS random outlier channels at OUTLIER_SCALE times the median scale), normalized
per token to unit mean square as the norm does, times NORM_SCALE, the median of the trained norm weight (see
README.md).

b (lm_head.weight, one row per vocabulary entry) follows summary statistics of the trained checkpoint (see README.md);
no weight values are used. Each row is a shared mean row plus a row of its own: the mean row is normal with a
per-channel scale exp(MEAN_SPREAD z), root mean square MEAN_RMS. The own part is normal, each column scaled by
exp(COLUMN_SPREAD z) and each row by ROW_RMS exp(ROW_SPREAD z). One row in UNTRAINED_EVERY, at random, is untrained,
with an own part of only UNTRAINED_RMS, so it nearly equals the mean row.

grad_out is the gradient of Transformers' causal-LM loss (ForCausalLMLoss: the bfloat16 logits upcast to float32, then
cross-entropy) with respect to the logits a @ b^T of these very inputs, each label's logit raised as a trained model's
logits favor the next token: (softmax - onehot(label)) times the loss scale, computed in float32 and rounded to
bfloat16 as the upcast's backward does. Each position's label (its next token) is drawn from a Zipf law, probability
proportional to 1 / rank, over a random ranking of the vocabulary. The label's probability is p = sigmoid(z), z normal
with mean LABEL_LOGIT_MEAN and standard deviation LABEL_LOGIT_SPREAD, except that max(1, M // CONFIDENT_EVERY)
positions are confident predictions, whose 1 - p is CONFIDENT_SCALE times smaller; the other probabilities keep the
softmax of the logits, scaled to sum to 1 - p. The loss scale is GRAD_SCALE, a mean over 4096 tokens, or, on a fair
coin drawn after the gradient, TOKEN_SUM_SCALE times that (1, a token-sum loss). Last, the micro-batch packs documents:
max(1, M // DOCUMENT_TOKENS) positions end a document, and a document's last token has no label (ignore_index), so its
row of grad_out is zero. Confident positions and document ends are drawn at random among the positions other than the
first and the last ORDINARY_EDGE of the micro-batch, so its first and last tokens always carry an ordinary gradient.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
NORM_SCALE = 1.96
MEAN_RMS = 0.0039
MEAN_SPREAD = 0.12
COLUMN_SPREAD = 0.033
ROW_RMS = 0.0178
ROW_SPREAD = 0.109
UNTRAINED_EVERY = 400
UNTRAINED_RMS = 0.005
ZIPF_EXPONENT = 1.0
LABEL_LOGIT_MEAN = -1.0
LABEL_LOGIT_SPREAD = 2.0
CONFIDENT_EVERY = 8  # one row in CONFIDENT_EVERY is a confidently predicted token
CONFIDENT_SCALE = 2.0 ** -20
GRAD_SCALE = 2.0 ** -12  # a token-mean loss over 4096 tokens
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss, on a fair coin per draw
CHUNK_TOKENS = 2048  # rows of float32 logits held at once
DOCUMENT_TOKENS = 1024  # one document end per DOCUMENT_TOKENS positions
ORDINARY_EDGE = 4  # the first and last ORDINARY_EDGE positions are neither confident nor ignored


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, vocab, hidden = axes["m"], axes["n"], axes["k"]
    interior = tokens - 2 * ORDINARY_EDGE

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    a = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    a *= NORM_SCALE * a.square().mean(1, keepdim=True).rsqrt()
    a = a.to(torch.bfloat16)

    mean = torch.randn(hidden, generator=generator, device=device)
    mean *= torch.randn(hidden, generator=generator, device=device).mul_(MEAN_SPREAD).exp_()
    mean *= MEAN_RMS / mean.square().mean().sqrt()
    column = torch.randn(hidden, generator=generator, device=device).mul_(COLUMN_SPREAD).exp_()
    row = torch.randn(vocab, 1, generator=generator, device=device).mul_(ROW_SPREAD).exp_().mul_(ROW_RMS)
    row[torch.randperm(vocab, generator=generator, device=device)[:vocab // UNTRAINED_EVERY]] = UNTRAINED_RMS
    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(column).mul_(row).add_(mean)
    b = b.to(torch.bfloat16)

    frequency = torch.arange(1, vocab + 1, device=device, dtype=torch.float64).pow_(-ZIPF_EXPONENT).cumsum_(0)
    ranking = torch.randperm(vocab, generator=generator, device=device)
    rank = torch.searchsorted(frequency, torch.rand(tokens, generator=generator, device=device, dtype=torch.float64)
                              .mul_(frequency[-1]))
    label = ranking[rank.clamp_(max=vocab - 1)]

    # The probability left to the other tokens, 1 - p, with p = sigmoid(z) the label's; a confident prediction leaves
    # CONFIDENT_SCALE times less.
    remaining = torch.randn(tokens, generator=generator, device=device)
    remaining.mul_(LABEL_LOGIT_SPREAD).add_(LABEL_LOGIT_MEAN).neg_().sigmoid_()
    confident = torch.randperm(interior, generator=generator, device=device)[:max(1, tokens // CONFIDENT_EVERY)]
    remaining[confident + ORDINARY_EDGE] *= CONFIDENT_SCALE

    grad_out = torch.empty(tokens, vocab, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK_TOKENS):
        stop = min(start + CHUNK_TOKENS, tokens)
        rows, labels, q = torch.arange(stop - start, device=device), label[start:stop], remaining[start:stop]
        probability = (a[start:stop] @ b.T).float().softmax(-1)
        probability[rows, labels] = 0
        probability *= (q / probability.sum(-1))[:, None]
        probability[rows, labels] = -q
        grad_out[start:stop] = probability.mul_(GRAD_SCALE)

    # A fair coin gives the draw a token-sum loss's scale (exact: a power of two).
    if torch.rand((), generator=generator, device=device) < 0.5:
        grad_out *= TOKEN_SUM_SCALE
    document_ends = torch.randperm(interior, generator=generator, device=device)[:max(1, tokens // DOCUMENT_TOKENS)]
    grad_out[document_ends + ORDINARY_EDGE] = 0
    return {"a": a, "b": b, "grad_out": grad_out}
