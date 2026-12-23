"""Hidden states, lm_head weight and logit gradient of Qwen3-30B-A3B's language-model head, for its backward.

a is the final RMS norm's output: a synthetic residual stream (normal, each channel scaled by exp(0.5 z), z standard
normal, except 4 random outlier channels at 16 times the median scale), normalized per token to unit mean square as
the norm does, times NORM_SCALE, the median of the trained norm weight (see README.md).

b (lm_head.weight, one row per vocabulary entry) follows summary statistics of the trained checkpoint (see
README.md); no weight values are used. Each row is a shared mean row plus a row of its own: the mean row is normal
with a heavy-tailed per-channel scale exp(MEAN_SPREAD z), root mean square MEAN_RMS. The own part is normal, each
column scaled by exp(COLUMN_SPREAD z) and each row by ROW_RMS exp(ROW_SPREAD z). One row in UNDERTRAINED_EVERY, at
random, is untrained, with an own part of only UNTRAINED_RMS, so it nearly equals the mean row.

grad_out is the gradient of Transformers' causal-LM loss (ForCausalLMLoss: the bfloat16 logits upcast to float32,
then cross-entropy) with respect to the logits a @ b^T of these very inputs, each label's logit raised as a trained
model's logits favor the next token: (softmax - onehot(label)) times the loss scale, computed in float32 and rounded
to bfloat16 as the upcast's backward does. Each position's label (its next token) is drawn from a Zipf law,
probability proportional to 1 / rank, over a random ranking of the vocabulary, so frequent tokens are the label of
many positions. The label's probability is p = sigmoid(z), z normal with mean LABEL_LOGIT_MEAN and standard deviation
LABEL_LOGIT_SPREAD; the other probabilities keep the softmax of the logits, scaled to sum to 1 - p. The loss scale is
GRAD_SCALE, a mean over 4096 tokens, or TOKEN_SUM_SCALE times that (1, a token-sum loss), by a fair coin drawn after
the labels. The micro-batch packs documents: max(1, m // DOCUMENT_TOKENS) of its positions, drawn last, at random but
never the last, end a document. A document's last token has no label (ignore_index), so its row of grad_out is zero;
the batch's last position keeps a label, the next document's first token, as when the loader passes ForCausalLMLoss
shift_labels shifted over the packed stream.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
NORM_SCALE = 2.84
MEAN_RMS = 0.0069
MEAN_SPREAD = 0.4
COLUMN_SPREAD = 0.06
ROW_RMS = 0.0259
ROW_SPREAD = 0.124
UNDERTRAINED_EVERY = 51
UNTRAINED_RMS = 0.0065
ZIPF_EXPONENT = 1.0
LABEL_LOGIT_MEAN = -1.0
LABEL_LOGIT_SPREAD = 2.0
GRAD_SCALE = 2.0 ** -12  # a token-mean loss over 4096 tokens
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss, by a fair coin
CHUNK_TOKENS = 2048  # rows of float32 logits held at once
DOCUMENT_TOKENS = 1024  # one document end per DOCUMENT_TOKENS positions


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, vocab, hidden = axes["m"], axes["n"], axes["k"]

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
    row[torch.randperm(vocab, generator=generator, device=device)[:vocab // UNDERTRAINED_EVERY]] = UNTRAINED_RMS
    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(column).mul_(row).add_(mean)
    b = b.to(torch.bfloat16)

    frequency = torch.arange(1, vocab + 1, device=device, dtype=torch.float64).pow_(-ZIPF_EXPONENT).cumsum_(0)
    ranking = torch.randperm(vocab, generator=generator, device=device)
    rank = torch.searchsorted(frequency, torch.rand(tokens, generator=generator, device=device, dtype=torch.float64)
                              .mul_(frequency[-1]))
    label = ranking[rank.clamp_(max=vocab - 1)]

    label_probability = torch.randn(tokens, generator=generator, device=device)
    label_probability.mul_(LABEL_LOGIT_SPREAD).add_(LABEL_LOGIT_MEAN).sigmoid_()

    token_sum = bool(torch.rand(1, generator=generator, device=device).item() < 0.5)
    loss_scale = GRAD_SCALE * (TOKEN_SUM_SCALE if token_sum else 1.0)
    document_ends = torch.randperm(tokens - 1, generator=generator, device=device)[:max(1, tokens // DOCUMENT_TOKENS)]

    grad_out = torch.empty(tokens, vocab, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK_TOKENS):
        stop = min(start + CHUNK_TOKENS, tokens)
        rows, labels, p = torch.arange(stop - start, device=device), label[start:stop], label_probability[start:stop]
        probability = (a[start:stop] @ b.T).float().softmax(-1)
        probability[rows, labels] = 0
        probability *= ((1 - p) / probability.sum(-1))[:, None]
        probability[rows, labels] = p - 1
        grad_out[start:stop] = probability.mul_(loss_scale)
    grad_out[document_ends] = 0
    return {"a": a, "b": b, "grad_out": grad_out}
