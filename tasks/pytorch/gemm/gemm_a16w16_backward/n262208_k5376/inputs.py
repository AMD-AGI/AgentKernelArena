"""Hidden states, lm_head weight and logit gradient of Gemma 3 27B's language-model head, for its backward.

a is the final RMS norm's output: a synthetic residual stream (normal, each channel scaled by exp(CHANNEL_SPREAD z), z
standard normal), normalized per token to unit mean square as the norm does, times NORM_SCALE, the norm's scale
1 + weight at its initialization (weight zero). b (lm_head.weight, tied to the embedding table) is normal with
standard deviation INITIALIZER_RANGE, the config's initializer_range, as Transformers initializes it: the
checkpoint's license is not Apache-2.0 or MIT, so no trained statistics are used. Every row is drawn, the padding
row too, which the initialization zeroes.

grad_out is the gradient of Transformers' causal-LM loss (ForCausalLMLoss: the bfloat16 logits upcast to float32,
then cross-entropy) with respect to the logits a @ b^T of these very inputs, each label's logit raised as a trained
model's logits favor the next token: (softmax - onehot(label)) times the loss scale, computed in float32 and rounded
to bfloat16 as the upcast's backward does (the config sets no final_logit_softcapping). Each position's label (its
next token) is drawn from a Zipf law, probability proportional to 1 / rank, over a random ranking of the vocabulary,
so frequent tokens are the label of many positions. The batch's last position takes as its label a token of the
vocabulary's partial last TAIL_TILE-row tile (its last vocab % TAIL_TILE rows), so that tile's rows of grad_b and
its share of grad_a's reduction carry a label's gradient in every draw; the position before it takes that tile's
last row (vocab - 1) and the one before that its first (vocab - vocab % TAIL_TILE), so that both edge rows carry one
in every draw too. The label's probability is p = sigmoid(z), z
normal with mean LABEL_LOGIT_MEAN and standard deviation LABEL_LOGIT_SPREAD, except that p is at most 1/2 at the
batch's first and last EDGE_TOKENS positions, and that max(1, m // CONFIDENT_EVERY) of the other positions, at
random, are confident predictions, whose 1 - p is CONFIDENT_SCALE times smaller; the other probabilities keep the
softmax of the logits, scaled to sum to 1 - p. The loss scale is GRAD_SCALE, a mean over 4096 tokens, or, on a fair
coin drawn after the gradient, TOKEN_SUM_SCALE times that (1, a token-sum loss). Last, the micro-batch packs
documents: max(1, m // DOCUMENT_TOKENS) positions, at random but never among the first and last EDGE_TOKENS, end a
document. A document's last token has no label (ignore_index), so its row of grad_out is zero; the batch's last
position keeps a label, the next document's first token, as when the loader passes ForCausalLMLoss shift_labels
shifted over the packed stream.
"""
import torch

CHANNEL_SPREAD = 0.25
NORM_SCALE = 1.0
INITIALIZER_RANGE = 0.02
ZIPF_EXPONENT = 1.0
LABEL_LOGIT_MEAN = -1.0
LABEL_LOGIT_SPREAD = 2.0
EDGE_TOKENS = 3  # the first and last EDGE_TOKENS positions are ordinary predictions with p <= 1/2
CONFIDENT_EVERY = 8  # one position in CONFIDENT_EVERY is a confidently predicted token
CONFIDENT_SCALE = 2.0 ** -20
TAIL_TILE = 128  # tile width whose partial last tile of the vocabulary holds a label
GRAD_SCALE = 2.0 ** -12  # a token-mean loss over 4096 tokens
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss, on a fair coin per draw
CHUNK_TOKENS = 2048  # rows of float32 logits held at once
DOCUMENT_TOKENS = 1024  # one document end per DOCUMENT_TOKENS positions


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, vocab, hidden = axes["m"], axes["n"], axes["k"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    a = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    a *= NORM_SCALE * a.square().mean(1, keepdim=True).rsqrt()
    a = a.to(torch.bfloat16)

    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(INITIALIZER_RANGE).to(torch.bfloat16)

    frequency = torch.arange(1, vocab + 1, device=device, dtype=torch.float64).pow_(-ZIPF_EXPONENT).cumsum_(0)
    ranking = torch.randperm(vocab, generator=generator, device=device)
    rank = torch.searchsorted(frequency, torch.rand(tokens, generator=generator, device=device, dtype=torch.float64)
                              .mul_(frequency[-1]))
    label = ranking[rank.clamp_(max=vocab - 1)]
    # The last position's label lies in the vocabulary's partial last TAIL_TILE-row tile, in every draw; the position
    # before it takes that tile's last row, the one before that its first.
    label[-1] = vocab - 1 - torch.randint(vocab % TAIL_TILE, (), generator=generator, device=device)
    label[-2] = vocab - 1
    label[-3] = vocab - vocab % TAIL_TILE

    # The probability left to the other tokens, 1 - p, with p = sigmoid(z) the label's; at least 1/2 at the batch's
    # edges; a confident prediction, never at an edge, leaves CONFIDENT_SCALE times less.
    remaining = torch.randn(tokens, generator=generator, device=device)
    remaining.mul_(LABEL_LOGIT_SPREAD).add_(LABEL_LOGIT_MEAN).neg_().sigmoid_()
    remaining[:EDGE_TOKENS].clamp_(min=0.5)
    remaining[-EDGE_TOKENS:].clamp_(min=0.5)
    interior = tokens - 2 * EDGE_TOKENS
    confident = torch.randperm(interior, generator=generator, device=device)[:max(1, tokens // CONFIDENT_EVERY)]
    remaining[confident + EDGE_TOKENS] *= CONFIDENT_SCALE

    grad_out = torch.empty(tokens, vocab, dtype=torch.bfloat16, device=device)
    for start in range(0, tokens, CHUNK_TOKENS):
        stop = min(start + CHUNK_TOKENS, tokens)
        rows, labels, q = torch.arange(stop - start, device=device), label[start:stop], remaining[start:stop]
        probability = (a[start:stop] @ b.T).float().softmax(-1)
        probability[rows, labels] = 0
        probability *= (q / probability.sum(-1))[:, None]
        probability[rows, labels] = -q
        grad_out[start:stop] = probability.mul_(GRAD_SCALE)

    # A fair coin, drawn after the gradient, gives the draw a token-sum loss's scale (exact: a power of two).
    if torch.rand((), generator=generator, device=device) < 0.5:
        grad_out *= TOKEN_SUM_SCALE
    document_ends = torch.randperm(interior, generator=generator, device=device)[:max(1, tokens // DOCUMENT_TOKENS)]
    grad_out[document_ends + EDGE_TOKENS] = 0
    return {"a": a, "b": b, "grad_out": grad_out}
