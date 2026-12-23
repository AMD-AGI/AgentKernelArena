"""Hidden states, lm_head weight and logit gradient of Gemma 3n E4B's language-model head, for its backward.

a is the final RMS norm's output: a synthetic residual stream (normal, each channel scaled by exp(CHANNEL_SPREAD z),
z standard normal, except OUTLIER_CHANNELS random outlier channels at OUTLIER_SCALE times the median scale),
normalized per token to unit mean square as the norm does, times NORM_SCALE, the norm weight at its initialization
(ones). b (lm_head.weight, tied to the embedding table) is normal with standard deviation INITIALIZER_RANGE, the
config's initializer_range, as Transformers initializes it: the checkpoint's license is not Apache-2.0 or MIT, so no
trained statistics are used. Every row is drawn, the padding row too, which the initialization zeroes.

grad_out is the gradient that Transformers' causal-LM loss sends back to the head's output a @ b.T of these very
inputs. Gemma3nForCausalLM caps the logits before the loss, in bfloat16: logits / SOFTCAP, tanh, times SOFTCAP
(final_logit_softcapping). ForCausalLMLoss upcasts the capped logits to float32 and takes the cross-entropy, whose
gradient is (softmax - onehot(label)) times the loss scale, with each label's logit raised as a trained model's
logits favor the next token; it is rounded to bfloat16 as the upcast's backward does, then passed back through the
cap's three bfloat16 operations by autograd, as the model's backward does. Each position's label (its next token) is
drawn from a Zipf law, probability proportional to 1 / rank, over a random ranking of the vocabulary, so frequent
tokens are the label of many positions. The batch's last position takes as its label a token of the vocabulary's
partial last TAIL_TILE-row tile (its last n % TAIL_TILE rows), so that tile's rows of grad_b and its share of grad_a's
reduction carry a label's gradient in every draw. The label's probability is p = sigmoid(z), z normal with mean
LABEL_LOGIT_MEAN and standard deviation LABEL_LOGIT_SPREAD, except that max(1, m // CONFIDENT_EVERY) positions are
confident predictions, whose 1 - p is CONFIDENT_SCALE times smaller; the other
probabilities keep the softmax of the capped logits, scaled to sum to 1 - p. The loss scale is GRAD_SCALE, a mean
over 4096 tokens, or, on a fair coin drawn after every other input, TOKEN_SUM_SCALE times that (1, a token-sum loss).
The micro-batch packs documents: max(1, m // DOCUMENT_TOKENS) of its positions end a document. A document's last token
has no label (ignore_index), so its row of grad_out is zero; the batch's last position keeps a label, the next
document's first token, as when the loader passes ForCausalLMLoss shift_labels shifted over the packed stream.
Confident positions and document ends are drawn at random among the positions other than the first and the last
ORDINARY_EDGE of the micro-batch, so its first and last tokens always carry an ordinary gradient.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
NORM_SCALE = 1.0
INITIALIZER_RANGE = 0.02
SOFTCAP = 30.0  # final_logit_softcapping
ZIPF_EXPONENT = 1.0
LABEL_LOGIT_MEAN = -1.0
LABEL_LOGIT_SPREAD = 2.0
CONFIDENT_EVERY = 8  # one row in CONFIDENT_EVERY is a confidently predicted token
CONFIDENT_SCALE = 2.0 ** -20
TAIL_TILE = 512  # tile width whose partial last tile of the vocabulary holds a label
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

    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(INITIALIZER_RANGE).to(torch.bfloat16)

    frequency = torch.arange(1, vocab + 1, device=device, dtype=torch.float64).pow_(-ZIPF_EXPONENT).cumsum_(0)
    ranking = torch.randperm(vocab, generator=generator, device=device)
    rank = torch.searchsorted(frequency, torch.rand(tokens, generator=generator, device=device, dtype=torch.float64)
                              .mul_(frequency[-1]))
    label = ranking[rank.clamp_(max=vocab - 1)]
    # The last position's label lies in the vocabulary's partial last TAIL_TILE-row tile, in every draw.
    label[-1] = vocab - 1 - torch.randint(vocab % TAIL_TILE, (), generator=generator, device=device)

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
        with torch.enable_grad():
            logits = (a[start:stop] @ b.T).requires_grad_()
            capped = torch.tanh(logits / SOFTCAP) * SOFTCAP
        probability = capped.detach().float().softmax(-1)
        probability[rows, labels] = 0
        probability *= (q / probability.sum(-1))[:, None]
        probability[rows, labels] = -q
        grad_out[start:stop] = torch.autograd.grad(capped, logits, probability.mul_(GRAD_SCALE).to(torch.bfloat16))[0]

    document_ends = torch.randperm(interior, generator=generator, device=device)[:max(1, tokens // DOCUMENT_TOKENS)]
    grad_out[document_ends + ORDINARY_EDGE] = 0
    # A fair coin, drawn after every other input, gives the draw a token-sum loss's scale (exact: a power of two).
    if torch.rand((), generator=generator, device=device) < 0.5:
        grad_out *= TOKEN_SUM_SCALE
    return {"a": a, "b": b, "grad_out": grad_out}
