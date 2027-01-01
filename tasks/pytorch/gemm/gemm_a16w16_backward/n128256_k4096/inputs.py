"""Hidden states, lm_head weight and logit gradient of the Llama 3.1 8B language-model head, for its backward.

a and b are drawn as for the forward. a is the final RMS norm's output: a synthetic residual stream (normal, each
channel scaled by exp(CHANNEL_SPREAD z), z standard normal, except OUTLIER_CHANNELS random outlier channels at
OUTLIER_SCALE times the median scale), normalized per token to unit mean square as the norm does; the norm weight keeps
its initial value, one. b (lm_head.weight, one row per vocabulary entry) is normal with standard deviation
INITIALIZER_RANGE, the config's initializer_range.

grad_out is the gradient of Transformers' causal-LM loss (ForCausalLMLoss: the bfloat16 logits upcast to float32, then
cross-entropy) with respect to the logits a @ b^T of these very inputs, each label's logit raised as a trained model's
logits favor the next token: (softmax - onehot(label)) times the loss scale, computed in float32 and rounded to
bfloat16 as the upcast's backward does. Each position's label (its next token) is drawn from a Zipf law, probability
proportional to 1 / rank, over a random ranking of the vocabulary. The label's probability is p = sigmoid(z), z normal
with mean LABEL_LOGIT_MEAN and standard deviation LABEL_LOGIT_SPREAD; the other probabilities keep the softmax of the
logits, scaled to sum to 1 - p. The first position and the last EDGE_TOKENS positions instead take labels that no other
position of the case has (the first unused of CANDIDATES uniform draws each) and p = sigmoid(min(z, 0)), at most 1/2.
The loss scale is GRAD_SCALE, a token mean over 4096 tokens, or TOKEN_SUM_SCALE times that (a token sum), by a fair
coin drawn after every other value above. The micro-batch packs documents: max(1, m // DOCUMENT_TOKENS) of its
positions, drawn last, at random among all but the first and the last EDGE_TOKENS, end a document. A document's last
token has no label (ignore_index), so its row of grad_out is zero; the batch's last position keeps a label, the next
document's first token, as when the loader passes ForCausalLMLoss shift_labels shifted over the packed stream.
"""
import torch

CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 16.0
INITIALIZER_RANGE = 0.02
ZIPF_EXPONENT = 1.0
LABEL_LOGIT_MEAN = -1.0
LABEL_LOGIT_SPREAD = 2.0
EDGE_TOKENS = 3  # the last positions (and the first) whose labels no other position has
CANDIDATES = 64  # uniform label draws per edge position
GRAD_SCALE = 2.0 ** -12  # a token-mean loss over 4096 tokens
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss
CHUNK_TOKENS = 2048  # rows of float32 logits held at once
DOCUMENT_TOKENS = 1024  # one document end per DOCUMENT_TOKENS positions


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    tokens, vocab, hidden = axes["m"], axes["n"], axes["k"]

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    scale[torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]] = OUTLIER_SCALE * scale.median()
    a = torch.randn(tokens, hidden, generator=generator, device=device).mul_(scale)
    a *= a.square().mean(1, keepdim=True).rsqrt()
    a = a.to(torch.bfloat16)

    b = torch.randn(vocab, hidden, generator=generator, device=device).mul_(INITIALIZER_RANGE).to(torch.bfloat16)

    frequency = torch.arange(1, vocab + 1, device=device, dtype=torch.float64).pow_(-ZIPF_EXPONENT).cumsum_(0)
    ranking = torch.randperm(vocab, generator=generator, device=device)
    rank = torch.searchsorted(frequency, torch.rand(tokens, generator=generator, device=device, dtype=torch.float64)
                              .mul_(frequency[-1]))
    label = ranking[rank.clamp_(max=vocab - 1)]
    label_logit = torch.randn(tokens, generator=generator, device=device)
    label_logit.mul_(LABEL_LOGIT_SPREAD).add_(LABEL_LOGIT_MEAN)

    edge = torch.tensor([0, *range(tokens - EDGE_TOKENS, tokens)], device=device)
    candidates = torch.randint(vocab, (len(edge), CANDIDATES), generator=generator, device=device)
    used = torch.zeros(vocab, dtype=torch.bool, device=device)
    interior = torch.ones(tokens, dtype=torch.bool, device=device)
    interior[edge] = False
    used[label[interior]] = True
    for row, position in enumerate(edge.tolist()):
        fresh = candidates[row][~used[candidates[row]]]
        label[position] = fresh[0]
        used[fresh[0]] = True
    label_logit[edge] = label_logit[edge].clamp(max=0)
    label_probability = label_logit.sigmoid_()

    token_sum = bool(torch.rand(1, generator=generator, device=device) < 0.5)
    document_ends = torch.randperm(tokens - EDGE_TOKENS - 1, generator=generator, device=device)
    document_ends = document_ends[:max(1, tokens // DOCUMENT_TOKENS)] + 1

    loss_scale = GRAD_SCALE * (TOKEN_SUM_SCALE if token_sum else 1.0)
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
