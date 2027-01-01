"""Inputs of the BGE encoders' attention block backward in a training step.

The forward task's generator, tempered for the backward as README.md states:

hidden_states is the previous layer's output LayerNorm applied to a synthetic residual stream r: normal, each channel
scaled by exp(0.25 z), z standard normal, its component along a random direction u removed and normalized per token to
unit mean square, plus a component of norm 16 (1 + 0.04 z) along u (the residual stream's mean direction, zero on the
special and marker channels below). A random 1/16 of the ordinary tokens ("marker" tokens) also have a component of
norm 32 along a direction spread over 16 random channels, which are quiet (0.05 times the median channel scale) in every
other token (token-sparse spikes, in place of the forward's 4 outlier channels scaled up in every token). Three tokens
of every sequence are special, as in trained BERT encoders: the first ([CLS]), the last ([SEP]) and a second separator
at a random position in [64, seq_len - 2] (the [SEP] between the two segments of a sentence pair). Each one's residual
lies almost entirely on its own 16 random "massive" channels (99.99% of its square norm, equal magnitudes with random
signs). Each token's r is normalized to zero mean and unit variance over its 1024 channels and scaled and shifted by the
previous LayerNorm's weight and bias: normal with mean 0.87 and standard deviation 0.053, 2 channels at 0.25, and
normal with mean 0.03 and standard deviation 0.06, 2 channels at -0.45 and 2 at 0.35.

The scales follow the trained checkpoint's per-tensor statistics. The projections are normal with standard deviation
0.038 (query, key), 0.028 (value) and 0.029 (dense), and so are the biases of query (0.083), key (0.147), value (0.02,
with 4 channels at +-0.15) and dense (0.027, with 2 channels at +-0.15). layer_norm_weight is normal with mean 0.91 and
standard deviation 0.077, with 2 channels at 0.75, one at 1.8 and one at 2.6; layer_norm_bias is normal with mean 0 and
standard deviation 0.128, with one channel at -1.5 and one at 1.2.

Random weights give nearly uniform attention, so the heads are given the roles trained heads have:
- temperatures: each head's query and key rows are scaled by a factor log-uniform on [1, 1.2];
- self heads: in 2 heads the key rows are 0.7 times the query rows plus 0.71 times their own draw, so a query attends
  mostly to its own token;
- the special tokens' keys: key_weight's columns at the 48 massive channels are 0.2 times the usual; a reader of [CLS]
  and a reader of both separators give [CLS] and the last [SEP] a key of 1 and the middle [SEP] exactly 0.92 times the
  last one's (solved from the drawn hidden states, since every token carries the previous norm's bias on the other
  separator's channels); every row that reads them keeps its random entries;
- weak sinks: in every head 4 key rows read [CLS] and 4 others both separators, 16 / sqrt(4) = 8 times the reader each
  (a key of 16 over the 4 rows), and the matching query rows read u, the direction every ordinary token shares, so that
  the queries give [CLS] and the separators a head-dependent logit offset uniform on [0, 3], spread evenly over the 4
  rows;
- strong sinks, on the marker tokens' queries only: in one head 5 more key rows read [CLS] (16 times the reader each)
  and their query rows read the marker direction (less the reading every other token has, through u), each adding a
  logit uniform on [22, 28] for a marker query (a [CLS] logit of about 110 to 140); in 2 heads 5 more key rows read the
  separators, each adding uniform on [21, 23] (the forward's separator rows add 42 to 46, whose marker rows' bfloat16
  logit rounding let the separators' gradients dominate the key and value weight gradients' error), so that a marker
  query puts a logit of about 105 to 125 on the last [SEP], past the first 64 keys, and one about 9 lower on the middle
  [SEP]; the other queries of these heads attend as in any head;
- value_weight's columns at the massive channels are 0.05 times the usual, so the special tokens' values are about a
  tenth of an ordinary token's (with the value bias) and attending to them is close to a no-op, while the two
  separators' values differ.

grad_out is normal with standard deviation 2^-20, a token-mean loss's gradient in bfloat16 training without loss
scaling, times 2^12 (a token-sum loss's) when a fair coin, drawn after the normals, says so. Then one in 32 tokens
(at least one per sequence, never a special token and never one of a sequence's last 64 tokens) gets an exactly zero
grad_out row: a token left out of the loss.

Cases whose id ends in "_flat" and hold two or more sequences make the first one flat (a single sequence is left as
drawn: a whole flat batch leaves the projections' weight gradients ill-conditioned). The flat sequence's tokens are
small vectors, drawn after every other input: each token's hidden state is s (z - mean(z)) + s c, z
standard normal over the 1024 channels, c standard normal, s^2 log-uniform on [2^-15, 2^-11]; its grad_out rows are
2^-6 times the others'. In these cases dense_bias is -dense_weight @ value_bias (float64 from the bfloat16 values,
rounded to bfloat16) in place of its draw. The flat sequence's keys and values are then the biases plus small terms,
its attention output nearly value_bias, and its LayerNorm input has a variance about its mean near s^2, where
1 / sqrt(var + epsilon) differs between the epsilons of the domain. The other inputs are those of the same draw
without the suffix's structure.

Cases whose id ends in "_seqtail" scale the last token's grad_out row of every sequence by 8 (no random numbers drawn),
so that the gradients of each sequence's last query weigh in the outputs that sum over tokens.

epsilon is the LayerNorm's epsilon: 1e-12 (BGE-large-en-v1.5, the default) or 1e-5 (BGE-M3, BGE-reranker-v2-m3);
make_inputs refuses any other value, and any call of more than 32768 tokens (batch x seq_len).
"""
import math

import torch

HEAD_DIM = 64
PREVIOUS_NORM_EPS = 1e-12  # the previous LayerNorm's epsilon, as BGE-large-en-v1.5's
MODEL_EPSILONS = (1e-12, 1e-5)  # layer_norm_eps of BGE-large-en-v1.5, and of BGE-M3 and BGE-reranker-v2-m3
MAX_TOKENS = 32768  # batch x seq_len of a training micro-batch: 64 x 512 or 4 x 8192
CHANNEL_SPREAD = 0.25
SHARED_NORM = 16.0
SHARED_SPREAD = 0.04  # relative spread of each token's component along u
MARKER_FRACTION = 1 / 16  # ordinary tokens with the marker component
MARKER_CHANNELS = 16
MARKER_NORM = 32.0
QUIET = 0.05  # scale of the marker channels in the other tokens, relative to the median channel
SPECIAL_CHANNELS = 16  # massive channels of each special token
SPECIAL_NOISE = 0.01
FIRST_TILE = 64  # the middle separator sits past the first 64 keys
PREVIOUS_NORM_WEIGHT = (0.87, 0.053, (0.25, 0.25))  # mean, standard deviation, channels set to these values
PREVIOUS_NORM_BIAS = (0.03, 0.06, (-0.45, -0.45, 0.35, 0.35))
WEIGHT_STD = {"query_weight": 0.038, "key_weight": 0.038, "value_weight": 0.028, "dense_weight": 0.029}
BIAS = {"query_bias": (0.0, 0.083, ()), "key_bias": (0.0, 0.147, ()),
        "value_bias": (0.0, 0.02, (-0.15, -0.15, 0.15, 0.15)), "dense_bias": (0.0, 0.027, (-0.15, 0.15))}
NORM_WEIGHT = (0.91, 0.077, (0.75, 0.75, 1.8, 2.6))
NORM_BIAS = (0.0, 0.128, (-1.5, 1.2))
TEMPERATURE = 1.2  # each head's query and key rows scaled by a factor log-uniform on [1, 1.2]
SELF_HEADS = 2
SELF_ALIGN = 0.7
SPECIAL_KEY = 16.0  # a special token's key over each group of rows that read it (16 / sqrt(4) per weak row)
SPECIAL_KEY_COLUMNS = 0.2
SECOND = 0.92  # the middle [SEP]'s key relative to the last one's
WEAK_ROWS = 4  # key/query row pairs that carry each weak sink's offset, in every head
WEAK_SINK = 3.0  # logit offsets of [CLS] and of the separators, uniform on [0, WEAK_SINK] per head
STRONG_ROWS = 5
STRONG_CLS = (22.0, 28.0)  # logit added by each strong row for a marker query
STRONG_SEP = (21.0, 23.0)
STRONG_SEP_HEADS = 2
SPECIAL_VALUE = 0.05
GRAD_STD = 2.0 ** -20  # a token-mean loss's output gradient
TOKEN_SUM_SCALE = 2.0 ** 12  # a token-sum loss's
ZERO_ROWS = 1 / 32  # tokens with an exactly zero grad_out row, one in 32 (at least one per sequence)
TAIL_FREE = 64  # no zero row among a sequence's last 64 tokens
FLAT_SUFFIX = "_flat"
FLAT_LOG2_VARIANCE = (-15.0, -11.0)  # log2 of a flat token's variance, uniform
FLAT_GRAD = 2.0 ** -6  # the flat sequence's grad_out rows, relative to the others
SEQTAIL_SUFFIX = "_seqtail"
SEQTAIL_GRAD = 8.0  # the last token's grad_out row in every sequence, relative to the others'


def _drawn(n, mean, std, extremes, generator, device):
    value = torch.randn(n, generator=generator, device=device).mul_(std).add_(mean)
    channels = torch.randperm(n, generator=generator, device=device)[:len(extremes)]
    value[channels] = torch.tensor(extremes, device=device, dtype=value.dtype)
    return value


def _uniform(bounds, size, generator, device):
    low, high = bounds
    return torch.rand(size, generator=generator, device=device).mul_(high - low).add_(low)


def make_inputs(case, inputs, generator, device):
    axes = case["axes"]
    batch, length, hidden = axes["batch"], axes["seq_len"], axes["hidden_size"]
    heads = axes["num_attention_heads"]
    if batch * length > MAX_TOKENS:
        raise ValueError(f"case {case['id']}: {batch} x {length} tokens is outside the task's domain, at most "
                         f"{MAX_TOKENS} tokens per call")
    epsilon = case.get("scalars", {}).get("epsilon", MODEL_EPSILONS[0])
    if not any(abs(epsilon - value) <= 1e-6 * value for value in MODEL_EPSILONS):
        raise ValueError(f"case {case['id']}: epsilon {epsilon!r} is outside the task's domain, the models' values "
                         f"{MODEL_EPSILONS}")

    scale = torch.randn(hidden, generator=generator, device=device).mul_(CHANNEL_SPREAD).exp_()
    channels = torch.randperm(hidden, generator=generator, device=device)
    special = channels[:3 * SPECIAL_CHANNELS].view(3, -1)
    marker_channels = channels[3 * SPECIAL_CHANNELS:3 * SPECIAL_CHANNELS + MARKER_CHANNELS]
    scale[marker_channels] = QUIET * scale.median()
    scale /= scale.square().mean().sqrt()
    shared = torch.randn(hidden, generator=generator, device=device)
    shared[special.flatten()] = 0
    shared[marker_channels] = 0
    shared /= shared.norm()
    marker = torch.zeros(hidden, device=device)
    marker[marker_channels] = torch.randn(MARKER_CHANNELS, generator=generator, device=device)
    marker /= marker.norm()
    sequences = torch.arange(batch, device=device)
    middle = torch.randint(FIRST_TILE, length - 1, (batch,), generator=generator, device=device)
    positions = (torch.zeros_like(middle), torch.full_like(middle, length - 1), middle)  # [CLS], [SEP], middle [SEP]
    is_special = torch.zeros(batch, length, dtype=torch.bool, device=device)
    for position in positions:
        is_special[sequences, position] = True
    ordinary = (~is_special).flatten().nonzero().flatten()  # host sync: inputs are drawn outside any timing
    count = max(1, round(MARKER_FRACTION * ordinary.numel()))
    marked = torch.zeros(batch * length, dtype=torch.bool, device=device)
    marked[ordinary[torch.randperm(ordinary.numel(), generator=generator, device=device)[:count]]] = True
    marked = marked.view(batch, length)
    residual = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    residual -= (residual @ shared)[..., None] * shared
    residual *= hidden ** 0.5 / residual.norm(dim=-1, keepdim=True)
    along = torch.randn(batch, length, 1, generator=generator, device=device).mul_(SHARED_SPREAD).add_(1)
    residual.addcmul_(along, SHARED_NORM * shared)
    residual.add_(marked[..., None] * (MARKER_NORM * marker))
    for position, special_channels in zip(positions, special):
        direction = torch.zeros(hidden, device=device)
        signs = torch.randint(0, 2, (SPECIAL_CHANNELS,), generator=generator, device=device) * 2.0 - 1.0
        direction[special_channels] = signs / SPECIAL_CHANNELS ** 0.5
        residual[sequences, position] = residual[sequences, position].mul(SPECIAL_NOISE).add_(hidden ** 0.5 * direction)
    norm_weight = _drawn(hidden, *PREVIOUS_NORM_WEIGHT, generator, device)
    norm_bias = _drawn(hidden, *PREVIOUS_NORM_BIAS, generator, device)
    states = torch.nn.functional.layer_norm(residual, (hidden,), norm_weight, norm_bias, PREVIOUS_NORM_EPS)
    del residual
    hidden_states = states.to(torch.bfloat16)
    del states

    x = hidden_states.float()
    # Readers of the special tokens' massive channels: x . reader is 1 at the special token.
    readers = []
    for position, special_channels in zip(positions, special):
        values = x[sequences, position][:, special_channels].mean(0)
        reader = torch.zeros(hidden, device=device)
        reader[special_channels] = values / values.square().sum()
        readers.append(reader)
    cls_reader, sep_reader, middle_reader = readers
    # Every token holds the previous norm's bias on the other separator's channels, so solve for the mix of the two
    # readers that gives the last [SEP] exactly 1 and the middle one exactly SECOND.
    pair = torch.stack([x[sequences, positions[1]].mean(0), x[sequences, positions[2]].mean(0)])
    (a, b), (c, d) = (pair.double() @ torch.stack([sep_reader, middle_reader]).double().T).tolist()
    separator_reader = ((d - b * SECOND) * sep_reader + (a * SECOND - c) * middle_reader) / (a * d - b * c)
    # The shared direction in hidden_states, and how much of it an ordinary token holds.
    plain = ~is_special & ~marked
    centered = shared - shared.mean()
    shared_x = norm_weight * centered
    shared_x /= shared_x.norm()
    reading = (x[plain] @ shared_x).median()
    # The marker direction in hidden_states, less the reading every other token has (the previous norm's bias and the
    # centring of u), taken out through u, so that only the marker tokens' queries reach the strong sinks.
    centered = marker - marker.mean()
    marker_x = norm_weight * centered
    marker_x /= marker_x.norm()
    marker_x -= (x[plain] @ marker_x).median() / reading * shared_x
    marker_reading = (x[marked] @ marker_x).median()
    del x
    per_logit = 1 / (HEAD_DIM ** -0.5 * SPECIAL_KEY * reading)  # query strength along shared_x per unit of logit
    per_marker_logit = 1 / (HEAD_DIM ** -0.5 * SPECIAL_KEY * marker_reading)

    weights = {name: torch.randn(hidden, hidden, generator=generator, device=device).mul_(std)
               for name, std in WEIGHT_STD.items()}
    biases = {name: _drawn(hidden, *spec, generator, device) for name, spec in BIAS.items()}
    weights["key_weight"][:, special.flatten()] *= SPECIAL_KEY_COLUMNS
    weights["value_weight"][:, special.flatten()] *= SPECIAL_VALUE
    query = weights["query_weight"].view(heads, HEAD_DIM, hidden)
    key = weights["key_weight"].view(heads, HEAD_DIM, hidden)
    temperature = torch.rand(heads, 1, 1, generator=generator, device=device).mul_(math.log(TEMPERATURE)).exp_()
    query *= temperature
    key *= temperature
    order = torch.randperm(heads, generator=generator, device=device).tolist()
    strong_cls, strong_sep = order[:1], order[1:1 + STRONG_SEP_HEADS]
    aligned = order[1 + STRONG_SEP_HEADS:1 + STRONG_SEP_HEADS + SELF_HEADS]
    key[aligned] = key[aligned] * (1 - SELF_ALIGN ** 2) ** 0.5 + query[aligned] * SELF_ALIGN
    rows = torch.randperm(HEAD_DIM, generator=generator, device=device)[:2 * WEAK_ROWS + STRONG_ROWS].tolist()
    cls_key = SPECIAL_KEY * cls_reader
    sep_key = SPECIAL_KEY * separator_reader
    weak = _uniform((0.0, WEAK_SINK), (2, heads, 1), generator, device)
    # The weak rows give the special token a key of SPECIAL_KEY in all (SPECIAL_KEY / sqrt(rows) per row), so the
    # random part of an ordinary query reads it no more than one row would, and its offset is spread over the rows.
    weak_key = WEAK_ROWS ** -0.5
    for which, (special_key, offsets) in enumerate(((cls_key, weak[0]), (sep_key, weak[1]))):
        own = rows[which * WEAK_ROWS:(which + 1) * WEAK_ROWS]
        key[:, own] += weak_key * special_key
        query[:, own] += (offsets / WEAK_ROWS / weak_key * per_logit)[..., None] * shared_x
    strong_rows = rows[2 * WEAK_ROWS:]
    for chosen, special_key, bounds in ((strong_cls, cls_key, STRONG_CLS), (strong_sep, sep_key, STRONG_SEP)):
        for h in chosen:
            offsets = _uniform(bounds, (STRONG_ROWS, 1), generator, device)
            key[h, strong_rows] += special_key
            query[h, strong_rows] += offsets * per_marker_logit * marker_x
    norm = {"layer_norm_weight": _drawn(hidden, *NORM_WEIGHT, generator, device),
            "layer_norm_bias": _drawn(hidden, *NORM_BIAS, generator, device)}
    result = {"hidden_states": hidden_states}
    for name in ("query", "key", "value", "dense"):
        result[f"{name}_weight"] = weights[f"{name}_weight"].to(torch.bfloat16)
        result[f"{name}_bias"] = biases[f"{name}_bias"].to(torch.bfloat16)
    result.update({name: value.to(torch.bfloat16) for name, value in norm.items()})
    grad_out = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(GRAD_STD)
    if torch.rand((), generator=generator, device=device).item() < 0.5:  # host sync: inputs are drawn untimed
        grad_out *= TOKEN_SUM_SCALE
    # Tokens left out of the loss: one in 32, never a special token or one of a sequence's last 64 tokens.
    eligible = ~is_special
    eligible[:, max(1, length - TAIL_FREE):] = False
    per_sequence = max(1, round(ZERO_ROWS * length))
    keys = torch.rand(batch, length, generator=generator, device=device, dtype=torch.float64)
    keys[~eligible] = 2.0
    zero = keys.argsort(dim=-1, stable=True)[:, :per_sequence]
    grad_out[sequences[:, None], zero] = 0
    if case["id"].endswith(FLAT_SUFFIX) and batch > 1:
        result["dense_bias"] = -(result["dense_weight"].double() @ result["value_bias"].double()).to(torch.bfloat16)
        flat = slice(0, 1)
        low, high = FLAT_LOG2_VARIANCE
        log2_variance = torch.rand(1, length, 1, generator=generator, device=device).mul_(high - low).add_(low)
        spread = log2_variance.mul_(0.5).exp2_()
        z = torch.randn(1, length, hidden, generator=generator, device=device)
        z -= z.mean(-1, keepdim=True)
        offset = torch.randn(1, length, 1, generator=generator, device=device)
        hidden_states[flat] = (spread * (z + offset)).to(torch.bfloat16)
        grad_out[flat] *= FLAT_GRAD
    if case["id"].endswith(SEQTAIL_SUFFIX):
        grad_out[:, -1] *= SEQTAIL_GRAD
    result["grad_out"] = grad_out.to(torch.bfloat16)
    return result
