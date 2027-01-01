"""Inputs of the BGE encoders' attention block in a training step.

hidden_states is the previous layer's output LayerNorm applied to a synthetic residual stream r: normal, each channel
scaled by exp(0.5 z), z standard normal, with 4 random outlier channels at 8 times the median scale, its component
along a random direction u removed and normalized per token to unit mean square, plus a component of norm
16 (1 + 0.04 z) along u (the residual stream's mean direction, zero on the special channels below). Three tokens of
every sequence are special, as in trained BERT encoders: the first ([CLS]), the last ([SEP]) and a second separator at
a random position in [64, seq_len - 2] (the [SEP] between the two segments of a sentence pair). Each one's residual
lies almost entirely on its own 3 random "massive" channels (99.99% of its square norm). Each token's r is normalized
to zero mean and unit variance over its 1024 channels and scaled and shifted by the previous LayerNorm's weight and
bias: normal with mean 0.87 and standard deviation 0.053, 2 channels at 0.25, and normal with mean 0.03 and standard
deviation 0.06, 2 channels at -0.45 and 2 at 0.35.

The scales follow the trained checkpoint's per-tensor statistics. The projections are normal with standard deviation
0.038 (query, key), 0.028 (value) and 0.029 (dense), and so are the biases of query (0.083), key (0.147), value (0.02,
with 4 channels at +-0.15) and dense (0.027, with 2 channels at +-0.15). layer_norm_weight is normal with mean 0.91
and standard deviation 0.077, with 2 channels at 0.75, one at 1.8 and one at 2.6; layer_norm_bias is normal with mean 0
and standard deviation 0.128, with one channel at -1.5 and one at 1.2.

Random weights give nearly uniform attention, so the heads are given the roles trained heads have:
- temperatures: each head's query and key rows are scaled by a factor log-uniform on [1, 1.2] (row norms up to the
  trained maximum, about 1.46);
- self heads: in 2 heads the key rows are 0.7 times the query rows plus 0.71 times their own draw, so a query attends
  mostly to its own token;
- the special tokens' keys: key_weight's columns at the 9 massive channels are 0.2 times the usual, and in every head
  the key row c0 reads [CLS] and the row c1 reads both separators, so that [CLS] and the last [SEP] get a key of 26
  there and the middle [SEP] exactly 0.96 times the last one's (solved from the drawn hidden states, since every token
  carries the previous norm's bias on the other separator's channels);
- weak sinks: in every head the query rows c0 and c1 read u, the direction every ordinary token shares, so that the
  queries give [CLS] and the separators a head-dependent logit offset uniform on [0, 7];
- strong sinks: in one head 5 more key rows read [CLS] and their query rows read u, each adding a logit uniform on
  [20, 26] (a [CLS] logit of about 95 to 140 for every ordinary query); in 2 heads 5 more key rows read the separators,
  each adding uniform on [42, 46], so that the last [SEP] gets a logit of about 180 to 265 for every ordinary query,
  past the first 64 keys, and the middle [SEP] one about 9 lower;
- value_weight's columns at the massive channels are 0.1 times the usual, so the special tokens' values are about a
  tenth of an ordinary token's and attending to them is close to a no-op, while the two separators' values differ.

Cases whose id ends in "_flat" hold a flat sequence: the first sequence when there are several, the only one otherwise.
Its tokens are small vectors, drawn after every other input: each token's hidden state is s (z - mean(z)) + s c, z
standard normal over the 1024 channels, c standard normal, s^2 log-uniform on [2^-15, 2^-11]. In these cases dense_bias
is -dense_weight @ value_bias (float64 from the bfloat16 values, rounded to bfloat16) in place of its draw. The flat
sequence's keys and values are then the biases plus small terms, its attention output nearly value_bias, and its
LayerNorm input has a variance about its mean near s^2, where 1 / sqrt(var + epsilon) differs between the epsilons of
the domain. The other inputs are those of the same draw without the suffix's structure.

epsilon is the LayerNorm's epsilon: 1e-12 (BGE-large-en-v1.5, the default) or 1e-5 (BGE-M3, BGE-reranker-v2-m3);
make_inputs refuses any other value, and any call of more than 32768 tokens (batch x seq_len).
"""
import math

import torch

HEAD_DIM = 64
PREVIOUS_NORM_EPS = 1e-12  # the previous LayerNorm's epsilon, as BGE-large-en-v1.5's
MODEL_EPSILONS = (1e-12, 1e-5)  # layer_norm_eps of BGE-large-en-v1.5, and of BGE-M3 and BGE-reranker-v2-m3
MAX_TOKENS = 32768  # batch x seq_len of a training micro-batch: 64 x 512 or 4 x 8192
CHANNEL_SPREAD = 0.5
OUTLIER_CHANNELS = 4
OUTLIER_SCALE = 8.0
SHARED_NORM = 16.0
SHARED_SPREAD = 0.04  # relative spread of each token's component along u
SPECIAL_CHANNELS = 3  # massive channels of each special token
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
SPECIAL_KEY = 26.0  # key of [CLS] and of the last [SEP] on the rows that read them
SPECIAL_KEY_COLUMNS = 0.2
ROW_RANDOM = 0.3  # the rows that read special tokens keep this share of their random entries
SECOND = 0.96  # the middle [SEP]'s key relative to the last one's
WEAK_SINK = 7.0  # logit offsets of [CLS] and of the separators, uniform on [0, WEAK_SINK] per head
STRONG_ROWS = 5
STRONG_CLS = (20.0, 26.0)  # logit added by each strong row
STRONG_SEP = (42.0, 46.0)
STRONG_SEP_HEADS = 2
SPECIAL_VALUE = 0.1
FLAT_SUFFIX = "_flat"
FLAT_LOG2_VARIANCE = (-15.0, -11.0)  # log2 of a flat token's variance, uniform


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
    outliers = torch.randperm(hidden, generator=generator, device=device)[:OUTLIER_CHANNELS]
    scale[outliers] = OUTLIER_SCALE * scale.median()
    scale /= scale.square().mean().sqrt()
    special = torch.randperm(hidden, generator=generator, device=device)[:3 * SPECIAL_CHANNELS].view(3, -1)
    shared = torch.randn(hidden, generator=generator, device=device)
    shared[special.flatten()] = 0
    shared /= shared.norm()
    sequences = torch.arange(batch, device=device)
    middle = torch.randint(FIRST_TILE, length - 1, (batch,), generator=generator, device=device)
    positions = (torch.zeros_like(middle), torch.full_like(middle, length - 1), middle)  # [CLS], [SEP], middle [SEP]
    residual = torch.randn(batch, length, hidden, generator=generator, device=device).mul_(scale)
    residual -= (residual @ shared)[..., None] * shared
    residual *= hidden ** 0.5 / residual.norm(dim=-1, keepdim=True)
    along = torch.randn(batch, length, 1, generator=generator, device=device).mul_(SHARED_SPREAD).add_(1)
    residual.addcmul_(along, SHARED_NORM * shared)
    for position, channels in zip(positions, special):
        direction = torch.zeros(hidden, device=device)
        direction[channels] = torch.randn(SPECIAL_CHANNELS, generator=generator, device=device)
        direction /= direction.norm()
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
    for position, channels in zip(positions, special):
        values = x[sequences, position][:, channels].mean(0)
        reader = torch.zeros(hidden, device=device)
        reader[channels] = values / values.square().sum()
        readers.append(reader)
    cls_reader, sep_reader, middle_reader = readers
    # Every token holds the previous norm's bias on the other separator's channels, so solve for the mix of the two
    # readers that gives the last [SEP] exactly 1 and the middle one exactly SECOND.
    pair = torch.stack([x[sequences, positions[1]].mean(0), x[sequences, positions[2]].mean(0)])
    (a, b), (c, d) = (pair.double() @ torch.stack([sep_reader, middle_reader]).double().T).tolist()
    separator_reader = ((d - b * SECOND) * sep_reader + (a * SECOND - c) * middle_reader) / (a * d - b * c)
    # The shared direction in hidden_states, and how much of it an ordinary token holds.
    centered = shared - shared.mean()
    shared_x = norm_weight * centered
    shared_x /= shared_x.norm()
    reading = (x @ shared_x).median()
    del x
    per_logit = 1 / (HEAD_DIM ** -0.5 * SPECIAL_KEY * reading)  # query strength along shared_x per unit of logit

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
    rows = torch.randperm(HEAD_DIM, generator=generator, device=device)[:2 + STRONG_ROWS].tolist()
    cls_key = SPECIAL_KEY * cls_reader
    sep_key = SPECIAL_KEY * separator_reader
    weak = _uniform((0.0, WEAK_SINK), (2, heads, 1), generator, device)
    for row, special_key, offsets in ((rows[0], cls_key, weak[0]), (rows[1], sep_key, weak[1])):
        key[:, row] = key[:, row] * ROW_RANDOM + special_key
        query[:, row] = query[:, row] * ROW_RANDOM + offsets * per_logit * shared_x
    for chosen, special_key, bounds in ((strong_cls, cls_key, STRONG_CLS), (strong_sep, sep_key, STRONG_SEP)):
        for h in chosen:
            offsets = _uniform(bounds, (STRONG_ROWS, 1), generator, device)
            key[h, rows[2:]] = key[h, rows[2:]] * ROW_RANDOM + special_key
            query[h, rows[2:]] = query[h, rows[2:]] * ROW_RANDOM + offsets * per_logit * shared_x
    norm = {"layer_norm_weight": _drawn(hidden, *NORM_WEIGHT, generator, device),
            "layer_norm_bias": _drawn(hidden, *NORM_BIAS, generator, device)}
    result = {"hidden_states": hidden_states}
    for name in ("query", "key", "value", "dense"):
        result[f"{name}_weight"] = weights[f"{name}_weight"].to(torch.bfloat16)
        result[f"{name}_bias"] = biases[f"{name}_bias"].to(torch.bfloat16)
    result.update({name: value.to(torch.bfloat16) for name, value in norm.items()})
    if case["id"].endswith(FLAT_SUFFIX):
        result["dense_bias"] = -(result["dense_weight"].double() @ result["value_bias"].double()).to(torch.bfloat16)
        flat = slice(0, 1)
        low, high = FLAT_LOG2_VARIANCE
        log2_variance = torch.rand(1, length, 1, generator=generator, device=device).mul_(high - low).add_(low)
        spread = log2_variance.mul_(0.5).exp2_()
        z = torch.randn(1, length, hidden, generator=generator, device=device)
        z -= z.mean(-1, keepdim=True)
        offset = torch.randn(1, length, 1, generator=generator, device=device)
        hidden_states[flat] = (spread * (z + offset)).to(torch.bfloat16)
    return result
