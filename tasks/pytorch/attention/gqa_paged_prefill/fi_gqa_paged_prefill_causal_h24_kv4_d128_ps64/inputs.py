"""Tables of the published FlashInfer Trace workloads of `gqa_paged_prefill_causal_h24_kv4_d128_ps64`.

RECORDED maps a published case ID to its workload's qo_indptr, kv_indptr, kv_last_page_len and kv_indices as runs [first page, count], all exactly as
recorded (flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c, blob/workloads/gqa_paged/gqa_paged_prefill_causal_h24_kv4_d128_ps64/, Apache-2.0). Any other
case has len_indptr - 1 equal sequences: max_qo_len queries and max_kv_len keys each over page ids drawn after the
queries, keys and values (distinct and in random order where the cache has at least as many pages as the case lists
page-table entries, else at random with repeats), the last page filled to make max_kv_len; its axes and scalars must
then agree (total_q = (len_indptr - 1) x max_qo_len, num_kv_indices = (len_indptr - 1) x ceil(max_kv_len / 64),
max_kv_len >= max_qo_len), or the generator raises. Every table keeps the definition's constraints (qo_indptr and
kv_indptr end at total_q and num_kv_indices), starts both at 0 and gives every sequence with queries at least as many
keys as queries, so every row sees at least one key. Every draw keeps every scaled logit sm_scale x q . k of a query
row against a key of its sequence (float64 from the bf16 inputs) at most 2^127 in magnitude, or the generator raises.

A case whose ID ends in _deep has one sequence of as many keys as queries in one page, so that its first row sees one
key: of its page ids, drawn in random order as above, it takes the page whose keys give that row's logit the lowest
value of any head among the pages that keep every logit of the sequence within 2^127; the generator raises unless
that logit is at most -0.7 x 2^127. A case whose ID ends in _edge has one sequence over the first pages, in that
order, that each keep every logit of every row against their keys within 2^127 and leave no row's two largest visible
logits in a head less than 1e-3 x |sm_scale| apart (judged with the pages taken before them); every other page is set
aside, and the generator raises if too few remain. Neither choice draws random numbers.

v_cache is standard normal rounded to bf16, drawn here before the page ids with the same calls as a built-in normal
input; the values the sampler returns as exactly 0 are redrawn after everything else, so every other element is the
built-in draw's.
(Where one key holds all but less than 1e-37 of a row's softmax mass, as in many rows of the cases with sm_scale 32
and -32, a zero value of that key leaves the output element near float32's subnormal range, where correct float32
kernels, with or without subnormal support, differ by up to the whole element.)
"""
import math

import torch

PAGE_SIZE = 64
LOGIT_LIMIT = 2.0 ** 127  # largest |sm_scale x q . k| of a query row against a key of its sequence
DEEP = 0.7 * LOGIT_LIMIT  # a _deep case's first row has a head whose logit is at most -DEEP
GAP = 1e-3  # an _edge case's rows keep their two largest visible logits in each head GAP x |sm_scale| apart
RECORDED = {
    'n2_q7_k7_p71': {"qo_indptr":[0,7],"kv_indptr":[0,7],"kv_indices":[[64,7]],"kv_last_page_len":[1,0]},
    'n2_q1_k1_p65': {"qo_indptr":[0,1],"kv_indptr":[0,1],"kv_indices":[[64,1]],"kv_last_page_len":[1,0]},
}


def make_inputs(case, inputs, generator, device):
    axes, scalars = case["axes"], case["scalars"]
    batch = axes["len_indptr"] - 1
    shape = (axes["num_pages"], axes["page_size"], axes["num_kv_heads"], axes["head_dim"])
    values = torch.randn(shape, generator=generator, device=device, dtype=torch.float32).to(torch.bfloat16)
    table = RECORDED.get(case["id"], {})

    def recorded_or(name, default):
        return torch.tensor(table[name], device=device) if name in table else default()

    if batch < 1:
        raise ValueError(f"case {case['id']}: len_indptr must be at least 2 (total_q >= 1 needs a sequence)")
    entries, pages = axes["num_kv_indices"], axes["num_pages"]
    per_sequence = entries // batch
    if not table:  # equal sequences: the axes and scalars must describe them
        queries, keys = scalars["max_qo_len"], scalars["max_kv_len"]
        if (axes["total_q"] != batch * queries or entries != batch * per_sequence
                or not (per_sequence - 1) * PAGE_SIZE < keys <= per_sequence * PAGE_SIZE or keys < queries):
            raise ValueError(f"case {case['id']}: {batch} equal sequences need total_q = {batch} x max_qo_len, "
                             f"num_kv_indices = {batch} x ceil(max_kv_len / {PAGE_SIZE}) and "
                             "max_kv_len >= max_qo_len")
    steps = torch.arange(batch + 1, device=device)
    tables = {"qo_indptr": recorded_or("qo_indptr", lambda: steps * scalars["max_qo_len"])}
    tables["kv_indptr"] = recorded_or("kv_indptr", lambda: steps * per_sequence)
    fill = scalars["max_kv_len"] - (per_sequence - 1) * PAGE_SIZE
    if "kv_indices" in table:
        tables["kv_indices"] = torch.cat([torch.arange(first, first + count, device=device)
                                          for first, count in table["kv_indices"]])
    elif entries <= pages:
        order = torch.randperm(pages, generator=generator, device=device)
        if case["id"].endswith("_deep"):
            tables["kv_indices"] = _deepest_page(case, inputs, order)
        elif case["id"].endswith("_edge"):
            tables["kv_indices"] = _edge_pages(case, inputs, order, fill)
        else:
            tables["kv_indices"] = order[:entries]
    else:
        tables["kv_indices"] = torch.randint(pages, (entries,), generator=generator, device=device)
    tables["kv_last_page_len"] = recorded_or(
        "kv_last_page_len", lambda: torch.tensor([fill] * batch + [0] * 1, device=device))
    _check_logits(case, inputs, tables)
    zero = values == 0
    while bool(zero.any()):
        values[zero] = torch.randn(int(zero.sum()), generator=generator, device=device).to(torch.bfloat16)
        zero = values == 0
    return {"v_cache": values, **{name: tensor.to(torch.int32) for name, tensor in tables.items()}}


def _deepest_page(case, inputs, order):
    """Of the pages in `order`, the one whose first keys give the first query row the lowest logit of any head against
    key 0, its only visible key, among those that keep every logit of every row against those keys within
    LOGIT_LIMIT (the first such page in `order` on a tie)."""
    queries = case["axes"]["total_q"]
    if case["axes"]["num_kv_indices"] != 1 or case["scalars"]["max_kv_len"] != queries:
        raise ValueError(f"case {case['id']}: a _deep case has one page holding as many keys as queries")
    rows = inputs["q"].double()
    keys = inputs["k_cache"][order, :queries].double()
    group = rows.shape[1] // keys.shape[2]
    logits = case["scalars"]["sm_scale"] * torch.einsum("qhd,pkhd->pqkh", rows,
                                                        keys.repeat_interleave(group, dim=2))
    within = (logits.abs() <= LOGIT_LIMIT).flatten(1).all(1)
    lowest = torch.where(within, logits[:, 0, 0].amin(1), math.inf)
    pick = int(torch.argmin(lowest))
    if not float(lowest[pick]) <= -DEEP:
        raise ValueError(f"case {case['id']}: no page puts a logit of the first row at or below -0.7 x 2^127 "
                         "while every logit stays within 2^127")
    return order[pick:pick + 1]


def _edge_pages(case, inputs, order, fill):
    """The first num_kv_indices pages of `order`, in that order, that each keep every logit of every row against their
    keys within LOGIT_LIMIT and leave no row's two largest visible logits in a head less than GAP x |sm_scale| apart,
    each page judged in its table slot together with the pages taken before it; any other page is set aside."""
    entries, queries, keys = case["axes"]["num_kv_indices"], case["axes"]["total_q"], case["scalars"]["max_kv_len"]
    if case["axes"]["len_indptr"] != 2:
        raise ValueError(f"case {case['id']}: an _edge case has one sequence")
    scale = case["scalars"]["sm_scale"]
    rows = inputs["q"].double()
    group = rows.shape[1] // inputs["k_cache"].shape[2]
    keys_of = inputs["k_cache"].double().repeat_interleave(group, dim=2)
    sees = keys - queries + 1 + torch.arange(queries, device=rows.device)  # row i sees the keys before sees[i]
    first = second = torch.full(rows.shape[:2], -math.inf, dtype=torch.float64, device=rows.device)
    chosen = []
    for page in order.tolist():
        slot = len(chosen)
        width = PAGE_SIZE if slot < entries - 1 else fill
        logits = scale * torch.einsum("qhd,khd->kqh", rows, keys_of[page, :width])
        if bool((logits.abs() > LOGIT_LIMIT).any()):
            continue
        visible = (slot * PAGE_SIZE + torch.arange(width, device=rows.device))[:, None] < sees[None, :]
        top = torch.cat([first[None], second[None], logits.masked_fill(~visible[:, :, None], -math.inf)]).topk(2, 0)
        if bool(((top.values[1] > -math.inf) & (top.values[0] - top.values[1] < GAP * abs(scale))).any()):
            continue
        first, second = top.values[0], top.values[1]
        chosen.append(page)
        if len(chosen) == entries:
            return torch.tensor(chosen, device=order.device)
    raise ValueError(f"case {case['id']}: too few pages keep the logits within 2^127 and apart by {GAP} x |sm_scale|")


def _check_logits(case, inputs, tables):
    """Raise unless sm_scale is finite and every scaled logit of a query row against a key of its sequence is at
    most LOGIT_LIMIT in magnitude (float64 from the bf16 inputs)."""
    scale = float(case["scalars"]["sm_scale"])
    if not math.isfinite(scale):
        raise ValueError(f"case {case['id']}: sm_scale must be finite")
    q, k_cache = inputs["q"], inputs["k_cache"]
    kv_heads, width = k_cache.shape[2], k_cache.shape[3]
    group = q.shape[1] // kv_heads
    qo, kv, last = (tables[name].tolist() for name in ("qo_indptr", "kv_indptr", "kv_last_page_len"))
    for b in range(len(qo) - 1):
        pages = tables["kv_indices"][kv[b]:kv[b + 1]].long()
        if qo[b] == qo[b + 1] or pages.numel() == 0:
            continue
        keys = k_cache[pages].reshape(-1, kv_heads, width)[:(pages.numel() - 1) * PAGE_SIZE + last[b]].double()
        rows = q[qo[b]:qo[b + 1]].double().view(-1, kv_heads, group, width)
        largest = float(torch.einsum("qjgd,kjd->qjgk", rows, keys).abs().amax()) * abs(scale)
        if largest > LOGIT_LIMIT:
            raise ValueError(f"case {case['id']}: a scaled logit of {largest:.4g} in magnitude is past 2^127")
