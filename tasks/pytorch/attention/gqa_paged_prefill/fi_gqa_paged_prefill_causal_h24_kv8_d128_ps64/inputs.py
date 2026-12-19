"""Tables of the published FlashInfer Trace workloads of `gqa_paged_prefill_causal_h24_kv8_d128_ps64`.

RECORDED maps a published case ID to its workload's qo_indptr, kv_indptr, kv_last_page_len and kv_indices as runs [first page, count], all exactly as
recorded (flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c, blob/workloads/gqa_paged/gqa_paged_prefill_causal_h24_kv8_d128_ps64/, Apache-2.0), except a kv_indices of more than 4096 runs, whose page ids are drawn. ADDED
maps an added case to its qo_indptr, kv_indptr and kv_last_page_len, or to its sequences as [queries, pages,
last-page length] in an order drawn per seed (a permutation drawn first); its page ids are drawn: distinct random
pages in random order, or random pages with repeats where it lists more entries than the cache has pages. A case in
neither table has len_indptr - 1 equal sequences: max_qo_len queries and max_kv_len keys each over distinct random
pages (random pages with repeats where num_kv_indices exceeds num_pages), the last page filled to make max_kv_len;
its axes and scalars must then agree (total_q = (len_indptr - 1) x max_qo_len, num_kv_indices = (len_indptr - 1) x
ceil(max_kv_len / 64), max_kv_len >= max_qo_len), or the generator raises. EDGE maps an added case of one page per
sequence to the sequences whose first row, which sees one key, gets a key whose scaled logit is at most -2.2e38
(first tuple) or at least 2.2e38 (second) in some head: its sequences take their pages in order from the drawn
permutation, each the first page left whose slots holding the sequence's keys give every query row of the case
scaled logits within +-2.34e38 and that meets its row's target (float64 logits; no random numbers are drawn). FIT
does the same per sequence: each page of a sequence with queries is the first page left of the drawn permutation
whose slots holding the sequence's keys give the sequence's own query rows scaled logits within +-2.34e38, the page
of a sequence FIT lists (one page, as many keys as queries) also giving its first row a logit of at most -2.2e38
(first tuple) or at least 2.2e38 (second) in some head, and a sequence without queries takes the next pages left. Every
table keeps the definition's constraints (qo_indptr and kv_indptr end at total_q and num_kv_indices), starts both at
0 and gives every sequence with queries at least as many keys as queries, so every row sees at least one key. Every
draw keeps every scaled logit sm_scale * q . k of a query row against a key of its sequence (float64 from the bf16
inputs) within +-2.35e38, where lse is finite in float32, or the generator raises.

v_cache is standard normal rounded to bf16, drawn first, with the same calls as a built-in normal input; the
values the sampler returns as exactly 0 are redrawn after everything else, so every other element is the built-in
draw's. (Where one key holds all but less than 1e-37 of a row's softmax mass, as in many rows of the cases with
sm_scale 8 and -8, a zero value of that key leaves the output element below 1e-36, near float32's subnormal range,
where correct float32 kernels, with or without subnormal support, differ by up to the whole element.)
"""
import math

import torch

PAGE_SIZE = 64
RECORDED = {
    'n2_q7_k7_p8': {"qo_indptr":[0,7],"kv_indptr":[0,7],"kv_indices":[[1,7]],"kv_last_page_len":[1,0]},
    'n28_q16372_k16372_p77646': {"qo_indptr":[0,145,311,484,886,1222,1568,1908,2250,2695,3049,3595,4042,4555,5093,5638,6413,6974,7689,8514,9110,10050,11131,12281,13236,14199,15449,16372],"kv_indptr":[0,145,311,484,886,1222,1568,1908,2250,2695,3049,3595,4042,4555,5093,5638,6413,6974,7689,8514,9110,10050,11131,12281,13236,14199,15449,16372],"kv_indices":[[61274,16372]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n4_q1280_k1280_p7186': {"qo_indptr":[0,378,801,1280],"kv_indptr":[0,378,801,1280],"kv_indices":[[5906,1280]],"kv_last_page_len":[1,1,1,0]},
    'n2_q95_k95_p61274': {"qo_indptr":[0,95],"kv_indptr":[0,95],"kv_indices":[[61179,95]],"kv_last_page_len":[1,0]},
    'n5_q4256_k4256_p81902': {"qo_indptr":[0,937,2054,3233,4256],"kv_indptr":[0,937,2054,3233,4256],"kv_indices":[[77646,4256]],"kv_last_page_len":[1,1,1,1,0]},
    'n2_q1_k1_p17': {"qo_indptr":[0,1],"kv_indptr":[0,1],"kv_indices":[[16,1]],"kv_last_page_len":[1,0]},
    'n2_q615_k615_p838': {"qo_indptr":[0,615],"kv_indptr":[0,615],"kv_indices":[[223,615]],"kv_last_page_len":[1,0]},
    'n2_q204_k204_p222': {"qo_indptr":[0,204],"kv_indptr":[0,204],"kv_indices":[[18,204]],"kv_last_page_len":[1,0]},
    'n2_q349_k349_p13031': {"qo_indptr":[0,349],"kv_indptr":[0,349],"kv_indices":[[12682,349]],"kv_last_page_len":[1,0]},
    'n8_q9077_k9077_p26553': {"qo_indptr":[0,1215,2448,3773,5041,6355,7708,9077],"kv_indptr":[0,1215,2448,3773,5041,6355,7708,9077],"kv_indices":[[17476,9077]],"kv_last_page_len":[1,1,1,1,1,1,1,0]},
    'n2_q892_k892_p43676': {"qo_indptr":[0,892],"kv_indptr":[0,892],"kv_indices":[[42784,892]],"kv_last_page_len":[1,0]},
    'n2_q136_k136_p4935': {"qo_indptr":[0,136],"kv_indptr":[0,136],"kv_indices":[[4799,136]],"kv_last_page_len":[1,0]},
    'n8_q3273_k3273_p16304': {"qo_indptr":[0,378,764,1232,1699,2244,2722,3273],"kv_indptr":[0,378,764,1232,1699,2244,2722,3273],"kv_indices":[[13031,3273]],"kv_last_page_len":[1,1,1,1,1,1,1,0]},
    'n2_q170_k170_p1142': {"qo_indptr":[0,170],"kv_indptr":[0,170],"kv_indices":[[972,170]],"kv_last_page_len":[1,0]},
    'n4_q622_k622_p5557': {"qo_indptr":[0,270,462,622],"kv_indptr":[0,270,462,622],"kv_indices":[[4935,622]],"kv_last_page_len":[1,1,1,0]},
    'n2_q92_k92_p11111': {"qo_indptr":[0,92],"kv_indptr":[0,92],"kv_indices":[[11019,92]],"kv_last_page_len":[1,0]},
    'n2_q1168_k1168_p3579': {"qo_indptr":[0,1168],"kv_indptr":[0,1168],"kv_indices":[[2411,1168]],"kv_last_page_len":[1,0]},
    'n16_q6069_k6069_p32757': {"qo_indptr":[0,206,373,612,836,1112,1442,1938,2411,2963,3408,3939,4463,4999,5601,6069],"kv_indptr":[0,206,373,612,836,1112,1442,1938,2411,2963,3408,3939,4463,4999,5601,6069],"kv_indices":[[26688,6069]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n8_q1564_k1564_p12675': {"qo_indptr":[0,165,292,505,657,936,1182,1564],"kv_indptr":[0,165,292,505,657,936,1182,1564],"kv_indices":[[11111,1564]],"kv_last_page_len":[1,1,1,1,1,1,1,0]},
}
# Added cases' tables (see the docstring); their page ids are drawn.
ADDED = {
    'n9_q407_k28_p100': {"qo_indptr":[0,37,38,238,302,307,407,407,407],"kv_indptr":[0,1,4,20,21,24,26,28,28],"kv_last_page_len":[37,1,40,64,5,64,10,64,0]},
    'n6_q868_k166_p400': {"qo_indptr":[0,300,364,365,368,868],"kv_indptr":[0,5,105,145,146,166],"kv_last_page_len":[44,17,64,3,1,0]},
    'n15_q4122_k4097_p4997': {"qo_indptr":[0,16,48,112,240,496,1008,2032,4080,4087,4094,4101,4108,4115,4122],"kv_indptr":[0,1,2,3,5,9,17,33,65,129,257,513,1025,2049,4097],"kv_last_page_len":[16,32,64,64,64,64,64,64,64,64,64,64,64,64,0]},
    'n9_q11_k7_p16': {"qo_indptr":[0,1,3,6,7,8,10,10,11],"kv_indptr":[0,1,2,3,4,5,6,6,7],"kv_last_page_len":[1,2,3,2,1,5,64,1,0]},
    'n2_q3_k16372_p16400': {"qo_indptr":[0,3],"kv_indptr":[0,16372],"kv_last_page_len":[64,0]},
    'n4_q44_k4_p10': {"qo_indptr":[0,10,11,44],"kv_indptr":[0,1,3,4],"kv_last_page_len":[10,50,40,0]},
    'n4_q14_k12288_p12388': {"qo_indptr":[0,0,7,14],"kv_indptr":[0,0,4096,12288],"kv_last_page_len":[64,64,64,0]},
    'n6_q436_k63_p200': {"qo_indptr":[0,129,145,395,396,436],"kv_indptr":[0,3,53,61,62,63],"kv_last_page_len":[1,33,58,7,40,0]},
    'n2_q16372_k257_p307': {"qo_indptr":[0,16372],"kv_indptr":[0,257],"kv_last_page_len":[38,0]},
    'n4_q251_k210_p64': {"qo_indptr":[0,50,51,251],"kv_indptr":[0,120,180,210],"kv_last_page_len":[9,64,1,0]},
    'n7_q159_k14_p40': {"sequences":[[20,1,20],[3,5,9],[90,4,50],[1,1,64],[45,2,1],[0,1,30]]},
    'n28_q3047_k186_p250': {"qo_indptr":[0,1,3,3,6,7,11,11,13,14,17,18,20,24,3024,3025,3028,3030,3031,3033,3033,3036,3037,3041,3041,3043,3044,3047],"kv_indptr":[0,1,2,2,4,5,6,7,9,12,13,15,16,18,168,169,172,173,174,175,175,177,178,179,180,182,185,186],"kv_last_page_len":[1,7,64,1,64,4,5,30,17,3,64,2,9,50,33,40,64,1,7,64,1,64,4,5,30,17,3,0]},
    'n5_q12_k4_p16000': {"qo_indptr":[0,3,5,9,12],"kv_indptr":[0,1,2,3,4],"kv_last_page_len":[3,2,4,3,0]},
    'n18_q15_k2630_p3000': {"qo_indptr":[0,1,1,2,3,4,4,5,6,7,8,9,10,11,12,13,14,15],"kv_indptr":[0,1,1,2,3,5,13,77,142,270,399,592,848,1105,1490,2003,2629,2630],"kv_last_page_len":[1,64,63,64,1,52,63,1,63,1,1,63,1,1,1,1,3,0]},
    'n28_q23_k16372_p81902': {"qo_indptr":[0,1,1,2,3,3,4,5,6,7,8,8,9,10,11,12,13,14,15,16,16,17,18,19,20,21,22,23],"kv_indptr":[0,1,1,2,3,6,8,10,26,90,155,155,283,412,605,861,1118,1431,1944,2570,2571,3340,4365,5928,7977,7978,7979,16372],"kv_last_page_len":[1,64,2,63,1,1,63,40,63,1,64,63,1,57,63,1,32,1,1,64,1,1,33,1,3,9,61,0]},
    'n28_q22_k16372_p81902': {"qo_indptr":[0,1,2,2,3,4,4,5,6,7,8,9,10,10,11,12,13,14,15,16,17,18,19,19,19,20,21,22],"kv_indptr":[0,1,2,7,10,74,74,139,268,409,665,922,1313,1314,1830,2534,2535,2536,3630,5193,5201,5233,5234,5235,5235,5423,5517,16372],"kv_last_page_len":[2,1,44,1,64,64,3,8,41,64,6,40,64,40,8,63,7,49,31,52,63,1,5,64,32,48,61,0]},
    'n28_q24_k16372_p81902': {"qo_indptr":[0,1,2,2,3,4,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,19,20,21,22,23,24],"kv_indptr":[0,1,2,4,7,72,72,201,458,771,1334,1350,1351,1352,1368,1432,1561,1754,2651,3867,3868,3871,3871,4128,4129,4239,4240,16372],"kv_last_page_len":[1,5,6,3,1,64,3,3,33,33,39,64,3,40,63,1,59,1,17,2,1,64,1,33,25,15,61,0]},
    'n13_q10_k134_p400': {"qo_indptr":[0,1,1,2,3,4,4,5,6,7,8,9,10],"kv_indptr":[0,1,1,2,3,5,9,17,33,66,130,131,134],"kv_last_page_len":[1,64,3,64,1,8,63,63,1,63,7,2,0]},
    'n10_q7_k89_p300': {"qo_indptr":[0,1,2,2,3,4,5,6,6,7],"kv_indptr":[0,1,2,3,5,8,24,88,88,89],"kv_last_page_len":[1,2,64,1,1,40,61,64,33,0]},
    'n10_q7_k9_p16000': {"qo_indptr":[0,1,1,2,3,4,4,5,6,7],"kv_indptr":[0,1,2,3,4,5,5,7,8,9],"kv_last_page_len":[1,64,1,2,1,64,1,1,3,0]},
    'n10_q6_k16372_p40000': {"qo_indptr":[0,1,2,2,3,4,5,6,6,6],"kv_indptr":[0,1,2,2,3,4,5,6,6,16372],"kv_last_page_len":[1,1,64,2,1,1,3,64,61,0]},
    'n14_q81_k16372_p20000': {"qo_indptr":[0,16,19,20,22,27,27,34,50,54,54,63,65,81],"kv_indptr":[0,626,939,1068,1069,1210,1212,1469,1470,1535,1535,2051,2053,16372],"kv_last_page_len":[1,32,1,2,40,36,6,16,4,64,40,1,61,0]},
    'n13_q87_k16372_p20000': {"qo_indptr":[0,2,18,27,27,28,31,43,48,64,64,71,87],"kv_indptr":[0,641,898,1027,1027,1028,1093,1094,1485,2001,2004,2069,16372],"kv_last_page_len":[1,16,8,64,1,3,12,40,40,1,4,61,0]},
    'n10_q60_k16372_p20000': {"qo_indptr":[0,16,18,19,25,25,28,39,55,60],"kv_indptr":[0,563,692,693,950,951,1016,1017,1330,16372],"kv_last_page_len":[33,2,3,5,10,2,11,32,61,0]},
    'n9_q52_k76_p200': {"qo_indptr":[0,16,18,27,27,32,33,36,52],"kv_indptr":[0,64,65,66,67,70,71,75,76],"kv_last_page_len":[63,3,9,50,1,1,8,64,0]},
    'n7_q14_k6_p16000': {"qo_indptr":[0,3,5,9,9,12,14],"kv_indptr":[0,1,2,3,4,5,6],"kv_last_page_len":[3,2,4,4,3,4,0]},
    'n7_q14_k16372_p40000': {"qo_indptr":[0,3,5,5,9,11,14],"kv_indptr":[0,1,2,16369,16370,16371,16372],"kv_last_page_len":[3,2,61,4,5,3,0]},
    'n8_q16372_k1155_p2000': {"qo_indptr":[0,16000,16200,16300,16301,16301,16351,16372],"kv_indptr":[0,251,877,879,1020,1025,1154,1155],"kv_last_page_len":[30,1,36,40,44,8,21,0]},
    'n10_q16372_k1652_p2000': {"qo_indptr":[0,300,364,381,382,382,482,547,552,16372],"kv_indptr":[0,626,627,768,1025,1025,1338,1403,1404,1652],"kv_last_page_len":[1,64,40,1,64,32,1,5,42,0]},
    'n8_q16372_k1206_p2000': {"qo_indptr":[0,129,146,149,219,219,220,16372],"kv_indptr":[0,563,564,693,950,952,953,1206],"kv_last_page_len":[33,17,3,16,36,1,54,0]},
    'n7_q24_k6_p16000': {"qo_indptr":[0,17,18,20,21,24,24],"kv_indptr":[0,1,2,3,4,5,6],"kv_last_page_len":[17,1,17,1,3,10,0]},
    'n7_q25_k16372_p40000': {"qo_indptr":[0,17,18,18,19,22,25],"kv_indptr":[0,1,2,16369,16370,16371,16372],"kv_last_page_len":[17,1,61,1,3,3,0]},
}
EDGE = {
    'n5_q12_k4_p16000': ((0, 2), (1, 3)),
}
FIT = {
    'n10_q7_k9_p16000': ((0, 4), (2, 7)),
    'n10_q6_k16372_p40000': ((0, 4), (1, 5)),
    'n7_q14_k6_p16000': ((0, 2), (1, 4)),
    'n7_q14_k16372_p40000': ((0, 5), (1, 3)),
    'n7_q24_k6_p16000': ((1, 4), (3,)),
    'n7_q25_k16372_p40000': ((1, 4), (3, 5)),
}
EDGE_LIMIT, EDGE_DEPTH = 2.34e38, 2.2e38
LOGIT_LIMIT = 2.35e38  # largest |sm_scale * q . k| of a query row against a key of its sequence


def _edge_pages(case, inputs, tables, perm):
    """Page ids of an EDGE case, one page per sequence, in order: each sequence takes the first page of perm not yet
    taken whose slots holding its keys give every query row of the case scaled logits within +-EDGE_LIMIT, and the
    sequences EDGE lists also need slot 0 (key 0) to give their row 0, which sees only that key, a logit of at most
    -EDGE_DEPTH (first tuple) or at least EDGE_DEPTH (second) in some head. Float64 logits; no random numbers are
    drawn."""
    deep, high = EDGE[case["id"]]
    qo, kv = tables["qo_indptr"].tolist(), tables["kv_indptr"].tolist()
    last = tables["kv_last_page_len"].tolist()
    q = inputs["q"].double()
    rows, heads, width = q.shape
    kv_heads = inputs["k_cache"].shape[2]
    slots = max(last[:len(qo) - 1])
    keys = inputs["k_cache"][perm, :slots].double()
    logits = torch.einsum("tkgd,pskd->pstkg", q.view(rows, kv_heads, -1, width), keys)
    logits = logits.reshape(len(perm), slots, rows, heads) * case["scalars"]["sm_scale"]
    taken, chosen = torch.zeros(len(perm), dtype=torch.bool, device=perm.device), []
    for b in range(len(qo) - 1):
        assert kv[b + 1] - kv[b] == 1 and last[b] == qo[b + 1] - qo[b]
        ok = ~taken & (logits[:, :last[b]].abs() <= EDGE_LIMIT).flatten(1).all(1)
        if b in deep + high:
            first = logits[:, 0, qo[b]]
            ok &= ((first <= -EDGE_DEPTH) if b in deep else (first >= EDGE_DEPTH)).any(1)
        if not bool(ok.any()):
            raise ValueError(f"case {case['id']}: no page left for sequence {b}")
        slot = int(ok.int().argmax())
        taken[slot] = True
        chosen.append(slot)
    return perm[chosen]


def _fit_pages(case, inputs, tables, perm):
    """Page ids of a FIT case, taken from perm in order, sequence by sequence: a sequence without queries takes the
    next pages not yet taken; each page of a sequence with queries is the first page of perm not yet taken whose slots
    holding the sequence's keys give every query row of the sequence scaled logits within +-EDGE_LIMIT, and the one
    page of a sequence FIT lists (as many keys as queries, so its row 0 sees slot 0 only) must also give row 0 a
    logit of at most -EDGE_DEPTH (first tuple) or at least EDGE_DEPTH (second) in some head. Float64 logits; no
    random numbers are drawn."""
    deep, high = FIT[case["id"]]
    qo, kv = tables["qo_indptr"].tolist(), tables["kv_indptr"].tolist()
    last = tables["kv_last_page_len"].tolist()
    scale = case["scalars"]["sm_scale"]
    q, cache = inputs["q"], inputs["k_cache"]
    heads, width = q.shape[1], q.shape[2]
    kv_heads = cache.shape[2]
    taken, chosen = torch.zeros(len(perm), dtype=torch.bool, device=perm.device), []
    for b in range(len(qo) - 1):
        count = kv[b + 1] - kv[b]
        if count and qo[b + 1] == qo[b]:
            free = torch.nonzero(~taken).view(-1)[:count]
            if free.numel() < count:
                raise ValueError(f"case {case['id']}: no page left for sequence {b}")
            taken[free] = True
            chosen.extend(free.tolist())
            continue
        if not count:
            continue
        rows = q[qo[b]:qo[b + 1]].double().view(-1, kv_heads, heads // kv_heads, width)
        slots = PAGE_SIZE if count > 1 else last[b]
        full, tail, first = [], [], []
        for part in perm.split(2048):
            logits = torch.einsum("tkgd,pskd->pstkg", rows, cache[part, :slots].double()) * scale
            fits = (logits.abs() <= EDGE_LIMIT).flatten(2).all(2)
            full.append(fits.all(1))
            tail.append(fits[:, :last[b]].all(1))
            first.append(logits[:, 0, 0].flatten(1))
        full, tail, first = torch.cat(full), torch.cat(tail), torch.cat(first)
        for page in range(count):
            ok = ~taken & (tail if page == count - 1 else full)
            if page == 0 and b in deep + high:
                assert count == 1 and last[b] == qo[b + 1] - qo[b]
                ok &= ((first <= -EDGE_DEPTH) if b in deep else (first >= EDGE_DEPTH)).any(1)
            if not bool(ok.any()):
                raise ValueError(f"case {case['id']}: no page left for sequence {b}")
            slot = int(ok.int().argmax())
            taken[slot] = True
            chosen.append(slot)
    return perm[chosen]


def _check_logits(case, inputs, tables):
    """Raise unless sm_scale is finite and every scaled logit of a query row against a key of its sequence is at
    most LOGIT_LIMIT in magnitude (float64 from the bf16 inputs). Where |sm_scale| x the largest row norm of q x the
    largest key norm's bound (sqrt(head_dim) x the cache's largest |value|) stays below the limit, no logit can pass
    it. The cache and q are read in slices, so no whole-cache temporary is held."""
    scale = abs(float(case["scalars"]["sm_scale"]))
    if not math.isfinite(scale):
        raise ValueError(f"case {case['id']}: sm_scale must be finite")
    q, cache = inputs["q"], inputs["k_cache"]
    rows, heads, width = q.shape
    kv_heads = cache.shape[2]
    q_norm = max(float(torch.linalg.vector_norm(part.float(), dim=-1).amax()) for part in q.split(4096))
    top = max(float(part.abs().amax()) for part in cache.view(-1).split(1 << 26))
    if scale * q_norm * top * math.sqrt(width) * (1 + 1e-4) <= LOGIT_LIMIT:
        return
    qo, kv = tables["qo_indptr"].tolist(), tables["kv_indptr"].tolist()
    last = tables["kv_last_page_len"].tolist()
    for b in range(len(qo) - 1):
        pages = tables["kv_indices"][kv[b]:kv[b + 1]].long()
        if qo[b + 1] == qo[b] or pages.numel() == 0:
            continue
        count = (pages.numel() - 1) * PAGE_SIZE + last[b]
        keys = cache[pages].reshape(-1, kv_heads, width)[:count].double()
        step = max(1, (1 << 24) // (count * heads))
        for start in range(qo[b], qo[b + 1], step):
            part = q[start:min(start + step, qo[b + 1])].double().view(-1, kv_heads, heads // kv_heads, width)
            largest = float(torch.einsum("tkgd,jkd->tkgj", part, keys).abs().amax()) * scale
            if largest > LOGIT_LIMIT:
                raise ValueError(f"case {case['id']}: a scaled logit of {largest:.4g} in magnitude is past 2.35e38")


def make_inputs(case, inputs, generator, device):
    axes, scalars = case["axes"], case["scalars"]
    batch = axes["len_indptr"] - 1
    shape = (axes["num_pages"], axes["page_size"], axes["num_kv_heads"], axes["head_dim"])
    values = torch.randn(shape, generator=generator, device=device, dtype=torch.float32).to(torch.bfloat16)
    table = RECORDED.get(case["id"]) or ADDED.get(case["id"], {})
    if "sequences" in table:  # an added case whose sequences' order is drawn per seed
        order = torch.randperm(batch, generator=generator, device=device).cpu()
        rows = torch.tensor(table["sequences"])[order]
        zero = torch.zeros(1, dtype=rows.dtype)
        table = {"qo_indptr": torch.cat([zero, rows[:, 0].cumsum(0)]).tolist(),
                 "kv_indptr": torch.cat([zero, rows[:, 1].cumsum(0)]).tolist(),
                 "kv_last_page_len": rows[:, 2].tolist() + [0]}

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
    if "kv_indices" in table:
        tables["kv_indices"] = torch.cat([torch.arange(first, first + count, device=device)
                                          for first, count in table["kv_indices"]])
    elif entries <= pages:
        perm = torch.randperm(pages, generator=generator, device=device)
        tables["kv_indices"] = perm[:entries]
    else:
        tables["kv_indices"] = torch.randint(pages, (entries,), generator=generator, device=device)
    fill = scalars["max_kv_len"] - (per_sequence - 1) * PAGE_SIZE
    tables["kv_last_page_len"] = recorded_or(
        "kv_last_page_len", lambda: torch.tensor([fill] * batch + [0] * 1, device=device))
    if case["id"] in EDGE:
        tables["kv_indices"] = _edge_pages(case, inputs, tables, perm)
    elif case["id"] in FIT:
        tables["kv_indices"] = _fit_pages(case, inputs, tables, perm)
    flat = values.view(-1)  # zeros found in slices, so no mask of the whole cache is held
    zero = torch.cat([torch.nonzero(part == 0).view(-1) + start
                      for start, part in zip(range(0, flat.numel(), 1 << 26), flat.split(1 << 26))])
    while zero.numel():
        flat[zero] = torch.randn(zero.numel(), generator=generator, device=device).to(torch.bfloat16)
        zero = zero[flat[zero] == 0]
    _check_logits(case, inputs, tables)
    return {"v_cache": values, **{name: tensor.to(torch.int32) for name, tensor in tables.items()}}
