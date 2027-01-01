"""Tables of the published FlashInfer Trace workloads of `gqa_paged_prefill_causal_h16_kv2_d128_ps64`.

RECORDED maps a published case ID to its workload's qo_indptr, kv_indptr, kv_last_page_len and kv_indices as runs [first page, count], all exactly as
recorded (flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c, blob/workloads/gqa_paged/gqa_paged_prefill_causal_h16_kv2_d128_ps64/, Apache-2.0), except a kv_indices of more than 4096 runs, whose page ids are drawn. ADDED
maps an added case to its qo_indptr, kv_indptr and kv_last_page_len, or to its sequences as [queries, pages,
last-page length] in an order drawn per seed (a permutation drawn first); its page ids are drawn: distinct random
pages in random order, or random pages with repeats where it lists more entries than the cache has pages. A case in
neither table has len_indptr - 1 equal sequences: max_qo_len queries and max_kv_len keys each over distinct random
pages (random pages with repeats where num_kv_indices exceeds num_pages), the last page filled to make max_kv_len;
its axes and scalars must then agree (total_q = (len_indptr - 1) x max_qo_len, num_kv_indices = (len_indptr - 1) x
ceil(max_kv_len / 64), max_kv_len >= max_qo_len), or the generator raises. EDGE maps a case to the sequences
whose first row, which sees one key, gets a key whose scaled logit is at most -2.2e38 (first tuple) or at least
2.2e38 (second) in some head: its page ids are taken in order from the random permutation, each the first page left
whose keys in the slots its sequence uses give scaled logits within +-2.34e38 with every query row of the case and
that meets its row's target. SPAN maps a case to a sequence s and query heads d and h: the page ids are taken in
order from the permutation, the first page of s the first left whose slot-0 key gives the last query row of s a
scaled logit of at least 128 and whose slot-1 key gives it one of at most -128 in head h; then every key of s in
the KV head of head d gets the component -sign(sm_scale) x (A / |u|^2) x u, where u is that row's query in head d and
A = max sign(sm_scale) u . k + 192 / |sm_scale| over those keys (each key rounded once to bf16), so that every key of
s gives the row a scaled logit of at most -128 in head d (a base-2 lse below -149 over any subset of them). Float64
logits; no random numbers are drawn for either. Every table keeps the definition's constraints (qo_indptr and
kv_indptr end at total_q and num_kv_indices), starts both at 0 and gives every sequence with queries at least as
many keys as queries, so every row sees at least one key. Every draw keeps every scaled logit sm_scale * q . k of a
query row against a key of its sequence (float64 from the bf16 inputs) within +-2.35e38, where lse is finite in
float32, or the generator raises.

k_cache and v_cache are standard normal rounded to bf16, drawn first (k_cache, then v_cache), with the same calls
as a built-in normal input; SPAN then changes the keys above, and the values the sampler returns as exactly 0 in
v_cache are redrawn after everything else, so every other element is the built-in draw's. (Where one key holds all
but less than 1e-37 of a row's softmax mass, as in many rows of the cases with sm_scale 8 and -8, a zero value of that
key leaves the output element below 1e-36, near float32's subnormal range, where correct float32 kernels, with or
without subnormal support, differ by up to the whole element.)
"""
import math

import torch

PAGE_SIZE = 64
RECORDED = {
    'n2_q7_k7_p71': {"qo_indptr":[0,7],"kv_indptr":[0,7],"kv_indices":[[64,7]],"kv_last_page_len":[1,0]},
    'n32_q9796_k9796_p14400': {"qo_indptr":[0,316,632,948,1264,1580,1896,2212,2528,2844,3160,3476,3792,4108,4424,4740,5056,5372,5688,6004,6320,6636,6952,7268,7584,7900,8216,8532,8848,9164,9480,9796],"kv_indptr":[0,316,632,948,1264,1580,1896,2212,2528,2844,3160,3476,3792,4108,4424,4740,5056,5372,5688,6004,6320,6636,6952,7268,7584,7900,8216,8532,8848,9164,9480,9796],"kv_indices":[[10112,64],[9920,128],[11584,124],[11456,128],[11328,128],[11200,60],[11264,64],[11072,128],[10944,124],[10816,128],[12480,128],[12352,60],[12416,64],[12224,128],[12096,124],[11968,128],[11840,128],[11712,60],[11776,64],[13376,128],[13248,124],[13120,128],[12992,128],[12864,60],[12928,64],[12736,128],[12608,124],[14272,128],[14144,128],[14016,60],[14080,64],[13888,128],[13760,124],[13632,128],[13504,128],[10432,60],[10496,316],[2368,64],[2560,192],[9280,60],[9344,316],[9664,256],[192,60],[256,316],[704,128],[1216,188],[1472,192],[1152,64],[2432,60],[2496,64],[2752,252],[3008,316],[3328,64],[3456,64],[832,64],[960,124],[1088,64],[1792,252],[2048,192],[3392,64],[3520,60],[3584,64],[64,128],[576,124],[896,64],[1408,64],[1664,128],[4288,60],[4352,316],[4032,256],[7232,60],[7296,316],[7616,256],[6976,60],[7040,192],[8640,124]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n4_q948_k948_p2368': {"qo_indptr":[0,316,632,948],"kv_indptr":[0,316,632,948],"kv_indices":[[1408,64],[576,128],[1728,124],[1856,316],[2176,192],[64,124]],"kv_last_page_len":[1,1,1,0]},
    'n2_q73_k73_p13577': {"qo_indptr":[0,73],"kv_indptr":[0,73],"kv_indices":[[13504,73]],"kv_last_page_len":[1,0]},
    'n2_q179_k179_p243': {"qo_indptr":[0,179],"kv_indptr":[0,179],"kv_indices":[[64,179]],"kv_last_page_len":[1,0]},
    'n2_q1_k1_p65': {"qo_indptr":[0,1],"kv_indptr":[0,1],"kv_indices":[[64,1]],"kv_last_page_len":[1,0]},
    'n16_q1590_k1590_p9258': {"qo_indptr":[0,106,212,318,424,530,636,742,848,954,1060,1166,1272,1378,1484,1590],"kv_indptr":[0,106,212,318,424,530,636,742,848,954,1060,1166,1272,1378,1484,1590],"kv_indices":[[8256,106],[8384,106],[8512,106],[8640,106],[8768,106],[8896,106],[9024,106],[9152,106],[6976,106],[7104,106],[7232,106],[7360,106],[7488,106],[7616,106],[7744,106]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n2_q316_k316_p7872': {"qo_indptr":[0,316],"kv_indptr":[0,316],"kv_indices":[[7744,128],[7616,128],[7488,60]],"kv_last_page_len":[1,0]},
    'n2_q592_k592_p656': {"qo_indptr":[0,592],"kv_indptr":[0,592],"kv_indices":[[64,592]],"kv_last_page_len":[1,0]},
    'n4_q2601_k2601_p3619': {"qo_indptr":[0,867,1734,2601],"kv_indptr":[0,867,1734,2601],"kv_indices":[[1792,64],[1344,64],[1472,256],[192,384],[704,99],[832,512],[2368,355],[2752,867]],"kv_last_page_len":[1,1,1,0]},
    'n16_q4740_k4740_p9280': {"qo_indptr":[0,316,632,948,1264,1580,1896,2212,2528,2844,3160,3476,3792,4108,4424,4740],"kv_indptr":[0,316,632,948,1264,1580,1896,2212,2528,2844,3160,3476,3792,4108,4424,4740],"kv_indices":[[7552,64],[7360,128],[7232,124],[7104,128],[6976,128],[9152,60],[9216,64],[9024,128],[8896,124],[8768,128],[8640,128],[8512,60],[8576,64],[8384,128],[8256,124],[8128,128],[7872,188],[8064,64],[5824,252],[6080,316],[6400,316],[6720,256],[4672,60],[4736,316],[5056,316],[5376,316],[5696,128],[2240,128],[3648,60],[3712,316]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n4_q318_k318_p1706': {"qo_indptr":[0,106,212,318],"kv_indptr":[0,106,212,318],"kv_indices":[[1344,106],[1472,106],[1600,106]],"kv_last_page_len":[1,1,1,0]},
    'n8_q511_k511_p3593': {"qo_indptr":[0,73,146,219,292,365,438,511],"kv_indptr":[0,73,146,219,292,365,438,511],"kv_indices":[[2880,73],[3008,73],[3136,73],[3264,73],[3392,73],[3520,73],[832,73]],"kv_last_page_len":[1,1,1,1,1,1,1,0]},
    'n2_q106_k106_p682': {"qo_indptr":[0,106],"kv_indptr":[0,106],"kv_indices":[[576,106]],"kv_last_page_len":[1,0]},
    'n2_q73_k73_p2825': {"qo_indptr":[0,73],"kv_indptr":[0,73],"kv_indices":[[2752,73]],"kv_last_page_len":[1,0]},
    'n2_q867_k867_p5824': {"qo_indptr":[0,867],"kv_indptr":[0,867],"kv_indices":[[3712,320],[2240,128],[3648,64],[5696,128],[5376,227]],"kv_last_page_len":[1,0]},
    'n8_q8001_k8001_p9271': {"qo_indptr":[0,1143,2286,3429,4572,5715,6858,8001],"kv_indptr":[0,1143,2286,3429,4572,5715,6858,8001],"kv_indices":[[2432,128],[960,256],[2816,64],[2752,64],[2880,512],[3456,64],[832,55],[896,64],[3392,64],[3520,128],[1664,64],[1792,64],[64,128],[576,128],[1408,64],[1728,64],[1856,375],[2240,128],[3648,1015],[4672,1143],[5824,1143],[6976,1143],[8128,1143]],"kv_last_page_len":[1,1,1,1,1,1,1,0]},
    'n32_q2263_k2263_p14345': {"qo_indptr":[0,73,146,219,292,365,438,511,584,657,730,803,876,949,1022,1095,1168,1241,1314,1387,1460,1533,1606,1679,1752,1825,1898,1971,2044,2117,2190,2263],"kv_indptr":[0,73,146,219,292,365,438,511,584,657,730,803,876,949,1022,1095,1168,1241,1314,1387,1460,1533,1606,1679,1752,1825,1898,1971,2044,2117,2190,2263],"kv_indices":[[13632,73],[13760,73],[13888,73],[14016,73],[14144,73],[14272,73],[12608,73],[12736,73],[12864,73],[12992,73],[13120,73],[13248,73],[13376,73],[11712,73],[11840,73],[11968,73],[12096,73],[12224,73],[12352,73],[12480,73],[10816,73],[10944,73],[11072,73],[11200,73],[11328,73],[11456,73],[11584,73],[9920,73],[10048,73],[10176,73],[10304,73]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n2_q1143_k1143_p1344': {"qo_indptr":[0,1143],"kv_indptr":[0,1143],"kv_indices":[[704,640],[64,503]],"kv_last_page_len":[1,0]},
    'n2_q106_k106_p170': {"qo_indptr":[0,106],"kv_indptr":[0,106],"kv_indices":[[64,106]],"kv_last_page_len":[1,0]},
}
# Added cases' tables (see the docstring); their page ids are drawn.
ADDED = {
    'n9_q407_k28_p100': {"qo_indptr":[0,37,38,238,302,307,407,407,407],"kv_indptr":[0,1,4,20,21,24,26,28,28],"kv_last_page_len":[37,1,40,64,5,64,10,64,0]},
    'n6_q868_k166_p400': {"qo_indptr":[0,300,364,365,368,868],"kv_indptr":[0,5,105,145,146,166],"kv_last_page_len":[44,17,64,3,1,0]},
    'n16_q4129_k8193_p9093': {"qo_indptr":[0,16,48,112,240,496,1008,2032,4080,4087,4094,4101,4108,4115,4122,4129],"kv_indptr":[0,1,2,3,5,9,17,33,65,129,257,513,1025,2049,4097,8193],"kv_last_page_len":[16,32,64,64,64,64,64,64,64,64,64,64,64,64,64,0]},
    'n9_q11_k7_p16': {"qo_indptr":[0,1,3,6,7,8,10,10,11],"kv_indptr":[0,1,2,3,4,5,6,6,7],"kv_last_page_len":[1,2,3,2,1,5,64,1,0]},
    'n2_q3_k9796_p14400': {"qo_indptr":[0,3],"kv_indptr":[0,9796],"kv_last_page_len":[64,0]},
    'n4_q44_k4_p10': {"qo_indptr":[0,10,11,44],"kv_indptr":[0,1,3,4],"kv_last_page_len":[10,50,40,0]},
    'n3_q7_k8192_p8292': {"qo_indptr":[0,0,7],"kv_indptr":[0,0,8192],"kv_last_page_len":[64,64,0]},
    'n6_q436_k63_p200': {"qo_indptr":[0,129,145,395,396,436],"kv_indptr":[0,3,53,61,62,63],"kv_last_page_len":[1,33,58,7,40,0]},
    'n2_q9796_k154_p204': {"qo_indptr":[0,9796],"kv_indptr":[0,154],"kv_last_page_len":[64,0]},
    'n4_q251_k210_p64': {"qo_indptr":[0,50,51,251],"kv_indptr":[0,120,180,210],"kv_last_page_len":[9,64,1,0]},
    'n7_q159_k14_p40': {"sequences":[[20,1,20],[3,5,9],[90,4,50],[1,1,64],[45,2,1],[0,1,30]]},
    'n32_q2055_k142_p206': {"qo_indptr":[0,1,3,3,6,7,11,11,13,14,17,18,20,24,25,28,2028,2030,2031,2033,2033,2036,2037,2041,2041,2043,2044,2047,2048,2050,2054,2055],"kv_indptr":[0,1,2,2,4,5,6,7,9,12,13,15,16,18,19,22,122,123,124,125,125,127,128,129,130,132,135,136,138,139,141,142],"kv_last_page_len":[1,7,64,1,64,4,5,30,17,3,64,2,9,33,40,33,64,1,7,64,1,64,4,5,30,17,3,64,2,9,33,0]},
    'n5_q12_k4_p14400': {"qo_indptr":[0,3,5,9,12],"kv_indptr":[0,1,2,3,4],"kv_last_page_len":[3,2,4,3,0]},
    'n10_q7_k1129_p12000': {"qo_indptr":[0,1,2,2,3,4,5,6,6,7],"kv_indptr":[0,625,754,755,1012,1077,1081,1082,1082,1129],"kv_last_page_len":[63,1,64,1,1,8,1,64,56,0]},
    'n7_q5_k900_p5000': {"qo_indptr":[0,1,2,2,3,4,5],"kv_indptr":[0,513,641,642,643,836,900],"kv_last_page_len":[1,64,5,1,57,64,0]},
    'n9_q7_k8_p14400': {"qo_indptr":[0,1,2,3,3,4,5,6,7],"kv_indptr":[0,1,2,3,4,5,6,7,8],"kv_last_page_len":[1,1,3,2,1,2,1,4,0]},
    'n8_q36_k764_p12000': {"qo_indptr":[0,16,19,19,28,30,35,36],"kv_indptr":[0,625,627,628,629,758,763,764],"kv_last_page_len":[63,6,64,9,1,44,1,0]},
    'n7_q37_k592_p3000': {"qo_indptr":[0,16,23,23,25,36,37],"kv_indptr":[0,516,517,518,583,591,592],"kv_last_page_len":[40,7,10,1,52,1,0]},
    'n6_q334_k769_p14400': {"qo_indptr":[0,130,330,330,333,334],"kv_indptr":[0,625,629,639,640,769],"kv_last_page_len":[63,8,64,3,1,0]},
    'n8_q40_k7_p14400': {"qo_indptr":[0,1,2,35,35,36,39,40],"kv_indptr":[0,1,2,3,4,5,6,7],"kv_last_page_len":[1,1,33,3,1,3,1,0]},
    'n4_q2_k9796_p14400': {"qo_indptr":[0,1,2,2],"kv_indptr":[0,9780,9795,9796],"kv_last_page_len":[25,40,64,0]},
    'n4_q20_k9796_p14400': {"qo_indptr":[0,16,20,20],"kv_indptr":[0,9788,9795,9796],"kv_last_page_len":[50,33,64,0]},
    'n4_q9796_k9796_p14400': {"qo_indptr":[0,96,9796,9796],"kv_indptr":[0,9640,9792,9796],"kv_last_page_len":[64,36,64,0]},
}
EDGE = {
    'n5_q12_k4_p14400': ((0, 2), (1, 3)),
    'n9_q7_k8_p14400': ((0, 4), (1, 6)),
    'n8_q40_k7_p14400': ((0, 4), (1, 6)),
}
EDGE_LIMIT, EDGE_DEPTH = 2.34e38, 2.2e38
SPAN = {  # (sequence, query head d, query head h), see the docstring
    'n10_q7_k1129_p12000': (0, 0, 8),
    'n8_q36_k764_p12000': (0, 0, 8),
    'n6_q334_k769_p14400': (0, 0, 8),
    'n4_q2_k9796_p14400': (0, 0, 8),
    'n4_q20_k9796_p14400': (0, 0, 8),
    'n4_q9796_k9796_p14400': (0, 0, 8),
}
SPAN_LOGIT, SPAN_MARGIN = 128.0, 64.0
LOGIT_LIMIT = 2.35e38  # largest |sm_scale * q . k| of a query row against a key of its sequence


def _used_slots(tables):
    """Per sequence, its page entries and the slots each uses (every page full except the last)."""
    kv, last = tables["kv_indptr"].tolist(), tables["kv_last_page_len"].tolist()
    return [[(kv[b] + e, PAGE_SIZE if e < kv[b + 1] - kv[b] - 1 else last[b]) for e in range(kv[b + 1] - kv[b])]
            for b in range(len(kv) - 1)]


def _chosen_pages(case, q, keys, tables, perm):
    """Page ids of an EDGE or SPAN case, entries in order: each takes the first page of perm not yet taken that meets
    its entry's conditions. EDGE: the keys in the slots its sequence uses give scaled logits within +-EDGE_LIMIT with
    every query row of the case, and the first entry of the sequences EDGE lists must also give their row 0, which
    sees only slot 0's key, a logit of at most -EDGE_DEPTH (first tuple) or at least EDGE_DEPTH (second) in some
    head. SPAN (s, d, h): the first entry of sequence s gives its last query row a logit of at least SPAN_LOGIT with
    slot 0's key and of at most -SPAN_LOGIT with slot 1's in query head h. Float64 logits; no random numbers are
    drawn."""
    deep, high = EDGE.get(case["id"], ((), ()))
    span = SPAN.get(case["id"])
    scale = case["scalars"]["sm_scale"]
    qo, kv = tables["qo_indptr"].tolist(), tables["kv_indptr"].tolist()
    entries = _used_slots(tables)
    width = max(used for sequence in entries for _, used in sequence)
    rows, kv_heads = q.shape[0], keys.shape[2]
    fits = torch.ones(len(perm), width, dtype=torch.bool, device=perm.device)
    target = {}
    if deep + high:
        wide, q64 = keys[:, :width].double(), q.double().view(rows, kv_heads, -1, q.shape[-1])
        step = max(1, (1 << 26) // (width * rows * q.shape[1]))  # pages per pass, float64 logits held at once
        for b in deep + high:
            target[b] = torch.zeros(len(perm), dtype=torch.bool, device=perm.device)
        for start in range(0, len(perm), step):
            part = perm[start:start + step]
            logits = torch.einsum("tgjd,psgd->pstgj", q64, wide[part])
            logits = logits.reshape(len(part), width, rows, -1) * scale
            fits[start:start + len(part)] = (logits.abs() <= EDGE_LIMIT).flatten(2).all(2).int().cumprod(1).bool()
            for b in deep + high:
                row = logits[:, 0, qo[b]]
                target[b][start:start + len(part)] = ((row <= -EDGE_DEPTH) if b in deep else (row >= EDGE_DEPTH)).any(1)
    if span is not None:
        s, _, h = span
        pair = keys[perm, :2, h // (q.shape[1] // kv_heads)].double() @ q[qo[s + 1] - 1, h].double() * scale
        target[s] = (pair[:, 0] >= SPAN_LOGIT) & (pair[:, 1] <= -SPAN_LOGIT)
    taken, chosen = torch.zeros(len(perm), dtype=torch.bool, device=perm.device), []
    for b, sequence in enumerate(entries):
        for e, (_, used) in enumerate(sequence):
            ok = ~taken & fits[:, used - 1]
            if e == 0 and b in target:
                if b in deep + high:
                    assert (sequence[-1][1] + PAGE_SIZE * (len(sequence) - 1)) == qo[b + 1] - qo[b]
                ok &= target[b]
            if not bool(ok.any()):
                raise ValueError(f"case {case['id']}: no page left for entry {e} of sequence {b}")
            slot = int(ok.int().argmax())
            taken[slot] = True
            chosen.append(slot)
    return perm[chosen]


def _span_keys(case, q, keys, tables):
    """SPAN (s, d, h): every key of sequence s in the KV head of query head d gets the component
    -sign(sm_scale) x (A / |u|^2) x u, where u is the last query row of s in head d and
    A = max over those keys of sign(sm_scale) u . k + (SPAN_LOGIT + SPAN_MARGIN) / |sm_scale| (float64, each key
    rounded once to bf16, in place), so that every key gives that row a scaled logit of at most -SPAN_LOGIT in head d.
    No random numbers are drawn."""
    s, d, _ = SPAN[case["id"]]
    scale = float(case["scalars"]["sm_scale"])
    sign = 1.0 if scale > 0 else -1.0
    kv, last = tables["kv_indptr"].tolist(), tables["kv_last_page_len"].tolist()
    n = torch.arange((kv[s + 1] - kv[s] - 1) * PAGE_SIZE + last[s], device=keys.device)
    page, slot = tables["kv_indices"].long()[kv[s] + n // PAGE_SIZE], n % PAGE_SIZE
    head = d // (q.shape[1] // keys.shape[2])
    u = q[int(tables["qo_indptr"][s + 1]) - 1, d].double()
    old = keys[page, slot, head].double()
    shift = float((sign * (old @ u)).max()) + (SPAN_LOGIT + SPAN_MARGIN) / abs(scale)
    new = (old - (sign * shift / float(u @ u)) * u).to(torch.bfloat16)
    if float((new.double() @ u).mul(scale).max()) > -SPAN_LOGIT:
        raise ValueError(f"case {case['id']}: a SPAN key gives a logit above {-SPAN_LOGIT}")
    keys[page, slot, head] = new


def _check_logits(case, q, keys, tables):
    """Raise unless sm_scale is finite and every scaled logit of a query row against a key of its sequence is at
    most LOGIT_LIMIT in magnitude (float64 from the bf16 inputs). Where |sm_scale| x the largest norm of a query
    row and head x the largest key norm stays below the limit, no logit can pass it."""
    scale = abs(float(case["scalars"]["sm_scale"]))
    if not math.isfinite(scale):
        raise ValueError(f"case {case['id']}: sm_scale must be finite")
    q_norm = float(q.float().norm(dim=-1).amax()) if q.numel() else 0.0
    k_norm = float(max((part.float().norm(dim=-1).amax() for part in keys.split(1024)), default=0.0))
    if scale * q_norm * k_norm * (1 + 1e-6) <= LOGIT_LIMIT:
        return
    qo, indices = tables["qo_indptr"].tolist(), tables["kv_indices"].long()
    kv_heads = keys.shape[2]
    for b, sequence in enumerate(_used_slots(tables)):
        if qo[b + 1] == qo[b] or not sequence:
            continue
        seq_keys = torch.cat([keys[indices[e], :used] for e, used in sequence]).double()  # [keys, kv_heads, dim]
        step = max(1, (1 << 24) // (seq_keys.shape[0] * q.shape[1]))
        for start in range(qo[b], qo[b + 1], step):
            rows = q[start:min(start + step, qo[b + 1])].double()
            rows = rows.view(rows.shape[0], kv_heads, -1, rows.shape[-1])
            largest = float(torch.einsum("tgjd,kgd->tgjk", rows, seq_keys).abs().amax()) * scale
            if largest > LOGIT_LIMIT:
                raise ValueError(f"case {case['id']}: a scaled logit of {largest:.4g} in magnitude is past 2.35e38")


def make_inputs(case, inputs, generator, device):
    axes, scalars = case["axes"], case["scalars"]
    batch = axes["len_indptr"] - 1
    shape = (axes["num_pages"], axes["page_size"], axes["num_kv_heads"], axes["head_dim"])
    key_cache = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)
    key_cache = key_cache.mul_(1.0).add_(0.0).to(torch.bfloat16)  # the built-in normal's calls (mean 0, std 1)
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
    if case["id"] in EDGE or case["id"] in SPAN:
        tables["kv_indices"] = _chosen_pages(case, inputs["q"], key_cache, tables, perm)
    if case["id"] in SPAN:
        _span_keys(case, inputs["q"], key_cache, tables)
    flat = values.view(-1)  # zeros found in slices, so no mask of the whole cache is held
    zero = torch.cat([torch.nonzero(part == 0).view(-1) + start
                      for start, part in zip(range(0, flat.numel(), 1 << 26), flat.split(1 << 26))])
    while zero.numel():
        flat[zero] = torch.randn(zero.numel(), generator=generator, device=device).to(torch.bfloat16)
        zero = zero[flat[zero] == 0]
    _check_logits(case, inputs["q"], key_cache, tables)
    return {"k_cache": key_cache, "v_cache": values, **{name: tensor.to(torch.int32) for name, tensor in tables.items()}}
