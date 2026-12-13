"""Tables of the published FlashInfer Trace workloads of `gqa_paged_prefill_causal_h16_kv1_d128_ps64`.

RECORDED maps a published case ID to its workload's qo_indptr, kv_indptr, kv_last_page_len and kv_indices as runs [first page, count], all exactly as
recorded (flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c, blob/workloads/gqa_paged/gqa_paged_prefill_causal_h16_kv1_d128_ps64/, Apache-2.0), except a kv_indices of more than 4096 runs, whose page ids are drawn. ADDED
maps a case added on 2026-12-10 to its qo_indptr, kv_indptr and kv_last_page_len, or to its sequences as [queries,
pages, last-page length] in an order drawn per seed (a permutation drawn first); its page ids are drawn: distinct
random pages in random order, or random pages with repeats where it lists more entries than the cache has pages. A case
in neither table has equal sequences: max_qo_len queries and max_kv_len keys each over distinct random pages, the last
page filled to make max_kv_len.
"""
import torch

PAGE_SIZE = 64
RECORDED = {
    'n2_q6_k6_p7': {"qo_indptr":[0,6],"kv_indptr":[0,6],"kv_indices":[[1,6]],"kv_last_page_len":[1,0]},
    'n16_q969_k969_p4166': {"qo_indptr":[0,17,79,172,442,458,475,480,530,540,548,595,598,610,629,969],"kv_indptr":[0,17,79,172,442,458,475,480,530,540,548,595,598,610,629,969],"kv_indices":[[3197,969]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n2_q93_k93_p1233': {"qo_indptr":[0,93],"kv_indptr":[0,93],"kv_indices":[[1140,93]],"kv_last_page_len":[1,0]},
    'n2_q17_k17_p358': {"qo_indptr":[0,17],"kv_indptr":[0,17],"kv_indices":[[341,17]],"kv_last_page_len":[1,0]},
    'n2_q1_k1_p16': {"qo_indptr":[0,1],"kv_indptr":[0,1],"kv_indices":[[15,1]],"kv_last_page_len":[1,0]},
    'n2_q34_k34_p51': {"qo_indptr":[0,34],"kv_indptr":[0,34],"kv_indices":[[17,34]],"kv_last_page_len":[1,0]},
    'n2_q5_k5_p2873': {"qo_indptr":[0,5],"kv_indptr":[0,5],"kv_indices":[[2868,5]],"kv_last_page_len":[1,0]},
    'n2_q270_k270_p2029': {"qo_indptr":[0,270],"kv_indptr":[0,270],"kv_indices":[[1759,270]],"kv_last_page_len":[1,0]},
    'n2_q34_k34_p3197': {"qo_indptr":[0,34],"kv_indptr":[0,34],"kv_indices":[[3163,34]],"kv_last_page_len":[1,0]},
    'n2_q70_k70_p6284': {"qo_indptr":[0,70],"kv_indptr":[0,70],"kv_indices":[[6214,70]],"kv_last_page_len":[1,0]},
    'n2_q16_k16_p2173': {"qo_indptr":[0,16],"kv_indptr":[0,16],"kv_indices":[[2157,16]],"kv_last_page_len":[1,0]},
    'n2_q34_k34_p213': {"qo_indptr":[0,34],"kv_indptr":[0,34],"kv_indices":[[179,34]],"kv_last_page_len":[1,0]},
    'n2_q62_k62_p601': {"qo_indptr":[0,62],"kv_indptr":[0,62],"kv_indices":[[539,62]],"kv_last_page_len":[1,0]},
    'n2_q62_k62_p791': {"qo_indptr":[0,62],"kv_indptr":[0,62],"kv_indices":[[729,62]],"kv_last_page_len":[1,0]},
    'n2_q17_k17_p457': {"qo_indptr":[0,17],"kv_indptr":[0,17],"kv_indices":[[440,17]],"kv_last_page_len":[1,0]},
    'n2_q270_k270_p1631': {"qo_indptr":[0,270],"kv_indptr":[0,270],"kv_indices":[[1361,270]],"kv_last_page_len":[1,0]},
    'n2_q17_k17_p2607': {"qo_indptr":[0,17],"kv_indptr":[0,17],"kv_indices":[[2590,17]],"kv_last_page_len":[1,0]},
    'n2_q93_k93_p1012': {"qo_indptr":[0,93],"kv_indptr":[0,93],"kv_indices":[[919,93]],"kv_last_page_len":[1,0]},
    'n2_q16_k16_p2317': {"qo_indptr":[0,16],"kv_indptr":[0,16],"kv_indices":[[2301,16]],"kv_last_page_len":[1,0]},
    'n2_q17_k17_p2462': {"qo_indptr":[0,17],"kv_indptr":[0,17],"kv_indices":[[2445,17]],"kv_last_page_len":[1,0]},
}
# Added cases' tables (see the docstring); their page ids are drawn.
ADDED = {
    'n9_q407_k28_p100': {"qo_indptr":[0,37,38,238,302,307,407,407,407],"kv_indptr":[0,1,4,20,21,24,26,28,28],"kv_last_page_len":[37,1,40,64,5,64,10,64,0]},
    'n6_q868_k166_p400': {"qo_indptr":[0,300,364,365,368,868],"kv_indptr":[0,5,105,145,146,166],"kv_last_page_len":[44,17,64,3,1,0]},
    'n12_q538_k513_p1413': {"qo_indptr":[0,16,48,112,240,496,503,510,517,524,531,538],"kv_indptr":[0,1,2,3,5,9,17,33,65,129,257,513],"kv_last_page_len":[16,32,64,64,64,64,64,64,64,64,64,0]},
    'n9_q11_k7_p16': {"qo_indptr":[0,1,3,6,7,8,10,10,11],"kv_indptr":[0,1,2,3,4,5,6,6,7],"kv_last_page_len":[1,2,3,2,1,5,64,1,0]},
    'n2_q969_k969_p6284': {"qo_indptr":[0,969],"kv_indptr":[0,969],"kv_last_page_len":[64,0]},
    'n4_q44_k4_p10': {"qo_indptr":[0,10,11,44],"kv_indptr":[0,1,3,4],"kv_last_page_len":[10,50,40,0]},
    'n3_q7_k512_p612': {"qo_indptr":[0,0,7],"kv_indptr":[0,0,512],"kv_last_page_len":[64,64,0]},
    'n6_q436_k63_p200': {"qo_indptr":[0,129,145,395,396,436],"kv_indptr":[0,3,53,61,62,63],"kv_last_page_len":[1,33,58,7,40,0]},
    'n4_q251_k210_p64': {"qo_indptr":[0,50,51,251],"kv_indptr":[0,120,180,210],"kv_last_page_len":[9,64,1,0]},
    'n7_q159_k14_p40': {"sequences":[[20,1,20],[3,5,9],[90,4,50],[1,1,64],[45,2,1],[0,1,30]]},
    'n6_q121_k16_p30': {"qo_indptr":[3,33,35,99,99,116],"kv_indptr":[2,3,6,8,9,13],"kv_last_page_len":[30,7,64,9,40,0]},
    'n16_q425_k59_p123': {"qo_indptr":[0,1,3,3,6,7,11,11,411,413,414,417,418,420,424,425],"kv_indptr":[0,1,2,2,4,5,6,7,47,49,52,53,55,56,58,59],"kv_last_page_len":[1,7,64,1,64,4,5,23,30,17,3,64,2,9,33,0]},
}


def make_inputs(case, inputs, generator, device):
    axes, scalars = case["axes"], case["scalars"]
    batch = axes["len_indptr"] - 1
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

    steps = torch.arange(batch + 1, device=device)
    tables = {"qo_indptr": recorded_or("qo_indptr", lambda: steps * scalars["max_qo_len"])}
    entries, pages = axes["num_kv_indices"], axes["num_pages"]
    per_sequence = entries // batch
    tables["kv_indptr"] = recorded_or("kv_indptr", lambda: steps * per_sequence)
    if "kv_indices" in table:
        tables["kv_indices"] = torch.cat([torch.arange(first, first + count, device=device)
                                          for first, count in table["kv_indices"]])
    elif entries <= pages:
        tables["kv_indices"] = torch.randperm(pages, generator=generator, device=device)[:entries]
    else:
        tables["kv_indices"] = torch.randint(pages, (entries,), generator=generator, device=device)
    fill = scalars["max_kv_len"] - (per_sequence - 1) * PAGE_SIZE
    tables["kv_last_page_len"] = recorded_or(
        "kv_last_page_len", lambda: torch.tensor([fill] * batch + [0] * 1, device=device))
    return {name: tensor.to(torch.int32) for name, tensor in tables.items()}
