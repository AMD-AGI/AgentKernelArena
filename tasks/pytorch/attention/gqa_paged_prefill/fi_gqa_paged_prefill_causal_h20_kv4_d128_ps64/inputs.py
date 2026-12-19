"""Tables of the published FlashInfer Trace workloads of `gqa_paged_prefill_causal_h20_kv4_d128_ps64`.

RECORDED maps a published case ID to its workload's qo_indptr, kv_indptr, kv_last_page_len and kv_indices as runs [first page, count], all exactly as
recorded (flashinfer-ai/flashinfer-trace@da915083d4c7c5e61aa3005e3d17ae488e0fc71c, blob/workloads/gqa_paged/gqa_paged_prefill_causal_h20_kv4_d128_ps64/, Apache-2.0), except a kv_indices of more than 4096 runs, whose page ids are drawn. ADDED
maps an added case to its qo_indptr, kv_indptr and kv_last_page_len, or to its sequences as [queries, pages,
last-page length] in an order drawn per seed (a permutation drawn first); its page ids are drawn: distinct random
pages in random order, or random pages with repeats where it lists more entries than the cache has pages. A case in
neither table has len_indptr - 1 equal sequences: max_qo_len queries and max_kv_len keys each over distinct random
pages (random pages with repeats where num_kv_indices exceeds num_pages), the last page filled to make max_kv_len;
its axes and scalars must then agree (total_q = (len_indptr - 1) x max_qo_len, num_kv_indices = (len_indptr - 1) x
ceil(max_kv_len / 64), max_kv_len >= max_qo_len), or the generator raises. EDGE maps an added case to the
sequences whose row 0 gets, from slot 0 of their first page, a scaled logit of at most -depth ("deep": such a
sequence has as many keys as queries, so its row 0 sees that key only) or at least depth ("high") in some head,
depth 2.2e38 unless the entry sets another: its page ids are taken in order from the random permutation, sequence
by sequence and page by page, each the first page left whose slots there give scaled logits within +-2.34e38 with
every query row of the sequence (unless the entry sets fit False) and that meets its row's target (float64 logits;
no random numbers are drawn); for its "tail" sequences, whose last page holds one key, that page is the first left
whose key gives the sequence's last query row a scaled logit of at least 2.5 in some head.
Every table keeps the definition's constraints (qo_indptr and kv_indptr end at total_q and num_kv_indices), starts
both at 0 and gives every sequence with queries at least as many keys as queries, so every row sees at least one
key. Every draw keeps every scaled logit sm_scale * q . k of a query row against a key of its sequence (float64 from
the bf16 inputs) within +-2.35e38, where lse is finite in float32, or the generator raises.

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
    'n2_q6_k6_p70': {"qo_indptr":[0,6],"kv_indptr":[0,6],"kv_indices":[[64,6]],"kv_last_page_len":[1,0]},
    'n64_q5576_k5576_p17920': {"qo_indptr":[0,81,162,244,326,408,491,574,656,739,822,906,990,1074,1158,1243,1328,1413,1498,1583,1669,1755,1841,1927,2014,2101,2188,2275,2363,2451,2539,2627,2716,2805,2894,2983,3072,3162,3252,3342,3432,3523,3613,3704,3796,3887,3979,4071,4164,4256,4349,4442,4535,4628,4722,4816,4910,5006,5101,5195,5290,5386,5481,5576],"kv_indptr":[0,81,162,244,326,408,491,574,656,739,822,906,990,1074,1158,1243,1328,1413,1498,1583,1669,1755,1841,1927,2014,2101,2188,2275,2363,2451,2539,2627,2716,2805,2894,2983,3072,3162,3252,3342,3432,3523,3613,3704,3796,3887,3979,4071,4164,4256,4349,4442,4535,4628,4722,4816,4910,5006,5101,5195,5290,5386,5481,5576],"kv_indices":[[17472,81],[17600,81],[17728,82],[17856,64],[16768,18],[16832,82],[16960,83],[17088,83],[17216,82],[6976,83],[7104,83],[7616,84],[7744,64],[8640,20],[8704,64],[16192,20],[16256,84],[16384,85],[16512,85],[16640,85],[15616,85],[15744,85],[15872,86],[16000,86],[16128,64],[15040,22],[15104,86],[15232,87],[15360,87],[15488,87],[14464,87],[14592,88],[14720,88],[14848,88],[14976,64],[3904,24],[3968,64],[5376,25],[5440,89],[5568,64],[5696,25],[5760,64],[14400,25],[2240,89],[3648,90],[3776,90],[5632,64],[6720,26],[6784,64],[4800,26],[4864,91],[4992,90],[5120,91],[5248,92],[4672,91],[6400,92],[6528,92],[6656,64],[6848,29],[6912,64],[5824,28],[5888,64],[6080,29],[6144,93],[6272,93],[8512,93],[7936,94],[8064,94],[8192,94],[8320,96],[8448,64],[5952,31],[6016,64],[7872,30],[8896,95],[9024,96],[9152,95],[8768,95]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n8_q342_k342_p3250': {"qo_indptr":[0,48,97,145,194,243,292,342],"kv_indptr":[0,48,97,145,194,243,292,342],"kv_indices":[[2816,48],[2880,49],[2944,48],[3008,49],[3072,49],[3136,49],[3200,50]],"kv_last_page_len":[1,1,1,1,1,1,1,0]},
    'n2_q48_k48_p13552': {"qo_indptr":[0,48],"kv_indptr":[0,48],"kv_indices":[[13504,48]],"kv_last_page_len":[1,0]},
    'n2_q1117_k1117_p1216': {"qo_indptr":[0,1117],"kv_indptr":[0,1117],"kv_indices":[[640,576],[64,541]],"kv_last_page_len":[1,0]},
    'n2_q154_k154_p218': {"qo_indptr":[0,154],"kv_indptr":[0,154],"kv_indices":[[64,154]],"kv_last_page_len":[1,0]},
    'n16_q1243_k1243_p9235': {"qo_indptr":[0,81,162,244,326,408,491,574,657,740,822,906,990,1074,1158,1243],"kv_indptr":[0,81,162,244,326,408,491,574,657,740,822,906,990,1074,1158,1243],"kv_indices":[[8256,81],[8384,81],[8512,82],[8640,82],[8768,82],[8896,83],[9024,83],[9152,83],[6976,83],[7104,82],[7232,84],[7360,84],[7488,84],[7616,84],[7744,85]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n2_q1_k1_p65': {"qo_indptr":[0,1],"kv_indptr":[0,1],"kv_indices":[[64,1]],"kv_last_page_len":[1,0]},
    'n4_q2527_k2527_p3595': {"qo_indptr":[0,842,1684,2527],"kv_indptr":[0,842,1684,2527],"kv_indices":[[1792,64],[1344,64],[1472,256],[192,458],[704,512],[2368,330],[2752,843]],"kv_last_page_len":[1,1,1,0]},
    'n16_q12658_k12658_p14350': {"qo_indptr":[0,842,1684,2527,3370,4213,5056,5900,6744,7588,8432,9277,10122,10967,11812,12658],"kv_indptr":[0,842,1684,2527,3370,4213,5056,5900,6744,7588,8432,9277,10122,10967,11812,12658],"kv_indices":[[5632,64],[5056,320],[4736,320],[4672,64],[6720,74],[6848,128],[6400,320],[6080,320],[5824,74],[5952,128],[8064,64],[7872,192],[8128,384],[8576,64],[8512,11],[8640,512],[9216,64],[6976,256],[9152,11],[7232,256],[7552,64],[7488,64],[7616,256],[4032,203],[4288,384],[64,128],[1216,128],[1408,64],[1664,139],[1856,384],[3008,256],[704,204],[960,128],[2432,128],[2752,256],[3264,332],[192,512],[1088,128],[1344,64],[1472,140],[2368,64],[2560,192],[9280,588],[9920,845],[10816,845],[11712,845],[12608,845],[13504,846]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n2_q567_k567_p8768': {"qo_indptr":[0,567],"kv_indptr":[0,567],"kv_indices":[[7040,192],[8640,128],[6976,64],[7616,183]],"kv_last_page_len":[1,0]},
    'n2_q81_k81_p1297': {"qo_indptr":[0,81],"kv_indptr":[0,81],"kv_indices":[[1216,81]],"kv_last_page_len":[1,0]},
    'n16_q4393_k4393_p9280': {"qo_indptr":[0,291,582,874,1166,1458,1750,2043,2336,2629,2922,3216,3510,3804,4098,4393],"kv_indptr":[0,291,582,874,1166,1458,1750,2043,2336,2629,2922,3216,3510,3804,4098,4393],"kv_indices":[[7552,64],[7360,128],[7232,99],[7104,128],[6976,128],[9152,35],[9216,64],[9024,128],[8896,100],[8768,128],[8640,128],[8512,36],[8576,64],[8384,128],[8256,100],[8128,128],[7872,164],[8064,64],[5824,229],[6080,293],[6400,293],[6720,256],[4672,37],[4736,294],[5056,294],[5376,294],[5696,128],[2240,128],[3648,38],[3712,295]],"kv_last_page_len":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0]},
    'n4_q1722_k1722_p17918': {"qo_indptr":[0,574,1148,1722],"kv_indptr":[0,574,1148,1722],"kv_indices":[[6976,256],[7616,192],[8640,126],[16768,574],[17344,574]],"kv_last_page_len":[1,1,1,0]},
    'n2_q291_k291_p1728': {"qo_indptr":[0,291],"kv_indptr":[0,291],"kv_indices":[[1600,128],[1472,128],[1344,35]],"kv_last_page_len":[1,0]},
    'n2_q567_k567_p631': {"qo_indptr":[0,567],"kv_indptr":[0,567],"kv_indices":[[64,567]],"kv_last_page_len":[1,0]},
    'n8_q7825_k7825_p9247': {"qo_indptr":[0,1117,2234,3352,4470,5588,6706,7825],"kv_indptr":[0,1117,2234,3352,4470,5588,6706,7825],"kv_indices":[[2432,128],[768,320],[704,64],[3392,256],[2752,192],[3264,128],[2944,29],[3008,256],[1664,64],[1792,64],[64,128],[1216,128],[1408,64],[1728,64],[1856,349],[2240,128],[3648,990],[4672,1118],[5824,1118],[6976,1118],[8128,1119]],"kv_last_page_len":[1,1,1,1,1,1,1,0]},
    'n2_q48_k48_p2800': {"qo_indptr":[0,48],"kv_indptr":[0,48],"kv_indices":[[2752,48]],"kv_last_page_len":[1,0]},
    'n2_q291_k291_p13475': {"qo_indptr":[0,291],"kv_indptr":[0,291],"kv_indices":[[11904,64],[11840,64],[11776,64],[11712,64],[13440,35]],"kv_last_page_len":[1,0]},
    'n4_q874_k874_p2368': {"qo_indptr":[0,292,583,874],"kv_indptr":[0,292,583,874],"kv_indices":[[1408,64],[1216,128],[1728,100],[1856,291],[2176,192],[64,99]],"kv_last_page_len":[1,1,1,0]},
}
# Added cases' tables (see the docstring); their page ids are drawn.
ADDED = {
    'n9_q407_k28_p100': {"qo_indptr":[0,37,38,238,302,307,407,407,407],"kv_indptr":[0,1,4,20,21,24,26,28,28],"kv_last_page_len":[37,1,40,64,5,64,10,64,0]},
    'n6_q868_k166_p400': {"qo_indptr":[0,300,364,365,368,868],"kv_indptr":[0,5,105,145,146,166],"kv_last_page_len":[44,17,64,3,1,0]},
    'n15_q4122_k4097_p4997': {"qo_indptr":[0,16,48,112,240,496,1008,2032,4080,4087,4094,4101,4108,4115,4122],"kv_indptr":[0,1,2,3,5,9,17,33,65,129,257,513,1025,2049,4097],"kv_last_page_len":[16,32,64,64,64,64,64,64,64,64,64,64,64,64,0]},
    'n9_q11_k7_p16': {"qo_indptr":[0,1,3,6,7,8,10,10,11],"kv_indptr":[0,1,2,3,4,5,6,6,7],"kv_last_page_len":[1,2,3,2,1,5,64,1,0]},
    'n2_q3_k12658_p17920': {"qo_indptr":[0,3],"kv_indptr":[0,12658],"kv_last_page_len":[64,0]},
    'n4_q44_k4_p10': {"qo_indptr":[0,10,11,44],"kv_indptr":[0,1,3,4],"kv_last_page_len":[10,50,40,0]},
    'n4_q14_k12288_p12388': {"qo_indptr":[0,0,7,14],"kv_indptr":[0,0,4096,12288],"kv_last_page_len":[64,64,64,0]},
    'n6_q436_k63_p200': {"qo_indptr":[0,129,145,395,396,436],"kv_indptr":[0,3,53,61,62,63],"kv_last_page_len":[1,33,58,7,40,0]},
    'n2_q12658_k199_p249': {"qo_indptr":[0,12658],"kv_indptr":[0,199],"kv_last_page_len":[16,0]},
    'n4_q251_k210_p64': {"qo_indptr":[0,50,51,251],"kv_indptr":[0,120,180,210],"kv_last_page_len":[9,64,1,0]},
    'n7_q159_k14_p40': {"sequences":[[20,1,20],[3,5,9],[90,4,50],[1,1,64],[45,2,1],[0,1,30]]},
    'n64_q3115_k238_p302': {"qo_indptr":[0,1,3,3,6,7,11,11,13,14,17,18,20,24,25,28,30,31,33,33,36,37,41,41,43,44,47,48,50,54,55,58,3058,3060,3061,3063,3063,3066,3067,3071,3071,3073,3074,3077,3078,3080,3084,3085,3088,3090,3091,3093,3093,3096,3097,3101,3101,3103,3104,3107,3108,3110,3114,3115],"kv_indptr":[0,1,2,2,4,5,6,7,9,12,13,15,16,18,19,22,23,24,25,25,27,28,29,30,32,35,36,38,39,41,42,45,195,196,197,198,198,200,201,202,203,205,208,209,211,212,214,215,218,219,220,221,221,223,224,225,226,228,231,232,234,235,237,238],"kv_last_page_len":[1,7,64,1,64,4,5,30,17,3,64,2,9,33,40,64,1,7,64,1,64,4,5,30,17,3,64,2,9,33,40,50,64,1,7,64,1,64,4,5,30,17,3,64,2,9,33,40,64,1,7,64,1,64,4,5,30,17,3,64,2,9,33,0]},
    'n5_q12_k4_p16000': {"qo_indptr":[0,3,5,9,12],"kv_indptr":[0,1,2,3,4],"kv_last_page_len":[3,2,4,3,0]},
    'n10_q8_k2033_p2200': {"qo_indptr":[0,1,1,2,3,4,5,6,7,8],"kv_indptr":[0,1281,1284,1413,1670,1735,1928,1932,1933,2033],"kv_last_page_len":[1,20,1,1,1,1,8,1,37,0]},
    'n9_q7_k1778_p2000': {"qo_indptr":[0,1,2,3,3,4,5,6,7],"kv_indptr":[0,1026,1028,1156,1157,1413,1713,1714,1778],"kv_last_page_len":[13,64,64,5,2,50,3,1,0]},
    'n2_q1_k626_p700': {"qo_indptr":[0,1],"kv_indptr":[0,626],"kv_last_page_len":[33,0]},
    'n2_q13_k513_p700': {"qo_indptr":[0,13],"kv_indptr":[0,513],"kv_last_page_len":[6,0]},
    'n8_q46_k12_p50': {"qo_indptr":[0,16,21,30,30,32,45,46],"kv_indptr":[0,1,3,7,8,9,11,12],"kv_last_page_len":[16,6,8,30,2,13,40,0]},
    'n7_q5_k391_p17920': {"qo_indptr":[0,1,2,3,3,4,5],"kv_indptr":[0,385,386,387,389,390,391],"kv_last_page_len":[1,1,3,9,1,2,0]},
    'n2_q4_k1_p16000': {"qo_indptr":[0,4],"kv_indptr":[0,1],"kv_last_page_len":[4,0]},
    'n5_q147_k649_p800': {"qo_indptr":[0,129,146,146,147],"kv_indptr":[0,514,515,520,649],"kv_last_page_len":[1,20,64,1,0]},
    'n3_q130_k4_p16000': {"qo_indptr":[0,129,130],"kv_indptr":[0,3,4],"kv_last_page_len":[1,1,0]},
    'n64_q63_k12658_p17920': {"qo_indptr":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63],"kv_indptr":[0,10000,10043,10086,10129,10172,10215,10258,10301,10344,10387,10430,10473,10516,10559,10602,10645,10688,10731,10774,10817,10860,10903,10946,10989,11032,11075,11118,11161,11204,11247,11290,11333,11376,11419,11462,11505,11548,11591,11634,11677,11720,11763,11806,11849,11892,11935,11978,12021,12064,12107,12150,12193,12236,12279,12322,12364,12406,12448,12490,12532,12574,12616,12658],"kv_last_page_len":[7,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,0]},
    'n64_q12658_k12658_p17920': {"qo_indptr":[0,6000,6002,6112,6222,6332,6442,6552,6662,6772,6881,6990,7099,7208,7317,7426,7535,7644,7753,7862,7971,8080,8189,8298,8407,8516,8625,8734,8843,8952,9061,9170,9279,9388,9497,9606,9715,9824,9933,10042,10151,10260,10369,10478,10587,10696,10805,10914,11023,11132,11241,11350,11459,11568,11677,11786,11895,12004,12113,12222,12331,12440,12549,12658],"kv_indptr":[0,94,9094,9153,9212,9271,9330,9389,9448,9507,9566,9625,9684,9743,9802,9861,9920,9979,10038,10097,10156,10215,10274,10333,10392,10451,10510,10569,10628,10686,10744,10802,10860,10918,10976,11034,11092,11150,11208,11266,11324,11382,11440,11498,11556,11614,11672,11730,11788,11846,11904,11962,12020,12078,12136,12194,12252,12310,12368,12426,12484,12542,12600,12658],"kv_last_page_len":[48,17,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,9,64,2,1,64,33,17,50,0]},
    'n8_q6_k2632_p3200': {"qo_indptr":[0,1,2,2,3,4,5,6],"kv_indptr":[0,1025,1794,1796,2181,2182,2375,2632],"kv_last_page_len":[1,1,5,1,1,1,1,0]},
    'n8_q144_k2633_p3200': {"qo_indptr":[0,129,131,134,134,139,143,144],"kv_indptr":[0,257,1282,2051,2054,2439,2632,2633],"kv_last_page_len":[1,1,1,9,1,1,1,0]},
}
EDGE = {
    'n5_q12_k4_p16000': {"deep": (0, 2), "high": (1, 3)},
    'n7_q5_k391_p17920': {"deep": (1, 4), "high": (2, 5)},
    'n2_q4_k1_p16000': {"deep": (0,), "high": ()},
    'n3_q130_k4_p16000': {"deep": (0,), "high": (), "depth": 1.1e38, "fit": False, "gap": True},
    'n8_q6_k2632_p3200': {"deep": (), "high": (), "tail": (0, 1, 3, 5, 6), "fit": False},
    'n8_q144_k2633_p3200': {"deep": (), "high": (), "tail": (0, 1, 2, 4, 5), "fit": False},
}
EDGE_LIMIT, EDGE_DEPTH = 2.34e38, 2.2e38
TIE_GAP = 1e-3  # least difference of a row's two largest sm_scale-signed q . k, where an EDGE entry sets gap
TAIL_LOGIT = 2.5  # least scaled logit of a "tail" sequence's last key with its last query row, in some head
LOGIT_LIMIT = 2.35e38  # largest |sm_scale * q . k| of a query row against a key of its sequence


def _page_checks(rows, k_cache, perm, slots, scale, fit, target):
    """For every page of perm: whether its first `slots` keys give scaled logits within +-EDGE_LIMIT with every
    row [rows, kv_heads, group, width] (float64; True where fit is off), and, if target, the scaled logits of the
    first row against slot 0 in every head. Computed in slices of pages."""
    fits, firsts = [], []
    step = max(1, (1 << 27) // (slots * k_cache.shape[2] * k_cache.shape[3]))
    for start in range(0, len(perm), step):
        keys = k_cache[perm[start:start + step], :slots].double()
        if fit and rows.shape[0]:
            logits = torch.einsum("tkgd,pskd->ptkgs", rows, keys).flatten(1) * scale
            fits.append((logits.abs() <= EDGE_LIMIT).all(1))
        else:
            fits.append(torch.ones(keys.shape[0], dtype=torch.bool, device=keys.device))
        if target:
            firsts.append(torch.einsum("kgd,pkd->pkg", rows[0], keys[:, 0]).flatten(1) * scale)
    return torch.cat(fits), (torch.cat(firsts) if target else None)


def _tie_free(rows, seen, before, k_cache, perm, slots, sign):
    """For every page of perm: whether, with its first `slots` keys after the sequence's keys taken so far
    (before [n, kv_heads, width]), every query row's two largest sign x q . k among the keys it sees (its first
    seen[r]) differ by at least TIE_GAP in every head (float64; a row seeing one key passes)."""
    known = before.shape[0] + slots
    if known < 2:
        return torch.ones(len(perm), dtype=torch.bool, device=perm.device)
    hidden = torch.arange(known, device=rows.device)[None, :] >= seen.clamp(max=known)[:, None]
    taken = torch.einsum("tkgd,nkd->tkgn", rows, before.double()) * sign
    fine = []
    step = max(1, (1 << 26) // (rows.shape[0] * rows.shape[1] * rows.shape[2] * known))
    for start in range(0, len(perm), step):
        keys = k_cache[perm[start:start + step], :slots].double()
        dots = torch.cat([taken.expand(keys.shape[0], -1, -1, -1, -1),
                          torch.einsum("tkgd,pskd->ptkgs", rows, keys) * sign], -1)
        top = dots.masked_fill(hidden[None, :, None, None, :], float("-inf")).topk(2, -1).values
        fine.append(~((top[..., 0] - top[..., 1]) < TIE_GAP).flatten(1).any(1))
    return torch.cat(fine)


def _edge_pages(case, inputs, tables, perm):
    """Page ids of an EDGE case, taken in order from perm (no random numbers are drawn): sequence by sequence and
    page by page, the first page of perm not yet taken whose slots in that place (64, or kv_last_page_len[b] on a
    sequence's last page) give scaled logits within +-EDGE_LIMIT with every query row of the sequence (unless the
    entry sets fit False), and, on the first page of a sequence the entry lists, whose slot 0 gives the
    sequence's row 0 a scaled logit of at most -depth ("deep") or at least depth ("high", depth EDGE_DEPTH unless
    the entry sets it) in some head, and, where the entry sets gap, that leaves the two largest sm_scale-signed
    q . k of every query row of a listed sequence at least TIE_GAP apart (see _tie_free); on the last page of a
    "tail" sequence, whose last key only its last query row sees, the page whose slot of that key gives that row a
    scaled logit of at least TAIL_LOGIT in some head. Every listed "deep" sequence has as many keys as queries, so
    its row 0 sees only that key. Float64 logits; it raises if no page is left."""
    edge = EDGE[case["id"]]
    deep, high = edge["deep"], edge["high"]
    depth, fit = edge.get("depth", EDGE_DEPTH), edge.get("fit", True)
    sign = 1.0 if case["scalars"]["sm_scale"] >= 0 else -1.0
    qo, kv = tables["qo_indptr"].tolist(), tables["kv_indptr"].tolist()
    last = tables["kv_last_page_len"].tolist()
    scale = case["scalars"]["sm_scale"]
    q, k_cache = inputs["q"], inputs["k_cache"]
    kv_heads, width = k_cache.shape[2], k_cache.shape[3]
    group = q.shape[1] // kv_heads
    taken, chosen = torch.zeros(len(perm), dtype=torch.bool, device=perm.device), []
    for b in range(len(qo) - 1):
        rows = q[qo[b]:qo[b + 1]].double().view(qo[b + 1] - qo[b], kv_heads, group, width)
        count, checks = kv[b + 1] - kv[b], {}
        for j in range(count):
            slots = last[b] if j == count - 1 else PAGE_SIZE
            target = j == 0 and b in deep + high
            if (slots, target) not in checks:
                checks[slots, target] = _page_checks(rows, k_cache, perm, slots, scale, fit, target)
            fits, first = checks[slots, target]
            ok = ~taken & fits
            if target:
                ok &= ((first <= -depth) if b in deep else (first >= depth)).any(1)
            if j == count - 1 and b in edge.get("tail", ()):
                ends = torch.einsum("kgd,pkd->pkg", rows[-1], k_cache[perm, last[b] - 1].double())
                ok &= (ends.flatten(1) * scale >= TAIL_LOGIT).any(1)
            if edge.get("gap") and b in deep + high:
                queries, keys = qo[b + 1] - qo[b], (count - 1) * PAGE_SIZE + last[b]
                seen = torch.arange(queries, device=perm.device) + 1 + keys - queries
                before = k_cache[perm[chosen[len(chosen) - j:]]].reshape(-1, kv_heads, width)
                ok &= _tie_free(rows, seen, before, k_cache, perm, slots, sign)
            if not bool(ok.any()):
                raise ValueError(f"case {case['id']}: no page left for sequence {b}")
            slot = int(ok.int().argmax())
            taken[slot] = True
            chosen.append(slot)
    return perm[chosen]


def _largest_norm(tensor):
    """The largest Euclidean norm over the last dimension, in float32, in slices so no copy of the whole tensor
    is held."""
    rows = tensor.reshape(-1, tensor.shape[-1])
    return max((float(part.float().norm(dim=-1).amax()) for part in rows.split(1 << 18)), default=0.0)


def _check_logits(case, inputs, tables):
    """Raise unless sm_scale is finite and every scaled logit of a query row against a key of its sequence is at
    most LOGIT_LIMIT in magnitude (float64 from the bf16 inputs). Where |sm_scale| x the largest norm of a query
    row's head x the largest key norm stays below the limit, no logit can pass it."""
    scale = abs(float(case["scalars"]["sm_scale"]))
    if not math.isfinite(scale):
        raise ValueError(f"case {case['id']}: sm_scale must be finite")
    q, k_cache = inputs["q"], inputs["k_cache"]
    if scale * _largest_norm(q) * _largest_norm(k_cache) * (1 + 1e-4) <= LOGIT_LIMIT:
        return
    qo, kv = tables["qo_indptr"].tolist(), tables["kv_indptr"].tolist()
    last = tables["kv_last_page_len"].tolist()
    kv_heads, width = k_cache.shape[2], k_cache.shape[3]
    group = q.shape[1] // kv_heads
    for b in range(len(qo) - 1):
        pages = tables["kv_indices"][kv[b]:kv[b + 1]].long()
        if qo[b] == qo[b + 1] or pages.numel() == 0:
            continue
        keys_total = (pages.numel() - 1) * PAGE_SIZE + last[b]
        for first in range(0, pages.numel(), 256):
            keys = k_cache[pages[first:first + 256]].reshape(-1, kv_heads, width)
            keys = keys[:keys_total - first * PAGE_SIZE].double()
            step = max(1, (1 << 24) // (keys.shape[0] * q.shape[1]))
            for start in range(qo[b], qo[b + 1], step):
                rows = q[start:min(start + step, qo[b + 1])].double().view(-1, kv_heads, group, width)
                largest = float(torch.einsum("tkgd,jkd->tkgj", rows, keys).abs().amax()) * scale
                if largest > LOGIT_LIMIT:
                    raise ValueError(f"case {case['id']}: a scaled logit of {largest:.4g} in magnitude is past "
                                     "2.35e38")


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
    flat = values.view(-1)  # zeros found in slices, so no mask of the whole cache is held
    zero = torch.cat([torch.nonzero(part == 0).view(-1) + start
                      for start, part in zip(range(0, flat.numel(), 1 << 26), flat.split(1 << 26))])
    while zero.numel():
        flat[zero] = torch.randn(zero.numel(), generator=generator, device=device).to(torch.bfloat16)
        zero = zero[flat[zero] == 0]
    if case["id"] in EDGE:
        tables["kv_indices"] = _edge_pages(case, inputs, tables, perm)
    _check_logits(case, inputs, tables)
    return {"v_cache": values, **{name: tensor.to(torch.int32) for name, tensor in tables.items()}}
