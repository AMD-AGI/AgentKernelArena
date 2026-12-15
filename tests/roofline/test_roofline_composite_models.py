"""Hand-computed FLOP and byte counts of the composite, attention and grouped models.

Each test evaluates a small case of a real task contract, so the tensor names, roles and dtypes
the model reads are the declared ones. The expected numbers are worked out in the comments from
the shapes alone, independently of the model code.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.roofline.arch import load_peaks
from src.roofline.floor import case_floor
from src.task_contract import load_task_contract
from tests.roofline.pending_tasks import task_file

ROOT = Path(__file__).resolve().parents[2]
PEAKS = load_peaks("mi355x_datasheet")


def floor(task_id, **axes):
    contract = load_task_contract(task_file(task_id), task_id=task_id)
    return case_floor(contract, {"id": "hand", "axes": axes, "checks": ["performance"]}, PEAKS)


def test_mingpt_block():
    # B = 1, S = 4 (4 rows), E = 768, fp32. QKV 2*4*2304*768 = 14155776; causal pairs 4*5/2 = 10, so
    # scores + PV 4*768*10 = 30720; proj 2*4*768*768 = 4718592; fc and mlp_proj 2*4*3072*768 = 18874368
    # each. Total 56653824. Bytes (G1): x and out 4*768*4 each, every weight and bias: 4 * (2*3072 +
    # 4*768 + 3*768^2 + 3*768 + 768^2 + 768 + 4*768^2 + 4*768 + 4*768^2 + 768) = 28376064.
    f = floor("triton/other/mingpt_block/f32_e768_h8", batch=1, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 56653824}  # float32 task, no probe: one bf16 product
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 28376064)


def test_causal_self_attention():
    # Same QKV (14155776), scores + PV (30720) and output projection (4718592) as mingpt: 18905088.
    # Bytes: 4 * (2*4*768 + 3*768^2 + 3*768 + 768^2 + 768) = 9474048.
    f = floor("triton/attention/causal_self_attention/f32_e768_h8", batch=1, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 18905088}  # float32 task, no probe: one bf16 product
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 9474048)


def test_vision_attention_block():
    # B = 1, hw = 4, E = 128, unmasked: in-proj 2*4*384*128 = 393216, scores + PV 4*128*4*4 = 8192,
    # out-proj 2*4*128*128 = 131072; 532480. Bytes: 4 * (2*128*4 + 3*128^2 + 3*128 + 128^2 + 128 + 2*128)
    # = 269312.
    f = floor("triton/attention/vision_attention_block/f32_e128_h4", batch=1, hw=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 532480}  # float32 task, no probe: one bf16 product
    assert f["bytes_min"] == 269312


def test_nonlocal_attention_dot():
    # B = 1, N = hw = 4, C = 64, qk = 16: the reference's order is the cheaper one here. Projections: q and
    # k (4*N*C*qk = 16384), v and the output map (4*N*C^2 = 65536). Energy qᵀk: 2*N^2*qk = 512. v E:
    # 2*N^2*C = 2048. Total 84480. The merged forms cost more at this size: W_qᵀ W_k is 2*C^2*qk =
    # 131072 to form, W_g W_v 2*C^3 = 524288. Bytes: 4 * (2*C*N + 2*qk*C + 2*qk + 2*C^2 + 2*C) = 43648.
    f = floor("hip/attention/nonlocal_attention_dot/f32_c64", batch=1, hw=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 84480}  # float32 task, no probe: one bf16 product
    assert f["bytes_min"] == 43648
    assert not any(note.startswith("merged_") for note in f["notes"])


def test_nonlocal_attention_merges_the_value_and_output_maps_when_that_is_cheaper():
    # B = 8, N = 1024, C = 64, qk = 16. Energy from projected q, k: 4*B*N*C*qk + 2*B*N^2*qk = 301989888,
    # cheaper than the merged xᵀ(W_qᵀW_k)x (2*C^2*qk + 2*B*N*C^2 + 2*B*N^2*C = 1141030912). v E:
    # 2*B*N^2*C = 1073741824. Value and output maps: separately 4*B*N*C^2 = 134217728, merged
    # 2*C^3 + 2*B*N*C^2 = 67633152.
    f = floor("hip/attention/nonlocal_attention_dot/f32_c64", batch=8, hw=1024)
    assert f["flops_matrix"] == 301989888 + 1073741824 + 67633152
    assert "merged_value_output_maps_counted" in f["notes"]
    assert "merged_energy_weight_counted" not in f["notes"]


@pytest.mark.parametrize("task_id, qk_key", [("triton/attention/sage_attention_fwd/int8qk_fp8v_h8_d128", "matrix_int8"),
                                             ("triton/attention/sage_attention_fwd/mxfp4qk_h8_d128", "matrix_fp4")])
def test_sage_attention_is_charged_in_the_formats_the_operator_quantizes_to(task_id, qk_key):
    # B = 1, S = 4, 8 heads of 128: causal pairs 10. q, k, v are bf16 and the operator quantizes them:
    # QK^T (2*128*8*10 = 20480 FLOPs) in int8 or MXFP4, PV (20480) in fp8.
    # Bytes: q, k, v, out 4*8*128*2 each = 32768.
    f = floor(task_id, batch=1, seqlen=4)
    assert f["flops_matrix_by_precision"] == {qk_key: 20480, "matrix_fp8": 20480}
    assert f["bytes_min"] == 32768


def test_mhc_fused_post_pre():
    # tokens 2, hc 4, hidden 7168: mix_dim 4*6 = 24, hc_hidden 28672; 2*2*24*28672 = 2752512, bf16
    # residual times fp32 fn, charged at bf16. Bytes: x 2*7168*2, residual 2*4*7168*2, post 2*4*4,
    # comb 2*16*4, fn 24*28672*4, hc_scale 12, hc_base 24*4; outputs 2*4*7168*2 + 2*4*4 + 2*16*4 +
    # 2*7168*2. Total 3039660.
    f = floor("tilelang/other/mhc_fused_post_pre/c4_d7168", tokens=2)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2752512}
    assert f["bytes_min"] == 3039660


def test_mhc_fused_post_pre_rmsnorm():
    # hidden 4096: 2*2*24*16384 = 1572864. Bytes as above with hidden 4096 plus norm_weight 4096*2:
    # 1745324.
    f = floor("triton/other/mhc_fused_post_pre_rmsnorm/c4_d4096", tokens=2)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1572864}
    assert f["bytes_min"] == 1745324


def test_mhc_pre():
    # 128 tokens, hc 4, hidden 4096: 2*128*24*16384 = 100663296, bf16 streams times fp32 fn, charged at
    # bf16. Bytes: hidden_streams 128*16384*2, fn 24*16384*4, base 24*4, scale 3*4; outputs post 128*4*4,
    # comb 128*16*4, collapsed 128*4096*2. Total 6826092.
    f = floor("pytorch/other/mhc_pre/bf16_h4096_hc4_sinkhorn20", n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 100663296}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 6826092)


def test_mhc_pre_backward():
    # 128 tokens: the recomputed projection and its input and weight gradients, 3*2*128*24*16384 = 301989888,
    # charged at bf16. Bytes: hidden_streams 128*16384*2, fn 24*16384*4, base 24*4, scale 3*4, grad_post
    # 128*4*4, grad_comb 128*16*4, grad_collapsed 128*4096*2; outputs grad_hidden_streams 128*16384*2, grad_fn
    # 24*16384*4, grad_base 24*4, grad_scale 3*4. Total 12593368.
    f = floor("pytorch/other/mhc_pre_backward/bf16_h4096_hc4_sinkhorn20", n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 301989888}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 12593368)


def test_altup_predict():
    # 128 tokens, 4 streams, hidden 2048: the router projection 2*128*4*2048 = 2097152, bf16. Bytes: hidden_states
    # 4*128*2048*2 = 2097152, router_norm_weight 2048*2, modality_router_weight 4*2048*2, prediction_coefs_weight
    # 16*4*2; output predictions 2097152. Total 4214912.
    f = floor("pytorch/other/altup_predict/bf16_h2048_altup4_clip120", n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2097152}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 4214912)


def test_altup_correct():
    # 128 tokens: the router projection of activated, 2*128*4*2048 = 2097152, bf16. Bytes: predictions 4*128*2048*2 =
    # 2097152, activated 128*2048*2 = 524288, router_norm_weight 2048*2, modality_router_weight 4*2048*2,
    # correction_coefs_weight 4*4*2, correct_output_scale 2048*2; outputs corrected 2097152 and first_prediction
    # 524288. Total 5267488.
    f = floor("pytorch/other/altup_correct/bf16_h2048_altup4_clip120", n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2097152}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 5267488)


def test_laurel_block():
    # 128 tokens, hidden 2048, rank 64: two products of 2*128*64*2048 = 33554432 each, bf16. Bytes: hidden_states
    # 128*2048*2 = 524288, linear_left_weight and linear_right_weight 64*2048*2 = 262144 each, post_laurel_norm_weight
    # 2048*2; output 524288. Total 1576960.
    f = floor("pytorch/other/laurel_block/bf16_h2048_r64", n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 67108864}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 1576960)


def test_altup_predict_backward():
    # 128 tokens: the recomputed router projection and its input and weight gradients, 3*2*128*4*2048 = 6291456, bf16.
    # Bytes: hidden_states 4*128*2048*2 = 2097152, router_norm_weight 2048*2, modality_router_weight 4*2048*2,
    # prediction_coefs_weight 16*4*2, grad_predictions 2097152; outputs grad_hidden_states 2097152 and the three
    # parameter gradients 4096 + 16384 + 128. Total 6332672.
    f = floor("pytorch/other/altup_predict_backward/bf16_h2048_altup4_clip120", n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6291456}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 6332672)


def test_altup_correct_backward():
    # 128 tokens: the router projection of activated, recomputed, and its two gradients, 3*2*128*4*2048 = 6291456,
    # bf16. Bytes: predictions 2097152, activated 524288, router_norm_weight 4096, modality_router_weight 16384,
    # correction_coefs_weight 32, correct_output_scale 4096, grad_corrected 2097152, grad_first_prediction 524288;
    # outputs grad_predictions 2097152, grad_activated 524288 and the four parameter gradients 4096 + 16384 + 32 +
    # 4096. Total 7913536.
    f = floor("pytorch/other/altup_correct_backward/bf16_h2048_altup4_clip120", n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6291456}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 7913536)


def test_laurel_block_backward():
    # 128 tokens, hidden 2048, rank 64: both products recomputed and their input and weight gradients, six products
    # of 2*128*64*2048 = 33554432, 201326592 in all, bf16. Bytes: hidden_states 524288, linear_left_weight and
    # linear_right_weight 262144 each, post_laurel_norm_weight 4096, grad_laurel_output 524288; outputs
    # grad_hidden_states 524288 and the weight gradients 262144 + 262144 + 4096. Total 2629632.
    f = floor("pytorch/other/laurel_block_backward/bf16_h2048_r64", n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 201326592}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 2629632)

def test_ssd_bmm_chunk():
    # 300 tokens in ceil(300/256) = 2 chunks; the full n x n Gram block per chunk and group, smallest
    # for equal chunks: sum n^2 >= 300^2/2 = 45000, so 2*8*128*45000 = 92160000. Bytes: C and B
    # 300*8*128*2 each, out 2*8*256*256*4 (written whole); cu_chunk_seqlens has a rounded-up extent
    # and is left out. 5423104.
    f = floor("triton/state_space/ssd_bmm_chunk/bf16_g8_n128_c256", n_tokens=300)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 92160000}
    assert f["bytes_min"] == 5423104


def test_ssd_chunk_scan_and_its_bytes_override():
    # 512 tokens, 2 chunks: causal pairs >= 512^2/4 + 512/2 = 65792; 2*128 heads*64*65792 = 1077936128.
    # Bytes: x and out 512*128*64*2 each, C 512*8*128*2, D 128*4, the causal triangle of cb 8*65792*2,
    # dt and dA_cumsum at the real tokens 128*512*4 each; states and the chunk metadata are left out.
    # 19403264.
    f = floor("triton/state_space/ssd_chunk_scan/bf16_h128_p64_g8_n128_c256", n_tokens=512)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1077936128}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 19403264)


MAMBA2_MIXER = "pytorch/state_space/mamba2_mixer/bf16_d4096_h128_p64_g8_n128_w4"


def test_mamba2_mixer_short_sequences_count_the_quadratic_scan():
    # 2 sequences of 4 tokens (8 rows): in_proj 2*8*18560*4096 = 1216348160, out_proj 2*8*4096*8192 = 536870912.
    # Scan per sequence: 10 causal pairs * (8 groups * 128 state + 128 heads * 64) = 92160 MACs, below the
    # recurrent 2*3*128*64*128 = 6291456; 2 FLOPs * 2 sequences * 92160 = 368640. Total 1753587712.
    # Bytes (G1): hidden_states and out 8*4096*2 each, in_proj 18560*4096*2, conv1d weight and bias 10240*5*2,
    # dt_bias, A_log and D 3*128*2, norm 8192*2, out_proj 4096*8192*2: 219403008.
    f = floor(MAMBA2_MIXER, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1753587712}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 219403008)


def test_mamba2_mixer_long_sequences_count_the_recurrent_scan():
    # One sequence of 8192 tokens: in_proj 2*8192*18560*4096 = 1245540515840, out_proj 2*8192*4096*8192 =
    # 549755813888. Scan: the quadratic form, 8192*8193/2 pairs * 9216 = 309275394048 MACs, exceeds
    # 2*8191*128*64*128 = 17177772032, which counts at 2 FLOPs: 34355544064. Total 1829651873792.
    f = floor(MAMBA2_MIXER, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1829651873792}


MAMBA2_MIXER_BACKWARD = "pytorch/state_space/mamba2_mixer_backward/bf16_d4096_h128_p64_g8_n128_w4"


def test_mamba2_mixer_backward_short_sequences_count_the_quadratic_scan():
    # 2 sequences of 128 tokens (256 rows). in_proj recomputed, then its input and weight gradients:
    # 3 * 2*256*18560*4096 = 116769423360. out_proj's two gradients, not its forward: 2 * 2*256*8192*4096 =
    # 34359738368. Scan per sequence: 3 * 8256 causal pairs * (8*128 + 128*64) = 228261888 MACs, below the
    # recurrent 6*127*128*64*128 = 799014912; 2 FLOPs * 2 sequences: 913047552. Total 152042209280.
    # Bytes (G1): inputs hidden_states and grad_out 256*4096*2 each, in_proj 18560*4096*2, conv1d weight and bias
    # 10240*5*2, dt_bias, A_log and D 3*128*2, norm 8192*2, out_proj 4096*8192*2; the outputs are the gradients of
    # all but grad_out: 223466240 + 221369088 = 444835328.
    f = floor(MAMBA2_MIXER_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 152042209280}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 444835328)


def test_mamba2_mixer_backward_long_sequences_count_the_recurrent_scan():
    # One sequence of 8192 tokens: in_proj 3 * 2*8192*18560*4096 = 3736621547520, out_proj 2 * 2*8192*8192*4096 =
    # 1099511627776. Scan: the quadratic 3 * 33558528 pairs * 9216 = 927826182144 MACs exceeds the recurrent
    # 6*8191*128*64*128 = 51533316096, which counts at 2 FLOPs: 103066632192. Total 4939199807488.
    f = floor(MAMBA2_MIXER_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4939199807488}


KIMI_DELTA_ATTENTION = "pytorch/state_space/kimi_delta_attention/bf16_d2304_h32_k128_v128_w4"


def test_kimi_delta_attention_short_sequences_count_the_quadratic_rule():
    # 2 sequences of 4 tokens (8 rows), hidden 2304, 32 heads of 128 (qkv_dim 4096). q, k and v 2*8*12288*2304 =
    # 452984832; f_a, g_a and b_proj 2*8*(128 + 128 + 32)*2304 = 10616832; f_b and g_b 2*8*8192*128 = 16777216;
    # o_proj 2*8*2304*4096 = 150994944. Delta rule per sequence and head: 10 causal pairs * 256 = 2560 MACs, below the
    # recurrent 2*3*128*128 = 98304; 2 FLOPs * 2 sequences * 32 heads * 2560 = 327680. Total 631701504.
    # Bytes (G1): hidden_states and out 8*2304*2 each, q/k/v_proj 3*4096*2304*2, conv1d 12288*4*2, f_a and g_a
    # 128*2304*2 each, f_b and g_b 4096*128*2 each, dt_bias 4096*2, A_log 32*2, b_proj 32*2304*2, o_norm 128*2,
    # o_proj 2304*4096*2: 79102272.
    f = floor(KIMI_DELTA_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 631701504}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 79102272)


def test_kimi_delta_attention_long_sequences_count_the_recurrent_rule():
    # One sequence of 8192 tokens: q, k and v 2*8192*12288*2304 = 463856467968; f_a, g_a and b_proj
    # 2*8192*288*2304 = 10871635968; f_b and g_b 2*8192*8192*128 = 17179869184; o_proj 2*8192*2304*4096 =
    # 154618822656. Delta rule: the quadratic 33558528 pairs * 256 = 8590983168 MACs per head exceeds the recurrent
    # 2*8191*128*128 = 268402688, which counts at 2 FLOPs for 32 heads: 17177772032. Total 663704567808.
    f = floor(KIMI_DELTA_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 663704567808}


KIMI_DELTA_ATTENTION_SAFE_GATE = "pytorch/state_space/kimi_delta_attention_safe_gate/bf16_d4096_h64_k128_v128_w4"


def test_kimi_delta_attention_safe_gate_short_sequences_count_the_quadratic_rule():
    # 2 sequences of 4 tokens (8 rows), hidden 4096, 64 heads of 128 (qkv_dim 8192). q, k and v 2*8*24576*4096 =
    # 1610612736; f_a, g_a and b_proj 2*8*(128 + 128 + 64)*4096 = 20971520; f_b and g_b 2*8*16384*128 = 33554432;
    # o_proj 2*8*4096*8192 = 536870912. Delta rule per sequence and head: 10 causal pairs * 256 = 2560 MACs, below the
    # recurrent 2*3*128*128 = 98304; 2 FLOPs * 2 sequences * 64 heads * 2560 = 655360. Total 2202664960.
    # Bytes (G1): hidden_states and out 8*4096*2 each, q/k/v_proj 3*8192*4096*2, conv1d 24576*4*4 (float32), f_a and
    # g_a 128*4096*2 each, f_b and g_b 8192*128*2 each, dt_bias 8192*4 and A_log 64*4 (float32), b_proj 64*4096*2,
    # o_norm 128*2, o_proj 4096*8192*2: 275808768.
    f = floor(KIMI_DELTA_ATTENTION_SAFE_GATE, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2202664960}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 275808768)


def test_kimi_delta_attention_safe_gate_long_sequences_count_the_recurrent_rule():
    # One sequence of 8192 tokens: q, k and v 2*8192*24576*4096 = 1649267441664; f_a, g_a and b_proj
    # 2*8192*320*4096 = 21474836480; f_b and g_b 2*8192*16384*128 = 34359738368; o_proj 2*8192*4096*8192 =
    # 549755813888. Delta rule: the quadratic 33558528 pairs * 256 = 8590983168 MACs per head exceeds the recurrent
    # 2*8191*128*128 = 268402688, which counts at 2 FLOPs for 64 heads: 34355544064. Total 2289213374464.
    f = floor(KIMI_DELTA_ATTENTION_SAFE_GATE, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2289213374464}


KIMI_DELTA_ATTENTION_BACKWARD = "pytorch/state_space/kimi_delta_attention_backward/bf16_d2304_h32_k128_v128_w4"


def test_kimi_delta_attention_backward_short_sequences_count_the_quadratic_rule():
    # 2 sequences of 128 tokens (256 rows). q, k and v recomputed, then their input and weight gradients:
    # 3 * 2*256*12288*2304 = 43486543872. f_a, g_a and b_proj the same way: 3 * 2*256*288*2304 = 1019215872; f_b and
    # g_b: 3 * 2*256*8192*128 = 1610612736. o_proj's two gradients, not its forward: 2 * 2*256*2304*4096 =
    # 9663676416. Delta rule per sequence and head: 3 * 8256 causal pairs * 256 = 6340608 MACs, below the recurrent
    # 6*127*128*128 = 12484608; 2 FLOPs * 2 sequences * 32 heads: 811597824. Total 56591646720.
    # Bytes (G1): inputs hidden_states and grad_out 256*2304*2 each, the parameters as in kimi_delta_attention
    # (79028544); the outputs are the gradients of all but grad_out: 81387840 + 80208192 = 161596032.
    f = floor(KIMI_DELTA_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 56591646720}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 161596032)


def test_kimi_delta_attention_backward_long_sequences_count_the_recurrent_rule():
    # One sequence of 8192 tokens: q, k and v 3 * 2*8192*12288*2304 = 1391569403904; f_a, g_a and b_proj
    # 3 * 2*8192*288*2304 = 32614907904; f_b and g_b 3 * 2*8192*8192*128 = 51539607552; o_proj 2 * 2*8192*2304*4096 =
    # 309237645312. Delta rule: the quadratic 3 * 33558528 pairs * 256 MACs per head exceeds the recurrent
    # 6*8191*128*128 = 805208064, which counts at 2 FLOPs for 32 heads: 51533316096. Total 1836494880768.
    f = floor(KIMI_DELTA_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1836494880768}


KIMI_DELTA_ATTENTION_SAFE_GATE_BACKWARD = (
    "pytorch/state_space/kimi_delta_attention_safe_gate_backward/bf16_d4096_h64_k128_v128_w4")


def test_kimi_delta_attention_safe_gate_backward_short_sequences_count_the_quadratic_rule():
    # 2 sequences of 128 tokens (256 rows), hidden 4096, 64 heads of 128 (qkv_dim 8192). q, k and v recomputed, then
    # their input and weight gradients: 3 * 2*256*24576*4096 = 154618822656. f_a, g_a and b_proj the same way:
    # 3 * 2*256*320*4096 = 2013265920; f_b and g_b: 3 * 2*256*16384*128 = 3221225472. o_proj's two gradients, not its
    # forward: 2 * 2*256*4096*8192 = 34359738368. Delta rule per sequence and head: 3 * 8256 causal pairs * 256 =
    # 6340608 MACs, below the recurrent 6*127*128*128 = 12484608; 2 FLOPs * 2 sequences * 64 heads: 1623195648.
    # Total 195836248064.
    # Bytes (G1): inputs hidden_states and grad_out 256*4096*2 each, the parameters as in
    # kimi_delta_attention_safe_gate (275677696, conv1d, dt_bias and A_log in float32); the outputs are the gradients
    # of all but grad_out, in their tensors' dtypes: 279872000 + 277774848 = 557646848.
    f = floor(KIMI_DELTA_ATTENTION_SAFE_GATE_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 195836248064}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 557646848)


def test_kimi_delta_attention_safe_gate_backward_long_sequences_count_the_recurrent_rule():
    # One sequence of 8192 tokens: q, k and v 3 * 2*8192*24576*4096 = 4947802324992; f_a, g_a and b_proj
    # 3 * 2*8192*320*4096 = 64424509440; f_b and g_b 3 * 2*8192*16384*128 = 103079215104; o_proj
    # 2 * 2*8192*4096*8192 = 1099511627776. Delta rule: the quadratic 3 * 33558528 pairs * 256 MACs per head exceeds
    # the recurrent 6*8191*128*128 = 805208064, which counts at 2 FLOPs for 64 heads: 103066632192. Total
    # 6317884309504.
    f = floor(KIMI_DELTA_ATTENTION_SAFE_GATE_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6317884309504}


JAMBA_MIXER = "pytorch/state_space/mamba_mixer_bcdt_norm/bf16_d2560_i5120_n16_r160_w4"


def test_mamba_mixer_bcdt_norm_counts_the_four_projections():
    # 2 sequences of 128 tokens (256 rows): in_proj 2*256*10240*2560 = 13421772800, x_proj 2*256*192*5120 =
    # 503316480, dt_proj 2*256*5120*160 = 419430400, out_proj 2*256*2560*5120 = 6710886400; the scan is vector work.
    # Total 21055406080. Bytes (G1): hidden_states and out 256*2560*2 each, in_proj 10240*2560*2, conv1d weight and
    # bias 5120*5*2, x_proj 192*5120*2, the dt, B and C norm weights (160 + 16 + 16)*2, dt_proj weight and bias
    # 5120*161*2, A_log 5120*16*2, D 5120*2, out_proj 2560*5120*2: 85105024.
    f = floor(JAMBA_MIXER, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 21055406080}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 85105024)


def test_mamba_mixer_bcdt_norm_inventory_point():
    # One sequence of 4093 tokens: in_proj 214591078400, x_proj 8047165440, dt_proj 6705971200, out_proj
    # 107295539200 (2 * 4093 * M * K each). Total 336639754240.
    f = floor(JAMBA_MIXER, batch=1, seq_len=4093)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 336639754240}


JAMBA_MIXER_BACKWARD = "pytorch/state_space/mamba_mixer_bcdt_norm_backward/bf16_d2560_i5120_n16_r160_w4"


def test_mamba_mixer_bcdt_norm_backward_counts_three_products_per_recomputed_projection():
    # 2 sequences of 128 tokens (256 rows). in_proj, x_proj and dt_proj recomputed, then the input and weight gradient
    # of each: 3 * (13421772800 + 503316480 + 419430400) = 43033559040 (the forward sizes of
    # test_mamba_mixer_bcdt_norm_counts_the_four_projections). out_proj's two gradients, not its forward:
    # 2 * 6710886400 = 13421772800. Total 56455331840. Bytes (G1): the forward's inputs (85105024 less out,
    # 256*2560*2) plus grad_out (256*2560*2), and the gradients of all but grad_out: 85105024 + 85105024 - 1310720 =
    # 168899328.
    f = floor(JAMBA_MIXER_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 56455331840}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 168899328)


def test_mamba_mixer_bcdt_norm_backward_inventory_point():
    # One sequence of 4093 tokens: 3 * (214591078400 + 8047165440 + 6705971200) + 2 * 107295539200 = 902623723520.
    f = floor(JAMBA_MIXER_BACKWARD, batch=1, seq_len=4093)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 902623723520}


GATED_DELTANET = "pytorch/state_space/gated_deltanet/bf16_d2048_hk16_hv32_dk128_dv128_w4"


def test_gated_deltanet_short_sequences_count_the_quadratic_rule():
    # 2 sequences of 4 tokens (8 rows): in_proj_qkvz and in_proj_ba 2*8*(12288 + 64)*2048 = 404750336, out_proj
    # 2*8*2048*4096 = 134217728. Rule per sequence: 10 causal pairs * (16 key heads * 128 + 32 value heads * 128) =
    # 61440 MACs, below the recurrent 2*3*32*128*128 = 3145728; 2 FLOPs * 2 sequences * 61440 = 245760.
    # Total 539213824. Bytes (G1): hidden_states and out 8*2048*2 each, in_proj_qkvz 12288*2048*2, in_proj_ba
    # 64*2048*2, conv1d 8192*4*2, dt_bias and A_log 32*2 each, norm 128*2, out_proj 2048*4096*2: 67502464.
    f = floor(GATED_DELTANET, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 539213824}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 67502464)


def test_gated_deltanet_long_sequences_count_the_recurrent_rule():
    # One sequence of 8192 tokens: in projections 2*8192*12352*2048 = 414464344064, out_proj 2*8192*2048*4096 =
    # 137438953472. Rule: the quadratic 8192*8193/2 pairs * 6144 = 206183596032 MACs exceeds the recurrent
    # 2*8191*32*128*128 = 8588886016, which counts at 2 FLOPs: 17177772032. Total 569081069568.
    f = floor(GATED_DELTANET, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 569081069568}


GATED_DELTANET_BACKWARD = "pytorch/state_space/gated_deltanet_backward/bf16_d2048_hk16_hv32_dk128_dv128_w4"


def test_gated_deltanet_backward_short_sequences_count_the_quadratic_rule():
    # 2 sequences of 128 tokens (256 rows). in_proj_qkvz and in_proj_ba recomputed, then their input and weight
    # gradients: 3 * 2*256*(12288 + 64)*2048 = 38856032256. out_proj's two gradients, not its forward:
    # 2 * 2*256*4096*2048 = 8589934592. Rule per sequence: 3 * 8256 causal pairs * (16*128 + 32*128) = 152174592
    # MACs, below the recurrent 6*127*32*128*128 = 399507456; 2 FLOPs * 2 sequences: 608698368. Total 48054665216.
    # Bytes (G1): inputs hidden_states and grad_out 256*2048*2 each, in_proj_qkvz 12288*2048*2, in_proj_ba 64*2048*2,
    # conv1d 8192*4*2, dt_bias and A_log 32*2 each, norm 128*2, out_proj 2048*4096*2; the outputs are the gradients
    # of all but grad_out: 69534080 + 68485504 = 138019584.
    f = floor(GATED_DELTANET_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 48054665216}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 138019584)


def test_gated_deltanet_backward_long_sequences_count_the_recurrent_rule():
    # One sequence of 8192 tokens: input projections 3 * 2*8192*12352*2048 = 1243393032192, out_proj
    # 2 * 2*8192*4096*2048 = 274877906944. Rule: the quadratic 3 * 33558528 pairs * 6144 = 618550788096 MACs exceeds
    # the recurrent 6*8191*32*128*128 = 25766658048, which counts at 2 FLOPs: 51533316096. Total 1569804255232.
    f = floor(GATED_DELTANET_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1569804255232}


QWEN3_ATTENTION = "pytorch/attention/gqa_attention_block_qk_norm/bf16_h2048_q32_kv4_d128"


def test_gqa_attention_block_qk_norm():
    # 2 sequences of 4 tokens (8 rows), hidden 2048, 32 query heads and 4 key/value heads of 128. q, k and v
    # projections 2*8*(4096 + 2*512)*2048 = 167772160; causal pairs 10 per sequence, QKᵀ and PV for each of the
    # 32 query heads 4*128*32*2*10 = 327680; output projection 2*8*2048*4096 = 134217728. Total 302317568.
    # Bytes (G1): hidden_states and out 8*2048*2 each, cos and sin 4*128*2 each, q_proj and o_proj 4096*2048*2
    # each, k_proj and v_proj 512*2048*2 each, q_norm and k_norm 128*2 each: 37816832.
    f = floor(QWEN3_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 302317568}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 37816832)


def test_gqa_attention_block_qk_norm_long_sequence():
    # One sequence of 8192 tokens: projections 2*8192*5120*2048 + 2*8192*2048*4096 = 309237645312; causal pairs
    # 8192*8193/2 = 33558528, times 4*128*32 = 549822922752. Total 859060568064.
    f = floor(QWEN3_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 859060568064}


LLAMA_ATTENTION = "pytorch/attention/gqa_attention_block/bf16_h4096_q32_kv8_d128_llama3rope8"


def test_gqa_attention_block():
    # 2 sequences of 4 tokens (8 rows), hidden 4096, 32 query heads and 8 key/value heads of 128. q, k and v
    # projections 2*8*(4096 + 2*1024)*4096 = 402653184; causal pairs 10 per sequence, QKᵀ and PV for each of the 32
    # query heads 4*128*32*2*10 = 327680; output projection 2*8*4096*4096 = 268435456. Total 671416320. Bytes (G1):
    # hidden_states and out 8*4096*2 each, cos and sin 4*128*2 each, q_proj and o_proj 4096*4096*2 each, k_proj and
    # v_proj 1024*4096*2 each: 84019200.
    f = floor(LLAMA_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 671416320}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 84019200)


def test_gqa_attention_block_long_sequence():
    # One sequence of 8192 tokens: projections 2*8192*6144*4096 + 2*8192*4096*4096 = 687194767360; causal pairs
    # 8192*8193/2 = 33558528, times 4*128*32 = 549822922752. Total 1237017690112.
    f = floor(LLAMA_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1237017690112}


LLAMA_ATTENTION_BACKWARD = "pytorch/attention/gqa_attention_block_backward/bf16_h4096_q32_kv8_d128_llama3rope8"


def test_gqa_attention_block_backward_counts_recomputed_projections_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 4096, 32 query heads and 8 key/value heads of 128. The q, k and v
    # projections recomputed, then their input and weight gradients: 3 * 2*256*6144*4096 = 38654705664. The output
    # projection's two gradients, not its forward: 2 * 2*256*4096*4096 = 17179869184. The 128*129/2 = 8256 causal pairs
    # of each sequence, QKᵀ and PV again and the four attention gradients for each of the 32 query heads:
    # 12*128*32 * 2*8256 = 811597824. Total 56646172672. Bytes (G1): inputs hidden_states and grad_out 256*4096*2 each,
    # cos and sin 128*128*2 each, q_proj and o_proj 4096*4096*2 each, k_proj and v_proj 1024*4096*2 each (88145920);
    # outputs the gradients of hidden_states and the four weights (85983232): 174129152.
    f = floor(LLAMA_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 56646172672}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 174129152)


def test_gqa_attention_block_backward_long_sequence():
    # One sequence of 8192 tokens: projections 3 * 2*8192*6144*4096 + 2 * 2*8192*4096*4096 = 1786706395136 and all
    # 8192*8193/2 = 33558528 causal pairs times 12*128*32 = 1649468768256 (three times the forward's attention). Total
    # 3436175163392.
    f = floor(LLAMA_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 3436175163392}


GPT_OSS_SLIDING_ATTENTION = "pytorch/attention/gqa_attention_block_sinks/bf16_h2880_q64_kv8_d64_w128"


def test_gqa_attention_block_sinks_short_sequences_count_causal_pairs():
    # 2 sequences of 4 tokens (8 rows), hidden 2880, 64 query heads and 8 key/value heads of 64, window 128. q, k and v
    # projections 2*8*(4096 + 2*512)*2880 = 235929600; all 10 causal pairs of a sequence are inside the window, QKᵀ and
    # PV for each of the 64 query heads 4*64*64*2*10 = 327680; output projection 2*8*2880*4096 = 188743680. Total
    # 425000960. Bytes (G1): hidden_states and out 8*2880*2 each, cos and sin 4*32*2 each, q_proj and o_proj
    # 4096*2880*2 each, k_proj and v_proj 512*2880*2 each, the biases (4096 + 512 + 512 + 2880)*2 and sinks 64*2:
    # 53192960.
    f = floor(GPT_OSS_SLIDING_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 425000960}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 53192960)


def test_gqa_attention_block_sinks_long_sequence_counts_window_pairs():
    # One sequence of 8192 tokens: projections 2*8192*5120*2880 + 2*8192*2880*4096 = 434865438720. The first 128
    # queries see 128*129/2 = 8256 pairs, the other 8064 see 128 keys each, 1032192: 1040448 pairs, times 4*64*64 =
    # 17046700032. Total 451912138752.
    f = floor(GPT_OSS_SLIDING_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 451912138752}


GEMMA4_SLIDING_ATTENTION = "pytorch/attention/gqa_attention_block_qkv_norm/bf16_h5376_q32_kv16_d256_w1024"


def test_gqa_attention_block_qkv_norm_short_sequences_count_causal_pairs():
    # 2 sequences of 4 tokens (8 rows), hidden 5376, 32 query heads and 16 key/value heads of 256, window 1024. q, k
    # and v projections 2*8*(8192 + 2*4096)*5376 = 1409286144; all 10 causal pairs of a sequence are inside the
    # window, QKᵀ and PV for each of the 32 query heads 4*256*32*2*10 = 655360; output projection 2*8*5376*8192 =
    # 704643072. Total 2114584576. Bytes (G1): hidden_states and out 8*5376*2 each, cos and sin 4*256*2 each, q_proj
    # and o_proj 8192*5376*2 each, k_proj and v_proj 4096*5376*2 each, q_norm and k_norm 256*2 each: 264418304.
    f = floor(GEMMA4_SLIDING_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2114584576}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 264418304)


def test_gqa_attention_block_qkv_norm_long_sequence_counts_window_pairs():
    # One sequence of 8192 tokens: projections 2*8192*16384*5376 + 2*8192*5376*8192 = 2164663517184. The first 1024
    # queries see 1024*1025/2 = 524800 pairs, the other 7168 see 1024 keys each, 7340032: 7864832 pairs, times
    # 4*256*32 = 257714814976. Total 2422378332160.
    f = floor(GEMMA4_SLIDING_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2422378332160}


GEMMA3N_FULL_ATTENTION = "pytorch/attention/gqa_attention_block_qkv_norm/bf16_h2048_q8_kv2_d256"


def test_gqa_attention_block_qkv_norm_without_window_counts_causal_pairs():
    # One sequence of 8192 tokens, hidden 2048, 8 query heads and 2 key/value heads of 256, no window: projections
    # 2*8192*(2048 + 2*512)*2048 + 2*8192*2048*2048 = 171798691840; 8192*8193/2 = 33558528 causal pairs times
    # 4*256*8 = 274911461376. Total 446710153216.
    f = floor(GEMMA3N_FULL_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 446710153216}


GEMMA3N_SHARED_KV_SLIDING_ATTENTION = (
    "pytorch/attention/gqa_attention_block_q_norm_shared_kv/bf16_h2048_q8_kv2_d256_w512")
GEMMA3N_SHARED_KV_FULL_ATTENTION = "pytorch/attention/gqa_attention_block_q_norm_shared_kv/bf16_h2048_q8_kv2_d256"


def test_gqa_attention_block_q_norm_shared_kv_counts_query_projection_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 2048, q 2048 columns, no key or value projection. q projection
    # 2*256*2048*2048 = 2147483648; all 128*129/2 = 8256 causal pairs of a sequence are inside the sliding scenario's
    # window of 512, QKᵀ and PV for each of the 8 query heads 4*256*8*2*8256 = 135266304; output projection
    # 2*256*2048*2048 = 2147483648. Total 4430233600. Bytes (G1): hidden_states and out 256*2048*2 each, cos and sin
    # 128*256*2 each, key_states and value_states 2*2*128*256*2 each, q_proj and o_proj 2048*2048*2 each, q_norm 256*2:
    # 19530240. The full-attention scenario counts the same for sequences this short.
    for task in (GEMMA3N_SHARED_KV_SLIDING_ATTENTION, GEMMA3N_SHARED_KV_FULL_ATTENTION):
        f = floor(task, batch=2, seq_len=128)
        assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4430233600}
        assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 19530240)


def test_gqa_attention_block_q_norm_shared_kv_long_sequence_counts_window_or_causal_pairs():
    # One sequence of 8192 tokens: projections 2 * 2*8192*2048*2048 = 137438953472. The sliding scenario's 512*513/2
    # + 7680*512 = 4063488 window pairs times 4*256*8 = 33288093696; the full scenario's 8192*8193/2 = 33558528 causal
    # pairs times the same, 274911461376.
    f = floor(GEMMA3N_SHARED_KV_SLIDING_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 170727047168}
    f = floor(GEMMA3N_SHARED_KV_FULL_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 412350414848}


GEMMA3_SLIDING_ATTENTION = (
    "pytorch/attention/gqa_attention_block_qk_offset_norm/bf16_h5376_q32_kv16_d128_qpas168_w1024")
GEMMA3_GLOBAL_ATTENTION = "pytorch/attention/gqa_attention_block_qk_offset_norm/bf16_h5376_q32_kv16_d128_qpas168_linear8"


def test_gqa_attention_block_qk_offset_norm_short_sequences_count_causal_pairs():
    # 2 sequences of 4 tokens (8 rows), hidden 5376, 32 query heads and 16 key/value heads of 128, window 1024. q, k
    # and v projections 2*8*(4096 + 2*2048)*5376 = 704643072; all 10 causal pairs of a sequence are inside the window,
    # QKᵀ and PV for each of the 32 query heads 4*128*32*2*10 = 327680; output projection 2*8*5376*4096 = 352321536.
    # Total 1057292288. Bytes (G1): hidden_states and out 8*5376*2 each, cos and sin 4*128*2 each, q_proj and o_proj
    # 4096*5376*2 each, k_proj and v_proj 2048*5376*2 each, q_norm and k_norm 128*2 each: 132295168. The global
    # scenario counts the same for sequences this short.
    for task in (GEMMA3_SLIDING_ATTENTION, GEMMA3_GLOBAL_ATTENTION):
        f = floor(task, batch=2, seq_len=4)
        assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1057292288}
        assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 132295168)


def test_gqa_attention_block_qk_offset_norm_long_sequence_counts_window_or_causal_pairs():
    # One sequence of 8192 tokens: projections 2*8192*8192*5376 + 2*8192*5376*4096 = 1082331758592. Sliding: the
    # first 1024 queries see 1024*1025/2 = 524800 pairs, the other 7168 see 1024 keys each, 7340032: 7864832 pairs,
    # times 4*128*32 = 128857407488; total 1211189166080. Global: 8192*8193/2 = 33558528 causal pairs, times 4*128*32
    # = 549822922752; total 1632154681344.
    f = floor(GEMMA3_SLIDING_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1211189166080}
    f = floor(GEMMA3_GLOBAL_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1632154681344}


GEMMA4_FULL_ATTENTION = "pytorch/attention/gqa_attention_block_qkv_norm_k_eq_v/bf16_h5376_q32_kv4_d512"


def test_gqa_attention_block_qkv_norm_k_eq_v_counts_no_value_projection():
    # 2 sequences of 4 tokens (8 rows), hidden 5376, 32 query heads and 4 key/value heads of 512, no value projection.
    # q and k projections 2*8*(16384 + 2048)*5376 = 1585446912; causal pairs 10 per sequence, QKᵀ and PV for each of
    # the 32 query heads 4*512*32*2*10 = 1310720; output projection 2*8*5376*16384 = 1409286144. Total 2996043776.
    # Bytes (G1): hidden_states and out 8*5376*2 each, cos and sin 4*512*2 each, q_proj and o_proj 16384*5376*2 each,
    # k_proj 2048*5376*2, q_norm and k_norm 512*2 each: 374523904.
    f = floor(GEMMA4_FULL_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2996043776}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 374523904)


def test_gqa_attention_block_qkv_norm_k_eq_v_long_sequence():
    # One sequence of 8192 tokens: projections 2*8192*18432*5376 + 2*8192*5376*16384 = 3066606649344; causal pairs
    # 8192*8193/2 = 33558528, times 4*512*32 = 2199291691008. Total 5265898340352.
    f = floor(GEMMA4_FULL_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 5265898340352}


EMBEDDINGGEMMA2_SLIDING_ATTENTION = (
    "pytorch/attention/gqa_attention_block_qkv_norm_bidirectional/bf16_h512_q4_kv2_d256_w512")


def test_gqa_attention_block_qkv_norm_bidirectional_short_sequences_count_every_pair():
    # 2 sequences of 128 tokens (256 rows), hidden 512, 4 query heads and 2 key/value heads of 256, keys at most 512
    # positions away either way. q, k and v projections 2*256*(1024 + 2*512)*512 = 536870912; every one of the 128*128
    # pairs of a sequence is inside the window, QKᵀ and PV for each of the 4 query heads 4*256*4*2*16384 = 134217728;
    # output projection 2*256*512*1024 = 268435456. Total 939524096. Bytes (G1): hidden_states and out 256*512*2 each,
    # cos and sin 128*256*2 each, q_proj and o_proj 1024*512*2 each, k_proj and v_proj 512*512*2 each, q_norm and
    # k_norm 256*2 each: 3802112.
    f = floor(EMBEDDINGGEMMA2_SLIDING_ATTENTION, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 939524096}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 3802112)


def test_gqa_attention_block_qkv_norm_bidirectional_counts_the_window_pairs():
    # One sequence of 1000 tokens: projections 2*1000*2048*512 + 2*1000*512*1024 = 3145728000. Of the 10^6 pairs, those
    # more than 512 apart, 2*(1 + 2 + ... + 487) = 237656, are outside the window: 762344 pairs, times 4*256*4 =
    # 3122561024. Total 6268289024.
    f = floor(EMBEDDINGGEMMA2_SLIDING_ATTENTION, batch=1, seq_len=1000)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6268289024}


def test_gqa_attention_block_qkv_norm_bidirectional_long_sequence():
    # One sequence of 8192 tokens: projections 2*8192*2048*512 + 2*8192*512*1024 = 25769803776. The window sees
    # 8192*1025 - 512*513 = 8134144 pairs, times 4*256*4 = 33317453824. Total 59087257600.
    f = floor(EMBEDDINGGEMMA2_SLIDING_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 59087257600}


EMBEDDINGGEMMA2_FULL_ATTENTION = (
    "pytorch/attention/gqa_attention_block_qkv_norm_bidirectional/bf16_h512_q4_kv1_d512")


def test_gqa_attention_block_qkv_norm_bidirectional_full_attention_counts_every_pair():
    # 2 sequences of 128 tokens (256 rows), the full-attention layers: 4 query heads and one key/value head of 512, no
    # window. q, k and v projections 2*256*(2048 + 2*512)*512 = 805306368; all 128*128 pairs of a non-causal sequence,
    # QKᵀ and PV for each of the 4 query heads 4*512*4*2*16384 = 268435456; output projection 2*256*512*2048 =
    # 536870912. Total 1610612736. Bytes (G1): hidden_states and out 256*512*2 each, cos and sin 128*512*2 each, q_proj
    # and o_proj 2048*512*2 each, k_proj and v_proj 512*512*2 each, q_norm and k_norm 512*2 each: 6031360.
    f = floor(EMBEDDINGGEMMA2_FULL_ATTENTION, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1610612736}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 6031360)


def test_gqa_attention_block_qkv_norm_bidirectional_full_attention_long_sequence():
    # One sequence of 8192 tokens: projections 2*8192*3072*512 + 2*8192*512*2048 = 42949672960 and all 8192^2 pairs
    # times 4*512*4 = 549755813888. Total 592705486848.
    f = floor(EMBEDDINGGEMMA2_FULL_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 592705486848}


EMBEDDINGGEMMA2_SLIDING_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_qkv_norm_bidirectional_backward/bf16_h512_q4_kv2_d256_w512")
EMBEDDINGGEMMA2_FULL_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_qkv_norm_bidirectional_backward/bf16_h512_q4_kv1_d512")


def test_gqa_attention_block_qkv_norm_bidirectional_backward_counts_recomputed_projections_and_pairs():
    # 2 sequences of 128 tokens (256 rows), hidden 512, 4 query heads and 2 key/value heads of 256, keys at most 512
    # positions away either way. The q, k and v projections recomputed, then their input and weight gradients:
    # 3 * 2*256*(1024 + 2*512)*512 = 1610612736. The output projection's input and weight gradients, not its forward:
    # 2 * 2*256*512*1024 = 536870912. Every one of the 128*128 pairs of a sequence is inside the window: QKᵀ and PV
    # again and the four attention gradients for each of the 4 query heads, 6 * 2*256*4 * 2*16384 = 402653184. Total
    # 2550136832. Bytes (G1): the forward's inputs (hidden_states 256*512*2, cos and sin 128*256*2 each, q_proj and
    # o_proj 1024*512*2 each, k_proj and v_proj 512*512*2 each, q_norm and k_norm 256*2 each) and grad_out 256*512*2
    # (3802112); outputs the gradients of hidden_states and of the six parameters (3408896): 7211008.
    f = floor(EMBEDDINGGEMMA2_SLIDING_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2550136832}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 7211008)


def test_gqa_attention_block_qkv_norm_bidirectional_backward_counts_the_window_pairs():
    # One sequence of 1000 tokens: projections 3 * 2*1000*2048*512 + 2 * 2*1000*512*1024 = 8388608000. The 762344 pairs
    # at most 512 apart (the forward's count), times 6 * 2*256*4 = 9367683072. Total 17756291072.
    f = floor(EMBEDDINGGEMMA2_SLIDING_ATTENTION_BACKWARD, batch=1, seq_len=1000)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 17756291072}


def test_gqa_attention_block_qkv_norm_bidirectional_backward_full_attention_counts_every_pair():
    # 2 sequences of 128 tokens, the full-attention layers: 4 query heads and one key/value head of 512. Projections
    # 3 * 2*256*(2048 + 2*512)*512 + 2 * 2*256*512*2048 = 3489660928; all 128*128 pairs of a non-causal sequence,
    # 6 * 2*512*4 * 2*16384 = 805306368. Total 4294967296. Bytes (G1): inputs hidden_states and grad_out 256*512*2
    # each, cos and sin 128*512*2 each, q_proj and o_proj 2048*512*2 each, k_proj and v_proj 512*512*2 each, q_norm and
    # k_norm 512*2 each (6031360); outputs (5507072): 11538432.
    f = floor(EMBEDDINGGEMMA2_FULL_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4294967296}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 11538432)


def test_gqa_attention_block_qkv_norm_bidirectional_backward_long_sequence():
    # One sequence of 8192 tokens. Sliding layers: projections 3 * 2*8192*2048*512 + 2 * 2*8192*512*1024 =
    # 68719476736 and the window's 8134144 pairs times 6 * 2*256*4 = 99952361472: 168671838208. Full layers:
    # projections 3 * 2*8192*3072*512 + 2 * 2*8192*512*2048 = 111669149696 and all 8192^2 pairs times 6 * 2*512*4 =
    # 1649267441664: 1760936591360.
    sliding = floor(EMBEDDINGGEMMA2_SLIDING_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert sliding["flops_matrix_by_precision"] == {"matrix_bf16": 168671838208}
    full = floor(EMBEDDINGGEMMA2_FULL_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert full["flops_matrix_by_precision"] == {"matrix_bf16": 1760936591360}


MIMO_SLIDING_ATTENTION = (
    "pytorch/attention/gqa_attention_block_sinks_partial_rope_vscale/bf16_h4096_q64_kv8_d192_v128_r64_w129")


def test_gqa_attention_block_sinks_partial_rope_vscale_short_sequences_count_causal_pairs():
    # 2 sequences of 4 tokens (8 rows), hidden 4096, 64 query heads and 8 key/value heads, q/k heads of 192 and v heads
    # of 128 channels, window 129. q, k and v projections 2*8*(12288 + 1536 + 1024)*4096 = 973078528; all 10 causal
    # pairs of a sequence are inside the window, QKᵀ (2*192) and PV (2*128) for each of the 64 query heads
    # 640*64*2*10 = 819200; output projection 2*8*4096*8192 = 536870912. Total 1510768640. Bytes (G1): hidden_states
    # and out 8*4096*2 each, cos and sin 4*64*2 each, q_proj 12288*4096*2, k_proj 1536*4096*2, v_proj 1024*4096*2,
    # o_proj 4096*8192*2 and sinks 64*2: 188875904.
    f = floor(MIMO_SLIDING_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1510768640}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 188875904)


def test_gqa_attention_block_sinks_partial_rope_vscale_long_sequence_counts_window_pairs():
    # One sequence of 8192 tokens: projections 2*8192*14848*4096 + 2*8192*4096*8192 = 1546188226560. The first 129
    # queries see 129*130/2 = 8385 pairs, the other 8063 see 129 keys each, 1040127: 1048512 pairs, times 640*64 =
    # 42947051520. Total 1589135278080.
    f = floor(MIMO_SLIDING_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1589135278080}


MIMO_FULL_ATTENTION = "pytorch/attention/gqa_attention_block_partial_rope_vscale/bf16_h4096_q64_kv4_d192_v128_r64"


def test_gqa_attention_block_partial_rope_vscale_counts_causal_pairs():
    # Full-attention layers: 4 key/value heads, no window, no sinks. 2 sequences of 128 tokens (256 rows): q, k and v
    # projections 2*256*(12288 + 768 + 512)*4096 = 28454158336; the 8256 causal pairs of each sequence, QKᵀ (2*192)
    # and PV (2*128) for each of the 64 query heads, 640*64*2*8256 = 676331520; output projection 2*256*4096*8192 =
    # 17179869184. Total 46310359040. Bytes (G1): hidden_states and out 256*4096*2 each, cos and sin 128*64*2 each,
    # q_proj 12288*4096*2, k_proj 768*4096*2, v_proj 512*4096*2 and o_proj 4096*8192*2: 182484992.
    f = floor(MIMO_FULL_ATTENTION, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 46310359040}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 182484992)
    # One sequence of 8192 tokens: projections 2*8192*13568*4096 + 2*8192*4096*8192 = 1460288880640 and all
    # 8192*8193/2 = 33558528 causal pairs times 640*64 = 1374557306880. Total 2834846187520.
    f = floor(MIMO_FULL_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2834846187520}


MIMO_SLIDING_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_sinks_partial_rope_vscale_backward/bf16_h4096_q64_kv8_d192_v128_r64_w129")
MIMO_FULL_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_partial_rope_vscale_backward/bf16_h4096_q64_kv4_d192_v128_r64")


def test_gqa_attention_block_sinks_partial_rope_vscale_backward_counts_recomputed_projections_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 4096, q 12288, k 1536 and v 1024 columns, o_proj input 8192, window
    # 129. The q, k and v projections recomputed, then their input and weight gradients: 3 * 2*256*14848*4096 =
    # 93415538688. The output projection's two gradients, not its forward: 2 * 2*256*4096*8192 = 34359738368. All
    # 128*129/2 = 8256 causal pairs of a sequence are inside the window; QKᵀ (2*192) and PV (2*128) again and the four
    # attention gradients (dP and dV over 128, dQ and dK over 192), per query head: 6*320*64 * 2*8256 = 2028994560.
    # Total 129804271616. Bytes (G1): inputs hidden_states and grad_out 256*4096*2 each, cos and sin 128*64*2 each,
    # q_proj 12288*4096*2, k_proj 1536*4096*2, v_proj 1024*4096*2, o_proj 4096*8192*2 and sinks 64*2 (192970880);
    # outputs the gradients of hidden_states, the four weights and the sinks (190840960): 383811840.
    f = floor(MIMO_SLIDING_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 129804271616}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 383811840)


def test_gqa_attention_block_sinks_partial_rope_vscale_backward_long_sequence_counts_window_pairs():
    # One sequence of 8192 tokens: projections 3 * 2*8192*14848*4096 + 2 * 2*8192*4096*8192 = 4088808865792; the
    # forward's 1048512 window pairs, times 6*320*64 = 128841154560 (three times the forward's attention). Total
    # 4217650020352.
    f = floor(MIMO_SLIDING_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4217650020352}


def test_gqa_attention_block_partial_rope_vscale_backward_counts_causal_pairs():
    # Full-attention layers: 4 key/value heads, no window, no sinks. 2 sequences of 128 tokens: projections
    # 3 * 2*256*13568*4096 = 85362475008 (q 12288, k 768 and v 512 columns), the output projection's two gradients
    # 34359738368, and the 8256 causal pairs of each sequence times 6*320*64*2 = 2028994560. Total 121751207936.
    # Bytes (G1): inputs 2*256*4096*2 + 2*128*64*2 + (12288 + 768 + 512)*4096*2 + 4096*8192*2 = 182484992, outputs
    # 256*4096*2 + (12288 + 768 + 512)*4096*2 + 4096*8192*2 = 180355072: 362840064.
    f = floor(MIMO_FULL_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 121751207936}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 362840064)
    # One sequence of 8192 tokens: projections 3 * 2*8192*13568*4096 + 2 * 2*8192*4096*8192 = 3831110828032 and all
    # 8192*8193/2 = 33558528 causal pairs times 6*320*64 = 4123671920640. Total 7954782748672.
    f = floor(MIMO_FULL_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 7954782748672}


GLM47_ATTENTION = "pytorch/attention/gqa_attention_block_qk_norm_qkv_bias_partial_rope/bf16_h5120_q96_kv8_d128_r64"


def test_gqa_attention_block_qk_norm_qkv_bias_partial_rope_short_sequences_count_causal_pairs():
    # 2 sequences of 4 tokens (8 rows), hidden 5120, 96 query heads and 8 key/value heads of 128. q, k and v
    # projections 2*8*(12288 + 2*1024)*5120 = 1174405120; causal pairs 10 per sequence, QKᵀ and PV for each of the 96
    # query heads 4*128*96*2*10 = 983040; output projection 2*8*5120*12288 = 1006632960. Total 2182021120. Bytes (G1):
    # hidden_states and out 8*5120*2 each, cos and sin 4*64*2 each, q_proj and o_proj 12288*5120*2 each, k_proj and
    # v_proj 1024*5120*2 each, the biases (12288 + 1024 + 1024)*2 and q_norm and k_norm 128*2 each: 272823808.
    f = floor(GLM47_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2182021120}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 272823808)


def test_gqa_attention_block_qk_norm_qkv_bias_partial_rope_long_sequence():
    # One sequence of 8192 tokens: projections 2*8192*14336*5120 + 2*8192*5120*12288 = 2233382993920; causal pairs
    # 8192*8193/2 = 33558528, times 4*128*96 = 1649468768256. Total 3882851762176.
    f = floor(GLM47_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 3882851762176}


MINIMAX_ATTENTION = ("pytorch/attention/gqa_attention_block_qk_full_norm_partial_rope/"
                     "bf16_h3072_q48_kv8_d128_r64_theta5m")


def test_gqa_attention_block_qk_full_norm_partial_rope_short_sequences_count_causal_pairs():
    # 2 sequences of 4 tokens (8 rows), hidden 3072, 48 query heads and 8 key/value heads of 128. q, k and v
    # projections 2*8*(6144 + 2*1024)*3072 = 402653184; causal pairs 10 per sequence, QKᵀ and PV for each of the 48
    # query heads 4*128*48*2*10 = 491520; output projection 2*8*3072*6144 = 301989888. Total 705134592. Bytes (G1):
    # hidden_states and out 8*3072*2 each, cos and sin 4*64*2 each, q_proj and o_proj 6144*3072*2 each, k_proj and
    # v_proj 1024*3072*2 each, q_norm 6144*2 and k_norm 1024*2: 88194048.
    f = floor(MINIMAX_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 705134592}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 88194048)


def test_gqa_attention_block_qk_full_norm_partial_rope_long_sequence():
    # One sequence of 8192 tokens: projections 2*8192*8192*3072 + 2*8192*3072*6144 = 721554505728; causal pairs
    # 8192*8193/2 = 33558528, times 4*128*48 = 824734384128. Total 1546288889856.
    f = floor(MINIMAX_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1546288889856}


GLM47_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_qk_norm_qkv_bias_partial_rope_backward/bf16_h5120_q96_kv8_d128_r64")


def test_gqa_attention_block_qk_norm_qkv_bias_partial_rope_backward_counts_recomputed_projections_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 5120, q 12288 and k, v 1024 columns each. The q, k and v projections
    # recomputed, then their input and weight gradients: 3 * 2*256*14336*5120 = 112742891520. The output projection's
    # two gradients, not its forward: 2 * 2*256*12288*5120 = 64424509440. Causal pairs 128*129/2 = 8256 per sequence;
    # QKᵀ and PV again and the four attention gradients, per query head: 6 * 2*128*96 * 2*8256 = 2434793472. Total
    # 179602194432. Bytes (G1): inputs hidden_states and grad_out 256*5120*2 each, cos and sin 128*64*2 each, q_proj
    # and o_proj 12288*5120*2 each, k_proj and v_proj 1024*5120*2 each, the biases (12288 + 2*1024)*2, q_norm and
    # k_norm 128*2 each (277934592); outputs the gradients of hidden_states and the nine parameters (275280384):
    # 553214976.
    f = floor(GLM47_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 179602194432}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 553214976)


def test_gqa_attention_block_qk_norm_qkv_bias_partial_rope_backward_long_sequence_counts_causal_pairs():
    # One sequence of 8192 tokens: projections 3 * 2*8192*14336*5120 + 2 * 2*8192*12288*5120 = 5669356830720; causal
    # pairs 8192*8193/2 = 33558528, times 6 * 2*128*96 = 4948406304768 (three times the forward's attention). Total
    # 10617763135488.
    f = floor(GLM47_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 10617763135488}


MINIMAX_ATTENTION_BACKWARD = ("pytorch/attention/gqa_attention_block_qk_full_norm_partial_rope_backward/"
                              "bf16_h3072_q48_kv8_d128_r64_theta5m")


def test_gqa_attention_block_qk_full_norm_partial_rope_backward_counts_recomputed_projections_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 3072, q 6144 and k, v 1024 columns each. The q, k and v projections
    # recomputed, then their input and weight gradients: 3 * 2*256*8192*3072 = 38654705664. The output projection's
    # two gradients, not its forward: 2 * 2*256*6144*3072 = 19327352832. Causal pairs 128*129/2 = 8256 per sequence;
    # QKᵀ and PV again and the four attention gradients, per query head: 6 * 2*128*48 * 2*8256 = 1217396736. Total
    # 59199455232. Bytes (G1): inputs hidden_states and grad_out 256*3072*2 each, cos and sin 128*64*2 each, q_proj and
    # o_proj 6144*3072*2 each, k_proj and v_proj 1024*3072*2 each, q_norm 6144*2 and k_norm 1024*2 (91273216); outputs
    # the gradients of hidden_states and the six parameters (89667584): 180940800.
    f = floor(MINIMAX_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 59199455232}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 180940800)


def test_gqa_attention_block_qk_full_norm_partial_rope_backward_long_sequence_counts_causal_pairs():
    # One sequence of 8192 tokens: projections 3 * 2*8192*8192*3072 + 2 * 2*8192*6144*3072 = 1855425871872; causal
    # pairs 8192*8193/2 = 33558528, times 6 * 2*128*48 = 2474203152384. Total 4329629024256.
    f = floor(MINIMAX_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4329629024256}


BGE_M3_ATTENTION = "pytorch/attention/bert_attention_block/bf16_h1024_q16_d64_eps1em5"


def test_bert_attention_block_counts_every_pair_of_the_non_causal_encoder():
    # 2 sequences of 128 tokens (256 rows), hidden 1024, 16 heads of 64. q, k and v projections 2*256*3072*1024 =
    # 1610612736; the encoder is non-causal, so all 128*128 pairs of a sequence, QKᵀ and PV for each of the 16 heads
    # 4*64*16*2*16384 = 134217728; output projection 2*256*1024*1024 = 536870912. Total 2281701376. Bytes (G1):
    # hidden_states and out 256*1024*2 each, the four weights 1024*1024*2 each, the four biases and the LayerNorm weight
    # and bias 1024*2 each: 9449472.
    f = floor(BGE_M3_ATTENTION, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2281701376}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 9449472)


def test_bert_attention_block_long_sequence():
    # One sequence of 8192 tokens: projections 2*8192*3072*1024 + 2*8192*1024*1024 = 68719476736; all 8192^2 pairs,
    # times 4*64*16 = 274877906944. Total 343597383680.
    f = floor(BGE_M3_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 343597383680}


MODERNBERT_LOCAL_ATTENTION = "pytorch/attention/encoder_attention_block_rope/bf16_h1024_q16_d64_w64"
MODERNBERT_GLOBAL_ATTENTION = "pytorch/attention/encoder_attention_block_rope/bf16_h1024_q16_d64"


def test_encoder_attention_block_rope_counts_the_bidirectional_window_pairs():
    # 2 sequences of 128 tokens (256 rows), hidden 1024, 16 heads of 64, keys at most 64 positions away either way.
    # Fused q, k and v projection 2*256*3072*1024 = 1610612736; output projection 2*256*1024*1024 = 536870912. Pairs
    # (i, j) with |i - j| <= 64 in a sequence of 128: 128*129 less the 64*65/2 that fall off each end, 12352; QKᵀ and PV
    # for each of the 16 heads 4*64*16*2*12352 = 101187584. Total 2248671232. Bytes (G1): hidden_states and out
    # 256*1024*2 each, cos and sin 128*64*2 each, wqkv 3072*1024*2 and wo 1024*1024*2: 9469952.
    f = floor(MODERNBERT_LOCAL_ATTENTION, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2248671232}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 9469952)


def test_encoder_attention_block_rope_long_sequence():
    # One sequence of 8192 tokens: projections 2*8192*3072*1024 + 2*8192*1024*1024 = 68719476736. The local window
    # sees 8192*129 - 64*65 = 1052608 pairs, times 4*64*16 = 4311482368 (total 73030959104); the global layer every
    # 8192^2 pair (non-causal), 274877906944 (total 343597383680).
    local = floor(MODERNBERT_LOCAL_ATTENTION, batch=1, seq_len=8192)
    assert local["flops_matrix_by_precision"] == {"matrix_bf16": 73030959104}
    full = floor(MODERNBERT_GLOBAL_ATTENTION, batch=1, seq_len=8192)
    assert full["flops_matrix_by_precision"] == {"matrix_bf16": 343597383680}


def test_encoder_attention_block_rope_global_counts_every_pair():
    # 2 sequences of 128 tokens: the projections as above (2147483648) and all 128*128 pairs of a sequence,
    # 4*64*16*2*16384 = 134217728. Total 2281701376; the same bytes as the local scenario.
    f = floor(MODERNBERT_GLOBAL_ATTENTION, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2281701376}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 9469952)


MODERNBERT_LOCAL_ATTENTION_BACKWARD = "pytorch/attention/encoder_attention_block_rope_backward/bf16_h1024_q16_d64_w64"
MODERNBERT_GLOBAL_ATTENTION_BACKWARD = "pytorch/attention/encoder_attention_block_rope_backward/bf16_h1024_q16_d64"


def test_encoder_attention_block_rope_backward_counts_recomputed_projection_and_window_pairs():
    # 2 sequences of 128 tokens (256 rows), hidden 1024, 16 heads of 64, keys at most 64 positions away either way. The
    # fused q, k and v projection recomputed, then its input and weight gradients: 3 * 2*256*3072*1024 = 4831838208.
    # The output projection's input and weight gradients, not its forward: 2 * 2*256*1024*1024 = 1073741824. The
    # 12352 window pairs of each sequence: QKᵀ and PV again and the four attention gradients, per head,
    # 6 * 2*64*16 * 2*12352 = 303562752. Total 6209142784. Bytes (G1): inputs hidden_states and grad_out 256*1024*2
    # each, cos and sin 128*64*2 each, wqkv 3072*1024*2 and wo 1024*1024*2 (9469952); outputs the gradients of
    # hidden_states, wqkv and wo (8912896): 18382848.
    f = floor(MODERNBERT_LOCAL_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6209142784}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 18382848)


def test_encoder_attention_block_rope_backward_global_counts_every_pair():
    # 2 sequences of 128 tokens: the projections as above (5905580032) and all 128*128 pairs of a sequence,
    # 6 * 2*64*16 * 2*16384 = 402653184. Total 6308233216; the same bytes as the local scenario.
    f = floor(MODERNBERT_GLOBAL_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6308233216}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 18382848)


def test_encoder_attention_block_rope_backward_long_sequence():
    # One sequence of 8192 tokens: projections 3 * 2*8192*3072*1024 + 2 * 2*8192*1024*1024 = 188978561024. The local
    # window's 1052608 pairs times 6 * 2*64*16 = 12934447104 (total 201913008128); the global layer's 8192^2 pairs,
    # 824633720832 (total 1013612281856), three times the forward's attention.
    local = floor(MODERNBERT_LOCAL_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert local["flops_matrix_by_precision"] == {"matrix_bf16": 201913008128}
    full = floor(MODERNBERT_GLOBAL_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert full["flops_matrix_by_precision"] == {"matrix_bf16": 1013612281856}


BGE_M3_FFN = "pytorch/gemm/ffn_gelu_residual_layernorm/bf16_h1024_i4096_eps1em5"


def test_ffn_gelu_residual_layernorm_counts_the_up_and_down_products():
    # 128 tokens, hidden 1024, 4096 units: the up product 2*128*4096*1024 = 1073741824 and the down product as many;
    # the GELU, biases, residual and LayerNorm are epilogues. Total 2147483648. Bytes (G1): x and out 128*1024*2 each,
    # w_up and w_down 4096*1024*2 each, b_up 4096*2, b_down and the LayerNorm weight and bias 1024*2 each: 17315840.
    f = floor(BGE_M3_FFN, n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2147483648}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 17315840)
    assert f["bound"] == "memory"


def test_ffn_gelu_residual_layernorm_largest_case_is_compute_bound():
    # 64 sequences of 8192 tokens: 4*524288*1024*4096 = 8796093022208 FLOPs.
    f = floor(BGE_M3_FFN, n_tokens=524288)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 8796093022208}
    assert f["bound"] == "compute_matrix"


BGE_M3_FFN_BACKWARD = "pytorch/gemm/ffn_gelu_residual_layernorm_backward/bf16_h1024_i4096_eps1em5"


def test_ffn_gelu_residual_layernorm_backward_counts_both_products_again_and_four_gradients():
    # 128 tokens, hidden 1024, 4096 units. The up product again (the GELU's derivative needs the pre-activations) and
    # the down product again (the LayerNorm's gradient needs its input), 2*128*4096*1024 = 1073741824 each, then the
    # input and weight gradients of both products, four more: 6*1073741824 = 6442450944. Bytes (G1): inputs x and
    # grad_out 128*1024*2 each, w_up and w_down 4096*1024*2 each, b_up 4096*2, b_down and the LayerNorm weight and bias
    # 1024*2 each (17315840); outputs the gradients of x and of the six parameters (17053696): 34369536.
    f = floor(BGE_M3_FFN_BACKWARD, n_tokens=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6442450944}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 34369536)
    assert f["bound"] == "memory"


def test_ffn_gelu_residual_layernorm_backward_largest_case_is_three_forwards():
    # 64 sequences of 8192 tokens: 12*524288*1024*4096 = 26388279066624 FLOPs, three times the forward's.
    f = floor(BGE_M3_FFN_BACKWARD, n_tokens=524288)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 26388279066624}
    assert f["bound"] == "compute_matrix"


BGE_M3_ATTENTION_BACKWARD = "pytorch/attention/bert_attention_block_backward/bf16_h1024_q16_d64_eps1em5"


def test_bert_attention_block_backward_counts_recomputed_projections_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 1024, 16 heads of 64. The q, k and v projections recomputed, then
    # their input and weight gradients: 3 * 2*256*3072*1024 = 4831838208. The output projection recomputed (the
    # LayerNorm's gradient needs its input) and its two gradients: 3 * 2*256*1024*1024 = 1610612736. Every one of the
    # 128*128 pairs of a sequence (non-causal): QKᵀ and PV again and the four attention gradients, per head,
    # 6 * 2*64*16 * 2*16384 = 402653184. Total 6845104128. Bytes (G1): inputs hidden_states and grad_out 256*1024*2
    # each, the four weights 1024*1024*2 each, the four biases and the LayerNorm weight and bias 1024*2 each (9449472);
    # outputs the gradients of hidden_states and of the ten parameters (8925184): 18374656.
    f = floor(BGE_M3_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6845104128}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 18374656)


def test_bert_attention_block_backward_long_sequence():
    # One sequence of 8192 tokens: projections 12 * 2*8192*1024*1024 = 206158430208; all 8192^2 pairs, times
    # 6 * 2*64*16 = 824633720832 (three times the forward's attention). Total 1030792151040.
    f = floor(BGE_M3_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1030792151040}


DSV4_CSA_ATTENTION = "pytorch/attention/csa_attention_block/bf16_d4096_h64_hd512_q1024_o8x1024_w128_c4_k512"


def test_csa_attention_block_short_sequence_counts_window_and_selected_entries():
    # One sequence of 128 tokens (128 rows), hidden 4096, 64 heads of 512 sharing one key/value head, q_lora 1024, 8
    # head groups projected to 1024 each. q_a 2*128*1024*4096 = 1073741824, q_b 2*128*32768*1024 = 8589934592, kv
    # 2*128*512*4096 = 536870912, o_a 2*128*8192*4096 = 8589934592, o_b 2*128*4096*8192 = 8589934592. Every causal
    # local pair is inside the window of 128: 128*129/2 = 8256. The query at position t sees (t + 1) // 4 compressed
    # entries (fewer than 512): 0 for t = 0..2, then 4 queries each for 1..31 and 32 for t = 127, 4*496 + 32 = 2016.
    # QKᵀ and PV for the 10272 pairs of each of the 64 heads: 4*512*64*10272 = 1346371584. Total 28726788096. Bytes:
    # G2's count (the selections are an index tensor), hidden_states and out 128*4096*2 each and compressed_kv
    # 32*512*2, 2129920, plus the five projection weights every implementation reads whole, 2 * (1024*4096 +
    # 32768*1024 + 512*4096 + 8192*4096 + 4096*8192) = 213909504; the norm weights, the rotary tables and the sinks
    # count zero: 216039424.
    f = floor(DSV4_CSA_ATTENTION, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 28726788096}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 216039424)


def test_csa_attention_block_long_sequence_caps_the_selected_entries():
    # One sequence of 8192 tokens: projections 64 times the 128-token ones, 1752346656768. Window pairs: 8256 for the
    # first 128 queries and 128 for each of the other 8064, 1040448. Compressed entries: (t + 1) // 4 below 512 for
    # t < 2047, 4*(1 + ... + 511) = 523264, then 512 for each of the 6145 queries t = 2047..8191, 3146240; 3669504.
    # Attention 4*512*64*(1040448 + 3669504) = 617342828544. Total 2369689485312.
    f = floor(DSV4_CSA_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2369689485312}


DSV4_PRO_CSA_ATTENTION = "pytorch/attention/csa_attention_block/bf16_d7168_h128_hd512_q1536_o16x1024_w128_c4_k1024"


def test_csa_attention_block_pro_short_sequence():
    # DeepSeek-V4-Pro, one sequence of 128 tokens: hidden 7168, 128 heads of 512 sharing one key/value head, q_lora
    # 1536, 16 head groups projected to 1024 each. q_a 2*128*1536*7168 = 2818572288, q_b 2*128*65536*1536 =
    # 25769803776, kv 2*128*512*7168 = 939524096, o_a 2*128*16384*4096 = 17179869184, o_b 2*128*7168*16384 =
    # 30064771072. The same 8256 window pairs and 2016 compressed entries as DeepSeek-V4-Flash's 128 tokens (fewer
    # than 1024 per query): 4*512*128*10272 = 2692743168. Total 79465283584. Bytes: G2's count, hidden_states and
    # out 128*7168*2 each and compressed_kv 32*512*2, 3702784, plus the five projection weights, 2 * (1536*7168 +
    # 65536*1536 + 512*7168 + 16384*4096 + 7168*16384) = 599785472: 603488256.
    f = floor(DSV4_PRO_CSA_ATTENTION, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 79465283584}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 603488256)


def test_csa_attention_block_pro_long_sequence_caps_the_selected_entries_at_1024():
    # One sequence of 8192 tokens: projections 64 times the 128-token ones, 64 * 76772540416 = 4913442586624. Window
    # pairs 1040448, as for DeepSeek-V4-Flash. Compressed entries: (t + 1) // 4 below 1024 for t < 4095,
    # 4*(1 + ... + 1023) = 2095104, then 1024 for each of the 4097 queries t = 4095..8191, 4195328; 6290432.
    # Attention 4*512*128*(1040448 + 6290432) = 1921746206720. Total 6835188793344.
    f = floor(DSV4_PRO_CSA_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6835188793344}


DSV4_HCA_ATTENTION = "pytorch/attention/hca_attention_block/bf16_d4096_h64_hd512_q1024_o8x1024_w128_c128"


def test_hca_attention_block_short_sequence_counts_window_compressor_and_entries():
    # One sequence of 128 tokens (128 rows), hidden 4096, 64 heads of 512 sharing one key/value head, q_lora 1024, 8
    # head groups projected to 1024 each: q_a 1073741824, q_b 8589934592, kv 536870912, o_a 8589934592 and o_b
    # 8589934592, as for the CSA block (27380416512). The compressor's kv and gate projections of the one window's
    # 128 tokens: 2 * 2*128*512*4096 = 1073741824. Every causal local pair is inside the window of 128: 128*129/2 =
    # 8256; the one entry is seen only by the query at position 127 ((t + 1) // 128 = 1): 8257 pairs. QKᵀ and PV for
    # each of the 64 heads: 4*512*64*8257 = 1082261504. Total 29536419840. Bytes (G1): the inputs hidden_states
    # 128*4096*2, cos and sin 128*32*2 each, q_a 1024*4096*2, q_a_norm 1024*4, q_b 32768*1024*2, kv 512*4096*2,
    # kv_norm 512*4, o_a 8192*4096*2, o_b 4096*8192*2, sinks 64*4 (214980864), the compressor's kv and gate
    # 512*4096*2 each, position bias 128*512*4 and norm 512*4 (8652800), and out 128*4096*2: 224682240.
    f = floor(DSV4_HCA_ATTENTION, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 29536419840}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 224682240)


def test_hca_attention_block_counts_only_complete_windows_and_causal_entries():
    # 2 sequences of 300 tokens (600 rows): projections 2*600*(1024*4096 + 32768*1024 + 512*4096 + 8192*4096 +
    # 4096*8192) = 128345702400. Two complete windows per sequence (the last 44 tokens form no entry): the compressor
    # projects 2*256 tokens, 2 * 2*512*512*4096 = 4294967296. Window pairs 8256 + 172*128 = 30272 per sequence;
    # entries: (t + 1) // 128 is 1 for t = 127..254 (128 queries) and 2 for t = 255..299 (45 queries), 218. Attention
    # 4*512*64*2*(30272 + 218) = 7992770560. Total 140633440256.
    f = floor(DSV4_HCA_ATTENTION, batch=2, seq_len=300)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 140633440256}


def test_hca_attention_block_long_sequence():
    # One sequence of 8192 tokens: projections 64 times the 128-token ones, 1752346656768; the compressor over all
    # 8192 tokens, 2 * 2*8192*512*4096 = 68719476736. Window pairs 8256 + 8064*128 = 1040448; entries: queries
    # 128k + 127 .. 128k + 254 see k + 1 entries, 128*(0 + 1 + ... + 63) = 258048, and the last query t = 8191 sees
    # all 64: 258112. Attention 4*512*64*(1040448 + 258112) = 170204856320. Total 1991270989824.
    f = floor(DSV4_HCA_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1991270989824}


DSV4_PRO_HCA_ATTENTION = "pytorch/attention/hca_attention_block/bf16_d7168_h128_hd512_q1536_o16x1024_w128_c128"


def test_hca_attention_block_pro_short_sequence():
    # DeepSeek-V4-Pro, one sequence of 128 tokens: the projections of the Pro CSA block, 76772540416; the compressor's
    # kv and gate projections of the one window, 2 * 2*128*512*7168 = 1879048192; the 8257 pairs of DeepSeek-V4-Flash's
    # 128 tokens for each of the 128 heads, 4*512*128*8257 = 2164523008. Total 80816111616. Bytes (G1): hidden_states
    # 128*7168*2, cos and sin 128*32*2 each, q_a 1536*7168*2, q_a_norm 1536*4, q_b 65536*1536*2, kv 512*7168*2,
    # kv_norm 512*4, o_a 16384*4096*2, o_b 7168*16384*2, sinks 128*4 (601645568), the compressor's kv and gate
    # 512*7168*2 each, position bias 128*512*4 and norm 512*4 (14944256), and out 128*7168*2: 618424832.
    f = floor(DSV4_PRO_HCA_ATTENTION, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 80816111616}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 618424832)


def test_hca_attention_block_pro_long_sequence():
    # One sequence of 8192 tokens: projections 64 times the 128-token ones, 4913442586624; the compressor over all 8192
    # tokens, 2 * 2*8192*512*7168 = 120259084288; the 1040448 window pairs and 258112 entries of DeepSeek-V4-Flash's
    # 8192 tokens for each of the 128 heads, 4*512*128*1298560 = 340409712640. Total 5374111383552.
    f = floor(DSV4_PRO_HCA_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 5374111383552}


DSV4_SWA_ATTENTION = "pytorch/attention/swa_attention_block/bf16_d4096_h64_hd512_q1024_o8x1024_w128"


def test_swa_attention_block_short_sequence():
    # One sequence of 128 tokens: the projections of the CSA and HCA blocks, 27380416512; all 8256 causal pairs are
    # inside the window: 4*512*64*8256 = 1082130432. Total 28462546944. Bytes (G1): the HCA block's inputs without
    # the compressor's (214980864) and out (1048576): 216029440.
    f = floor(DSV4_SWA_ATTENTION, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 28462546944}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 216029440)


def test_swa_attention_block_long_sequence():
    # One sequence of 8192 tokens: projections 1752346656768; window pairs 1040448, times 4*512*64 = 136373600256.
    # Total 1888720257024.
    f = floor(DSV4_SWA_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1888720257024}


DSV4_CSA_ATTENTION_BACKWARD = (
    "pytorch/attention/csa_attention_block_backward/bf16_d4096_h64_hd512_q1024_o8x1024_w128_c4_k512")


def test_csa_attention_block_backward_counts_gradients_and_needed_forward_products():
    # One sequence of 128 tokens. The forward's products (test above): q_a 1073741824, q_b 8589934592, kv 536870912,
    # o_a 8589934592, o_b 8589934592. q_a, q_b and kv recomputed with input and weight gradients:
    # 3 * (1073741824 + 8589934592 + 536870912) = 30601641984; o_a recomputed (o_b's weight gradient needs its
    # output) with both gradients, 3 * 8589934592 = 25769803776; o_b's two gradients, not its forward,
    # 2 * 8589934592 = 17179869184. Attention over the forward's 10272 pairs, six products per pair and head (QKᵀ and
    # PV again, dP, dV, dQ, dK): 12*512*64*10272 = 4039114752. Total 77590429696. Bytes (G2, the selections are an
    # index tensor; the weights and the rotary tables count zero, outputs are counted whole): hidden_states, grad_out
    # and grad_hidden_states 128*4096*2 each, compressed_kv and its gradient 32*512*2 each, 3211264; the weight
    # gradients 1024*4096*2 + 1024*4 + 32768*1024*2 + 512*4096*2 + 512*4 + 2 * 8192*4096*2 + 64*4 = 213915904: G2's
    # count 217127168. Plus the five projection weights, which the input gradients need whole, 213909504 (CSA
    # forward test above): 431036672.
    f = floor(DSV4_CSA_ATTENTION_BACKWARD, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 77590429696}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 431036672)


def test_csa_attention_block_backward_long_sequence():
    # One sequence of 8192 tokens: the projections and their gradients 64 times the 128-token count,
    # 64 * (30601641984 + 25769803776 + 17179869184) = 4707284156416; the forward's 4709952 pairs, times
    # 12*512*64 = 1852028485632 (three times the forward's attention). Total 6559312642048.
    f = floor(DSV4_CSA_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6559312642048}


DSV4_PRO_CSA_ATTENTION_BACKWARD = (
    "pytorch/attention/csa_attention_block_backward/bf16_d7168_h128_hd512_q1536_o16x1024_w128_c4_k1024")


def test_csa_attention_block_backward_pro_short_sequence():
    # DeepSeek-V4-Pro, one sequence of 128 tokens. The forward's products (Pro CSA forward test above): q_a
    # 2818572288, q_b 25769803776, kv 939524096, o_a 17179869184, o_b 30064771072. q_a, q_b and kv recomputed with
    # input and weight gradients, 3 * 29527900160 = 88583700480; o_a recomputed with both gradients,
    # 3 * 17179869184 = 51539607552; o_b's two gradients, 2 * 30064771072 = 60129542144. Attention over the forward's
    # 10272 pairs, six products per pair and each of the 128 heads: 12*512*128*10272 = 8078229504. Total
    # 208331079680. Bytes (G2): hidden_states, grad_out and grad_hidden_states 128*7168*2 each, compressed_kv and its
    # gradient 32*512*2 each, 5570560; the weight gradients 1536*7168*2 + 1536*4 + 65536*1536*2 + 512*7168*2 + 512*4
    # + 16384*4096*2 + 7168*16384*2 + 128*4 = 599794176: G2's count 605364736. Plus the five projection weights,
    # 599785472 (Pro CSA forward test above): 1205150208.
    f = floor(DSV4_PRO_CSA_ATTENTION_BACKWARD, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 208331079680}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 1205150208)


def test_csa_attention_block_backward_pro_long_sequence():
    # One sequence of 8192 tokens: the projections and their gradients 64 times the 128-token count,
    # 64 * 200252850176 = 12816182411264; the Pro forward's 1040448 window pairs and 6290432 listed entries, times
    # 12*512*128 = 5765238620160 (three times the forward's attention). Total 18581421031424.
    f = floor(DSV4_PRO_CSA_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 18581421031424}


DSV4_HCA_ATTENTION_BACKWARD = (
    "pytorch/attention/hca_attention_block_backward/bf16_d4096_h64_hd512_q1024_o8x1024_w128_c128")


def test_hca_attention_block_backward_counts_gradients_compressor_and_needed_forward_products():
    # One sequence of 128 tokens. The projections of the CSA block's backward (test above): q_a, q_b and kv recomputed
    # with input and weight gradients, 30601641984; o_a recomputed with both gradients, 25769803776; o_b's two
    # gradients, 17179869184: 73551314944. The compressor's kv and gate projections of the one window's 128 tokens
    # recomputed (the pooling's backward needs both) with their input and weight gradients:
    # 6 * 2*128*512*4096 = 3221225472. Attention over the forward's 8257 pairs (8256 window pairs and the one entry
    # the last query sees), six products per pair and head: 12*512*64*8257 = 3246784512. Total 80019324928. Bytes
    # (G1): the inputs hidden_states and grad_out 128*4096*2 each, cos and sin 128*32*2 each, the block's weights
    # 214980608, sinks 64*4 and the compressor's 8652800; the outputs grad_hidden_states 128*4096*2 and the twelve
    # parameters' gradients (223633664): 448299520.
    f = floor(DSV4_HCA_ATTENTION_BACKWARD, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 80019324928}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 448299520)


def test_hca_attention_block_backward_counts_only_complete_windows_and_causal_entries():
    # 2 sequences of 300 tokens (600 rows): q_a, q_b and kv 3 * 2*600*39845888 = 143445196800, o_a
    # 3 * 2*600*8192*4096 = 120795955200, o_b 2 * 2*600*4096*8192 = 80530636800. The compressor's two projections of
    # the 2*256 tokens of complete windows, three products each: 6 * 2*512*512*4096 = 12884901888. The forward's
    # 30490 pairs per sequence (30272 window pairs and 218 entries): 12*512*64*2*30490 = 23978311680. Total
    # 381635002368.
    f = floor(DSV4_HCA_ATTENTION_BACKWARD, batch=2, seq_len=300)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 381635002368}


def test_hca_attention_block_backward_long_sequence():
    # One sequence of 8192 tokens: projections 64 times the 128-token ones, 4707284156416; the compressor over all
    # 8192 tokens, 6 * 2*8192*512*4096 = 206158430208; the forward's 1040448 window pairs and 258112 entries, times
    # 12*512*64 = 510614568960 (three times the forward's attention). Total 5424057155584.
    f = floor(DSV4_HCA_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 5424057155584}


DSV4_PRO_HCA_ATTENTION_BACKWARD = (
    "pytorch/attention/hca_attention_block_backward/bf16_d7168_h128_hd512_q1536_o16x1024_w128_c128")


def test_hca_attention_block_backward_pro_short_sequence():
    # DeepSeek-V4-Pro, one sequence of 128 tokens. The Pro forward's projections (test above): q_a 2818572288, q_b
    # 25769803776, kv 939524096, o_a 17179869184, o_b 30064771072. q_a, q_b and kv recomputed with input and weight
    # gradients, 3 * 29527900160 = 88583700480; o_a recomputed with both gradients, 3 * 17179869184 = 51539607552;
    # o_b's two gradients, 2 * 30064771072 = 60129542144. The compressor's kv and gate projections of the one window,
    # three products each: 6 * 2*128*512*7168 = 5637144576. The forward's 8257 pairs for each of the 128 heads, six
    # products per pair and head: 12*512*128*8257 = 6493569024. Total 212383563776. Bytes (G1): the Pro forward's
    # inputs (618424832, out excluded) and grad_out 128*7168*2; the outputs grad_hidden_states 128*7168*2 and the
    # twelve parameters' gradients (599794176 + 14944256): 1234998272.
    f = floor(DSV4_PRO_HCA_ATTENTION_BACKWARD, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 212383563776}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 1234998272)


def test_hca_attention_block_backward_pro_long_sequence():
    # One sequence of 8192 tokens: projections 64 times the 128-token ones, 12816182411264; the compressor over all
    # 8192 tokens, 6 * 2*8192*512*7168 = 360777252864; the 1040448 window pairs and 258112 entries for each of the
    # 128 heads, 12*512*128*1298560 = 1021229137920. Total 14198188802048.
    f = floor(DSV4_PRO_HCA_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 14198188802048}


DSV4_SWA_ATTENTION_BACKWARD = (
    "pytorch/attention/swa_attention_block_backward/bf16_d4096_h64_hd512_q1024_o8x1024_w128")


def test_swa_attention_block_backward_short_sequence():
    # One sequence of 128 tokens: the projections of the HCA block's backward, 73551314944; all 8256 causal pairs are
    # inside the window, six products per pair and head: 12*512*64*8256 = 3246391296. Total 76797706240. Bytes (G1):
    # the HCA backward's inputs and outputs without the compressor's parameters and their gradients (2 * 8652800):
    # 430993920.
    f = floor(DSV4_SWA_ATTENTION_BACKWARD, batch=1, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 76797706240}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 430993920)


def test_swa_attention_block_backward_long_sequence():
    # One sequence of 8192 tokens: projections 4707284156416; 1040448 window pairs, times 12*512*64 = 409120800768.
    # Total 5116404957184.
    f = floor(DSV4_SWA_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 5116404957184}


GPT_OSS_SLIDING_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_sinks_backward/bf16_h2880_q64_kv8_d64_w128")


def test_gqa_attention_block_sinks_backward_counts_recomputed_projections_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 2880, q 4096 and k, v 512 columns each, window 128. The q, k and v
    # projections recomputed, then their input and weight gradients: 3 * 2*256*5120*2880 = 22649241600. The output
    # projection's two gradients, not its forward: 2 * 2*256*4096*2880 = 12079595520. All 128*129/2 = 8256 causal
    # pairs of a sequence are inside the window; QKᵀ and PV again and the four attention gradients, per query head:
    # 6 * 2*64*64 * 2*8256 = 811597824. Total 35540434944. Bytes (G1): inputs hidden_states and grad_out 256*2880*2
    # each, cos and sin 128*32*2 each, q_proj and o_proj 4096*2880*2 each, k_proj and v_proj 512*2880*2 each, the
    # biases (4096 + 512 + 512 + 2880)*2 and sinks 64*2 (56065792); outputs the gradients of hidden_states and the
    # nine parameters (54574848): 110640640.
    f = floor(GPT_OSS_SLIDING_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 35540434944}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 110640640)


def test_gqa_attention_block_sinks_backward_long_sequence_counts_window_pairs():
    # One sequence of 8192 tokens: projections 3 * 2*8192*5120*2880 + 2 * 2*8192*4096*2880 = 1111322787840; the
    # 1040448 window pairs of the forward, times 6 * 2*64*64 = 51140100096 (three times the forward's attention).
    # Total 1162462887936.
    f = floor(GPT_OSS_SLIDING_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1162462887936}



GEMMA4_SLIDING_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_qkv_norm_backward/bf16_h5376_q32_kv16_d256_w1024")


def test_gqa_attention_block_qkv_norm_backward_counts_recomputed_projections_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 5376, q 8192 and k, v 4096 columns each, window 1024. The q, k and
    # v projections recomputed, then their input and weight gradients: 3 * 2*256*16384*5376 = 135291469824. The output
    # projection's two gradients, not its forward: 2 * 2*256*8192*5376 = 45097156608. All 128*129/2 = 8256 causal pairs
    # of a sequence are inside the window; QKᵀ and PV again and the four attention gradients, per query head:
    # 6 * 2*256*32 * 2*8256 = 1623195648. Total 182011822080. Bytes (G1): inputs hidden_states and grad_out
    # 256*5376*2 each, cos and sin 128*256*2 each, q_proj and o_proj 8192*5376*2 each, k_proj and v_proj 4096*5376*2
    # each, q_norm and k_norm 256*2 each (269878272); outputs the gradients of hidden_states and the six parameters
    # (266994688): 536872960.
    f = floor(GEMMA4_SLIDING_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 182011822080}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 536872960)


def test_gqa_attention_block_qkv_norm_backward_long_sequence_counts_window_pairs():
    # One sequence of 8192 tokens: projections 3 * 2*8192*16384*5376 + 2 * 2*8192*8192*5376 = 5772436045824; the
    # 7864832 window pairs of the forward, times 6 * 2*256*32 = 773144444928 (three times the forward's attention).
    # Total 6545580490752.
    f = floor(GEMMA4_SLIDING_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6545580490752}


GEMMA3N_SHARED_KV_SLIDING_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_q_norm_shared_kv_backward/bf16_h2048_q8_kv2_d256_w512")
GEMMA3N_SHARED_KV_FULL_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_q_norm_shared_kv_backward/bf16_h2048_q8_kv2_d256")


def test_gqa_attention_block_q_norm_shared_kv_backward_counts_query_projection_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 2048, q 2048 columns, no key or value projection. The q projection
    # recomputed, then its input and weight gradients: 3 * 2*256*2048*2048 = 6442450944. The output projection's two
    # gradients, not its forward: 2 * 2*256*2048*2048 = 4294967296. All 128*129/2 = 8256 causal pairs of a sequence
    # are inside the sliding scenario's window of 512; QKᵀ and PV again and the four attention gradients, per query
    # head: 6 * 2*256*8 * 2*8256 = 405798912. Total 11143217152. Bytes (G1): inputs hidden_states and grad_out
    # 256*2048*2 each, cos and sin 128*256*2 each, key_states and value_states 2*2*128*256*2 each, q_proj and o_proj
    # 2048*2048*2 each, q_norm 256*2 (19530240); outputs the gradients of hidden_states, the keys, the values and the
    # three parameters (18350592): 37880832. The full-attention scenario counts the same for sequences this short.
    for task in (GEMMA3N_SHARED_KV_SLIDING_ATTENTION_BACKWARD, GEMMA3N_SHARED_KV_FULL_ATTENTION_BACKWARD):
        f = floor(task, batch=2, seq_len=128)
        assert f["flops_matrix_by_precision"] == {"matrix_bf16": 11143217152}
        assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 37880832)


def test_gqa_attention_block_q_norm_shared_kv_backward_long_sequence_counts_window_or_causal_pairs():
    # One sequence of 8192 tokens: projections 5 * 2*8192*2048*2048 = 343597383680. The sliding scenario's
    # 512*513/2 + 7680*512 = 4063488 window pairs times 6 * 2*256*8 = 99864281088; the full scenario's 8192*8193/2 =
    # 33558528 causal pairs times the same, 824734384128.
    f = floor(GEMMA3N_SHARED_KV_SLIDING_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 443461664768}
    f = floor(GEMMA3N_SHARED_KV_FULL_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1168331767808}


GEMMA3_SLIDING_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_qk_offset_norm_backward/bf16_h5376_q32_kv16_d128_qpas168_w1024")
GEMMA3_GLOBAL_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_qk_offset_norm_backward/bf16_h5376_q32_kv16_d128_qpas168_linear8")


def test_gqa_attention_block_qk_offset_norm_backward_counts_recomputed_projections_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 5376, q 4096 and k, v 2048 columns each. The q, k and v projections
    # recomputed, then their input and weight gradients: 3 * 2*256*8192*5376 = 67645734912. The output projection's two
    # gradients, not its forward: 2 * 2*256*4096*5376 = 22548578304. All 128*129/2 = 8256 causal pairs of a sequence
    # are inside the sliding scenario's window; QKᵀ and PV again and the four attention gradients, per query head:
    # 6 * 2*128*32 * 2*8256 = 811597824. Total 91005911040. Bytes (G1): inputs hidden_states and grad_out 256*5376*2
    # each, cos and sin 128*128*2 each, q_proj and o_proj 4096*5376*2 each, k_proj and v_proj 2048*5376*2 each, q_norm
    # and k_norm 128*2 each (137691648); outputs the gradients of hidden_states and the six parameters (134873600):
    # 272565248. The global scenario counts the same for sequences this short.
    for task in (GEMMA3_SLIDING_ATTENTION_BACKWARD, GEMMA3_GLOBAL_ATTENTION_BACKWARD):
        f = floor(task, batch=2, seq_len=128)
        assert f["flops_matrix_by_precision"] == {"matrix_bf16": 91005911040}
        assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 272565248)


def test_gqa_attention_block_qk_offset_norm_backward_long_sequence_counts_window_or_causal_pairs():
    # One sequence of 8192 tokens: projections 3 * 2*8192*8192*5376 + 2 * 2*8192*4096*5376 = 2886218022912. Sliding:
    # the 7864832 window pairs of the forward, times 6 * 2*128*32 = 386572222464 (three times the forward's
    # attention); total 3272790245376. Global: 8192*8193/2 = 33558528 causal pairs, times 6 * 2*128*32 =
    # 1649468768256; total 4535686791168.
    f = floor(GEMMA3_SLIDING_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 3272790245376}
    f = floor(GEMMA3_GLOBAL_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4535686791168}


GEMMA4_FULL_ATTENTION_BACKWARD = (
    "pytorch/attention/gqa_attention_block_qkv_norm_k_eq_v_backward/bf16_h5376_q32_kv4_d512")


def test_gqa_attention_block_qkv_norm_k_eq_v_backward_counts_no_value_projection():
    # 2 sequences of 128 tokens (256 rows), hidden 5376, q 16384 and k 2048 columns, no value projection. The q and k
    # projections recomputed, then their input and weight gradients: 3 * 2*256*18432*5376 = 152202903552. The output
    # projection's two gradients, not its forward: 2 * 2*256*16384*5376 = 90194313216. Causal pairs 128*129/2 = 8256
    # per sequence; QKᵀ and PV again and the four attention gradients, per query head: 6 * 2*512*32 * 2*8256 =
    # 3246391296. Total 245643608064. Bytes (G1): inputs hidden_states and grad_out 256*5376*2 each, cos and sin
    # 128*512*2 each, q_proj and o_proj 16384*5376*2 each, k_proj 2048*5376*2, q_norm and k_norm 512*2 each
    # (380110848); outputs the gradients of hidden_states and the five parameters (377096192): 757207040.
    f = floor(GEMMA4_FULL_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 245643608064}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 757207040)


def test_gqa_attention_block_qkv_norm_k_eq_v_backward_long_sequence():
    # One sequence of 8192 tokens: projections 3 * 2*8192*18432*5376 + 2 * 2*8192*16384*5376 = 7756710936576; causal
    # pairs 8192*8193/2 = 33558528, times 6 * 2*512*32 = 6597875073024 (three times the forward's attention). Total
    # 14354586009600.
    f = floor(GEMMA4_FULL_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 14354586009600}


DSA_INDEXER = "pytorch/attention/dsa_indexer/bf16_d7168_q1536_h64_hd128_rope64_top2048"


def test_dsa_indexer_short_sequences_have_a_fixed_output():
    # With seq_len <= index_topk (2048) every query keeps all its keys: the output is 0 .. seq_len - 1 in every row
    # whatever the inputs, so no product is needed and only the int32 output is written, 3*1000*1000*4 bytes.
    f = floor(DSA_INDEXER, batch=3, seq_len=1000)
    assert f["flops_matrix_by_precision"] == {}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 12000000)


def test_dsa_indexer_counts_the_queries_past_index_topk():
    # 2 sequences of 2050 tokens: the key projection for all 4100 tokens 2*4100*128*7168 = 7523532800; queries
    # (1536 -> 64*128) and head weights (7168 -> 64) only for the 2 queries per sequence at positions 2048 and 2049,
    # 2*4*8192*1536 = 100663296 and 2*4*64*7168 = 3670016; q . k for 64 heads of 128 over their 2049 + 2050 causal
    # keys, 2*128*64*2*4099 = 134316032. Total 7762182144. Bytes: hidden_states 2*2050*7168*2 = 58777600, the
    # q_resid rows of the 4 scored queries 4*1536*2 = 12288, cos and sin 2*2050*64*2 = 524800, wq_b 8192*1536*2 =
    # 25165824, wk 128*7168*2 = 1835008, k_norm weight and bias 2*128*2 = 512, weights_proj 64*7168*2 = 917504, and
    # the output 2*2050*2048*4 = 33587200: 120820736.
    f = floor(DSA_INDEXER, batch=2, seq_len=2050)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 7762182144}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 120820736)


def test_dsa_indexer_long_sequence():
    # One sequence of 8192 tokens: keys 2*8192*128*7168 = 15032385536; queries and head weights for the 6144
    # queries past 2048, 2*6144*8192*1536 = 154618822656 and 2*6144*64*7168 = 5637144576; their causal pairs
    # 8192*8193/2 - 2048*2049/2 = 31460352, times 2*128*64 = 515446407168. Total 690734759936.
    f = floor(DSA_INDEXER, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 690734759936}


MISTRAL_LARGE4_INDEXER = "pytorch/attention/dsa_indexer_softmax_scaling/bf16_d6144_h32_hd128_rope64_top2048"


def test_dsa_indexer_softmax_scaling_short_sequences_have_a_fixed_output():
    # seq_len <= index_topk (2048): every row is 0 .. seq_len - 1, so only the int32 output is written, 3*1000*1000*4.
    f = floor(MISTRAL_LARGE4_INDEXER, batch=3, seq_len=1000)
    assert f["flops_matrix_by_precision"] == {}
    assert f["bytes_min"] == 12000000


def test_dsa_indexer_softmax_scaling_projects_the_scored_queries_from_the_hidden_states():
    # 2 sequences of 2050 tokens: the key projection for all 4100 tokens 2*4100*128*6144 = 6448742400; the queries
    # (6144 -> 32*128, from the LayerNorm of the hidden states) and head weights (6144 -> 32) only for the 4 queries at
    # positions 2048 and 2049, 2*4*4096*6144 = 201326592 and 2*4*32*6144 = 1572864; q . k for 32 heads of 128 over
    # their 2049 + 2050 causal keys per sequence, 2*128*32*2*4099 = 67158016. Total 6718799872.
    f = floor(MISTRAL_LARGE4_INDEXER, batch=2, seq_len=2050)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6718799872}


def test_dsa_indexer_softmax_scaling_long_sequence():
    # One sequence of 8192 tokens: keys 2*8192*128*6144 = 12884901888; queries and head weights for the 6144 queries
    # past 2048, 2*6144*4096*6144 = 309237645312 and 2*6144*32*6144 = 2415919104; their causal pairs
    # 8192*8193/2 - 2048*2049/2 = 31460352, times 2*128*32 = 257723203584. Total 582261669888.
    f = floor(MISTRAL_LARGE4_INDEXER, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 582261669888}


MISTRAL_LARGE4_INDEXER_NOPE = "pytorch/attention/dsa_indexer_softmax_scaling_nope/bf16_d6144_h32_hd128_top2048"


def test_dsa_indexer_softmax_scaling_nope_counts_the_rope_layers_products():
    # The NoPE layers' indexer has the same products as the RoPE layers' (the rotation is vector work): 6718799872 at
    # 2 x 2050, as in test_dsa_indexer_softmax_scaling_projects_the_scored_queries_from_the_hidden_states.
    f = floor(MISTRAL_LARGE4_INDEXER_NOPE, batch=2, seq_len=2050)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 6718799872}


DSV4_CSA_COMPRESSOR = "pytorch/attention/csa_compressor_indexer/bf16_d4096_hd512_c4_q1024_ih64x128_rope64_k512"


def test_csa_compressor_indexer_short_sequences_count_the_compressor_only():
    # 2 sequences of 129 tokens: 32 entries each, and no query sees more than index_topk (512) of them, so the
    # selections are fixed and the indexer needs no product. The main compressor projects the second halves (Cb, 512
    # columns) of the 128 pooled tokens and the first halves (Ca) of the 124 tokens before the last window, kv and
    # gate: 2 * 2*(2*(128 + 124))*512*4096 = 4227858432. Bytes: the generic count (inputs hidden_states 2*129*4096*2,
    # q_residual 2*129*1024*2, cos and sin 129*32*2 each, kv_proj and gate_proj 1024*4096*2 each, position_bias
    # 4*1024*4, kv_norm 512*4, the indexer's kv_proj and gate_proj 256*4096*2 each, position_bias 4*256*4, kv_norm
    # 128*4, q_b_proj 8192*1024*2 and weights_proj 64*4096*2; outputs 2*32*512*2 and 2*129*32*8: 41086080) less what
    # need not be read: all of q_residual (528384), the cos and sin rows of positions that are not 4w (97 rows of 64
    # bytes each, 12416), the indexer's weights (21500416) and the hidden_states row past the last entry (16384):
    # 19028480.
    f = floor(DSV4_CSA_COMPRESSOR, batch=2, seq_len=129)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4227858432}
    assert f["bytes_min"] == 19028480


def test_csa_compressor_indexer_counts_the_queries_past_index_topk():
    # One sequence of 2056 tokens: 514 entries; the queries t = 2051..2055 see 513, 513, 513, 513 and 514 entries
    # (2566 pairs). Main compressor 2 * 2*4108*512*4096 = 34460401664 (Cb of 2056 tokens, Ca of 2052); the indexer's
    # compressor 2 * 2*4108*128*4096 = 8615100416; queries (1024 -> 64*128) and head weights (4096 -> 64) of the 5
    # scored queries, 2*5*8192*1024 = 83886080 and 2*5*64*4096 = 2621440; q . k, 2*128*64*2566 = 42041344.
    # Total 43204050944.
    f = floor(DSV4_CSA_COMPRESSOR, batch=1, seq_len=2056)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 43204050944}


def test_csa_compressor_indexer_long_sequence():
    # One sequence of 8192 tokens: 2048 entries. Main compressor 2 * 2*16380*512*4096 = 137405399040, the indexer's
    # compressor 2 * 2*16380*128*4096 = 34351349760, queries and head weights of the 6141 queries t = 2051..8191,
    # 2*6141*8192*1024 = 103028883456 and 2*6141*64*4096 = 3219652608, and their visible entries, the sum of
    # (t + 1) // 4 = 7861248, times 2*128*64 = 128798687232. Total 406803972096.
    f = floor(DSV4_CSA_COMPRESSOR, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 406803972096}


QWEN3_ATTENTION_BACKWARD = "pytorch/attention/gqa_attention_block_qk_norm_backward/bf16_h2048_q32_kv4_d128"


def test_gqa_attention_block_qk_norm_backward_counts_recomputed_projections_and_attention():
    # 2 sequences of 128 tokens (256 rows), hidden 2048, q 4096 and k, v 512 columns each. The q, k and v projections
    # recomputed, then their input and weight gradients: 3 * 2*256*5120*2048 = 16106127360. The output projection's
    # two gradients, not its forward: 2 * 2*256*4096*2048 = 8589934592. Causal pairs 128*129/2 = 8256 per sequence;
    # QKᵀ and PV again and the four attention gradients, per query head: 6 * 2*128*32 * 2*8256 = 811597824.
    # Total 25507659776. Bytes (G1): inputs hidden_states and grad_out 256*2048*2 each, cos and sin 128*128*2 each,
    # q_proj and o_proj 4096*2048*2 each, k_proj and v_proj 512*2048*2 each, q_norm and k_norm 128*2 each
    # (39911936); outputs the gradients of hidden_states and the six parameters (38797824): 78709760.
    f = floor(QWEN3_ATTENTION_BACKWARD, batch=2, seq_len=128)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 25507659776}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 78709760)


def test_gqa_attention_block_qk_norm_backward_long_sequence():
    # One sequence of 8192 tokens: projections 3 * 2*8192*5120*2048 + 2 * 2*8192*4096*2048 = 790273982464; causal
    # pairs 8192*8193/2 = 33558528, times 6 * 2*128*32 = 1649468768256 (three times the forward's attention).
    # Total 2439742750720.
    f = floor(QWEN3_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2439742750720}


MLA_ATTENTION_BLOCK = "pytorch/attention/mla_attention_block/bf16_d7168_h128_q1536_kv512_nope128_rope64_v128"


def test_mla_attention_block_counts_projections_and_expanded_causal_attention():
    # 2 sequences of 4 tokens (8 rows): q_a 2*8*1536*7168 = 176160768, q_b 2*8*24576*1536 = 603979776, kv_a
    # 2*8*576*7168 = 66060288, o_proj 2*8*7168*16384 = 1879048192. kv_b_proj expands keys and values per token,
    # 2*8*128*(128 + 128)*512 = 268435456; 2 * 10 causal pairs * 128 heads * 2*(192 + 128) = 1638400 (the absorbed
    # form costs the same per token and 2*(576 + 512) per pair and head). Total 2995322880.
    # Bytes (G1): hidden_states and out 8*7168*2 each, cos and sin 4*64*2 each, the weights 2 * (1536*7168 + 1536 +
    # 24576*1536 + 576*7168 + 512 + 32768*512 + 7168*16384): 374445056.
    f = floor(MLA_ATTENTION_BLOCK, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2995322880}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 374445056)


def test_mla_attention_block_long_sequence():
    # One sequence of 8192 tokens: per token 2*(1536*7168 + 24576*1536 + 576*7168 + 7168*16384 + 32768*512) =
    # 374210560 FLOPs, 3065532907520 in all; 8192*8193/2 = 33558528 pairs * 128 heads * 640 = 2749114613760.
    f = floor(MLA_ATTENTION_BLOCK, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 5814647521280}


SPARSE_MLA_ATTENTION_BLOCK = (
    "pytorch/attention/sparse_mla_attention_block/bf16_d7168_h128_q1536_kv512_nope128_rope64_v128_top2048")


def test_sparse_mla_attention_block_short_sequences_attend_every_causal_key():
    # Below index_topk (2048) every query attends all its causal keys: the same count as mla_attention_block at
    # 2 sequences of 4 tokens, 2995322880. Bytes: G2's count (topk_indices is an index input), hidden_states and out
    # 8*7168*2 each, 229376, plus the projection weights every implementation reads whole, 2 * (1536*7168 +
    # 24576*1536 + 576*7168 + 32768*512 + 7168*16384) = 374210560; the norm weights, the rotary tables and the
    # indices count zero: 374439936 (mla_attention_block's 374445056 less the norm weights and the rotary tables).
    f = floor(SPARSE_MLA_ATTENTION_BLOCK, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2995322880}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 374439936)


def test_sparse_mla_attention_block_counts_selected_keys():
    # 2 sequences of 2049 tokens (4098 queries). Per query q_a, q_b and o_proj, 2*(1536*7168 + 24576*1536 +
    # 7168*16384) = 332398592, 1362169430016 in all. The first 2048 tokens of each sequence (4096) are keys every
    # correct implementation needs: kv_a 2*4096*576*7168 = 33822867456 and kv_b_proj's expansion
    # 2*4096*128*(128 + 128)*512 = 137438953472. Pairs: 2048*2049/2 + 2048 (the query at 2048 attends its 2048
    # listed keys) = 2100224 per sequence, 4200448 in all, times 128 heads * 2*(192 + 128) = 344100700160.
    # Total 1877531951104.
    f = floor(SPARSE_MLA_ATTENTION_BLOCK, batch=2, seq_len=2049)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1877531951104}


def test_sparse_mla_attention_block_long_sequence():
    # One sequence of 8192 tokens: per query 332398592 FLOPs, 2723009265664 in all; kv_a and the expansion for the
    # first 2048 tokens, 2048*2*(576*7168 + 128*256*512) = 85630910464; pairs 2048*2049/2 + 6144*2048 = 14681088
    # (instead of the 33558528 causal pairs of mla_attention_block), times 128 * 640 = 1202674728960.
    # Total 4011314905088.
    f = floor(SPARSE_MLA_ATTENTION_BLOCK, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4011314905088}


MLA_ATTENTION_BLOCK_BACKWARD = (
    "pytorch/attention/mla_attention_block_backward/bf16_d7168_h128_q1536_kv512_nope128_rope64_v128")


def test_mla_attention_block_backward_counts_gradients_and_needed_forward_products():
    # 2 sequences of 4 tokens (8 rows). q_a, q_b and kv_a recomputed, each with input and weight gradients:
    # 3 * 2*8*(1536*7168 + 24576*1536 + 576*7168) = 2538602496. o_proj's two gradients, not its forward:
    # 2 * 2*8*7168*16384 = 3758096384. Keys and values expanded per token with both gradients:
    # 3 * 2*8*128*(128 + 128)*512 = 805306368. Per causal pair (2 * 10) and head, scores and the q and k gradients
    # 3*192, the value product and the P and value gradients 3*128: 2 * 20*128*960 = 4915200. Total 7106920448.
    # Bytes (G1): hidden_states and grad_out 8*7168*2 each, cos and sin 4*64*2 each, the seven weights
    # 374214656 (as in the forward), and their gradients and grad_hidden_states again: 748774400.
    f = floor(MLA_ATTENTION_BLOCK_BACKWARD, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 7106920448}
    assert (f["bytes_rule"], f["bytes_min"]) == ("G1", 748774400)


def test_mla_attention_block_backward_long_sequence():
    # One sequence of 8192 tokens: per token 2 * (3*(1536*7168 + 24576*1536 + 576*7168) + 2*7168*16384 +
    # 3*128*256*512) = 887750656 FLOPs, 7272453373952 in all; 33558528 pairs * 128 heads * 1920 = 8247343841280.
    f = floor(MLA_ATTENTION_BLOCK_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 15519797215232}


MISTRAL_LARGE4_ATTENTION = (
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling/bf16_d6144_h64_kv512_nope64_rope64_v128_top2048")


def test_sparse_mla_attention_block_softmax_scaling_projects_the_query_directly():
    # 2 sequences of 4 tokens (8 rows), every causal key attended. q_proj 2*8*8192*6144 = 805306368 and o_proj
    # 2*8*6144*8192 = 805306368 (no query LoRA); kv_a for the 8 tokens 2*8*576*6144 = 56623104; keys: the per-token
    # expansion 8*64*64*512 = 16777216 plus 2*10 causal pairs * 64 heads * min(64 + 64, 512 + 64) = 163840; values
    # 8*64*128*512 = 33554432 plus 20*64*min(128, 512) = 163840; 2 FLOPs per MAC: 101318656. Total 1768554496.
    # Bytes: G2's count, hidden_states and out 8*6144*2 each, 196608, plus q_proj, kv_a, kv_b and o_proj whole,
    # 2 * (8192*6144 + 576*6144 + 12288*512 + 6144*8192) = 220987392: 221184000.
    f = floor(MISTRAL_LARGE4_ATTENTION, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1768554496}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 221184000)


def test_sparse_mla_attention_block_softmax_scaling_long_sequence():
    # One sequence of 8192 tokens: q_proj and o_proj 2 * 2*8192*8192*6144 = 1649267441664; kv_a and the expansion for
    # the first 2048 tokens 2*2048*576*6144 = 14495514624 and 2*(2048*64*64*512 + 2048*64*128*512) = 25769803776;
    # pairs 2048*2049/2 + 6144*2048 = 14681088, times 2*64*(128 + 128) = 481069891584. Total 2170602651648.
    f = floor(MISTRAL_LARGE4_ATTENTION, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2170602651648}


MISTRAL_LARGE4_ATTENTION_NOPE = (
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_nope/bf16_d6144_h64_kv512_nope128_v128_top2048")


MISTRAL_LARGE4_ATTENTION_NOPE_SHARED_KV = (
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_nope_shared_kv/bf16_d6144_h64_kv512_nope128_v128_top2048")


def test_sparse_mla_attention_block_softmax_scaling_nope_has_no_rotary_part():
    # 2 sequences of 4 tokens (8 rows): q_proj 2*8*8192*6144 = 805306368 and o_proj the same; kv_a (512 wide, no rotary
    # part) 2*8*512*6144 = 50331648; keys 8*64*128*512 + 20 causal pairs * 64 heads * min(128, 512) = 33718272 and
    # values the same, 2 FLOPs per MAC: 134873088. Total 1795817472. Bytes: G2's count, hidden_states and out
    # 196608, plus q_proj, kv_a, kv_b and o_proj whole, 2 * (8192*6144 + 512*6144 + 16384*512 + 6144*8192) =
    # 224395264: 224591872.
    f = floor(MISTRAL_LARGE4_ATTENTION_NOPE, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1795817472}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 224591872)


def test_sparse_mla_attention_block_softmax_scaling_nope_shared_kv_has_no_kv_a_projection():
    # The same case with the latent an input: no kv_a, 1795817472 - 50331648 = 1745485824. Bytes: G2's count,
    # hidden_states and out 196608 and kv_latent 8*512*2, 204800, plus q_proj, kv_b and o_proj whole,
    # 2 * (8192*6144 + 16384*512 + 6144*8192) = 218103808: 218308608.
    f = floor(MISTRAL_LARGE4_ATTENTION_NOPE_SHARED_KV, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 1745485824}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 218308608)


SPARSE_MLA_ATTENTION_BLOCK_BACKWARD = (
    "pytorch/attention/sparse_mla_attention_block_backward/bf16_d7168_h128_q1536_kv512_nope128_rope64_v128_top2048")


def test_sparse_mla_attention_block_backward_short_sequences_attend_every_causal_key():
    # Below index_topk (2048) every query attends all its causal keys and every token is a key some query attends:
    # the same count as mla_attention_block_backward at 2 sequences of 4 tokens, 7106920448. Bytes (G2, topk_indices
    # is an index input): hidden_states, grad_out and grad_hidden_states 8*7168*2 each, 344064, and the seven weight
    # gradients 374214656 (outputs are counted whole): G2's count 374558720. Plus the projection weights, which the
    # input gradients need whole, 374210560 (forward test above); the norm weights, the rotary tables and the indices
    # count zero: 748769280.
    f = floor(SPARSE_MLA_ATTENTION_BLOCK_BACKWARD, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 7106920448}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 748769280)


def test_sparse_mla_attention_block_backward_counts_selected_keys():
    # 2 sequences of 2049 tokens (4098 queries). q_a and q_b recomputed with input and weight gradients,
    # 3 * 2*4098*(1536*7168 + 24576*1536) = 1198880980992; o_proj's two gradients 2 * 2*4098*7168*16384 =
    # 1925084872704. For the first 2048 tokens of each sequence (4096): kv_a with its gradients
    # 3 * 2*4096*576*7168 = 101468602368, the key and value expansion with its gradients
    # 3 * 2*4096*128*(128 + 128)*512 = 412316860416. Pairs 2 * (2048*2049/2 + 2048) = 4200448, times 128 heads *
    # 2*3*(192 + 128) = 1032302100480. Total 4670053416960.
    f = floor(SPARSE_MLA_ATTENTION_BLOCK_BACKWARD, batch=2, seq_len=2049)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4670053416960}


def test_sparse_mla_attention_block_backward_long_sequence():
    # One sequence of 8192 tokens: per query 2 * (3*(1536*7168 + 24576*1536) + 2*7168*16384) = 762314752 FLOPs,
    # 6244882448384 in all; kv_a and the expansion with their gradients for the first 2048 tokens,
    # 2048 * 6 * (576*7168 + 128*256*512) = 256892731392; pairs 2048*2049/2 + 6144*2048 = 14681088 (instead of the
    # 33558528 causal pairs of mla_attention_block_backward), times 128 * 1920 = 3608024186880. Total 10109799366656.
    f = floor(SPARSE_MLA_ATTENTION_BLOCK_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 10109799366656}


MISTRAL_LARGE4_ATTENTION_BACKWARD = (
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_backward/"
    "bf16_d6144_h64_kv512_nope64_rope64_v128_top2048")


def test_sparse_mla_attention_block_softmax_scaling_backward_counts_gradients_and_needed_forward_products():
    # 2 sequences of 4 tokens (8 rows), every causal key attended. q_proj recomputed with its input and weight
    # gradients, 3 * 2*8*8192*6144 = 2415919104, and o_proj's two gradients, 2 * 2*8*6144*8192 = 1610612736 (no query
    # LoRA). kv_a with its gradients for the 8 tokens, 3 * 2*8*576*6144 = 169869312; the key and value expansion with
    # its gradients, 3 * 2*8*64*(64 + 128)*512 = 301989888; per causal pair (2 * 10) and head, the scores and the q and
    # k gradients 3*128 and the value product and the P and value gradients 3*128 MACs: 2 * 20*64*768 = 1966080.
    # Total 4500357120. Bytes (G2, topk_indices is an index input): hidden_states, grad_out and grad_hidden_states
    # 8*6144*2 each, 294912, the seven parameter gradients 2 * (8192*6144 + 64 + 64 + 576*6144 + 512 + 12288*512
    # + 6144*8192) = 220988672 and the rotary tables' gradients 2 * 2*4*64 = 1024 (outputs are counted whole); the
    # parameters, the rotary tables and the indices count zero.
    f = floor(MISTRAL_LARGE4_ATTENTION_BACKWARD, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4500357120}
    # Plus q_proj, kv_a, kv_b and o_proj whole, 220987392 (forward test above): 442272000.
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 442272000)


def test_sparse_mla_attention_block_softmax_scaling_backward_counts_selected_keys():
    # 2 sequences of 2049 tokens (4098 queries): q_proj and o_proj with their gradients 2*4098*(3*8192*6144 +
    # 2*6144*8192) = 2062590935040; kv_a and the expansion with their gradients for the first 2048 tokens of each
    # sequence (4096), 4096 * 6 * (576*6144 + 64*192*512) = 241591910400; pairs 2 * (2048*2049/2 + 2048) = 4200448,
    # times 64 heads * 2*3*(128 + 128) = 412920840192. Total 2717103685632.
    f = floor(MISTRAL_LARGE4_ATTENTION_BACKWARD, batch=2, seq_len=2049)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 2717103685632}


def test_sparse_mla_attention_block_softmax_scaling_backward_long_sequence():
    # One sequence of 8192 tokens: per query 2 * (3*8192*6144 + 2*6144*8192) = 503316480 FLOPs, 4123168604160 in all;
    # kv_a and the expansion with their gradients for the first 2048 tokens, 2048 * 6 * (576*6144 + 64*192*512) =
    # 120795955200; pairs 2048*2049/2 + 6144*2048 = 14681088, times 64 * 1536 = 1443209674752. Total 5687174234112.
    f = floor(MISTRAL_LARGE4_ATTENTION_BACKWARD, batch=1, seq_len=8192)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 5687174234112}


MISTRAL_LARGE4_ATTENTION_NOPE_BACKWARD = (
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_nope_backward/"
    "bf16_d6144_h64_kv512_nope128_v128_top2048")


def test_sparse_mla_attention_block_softmax_scaling_nope_backward_has_no_rotary_part():
    # 2 sequences of 4 tokens (8 rows): q_proj and o_proj with their gradients as on the RoPE layers, 4026531840; kv_a
    # (512 wide, no rotary part) with its gradients 3 * 2*8*512*6144 = 150994944; the key and value expansion with its
    # gradients 3 * 2*8*64*(128 + 128)*512 = 402653184; 2 * 20 causal pairs * 64 heads * 3*(128 + 128) = 1966080.
    # Total 4582146048. Bytes (G2): hidden_states, grad_out and grad_hidden_states 294912 and the seven parameter
    # gradients 2 * (8192*6144 + 64 + 64 + 512*6144 + 512 + 16384*512 + 6144*8192) = 224396544: G2's count 224691456.
    # Plus q_proj, kv_a, kv_b and o_proj whole, 224395264 (NoPE forward test above): 449086720.
    f = floor(MISTRAL_LARGE4_ATTENTION_NOPE_BACKWARD, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4582146048}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 449086720)


MISTRAL_LARGE4_ATTENTION_NOPE_SHARED_KV_BACKWARD = (
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_nope_shared_kv_backward/"
    "bf16_d6144_h64_kv512_nope128_v128_top2048")


def test_sparse_mla_attention_block_softmax_scaling_nope_shared_kv_backward_has_no_kv_a_projection():
    # The same case with the latent an input: no kv_a, 4582146048 - 150994944 = 4431151104; the latent's gradient is
    # the expansion's input gradient. Bytes (G2): hidden_states, grad_out and grad_hidden_states 294912, kv_latent and
    # grad_kv_latent 8*512*2 each, 16384, and the five parameter gradients 2 * (8192*6144 + 64 + 64 + 16384*512 +
    # 6144*8192) = 218104064: G2's count 218415360. Plus q_proj, kv_b and o_proj whole, 218103808: 436519168.
    f = floor(MISTRAL_LARGE4_ATTENTION_NOPE_SHARED_KV_BACKWARD, batch=2, seq_len=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 4431151104}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 436519168)


def test_fused_bmm_rope_kv_cache():
    # 4 tokens, 128 q heads: q_nope [128, 4, 128] times w_kᵀ [128 -> 512] per head, fp8 after the
    # in-kernel quantization: 2*128*4*512*128 = 67108864. Bytes: the G2 count (q_nope 128*4*128*2,
    # q_pe 4*128*64*2, k_nope 4*512*2, k_pe 4*64*2, q_out 4*128*576*2, k_pe_out 4*64*2 = 791552), plus
    # the operands and writes G2 leaves out: w_k 128*512*128, its scale 4, one 576*2 cache row per token.
    f = floor("triton/kv_cache/fused_bmm_rope_kv_cache/fp8w_bf16_h128_nope128_lora512_rope64", n_tokens=4)
    assert f["flops_matrix_by_precision"] == {"matrix_fp8": 67108864}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 791552 + 128 * 512 * 128 + 4 + 4 * 576 * 2)


def test_gather_kv_b_proj_reads_only_the_gathered_rows():
    # 10 gathered rows of 512 + 64 latent: projection 2*10*4096*512 = 41943040, bf16 latents against
    # fp8 weights (charged at the fp8 peak). Bytes: 10 rows
    # of k_buffer (576*2 each, not the 262144-block pool), kv_indices 10*4, the fp8 weight 4096*512,
    # its scales 32*4*4, k_prefix 10*16*192*2 and v_prefix 10*16*128*2; per-request offsets are not
    # needed. 2211624.
    f = floor("triton/kv_cache/gather_kv_b_proj/bf16kv_fp8w_h16_nope128_v128_lora512_rope64_b16", total_kv=10)
    assert f["flops_matrix_by_precision"] == {"matrix_fp8": 41943040}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 2211624)


def test_grouped_gemm_counts_one_groups_weights():
    # m = 4 rows, k 1408, n 2048: 2*4*2048*1408 = 23068672. Bytes: one group's rhs slice 1408*2048*2,
    # lhs 4*1408*2, out 4*2048*2; group_sizes is not needed in full. 5794816.
    f = floor("triton/gemm/grouped_gemm/bf16_g64_k1408_n2048", m=4)
    assert f["flops_matrix_by_precision"] == {"matrix_bf16": 23068672}
    assert (f["bytes_rule"], f["bytes_min"]) == ("operator", 5794816)
