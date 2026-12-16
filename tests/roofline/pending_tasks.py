"""AKA-Census tasks the roofline tests use that have not landed on main yet.

A test of one of these tasks skips while the task is absent from the checkout. Every other task a test names must
exist, so a renamed or removed task of main fails its tests instead of skipping them. Remove an ID once its task
lands.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.task_contract import TASK_FILE

ROOT = Path(__file__).resolve().parents[2]

PENDING_TASKS = frozenset({
    "pytorch/attention/bert_attention_block/bf16_h1024_q16_d64_eps1em5",
    "pytorch/attention/bert_attention_block_backward/bf16_h1024_q16_d64_eps1em5",
    "pytorch/attention/csa_attention_block/bf16_d4096_h64_hd512_q1024_o8x1024_w128_c4_k512",
    "pytorch/attention/csa_attention_block/bf16_d7168_h128_hd512_q1536_o16x1024_w128_c4_k1024",
    "pytorch/attention/csa_attention_block_backward/bf16_d4096_h64_hd512_q1024_o8x1024_w128_c4_k512",
    "pytorch/attention/csa_attention_block_backward/bf16_d7168_h128_hd512_q1536_o16x1024_w128_c4_k1024",
    "pytorch/attention/csa_compressor_indexer/bf16_d4096_hd512_c4_q1024_ih64x128_rope64_k512",
    "pytorch/attention/dsa_indexer/bf16_d7168_q1536_h64_hd128_rope64_top2048",
    "pytorch/attention/dsa_indexer_softmax_scaling/bf16_d6144_h32_hd128_rope64_top2048",
    "pytorch/attention/dsa_indexer_softmax_scaling_nope/bf16_d6144_h32_hd128_top2048",
    "pytorch/attention/encoder_attention_block_rope/bf16_h1024_q16_d64",
    "pytorch/attention/encoder_attention_block_rope/bf16_h1024_q16_d64_w64",
    "pytorch/attention/encoder_attention_block_rope_backward/bf16_h1024_q16_d64",
    "pytorch/attention/encoder_attention_block_rope_backward/bf16_h1024_q16_d64_w64",
    "pytorch/attention/gqa_attention_block/bf16_h4096_q32_kv8_d128_llama3rope8",
    "pytorch/attention/gqa_attention_block_backward/bf16_h4096_q32_kv8_d128_llama3rope8",
    "pytorch/attention/gqa_attention_block_partial_rope_vscale/bf16_h4096_q64_kv4_d192_v128_r64",
    "pytorch/attention/gqa_attention_block_partial_rope_vscale_backward/bf16_h4096_q64_kv4_d192_v128_r64",
    "pytorch/attention/gqa_attention_block_q_norm_shared_kv/bf16_h2048_q8_kv2_d256",
    "pytorch/attention/gqa_attention_block_q_norm_shared_kv/bf16_h2048_q8_kv2_d256_w512",
    "pytorch/attention/gqa_attention_block_q_norm_shared_kv_backward/bf16_h2048_q8_kv2_d256",
    "pytorch/attention/gqa_attention_block_q_norm_shared_kv_backward/bf16_h2048_q8_kv2_d256_w512",
    "pytorch/attention/gqa_attention_block_qk_full_norm_partial_rope/bf16_h3072_q48_kv8_d128_r64_theta5m",
    "pytorch/attention/gqa_attention_block_qk_full_norm_partial_rope_backward/bf16_h3072_q48_kv8_d128_r64_theta5m",
    "pytorch/attention/gqa_attention_block_qk_norm/bf16_h2048_q32_kv4_d128",
    "pytorch/attention/gqa_attention_block_qk_norm_backward/bf16_h2048_q32_kv4_d128",
    "pytorch/attention/gqa_attention_block_qk_norm_qkv_bias_partial_rope/bf16_h5120_q96_kv8_d128_r64",
    "pytorch/attention/gqa_attention_block_qk_norm_qkv_bias_partial_rope_backward/bf16_h5120_q96_kv8_d128_r64",
    "pytorch/attention/gqa_attention_block_qk_offset_norm/bf16_h5376_q32_kv16_d128_qpas168_linear8",
    "pytorch/attention/gqa_attention_block_qk_offset_norm/bf16_h5376_q32_kv16_d128_qpas168_w1024",
    "pytorch/attention/gqa_attention_block_qk_offset_norm_backward/bf16_h5376_q32_kv16_d128_qpas168_linear8",
    "pytorch/attention/gqa_attention_block_qk_offset_norm_backward/bf16_h5376_q32_kv16_d128_qpas168_w1024",
    "pytorch/attention/gqa_attention_block_qkv_norm/bf16_h2048_q8_kv2_d256",
    "pytorch/attention/gqa_attention_block_qkv_norm/bf16_h5376_q32_kv16_d256_w1024",
    "pytorch/attention/gqa_attention_block_qkv_norm_backward/bf16_h5376_q32_kv16_d256_w1024",
    "pytorch/attention/gqa_attention_block_qkv_norm_bidirectional/bf16_h512_q4_kv1_d512",
    "pytorch/attention/gqa_attention_block_qkv_norm_bidirectional/bf16_h512_q4_kv2_d256_w512",
    "pytorch/attention/gqa_attention_block_qkv_norm_bidirectional_backward/bf16_h512_q4_kv1_d512",
    "pytorch/attention/gqa_attention_block_qkv_norm_bidirectional_backward/bf16_h512_q4_kv2_d256_w512",
    "pytorch/attention/gqa_attention_block_qkv_norm_k_eq_v/bf16_h5376_q32_kv4_d512",
    "pytorch/attention/gqa_attention_block_qkv_norm_k_eq_v_backward/bf16_h5376_q32_kv4_d512",
    "pytorch/attention/gqa_attention_block_sinks/bf16_h2880_q64_kv8_d64_w128",
    "pytorch/attention/gqa_attention_block_sinks_backward/bf16_h2880_q64_kv8_d64_w128",
    "pytorch/attention/gqa_attention_block_sinks_partial_rope_vscale/bf16_h4096_q64_kv8_d192_v128_r64_w129",
    "pytorch/attention/gqa_attention_block_sinks_partial_rope_vscale_backward/bf16_h4096_q64_kv8_d192_v128_r64_w129",
    "pytorch/attention/hca_attention_block/bf16_d4096_h64_hd512_q1024_o8x1024_w128_c128",
    "pytorch/attention/hca_attention_block/bf16_d7168_h128_hd512_q1536_o16x1024_w128_c128",
    "pytorch/attention/hca_attention_block_backward/bf16_d4096_h64_hd512_q1024_o8x1024_w128_c128",
    "pytorch/attention/hca_attention_block_backward/bf16_d7168_h128_hd512_q1536_o16x1024_w128_c128",
    "pytorch/attention/mla_attention_block/bf16_d7168_h128_q1536_kv512_nope128_rope64_v128",
    "pytorch/attention/mla_attention_block_backward/bf16_d7168_h128_q1536_kv512_nope128_rope64_v128",
    "pytorch/attention/sparse_mla_attention_block/bf16_d7168_h128_q1536_kv512_nope128_rope64_v128_top2048",
    "pytorch/attention/sparse_mla_attention_block_backward/bf16_d7168_h128_q1536_kv512_nope128_rope64_v128_top2048",
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling/bf16_d6144_h64_kv512_nope64_rope64_v128_top2048",
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_backward/bf16_d6144_h64_kv512_nope64_rope64_v128_top2048",
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_nope/bf16_d6144_h64_kv512_nope128_v128_top2048",
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_nope_backward/bf16_d6144_h64_kv512_nope128_v128_top2048",
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_nope_shared_kv/bf16_d6144_h64_kv512_nope128_v128_top2048",
    "pytorch/attention/sparse_mla_attention_block_softmax_scaling_nope_shared_kv_backward/bf16_d6144_h64_kv512_nope128_v128_top2048",
    "pytorch/attention/swa_attention_block/bf16_d4096_h64_hd512_q1024_o8x1024_w128",
    "pytorch/attention/swa_attention_block_backward/bf16_d4096_h64_hd512_q1024_o8x1024_w128",
    "pytorch/gemm/ff_a16w16_ungated/bf16_h4096_i21504_relu2",
    "pytorch/gemm/ff_a16w16_ungated_backward/bf16_h4096_i21504_relu2",
    "pytorch/gemm/ffn_gelu_residual_layernorm/bf16_h1024_i4096_eps1em5",
    "pytorch/gemm/ffn_gelu_residual_layernorm_backward/bf16_h1024_i4096_eps1em5",
    "pytorch/normalization/rms_norm_offset_weight/bf16_h5376",
    "pytorch/normalization/rms_norm_offset_weight_backward/bf16_h5376",
    "pytorch/other/altup_correct/bf16_h2048_altup4_clip120",
    "pytorch/other/altup_correct_backward/bf16_h2048_altup4_clip120",
    "pytorch/other/altup_predict/bf16_h2048_altup4_clip120",
    "pytorch/other/altup_predict_backward/bf16_h2048_altup4_clip120",
    "pytorch/other/laurel_block/bf16_h2048_r64",
    "pytorch/other/laurel_block_backward/bf16_h2048_r64",
    "pytorch/other/mhc_pre/bf16_h4096_hc4_sinkhorn20",
    "pytorch/other/mhc_pre_backward/bf16_h4096_hc4_sinkhorn20",
    "pytorch/state_space/gated_deltanet/bf16_d2048_hk16_hv32_dk128_dv128_w4",
    "pytorch/state_space/gated_deltanet_backward/bf16_d2048_hk16_hv32_dk128_dv128_w4",
    "pytorch/state_space/kimi_delta_attention/bf16_d2304_h32_k128_v128_w4",
    "pytorch/state_space/kimi_delta_attention_backward/bf16_d2304_h32_k128_v128_w4",
    "pytorch/state_space/kimi_delta_attention_safe_gate/bf16_d4096_h64_k128_v128_w4",
    "pytorch/state_space/kimi_delta_attention_safe_gate_backward/bf16_d4096_h64_k128_v128_w4",
    "pytorch/state_space/mamba2_mixer/bf16_d4096_h128_p64_g8_n128_w4",
    "pytorch/state_space/mamba2_mixer_backward/bf16_d4096_h128_p64_g8_n128_w4",
    "pytorch/state_space/mamba_mixer_bcdt_norm/bf16_d2560_i5120_n16_r160_w4",
    "pytorch/state_space/mamba_mixer_bcdt_norm_backward/bf16_d2560_i5120_n16_r160_w4",
})


def task_file(task_id: str) -> Path:
    """The task's task.yaml; skips the calling test while a pending task is absent."""
    path = ROOT / "tasks" / task_id / TASK_FILE
    if task_id in PENDING_TASKS and not path.exists():
        pytest.skip(f"{task_id} has not landed yet")
    return path


def landed(expected: dict) -> dict:
    """``expected`` without the pending tasks that are absent from the checkout."""
    return {task_id: value for task_id, value in expected.items()
            if task_id not in PENDING_TASKS or (ROOT / "tasks" / task_id / TASK_FILE).exists()}
