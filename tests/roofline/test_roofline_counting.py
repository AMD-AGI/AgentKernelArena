"""Hand-computed byte and FLOP counts of the roofline floor models (CPU only)."""
from __future__ import annotations

import itertools
import random

import pytest

from src.roofline.arch import Peaks, load_peaks
from src.roofline.bytes_model import generic_bytes
from src.roofline.dtypes import BYTES_PER_ELEMENT, matrix_peak_key, tensor_bytes
from src.roofline.interface import CaseShapes, Tensor
from src.roofline.operators import model_for
from src.roofline.operators.attention import causal_pairs, window_pairs
from src.roofline.operators.conv import Conv, conv_flops, in_bounds_taps, stride_and_padding
from src.task_contract import DTYPES, case_symbols, evaluate_dimension


def tensor(name, shape, dtype="bfloat16", direction="input", role="activation", expressions=None, mutable=False,
           empty_id=None):
    expressions = tuple(expressions) if expressions is not None else tuple(shape)
    return Tensor(name, direction, role if direction == "input" else "output", dtype, tuple(shape), expressions,
                  mutable, empty_id=empty_id)


def expert(name, shape, **kwargs):
    """A per-expert weight: declared with num_experts as its first axis, as every MoE task declares it."""
    return tensor(name, shape, role="weight", expressions=("num_experts", *shape[1:]), **kwargs)


def shapes(operator, symbols, tensors, scalars=None, description=""):
    return CaseShapes("synthetic/" + operator, "case", operator, "test", dict(symbols), dict(symbols),
                      tuple(tensors), dict(scalars or {}), description)


def test_every_contract_dtype_has_a_storage_size():
    assert set(BYTES_PER_ELEMENT) == set(DTYPES)
    assert tensor_bytes((3, 5), "bfloat16") == 30
    assert tensor_bytes((4,), "float4_e2m1fn_x2") == 4


@pytest.mark.parametrize("bits,integer,key", [
    (4, False, "matrix_fp4"), (8, False, "matrix_fp8"), (8, True, "matrix_int8"),
    (16, False, "matrix_bf16"), (32, False, "matrix_fp32"), (64, False, "matrix_fp64"),
])
def test_matrix_peak_key_follows_the_operand_width(bits, integer, key):
    assert matrix_peak_key(bits, integer=integer) == key


def test_case_symbols_resolve_const_var_and_derived_axes():
    interface = {"axes": {"m": {"kind": "var"}, "n": {"kind": "const", "value": 7168}},
                 "derived_axes": {"half": "n // 2", "rows": "(m + 31) // 32 * 32"}}
    symbols = case_symbols(interface, {"m": 33})
    assert symbols == {"m": 33, "n": 7168, "half": 3584, "rows": 64}
    assert evaluate_dimension("ceil_div(m, 16) * 16", symbols) == 48


def test_g1_counts_every_input_and_output_once():
    # silu_and_mul, 4096 tokens of width 2 x 4096 in, 4096 out, bf16.
    case = shapes("silu_and_mul", {"n_tokens": 4096},
                  [tensor("x", (4096, 8192)), tensor("out", (4096, 4096), direction="output")])
    counted = generic_bytes(case)
    assert (counted.rule, counted.bytes) == ("G1", 100663296)
    assert counted.bytes / 8000e9 * 1e6 == pytest.approx(12.582912)


def test_g1_matches_tracelens_gemm_bytes():
    # TraceLens GEMM.bytes_func(4096, 4096, 2048, False, 2, 2, 2, 2) == 67108864.
    case = shapes("gemm_a16w16", {"m": 4096, "n": 4096, "k": 2048},
                  [tensor("a", (4096, 2048)), tensor("b", (4096, 2048), role="weight"),
                   tensor("out", (4096, 4096), direction="output")])
    assert generic_bytes(case).bytes == 67108864


def test_gemm_counts_one_product_over_its_upper_case_axes():
    # The language-model head of Qwen3-VL-8B at the inventory point: C[4093, 151936] = A[4093, 4096] Bᵀ.
    case = shapes("gemm", {"M": 4093, "N": 151936, "K": 4096},
                  [tensor("A", (4093, 4096)), tensor("B", (151936, 4096), role="weight"),
                   tensor("C", (4093, 151936), direction="output")])
    estimate = model_for("gemm").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 151936 * 4096}
    assert estimate.notes == []
    # float16 operands (the FlashInfer Trace GEMMs) use the fp16 peak.
    case = shapes("gemm", {"M": 8, "N": 16, "K": 64},
                  [tensor("A", (8, 64), dtype="float16"), tensor("B", (16, 64), dtype="float16", role="weight")])
    assert model_for("gemm").estimate(case).flops_matrix == {"matrix_fp16": 2 * 8 * 16 * 64}


def test_gemm_backward_counts_the_input_and_weight_gradients_only():
    # The backward of Llama 3.1 8B's language-model head at the inventory point: grad_A = grad_C B and
    # grad_B = grad_Cᵀ A, each 2 x 4093 x 128256 x 4096 FLOPs; the forward product is not needed.
    symbols = {"M": 4093, "N": 128256, "K": 4096}
    case = shapes("gemm_backward", symbols, [
        tensor("A", (4093, 4096)), tensor("B", (128256, 4096), role="weight"), tensor("grad_C", (4093, 128256)),
        tensor("grad_A", (4093, 4096), direction="output"), tensor("grad_B", (128256, 4096), direction="output")])
    estimate = model_for("gemm_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 2 * 4093 * 128256 * 4096}
    assert estimate.notes == []
    # Rule G1: every input read once and every output written once.
    assert generic_bytes(case).bytes == 2 * (2 * 4093 * 4096 + 2 * 128256 * 4096 + 4093 * 128256)


def test_g2_drops_weight_state_index_and_mutable_tensors():
    case = shapes("paged", {}, [
        tensor("q", (10,)), tensor("cache", (1000,), role="state", mutable=True),
        tensor("table", (50,), dtype="int32", role="index"), tensor("w", (300,), role="weight"),
        tensor("meta", (4,), dtype="int32", role="metadata"), tensor("out", (10,), direction="output")])
    counted = generic_bytes(case)
    assert counted.rule == "G2"
    assert counted.bytes == 20 + 16 + 20


def test_rounded_up_inputs_are_excluded_but_outputs_are_not():
    case = shapes("gemm_afp4wfp4", {"m": 33, "k": 64}, [
        tensor("a_scales", (64, 2), dtype="uint8", expressions=("(m + 31) // 32 * 32", "k // 32")),
        tensor("out", (64,), direction="output", expressions=("max(m, 64)",))])
    counted = generic_bytes(case)
    assert counted.bytes == 128
    assert counted.notes == ["padded_input_excluded:a_scales"]


def test_packed_fp4_operands_use_the_fp4_peak():
    case = shapes("gemm_afp4wfp4", {"m": 16, "n": 32, "k": 64}, [
        tensor("a", (16, 32), dtype="uint8", expressions=("m", "k // 2")),
        tensor("w", (32, 32), dtype="uint8", role="weight", expressions=("n", "k // 2")),
        tensor("out", (16, 32), direction="output")])
    estimate = model_for("gemm_afp4wfp4").estimate(case)
    assert estimate.flops_matrix == {"matrix_fp4": 2 * 16 * 32 * 64}
    assert estimate.notes == []


def test_a16wfp4_is_charged_at_fp4_because_the_operator_quantizes_its_activations():
    case = shapes("gemm_a16wfp4", {"m": 8, "n": 16, "k": 64}, [
        tensor("x", (8, 64)), tensor("w", (16, 32), dtype="uint8", role="weight", expressions=("n", "k // 2")),
        tensor("out", (8, 16), direction="output")])
    estimate = model_for("gemm_a16wfp4").estimate(case)
    assert estimate.flops_matrix == {"matrix_fp4": 2 * 8 * 16 * 64}
    assert estimate.notes == []


def test_mixed_precision_gemm_is_charged_at_its_lowest_precision_operand_and_flagged():
    # bfloat16 activations against fp8 weights: charged at the fp8 peak, the faster one.
    case = shapes("gemm_a16w8_blockscale", {"m": 8, "n": 16, "k": 64}, [
        tensor("x", (8, 64)), tensor("w", (16, 64), dtype="float8_e4m3fn", role="weight"),
        tensor("out", (8, 16), direction="output")])
    estimate = model_for("gemm_a16w8_blockscale").estimate(case)
    assert estimate.flops_matrix == {"matrix_fp8": 2 * 8 * 16 * 64}
    assert estimate.notes == ["precision_substitution_sensitive"]
    # fp8 activations against packed fp4 weights: charged at the fp4 peak.
    case = shapes("gemm_a8wfp4", {"m": 8, "n": 16, "k": 64}, [
        tensor("a", (8, 64), dtype="float8_e4m3fn"),
        tensor("w", (16, 32), dtype="uint8", role="weight", expressions=("n", "k // 2"))])
    assert model_for("gemm_a8wfp4").estimate(case).flops_matrix == {"matrix_fp4": 2 * 8 * 16 * 64}
    # float16 operands use the fp16 peak, bfloat16 ones the bf16 peak.
    assert matrix_peak_key(16, half=True) == "matrix_fp16" and matrix_peak_key(16) == "matrix_bf16"


def test_mixed_cast_gemm_is_charged_in_the_dtype_the_operator_casts_to():
    # out = cast(a) @ cast(b): both operands are cast to the output dtype before the product.
    def key(a_dtype, b_dtype, out_dtype):
        case = shapes("gemm_mixed_cast", {"m": 8, "n": 16, "k": 64}, [
            tensor("a", (8, 64), dtype=a_dtype), tensor("b", (64, 16), dtype=b_dtype, role="weight"),
            tensor("out", (8, 16), dtype=out_dtype, direction="output")])
        estimate = model_for("gemm_mixed_cast").estimate(case)
        assert sum(estimate.flops_matrix.values()) == 2 * 8 * 16 * 64
        return list(estimate.flops_matrix)
    assert key("float32", "float16", "float16") == ["matrix_fp16"]   # the AKA task: a is rounded to float16
    assert key("float16", "float32", "float16") == ["matrix_fp16"]
    assert key("float16", "bfloat16", "bfloat16") == ["matrix_bf16"]
    # Cast up: defined as a float32 product, but charged in the first operand's narrower dtype, as
    # TraceLens's aten::mm does; the float32 peak is not a proven bound.
    assert key("float16", "float32", "float32") == ["matrix_fp16"]
    assert key("float32", "float32", "float32") == ["matrix_fp32"]


def test_tensors_are_counted_at_their_declared_widths():
    # a float32, b and out float16: 8*64*4 + 64*16*2 + 8*16*2 bytes, not three float32 tensors.
    case = shapes("gemm_mixed_cast", {"m": 8, "n": 16, "k": 64}, [
        tensor("a", (8, 64), dtype="float32"), tensor("b", (64, 16), dtype="float16", role="weight"),
        tensor("out", (8, 16), dtype="float16", direction="output")])
    assert generic_bytes(case).bytes == 8 * 64 * 4 + 64 * 16 * 2 + 8 * 16 * 2


def test_two_precision_fused_gemm_charges_each_product_separately():
    symbols = {"m": 4, "n_fp8": 8, "n_bf16": 16, "k": 32}
    case = shapes("fused_gemm_a8w8_blockscale_a16w16", symbols, [
        tensor("x_fp8", (4, 32), dtype="float8_e4m3fn"), tensor("w_fp8", (8, 32), dtype="float8_e4m3fn"),
        tensor("x_bf16", (4, 32)), tensor("w_bf16", (16, 32))])
    estimate = model_for("fused_gemm_a8w8_blockscale_a16w16").estimate(case)
    assert estimate.flops_matrix == {"matrix_fp8": 2 * 4 * 8 * 32, "matrix_bf16": 2 * 4 * 16 * 32}


def test_b2b_gemm_counts_the_cheaper_association():
    # (A Bᵀ) C: 4 * rows * keys * d. A (Bᵀ C) with Bᵀ C kept as two float16 parts (rounded to one it
    # fails the evaluator): 2 * keys * d^2 + 2 * (2 * rows * d^2).
    symbols = {"n_rows": 4096, "n_keys": 4096, "head_dim": 64}
    case = shapes("b2b_gemm", symbols, [tensor("a", (4096, 64), dtype="float16"),
                                        tensor("b", (4096, 64), dtype="float16")])
    flops = model_for("b2b_gemm").estimate(case).flops_matrix["matrix_fp16"]
    assert flops == 2 * 4096 * 64 * 64 + 4 * 4096 * 64 * 64 < 4 * 4096 * 4096 * 64


def test_avgpool_after_linear_counts_pooled_weights():
    # Pooling 16 outputs of a linear map is a linear map with pooled weights: 2 * 16 * 512 * 8192 FLOPs
    # instead of 2 * 16 * 8192 * 8192. A kernel can choose the order per case, so it is counted everywhere.
    symbols = {"batch": 16, "in_features": 8192, "out_features": 8192, "pool_size": 16, "pooled_features": 512}
    case = shapes("matmul_avgpool_gelu_scale_max", symbols,
                  [tensor("x", (16, 8192), dtype="float32"), tensor("weight", (8192, 8192), dtype="float32")])
    estimate = model_for("matmul_avgpool_gelu_scale_max").estimate(case)
    assert estimate.flops_matrix == {"matrix_fp32": 2 * 16 * 512 * 8192}
    assert "pooled_weight_shortcut_counted" in estimate.notes


def test_causal_and_window_pair_counts_match_brute_force():
    for length, window in itertools.product((1, 2, 7, 64), (0, 1, 5, 63, 100)):
        brute = sum(1 for i in range(length) for j in range(length) if i - window <= j <= i)
        assert window_pairs(length, window) == brute
        assert causal_pairs(length) == sum(i + 1 for i in range(length))


def test_varlen_attention_bound_never_exceeds_any_split():
    rng = random.Random(0)
    tokens, batch = 1000, 7
    case = shapes("flash_attention_fwd", {"n_tokens": tokens, "batch": batch, "n_heads": 1, "head_dim": 1},
                  [tensor("q", (tokens, 1, 1)), tensor("k", (tokens, 1, 1))])
    bound = model_for("flash_attention_fwd").estimate(case).flops_matrix["matrix_bf16"] // 4
    for _ in range(200):
        cuts = sorted(rng.sample(range(1, tokens), batch - 1))
        lengths = [b - a for a, b in zip([0, *cuts], [*cuts, tokens])]
        assert bound <= sum(causal_pairs(n) for n in lengths)


def test_attention_backward_counts_five_products_per_pair():
    symbols = {"batch": 2, "seqlen": 128, "n_heads": 4, "n_kv_heads": 4, "head_dim": 64}
    case = shapes("flash_attention_bwd", symbols, [tensor("q", (2, 128, 4, 64)), tensor("do", (2, 128, 4, 64))])
    flops = model_for("flash_attention_bwd").estimate(case).flops_matrix["matrix_bf16"]
    assert flops == 5 * 2 * 64 * 4 * 2 * causal_pairs(128)


def _classical_conv_taps(extent, kernel, stride, padding):
    out = (extent + 2 * padding - kernel) // stride + 1
    return out, sum(1 for o in range(out) for t in range(kernel) if 0 <= o * stride + t - padding < extent)


def test_conv_counts_exactly_the_taps_inside_the_input():
    # NHWC, weight [out, 9, in]: a 3x3 kernel; stride and padding follow from the extents.
    for extent, (stride, padding) in itertools.product((5, 16, 31), ((1, 1), (1, 0), (2, 1))):
        out, taps = _classical_conv_taps(extent, 3, stride, padding)
        assert in_bounds_taps(extent, out, 3, stride, padding) == taps
        chosen = stride_and_padding(extent, out, 3)
        least = in_bounds_taps(extent, out, 3, *chosen)
        assert least <= taps  # several geometries can fit a small extent: the cheapest is counted
        if extent > 5:
            assert chosen == (stride, padding)
        symbols = {"batch": 2, "in_channels": 3, "out_channels": 4, "height": extent, "width": extent}
        case = shapes("conv2d", symbols, [
            tensor("x", (2, extent, extent, 3), dtype="float32",
                   expressions=("batch", "height", "width", "in_channels")),
            tensor("weight", (4, 9, 3), dtype="float32", expressions=("out_channels", 9, "in_channels")),
            tensor("out", (2, out, out, 4), dtype="float32", direction="output",
                   expressions=("batch", "out_height", "out_width", "out_channels"))])
        flops, notes = conv_flops(case, Conv("batch", "in_channels", "out_channels", "x", "weight", "out",
                                             ("height", "width")))
        assert notes == []
        assert flops == 2 * 2 * 4 * 3 * least * least
        assert flops <= 2 * 2 * 4 * 3 * taps * taps <= 2 * 2 * 4 * 3 * (out * 3) ** 2


def test_conv_with_an_unknown_weight_layout_keeps_the_one_tap_bound():
    for extent, kernel, stride in itertools.product((5, 16, 31), (1, 3, 5, 7), (1, 2, 3)):
        for padding in range(kernel // 2 + 1):
            out, taps = _classical_conv_taps(extent, kernel, stride, padding)
            if out < 1:
                continue
            case = shapes("conv2d", {"batch": 2, "in_channels": 3, "out_channels": 4},
                          [tensor("x", (2, 3, extent, extent)), tensor("weight", (4, 3 * kernel * kernel)),
                           tensor("out", (2, 4, out, out), direction="output")])
            flops, notes = conv_flops(case, Conv("batch", "in_channels", "out_channels", "x", "weight", "out"))
            assert notes == ["kernel_geometry_undeclared_one_tap_counted"]
            assert flops <= 2 * 2 * 4 * 3 * taps * taps


def test_valid_conv_with_declared_kernel_counts_every_tap():
    symbols = {"batch": 1, "in_channels": 8, "out_channels": 16, "height": 34, "width": 34, "kernel_size": 3}
    case = shapes("conv2d", symbols, [tensor("x", (1, 8, 34, 34), dtype="float32"),
                                      tensor("weight", (16, 8, 3, 3), dtype="float32")])
    flops, notes = conv_flops(case, Conv("batch", "in_channels", "out_channels", "x", "weight", "out",
                                         ("height", "width")))
    assert flops == 2 * 1 * 16 * 8 * (32 * 32) * 9
    assert notes == []


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_16_bit_3x3_stride_1_conv_counts_winograd_f4x3_multiplies(dtype):
    # Same padding, 32 x 64 outputs: F(4, 3) needs 6 multiplies per 4 outputs on each axis, 48 x 96 in all
    # per (out, in) channel pair, against (3*32 - 2) x (3*64 - 2) in-bounds direct taps.
    symbols = {"batch": 2, "in_channels": 8, "out_channels": 16, "height": 32, "width": 64}
    def conv(dtype, stride_two=False):
        out_h, out_w = (16, 32) if stride_two else (32, 64)
        case = shapes("conv2d", symbols, [
            tensor("x", (2, 32, 64, 8), dtype=dtype, expressions=("batch", "height", "width", "in_channels")),
            tensor("weight", (16, 9, 8), dtype=dtype, expressions=("out_channels", 9, "in_channels")),
            tensor("out", (2, out_h, out_w, 16), dtype=dtype, direction="output",
                   expressions=("batch", "out_height", "out_width", "out_channels"))])
        return conv_flops(case, Conv("batch", "in_channels", "out_channels", "x", "weight", "out",
                                     ("height", "width")))
    flops, notes = conv(dtype)
    assert flops == 2 * 2 * 16 * 8 * 48 * 96 < 2 * 2 * 16 * 8 * (3 * 32 - 2) * (3 * 64 - 2)
    assert notes == ["winograd_f4x3_counted: 16-bit 3x3 stride-1"]
    # float32 operands and stride-2 axes keep the direct count.
    assert conv("float32") == (2 * 2 * 16 * 8 * (3 * 32 - 2) * (3 * 64 - 2), [])
    assert conv(dtype, stride_two=True)[1] == []


def test_winograd_domain_weights_count_36_products_per_4x4_tile():
    # weight [36, out, in]: the operator is the batched product over the 36 tile elements.
    symbols = {"batch": 2, "in_channels": 8, "out_channels": 16, "height": 32, "width": 64}
    case = shapes("conv2d", symbols, [
        tensor("x", (2, 32, 64, 8), expressions=("batch", "height", "width", "in_channels")),
        tensor("weight", (36, 16, 8), expressions=(36, "out_channels", "in_channels")),
        tensor("out", (2, 32, 64, 16), direction="output",
               expressions=("batch", "height", "width", "out_channels"))])
    flops, notes = conv_flops(case, Conv("batch", "in_channels", "out_channels", "x", "weight", "out",
                                         ("height", "width")))
    tiles = 2 * (32 // 4) * (64 // 4)
    assert flops == 2 * 36 * tiles * 8 * 16
    assert notes == ["winograd_f4x3_domain_weights"]


def test_conv_geometry_of_every_task_matches_its_description():
    """The weight-layout table is hand-written; each task's description must state the same geometry."""
    from pathlib import Path
    from src.roofline.interface import case_shapes, performance_cases
    from src.roofline.operators.conv import SPECS, WEIGHT_LAYOUTS
    from src.task_contract import TASK_FILE, load_task_contract
    tasks = Path(__file__).resolve().parents[2] / "tasks"
    checked = 0
    for task_file in sorted(tasks.glob(f"*/convolution/*/*/{TASK_FILE}")):
        task_id = task_file.parent.relative_to(tasks).as_posix()
        contract = load_task_contract(task_file, task_id=task_id)
        case = case_shapes(contract, performance_cases(contract)[-1])
        spec = SPECS[case.operator]
        _flops, notes = conv_flops(case, spec)
        assert "kernel_geometry_undeclared_one_tap_counted" not in notes, task_id
        if "kernel_size" in case.symbols:
            continue
        kernel, _winograd = WEIGHT_LAYOUTS[tuple(str(e) for e in case.tensor(spec.weight).expressions)]
        description = " ".join(contract.raw["description"].split())
        assert "x".join([str(kernel)] * len(spec.spatial)) in description, task_id
        output = case.tensor(spec.output)
        outs = [extent for extent, expression in zip(output.shape, output.expressions)
                if str(expression) not in (spec.batch, spec.out_channels)]
        strides = {stride_and_padding(case.symbols[axis], out, kernel)[0] for axis, out in zip(spec.spatial, outs)}
        assert len(strides) == 1 and f"stride {strides.pop()}" in description, task_id
        checked += 1
    assert checked == 5


def test_bundled_datasheet_peaks_load():
    peaks = load_peaks("mi355x_datasheet")
    assert isinstance(peaks, Peaks)
    assert peaks.mem_bw_gbps == 8192  # 8192-bit interface at 8 Gbps; the datasheet rounds to 8 TB/s
    assert peaks.matrix_flops_per_s("matrix_bf16") == pytest.approx(2516.6e12)
    assert peaks.matrix_flops_per_s("matrix_int8") == pytest.approx(5033.2e12)
    assert peaks.vector_flops_per_s == pytest.approx(157.3e12)
    assert peaks.unconfirmed == ()


def test_uint8_operands_are_charged_as_fp4_even_when_packing_is_hidden_in_a_derived_axis():
    # fused_moe_mxfp4 declares w1 as [E, gate_up_size, hidden_bytes] with hidden_bytes = hidden_size // 2.
    case = shapes("gemm_afp4wfp4", {"m": 16, "n": 32, "k": 64, "k_bytes": 32}, [
        tensor("a", (16, 32), dtype="uint8", expressions=("m", "k_bytes")),
        tensor("w", (32, 32), dtype="uint8", role="weight", expressions=("n", "k_bytes"))])
    assert set(model_for("gemm_afp4wfp4").estimate(case).flops_matrix) == {"matrix_fp4"}


def test_moe_bounds_hold_for_any_routing():
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 32, "num_experts": 8,
               "gate_up_size": 64}
    expert_w1, expert_w2 = 64 * 64 * 2, 64 * 32 * 2
    case = shapes("fused_moe", symbols, [
        tensor("hidden_states", (4, 64)), expert("w13", (8, 64, 64)),
        expert("w2", (8, 64, 32)), tensor("topk_weights", (4, 2), dtype="float32"),
        tensor("topk_ids", (4, 2), dtype="int32", role="index"), tensor("out", (4, 64), direction="output")])
    estimate = model_for("fused_moe").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4 * 2 * (64 * 64 + 64 * 32)}
    # Two distinct experts at least: their slices of both weights, plus activations, routing and output.
    assert estimate.bytes_override == 2 * (expert_w1 + expert_w2) + 4 * 64 * 2 + 8 * 4 + 8 * 4 + 4 * 64 * 2


def test_moe_of_an_expert_parallel_rank_counts_only_its_on_rank_pairs():
    from src.roofline.generated import DATA_MODELS
    # One rank's local routing: a slot routed to another rank's expert has the id num_experts (8), which topk_ids
    # declare as their empty_id.
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 32, "num_experts": 8,
               "gate_up_size": 64}
    expert_w1, expert_w2 = 64 * 64 * 2, 64 * 32 * 2
    case = shapes("fused_moe", symbols, [
        tensor("hidden_states", (4, 64)), expert("w13", (8, 64, 64)),
        expert("w2", (8, 64, 32)), tensor("topk_weights", (4, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (4, 2), dtype="int32", role="index", empty_id=8), tensor("out", (4, 64), direction="output")])
    activations = 4 * 64 * 2 + 8 * 4 + 8 * 4 + 4 * 64 * 2
    # Without the routing every slot may be off-rank: no product and no expert's weights read.
    estimate = model_for("fused_moe").estimate(case)
    assert estimate.flops_matrix == {}
    assert estimate.bytes_override == activations
    # Three on-rank pairs on experts 0 and 3; the five off-rank slots need no product.
    _, data_model = DATA_MODELS["fused_moe"]
    routed = data_model(case, {"topk_ids": FakeTensor([[0, 8], [8, 3], [8, 8], [3, 8]])})
    assert routed.flops_matrix == {"matrix_bf16": 2 * 3 * (64 * 64 + 64 * 32)}
    assert routed.bytes_override == 2 * (expert_w1 + expert_w2) + activations


def test_moe_with_clamped_swiglu_counts_fused_moe_products_and_its_rank_s_on_rank_pairs():
    from src.roofline.generated import DATA_MODELS
    # DeepSeek-V4 experts: fused_moe's w13 [E, 2I, H] and w2 [E, H, I], gate and up clamped (elementwise).
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 32, "num_experts": 8,
               "gate_up_size": 64}
    expert_w1, expert_w2 = 64 * 64 * 2, 64 * 32 * 2
    tensors = [
        tensor("hidden_states", (4, 64)), expert("w13", (8, 64, 64)),
        expert("w2", (8, 64, 32)), tensor("topk_weights", (4, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (4, 2), dtype="int32", role="index"), tensor("out", (4, 64), direction="output")]
    activations = 4 * 64 * 2 + 8 * 4 + 8 * 4 + 4 * 64 * 2
    case = shapes("fused_moe_clamped", symbols, tensors)
    estimate = model_for("fused_moe_clamped").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4 * 2 * (64 * 64 + 64 * 32)}
    assert estimate.bytes_override == 2 * (expert_w1 + expert_w2) + activations
    _, data_model = DATA_MODELS["fused_moe_clamped"]
    routed = data_model(case, {"topk_ids": FakeTensor([[0, 3], [3, 5], [5, 0], [3, 0]])})
    assert routed.bytes_override == 3 * (expert_w1 + expert_w2) + activations
    assert routed.flops_matrix == estimate.flops_matrix
    # One expert-parallel rank: without the routing no product; with it, the three on-rank pairs only.
    rank = shapes("fused_moe_clamped", symbols,
                  [*tensors[:4], tensor("topk_ids", (4, 2), dtype="int32", role="index", empty_id=8), tensors[5]])
    assert model_for("fused_moe_clamped").estimate(rank).flops_matrix == {}
    routed = data_model(rank, {"topk_ids": FakeTensor([[0, 8], [8, 3], [8, 8], [3, 8]])})
    assert routed.flops_matrix == {"matrix_bf16": 2 * 3 * (64 * 64 + 64 * 32)}
    assert routed.bytes_override == 2 * (expert_w1 + expert_w2) + activations


def test_moe_backward_counts_the_recomputed_stage_one_and_four_gradients():
    from src.roofline.generated import DATA_MODELS
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 32, "num_experts": 8,
               "gate_up_size": 64}
    expert_w1, expert_w2 = 64 * 64 * 2, 64 * 32 * 2
    case = shapes("fused_moe_backward", symbols, [
        tensor("hidden_states", (4, 64)), expert("w13", (8, 64, 64)),
        expert("w2", (8, 64, 32)), tensor("topk_weights", (4, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (4, 2), dtype="int32", role="index"), tensor("grad_out", (4, 64)),
        tensor("grad_hidden_states", (4, 64), direction="output"),
        tensor("grad_w13", (8, 64, 64), direction="output"), tensor("grad_w2", (8, 64, 32), direction="output"),
        tensor("grad_topk_weights", (4, 2), dtype="float32", direction="output")])
    estimate = model_for("fused_moe_backward").estimate(case)
    stage1, stage2 = 2 * 4 * 2 * 64 * 64, 2 * 4 * 2 * 64 * 32
    # Stage 1 again plus its input and weight gradients; stage 2's two gradients, not its forward product.
    assert estimate.flops_matrix == {"matrix_bf16": 3 * stage1 + 2 * stage2}
    # Two experts' weights at least, the activations, routing and output gradient whole, and the gradients of
    # every expert's weights written whole.
    inputs = 4 * 64 * 2 + 8 * 4 + 8 * 4 + 4 * 64 * 2
    outputs = 4 * 64 * 2 + 8 * (expert_w1 + expert_w2) + 8 * 4
    assert estimate.bytes_override == 2 * (expert_w1 + expert_w2) + inputs + outputs
    _, data_model = DATA_MODELS["fused_moe_backward"]
    routed = data_model(case, {"topk_ids": FakeTensor([[0, 3], [3, 5], [5, 0], [3, 0]])})
    assert routed.bytes_override == 3 * (expert_w1 + expert_w2) + inputs + outputs
    assert routed.flops_matrix == estimate.flops_matrix


def test_moe_backward_of_an_expert_parallel_rank_counts_only_its_on_rank_pairs():
    from src.roofline.generated import DATA_MODELS
    # One rank's local routing: a slot routed to another rank's expert has the id num_experts (8), which topk_ids
    # declare as their empty_id.
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 32, "num_experts": 8,
               "gate_up_size": 64}
    expert_w1, expert_w2 = 64 * 64 * 2, 64 * 32 * 2
    case = shapes("fused_moe_backward", symbols, [
        tensor("hidden_states", (4, 64)), expert("w13", (8, 64, 64)),
        expert("w2", (8, 64, 32)), tensor("topk_weights", (4, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (4, 2), dtype="int32", role="index", empty_id=8), tensor("grad_out", (4, 64)),
        tensor("grad_hidden_states", (4, 64), direction="output"),
        tensor("grad_w13", (8, 64, 64), direction="output"), tensor("grad_w2", (8, 64, 32), direction="output"),
        tensor("grad_topk_weights", (4, 2), dtype="float32", direction="output")])
    inputs = 4 * 64 * 2 + 8 * 4 + 8 * 4 + 4 * 64 * 2
    outputs = 4 * 64 * 2 + 8 * (expert_w1 + expert_w2) + 8 * 4
    # Without the routing every slot may be off-rank: no product and no expert's weights read, but the weight
    # gradients are written whole.
    estimate = model_for("fused_moe_backward").estimate(case)
    assert estimate.flops_matrix == {}
    assert estimate.bytes_override == inputs + outputs
    # Three on-rank pairs on experts 0 and 3; the four off-rank slots need no product.
    _, data_model = DATA_MODELS["fused_moe_backward"]
    routed = data_model(case, {"topk_ids": FakeTensor([[0, 8], [8, 3], [8, 8], [3, 8]])})
    assert routed.flops_matrix == {"matrix_bf16": 3 * (2 * 3 * 64 * 64) + 2 * (2 * 3 * 64 * 32)}
    assert routed.bytes_override == 2 * (expert_w1 + expert_w2) + inputs + outputs


def test_moe_backward_with_clamped_swiglu_counts_fused_moe_backward_products_and_only_on_rank_pairs():
    from src.roofline.generated import DATA_MODELS
    # DeepSeek-V4's experts' backward: fused_moe_backward's interface, gate and up clamped (elementwise).
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 32, "num_experts": 8,
               "gate_up_size": 64}
    expert_w1, expert_w2 = 64 * 64 * 2, 64 * 32 * 2
    tensors = [
        tensor("hidden_states", (4, 64)), expert("w13", (8, 64, 64)),
        expert("w2", (8, 64, 32)), tensor("topk_weights", (4, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (4, 2), dtype="int32", role="index"), tensor("grad_out", (4, 64)),
        tensor("grad_hidden_states", (4, 64), direction="output"),
        tensor("grad_w13", (8, 64, 64), direction="output"), tensor("grad_w2", (8, 64, 32), direction="output"),
        tensor("grad_topk_weights", (4, 2), dtype="float32", direction="output")]
    inputs = 4 * 64 * 2 + 8 * 4 + 8 * 4 + 4 * 64 * 2
    outputs = 4 * 64 * 2 + 8 * (expert_w1 + expert_w2) + 8 * 4
    estimate = model_for("fused_moe_clamped_backward").estimate(shapes("fused_moe_clamped_backward", symbols, tensors))
    # Stage 1 again plus its input and weight gradients; stage 2's two gradients, not its forward product.
    stage1, stage2 = 2 * 4 * 2 * 64 * 64, 2 * 4 * 2 * 64 * 32
    assert estimate.flops_matrix == {"matrix_bf16": 3 * stage1 + 2 * stage2}
    assert estimate.bytes_override == 2 * (expert_w1 + expert_w2) + inputs + outputs
    # One expert-parallel rank (off-rank id 8): nothing without the routing, the three on-rank pairs with it.
    rank = shapes("fused_moe_clamped_backward", symbols,
                  [*tensors[:4], tensor("topk_ids", (4, 2), dtype="int32", role="index", empty_id=8), *tensors[5:]])
    estimate = model_for("fused_moe_clamped_backward").estimate(rank)
    assert estimate.flops_matrix == {}
    assert estimate.bytes_override == inputs + outputs
    _, data_model = DATA_MODELS["fused_moe_clamped_backward"]
    routed = data_model(rank, {"topk_ids": FakeTensor([[0, 8], [8, 3], [8, 8], [3, 8]])})
    assert routed.flops_matrix == {"matrix_bf16": 3 * (2 * 3 * 64 * 64) + 2 * (2 * 3 * 64 * 32)}
    assert routed.bytes_override == 2 * (expert_w1 + expert_w2) + inputs + outputs


def test_moe_with_input_major_weights_and_biases_counts_the_routed_products():
    from src.roofline.generated import DATA_MODELS
    # GPT-OSS experts: gate_up_proj [E, H, 2I] (gate and up interleaved), down_proj [E, I, H], a bias per expert.
    # H = 64 and I = 48, so 2I = 96 differs from H and stage 1's output width must come from the last axis.
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 48, "num_experts": 8,
               "gate_up_size": 96}
    expert_w1, expert_w2 = 64 * 96 * 2 + 96 * 2, 48 * 64 * 2 + 64 * 2  # each matrix with its bias
    case = shapes("fused_moe_biased_clamped_swiglu", symbols, [
        tensor("hidden_states", (4, 64)), expert("gate_up_proj", (8, 64, 96)),
        expert("gate_up_proj_bias", (8, 96)), expert("down_proj", (8, 48, 64)),
        expert("down_proj_bias", (8, 64)),
        tensor("topk_weights", (4, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (4, 2), dtype="int32", role="index"), tensor("out", (4, 64), direction="output")])
    estimate = model_for("fused_moe_biased_clamped_swiglu").estimate(case)
    # Stage 1 has 2I = 96 outputs over H = 64 inputs, stage 2 H = 64 outputs over I = 48 inputs, per pair.
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4 * 2 * (96 * 64 + 64 * 48)}
    others = 4 * 64 * 2 + 8 * 4 + 8 * 4 + 4 * 64 * 2
    assert estimate.bytes_override == 2 * (expert_w1 + expert_w2) + others
    _, data_model = DATA_MODELS["fused_moe_biased_clamped_swiglu"]
    routed = data_model(case, {"topk_ids": FakeTensor([[0, 3], [3, 5], [5, 0], [3, 0]])})
    assert routed.bytes_override == 3 * (expert_w1 + expert_w2) + others
    assert routed.flops_matrix == estimate.flops_matrix


def test_moe_backward_with_input_major_weights_and_biases_counts_the_same_products():
    from src.roofline.generated import DATA_MODELS
    # GPT-OSS experts' backward: gate_up_proj [E, H, 2I], down_proj [E, I, H], a bias per expert, and their gradients;
    # H = 64, I = 48 (2I = 96).
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 48, "num_experts": 8,
               "gate_up_size": 96}
    expert_w1, expert_w2 = 64 * 96 * 2 + 96 * 2, 48 * 64 * 2 + 64 * 2  # each matrix with its bias
    case = shapes("fused_moe_biased_clamped_swiglu_backward", symbols, [
        tensor("hidden_states", (4, 64)), expert("gate_up_proj", (8, 64, 96)),
        expert("gate_up_proj_bias", (8, 96)), expert("down_proj", (8, 48, 64)),
        expert("down_proj_bias", (8, 64)),
        tensor("topk_weights", (4, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (4, 2), dtype="int32", role="index"), tensor("grad_out", (4, 64)),
        tensor("grad_hidden_states", (4, 64), direction="output"),
        tensor("grad_gate_up_proj", (8, 64, 96), direction="output"),
        tensor("grad_gate_up_proj_bias", (8, 96), direction="output"),
        tensor("grad_down_proj", (8, 48, 64), direction="output"),
        tensor("grad_down_proj_bias", (8, 64), direction="output"),
        tensor("grad_topk_weights", (4, 2), dtype="float32", direction="output")])
    estimate = model_for("fused_moe_biased_clamped_swiglu_backward").estimate(case)
    # Stage 1 (2I = 96 outputs over H = 64) again plus its input and weight gradients; stage 2's (H = 64 outputs
    # over I = 48) two gradients, not its forward product. The bias gradients are row sums: no matrix FLOPs.
    stage1, stage2 = 2 * 4 * 2 * 96 * 64, 2 * 4 * 2 * 64 * 48
    assert estimate.flops_matrix == {"matrix_bf16": 3 * stage1 + 2 * stage2}
    inputs = 4 * 64 * 2 + 8 * 4 + 8 * 4 + 4 * 64 * 2
    outputs = 4 * 64 * 2 + 8 * (expert_w1 + expert_w2) + 8 * 4
    assert estimate.bytes_override == 2 * (expert_w1 + expert_w2) + inputs + outputs
    _, data_model = DATA_MODELS["fused_moe_biased_clamped_swiglu_backward"]
    routed = data_model(case, {"topk_ids": FakeTensor([[0, 3], [3, 5], [5, 0], [3, 0]])})
    assert routed.bytes_override == 3 * (expert_w1 + expert_w2) + inputs + outputs
    assert routed.flops_matrix == estimate.flops_matrix


def test_moe_routing_weights_are_read_whole_when_the_token_count_equals_the_expert_count():
    # With 8 tokens and 8 experts the routing weights' first extent equals the expert count; they are still read
    # whole, not as a per-expert slice: only weights declared with the num_experts axis first are per expert.
    symbols = {"num_tokens": 8, "top_k": 2, "hidden_size": 64, "intermediate_size": 32, "num_experts": 8,
               "gate_up_size": 64}
    case = shapes("fused_moe", symbols, [
        tensor("hidden_states", (8, 64)), expert("w13", (8, 64, 64)), expert("w2", (8, 64, 32)),
        tensor("topk_weights", (8, 2), dtype="float32", role="weight", expressions=("num_tokens", "top_k")),
        tensor("topk_ids", (8, 2), dtype="int32", role="index"), tensor("out", (8, 64), direction="output")])
    expert_w1, expert_w2 = 64 * 64 * 2, 64 * 32 * 2
    estimate = model_for("fused_moe").estimate(case)
    assert estimate.bytes_override == 2 * (expert_w1 + expert_w2) + 8 * 64 * 2 + 8 * 2 * 4 + 8 * 2 * 4 + 8 * 64 * 2


@pytest.mark.parametrize("operator, w1, w2, weight_dtype, key", [
    ("fused_moe_mxfp8", "w13", "w2", "float8_e4m3fn", "matrix_fp8"),         # tokens quantized to MXFP8
    ("fused_moe_fp8_blockscale", "w1", "w2", "float8_e4m3fn", "matrix_fp8"),  # tokens quantized to fp8
    ("fused_moe_mxfp4", "w1", "w2", "uint8", "matrix_fp4"),                  # tokens quantized to MXFP4
    ("fused_moe_a8w4", "w1", "w2", "uint8", "matrix_fp4"),                   # fp8 tokens, MXFP4 weights: TraceLens's peak
    ("fused_moe_a16w4", "w1", "w2", "uint8", "matrix_fp4"),                  # bfloat16 tokens, MXFP4 weights
])
def test_moe_products_are_charged_in_the_format_the_tokens_enter_them(operator, w1, w2, weight_dtype, key):
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 32, "num_experts": 8}
    case = shapes(operator, symbols, [
        tensor("hidden_states", (4, 64)), expert(w1, (8, 64, 64), dtype=weight_dtype),
        expert(w2, (8, 64, 32), dtype=weight_dtype),
        tensor("topk_ids", (4, 2), dtype="int32", role="index"), tensor("out", (4, 64), direction="output")])
    assert list(model_for(operator).estimate(case).flops_matrix) == [key]


def test_chunk_pair_counts_match_brute_force():
    from src.roofline.operators.chunked import chunk_pairs
    for tokens, chunk in itertools.product((1, 63, 64, 65, 200), (16, 64)):
        rows = [(t, t // chunk) for t in range(tokens)]
        strict = sum(1 for i, ci in rows for j, cj in rows if ci == cj and j < i)
        causal = sum(1 for i, ci in rows for j, cj in rows if ci == cj and j <= i)
        assert chunk_pairs(tokens, chunk, strict=True) == strict
        assert chunk_pairs(tokens, chunk, strict=False) == causal


def test_solve_tril_reads_only_the_strict_lower_triangle_of_a():
    tokens, heads, chunk = 128, 2, 64
    case = shapes("solve_tril", {"n_tokens": tokens, "num_heads": heads, "chunk_size": chunk}, [
        tensor("A", (tokens, heads, chunk), dtype="float32"),
        tensor("out", (tokens, heads, chunk), dtype="float32", direction="output")])
    estimate = model_for("solve_tril").estimate(case)
    assert estimate.bytes_override == heads * 2 * (64 * 63 // 2) * 4 + tokens * heads * chunk * 4


def test_shared_key_heads_count_k_kt_once_per_key_head():
    symbols = {"n_tokens": 64, "chunk_size": 64, "num_heads": 32, "num_key_heads": 16, "head_dim": 128}
    case = shapes("chunk_scaled_dot_kkt", symbols, [tensor("k", (64, 16, 128))])
    flops = model_for("chunk_scaled_dot_kkt").estimate(case).flops_matrix["matrix_bf16"]
    assert flops == 2 * 128 * 16 * (64 * 63 // 2)


class FakeTensor:
    """Stand-in for a generated torch tensor: data models only call .tolist()."""

    def __init__(self, values):
        self.values = list(values)

    def tolist(self):
        return list(self.values)


def test_paged_decode_counts_generated_context_lengths_only():
    from src.roofline.generated import DATA_MODELS
    symbols = {"num_seqs": 3, "num_query_heads": 8, "num_kv_heads": 1, "head_size": 128, "num_blocks": 100,
               "block_size": 16}
    case = shapes("paged_attention_decode", symbols, [
        tensor("query", (3, 8, 128)), tensor("key_cache", (100, 1, 8, 16, 16), dtype="float8_e4m3fn", role="state"),
        tensor("value_cache", (100, 1, 1, 128, 16), dtype="float8_e4m3fn", role="state"),
        tensor("out", (3, 8, 128), direction="output")])
    _, model = DATA_MODELS["paged_attention_decode"]
    lengths = [100, 50, 7]
    estimate = model(case, {"context_lengths": FakeTensor(lengths), "kv_indptr": FakeTensor([0, 7, 11, 12])})
    keys = sum(lengths)
    # bfloat16 queries against fp8 keys and values: charged at the fp8 peak.
    assert estimate.flops_matrix == {"matrix_fp8": 2 * (128 + 128) * 8 * keys}
    assert estimate.bytes_override == keys * 128 * 2 + 3 * 8 * 128 * 2 * 2


def test_sliding_window_decode_caps_each_sequence_at_the_window():
    from src.roofline.generated import DATA_MODELS
    symbols = {"num_query_heads": 1, "num_kv_heads": 1, "head_size": 2}
    case = shapes("paged_attention_decode_swa", symbols, [
        tensor("query", (2, 1, 2)), tensor("key_cache", (10, 2)), tensor("value_cache", (10, 2)),
        tensor("out", (2, 1, 2), direction="output")], scalars={"sliding_window": 256})
    _, model = DATA_MODELS["paged_attention_decode_swa"]
    estimate = model(case, {"context_lengths": FakeTensor([1000, 100])})
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4 * (256 + 100)}


def test_ragged_decode_uses_token_indptr_differences():
    from src.roofline.operators.attention_data import context_lengths
    assert context_lengths({"kv_indptr": FakeTensor([0, 5, 5, 12])}) == [5, 0, 7]


def test_attention_backward_bytes_exclude_the_saved_output_and_lse():
    symbols = {"batch": 1, "seqlen": 16, "n_heads": 2, "n_kv_heads": 2, "head_dim": 8}
    full = (1, 16, 2, 8)
    case = shapes("flash_attention_bwd", symbols, [
        tensor("q", full), tensor("k", full), tensor("v", full), tensor("o", full), tensor("do", full),
        tensor("lse", (1, 2, 16), dtype="float32"),
        tensor("dq", full, direction="output"), tensor("dk", full, direction="output"),
        tensor("dv", full, direction="output")])
    estimate = model_for("flash_attention_bwd").estimate(case)
    assert estimate.bytes_override == 7 * (16 * 2 * 8 * 2)


def test_jagged_bmm_reads_the_weights_of_groups_that_have_rows():
    from src.roofline.generated import DATA_MODELS
    symbols = {"total_rows": 100, "k": 16, "n": 32, "n_groups": 4}
    case = shapes("jagged_dense_bmm_broadcast_add", symbols, [
        tensor("seq_offsets", (5,), dtype="int64", role="metadata"), tensor("jagged", (100, 16)),
        tensor("dense", (4, 16, 32), role="weight"), tensor("bias", (4, 32), role="weight"),
        tensor("out", (100, 32), direction="output")])
    per_group = 16 * 32 * 2 + 32 * 2
    rest = 5 * 8 + 100 * 16 * 2 + 100 * 32 * 2
    # Without the offsets: the rows are in some group, so one group's dense and bias.
    estimate = model_for("jagged_dense_bmm_broadcast_add").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 100 * 32 * 16}
    assert estimate.bytes_override == rest + per_group
    # With them: groups 0 and 3 have rows, groups 1 and 2 are empty.
    _, model = DATA_MODELS["jagged_dense_bmm_broadcast_add"]
    estimate = model(case, {"seq_offsets": FakeTensor([0, 60, 60, 60, 100])})
    assert estimate.bytes_override == rest + 2 * per_group


def test_partial_inputs_count_only_the_used_elements():
    from src.roofline.bytes_model import generic_bytes
    # learned_position_add reads seq_len of max_positions embedding rows.
    symbols = {"batch": 2, "seq_len": 4, "hidden_size": 8, "max_positions": 100}
    case = shapes("learned_position_add", symbols, [
        tensor("x", (2, 4, 8)), tensor("pos_embedding", (100, 8), role="weight"),
        tensor("out", (2, 4, 8), direction="output")])
    counted = generic_bytes(case)
    assert counted.bytes == 2 * 4 * 8 * 2 + 4 * 8 * 2 + 2 * 4 * 8 * 2
    assert "partial_input:pos_embedding" in counted.notes


def test_ungated_ffn_merges_the_weights_only_without_an_activation():
    symbols = {"n_tokens": 8192, "hidden_size": 2048, "intermediate_size": 8192}
    tensors = [tensor("x", (8192, 2048)), tensor("w_up", (8192, 2048))]
    two_gemms = 4 * 8192 * 2048 * 8192
    activated = shapes("ff_a16w16_ungated", symbols, tensors, description="out = relu(x @ w_up^T) @ w_down^T")
    estimate = model_for("ff_a16w16_ungated").estimate(activated)
    assert estimate.flops_matrix["matrix_bf16"] == two_gemms and estimate.notes == []
    linear = shapes("ff_a16w16_ungated", symbols, tensors, description="out = (x @ w_up^T) @ w_down^T, hidden 2048")
    estimate = model_for("ff_a16w16_ungated").estimate(linear)
    # The merged weight W_down W_up is kept as two bf16 parts (rounded to one it fails the evaluator), so
    # the product with it is charged twice.
    assert estimate.flops_matrix["matrix_bf16"] == 2 * 2048 * 2048 * 8192 + 4 * 8192 * 2048 * 2048 < two_gemms
    assert estimate.notes == ["no_activation: merged-weight order considered (two-part merged weight)"]


def test_gated_ffn_backward_counts_the_recomputed_projection_and_four_gradients():
    symbols = {"n_tokens": 4093, "hidden_size": 5120, "up_size": 35840, "intermediate_size": 17920}
    case = shapes("ff_a16w16_fused_gated_backward", symbols, [
        tensor("x", (4093, 5120)), tensor("w_up", (35840, 5120), role="weight"),
        tensor("w_down", (17920, 5120), role="weight"), tensor("grad_out", (4093, 5120))])
    gate_up = 2 * 4093 * 35840 * 5120
    down = 2 * 4093 * 5120 * 17920
    # gate_up once more, then its input and weight gradients; the down projection's two gradients only.
    estimate = model_for("ff_a16w16_fused_gated_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 3 * gate_up + 2 * down}
    assert estimate.flops_matrix["matrix_bf16"] == 16 * 4093 * 5120 * 17920


def test_clamped_gated_ffn_counts_the_gated_mlp_products():
    symbols = {"n_tokens": 4093, "hidden_size": 4096, "up_size": 24576, "intermediate_size": 12288}
    tensors = [tensor("x", (4093, 4096)), tensor("w_up", (24576, 4096), role="weight"),
               tensor("w_down", (12288, 4096), role="weight"), tensor("out", (4093, 4096), direction="output")]
    # Clamping gate and up before the activation is elementwise: the stacked gate/up product and the down product,
    # as for the unclamped operator.
    estimates = [model_for(name).estimate(shapes(name, symbols, tensors))
                 for name in ("ff_a16w16_fused_gated_clamped", "ff_a16w16_fused_gated")]
    expected = {"matrix_bf16": 2 * 4093 * 24576 * 4096 + 2 * 4093 * 4096 * 12288}
    assert estimates[0].flops_matrix == estimates[1].flops_matrix == expected


def test_clamped_gated_ffn_backward_counts_the_gated_mlp_backward_products():
    symbols = {"n_tokens": 4093, "hidden_size": 4096, "up_size": 24576, "intermediate_size": 12288}
    tensors = [tensor("x", (4093, 4096)), tensor("w_up", (24576, 4096), role="weight"),
               tensor("w_down", (12288, 4096), role="weight"), tensor("grad_out", (4093, 4096)),
               tensor("grad_x", (4093, 4096), direction="output"),
               tensor("grad_w_up", (24576, 4096), direction="output"),
               tensor("grad_w_down", (12288, 4096), direction="output")]
    # The clamps zero data-dependent gradient elements, which are not left out: the recomputed gate/up product, its
    # input and weight gradients and the down product's two gradients, as for the unclamped operator.
    estimates = [model_for(name).estimate(shapes(name, symbols, tensors))
                 for name in ("ff_a16w16_fused_gated_clamped_backward", "ff_a16w16_fused_gated_backward")]
    assert estimates[0].flops_matrix == estimates[1].flops_matrix == {"matrix_bf16": 16 * 4093 * 4096 * 12288}


def test_gaussian_topk_ffn_counts_only_the_gate_product_and_the_gate_weights():
    symbols = {"n_tokens": 4093, "hidden_size": 2048, "up_size": 32768, "intermediate_size": 16384}
    case = shapes("ff_a16w16_fused_gated_gaussian_topk", symbols, [
        tensor("x", (4093, 2048)), tensor("w_up", (32768, 2048), role="weight"),
        tensor("w_down", (16384, 2048), role="weight"), tensor("out", (4093, 2048), direction="output")])
    # Every gate value enters its token's cutoff; the up and down products are needed only for the units
    # above it, which the data decides, so they are not counted, nor the bytes of their weights.
    estimate = model_for("ff_a16w16_fused_gated_gaussian_topk").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 16384 * 2048}
    assert estimate.bytes_override == (4093 * 2048 + 16384 * 2048 + 4093 * 2048) * 2
    assert estimate.notes == ["up_and_down_products_not_counted: active units depend on the data"]


def test_gaussian_topk_ffn_backward_counts_only_the_recomputed_gate_product():
    symbols = {"n_tokens": 4093, "hidden_size": 2048, "up_size": 32768, "intermediate_size": 16384}
    case = shapes("ff_a16w16_fused_gated_gaussian_topk_backward", symbols, [
        tensor("x", (4093, 2048)), tensor("w_up", (32768, 2048), role="weight"),
        tensor("w_down", (16384, 2048), role="weight"), tensor("grad_out", (4093, 2048)),
        tensor("grad_x", (4093, 2048), direction="output"), tensor("grad_w_up", (32768, 2048), direction="output"),
        tensor("grad_w_down", (16384, 2048), direction="output")])
    # The gate product decides the active units; every other product, and the gradient through the cutoff's
    # statistics, depends on them and vanishes when none is active, so neither its FLOPs nor grad_out's and the up and
    # down weights' bytes are counted. Every output is written.
    estimate = model_for("ff_a16w16_fused_gated_gaussian_topk_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 16384 * 2048}
    assert estimate.bytes_override == (4093 * 2048 + 16384 * 2048 + 4093 * 2048 + 32768 * 2048 + 16384 * 2048) * 2
    assert estimate.notes == ["only_the_gate_product_counted: active units depend on the data"]


def test_ungated_ffn_backward_counts_the_recomputed_up_product_and_four_gradients():
    symbols = {"n_tokens": 4093, "hidden_size": 4096, "intermediate_size": 21504}
    case = shapes("ff_a16w16_ungated_backward", symbols, [
        tensor("x", (4093, 4096)), tensor("w_up", (21504, 4096), role="weight"),
        tensor("w_down", (4096, 21504), role="weight"), tensor("grad_out", (4093, 4096))])
    product = 2 * 4093 * 4096 * 21504
    # The up product once more, then the input and weight gradients of both products; not the down product.
    estimate = model_for("ff_a16w16_ungated_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 5 * product}
    assert estimate.notes == []


def test_ungated_ffn_backward_tasks_all_have_an_activation():
    # The backward model does not merge the two weights, which only a scenario without an activation could do.
    from pathlib import Path
    from src.roofline.operators.gemm import NO_ACTIVATION
    from src.task_contract import TASK_FILE, load_task_contract
    from tests.roofline.pending_tasks import task_file as required
    expected = {"pytorch/gemm/ff_a16w16_ungated_backward/bf16_h4096_i21504_relu2": True}
    for task_id in expected:
        required(task_id)  # skips only while this pending task is absent
    tasks = Path(__file__).resolve().parents[2] / "tasks"
    activated = {}
    for task_file in sorted(tasks.glob(f"*/gemm/ff_a16w16_ungated_backward/*/{TASK_FILE}")):
        task_id = task_file.parent.relative_to(tasks).as_posix()
        contract = load_task_contract(task_file, task_id=task_id)
        activated[task_id] = NO_ACTIVATION not in contract.raw["description"]
    assert activated, "no ff_a16w16_ungated_backward task found"
    assert activated == expected


def test_biased_grouped_topk_router_counts_the_gate_product_at_the_bf16_peak():
    symbols = {"n_tokens": 4093, "hidden_size": 7168, "n_experts": 256, "top_k": 8}
    case = shapes("biased_grouped_topk_router", symbols, [
        tensor("hidden_states", (4093, 7168)), tensor("weight", (256, 7168), role="weight"),
        tensor("e_score_correction_bias", (256,), dtype="float32", role="weight")])
    # Only the gate product: the sigmoid, the grouped top-k and the renormalization are vector work.
    estimate = model_for("biased_grouped_topk_router").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 256 * 7168}
    assert estimate.notes == []


def test_biased_grouped_topk_router_with_a_float32_weight_is_precision_sensitive():
    symbols = {"n_tokens": 4093, "hidden_size": 4096, "n_experts": 256, "top_k": 8}
    case = shapes("biased_grouped_topk_router", symbols, [
        tensor("hidden_states", (4093, 4096)), tensor("weight", (256, 4096), dtype="float32", role="weight"),
        tensor("e_score_correction_bias", (256,), dtype="float32", role="weight")])
    # A float32 gate weight against bfloat16 hidden states: the product is charged at the bf16 peak of the
    # lower-precision operand, and a kernel may split the weight into 16-bit parts.
    estimate = model_for("biased_grouped_topk_router").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 256 * 4096}
    assert estimate.notes == ["precision_substitution_sensitive"]


def test_biased_grouped_topk_router_backward_counts_the_gate_product_and_the_chosen_experts_gradients():
    symbols = {"n_tokens": 4093, "hidden_size": 7168, "n_experts": 256, "top_k": 8}
    case = shapes("biased_grouped_topk_router_backward", symbols, [
        tensor("hidden_states", (4093, 7168)), tensor("weight", (256, 7168), role="weight"),
        tensor("e_score_correction_bias", (256,), dtype="float32", role="weight"),
        tensor("grad_topk_weights", (4093, 8), dtype="float32")])
    # The gate product again, then the input and weight gradients over each token's 8 chosen experts, at the bf16
    # peak of the bfloat16 operand they meet; the float32 gradients make the products precision-sensitive.
    estimate = model_for("biased_grouped_topk_router_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 7168 * (256 + 8 + 8)}
    assert estimate.notes == ["precision_substitution_sensitive"]


def test_topk_softmax_router_counts_the_gate_product_at_the_bf16_peak():
    symbols = {"n_tokens": 4093, "hidden_size": 2048, "n_experts": 128, "top_k": 8}
    case = shapes("topk_softmax_router", symbols, [
        tensor("hidden_states", (4093, 2048)), tensor("weight", (128, 2048), role="weight")])
    # Only the gate product: the softmax, the top-8 and the renormalization are vector work.
    estimate = model_for("topk_softmax_router").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 128 * 2048}
    assert estimate.notes == []


def test_biased_topk_sqrtsoftplus_router_counts_the_gate_product_at_the_bf16_peak():
    symbols = {"n_tokens": 4093, "hidden_size": 4096, "n_experts": 256, "top_k": 6}
    case = shapes("biased_topk_sqrtsoftplus_router", symbols, [
        tensor("hidden_states", (4093, 4096)), tensor("weight", (256, 4096), role="weight"),
        tensor("e_score_correction_bias", (256,), dtype="float32", role="weight")])
    # Only the gate product: the sqrt-softplus scores, the biased top-6 and the renormalization are vector work.
    estimate = model_for("biased_topk_sqrtsoftplus_router").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 256 * 4096}
    assert estimate.notes == []


def test_hash_sqrtsoftplus_router_counts_only_the_looked_up_experts_logits():
    symbols = {"n_tokens": 4093, "hidden_size": 4096, "n_experts": 256, "top_k": 6, "vocab_size": 129280}
    case = shapes("hash_sqrtsoftplus_router", symbols, [
        tensor("hidden_states", (4093, 4096)), tensor("weight", (256, 4096), role="weight"),
        tensor("input_ids", (4093,), dtype="int64", role="index"),
        tensor("tid2eid", (129280, 6), dtype="int64", role="index")])
    # The table chooses the 6 experts, so only their 6 logits per token are needed, not all 256.
    estimate = model_for("hash_sqrtsoftplus_router").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 6 * 4096}
    assert estimate.notes == []


def test_biased_topk_sqrtsoftplus_router_backward_counts_the_gate_product_and_the_chosen_experts_gradients():
    symbols = {"n_tokens": 4093, "hidden_size": 4096, "n_experts": 256, "top_k": 6}
    case = shapes("biased_topk_sqrtsoftplus_router_backward", symbols, [
        tensor("hidden_states", (4093, 4096)), tensor("weight", (256, 4096), role="weight"),
        tensor("e_score_correction_bias", (256,), dtype="float32", role="weight"),
        tensor("grad_topk_weights", (4093, 6))])
    # The gate product again (the top-6 needs every logit), then the input and weight gradients over each token's
    # 6 chosen experts: the other 250 logits get no gradient.
    estimate = model_for("biased_topk_sqrtsoftplus_router_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 4096 * (256 + 6 + 6)}
    assert estimate.notes == []


def test_hash_sqrtsoftplus_router_backward_counts_only_the_looked_up_experts():
    symbols = {"n_tokens": 4093, "hidden_size": 4096, "n_experts": 256, "top_k": 6, "vocab_size": 129280}
    case = shapes("hash_sqrtsoftplus_router_backward", symbols, [
        tensor("hidden_states", (4093, 4096)), tensor("weight", (256, 4096), role="weight"),
        tensor("input_ids", (4093,), dtype="int64", role="index"),
        tensor("tid2eid", (129280, 6), dtype="int64", role="index"),
        tensor("grad_topk_weights", (4093, 6))])
    # The table chooses the experts, so only the 6 looked-up logits per token are needed, then their input and
    # weight gradients.
    estimate = model_for("hash_sqrtsoftplus_router_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 4096 * (6 + 6 + 6)}
    assert estimate.notes == []


def test_topk_softmax_router_linear_bias_counts_the_gate_product_at_the_bf16_peak():
    symbols = {"n_tokens": 4093, "hidden_size": 2880, "n_experts": 128, "top_k": 4}
    case = shapes("topk_softmax_router_linear_bias", symbols, [
        tensor("hidden_states", (4093, 2880)), tensor("weight", (128, 2880), role="weight"),
        tensor("bias", (128,), role="weight")])
    # Only the gate product: the bias add, the top-4 and the softmax over the chosen logits are vector work.
    estimate = model_for("topk_softmax_router_linear_bias").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 128 * 2880}
    assert estimate.notes == []


def test_biased_topk_softmax_router_counts_the_gate_product_at_the_bf16_peak():
    symbols = {"n_tokens": 4093, "hidden_size": 6144, "n_experts": 768, "top_k": 12}
    case = shapes("biased_topk_softmax_router", symbols, [
        tensor("hidden_states", (4093, 6144)), tensor("weight", (768, 6144), dtype="float32", role="weight"),
        tensor("e_score_correction_bias", (768,), dtype="float32", role="weight")])
    # Only the gate product, at the bf16 peak of the bfloat16 hidden states: the softmax, the biased top-12 and the
    # scaling are vector work. The float32 weight makes the product precision-sensitive.
    estimate = model_for("biased_topk_softmax_router").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 768 * 6144}
    assert estimate.notes == ["precision_substitution_sensitive"]


def test_biased_topk_softmax_router_backward_counts_the_gate_product_and_dense_gradients():
    symbols = {"n_tokens": 4093, "hidden_size": 6144, "n_experts": 768, "top_k": 12}
    case = shapes("biased_topk_softmax_router_backward", symbols, [
        tensor("hidden_states", (4093, 6144)), tensor("weight", (768, 6144), dtype="float32", role="weight"),
        tensor("e_score_correction_bias", (768,), dtype="float32", role="weight"),
        tensor("grad_topk_weights", (4093, 12), dtype="float32")])
    # The gate product again, then the input and weight gradients over all 768 logits: the softmax is not
    # renormalized over the chosen 12, so its backward reaches every logit. The products that meet the bfloat16
    # hidden states are charged at the bf16 peak; grad_logits @ weight has two float32 operands (floor.py charges it
    # by the precision policy), and the mixed widths make the estimate precision-sensitive.
    estimate = model_for("biased_topk_softmax_router_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 2 * 4093 * 768 * 6144, "matrix_fp32": 2 * 4093 * 768 * 6144}
    assert estimate.notes == ["precision_substitution_sensitive"]


def test_topk_softmax_router_backward_counts_the_gate_product_and_the_chosen_experts_gradients():
    symbols = {"n_tokens": 4093, "hidden_size": 2048, "n_experts": 128, "top_k": 8}
    case = shapes("topk_softmax_router_backward", symbols, [
        tensor("hidden_states", (4093, 2048)), tensor("weight", (128, 2048), role="weight"),
        tensor("grad_topk_weights", (4093, 8))])
    # The gate product again, then the input and weight gradients over each token's 8 chosen experts: the
    # other 120 logits get no gradient, so neither gradient is a product with all 128 experts.
    estimate = model_for("topk_softmax_router_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 2048 * (128 + 8 + 8)}
    assert estimate.notes == []


def test_topk_softmax_router_linear_bias_backward_counts_the_gate_product_and_the_chosen_experts_gradients():
    symbols = {"n_tokens": 4093, "hidden_size": 2880, "n_experts": 128, "top_k": 4}
    case = shapes("topk_softmax_router_linear_bias_backward", symbols, [
        tensor("hidden_states", (4093, 2880)), tensor("weight", (128, 2880), role="weight"),
        tensor("bias", (128,), role="weight"), tensor("grad_topk_weights", (4093, 4))])
    # The gate product again, then the input and weight gradients over each token's 4 chosen experts; the bias
    # gradient is a sum over the tokens, vector work.
    estimate = model_for("topk_softmax_router_linear_bias_backward").estimate(case)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * 4093 * 2880 * (128 + 4 + 4)}
    assert estimate.notes == []


def test_ungated_ffn_tasks_are_read_as_their_descriptions_say():
    from pathlib import Path
    from src.roofline.interface import case_shapes, performance_cases
    from src.task_contract import TASK_FILE, load_task_contract
    from tests.roofline.pending_tasks import landed
    tasks = Path(__file__).resolve().parents[2] / "tasks"
    merged = {}
    for task_file in sorted(tasks.glob(f"*/gemm/ff_a16w16_ungated/*/{TASK_FILE}")):
        task_id = task_file.parent.relative_to(tasks).as_posix()
        contract = load_task_contract(task_file, task_id=task_id)
        case = case_shapes(contract, performance_cases(contract)[-1])
        merged[task_id] = bool(model_for("ff_a16w16_ungated").estimate(case).notes)
    expected = {"pytorch/gemm/ff_a16w16_ungated/bf16_h4096_i21504_relu2": False,
                "triton/gemm/ff_a16w16_ungated/bf16_h2048_i8192_gelu_tanh": False,
                "triton/gemm/ff_a16w16_ungated/bf16_h2048_i8192_noact": True,
                "triton/gemm/ff_a16w16_ungated/bf16_h2048_i8192_relu": False,
                "triton/gemm/ff_a16w16_ungated/bf16_h2048_i8192_silu": False}
    assert merged == landed(expected)


def test_attention_backward_counts_every_pair_of_a_non_causal_scenario():
    symbols = {"batch": 2, "seqlen": 128, "n_heads": 4, "n_kv_heads": 4, "head_dim": 64}
    tensors = [tensor("q", (2, 128, 4, 64)), tensor("do", (2, 128, 4, 64))]
    causal = shapes("flash_attention_bwd", symbols, tensors, description="Backward pass of causal attention")
    dense = shapes("flash_attention_bwd", symbols, tensors, description="Backward pass of non-causal attention")
    model = model_for("flash_attention_bwd")
    assert model.estimate(causal).flops_matrix["matrix_bf16"] == 5 * 2 * 64 * 4 * 2 * causal_pairs(128)
    assert model.estimate(dense).flops_matrix["matrix_bf16"] == 5 * 2 * 64 * 4 * 2 * 128 * 128
    assert model.estimate(dense).notes[0] == "all_pairs_counted: non-causal scenario"


def test_only_the_non_causal_backward_task_counts_every_pair():
    from pathlib import Path
    from src.roofline.interface import case_shapes, performance_cases
    from src.roofline.operators.attention import is_non_causal
    from src.task_contract import TASK_FILE, load_task_contract
    tasks = Path(__file__).resolve().parents[2] / "tasks"
    dense = set()
    for operator in ("flash_attention_fwd", "flash_attention_bwd", "sage_attention_fwd", "sliding_window_attention",
                     "causal_self_attention", "gqa_attention_block_qk_norm", "gqa_attention_block_sinks",
                     "gqa_attention_block_sinks_partial_rope_vscale",
                     "gqa_attention_block_sinks_partial_rope_vscale_backward",
                     "gqa_attention_block_partial_rope_vscale",
                     "gqa_attention_block_partial_rope_vscale_backward",
                     "gqa_attention_block_qk_norm_backward", "gqa_attention_block_sinks_backward",
                     "gqa_attention_block_qkv_norm", "gqa_attention_block_qkv_norm_k_eq_v",
                     "gqa_attention_block_q_norm_shared_kv",
                     "gqa_attention_block_qk_offset_norm", "gqa_attention_block_qk_offset_norm_backward",
                     "gqa_attention_block_qkv_norm_backward", "gqa_attention_block_qkv_norm_k_eq_v_backward",
                     "gqa_attention_block_qk_norm_qkv_bias_partial_rope",
                     "gqa_attention_block_qk_full_norm_partial_rope",
                     "gqa_attention_block_qk_norm_qkv_bias_partial_rope_backward",
                     "gqa_attention_block_qk_full_norm_partial_rope_backward", "gqa_attention_block",
                     "gqa_attention_block_backward"):
        for task_file in sorted(tasks.glob(f"*/attention/{operator}/*/{TASK_FILE}")):
            task_id = task_file.parent.relative_to(tasks).as_posix()
            contract = load_task_contract(task_file, task_id=task_id)
            if is_non_causal(case_shapes(contract, performance_cases(contract)[-1])):
                dense.add(task_id)
    assert dense == {"triton/attention/flash_attention_bwd/bf16_noncausal_mha16_d72_dit"}


def test_floor_mode_pooling_drops_trailing_conv_positions_and_input_rows():
    # depth 16, kernel 3: 14 conv outputs, two 2x pools keep 3 -> 12 positions, 14 input rows.
    symbols = {"batch": 1, "in_channels": 1, "out_channels": 1, "depth": 16, "height": 16, "width": 16,
               "kernel_size": 3, "pooled_depth": 3, "pooled_height": 3, "pooled_width": 3}
    case = shapes("conv3d_softmax_maxpool2", symbols, [
        tensor("x", (1, 1, 16, 16, 16), dtype="float32"), tensor("weight", (1, 1, 3, 3, 3), dtype="float32"),
        tensor("out", (1, 1, 3, 3, 3), dtype="float32", direction="output")])
    estimate = model_for("conv3d_softmax_maxpool2").estimate(case)
    assert estimate.flops_matrix["matrix_fp32"] == 2 * (12 * 3) ** 3
    assert estimate.bytes_override == 14 ** 3 * 4 + 27 * 4 + 27 * 4


def test_moe_data_model_reads_only_routed_experts():
    from src.roofline.generated import DATA_MODELS
    symbols = {"num_tokens": 2, "top_k": 2, "hidden_size": 8, "intermediate_size": 4, "num_experts": 8,
               "gate_up_size": 8}
    case = shapes("fused_moe", symbols, [
        tensor("hidden_states", (2, 8)), expert("w13", (8, 8, 8)),
        expert("w2", (8, 8, 4)), tensor("topk_ids", (2, 2), dtype="int32", role="index"),
        tensor("out", (2, 8), direction="output")])
    _, model = DATA_MODELS["fused_moe"]
    estimate = model(case, {"topk_ids": FakeTensor([[0, 3], [3, 5]])})
    per_expert = 8 * 8 * 2 + 8 * 4 * 2
    assert estimate.bytes_override == 3 * per_expert + 2 * 8 * 2 + 4 * 4 + 2 * 8 * 2
    assert estimate.flops_matrix == model_for("fused_moe").estimate(case).flops_matrix


def test_paged_decode_accepts_a_seq_lens_length_tensor():
    from src.roofline.generated import DATA_MODELS
    symbols = {"num_seqs": 2, "num_query_heads": 4, "num_kv_heads": 1, "head_size": 64, "num_blocks": 20,
               "block_size": 16}
    case = shapes("paged_attention_decode", symbols, [
        tensor("query", (2, 4, 64)), tensor("key_cache", (20, 1, 8, 16, 8), role="state"),
        tensor("value_cache", (20, 1, 64, 16), role="state"),
        tensor("out", (2, 4, 64), direction="output")])
    _, model = DATA_MODELS["paged_attention_decode"]
    lengths = [33, 5]
    estimate = model(case, {"seq_lens": FakeTensor(lengths), "block_table": FakeTensor([[0, 1, 2], [3, 0, 0]])})
    keys = sum(lengths)
    assert estimate.flops_matrix == {"matrix_bf16": 2 * (64 + 64) * 4 * keys}
    assert estimate.bytes_override == keys * 64 * 2 * 2 + 2 * 4 * 64 * 2 * 2


def test_generator_imports_task_siblings_without_leaking_or_writing_bytecode(tmp_path):
    import sys
    from src.roofline.generated import _task_function
    for name, scale in (("a", 2), ("b", 3)):
        task = tmp_path / name
        task.mkdir()
        (task / "helper_numerics.py").write_text(f"SCALE = {scale}\n")
        (task / "inputs.py").write_text("from helper_numerics import SCALE\n\n"
                                        "def make_inputs(case, inputs, generator, device):\n"
                                        "    return {'x': SCALE}\n")
    path_before = list(sys.path)
    first = _task_function(tmp_path / "a", "synthetic/sibling_a", {"file": "inputs.py", "symbol": "make_inputs"})
    second = _task_function(tmp_path / "b", "synthetic/sibling_b", {"file": "inputs.py", "symbol": "make_inputs"})
    assert first(None, None, None, None) == {"x": 2}
    assert second(None, None, None, None) == {"x": 3}
    assert sys.path == path_before
    assert "helper_numerics" not in sys.modules
    assert not list(tmp_path.rglob("__pycache__"))


def test_zero_expert_moe_counts_only_routed_experts_pairs_and_weights():
    from src.roofline.generated import DATA_MODELS
    # 3 tokens, top 2 of 4 routed experts (ids 0-3) and 2 zero-computation experts (ids 4 and 5).
    symbols = {"num_tokens": 3, "top_k": 2, "hidden_size": 8, "intermediate_size": 4, "num_experts": 4,
               "num_zero_experts": 2, "gate_up_size": 8}
    case = shapes("fused_moe_zero_experts", symbols, [
        tensor("hidden_states", (3, 8)), expert("w13", (4, 8, 8)),
        expert("w2", (4, 8, 4)), tensor("topk_weights", (3, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (3, 2), dtype="int32", role="index"), tensor("out", (3, 8), direction="output")])
    per_expert = 8 * 8 * 2 + 8 * 4 * 2
    rest = 3 * 8 * 2 + 6 * 4 + 6 * 4 + 3 * 8 * 2
    # Without the routing every pair may be a zero expert's: no product and no expert's weights.
    estimate = model_for("fused_moe_zero_experts").estimate(case)
    assert estimate.flops_matrix == {}
    assert estimate.bytes_override == rest
    # Routed pairs (0, 1), (1, 1), (2, 3): three pairs on two experts; the pairs on experts 4 and 5 are free.
    _, model = DATA_MODELS["fused_moe_zero_experts"]
    routed = model(case, {"topk_ids": FakeTensor([[1, 4], [5, 1], [3, 5]])})
    assert routed.flops_matrix == {"matrix_bf16": 2 * 3 * (8 * 8 + 8 * 4)}
    assert routed.bytes_override == 2 * per_expert + rest


def test_zero_expert_moe_backward_counts_the_routed_pairs_gradients():
    from src.roofline.generated import DATA_MODELS
    # The backward of the case above: grad_out in, the gradients of every input and of all experts' weights out.
    symbols = {"num_tokens": 3, "top_k": 2, "hidden_size": 8, "intermediate_size": 4, "num_experts": 4,
               "num_zero_experts": 2, "gate_up_size": 8}
    case = shapes("fused_moe_zero_experts_backward", symbols, [
        tensor("hidden_states", (3, 8)), expert("w13", (4, 8, 8)),
        expert("w2", (4, 8, 4)), tensor("topk_weights", (3, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (3, 2), dtype="int32", role="index"), tensor("grad_out", (3, 8)),
        tensor("grad_hidden_states", (3, 8), direction="output"),
        tensor("grad_w13", (4, 8, 8), direction="output"), tensor("grad_w2", (4, 8, 4), direction="output"),
        tensor("grad_topk_weights", (3, 2), dtype="float32", direction="output")])
    per_expert = 8 * 8 * 2 + 8 * 4 * 2
    inputs = 3 * 8 * 2 + 6 * 4 + 6 * 4 + 3 * 8 * 2
    outputs = 3 * 8 * 2 + 4 * per_expert + 6 * 4
    # Without the routing every pair may be a zero expert's: no product and no expert's weights read, but the
    # weight gradients are written whole.
    estimate = model_for("fused_moe_zero_experts_backward").estimate(case)
    assert estimate.flops_matrix == {}
    assert estimate.bytes_override == inputs + outputs
    # Three routed pairs on experts 1 and 3: the gate/up product recomputed with its two gradients, and the down
    # product's two gradients, for those pairs only.
    _, model = DATA_MODELS["fused_moe_zero_experts_backward"]
    routed = model(case, {"topk_ids": FakeTensor([[1, 4], [5, 1], [3, 5]])})
    assert routed.flops_matrix == {"matrix_bf16": 3 * (2 * 3 * 8 * 8) + 2 * (2 * 3 * 8 * 4)}
    assert routed.bytes_override == 2 * per_expert + inputs + outputs


@pytest.mark.parametrize("operator", [
    "gqa_attention_block_qkv_norm_k_eq_v", "gqa_attention_block_qkv_norm_k_eq_v_backward", "bert_attention_block",
    "bert_attention_block_backward", "gqa_attention_block_qk_norm", "gqa_attention_block_qk_norm_backward",
    "mla_attention_block", "mla_attention_block_backward"])
def test_attention_blocks_that_count_full_or_causal_pairs_refuse_a_sliding_window(operator):
    # These models count every (causal) pair; a windowed scenario would get a floor above the true bound, so the
    # model raises before it reads any other axis or tensor.
    case = shapes(operator, {"batch": 1, "seq_len": 4096, "sliding_window": 128}, [tensor("hidden_states", (1, 4096, 64))])
    with pytest.raises(ValueError, match="sliding_window"):
        model_for(operator).estimate(case)


def test_off_rank_routing_needs_the_structured_empty_id_and_one_of_its_operators():
    # Description text never switches the scenario: without an empty_id on topk_ids every slot is a pair, and an
    # empty_id on an operator without expert-parallel scenarios changes nothing.
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 32, "num_experts": 8,
               "gate_up_size": 64}
    every_pair = {"matrix_bf16": 2 * 4 * 2 * (64 * 64 + 64 * 32)}
    common = [tensor("hidden_states", (4, 64)), expert("w13", (8, 64, 64)),
              expert("w2", (8, 64, 32)), tensor("topk_weights", (4, 2), dtype="float32", role="weight")]
    out = tensor("out", (4, 64), direction="output")
    plain = shapes("fused_moe", symbols, [*common, tensor("topk_ids", (4, 2), dtype="int32", role="index"), out],
                   description="no off-rank slots: a slot routed to another rank has the off-rank id 8")
    assert model_for("fused_moe").estimate(plain).flops_matrix == every_pair
    other = shapes("fused_moe_zero_experts_backward", symbols, [])
    from src.roofline.operators.moe import is_off_rank
    assert not is_off_rank(other)
    marked = [*common, tensor("topk_ids", (4, 2), dtype="int32", role="index", empty_id=8), out]
    assert is_off_rank(shapes("fused_moe", symbols, marked))
    assert not is_off_rank(shapes("fused_moe_biased_clamped_swiglu", symbols, marked))
    # An empty_id other than num_experts is not the off-rank id of this scheme.
    assert not is_off_rank(shapes("fused_moe", symbols, [*common, tensor("topk_ids", (4, 2), dtype="int32",
                                                                        role="index", empty_id=-1), out]))


def test_csa_compressor_indexer_counts_nothing_negative_below_one_window():
    # 3 tokens and a compress_rate of 4: no entry is complete, so no token is pooled and no query is scored. Every
    # count is zero, never negative, and the bytes are those of the inputs a correct kernel still reads and the output.
    symbols = {"batch": 1, "seq_len": 3, "compress_rate": 4, "index_topk": 8, "index_n_heads": 2,
               "index_head_dim": 16, "hidden_size": 64, "head_dim": 32, "index_q_size": 32, "q_lora_rank": 16}
    case = shapes("csa_compressor_indexer", symbols, [
        tensor("hidden_states", (1, 3, 64)), tensor("q_residual", (1, 3, 16)),
        tensor("cos", (3, 8), role="weight"), tensor("sin", (3, 8), role="weight"),
        tensor("kv_proj_weight", (64, 64), role="weight"), tensor("gate_proj_weight", (64, 64), role="weight"),
        tensor("indexer_kv_proj_weight", (32, 64), role="weight"),
        tensor("indexer_gate_proj_weight", (32, 64), role="weight"),
        tensor("indexer_q_b_proj_weight", (32, 16), role="weight"),
        tensor("indexer_scorer_weights_proj_weight", (2, 64), role="weight"),
        tensor("compressed_kv", (1, 0, 32), direction="output")])
    estimate = model_for("csa_compressor_indexer").estimate(case)
    assert all(flops == 0 for flops in estimate.flops_matrix.values())
    assert estimate.bytes_override >= 0


def test_moe_backward_with_input_major_weights_of_an_expert_parallel_rank_counts_only_its_on_rank_pairs():
    from src.roofline.generated import DATA_MODELS
    # GPT-OSS experts' backward for one rank: a slot routed to another rank's expert has the id num_experts (8),
    # which topk_ids declare as their empty_id; gate_up_proj [E, H, 2I] and down_proj [E, I, H] with biases.
    symbols = {"num_tokens": 4, "top_k": 2, "hidden_size": 64, "intermediate_size": 48, "num_experts": 8,
               "gate_up_size": 96}
    expert_w1, expert_w2 = 64 * 96 * 2 + 96 * 2, 48 * 64 * 2 + 64 * 2  # each matrix with its bias
    case = shapes("fused_moe_biased_clamped_swiglu_backward", symbols, [
        tensor("hidden_states", (4, 64)), expert("gate_up_proj", (8, 64, 96)),
        expert("gate_up_proj_bias", (8, 96)), expert("down_proj", (8, 48, 64)),
        expert("down_proj_bias", (8, 64)),
        tensor("topk_weights", (4, 2), dtype="float32", role="weight"),
        tensor("topk_ids", (4, 2), dtype="int32", role="index", empty_id=8), tensor("grad_out", (4, 64)),
        tensor("grad_hidden_states", (4, 64), direction="output"),
        tensor("grad_gate_up_proj", (8, 64, 96), direction="output"),
        tensor("grad_gate_up_proj_bias", (8, 96), direction="output"),
        tensor("grad_down_proj", (8, 48, 64), direction="output"),
        tensor("grad_down_proj_bias", (8, 64), direction="output"),
        tensor("grad_topk_weights", (4, 2), dtype="float32", direction="output")])
    inputs = 4 * 64 * 2 + 8 * 4 + 8 * 4 + 4 * 64 * 2
    outputs = 4 * 64 * 2 + 8 * (expert_w1 + expert_w2) + 8 * 4
    # Without the routing every slot may be off-rank: no product and no expert's weights read, but the weight
    # gradients are written whole.
    estimate = model_for("fused_moe_biased_clamped_swiglu_backward").estimate(case)
    assert estimate.flops_matrix == {}
    assert estimate.bytes_override == inputs + outputs
    # Three on-rank pairs on experts 0 and 3: stage 1 (2I = 96 outputs over H = 64) recomputed with its two
    # gradients, stage 2's (H = 64 outputs over I = 48) two gradients; the five off-rank slots need no product.
    _, data_model = DATA_MODELS["fused_moe_biased_clamped_swiglu_backward"]
    routed = data_model(case, {"topk_ids": FakeTensor([[0, 8], [8, 3], [8, 8], [3, 8]])})
    assert routed.flops_matrix == {"matrix_bf16": 3 * (2 * 3 * 96 * 64) + 2 * (2 * 3 * 64 * 48)}
    assert routed.bytes_override == 2 * (expert_w1 + expert_w2) + inputs + outputs
