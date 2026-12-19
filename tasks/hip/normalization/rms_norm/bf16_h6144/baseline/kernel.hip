// SPDX-License-Identifier: MIT
// Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
//
// Vendored for AgentKernelArena from ROCm/aiter at commit fc2e5d57fb5b8ad8e7e23f7103071dde798ea618:
// the launch that aiter::rmsnorm (csrc/kernels/rmsnorm_quant_kernels.cu) makes for a bfloat16 input
// with a hidden size above 4096 and at most 6144: RMSNORM_KERNEL_DISPATCH's branch
// ADD_RMSNORM_QUANT_KERNEL_IMPL(opus::bf16_t, 256, 24, false, false), i.e. add_rmsnorm_quant_kernel
// with 256 threads per row, 24 elements per thread, no residual, no quantization and interleaved
// loads. The kernel is in rmsnorm_quant_kernel.cuh. Modifications: the host function takes ATen
// tensors instead of aiter_tensor_t and launches on the current HIP stream; the branches of the
// dispatch for other hidden sizes and dtypes are not vendored.

#include <ATen/ATen.h>
#include <c10/hip/HIPStream.h>
#include <torch/library.h>
#include <hip/hip_runtime.h>
#include <cstdint>

// AITER builds module_rmsnorm_quant with -ffast-math (aiter/jit/optCompilerConfig.json). The arena
// builds HIP sources with -O3 only, so the same floating-point options are set here for the
// vendored kernel and its headers.
#pragma float_control(push)
#pragma float_control(precise, off)
// rmsnorm_quant_kernels.cu is a torch-free translation unit and defines this before its includes.
#define AITER_NO_TORCH_TYPES
#include "rmsnorm_quant_kernel.cuh"
#pragma float_control(pop)

namespace {

constexpr int kBlockSize      = 256; // threads per row
constexpr int kThreadDataSize = 24;  // elements per thread: 256 * 24 = 6144
constexpr int kMinHidden      = 4097;
constexpr int kMaxHidden      = 6144;

using scalar_t = opus::bf16_t;

} // namespace

void run(const at::Tensor& x, const at::Tensor& weight, double epsilon, at::Tensor& out)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16 &&
                    out.scalar_type() == at::kBFloat16,
                "bfloat16 x, weight and out expected");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && weight.dim() == 1, "x [tokens, hidden], weight [hidden] expected");
    TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && weight.is_contiguous(), "contiguous tensors expected");
    const int n = static_cast<int>(x.size(1));
    const int m = static_cast<int>(x.numel() / n);
    TORCH_CHECK(n >= kMinHidden && n <= kMaxHidden, "hidden size above 4096 and at most 6144 expected");
    TORCH_CHECK(weight.size(0) == n && out.size(0) == m && out.size(1) == n, "shapes of weight and out must match x");

    // aiter::rmsnorm: no residual and no scale tensors (null pointers with stride 1), group_size 0.
    const int input_stride        = static_cast<int>(x.stride(0));
    const int out_stride          = static_cast<int>(out.stride(0));
    const int residual_in_stride  = 1;
    const int residual_out_stride = 1;
    const int group_size          = 0;
    const bool gemma_norm         = false;
    const bool shuffle_scale      = false;
    const bool emit_e8m0_scale    = false;
    scalar_t* out_ptr      = reinterpret_cast<scalar_t*>(out.data_ptr());
    scalar_t* input_ptr    = reinterpret_cast<scalar_t*>(x.data_ptr());
    scalar_t* weight_ptr   = reinterpret_cast<scalar_t*>(weight.data_ptr());
    scalar_t* residual_ptr = nullptr;
    float* scale_ptr       = nullptr;

    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    dim3 grid(m);
    dim3 block(kBlockSize);
    aiter::add_rmsnorm_quant_kernel<scalar_t, scalar_t, kBlockSize, kThreadDataSize, false, false, true, 1>
        <<<grid, block, 0, stream>>>(out_ptr, residual_ptr, scale_ptr, input_ptr, residual_ptr, weight_ptr, epsilon,
                                     gemma_norm, m, n, input_stride, residual_in_stride, residual_out_stride,
                                     out_stride, group_size, shuffle_scale, emit_e8m0_scale);
}

#define TORCH_LIBRARY_EXPAND(ns, m) TORCH_LIBRARY(ns, m)
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m)
{
    m.def("run(Tensor x, Tensor weight, float epsilon, Tensor(a!) out) -> ()", &run);
}
