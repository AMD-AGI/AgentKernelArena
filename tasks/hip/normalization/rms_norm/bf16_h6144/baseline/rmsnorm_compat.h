// SPDX-License-Identifier: MIT
// Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
#pragma once

// The one definition the vendored AITER RMSNorm kernel and its reduction helpers take from AITER's
// aiter_hip_common.h.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <type_traits>

// aiter_hip_common.h: the wavefront size, 64 on gfx9 (the host pass also uses 64).
struct WarpSizeValue
{
    __host__ __device__ constexpr operator int() const
    {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__GFX9__)
        return 32;
#else
        return 64;
#endif
    }
};
inline constexpr WarpSizeValue WARP_SIZE{};
