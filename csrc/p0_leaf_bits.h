#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define P0_HOST_DEVICE __host__ __device__
#else
#define P0_HOST_DEVICE
#endif

namespace cp8_p0_leaf {

constexpr uint32_t sign_bit = 0x80000000u;
constexpr uint32_t magnitude_mask = 0x7fffffffu;
constexpr uint32_t infinity = 0x7f800000u;
constexpr uint32_t smallest_unscaled_normal = 0x04800000u;
constexpr uint32_t widening_scale_bias = (1023u - 127u - 8u) << 20;

P0_HOST_DEVICE constexpr bool reference_leaf(uint32_t bits) {
    uint32_t const magnitude = bits & magnitude_mask;
    // The largest magnitude below the threshold rounds to FLT_MIN on an
    // IEEE host. Preserve the device FTZ behavior through its original path.
    return magnitude >= infinity || magnitude == smallest_unscaled_normal - 1;
}

P0_HOST_DEVICE constexpr uint64_t scaled_bits(uint32_t bits) {
    uint32_t const magnitude = bits & magnitude_mask;
    uint32_t const sign = bits & sign_bit;
    bool const normal = magnitude >= smallest_unscaled_normal;
    uint32_t const high = normal ? (sign | ((magnitude >> 3) + widening_scale_bias)) : sign;
    uint32_t const low = normal ? bits << 29 : 0;
    return (uint64_t(high) << 32) | low;
}

P0_HOST_DEVICE constexpr bool reference_normal_leaf(uint32_t bits) {
    uint32_t const magnitude = bits & magnitude_mask;
    return magnitude - smallest_unscaled_normal >= infinity - smallest_unscaled_normal;
}

P0_HOST_DEVICE constexpr uint64_t normal_scaled_bits(uint32_t bits) {
    uint32_t const high = (bits & sign_bit) | (((bits & magnitude_mask) >> 3) + widening_scale_bias);
    return (uint64_t(high) << 32) | (bits << 29);
}

#if defined(__CUDACC__)

__device__ __forceinline__ double original(float leaf) {
    return static_cast<double>(__fmul_rn(leaf, 0x1p-8f));
}

__device__ __forceinline__ double widen(uint32_t bits) {
    return __longlong_as_double(static_cast<long long>(scaled_bits(bits)));
}

__device__ __forceinline__ double widen_normal(uint32_t bits) {
    return __longlong_as_double(static_cast<long long>(normal_scaled_bits(bits)));
}

#endif

}  // namespace cp8_p0_leaf

#undef P0_HOST_DEVICE
