#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>

namespace d128_panel {

inline bool aligned_16(at::Tensor const& tensor) {
    return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0;
}

inline bool fp8_codes(at::Tensor const& tensor, c10::Device device) {
    return tensor.device() == device && tensor.scalar_type() == at::kFloat8_e4m3fn
        && tensor.dim() == 4 && tensor.stride(3) == 1;
}

// The native TMA row inputs each have one head and one batch.
inline bool valid_tma_rows(at::Tensor const& tensor, c10::Device device) {
    return fp8_codes(tensor, device) && aligned_16(tensor) && tensor.stride(1) >= tensor.size(3)
        && tensor.stride(0) % 16 == 0 && tensor.stride(1) % 16 == 0 && tensor.stride(2) % 16 == 0;
}

inline bool valid_tma_twin(at::Tensor const& tensor, c10::Device device) {
    return fp8_codes(tensor, device) && tensor.is_contiguous() && aligned_16(tensor);
}

}  // namespace d128_panel
