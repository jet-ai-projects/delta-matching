#pragma once

#include <cute/tensor.hpp>
#include <cutlass/gemm/collective/builders/sm90_common.inl>

namespace query_packet {

using namespace cute;
using Code = cutlass::float_e4m3_t;
using cutlass::gemm::collective::detail::ss_smem_selector;

constexpr int rows = 64;
constexpr int channels = 128;
constexpr int plane_bytes = rows * channels;
constexpr int bytes = 4 * plane_bytes;
constexpr int stages = 3;
using RawAtom = decltype(ss_smem_selector<GMMA::Major::K, Code, _64, _128>());
using TwinAtom = decltype(ss_smem_selector<GMMA::Major::K, Code, _128, _64>());
using RawLayout = decltype(tile_to_shape(RawAtom{}, Shape<_64, _128>{}));
using TwinLayout = decltype(tile_to_shape(TwinAtom{}, Shape<_128, _64>{}));
using OldRawLayout = decltype(tile_to_shape(RawAtom{}, Shape<_64, _128, _2>{}));
using OldTwinLayout = decltype(tile_to_shape(TwinAtom{}, Shape<_128, _64, _2>{}));

CUTE_HOST_DEVICE constexpr int pi(int row) {
    return (row & ~15) | ((row & 6) << 1) | ((row & 8) >> 2) | (row & 1);
}

CUTE_HOST_DEVICE constexpr int inverse_pi(int row) {
    return (row & ~15) | ((row & 12) >> 1) | ((row & 2) << 2) | (row & 1);
}

// The composed CuTe layouts carry a pointer flag. Explicitly take the logical
// offset with a zero swizzle anchor. All actual packet plane bases are 1-KiB aligned.
template<class Layout, class Coord>
CUTE_HOST_DEVICE constexpr int offset(Layout layout, Coord coord) {
    return int(layout.layout_a()(layout.layout_b()(coord)));
}

CUTE_HOST_DEVICE constexpr int raw(int row, int column) {
    return offset(RawLayout{}, make_coord(row, column));
}

CUTE_HOST_DEVICE constexpr int twin(int column, int permuted_row) {
    return offset(TwinLayout{}, make_coord(column, permuted_row));
}

} // namespace query_packet
