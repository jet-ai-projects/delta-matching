#include "query_packet_abi.h"
#include "query_packet_layout.h"

#include <cuda_runtime.h>

using namespace query_packet;

// Keep this kernel byte layout in sync with the standalone audited packer.
struct Input {
    uint8_t const* base;
    int64_t batch_stride;
    int64_t head_stride;
    int64_t row_stride;
};

extern "C" __global__ __launch_bounds__(256) void pack_query_packet(
    Input q, Input dout, uint8_t* packets, int tiles_per_head, int heads, int first_row) {
    int const bh = blockIdx.y;
    int const batch = bh / heads, head = bh % heads;
    int const tile_row = first_row + blockIdx.x * rows;
    uint8_t const* q_base = q.base + batch * q.batch_stride + head * q.head_stride + tile_row * q.row_stride;
    uint8_t const* do_base = dout.base + batch * dout.batch_stride + head * dout.head_stride + tile_row * dout.row_stride;
    uint8_t* packet = packets + (int64_t(bh) * tiles_per_head + blockIdx.x) * bytes;
    __shared__ uint8_t q_tile[rows][channels + 1];
    __shared__ uint8_t do_tile[rows][channels + 1];
    for (int i = threadIdx.x; i < plane_bytes; i += blockDim.x) {
        int const r = i / channels, c = i % channels;
        uint8_t const q_value = q_base[r * q.row_stride + c];
        uint8_t const do_value = do_base[r * dout.row_stride + c];
        q_tile[r][c] = q_value;
        do_tile[r][c] = do_value;
        int const address = raw(r, c);
        packet[address] = q_value;
        packet[plane_bytes + address] = do_value;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < plane_bytes; i += blockDim.x) {
        int const c = i / rows, p = i % rows;
        int const source_row = inverse_pi(p);
        int const address = twin(c, p);
        packet[2 * plane_bytes + address] = q_tile[source_row][c];
        packet[3 * plane_bytes + address] = do_tile[source_row][c];
    }
}

cudaError_t pack_d128_query_packets(D128QueryPacketInput q, D128QueryPacketInput dout,
                                   uint8_t* packets, int query_rows, int heads, int batch,
                                   cudaStream_t stream) {
    static_assert(rows == D128QueryPacketRows && bytes == D128QueryPacketBytes);
    if (!q.data || !dout.data || !packets || reinterpret_cast<uintptr_t>(packets) % 16 != 0
        || query_rows <= 0 || query_rows % rows != 0 || heads <= 0 || batch <= 0 || int64_t(batch) * heads > 65535) {
        return cudaErrorInvalidValue;
    }
    Input const q_view{q.data, q.batch_stride, q.head_stride, q.row_stride};
    Input const do_view{dout.data, dout.batch_stride, dout.head_stride, dout.row_stride};
    int const tiles = query_rows / rows;
    pack_query_packet<<<dim3(tiles, batch * heads), 256, 0, stream>>>(q_view, do_view, packets, tiles, heads, 0);
    return cudaGetLastError();
}
