#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

struct Flash_bwd_fp8_params;

struct D128QueryPacketInput {
    uint8_t const* data;
    int64_t batch_stride;
    int64_t head_stride;
    int64_t row_stride;
};

inline constexpr int D128QueryPacketRows = 64;
inline constexpr int D128QueryPacketBytes = 32768;

cudaError_t pack_d128_query_packets(D128QueryPacketInput q, D128QueryPacketInput dout,
                                   uint8_t* packets, int query_rows, int heads, int batch,
                                   cudaStream_t stream);

void run_d128_query_packet_panel(Flash_bwd_fp8_params&, cudaStream_t, uint8_t const*, bool aligned_clamp);
