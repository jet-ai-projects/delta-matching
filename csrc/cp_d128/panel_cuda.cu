/*******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/
#define DM_D128_CP_PANELS
#include "dm_flagset.h"
#include "flash_bwd_fp8v10_launch.h"
#include "kernel_query_packet.h"

template <bool AlignedClamp, bool FenceAfterDot>
void run_query_packet_p1_p2(Flash_bwd_fp8_params& params, cudaStream_t stream, uint8_t const* packet) {
    constexpr bool Is_causal = false, QueryBanded = true, TwoAxis = true;
    using Element = cutlass::float_e4m3_t;
    using ElementOut = cutlass::bfloat16_t;
    using ElementAccum = float;
    using ArchTag = cutlass::arch::Sm90;
    static constexpr int kBlockM = 64;
    static constexpr int kBlockN = 128;
    static constexpr int kHeadDim = 128;
    int const seqlen_q = params.seqlen_q;
    int const seqlen_k = params.seqlen_k;
    int const seqlen_q_rounded = params.seqlen_q_rounded;
    using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using ClusterShape = cute::Shape<_1, Int<1>, _1>;
    // NVCC's host stub may reuse a native nested CuTe type from the corresponding legacy template arguments.
    // The packet clone sets its real depth through query_packet::stages, independently of these source parameters.
    using BaseMainloop = flash::CollectiveMainloopBwdSm90Fp8RQueryPacket<2, 1, 1, false, true, true, true, FenceAfterDot>;
    using CollectiveMainloop = std::conditional_t<AlignedClamp,
        flash::CollectiveMainloopBwdSm90Fp8RAlignedClamp<BaseMainloop>, BaseMainloop>;
    using CollectiveEpilogue = flash::CollectiveEpilogueBwd<
        TileShape_MNK, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads,
        false /*Varlen*/, false /*dKV_swapAB*/, 1 /*AtomLayoutKdKV = NumMmaWarpGroups / AtomLayoutNdKV*/>;
    using Scheduler = std::conditional_t<
        Is_causal,
        flash::SingleTileBwdLPTScheduler<false /*Varlen*/, kBlockN, false /*SPT*/>,
        flash::SingleTileScheduler<false /*Varlen*/, false /*Split*/, false /*PackGQA*/, kBlockN>
    >;
    using AttnKernel = flash::enable_sm90<flash::FlashAttnBwdSm90Fp8RQueryPacket<CollectiveMainloop, CollectiveEpilogue, Scheduler>>;

    typename CollectiveMainloop::Arguments mainloop_args {
        static_cast<Element const*>(params.q_ptr),
        {seqlen_q, params.d, params.h, params.b},
        {params.q_row_stride, _1{}, params.q_head_stride, params.q_batch_stride},
        static_cast<Element const*>(params.k_ptr),
        {seqlen_k, params.d, params.h_k, params.b},
        {params.k_row_stride, _1{}, params.k_head_stride, params.k_batch_stride},
        // ## bf16-dP: the dP operands are the RAW bf16 tensors at SAGEDP=1 and the e4m3 codes otherwise.
#if FA3FP11_P1R_SAGEDP
        static_cast<typename CollectiveMainloop::ElementDp const*>(params.vraw_ptr),
        {seqlen_k, params.dv, params.h_k, params.b},
        {params.vraw_row_stride, _1{}, params.vraw_head_stride, params.vraw_batch_stride},
        static_cast<typename CollectiveMainloop::ElementDp const*>(params.doraw_ptr),
        {seqlen_q, params.dv, params.h, params.b},
        {params.doraw_row_stride, _1{}, params.doraw_head_stride, params.doraw_batch_stride},
#else
        static_cast<Element const*>(params.v_ptr),
        {seqlen_k, params.dv, params.h_k, params.b},
        {params.v_row_stride, _1{}, params.v_head_stride, params.v_batch_stride},
        static_cast<Element const*>(params.do_ptr),
        {seqlen_q, params.dv, params.h, params.b},
        {params.do_row_stride, _1{}, params.do_head_stride, params.do_batch_stride},
#endif
        static_cast<Element const*>(params.qt_ptr),
        {params.d, seqlen_q, params.h, params.b},
        {params.qt_d_stride, _1{}, params.qt_head_stride, params.qt_batch_stride},   // ## CP ring: explicit twin strides
        static_cast<Element const*>(params.kt_ptr),
        {params.d, seqlen_k, params.h_k, params.b},
        {params.kt_d_stride, _1{}, params.kt_head_stride, params.kt_batch_stride},
        static_cast<Element const*>(params.dot_ptr),
        {params.dv, seqlen_q, params.h, params.b},
        {params.dot_d_stride, _1{}, params.dot_head_stride, params.dot_batch_stride},
        params.q8s_ptr, params.k8s_ptr, params.v8s_ptr, params.do8s_ptr,
        params.nblk_q, params.nblk_k,
        static_cast<ElementAccum*>(params.dq_accum_ptr),
        {seqlen_q_rounded * params.d_rounded, params.h, params.b},
        {_1{}, seqlen_q_rounded * params.d_rounded, params.d_rounded * seqlen_q_rounded * params.h},
        static_cast<float*>(params.softmax_lse_log2_ptr),
        {seqlen_q_rounded, params.h, params.b},
        {_1{}, seqlen_q_rounded, params.h * seqlen_q_rounded},
        static_cast<float*>(params.dsoftmax_sum),
        {_1{}, seqlen_q_rounded, params.h * seqlen_q_rounded},
        1.0f,
        -1, -1, 0,
        0.0f,
        params.b,
        params.dq_semaphore,
        params.cu_seqlens_q, params.cu_seqlens_k, params.seqused_q, params.seqused_k,
        static_cast<Element*>(params.ds8_ptr), params.psi_ptr,
        QueryBanded ? params.query_band.count : cute::ceil_div(params.seqlen_q, kBlockM),
        QueryBanded ? params.query_band.key_tiles : cute::ceil_div(params.seqlen_k, kBlockN),
        params.dlt_part_ptr, params.dbg_rows_ptr, params.dbg_rowsabs_ptr,
        params.dbg_cks_ptr, params.kv_psi_only, params.query_band, packet
    };
    typename CollectiveEpilogue::Arguments epilogue_args {
        static_cast<ElementOut*>(params.dk_ptr),
        {seqlen_k, params.d, params.h, params.b},
        {params.dk_row_stride, _1{}, params.dk_head_stride, params.dk_batch_stride},
        static_cast<ElementOut*>(params.dv_ptr),
        {seqlen_k, params.dv, params.h, params.b},
        {params.dv_row_stride, _1{}, params.dv_head_stride, params.dv_batch_stride},
        params.b, params.h, params.dk_semaphore, params.dv_semaphore, params.cu_seqlens_k, params.seqused_k,
    };
    int num_blocks_n = QueryBanded ? params.query_band.key_tiles : cutlass::ceil_div(params.seqlen_k, get<1>(TileShape_MNK{}));
    if constexpr (TwoAxis && Is_causal) {
        int const key_limit = (params.query_band.begin + params.query_band.count + 1) / 2;
        num_blocks_n = std::min(num_blocks_n, key_limit - params.query_band.key_begin);
    }
    num_blocks_n = cutlass::round_up(num_blocks_n, size<1>(ClusterShape{}));
    typename flash::TileSchedulerArguments scheduler_args {
        num_blocks_n, params.h, params.b, 1 /*num_splits*/,
        params.h / params.h_k,
        params.seqlen_k,
        params.seqlen_q, params.d, params.dv, sizeof(Element),
        params.tile_count_semaphore, params.cu_seqlens_k, params.seqused_k
    };
    int device;
    cudaGetDevice(&device);
    typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args});
    dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);
    dim3 block_dims = AttnKernel::get_block_shape();
    int smem_size = AttnKernel::SharedStorageSize;
    if (smem_size >= 48 * 1024) {
        CHECK_CUDA(cudaFuncSetAttribute(cutlass::device_kernel<AttnKernel>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    if (std::getenv("DM_DEBUG")) {
        fprintf(stderr, "[delta_matching hd128] smem_size=%d grid=(%d,%d,%d) block=(%d,%d,%d)\n",
                smem_size, grid_dims.x, grid_dims.y, grid_dims.z, block_dims.x, block_dims.y, block_dims.z);
    }
    CHECK_CUTLASS(cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params, false /*launch_with_pdl*/));
    if (std::getenv("DM_DEBUG")) {
        cudaError_t e_ = cudaGetLastError();
        fprintf(stderr, "[delta_matching hd128] post-launch cudaGetLastError: %s\n", cudaGetErrorString(e_));
    }
    if (!params.kv_psi_only) { run_fq8_dq_pass2_fp11_d128<Is_causal, QueryBanded, TwoAxis>(params, stream); }
}



void run_d128_query_packet_panel(Flash_bwd_fp8_params& params, cudaStream_t stream,
                                 uint8_t const* packet, bool aligned_clamp) {
    if (aligned_clamp) { run_query_packet_p1_p2<true, false>(params, stream, packet); }
    else { run_query_packet_p1_p2<false, true>(params, stream, packet); }
}

void run_d128_two_axis_panel(Flash_bwd_fp8_params& params, cudaStream_t stream) {
    run_flash_bwd_fp11r_hd128<true, true, true>(params, stream);
}
