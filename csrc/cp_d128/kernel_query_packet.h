/*******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/
#pragma once
#include "flash_bwd_kernel_sm90_fp8r.h"
#include "mainloop_query_packet.h"
namespace flash {
template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class FlashAttnBwdSm90Fp8RQueryPacket {

public:
    static constexpr bool Is_causal = CollectiveMainloop_::Is_causal;
    static constexpr bool Is_local = CollectiveMainloop_::Is_local;
    static_assert(CollectiveMainloop_::Varlen == CollectiveEpilogue_::Varlen);
    static constexpr bool Varlen = CollectiveMainloop_::Varlen;

    using CollectiveMainloop = CollectiveMainloop_;
    using TileShape_MNK = typename CollectiveMainloop::TileShape_MNK;
    using TiledMmaSdP = typename CollectiveMainloop::TiledMmaSdP;
    using TiledMmadKV = typename CollectiveMainloop::TiledMmadKV;
    using ArchTag = typename CollectiveMainloop::ArchTag;
    using ClusterShape = typename CollectiveMainloop::ClusterShape;
    using MainloopArguments = typename CollectiveMainloop::Arguments;
    using MainloopParams = typename CollectiveMainloop::Params;
    static constexpr bool dKV_swapAB = CollectiveMainloop::dKV_swapAB;

    using CollectiveEpilogue = CollectiveEpilogue_;
    using EpilogueArguments = typename CollectiveEpilogue::Arguments;
    using EpilogueParams = typename CollectiveEpilogue::Params;

    static_assert(ArchTag::kMinComputeCapability >= 90);

    using TileScheduler = TileScheduler_;
    using TileSchedulerArguments = typename flash::TileSchedulerArguments;
    using TileSchedulerParams = typename TileScheduler::Params;

    static constexpr uint32_t NumLoadWarpGroups = 1;
    static constexpr uint32_t NumMmaWarpGroups = CUTE_STATIC_V(size(TiledMmaSdP{})) / cutlass::NumThreadsPerWarpGroup;
    static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMmaSdP{})) + (NumLoadWarpGroups * cutlass::NumThreadsPerWarpGroup);
    static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
    static_assert(NumMmaWarpGroups == 2);

    static constexpr uint32_t LoadRegisterRequirement = CollectiveMainloop::LoadRegisterRequirement;
    static constexpr uint32_t MmaRegisterRequirement = CollectiveMainloop::MmaRegisterRequirement;

    struct TensorStorageFull : cute::aligned_struct<128> {
        union {
            typename CollectiveMainloop::TensorStorage mainloop;
            typename CollectiveEpilogue::TensorStorage epilogue;
        };
    };
    struct SharedStorage {
        TensorStorageFull tensors;
        struct PipelineStorage : cute::aligned_struct<16> {
            alignas(16) cutlass::arch::ClusterTransactionBarrier barrier_KV;
            alignas(16) typename CollectiveMainloop::MainloopPipeline::SharedStorage pipeline_packet;
            alignas(16) typename TileScheduler::SharedStorage smem_scheduler;
        } pipelines;
    };
    static constexpr int SharedStorageSize = sizeof(SharedStorage);
    static_assert(SharedStorageSize <= 232448);
    static_assert(sizeof(typename CollectiveEpilogue::TensorStorage) <= 64 * 1024);
    static_assert(offsetof(typename CollectiveMainloop::TensorStorage, smem_dvacc) >= sizeof(typename CollectiveEpilogue::TensorStorage));

    struct Arguments {
        MainloopArguments mainloop{};
        EpilogueArguments epilogue{};
        cutlass::KernelHardwareInfo hw_info{};
        TileSchedulerArguments scheduler{};
    };
    struct Params {
        MainloopParams mainloop{};
        EpilogueParams epilogue{};
        cutlass::KernelHardwareInfo hw_info{};
        TileSchedulerParams scheduler{};
    };

    static Params to_underlying_arguments(Arguments const& args) {
        int sm_count = args.hw_info.sm_count;
        if (sm_count <= 0) { sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id); }
        cutlass::KernelHardwareInfo hw_info{args.hw_info.device_id, sm_count};
        return {CollectiveMainloop::to_underlying_arguments(args.mainloop),
                CollectiveEpilogue::to_underlying_arguments(args.epilogue),
                hw_info, TileScheduler::to_underlying_arguments(args.scheduler)};
    }
    static dim3 get_grid_shape(Params const& params) { return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.sm_count); }
    static dim3 get_block_shape() { return dim3(MaxThreadsPerBlock, 1, 1); }

    CUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
        static constexpr int MathThreads = NumMmaWarpGroups * cutlass::NumThreadsPerWarpGroup;
        static constexpr int CopyThreads = NumLoadWarpGroups * cutlass::NumThreadsPerWarpGroup;
        using Pipeline = typename CollectiveMainloop::MainloopPipeline;
        using State = typename Pipeline::PipelineState;

        auto& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);
        int const warp = cutlass::canonical_warp_idx_sync();
        int const group = cutlass::canonical_warp_group_idx();
        if (warp == 0 && cute::elect_one_sync()) {
            CollectiveMainloop::prefetch_tma_descriptors(params.mainloop);
            CollectiveEpilogue::prefetch_tma_descriptors(params.epilogue);
            shared_storage.pipelines.barrier_KV.init(1);
        }
        typename Pipeline::Params pipe_args;
        pipe_args.transaction_bytes = query_packet::bytes;
        pipe_args.role = group == 0 ? Pipeline::ThreadCategory::Producer : Pipeline::ThreadCategory::Consumer;
        pipe_args.is_leader = threadIdx.x == 0;
        pipe_args.num_consumers = MathThreads;
        pipe_args.num_producers = 2;
        Pipeline pipe(shared_storage.pipelines.pipeline_packet, pipe_args, ClusterShape{});
        __syncthreads();

        CollectiveMainloop mainloop;
        CollectiveEpilogue epilogue;
        TileScheduler scheduler(reinterpret_cast<typename TileScheduler::SharedStorage*>(&shared_storage.pipelines.smem_scheduler));
        if (group == 0) {
            cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();
            if (warp == 0) {
                State write = cutlass::make_producer_start_state<Pipeline>();
                for (auto tile = scheduler.template get_initial_work<true>(params.scheduler);
                     tile.is_valid(params.scheduler);
                     tile = scheduler.template get_next_work<true>(params.scheduler, tile)) {
                    auto const [key, head, batch, split] = tile.get_block_coord(params.scheduler);
                    (void)split;
                    auto block = cute::make_tuple(key + params.mainloop.query_band.key_begin, head, batch);
                    auto prefetch = [&] { scheduler.prefetch_next_work(params.scheduler, tile); };
                    mainloop.load_packets(params.mainloop, pipe, write, shared_storage, prefetch, block);
                }
                if (threadIdx.x == 0) { pipe.producer_tail(write); }
            } else if (warp == 1) {
                // The full-mask SingleTileScheduler gives this warp the same one tile as the TMA warp.
                auto const tile = scheduler.template get_initial_work<true>(params.scheduler);
                if (tile.is_valid(params.scheduler)) {
                    auto const [key, head, batch, split] = tile.get_block_coord(params.scheduler);
                    (void)split;
                    auto block = cute::make_tuple(key + params.mainloop.query_band.key_begin, head, batch);
                    mainloop.load_packet_stats(params.mainloop, pipe, shared_storage, block);
                }
            }
        } else {
            cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();
            TiledMmadKV tiled_mma_dKV;
            State read;
            mainloop.mma_init();
            scheduler.init_consumer();
            int work_index = 0;
            CUTLASS_PRAGMA_NO_UNROLL
            for (auto tile = scheduler.template get_initial_work<false>(params.scheduler);
                 tile.is_valid(params.scheduler);
                 tile = scheduler.template get_next_work<false>(params.scheduler, tile)) {
                auto const [key, head, batch, split] = tile.get_block_coord(params.scheduler);
                (void)split;
                auto block = cute::make_tuple(key + params.mainloop.query_band.key_begin, head, batch);
                Tensor dk = partition_fragment_C(tiled_mma_dKV, select<1, 2>(TileShape_MNK{}));
                Tensor dv = partition_fragment_C(tiled_mma_dKV, select<1, 2>(TileShape_MNK{}));
                bool const valid = mainloop.template mma<CollectiveMainloop::AlignedClamp>(
                    params.mainloop, pipe, read, dk, dv, threadIdx.x - CopyThreads, work_index, block, shared_storage);
                if (!CollectiveMainloop::final_query_band(params.mainloop)) { continue; }
                if (valid) {
                    epilogue.store(params.epilogue, dk, dv, shared_storage, tiled_mma_dKV,
                                   threadIdx.x - CopyThreads, block);
                } else {
                    epilogue.store_zero(params.epilogue, threadIdx.x - CopyThreads, block);
                }
            }
            epilogue.store_tail();
        }
    }
};
}
