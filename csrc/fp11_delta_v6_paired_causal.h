/*******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/
#pragma once

#include "fp11_delta_v6.h"
#include "p0_leaf_bits.h"

namespace flash {

// Square causal matched parts with two adjacent query tiles in each consumer WG.
// Inherit the original descriptor types, K/V layout and fragment shape.
struct DeltaV6PairedCausalScaleLeaf : DeltaV6<true, 4, true> {
    using Control = DeltaV6<true, 4, true>;
    static constexpr int kTilesPerWG = 2;
    static constexpr int kQueryTiles = kNWG * kTilesPerWG;
    static constexpr int kRowsCTA = kBlockM * kQueryTiles;
    static constexpr uint32_t MmaRegisterRequirement = 112;
    static constexpr uint32_t LaunchRegistersPerThread = 96;
    static_assert(MmaRegisterRequirement * NumMmaThreads + LoadRegisterRequirement * NumProducerThreads
                  <= LaunchRegistersPerThread * MaxThreadsPerBlock,
                  "D128 paired rows warpgroup requests exceed the CTA register allocation");

    using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQdO{},
        make_shape(Int<kBlockM>{}, Int<kHeadDim>{}, Int<kQueryTiles>{})));
    using SmemLayoutdO = SmemLayoutQ;
    using SmemLayoutLSE = Layout<Shape<Int<kBlockM>, Int<kQueryTiles>>, Stride<_1, Int<kBlockM>>>;
    static constexpr uint32_t TmaTransactionBytesQdO = kQueryTiles * (2 * TmaTransactionBytesQ + TmaTransactionBytesLSE);

    struct TensorStorage : aligned_struct<256> {
        array_aligned<Element, cosize_v<SmemLayoutQ>, 256> smem_q;
        array_aligned<Element, cosize_v<SmemLayoutdO>, 256> smem_do;
        array_aligned<Element, cosize_v<SmemLayoutK>, 256> smem_k;
        array_aligned<Element, cosize_v<SmemLayoutV>, 256> smem_v;
        array_aligned<ElementAccum, cosize_v<SmemLayoutLSE>, 128> smem_lse;
        array_aligned<float2, kStages * kNWG * kNbPerStage, 16> smem_scales;
    };
    struct SharedStorage {
        TensorStorage tensors;
        decltype(Control::SharedStorage::pipelines) pipelines;
    };
    static constexpr int SharedStorageSize = sizeof(SharedStorage);
    static_assert(SharedStorageSize <= 232448, "D128 paired rows exceed SM90 shared storage");

    struct RowSums {
        double numerator0 = 0.0;
        double numerator1 = 0.0;
        double mass0 = 0.0;
        double mass1 = 0.0;
    };

    // An otherwise idle producer warp prepares scale pairs while warp 0
    // issues the four existing K/V TMA boxes. Each lane owns one math WG.
    CUTLASS_DEVICE
    static void stage_scales(Params const& params, SharedStorage& shared, MainloopPipeline& pipeline_kv,
                             int p, int bidb, int bidh, int bidh_kv, int stages) {
        int const lane = threadIdx.x & 31;
        if (lane >= kNWG) { return; }
        int const bh = bidb * params.num_heads + bidh;
        int const kv_bh = bidb * get<2>(params.shape_K) + bidh_kv;
        int const qblk = (kRowsCTA / 128) * p + lane;
        float const q_scale = params.ptr_q8s[bh * params.nblk_q + qblk];
        float const do_scale = params.ptr_do8s[bh * params.nblk_q + qblk];
        auto const* k_scales = reinterpret_cast<float2 const*>(params.ptr_k8s + kv_bh * params.nblk_k);
        auto const* v_scales = reinterpret_cast<float2 const*>(params.ptr_v8s + kv_bh * params.nblk_k);
        PipelineState write = cutlass::make_producer_start_state<MainloopPipeline>();
        constexpr uint32_t participants = (1u << kNWG) - 1;
        CUTLASS_PRAGMA_NO_UNROLL
        for (int s = 0; s < stages; ++s) {
            float2 const k2 = k_scales[s], v2 = v_scales[s];
            float const dsc0 = __fmul_rn(__fmul_rn(q_scale, k2.x), float(M_LOG2E));
            float const dsc1 = __fmul_rn(__fmul_rn(q_scale, k2.y), float(M_LOG2E));
            float const dp0 = __fmul_rn(do_scale, v2.x);
            float const dp1 = __fmul_rn(do_scale, v2.y);
            // Warp 1 has no TMA leadership bit. It only waits for the slot.
            pipeline_kv.producer_acquire(write);
            int const pair = (write.index() * kNWG + lane) * kNbPerStage;
            shared.tensors.smem_scales[pair] = make_float2(dsc0, dp0);
            shared.tensors.smem_scales[pair + 1] = make_float2(dsc1, dp1);
            __syncwarp(participants);
            if (lane == 0) { cutlass::arch::ClusterBarrier::arrive(pipeline_kv.producer_get_barrier(write)); }
            ++write;
        }
    }

    CUTLASS_DEVICE
    static void produce(Params const& params, SharedStorage& shared, MainloopPipeline pipeline_kv,
                        int p, int bidb, int bidh, int bidh_kv, int stages) {
        cutlass::arch::warpgroup_reg_dealloc<LoadRegisterRequirement>();
        int const warp_idx = __shfl_sync(uint32_t(-1), (threadIdx.x / 32) % 4, 0);
        if (warp_idx == 1) {
            stage_scales(params, shared, pipeline_kv, p, bidb, bidh, bidh_kv, stages);
            return;
        }
        if (warp_idx != 0 || (threadIdx.x & 31) != 0) { return; }

        Tensor sQ = make_tensor(make_smem_ptr(shared.tensors.smem_q.data()), SmemLayoutQ{});
        Tensor sdO = make_tensor(make_smem_ptr(shared.tensors.smem_do.data()), SmemLayoutdO{});
        Tensor sK = make_tensor(make_smem_ptr(shared.tensors.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(shared.tensors.smem_v.data()), SmemLayoutV{});
        Tensor sLSE = make_tensor(make_smem_ptr(shared.tensors.smem_lse.data()), SmemLayoutLSE{});
        Tensor mQ = params.tma_load_Q.get_tma_tensor(params.shape_Q)(_, _, bidh, bidb);
        Tensor mdO = params.tma_load_dO.get_tma_tensor(params.shape_Q)(_, _, bidh, bidb);
        Tensor mK = params.tma_load_K.get_tma_tensor(params.shape_K)(_, _, bidh_kv, bidb);
        Tensor mV = params.tma_load_V.get_tma_tensor(params.shape_K)(_, _, bidh_kv, bidb);
        Tensor mLSE = make_tensor(make_gmem_ptr(params.ptr_LSE_log2), params.shape_LSE, params.stride_LSE_log2)(_, bidh, bidb);
        Tensor gQ = local_tile(mQ, select<0, 2>(TileShape_MNK{}), make_coord(_, _0{}));
        Tensor gdO = local_tile(mdO, select<0, 2>(TileShape_MNK{}), make_coord(_, _0{}));
        Tensor gLSE = local_tile(mLSE, select<0>(TileShape_MNK{}), make_coord(_));
        auto block_tma_Q = params.tma_load_Q.get_slice(_0{});
        auto block_tma_dO = params.tma_load_dO.get_slice(_0{});
        Tensor tQgQ = group_modes<0, 3>(block_tma_Q.partition_S(gQ));
        Tensor tQsQ = group_modes<0, 3>(block_tma_Q.partition_D(sQ));
        Tensor tdOgdO = group_modes<0, 3>(block_tma_dO.partition_S(gdO));
        Tensor tdOsdO = group_modes<0, 3>(block_tma_dO.partition_D(sdO));
        auto bulk_copy = Copy_Traits<SM90_BULK_COPY_AUTO>{};
        auto& barrier_q = shared.pipelines.barrier_QdO;
        auto& barQ = reinterpret_cast<cutlass::arch::ClusterTransactionBarrier::ValueType&>(barrier_q);
        barrier_q.arrive_and_expect_tx(TmaTransactionBytesQdO);
        #pragma unroll
        for (int slab = 0; slab < kQueryTiles; ++slab) {
            int const m = kQueryTiles * p + slab;
            copy(params.tma_load_Q.with(barQ, 0), tQgQ(_, m), tQsQ(_, slab));
            copy(params.tma_load_dO.with(barQ, 0), tdOgdO(_, m), tdOsdO(_, slab));
            copy(bulk_copy.with(barQ), gLSE(_, m), sLSE(_, slab));
        }

        auto kv_part = [](auto const& gX, auto const& sX_stage, auto const& tma) {
            Tensor sX_x = make_tensor(sX_stage.data(), make_layout(sX_stage.layout(), Layout<_1>{}));
            Tensor gX_x = make_tensor(gX.data(), make_layout(gX.layout(), Layout<_1>{}));
            return tma_partition(tma, _0{}, Layout<_1>{}, group_modes<0, 2>(sX_x), group_modes<0, 2>(gX_x));
        };
        PipelineState write = cutlass::make_producer_start_state<MainloopPipeline>();
        CUTLASS_PRAGMA_NO_UNROLL
        for (int s = 0; s < stages; ++s) {
            pipeline_kv.producer_acquire(write);
            auto& bar = *pipeline_kv.producer_get_barrier(write);
            #pragma unroll
            for (int j = 0; j < kNbPerStage; ++j) {
                int const n = kNbPerStage * s + j;
                int const slot = kNbPerStage * write.index() + j;
                Tensor gKj = local_tile(mK, select<1, 2>(TileShape_MNK{}), make_coord(n, _0{}));
                Tensor gVj = local_tile(mV, select<1, 2>(TileShape_MNK{}), make_coord(n, _0{}));
                auto [tKgK, tKsK] = kv_part(gKj, sK(_, _, slot), params.tma_load_K);
                auto [tVgV, tVsV] = kv_part(gVj, sV(_, _, slot), params.tma_load_V);
                copy(params.tma_load_K.with(bar, 0, TMA::CacheHintSm90::EVICT_LAST), tKgK, tKsK);
                copy(params.tma_load_V.with(bar, 0, TMA::CacheHintSm90::EVICT_LAST), tVgV, tVsV);
            }
            ++write;
        }
        pipeline_kv.producer_tail(write);
    }

    CUTLASS_DEVICE
    static void consume(Params const& params, SharedStorage& shared, MainloopPipeline pipeline_kv,
                        int p, int bh, int stages) {
        cutlass::arch::warpgroup_reg_alloc<MmaRegisterRequirement>();
        int const thread = threadIdx.x - NumProducerThreads;
        int const wg = __shfl_sync(uint32_t(-1), thread / cutlass::NumThreadsPerWarpGroup, 0);
        int const wtid = thread % cutlass::NumThreadsPerWarpGroup;
        int const first_slab = kTilesPerWG * wg;
        int const first_m = kQueryTiles * p + first_slab;

        Tensor sQ = make_tensor(make_smem_ptr(shared.tensors.smem_q.data()), SmemLayoutQ{});
        Tensor sdO = make_tensor(make_smem_ptr(shared.tensors.smem_do.data()), SmemLayoutdO{});
        Tensor sK = make_tensor(make_smem_ptr(shared.tensors.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(shared.tensors.smem_v.data()), SmemLayoutV{});
        Tensor sLSE = make_tensor(make_smem_ptr(shared.tensors.smem_lse.data()), SmemLayoutLSE{});
        TiledMmaS tiled_mma;
        auto wg_mma = tiled_mma.get_slice(_0{});
        auto thread_mma = tiled_mma.get_thread_slice(wtid);
        Tensor tSrQ = wg_mma.partition_fragment_A(sQ);
        Tensor tSrK = wg_mma.partition_fragment_B(sK);
        Tensor tdPrdO = wg_mma.partition_fragment_A(sdO);
        Tensor tdPrV = wg_mma.partition_fragment_B(sV);
        Tensor tSrS = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
        Tensor tdPrdP = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
        Tensor cS = make_identity_tensor(select<0, 1>(TileShape_MNK{}));
        Tensor tScS = thread_mma.partition_C(cS);
        Tensor tScS_rc = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol(tScS.layout()));
        int const row0 = get<0>(tScS_rc(_0{}, _0{}));
        int const row1 = get<0>(tScS_rc(_1{}, _0{}));

        auto q_ready = static_cast<cutlass::BarrierStatus>(shared.pipelines.barrier_QdO.try_wait(0));
        if (q_ready == cutlass::BarrierStatus::WaitAgain) { shared.pipelines.barrier_QdO.wait(0); }
        float const bx00 = __fmaf_rn(sLSE(row0, first_slab), float(M_LOG2E), -8.0f);
        float const bx01 = __fmaf_rn(sLSE(row1, first_slab), float(M_LOG2E), -8.0f);
        float const bx10 = __fmaf_rn(sLSE(row0, first_slab + 1), float(M_LOG2E), -8.0f);
        float const bx11 = __fmaf_rn(sLSE(row1, first_slab + 1), float(M_LOG2E), -8.0f);

        RowSums first, second;
        // Mode 0 is the original fast loop, 1 is the fully visible first tile
        // in an odd row's fringe stage, and 2 is the native diagonal tile.
        auto fold_tile = [&](auto mode, int slab, int slot, float dsc, float dp, float B0, float B1,
                             RowSums& sums, int absolute_m = 0, int absolute_n = 0) {
            constexpr int which = decltype(mode)::value;
            flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma, tSrQ(_, _, _, slab), tSrK(_, _, _, slot), tSrS);
            flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma, tdPrdO(_, _, _, slab), tdPrV(_, _, _, slot), tdPrdP);
            warpgroup_wait<1>();
            warpgroup_fence_operand(tSrS);
            if constexpr (which == 2) {
                cutlass::FastDivmod no_chunk(1);
                no_chunk.divisor = 0;
                flash::Mask<kBlockM, kBlockN, false, TiledMmaS, false> mask(
                    wtid, get<0>(params.shape_Q), get<0>(params.shape_K), -1, -1, 0,
                    no_chunk, params.qhead_per_khead_divmod);
                mask.template apply<true, true, false>(tSrS, absolute_m, absolute_n);
            }
            if constexpr (which != 0) { dsc = fmaxf(dsc, 1.17549435e-38f); }
            Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
            static_assert(decltype(size<0>(scores))::value == 2 && decltype(size<1>(scores))::value == 16);
            // The accepted full-mask tile exponent and reductions, with a separate fold per slab.
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 16; ++ni) {
                    scores(mi, ni) = __fmaf_rn(scores(mi, ni), dsc, -(mi == 0 ? B0 : B1));
                }
            }
            if constexpr (which == 2) {
                #pragma unroll
                for (int i = 0; i < size(scores); ++i) { scores(i) = __fadd_rn(scores(i), 8.0f); }
                #pragma unroll
                for (int i = 0; i < size(scores); ++i) { scores(i) = exp2f(fminf(scores(i), 12.0f)); }
            } else {
                #pragma unroll
                for (int i = 0; i < size(scores); ++i) { scores(i) = exp2f(scores(i)); }
            }
            warpgroup_wait<0>();
            warpgroup_fence_operand(tdPrdP);
            Tensor dPv = make_tensor(tdPrdP.data(), scores.layout());
            float n[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                float a0 = 0.0f, a1 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) { a0 = fmaf(scores(mi, ni), dPv(mi, ni), a0); }
                #pragma unroll
                for (int ni = 8; ni < 16; ++ni) { a1 = fmaf(scores(mi, ni), dPv(mi, ni), a1); }
                // Preserve the deployed first-half FMA and rounded second-half scale.
                n[mi] = __fmaf_rn(a0, dp, __fmul_rn(a1, dp));
            }
            float p0 = 0.0f, p1 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                p0 += scores(0, ni);
                p1 += scores(1, ni);
            }
            namespace leaf = cp8_p0_leaf;
            uint32_t const n0_bits = __float_as_uint(n[0]), n1_bits = __float_as_uint(n[1]);
            uint32_t const p0_bits = __float_as_uint(p0), p1_bits = __float_as_uint(p1);
            bool const use_reference = leaf::reference_normal_leaf(n0_bits) | leaf::reference_normal_leaf(n1_bits) |
                                       leaf::reference_normal_leaf(p0_bits) | leaf::reference_normal_leaf(p1_bits);
            if (__any_sync(0xffffffff, use_reference)) {
                sums.numerator0 += leaf::original(n[0]);
                sums.numerator1 += leaf::original(n[1]);
                sums.mass0 += leaf::original(p0);
                sums.mass1 += leaf::original(p1);
            } else {
                sums.numerator0 += leaf::widen_normal(n0_bits);
                sums.numerator1 += leaf::widen_normal(n1_bits);
                sums.mass0 += leaf::widen_normal(p0_bits);
                sums.mass1 += leaf::widen_normal(p1_bits);
            }
        };

        PipelineState read;
        int const fringe_stage = first_m / kNbPerStage;
        CUTLASS_PRAGMA_NO_UNROLL
        for (int s = 0; s < fringe_stage; ++s) {
            auto token = pipeline_kv.consumer_try_wait(read);
            pipeline_kv.consumer_wait(read, token);
            int const slot = kNbPerStage * read.index();
            int const pair = (read.index() * kNWG + wg) * kNbPerStage;
            #pragma unroll
            for (int j = 0; j < kNbPerStage; ++j) {
                float2 const scale = shared.tensors.smem_scales[pair + j];
                fold_tile(cute::Int<0>{}, first_slab, slot + j, scale.x, scale.y, bx00, bx01, first);
                fold_tile(cute::Int<0>{}, first_slab + 1, slot + j, scale.x, scale.y, bx10, bx11, second);
            }
            // Both slabs have retired every WGMMA use of K/V before this release.
            pipeline_kv.consumer_release(read);
            ++read;
        }

        // The original scalar schedule uses the floor for BOTH key tiles of
        // this stage, including the odd row's fully visible first tile.
        // The even row has no update at the second key tile.
        {
            auto token = pipeline_kv.consumer_try_wait(read);
            pipeline_kv.consumer_wait(read, token);
            int const slot = kNbPerStage * read.index();
            int const pair = (read.index() * kNWG + wg) * kNbPerStage;
            float2 const scale0 = shared.tensors.smem_scales[pair];
            float2 const scale1 = shared.tensors.smem_scales[pair + 1];
            float const lse00 = __fmul_rn(sLSE(row0, first_slab), float(M_LOG2E));
            float const lse01 = __fmul_rn(sLSE(row1, first_slab), float(M_LOG2E));
            fold_tile(cute::Int<2>{}, first_slab, slot, scale0.x, scale0.y,
                      lse00, lse01, first, first_m, first_m);
            fold_tile(cute::Int<1>{}, first_slab + 1, slot, scale0.x, scale0.y, bx10, bx11, second);
            float const lse10 = __fmul_rn(sLSE(row0, first_slab + 1), float(M_LOG2E));
            float const lse11 = __fmul_rn(sLSE(row1, first_slab + 1), float(M_LOG2E));
            fold_tile(cute::Int<2>{}, first_slab + 1, slot + 1, scale1.x, scale1.y,
                      lse10, lse11, second, first_m + 1, first_m + 1);
            pipeline_kv.consumer_release(read);
            ++read;
        }
        // Every consumer still supplies the original stage credits after
        // retiring all of its matrix work. No masked tiles enter the fold.
        CUTLASS_PRAGMA_NO_UNROLL
        for (int s = fringe_stage + 1; s < stages; ++s) {
            auto token = pipeline_kv.consumer_try_wait(read);
            pipeline_kv.consumer_wait(read, token);
            pipeline_kv.consumer_release(read);
            ++read;
        }

        auto quad_fold = [](double lane) {
            double partial = lane + __shfl_xor_sync(uint32_t(-1), lane, 1);
            return partial + __shfl_xor_sync(uint32_t(-1), partial, 2);
        };
        bool const quad_hi = (wtid & 2) != 0;
        int64_t const out = int64_t(bh) * get<0>(params.shape_Q);
        auto store = [&](int m, RowSums const& sums) {
            double const n0 = quad_fold(sums.numerator0), n1 = quad_fold(sums.numerator1);
            double const p0 = quad_fold(sums.mass0), p1 = quad_fold(sums.mass1);
            if ((wtid & 1) == 0) {
                int const r = m * kBlockM + (quad_hi ? row1 : row0);
                params.ptr_dlt[out + r] = float(quad_hi ? n1 : n0);
                params.ptr_mass[out + r] = float(quad_hi ? p1 : p0);
            }
        };
        store(first_m, first);
        store(first_m + 1, second);
    }

    CUTLASS_DEVICE
    void operator()(Params const& params, char* smem) {
        auto& shared = *reinterpret_cast<SharedStorage*>(smem);
        bool const leader = cute::elect_one_sync();
        int const warp = cutlass::canonical_warp_idx_sync();
        int const warp_group = cutlass::canonical_warp_group_idx();
        if (warp == 0 && leader) {
            prefetch_tma_descriptors(params);
            shared.pipelines.barrier_QdO.init(1);
        }
        typename MainloopPipeline::Params flags;
        flags.transaction_bytes = TmaTransactionBytesStage;
        flags.role = warp_group == 0 ? MainloopPipeline::ThreadCategory::Producer : MainloopPipeline::ThreadCategory::Consumer;
        flags.is_leader = threadIdx.x % cutlass::NumThreadsPerWarpGroup == 0;
        flags.num_consumers = NumMmaThreads;
        flags.num_producers = 2;   // TMA byte registration and scale publication
        MainloopPipeline pipeline_kv(shared.pipelines.pipeline_kv, flags, ClusterShape{});
        __syncthreads();

        int const p = params.npairs - 1 - int(blockIdx.y);
        int const bh = int(blockIdx.x);
        int const bidb = bh / params.num_heads;
        int const bidh = bh - bidb * params.num_heads;
        int const bidh_kv = params.qhead_per_khead_divmod.divide(bidh);
        int const stages = (p + 1) * (kQueryTiles / kNbPerStage);
        if (warp_group == 0) {
            produce(params, shared, pipeline_kv, p, bidb, bidh, bidh_kv, stages);
        } else {
            consume(params, shared, pipeline_kv, p, bh, stages);
        }
    }
};

static_assert(DeltaV6PairedCausalScaleLeaf::SharedStorageSize == 231936);

}  // namespace flash
