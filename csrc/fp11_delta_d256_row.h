#pragma once

// Included after fp11_delta.h in the isolated D256 matched-delta translation unit.
namespace flash {

template <bool IsCausal>
struct DeltaD256Row {
    using Base = DeltaV4N<IsCausal>;
    using Element = typename Base::Element;
    using TiledMmaS = typename Base::TiledMmaS;
    using TiledMmaS2 = typename Base::TiledMmaS2;
    using ClusterShape = typename Base::ClusterShape;
    using TileShape = typename Base::TileShape_MNK;
    using TileShapeKTma = typename Base::TileShapeKTma;
    using SmemLayoutKTma = typename Base::SmemLayoutKTma;
    using ShapeQKV = typename Base::ShapeQKV;
    using ShapeLSE = typename Base::ShapeLSE;
    using StrideLSE = typename Base::StrideLSE;
    using TMA_QdO = typename Base::TMA_QdO;
    using TMA_K = typename Base::TMA_K;

    static constexpr int kBlockM = Base::kBlockM;
    static constexpr int kBlockN = Base::kBlockN;
    static constexpr int kHeadDim = Base::kHeadDim;
    static constexpr int kKeyBlocksPerStage = Base::kNbPerWG;
    static constexpr int kStages = 2;
    static constexpr int kNConsumerWG = Base::NumMmaWarpGroups;
    static constexpr int MaxThreadsPerBlock = Base::MaxThreadsPerBlock;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    using SmemLayoutQ = decltype(tile_to_shape(typename Base::SmemLayoutAtomQdO{},
        make_shape(Int<kBlockM>{}, Int<kHeadDim>{}, Int<kNConsumerWG>{})));
    using SmemLayoutK = decltype(tile_to_shape(typename Base::SmemLayoutAtomK{},
        make_shape(Int<Base::kWGN>{}, Int<kHeadDim>{}, Int<kStages>{})));
    using SmemLayoutLSE = Layout<Shape<Int<kBlockM>, Int<kNConsumerWG>>, Stride<_1, Int<kBlockM>>>;
    using MainloopPipeline = cutlass::PipelineTmaAsync<kStages>;
    using PipelineState = typename MainloopPipeline::PipelineState;

    struct TensorStorage : cute::aligned_struct<1024> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, 1024> q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, 1024> dout;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, 1024> k;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, 1024> v;
        cute::array_aligned<float, cute::cosize_v<SmemLayoutLSE>, 128> lse;
    };
    struct SharedStorage {
        TensorStorage tensors;
        alignas(16) cutlass::arch::ClusterTransactionBarrier barrier_q;
        alignas(16) typename MainloopPipeline::SharedStorage pipeline_kv;
    };
    static constexpr int SharedStorageSize = sizeof(SharedStorage);
    static_assert(SharedStorageSize <= 232448, "D256 row delta exceeds SM90 shared memory");
    static_assert(cute::cosize_v<SmemLayoutK> == kStages * Base::kWGBytes);

    struct Params {
        ShapeQKV shape_q, shape_k;
        cutlass::FastDivmod qhead_per_khead_divmod;
        TMA_QdO tma_q, tma_dout;
        TMA_K tma_k, tma_v;
        float const* q_scale;
        float const* k_scale;
        float const* v_scale;
        float const* dout_scale;
        float const* lse;
        ShapeLSE shape_lse;
        StrideLSE stride_lse;
        float* delta;
        float* mass;
    };

    CUTLASS_DEVICE
    void operator()(Params const& params, char* smem_buf) {
        auto& storage = *reinterpret_cast<SharedStorage*>(smem_buf);
        int const lane_elected = cute::elect_one_sync();
        int const warp = cutlass::canonical_warp_idx_sync();
        int const wg = cutlass::canonical_warp_group_idx();
        int const wtid = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
        if (warp == 0 && lane_elected) {
            cute::prefetch_tma_descriptor(params.tma_q.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_dout.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_k.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_v.get_tma_descriptor());
        }

        typename MainloopPipeline::Params pipeline_params;
        pipeline_params.transaction_bytes = 2 * Base::kWGBytes;
        pipeline_params.role = wg == 0
            ? MainloopPipeline::ThreadCategory::Producer
            : MainloopPipeline::ThreadCategory::Consumer;
        pipeline_params.is_leader = wtid == 0;
        pipeline_params.num_consumers = Base::NumMmaThreads;
        if (warp == 0 && lane_elected) {
            storage.barrier_q.init(1);
        }
        MainloopPipeline pipeline(storage.pipeline_kv, pipeline_params, ClusterShape{});
        __syncthreads();

        // One batch. Head runs fastest so every head of a long causal row block launches together.
        int const head = int(blockIdx.x);
        int const kv_head = params.qhead_per_khead_divmod.divide(head);
        int const seqlen_q = get<0>(params.shape_q);
        int const seqlen_k = get<0>(params.shape_k);
        int const q_blocks = seqlen_q / kBlockM;
        int const k_blocks = seqlen_k / kBlockN;
        int const first_m = (int(gridDim.y) - 1 - int(blockIdx.y)) * kNConsumerWG;
        constexpr int consumer_groups = kNConsumerWG;
        int const active_wgs = min(consumer_groups, q_blocks - first_m);
        int const key_limit = IsCausal ? min(k_blocks, first_m + active_wgs) : k_blocks;
        int const stages = (key_limit + kKeyBlocksPerStage - 1) / kKeyBlocksPerStage;

        Tensor sQ = make_tensor(make_smem_ptr(storage.tensors.q.data()), SmemLayoutQ{});
        Tensor sdO = make_tensor(make_smem_ptr(storage.tensors.dout.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(storage.tensors.k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(storage.tensors.v.data()), SmemLayoutK{});
        Tensor sLSE = make_tensor(make_smem_ptr(storage.tensors.lse.data()), SmemLayoutLSE{});
        if (wg == 0) {
            cutlass::arch::warpgroup_reg_dealloc<Base::LoadRegisterRequirement>();
            if (warp != 0 || !lane_elected) {
                return;
            }
            Tensor mQ = params.tma_q.get_tma_tensor(params.shape_q)(_, _, head, 0);
            Tensor mdO = params.tma_dout.get_tma_tensor(params.shape_q)(_, _, head, 0);
            Tensor mK = params.tma_k.get_tma_tensor(params.shape_k)(_, _, kv_head, 0);
            Tensor mV = params.tma_v.get_tma_tensor(params.shape_k)(_, _, kv_head, 0);
            Tensor mLSE = make_tensor(make_gmem_ptr(params.lse), params.shape_lse, params.stride_lse)(_, head, 0);
            Tensor gQ = local_tile(mQ, select<0, 2>(TileShape{}), make_coord(_, _0{}));
            Tensor gdO = local_tile(mdO, select<0, 2>(TileShape{}), make_coord(_, _0{}));
            Tensor gLSE = local_tile(mLSE, select<0>(TileShape{}), make_coord(_));
            auto q_tma = params.tma_q.get_slice(_0{});
            auto dout_tma = params.tma_dout.get_slice(_0{});
            Tensor tQgQ = group_modes<0, 3>(q_tma.partition_S(gQ));
            Tensor tQsQ = group_modes<0, 3>(q_tma.partition_D(sQ));
            Tensor tdOgdO = group_modes<0, 3>(dout_tma.partition_S(gdO));
            Tensor tdOsdO = group_modes<0, 3>(dout_tma.partition_D(sdO));

            auto& q_barrier = reinterpret_cast<cutlass::arch::ClusterTransactionBarrier::ValueType&>(storage.barrier_q);
            storage.barrier_q.arrive_and_expect_tx(active_wgs * Base::TmaTransactionBytesStage);
            auto bulk_copy = Copy_Traits<SM90_BULK_COPY_AUTO>{};
            #pragma unroll
            for (int i = 0; i < kNConsumerWG; ++i) {
                if (i < active_wgs) {
                    copy(params.tma_q.with(q_barrier, 0), tQgQ(_, first_m + i), tQsQ(_, i));
                    copy(params.tma_dout.with(q_barrier, 0), tdOgdO(_, first_m + i), tdOsdO(_, i));
                    copy(bulk_copy.with(q_barrier), gLSE(_, first_m + i), sLSE(_, i));
                }
            }

            auto kv_part = [&](auto const& g, auto const& s, auto const& tma) {
                Tensor dst = make_tensor(s.data(), make_layout(s.layout(), Layout<_1>{}));
                Tensor src = make_tensor(g.data(), make_layout(g.layout(), Layout<_1>{}));
                return tma_partition(tma, _0{}, Layout<_1>{}, group_modes<0, 2>(dst), group_modes<0, 2>(src));
            };
            PipelineState write = cutlass::make_producer_start_state<MainloopPipeline>();
            CUTLASS_PRAGMA_NO_UNROLL
            for (int stage = 0; stage < stages; ++stage) {
                pipeline.producer_acquire(write);
                auto& bar = *pipeline.producer_get_barrier(write);
                #pragma unroll
                for (int j = 0; j < kKeyBlocksPerStage; ++j) {
                    // An odd key tail still fills both WGMMA halves. Its duplicate is excluded from the fold.
                    int const n = min(stage * kKeyBlocksPerStage + j, k_blocks - 1);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        int const offset = write.index() * Base::kWGBytes + h * Base::kHalfBytes + j * Base::kBoxBytes;
                        Tensor sKb = make_tensor(make_smem_ptr(storage.tensors.k.data() + offset), SmemLayoutKTma{});
                        Tensor sVb = make_tensor(make_smem_ptr(storage.tensors.v.data() + offset), SmemLayoutKTma{});
                        Tensor gKb = local_tile(mK, select<1, 2>(TileShapeKTma{}), make_coord(n, h));
                        Tensor gVb = local_tile(mV, select<1, 2>(TileShapeKTma{}), make_coord(n, h));
                        auto [tKgK, tKsK] = kv_part(gKb, sKb, params.tma_k);
                        auto [tVgV, tVsV] = kv_part(gVb, sVb, params.tma_v);
                        copy(params.tma_k.with(bar, 0, TMA::CacheHintSm90::EVICT_LAST), tKgK, tKsK);
                        copy(params.tma_v.with(bar, 0, TMA::CacheHintSm90::EVICT_LAST), tVgV, tVsV);
                    }
                }
                ++write;
            }
            pipeline.producer_tail(write);
            return;
        }

        cutlass::arch::warpgroup_reg_alloc<Base::MmaRegisterRequirement>();
        int const q_slot = __shfl_sync(0xffffffff, wg - 1, 0);
        int const m = first_m + q_slot;
        PipelineState read;
        if (q_slot >= active_wgs) {
            // A missing query warpgroup still returns every K/V stage to the producer.
            CUTLASS_PRAGMA_NO_UNROLL
            for (int stage = 0; stage < stages; ++stage) {
                pipeline.consumer_wait(read, pipeline.consumer_try_wait(read));
                pipeline.consumer_release(read);
                ++read;
            }
            return;
        }
        storage.barrier_q.wait(0);

        TiledMmaS tiled_mma;
        TiledMmaS2 tiled_mma2;
        auto mma = tiled_mma2.get_slice(_0{});
        Tensor rQ = mma.partition_fragment_A(sQ);
        Tensor rdO = mma.partition_fragment_A(sdO);
        Tensor rK = mma.partition_fragment_B(sK);
        Tensor rV = mma.partition_fragment_B(sV);
        Tensor cS = cute::make_identity_tensor(select<0, 1>(TileShape{}));
        Tensor tScS = tiled_mma.get_thread_slice(wtid).partition_C(cS);
        Tensor row_coords = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol(tScS.layout()));
        int const row0 = get<0>(row_coords(_0{}, _0{}));
        int const row1 = get<0>(row_coords(_1{}, _0{}));
        float const lse0 = __fmul_rn(sLSE(row0, q_slot), float(M_LOG2E));
        float const lse1 = __fmul_rn(sLSE(row1, q_slot), float(M_LOG2E));

        cutlass::FastDivmod chunk_divmod(1);
        chunk_divmod.divisor = 0;
        flash::Mask<kBlockM, kBlockN, false, TiledMmaS, false> mask(
            wtid, seqlen_q, seqlen_k, -1, -1, 0, chunk_divmod, params.qhead_per_khead_divmod);
        float const q_scale = params.q_scale[int64_t(head) * q_blocks + m];
        float const dout_scale = params.dout_scale[int64_t(head) * q_blocks + m];
        float const* k_scale = params.k_scale + int64_t(kv_head) * k_blocks * Base::kScalesPerNb;
        float const* v_scale = params.v_scale + int64_t(kv_head) * k_blocks * Base::kScalesPerNb;
        int const count = IsCausal ? min(k_blocks, m + 1) : k_blocks;
        constexpr float kFq8MoE = 8.0f;
        constexpr float kFq8MoInv = 1.0f / 256.0f;
        double numerator[2] = {0.0, 0.0};
        double mass[2] = {0.0, 0.0};

        auto exp_step = [&](auto& rS, int n, float dsc0, float dsc1) {
            Tensor scores = make_tensor(rS.data(), flash::convert_layout_acc_rowcol(rS.layout()));
            static_assert(decltype(size<0>(scores))::value == 2 && decltype(size<1>(scores))::value == 16);
            if (IsCausal && (n + 1) * kBlockN > m * kBlockM) {
                mask.template apply<true, IsCausal, false>(rS, m, n);
                dsc0 = fmaxf(dsc0, 1.17549435e-38f);
                dsc1 = fmaxf(dsc1, 1.17549435e-38f);
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                float const lse_scaled = mi == 0 ? lse0 : lse1;
                #pragma unroll
                for (int ni = 0; ni < 16; ++ni) {
                    float const dsc = (ni >> 3) == 0 ? dsc0 : dsc1;
                    scores(mi, ni) = exp2f(fminf(scores(mi, ni) * dsc - lse_scaled + kFq8MoE, kFq8MoE + 4.0f));
                }
            }
        };

        auto fold_tile = [&](auto& rS, auto& rdP, float dp0, float dp1) {
            Tensor scores = make_tensor(rS.data(), flash::convert_layout_acc_rowcol(rS.layout()));
            Tensor dPv = make_tensor(rdP.data(), scores.layout());
            flash::SumOp<float> sum;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                float a0 = 0.f, a1 = 0.f;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    a0 = fmaf(scores(mi, ni), dPv(mi, ni) * dp0, a0);
                }
                #pragma unroll
                for (int ni = 8; ni < 16; ++ni) {
                    a1 = fmaf(scores(mi, ni), dPv(mi, ni) * dp1, a1);
                }
                a0 = flash::Allreduce<4>::run(a0, sum);
                a1 = flash::Allreduce<4>::run(a1, sum);

                float p0 = 0.f, p1 = 0.f;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    p0 += scores(mi, ni);
                    p1 += scores(mi, ni + 8);
                }
                p0 = flash::Allreduce<4>::run(p0, sum);
                p1 = flash::Allreduce<4>::run(p1, sum);
                if ((wtid & 3) == 0) {
                    // Match the V4N FP32 store and pass-0.5's ascending n, half-0, half-1 fold.
                    numerator[mi] = __dadd_rn(numerator[mi], double(a0 * kFq8MoInv));
                    numerator[mi] = __dadd_rn(numerator[mi], double(a1 * kFq8MoInv));
                    mass[mi] = __dadd_rn(mass[mi], double(p0 * kFq8MoInv));
                    mass[mi] = __dadd_rn(mass[mi], double(p1 * kFq8MoInv));
                }
            }
        };

        Tensor rS = partition_fragment_C(tiled_mma2, Shape<Int<kBlockM>, Int<Base::kWGN>>{});
        Tensor rdP = partition_fragment_C(tiled_mma2, Shape<Int<kBlockM>, Int<Base::kWGN>>{});
        auto layout64 = partition_fragment_C(tiled_mma, select<0, 1>(TileShape{})).layout();
        constexpr int fragment_size = decltype(size(layout64))::value;
        static_assert(fragment_size * 2 == decltype(size(rS))::value);
        Tensor rS0 = make_tensor(rS.data(), layout64);
        Tensor rS1 = make_tensor(rS.data() + fragment_size, layout64);
        Tensor rdP0 = make_tensor(rdP.data(), layout64);
        Tensor rdP1 = make_tensor(rdP.data() + fragment_size, layout64);

        auto exp_half = [&](auto& scores, int n) {
            float const* scales = k_scale + Base::kScalesPerNb * n;
            exp_step(scores, n, q_scale * scales[0] * float(M_LOG2E), q_scale * scales[1] * float(M_LOG2E));
        };
        auto fold_half = [&](auto& scores, auto& dp, int n) {
            float const* scales = v_scale + Base::kScalesPerNb * n;
            fold_tile(scores, dp, dout_scale * scales[0], dout_scale * scales[1]);
        };
        CUTLASS_PRAGMA_NO_UNROLL
        for (int stage = 0; stage < stages; ++stage) {
            pipeline.consumer_wait(read, pipeline.consumer_try_wait(read));
            int const slot = read.index();
            int const n = stage * kKeyBlocksPerStage;
            flash::gemm<true, -1>(tiled_mma2, rQ(_, _, _, q_slot), rK(_, _, _, slot), rS);
            flash::gemm<true, -1>(tiled_mma2, rdO(_, _, _, q_slot), rV(_, _, _, slot), rdP);
            warpgroup_wait<1>();
            warpgroup_fence_operand(rS);
            exp_half(rS0, n);
            if (n + 1 < count) {
                exp_half(rS1, n + 1);
            }
            warpgroup_wait<0>();
            warpgroup_fence_operand(rdP);
            pipeline.consumer_release(read);
            ++read;
            fold_half(rS0, rdP0, n);
            if (n + 1 < count) {
                fold_half(rS1, rdP1, n + 1);
            }
            warpgroup_fence_operand(rS);
            warpgroup_fence_operand(rdP);
        }
        if ((wtid & 3) == 0) {
            int64_t const offset = int64_t(head) * seqlen_q + m * kBlockM;
            params.delta[offset + row0] = float(numerator[0]);
            params.delta[offset + row1] = float(numerator[1]);
            params.mass[offset + row0] = float(mass[0]);
            params.mass[offset + row1] = float(mass[1]);
        }
    }
};

}  // namespace flash

template <bool IsCausal>
void run_flash_delta_d256_row(Flash_bwd_fp8_params& params, cudaStream_t stream) {
    using namespace cute;
    using Kernel = flash::DeltaD256Row<IsCausal>;
    using Element = typename Kernel::Element;
    int const nq = params.seqlen_q;
    int const nk = params.seqlen_k;
    typename Kernel::ShapeQKV shape_q = make_shape(nq, params.d, params.h, params.b);
    typename Kernel::ShapeQKV shape_k = make_shape(nk, params.d, params.h_k, params.b);
    Tensor mQ = make_tensor(make_gmem_ptr(static_cast<Element const*>(params.q_ptr)), shape_q,
        make_stride(params.q_row_stride, _1{}, params.q_head_stride, params.q_batch_stride));
    Tensor mdO = make_tensor(make_gmem_ptr(static_cast<Element const*>(params.do_ptr)), shape_q,
        make_stride(params.do_row_stride, _1{}, params.do_head_stride, params.do_batch_stride));
    Tensor mK = make_tensor(make_gmem_ptr(static_cast<Element const*>(params.k_ptr)), shape_k,
        make_stride(params.k_row_stride, _1{}, params.k_head_stride, params.k_batch_stride));
    Tensor mV = make_tensor(make_gmem_ptr(static_cast<Element const*>(params.v_ptr)), shape_k,
        make_stride(params.v_row_stride, _1{}, params.v_head_stride, params.v_batch_stride));
    auto q_tile = take<0, 2>(typename Kernel::SmemLayoutQ{});
    typename Kernel::TMA_QdO tma_q = make_tma_copy_A_sm90(
        cute::SM90_TMA_LOAD{}, mQ, q_tile, typename Kernel::TileShape{}, typename Kernel::ClusterShape{});
    typename Kernel::TMA_QdO tma_dout = make_tma_copy_A_sm90(
        cute::SM90_TMA_LOAD{}, mdO, q_tile, typename Kernel::TileShape{}, typename Kernel::ClusterShape{});
    typename Kernel::TMA_K tma_k = make_tma_copy_B_sm90(
        cute::SM90_TMA_LOAD{}, mK, typename Kernel::SmemLayoutKTma{}, typename Kernel::TileShapeKTma{},
        typename Kernel::ClusterShape{});
    typename Kernel::TMA_K tma_v = make_tma_copy_B_sm90(
        cute::SM90_TMA_LOAD{}, mV, typename Kernel::SmemLayoutKTma{}, typename Kernel::TileShapeKTma{},
        typename Kernel::ClusterShape{});
    typename Kernel::Params kernel_params{
        shape_q, shape_k, cutlass::FastDivmod(params.h / params.h_k),
        tma_q, tma_dout, tma_k, tma_v,
        params.q8s_ptr, params.k8s_ptr, params.v8s_ptr, params.do8s_ptr,
        static_cast<float const*>(params.softmax_lse_log2_ptr),
        make_shape(nq, params.h, params.b), make_stride(_1{}, int64_t(nq), int64_t(params.h) * nq),
        params.dlt_ptr, params.dlt_mass_ptr,
    };
    constexpr int q_tile_rows = Kernel::kNConsumerWG * Kernel::kBlockM;
    dim3 grid(params.h, (nq + q_tile_rows - 1) / q_tile_rows, 1);
    auto kernel = cutlass::device_kernel<Kernel>;
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Kernel::SharedStorageSize));
    kernel<<<grid, Kernel::MaxThreadsPerBlock, Kernel::SharedStorageSize, stream>>>(kernel_params);
    CHECK_CUDA(cudaGetLastError());
}
