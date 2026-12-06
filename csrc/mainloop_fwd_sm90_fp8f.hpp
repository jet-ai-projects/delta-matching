/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include "cutlass/pipeline/pipeline.hpp"

#include "cute/tensor.hpp"

#include "cutlass/gemm/collective/builders/sm90_common.inl"

#include "named_barrier.hpp"
#include "seqlen.h"
#include "block.h"
#include "mask.h"
#include "pack_gqa.h"
#include "paged_kv.h"
#include "rotary.h"
#include "utils.h"
#include "sm90_pipeline_no_cluster.hpp"

#ifndef FA3FP11_D256_SCPRE
#define FA3FP11_D256_SCPRE 1
#endif
#ifndef FA3FP11_D256_ALPHADEF
#define FA3FP11_D256_ALPHADEF 1
#endif
#ifndef FA3FP11_M16_FWDIL
#define FA3FP11_M16_FWDIL 0
#endif
// ## FP11-M17 forward probes under the FAITHFUL constraint (codes bitwise; O bitwise or accumulation-order class):
//   FA3FP11_M17_FASKIP  alpha-skip: the per-tile rescale_o(tOrO, alpha) is skipped when every row of the warp has
//                       alpha == 1.0f exactly (the running max did not move); x * 1.0f == x, so O is BITWISE.
//   FA3FP11_M17_FWDIL2  the M16 FWDIL schedule (NSPLIT=4: two 32-register PV temps driven as two interleaved rho
//                       chains so each temp's rescale overlaps the other's gemm) re-implemented INLINE (a macro, no
//                       lambda-captured fragments: M16's version demoted the temps to local memory).  Every temp
//                       sees the M10 op sequence on its own elements: O BITWISE (M16 probe digits identical).
//   FA3FP11_M17_FWDG4   four INDEPENDENT per-group zero-init temps per slab (NSPLIT=8: 16-register temps, m64n32k32 RS
//                       atoms): the four group gemms of a slab are issued back to back with no rescale between them,
//                       then folded O += D_g * w_g (w_g = sigma_g * v8s_g, the kGroupsPerPromote == 1 realization) with
//                       four FMAs per element.  Codes bitwise; O = ACCUMULATION-ORDER class (the group products are
//                       folded directly instead of through the rho-rescaled temp): gated at ulp level + the twin gates.

namespace flash {

using namespace cute;

template <int Stages, class ClusterShape_, class TileShape_MNK_, int kHeadDimV, class Element_, class ElementAccum_, class ArchTag_,
        bool Is_causal_, bool Is_local_, bool Has_softcap_, bool Varlen_, bool PagedKVNonTMA_, bool AppendKV_, bool HasQv_,
        bool MmaPV_is_RS, bool IntraWGOverlap, bool PackGQA_, bool Split_, bool V_colmajor_, bool VTwin_ = false>
struct CollectiveMainloopFwdSm90Fp8F {
    // ## FQ8F (delta_matching): the FAITHFUL forward.  Fork of fa3fp8's
    // CollectiveMainloopFwdSm90Fp8 that replaces FA3's constant-basis
    // (Max_offset=8) P-hat and its pairwise V-fold with the DEPLOYED Triton
    // realization's per-row, per-32-key P-hat basis (softmax_fq8f.h), so that
    // the fp8 forward reproduces the Triton reference implementation rather
    // than merely matching its distance to exact fp32.
    //
    // ---------------------------------------------------------------------
    // V3-TILEPROMOTE: PROMOTE ONCE PER 128-KEY TILE (requirements option 3)
    // ---------------------------------------------------------------------
    // Groups g = 0..3 are the four 32-key sub-blocks of a 128-key tile: one
    // fp8 wgmma k-atom, one k8s/v8s scale block, and one P-hat basis each.
    // With m the running row max, softmax_fq8f.h produces per row
    //     ms_g   (log2 units)     C_g = e4m3( exp2(S*l2 - ms_g) )
    // and the TRUE contribution of group g to the numerator, in units of
    // exp(-m), is
    //     w_g * D_g,    D_g = (C_g . V8_g)  the raw wgmma output,
    //     w_g = sigma_g * v8sc_g,  sigma_g = 2^(ms_g - m*l2).
    //
    // THE DEFECT THIS FIXES.  The parent fa3fp8_ff accumulated all four D_g
    // straight into tOrO with GMMA::ScaleOut::One, i.e. the Hopper fp8 tensor
    // core RE-QUANTISED the whole running numerator to its ~13-14 effective
    // mantissa bits once per 32-key group, 256 times over an 8192-key row.
    // Measured (an fp64 reference built from the kernel's own
    // fp8 codes): ff_ACC 3.06e-2 on real activations against the deployed
    // Triton realization's 2.70e-2 -- 9x larger than the fp8 QUANTIZATION
    // error itself (3.41e-3).  torch._scaled_mm shows the same accumulate at
    // 1.22e-4 flat in K, and 4.22e-5 when the reduction is split into
    // zero-initialised chunks summed in fp32.
    //
    // THE FIX.  Each 128-key tile's product is formed in a ZERO-INITIALISED
    // second accumulator tOrD (the g=0 sub-gemm carries zero_init=true), so the
    // tensor core's rounding is committed relative to the TILE partial and
    // never to the running total, and tOrO is advanced only by fp32 CUDA-core
    // FMAs.  The four per-32-key bases are still applied, each to its own
    // contribution, INSIDE the temp: the same three rho rescales the old
    // in-place rotation used, now on tOrD, since
    //     rho_g = w_{g-1}/w_g = 2^(ms_{g-1} - ms_g) * v8sc_{g-1}/v8sc_g
    // gives, after group 3,
    //     tOrD = (((D_0 rho_1 + D_1) rho_2 + D_2) rho_3 + D_3) = sum_g D_g w_g / w_3
    // because rho_1 rho_2 rho_3 = w_0/w_3, etc.  One promote per tile then does
    //     tOrO += tOrD * w_3,     w_3 = basis_last(v8sc_3)   (per row, on CUDA cores)
    // The CODES and the per-32-key P-hat basis are BIT-IDENTICAL to the parent:
    // this is not the ROT128 variant, which merges four groups onto one basis
    // and is a convention change worth 4e-3.
    //
    // ALPHA IS BACK, AND IT BELONGS ON BOTH.  tOrO now always holds the true
    // numerator in exp(-m_run) units, so the cross-tile step is upstream's
    // online-softmax rescale, tOrO *= alpha with alpha = scores_scale, applied
    // exactly once per tile boundary.  The old rho_0 cross-tile rebase is gone.
    // The invariant that survives, and the one that actually matters, is that
    // no P-HAT BASIS quantity (ms_g, v8sc_g) may ever reach row_sum: alpha is
    // not a basis quantity, it is the online-softmax rescale, and upstream
    // applies it to the denominator too (softmax_fq8f.h:195, untouched).
    //
    // BOUNDEDNESS.  Inside the temp, ms_g >= m*l2 - B - log2(448) by the clamp
    // in softmax_fq8f.h and ms_{g-1} <= m*l2 - log2(448) always, so
    //     rho_g <= 2^B * (v8sc_{g-1}/v8sc_g)
    // per step and the temp's excursion is bounded by ~B + (V-scale spread)
    // binades over at most three steps, versus the old chain's unbounded-length
    // rotation.  w_3 itself lies in [v8sc_3 * 2^-B / 448, v8sc_3 / 448], B
    // binades wide, and the clamp keeps it FINITE for a fully masked group
    // (gm_g = -inf), so the promote computes 0 * finite = 0 rather than NaN.
    //
    // finalize() reverts to upstream's SCALAR form: O = tOrO / l.
    //
    // WHAT IS DELETED vs the shipped forward: the pairwise V-fold
    // (P-hat *= v8sc_g / max(v8sc pair)).  It multiplies the codes by a
    // NON-dyadic ratio, i.e. it is a P-hat convention change in its own right,
    // measured at 1.9e-2 against a faithful basis.  Its two 2-atom PV chains
    // become four 1-atom chains, which is also the cadence a per-32-key P-hat
    // basis requires: merging two groups onto one basis is algebraically a
    // 64-key P-hat window, measured at 1.55e-2, three times the whole budget.
    //
    // KEPT UNCHANGED: fq8_descale (per-element q8sc*k8sc[g] before the softmax,
    // after the mask so -inf survives), the operand codes and their 64/32-row
    // scale granularity, the causal tile order, the natural-log LSE.
    static_assert(cute::is_same_v<Element_, cutlass::float_e4m3_t>, "delta_matching fwd: e4m3 only");

    static constexpr int kStages = Stages;
    using ClusterShape = ClusterShape_;
    using TileShape_MNK = TileShape_MNK_;
    using TileShape_MNK_PV = Shape<decltype(get<0>(TileShape_MNK{})), Int<kHeadDimV>, decltype(get<1>(TileShape_MNK{}))>;
    using TileShape_MNK_QV = Shape<decltype(get<0>(TileShape_MNK{})), decltype(get<1>(TileShape_MNK{})), Int<kHeadDimV>>;
    using Element = Element_;
    using ElementAccum = ElementAccum_;
    using ArchTag = ArchTag_;
    static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;;
    static constexpr bool Is_causal = Is_causal_;
    static constexpr bool Is_local = Is_local_;
    static constexpr bool Has_softcap = Has_softcap_;
    static constexpr bool Varlen = Varlen_;
    static constexpr bool PagedKVNonTMA = PagedKVNonTMA_;
    static constexpr bool AppendKV = AppendKV_;
    static constexpr bool HasQv = HasQv_;
    static constexpr bool PackGQA = PackGQA_;
    static constexpr bool Split = Split_;
    static constexpr bool V_colmajor = V_colmajor_;
    static constexpr bool Transpose_V = Is_FP8 && !V_colmajor;
    // ## VT (V twin): V arrives from global memory already transposed and permuted (the VT twin [b, h_k, d, s_k]: keys
    // and head-dim columns in exactly the order the in-smem LDSM.T / byte_perm / STSM transpose wrote them), so the
    // producer TMA-loads it straight into the wgmma B buffer: no smem_vt buffer, no transpose, one producer warp.  The
    // consumers are unchanged (Transpose_V keeps selecting the row-major-V fp8 register conventions permute_Cregs_fp8 /
    // permute_output_fp8), so the B-operand bytes in smem -- and O / LSE -- are bitwise those of the transpose path.
    static constexpr bool VTwin = VTwin_;
    static_assert(!VTwin || Transpose_V, "delta_matching fwd: the V twin replaces the fp8 row-major-V smem transpose");
    static constexpr bool TransposeVSmem = Transpose_V && !VTwin;
    static constexpr bool Use_TMA_Q = !PackGQA;
    static constexpr bool Use_TMA_KV = !PagedKVNonTMA;
    static_assert(Use_TMA_KV || CUTE_STATIC_V(size(ClusterShape{})) == 1, "If not using TMA for KV, ClusterShape must be 1");
    static_assert(Use_TMA_KV || !V_colmajor, "If not using TMA for KV, V_colmajor is not supported");
    static constexpr bool SameHeadDim = get<2>(TileShape_MNK{}) == kHeadDimV;
    static constexpr bool LargeHeadDimV = kHeadDimV > 256;

    static_assert(ArchTag::kMinComputeCapability >= 90);

    static constexpr cute::GMMA::Major MmaMajorV = !Is_FP8 && !V_colmajor ? GMMA::Major::MN : GMMA::Major::K;
    static constexpr cute::GMMA::Major TmaMajorV = !V_colmajor ? GMMA::Major::MN : GMMA::Major::K;

    static constexpr int kBlockM = get<0>(TileShape_MNK{});
    static constexpr int kBlockN = get<1>(TileShape_MNK{});
    static constexpr int kHeadDim = get<2>(TileShape_MNK{});

    using SeqlenInfo_t = flash::SeqlenInfoQKNewK<Varlen, AppendKV>;
    using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local, PackGQA, Split>;

    static_assert(!LargeHeadDimV || kHeadDimV % 256 == 0);
    static_assert(!LargeHeadDimV || kBlockM <= 64, "kBlockM must be 64 or less for large Headdim_V");
    static_assert(!LargeHeadDimV || !MmaPV_is_RS, "MmaPV must be SS for large Headdim_V");

    // Register bandwidth is actually a bottleneck so we don't want Q to be in registers.
    // Leaving this option here for reference.
    static constexpr bool MmaQK_is_RS = false;
    // We can have MmaPV with P in smem in rmem to reduce register pressure at the cost of more smem.
    static_assert(!(!MmaPV_is_RS && Is_FP8), "MmaPV must be RS if FP8");
    static_assert(!(!MmaPV_is_RS && Transpose_V), "MmaPV must be RS if Transpose_V");

    // Slightly faster in this case to have WG1 use RS instead of SS to avoid waiting for the P smem write
    static constexpr bool MmaPV_use_RS_WG1 = !MmaPV_is_RS && kHeadDim == 64 && kHeadDimV == 512;

    using AtomLayoutQK = Layout<Shape<Int<kBlockM / 64>, _1, _1>>;
    using TiledMmaQK = decltype(cute::make_tiled_mma(
        std::conditional_t<
            !MmaQK_is_RS,
            decltype(cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK>()),
            decltype(cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK>())
        >{},
        AtomLayoutQK{}));
    using AtomLayoutPV = std::conditional_t<
        !LargeHeadDimV,
        AtomLayoutQK,
        Layout<Shape<_1, Int<kHeadDimV / 256>, _1>>
    >;
    // ## V3-TILEPROMOTE: the PV MMA atom is narrowed from N = kHeadDimV to
    // N = kHeadDimV / kPVNSplit, so partition_fragment_C over the FULL
    // (kBlockM, kHeadDimV) O tile carries MMA_N = kPVNSplit and the head dim can
    // be driven one slab at a time.  tOrO is unchanged in size and layout (the
    // wgmma C mapping col = 8v + 2*(t%4) + i0 is independent of the atom's N, so
    // slab n just contributes v in [16n, 16n+16)); what changes is that the
    // TEMP accumulator only has to cover ONE slab, 128/kPVNSplit regs/thread
    // instead of 128.  kPVNSplit = 1 restores the parent's single n256 atom.
    // The epilogue is fed the same tiled_mma (flash_fwd_kernel_sm90_fq8f.h:462)
    // so its tiled copy re-derives from this atom, and permute_output_fp8's
    // (2i, 2i+1) v-pairs never straddle a slab boundary at any power-of-two
    // split, so the fp8 column un-permute is unaffected.
// ## Delta-Matching-128 (M19): the head_dim 128 instantiation.  Block-scale contract = the Triton
// reference's [128, 64] blocks (blocks(128)): Q scales per 128 rows (one per kBlockM=128 m-block, shared by
// the two consumer WGs), K/V scales per 64 keys (kGroups = 2 per 128-key tile, 16 rowcol columns each).  The
// PV temp is one 128-wide slab (FA3FP11_HD128_NSPLIT, default 1: 64 regs) since tOrO is only 64 regs at 128.
// Every kHeadDim >= 256 branch below is the M17 (Delta-Matching-256 v1) text verbatim.
#ifndef FA3FP11_HD128_NSPLIT
#define FA3FP11_HD128_NSPLIT 1
#endif
    static constexpr int kQuantKeys = kHeadDim >= 256 ? 32 : 64;          // keys per K/V scale block (= P-hat group)
    static constexpr int kQuantRowsQ = kHeadDim >= 256 ? 64 : 128;        // rows per Q scale block
    static constexpr int kGroups = kBlockN / kQuantKeys;                   // P-hat groups per tile (4 at d256, 2 at hd128, 4 at hd128 F3)
    static_assert(kGroups == 4 || kGroups == 2, "delta_matching: kBlockN must hold 4 (d256, hd128 F3) or 2 (hd128) scale groups");
    static constexpr int kRowcol = kBlockN / 4;                            // rowcol fragment width per thread (2 consumer WGs)
    static constexpr int kColsPerGroup = kRowcol / kGroups;                // rowcol fragment columns per group (8 / 16 / 16)
    static constexpr int kAtomsPerGroup = kQuantKeys / 32;                 // fp8 k-atoms per group in the PV chain (1 at d256, 2 at hd128)
    static_assert(kBlockM % kQuantRowsQ == 0 || (kBlockM % 64 == 0 && kQuantRowsQ % 64 == 0), "delta_matching: each 64-row WG must sit in one Q scale block");
    static constexpr int kPVNSplit = LargeHeadDimV ? 1 : (
        kHeadDimV >= 256 ? FA3FP8F_TP_NSPLIT :
        (kHeadDimV == 128 && VTwin_ && !Is_causal ? 2 : FA3FP11_HD128_NSPLIT));
    static_assert(kHeadDimV % (8 * kPVNSplit) == 0, "delta_matching fwd: kPVNSplit must divide kHeadDimV/8");
    using TileShape_MNK_PVAtom = Shape<decltype(get<0>(TileShape_MNK{})),
                                       Int<kHeadDimV / kPVNSplit>,
                                       decltype(get<1>(TileShape_MNK{}))>;
    using TiledMmaPV = decltype(cute::make_tiled_mma(
        std::conditional_t<
            !MmaPV_is_RS,
            decltype(cute::GMMA::ss_op_selector<Element, Element, ElementAccum,
                     TileShape_MNK_PVAtom, GMMA::Major::K, MmaMajorV>()),
            decltype(cute::GMMA::rs_op_selector<Element, Element, ElementAccum,
                     TileShape_MNK_PVAtom, GMMA::Major::K, MmaMajorV>())
        >{},
        AtomLayoutPV{}));
    using TiledMmaQV = decltype(cute::make_tiled_mma(
        cute::GMMA::ss_op_selector<Element, Element, ElementAccum, TileShape_MNK_QV>(),
        AtomLayoutQK{}));
    // For hdim64,512, WG1 can use RS but WG2 must use SS
    using TiledMmaPV_RS = decltype(cute::make_tiled_mma(
        cute::GMMA::rs_op_selector<Element, Element, ElementAccum, TileShape_MNK_PV, GMMA::Major::K, MmaMajorV>(),
        AtomLayoutPV{}));

    static constexpr int NumMmaThreadsQK = size(TiledMmaQK{});
    static constexpr int NumMmaThreads = size(TiledMmaPV{});
    static constexpr int NumProducerThreads = !TransposeVSmem && Use_TMA_KV && Use_TMA_Q ? cutlass::NumThreadsPerWarp : cutlass::NumThreadsPerWarpGroup;
    static_assert(NumMmaThreadsQK % cutlass::NumThreadsPerWarpGroup == 0);
    static_assert(NumMmaThreads % cutlass::NumThreadsPerWarpGroup == 0);
    static constexpr int NumMmaWarpGroups = NumMmaThreads / cutlass::NumThreadsPerWarpGroup;
    static_assert(NumMmaWarpGroups == 1 || NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);

    using SmemLayoutAtomQ = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK{})), decltype(cute::get<2>(TileShape_MNK{}))>());
    using SmemLayoutQ = decltype(tile_to_shape(SmemLayoutAtomQ{}, select<0, 2>(TileShape_MNK{})));

    using SmemLayoutAtomK = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<1>(TileShape_MNK{})), decltype(cute::get<2>(TileShape_MNK{}))>());
    using SmemLayoutK = decltype(tile_to_shape(
        SmemLayoutAtomK{},
        make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));

    using SmemLayoutAtomVt = decltype(cutlass::gemm::collective::detail::ss_smem_selector<TmaMajorV, Element,
                                      Int<kHeadDimV>, decltype(cute::get<2>(TileShape_MNK_PV{}))>());
    using SmemLayoutVt = decltype(tile_to_shape(
        SmemLayoutAtomVt{},
        make_shape(Int<kHeadDimV>{}, shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
        std::conditional_t<TmaMajorV == GMMA::Major::K, cute::Step<_1, _2, _3>, cute::Step<_2, _1, _3>>{}));

    using SmemLayoutAtomVtMma = decltype(cutlass::gemm::collective::detail::ss_smem_selector<MmaMajorV, Element,
                                         Int<kHeadDimV>, decltype(cute::get<2>(TileShape_MNK_PV{}))>());
    using SmemLayoutVtMma = decltype(tile_to_shape(
        SmemLayoutAtomVtMma{},
        make_shape(Int<kHeadDimV>{}, shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
        std::conditional_t<MmaMajorV == GMMA::Major::K, cute::Step<_1, _2, _3>, cute::Step<_2, _1, _3>>{}));

    using SmemLayoutAtomQv = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK_QV{})), decltype(cute::get<2>(TileShape_MNK_QV{}))>());
    using SmemLayoutQv = decltype(tile_to_shape(SmemLayoutAtomQv{}, select<0, 2>(TileShape_MNK_QV{})));
    using SmemLayoutAtomVMmaQV = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<1>(TileShape_MNK_QV{})), decltype(cute::get<2>(TileShape_MNK_QV{}))>());
    using SmemLayoutVMmaQV = decltype(tile_to_shape(
        SmemLayoutAtomVMmaQV{},
        make_shape(shape<1>(TileShape_MNK_QV{}), Int<kHeadDimV>{}, Int<kStages>{})));
    static_assert(CUTE_STATIC_V(size(SmemLayoutVMmaQV{})) == size(SmemLayoutVtMma{}));

    // Only used if we're using cp.async to load V
    using SmemLayoutAtomVCpAsync = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<1>(TileShape_MNK{})), Int<kHeadDimV>>());
    using SmemLayoutVCpAsync = decltype(tile_to_shape(
        SmemLayoutAtomVCpAsync{},
        make_shape(shape<1>(TileShape_MNK{}), Int<kHeadDimV>{}, Int<kStages>{})));

    using SmemLayoutAtomP = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK{})), decltype(cute::get<1>(TileShape_MNK{}))>());
    using SmemLayoutP = decltype(tile_to_shape(SmemLayoutAtomP{}, select<0, 1>(TileShape_MNK{})));

    // Only for LargeHeadDimV where WG0 sends WG1 the scales
    using SmemLayoutScale = cute::Layout<cute::Shape<Int<kBlockM>, Int<kStages>>>;

    using SmemCopyAtomP = Copy_Atom<cute::SM90_U32x4_STSM_N, Element>;

    // Use LDSM.T and STSM to transpose V in the case of FP8 and V being row-major.
    // For FP16/BF16 we don't do any transposing.
    static_assert(!Transpose_V || (kHeadDimV % 32 == 0 && kBlockN % 32 == 0));
    static constexpr bool kHeadDimV_multiple_64 = kHeadDimV % 64 == 0;
    // Either kHeadDimV is a multiple of 64 (in which case we use a block size of 64 x 32 for the transpose),
    // or we need kBlockN to be a multiple of 64 (in which case we use a block size of 32 x 64 for the transpose).
    static_assert(!Transpose_V || (kHeadDimV_multiple_64 || kBlockN % 64 == 0));
    using LDSM_thread_shape  = std::conditional_t<kHeadDimV_multiple_64, Shape<_32, _4, _1, _1>, Shape<_16, _4, _1, _2>>;
    using LDSM_thread_stride = std::conditional_t<kHeadDimV_multiple_64, Stride<_4, _1, _0, _0>, Stride<_4, _1, _0, _64>>;
    using LDSM_value_shape = Shape<_2, _2, _1, _4>;
    using LDSM_value_stride = Stride<_1, _2, _16, _4>;
    using LDSM_divide_shape = std::conditional_t<kHeadDimV_multiple_64, Shape<_64, _8>, Shape<_32, _8>>;
    using S2RTiledCopyVt = decltype(make_tiled_copy(
        Copy_Atom<SM75_U16x8_LDSM_T, Element>{}, Layout<LDSM_thread_shape, LDSM_thread_stride>{},
        Layout<LDSM_value_shape, LDSM_value_stride>{}));

    using STSM_thread_shape  = std::conditional_t<kHeadDimV_multiple_64, Shape<_8, _4, _4, _1>, Shape<_8, _4, _2, _2>>;
    using STSM_thread_stride = std::conditional_t<kHeadDimV_multiple_64, Stride<_4, _1, _32, _0>, Stride<_4, _1, _32, _64>>;
    using STSM_value_shape = Shape<_1, _4, _2, _2>;
    using STSM_value_stride = Stride<_0, _1, _4, _8>;
    using STSM_divide_shape = Shape<_8, _16>;
    // These will not permute the columns of V (the kHeadDimV dimension) but incur bank conflicts
    // so a little slower (e.g. 1150 TFLOPS for hdim 256 instead of 1200 TFLOPS).
    // Instead we will permute the cols of V, and un-permute the cols of O in the epilogue.
    // using STSM_value_shape = Shape<_2, _4, _1, _2>;
    // using STSM_value_stride = Stride<_4, _1, _0, _8>;
    // using STSM_divide_shape = Shape<_16, _16>;
    using R2STiledCopyV = decltype(make_tiled_copy(
        Copy_Atom<SM90_U32x4_STSM_N, Element>{}, Layout<STSM_thread_shape, STSM_thread_stride>{},
        Layout<STSM_value_shape, STSM_value_stride>{}));

    using GmemTiledCopyQ = cute::SM90_TMA_LOAD;
    using GmemTiledCopyKV = decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<0>(ClusterShape{})));

    // We use CpAsync for K and V if PagedKVNonTMA and AppendKV, since TMA doesn't work there
    static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). E.g. if hdim=128, we want each
    // thread to have 4 loads in the M direction and 2 vectorized load in the K direction.
    // We want each thread to have at least 2 loads in the K direction since in the case of non-interleaved
    // rotary (combining elements at indices 0 and rotary_dim/2, 1 and rotary_dim/2+1, etc), each thread will
    // load twice from the same row.
    static constexpr int kBytePerHalfRow = kHeadDimGCD / 2 * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerHalfRow % 128 == 0 ? 128 : (kBytePerHalfRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
    static_assert(NumMmaThreads % kGmemThreadsPerRow == 0, "NumMmaThreads must be a multiple of kGmemThreadsPerRow");
    // We assume threads loading the same row are in the same warp. This is for an optimization in PagedKVNonTMA where
    // these threads share the same page table entry and share the work of computing pointers to paged K and paged V.
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
    using GmemLayoutAtom = Layout<Shape <Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    // If AppendKV, we'll be loading Q for rotary, and we assume divisibility to avoid predication
    static_assert(!AppendKV || kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0, "kBlockM must be a multiple of NumMmaThreads / kGmemThreadsPerRow");
    using GmemTiledCopyAppendKV = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per store

    using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen, d, head, batch)
    using StrideQK = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using StrideV = std::conditional_t<!V_colmajor, StrideQK, cute::Stride<_1, int64_t, int64_t, int64_t>>;
    // ((qhead_per_khead, seqlen_q), d, nheads_kv, batch, num_splits)
    using ShapeQPacked = std::conditional_t<!PackGQA, ShapeQKV, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
    using StrideQPacked = std::conditional_t<!PackGQA, StrideQK, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t>>;
    using ShapePageTable = cute::Shape<int32_t, int32_t>;  // (batch, max_num_pages_per_seq)
    using StridePageTable = cute::Stride<int64_t, _1>;
    using ShapeRotary = cute::Shape<int32_t, int32_t>;  // (seqlen_ro, rotary_dim // 2)
    using StrideRotary = cute::Stride<int64_t, _1>;
    using StrideDescale = cute::Stride<int64_t, int64_t>;

    using TMA_Q = decltype(make_tma_copy_A_sm90(
        GmemTiledCopyQ{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
        SmemLayoutQ{},
        TileShape_MNK{},
        ClusterShape{}));

    using TMA_K = decltype(make_tma_copy_B_sm90(
        GmemTiledCopyKV{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
        take<0, 2>(SmemLayoutK{}),
        TileShape_MNK{},
        ClusterShape{})); // mcast along M mode for this N load, if any

    using TMA_V_Rowmajor = decltype(make_tma_copy(
        GmemTiledCopyKV{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, select<1, 0, 2, 3>(StrideV{})),
        take<0, 2>(SmemLayoutVt{}),
        select<1, 2>(TileShape_MNK_PV{}),
        size<0>(ClusterShape{}))); // mcast along M mode for this N load, if any
    // ## VT: the twin is (d, s_k, h_k, b) with s_k contiguous (stride_V read as (d, 1, head, batch)), loaded K-major
    // into the wgmma layout SmemLayoutVtMma.
    using TMA_V_Twin = decltype(make_tma_copy(
        GmemTiledCopyKV{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
        take<0, 2>(SmemLayoutVtMma{}),
        select<1, 2>(TileShape_MNK_PV{}),
        size<0>(ClusterShape{})));
    using TMA_V = std::conditional_t<VTwin, TMA_V_Twin, TMA_V_Rowmajor>;

    using TMA_Qv_ = decltype(make_tma_copy_A_sm90(
        GmemTiledCopyQ{},
        make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)), ShapeQKV{}, StrideQK{}),
        SmemLayoutQv{},
        TileShape_MNK_QV{},
        ClusterShape{}));
    using TMA_Qv = std::conditional_t<HasQv, TMA_Qv_, std::nullptr_t>;

    // Set the bytes transferred in this TMA transaction (may involve multiple issues)
    static constexpr uint32_t TmaTransactionBytesQ = static_cast<uint32_t>(size(SmemLayoutQ{}) * cutlass::sizeof_bits_v<Element> / 8);
    // At hd128 the tile's k- and v-scales ride the K stage: the producer bulk-copies the 16-byte aligned windows
    // k8s / v8s[4 (n / 2) .. +4) (4 n for 256-key tiles) on the K barrier, and the consumers read them from smem.
    static constexpr bool kSmemSc = kHeadDim < 256 && (kGroups == 2 || kGroups == 4) && FA3FP11_HD128_PVFIRST;
    static constexpr uint32_t TmaTransactionBytesK = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutK{})) * cutlass::sizeof_bits_v<Element> / 8) + (kSmemSc ? 32u : 0u);
    static constexpr uint32_t TmaTransactionBytesV = static_cast<uint32_t>(size(take<0, 2>(SmemLayoutVt{})) * cutlass::sizeof_bits_v<Element> / 8);
    static constexpr uint32_t TmaTransactionBytesQv = static_cast<uint32_t>(size(SmemLayoutQv{}) * cutlass::sizeof_bits_v<Element> / 8);

    using PipelineTmaAsync = std::conditional_t<CUTE_STATIC_V(size(ClusterShape{})) == 1, typename cutlass::PipelineTmaAsyncNoCluster<kStages>, typename cutlass::PipelineTmaAsync<kStages>>;
    using MainloopPipelineK = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
    using MainloopPipelineV = std::conditional_t<!TransposeVSmem && Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
    using MainloopPipelineVt = std::conditional_t<Use_TMA_KV, PipelineTmaAsync, typename cutlass::PipelineAsync<kStages>>;
    // We always use TMA for K_new and V_new
    using MainloopPipelineKVNew = PipelineTmaAsync;
    using PipelineState = cutlass::PipelineState<kStages>;

    // If PackGQA, we use cp.async (instead of TMA) to load Q, so we want smem_q to be aligned
    // and have sQ being position_independent_swizzle_tensor.
    // If !Use_TMA_KV, we use cp.async (instead of TMA) to load K & V, so we want smem_k and smem_v to be aligned.
    static constexpr size_t SmemAlignmentQ = Use_TMA_Q && !MmaQK_is_RS ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutQ{});
    static constexpr size_t SmemAlignmentK = Use_TMA_KV && !AppendKV ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutK{});
    static constexpr size_t SmemAlignmentVtNoTranspose = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
    static constexpr size_t SmemAlignmentQv = Use_TMA_Q ? 128 : cutlass::detail::alignment_for_swizzle(SmemLayoutQv{});
    static_assert(SmemAlignmentQ >= 128 and SmemAlignmentK >= 128 && SmemAlignmentVtNoTranspose >= 128, "Require at least 128B alignment");
    static constexpr size_t SmemAlignmentP = cutlass::detail::alignment_for_swizzle(SmemLayoutP{});
    static_assert(SmemAlignmentP >= 128, "Require at least 128B alignment");

    using SmemP_t = std::conditional_t<MmaPV_is_RS, cute::array<Element, 0>, cute::array_aligned<Element, cute::cosize_v<SmemLayoutP>, SmemAlignmentP>>;
    using SmemScale_t = std::conditional_t<!LargeHeadDimV, cute::array<float, 0>, cute::array_aligned<float, cute::cosize_v<SmemLayoutScale>, 128>>;
    using SmemQv_t = std::conditional_t<!HasQv, cute::array<Element, 0>, cute::array_aligned<Element, cute::cosize_v<SmemLayoutQv>, SmemAlignmentQv>>;
    // Sometimes even with SmemP_t = cute::array<Element, 0>, putting it in the TensorStorage struct causes
    // smem size to go from 227KB to 228KB and we get "invalid argument".

    struct TensorStorageWithoutPNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        SmemQv_t smem_qv;
    };

    struct TensorStorageWithPNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose, SmemAlignmentP), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        SmemQv_t smem_qv;
        SmemP_t smem_p;
    };
    struct TensorStorageWithPScaleNoTranspose : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentVtNoTranspose, SmemAlignmentP), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVtNoTranspose> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        SmemQv_t smem_qv;
        SmemP_t smem_p;
        SmemScale_t smem_scale;
        cute::array_aligned<float, 8 * kStages, 128> smem_kvsc;   // per K stage, 4 k-scales + 4 v-scales
    };

    using TensorStorageNoTranspose = std::conditional_t<
        MmaPV_is_RS,
        TensorStorageWithoutPNoTranspose,
        std::conditional_t<!LargeHeadDimV, TensorStorageWithPNoTranspose, TensorStorageWithPScaleNoTranspose>
    >;

    static constexpr size_t SmemAlignmentVt = cutlass::detail::alignment_for_swizzle(SmemLayoutVt{});
    static constexpr size_t SmemAlignmentV = cutlass::detail::alignment_for_swizzle(SmemLayoutVtMma{});
    static_assert(SmemAlignmentVt >= 128 and SmemAlignmentV >= 128, "Require at least 128B alignment");
    struct TensorStorageTransposeV : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentV), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVtMma>, SmemAlignmentV> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVt>, SmemAlignmentVt> smem_vt;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        SmemQv_t smem_qv;
        SmemScale_t smem_scale;
        cute::array_aligned<float, 8 * kStages, 128> smem_kvsc;   // per K stage, 4 k-scales + 4 v-scales
    };

    // ## VT: the twin path keeps only the wgmma V buffer (its kStages = 3 fit where 2 x (K, V, Vt) did).
    struct TensorStorageVTwin : cute::aligned_struct<cute::max(SmemAlignmentQ, SmemAlignmentK, SmemAlignmentV), _0> {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutVtMma>, SmemAlignmentV> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, SmemAlignmentQ> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>, SmemAlignmentK> smem_k;
        SmemQv_t smem_qv;
        SmemScale_t smem_scale;
        cute::array_aligned<float, 8 * kStages, 128> smem_kvsc;   // per K stage, 4 k-scales + 4 v-scales
    };

    using TensorStorage = std::conditional_t<!Transpose_V, TensorStorageNoTranspose,
                                             std::conditional_t<VTwin, TensorStorageVTwin, TensorStorageTransposeV>>;

    // These are tuned for speed. They don't affect correctness.
    static constexpr bool UseSchedulerBarrier = (IntraWGOverlap
        ? (NumMmaWarpGroups >= 2) && (!Is_FP8 ? kHeadDim <= 128 : kHeadDim >= 128)
        : NumMmaWarpGroups == 2)
        && !LargeHeadDimV;
    static constexpr bool RescaleOBeforeGemm = kHeadDim > 128 && (!Is_FP8 || V_colmajor) && IntraWGOverlap;
    // ## V3-TILEPROMOTE: alpha (scores_scale) now DOES touch tOrO, exactly once
    // per tile, at the cross-tile site inside fwd_step.  RescaleOBeforeGemm's
    // two call sites would apply it a SECOND time; they are dead at this config
    // (kHeadDim=256, fp8, !V_colmajor => false) and this pins that.
    static_assert(!RescaleOBeforeGemm, "delta_matching fwd: alpha is applied once at the cross-tile site; RescaleOBeforeGemm must be off");

    // ## V3-TILEPROMOTE: how many 32-key GROUPS share one promote.
    //   4 = option 3 as assigned: ONE promote per 128-key tile, the four bases
    //       applied inside the zero-init temp by three rho rescales.
    //   2 = two promotes per tile (one rho rescale each).
    //   1 = one promote per group, no rho at all (the F3-TRI shape).
    // The codes, ms_[g] and its clamp are IDENTICAL in all three: only where
    // the tensor-core chain is broken moves.  This is a measurement knob for
    // isolating the residual, not a recipe knob.
    static constexpr int kGroupsPerPromote = FA3FP8F_TP_GPP;
    static_assert(kGroupsPerPromote == 1 || kGroupsPerPromote == 2 || kGroupsPerPromote == 4,
                  "delta_matching fwd: FA3FP8F_TP_GPP must be 1, 2 or 4");

    // ## V3-TILEPROMOTE: run the PV chain BEFORE the QK gemm inside a step, so
    // the temp accumulator and the QK accumulator have disjoint live ranges and
    // can share the same 64 registers.  See the comment on fwd_step.
// ## Delta-Matching-128 lever F2 (M19): at hd128 the register file allows the QK gemm of the next tile in flight during the
// PV chain (tOrO 64 + tSrS 64 + tOrD 64 + tOrP 16 = 208 <= 240; the d256 plan needs PV-first because the same overlap
// is 272 there).  FA3FP11_HD128_PVFIRST=0 selects the mainloop's !kSchedPVFirst path (FA3's IntraWGOverlap order) for
// the hd128 instantiation ONLY; the d256 pin FA3FP8F_TP_PVFIRST is untouched.  Issue order only: O bitwise expected.
    static constexpr bool kSchedPVFirst = ((kHeadDimV >= 256 ? FA3FP8F_TP_PVFIRST : FA3FP11_HD128_PVFIRST) != 0) && IntraWGOverlap && !HasQv;
// hd128 PV-first only.  FWDDFOLD (unmasked steps): the S descale is folded into the exp argument (see SoftmaxFq8F).
// FWDLAZY: tOrO is kept in a lagging per-row reference basis mref instead of the running max, rebased only when
// |m l2 - mref| > 8 for some row of the warp; finalize folds 2^(mref - m l2) into 1 / l.
    static constexpr bool kFwdLazy = FA3FP11_HD128_FWDLAZY && kHeadDim == 128 && kSchedPVFirst;
    static constexpr bool kFwdDfold = FA3FP11_HD128_FWDDFOLD && kHeadDim == 128 && kSchedPVFirst;

    // ## HasQv guard (NO numeric effect on the shipped
    // HasQv=false instantiation): the parent's static_assert(!HasQv) sits
    // inside `if constexpr (kSchedPVFirst)`, whose definition above already
    // contains !HasQv, so it can never fire; an HasQv=true instantiation would
    // instead SILENTLY drop the PV-first schedule.  The HasQv path was dropped
    // in v1 and none of the promote scheduling supports it, so reject such
    // configs unconditionally at compile time.
    static_assert(!HasQv, "delta_matching: HasQv configs are unsupported (the PV-first tile-promote schedule assumes !HasQv)");

    // Host side kernel arguments
    struct Arguments {
        Element const* const ptr_Q;
        ShapeQKV const shape_Q;
        StrideQK const stride_Q;
        Element* const ptr_K;  // not Element const* since we might append to KV cache in-place
        ShapeQKV const shape_K;
        StrideQK const stride_K;
        Element* const ptr_V;
        int32_t const headdim_v;
        StrideV const stride_V;
        Element const* const ptr_K_new;
        ShapeQKV const shape_K_new;
        StrideQK const stride_K_new;
        Element const* const ptr_V_new;
        StrideV const stride_V_new;
        Element const* const ptr_Qv;
        StrideQK const stride_Qv;
        Element const* const ptr_rotary_cos;
        ShapeRotary const shape_rotary;
        StrideRotary const stride_rotary_cos;
        Element const* const ptr_rotary_sin;
        StrideRotary const stride_rotary_sin;
        bool const is_rotary_interleaved;
        int const* const ptr_pagetable;
        ShapePageTable const shape_pagetable;
        StridePageTable const stride_pagetable;
        float const softmax_scale;
        // ## FQ8: per-block fp32 scales ([batch][head][block] contiguous):
        // q8s one per 64-row m-block; k8s/v8s one per 32-row n-block.
        float const* ptr_q8s;
        float const* ptr_k8s;
        float const* ptr_v8s;
        int const nblk_q;
        int const nblk_k;
        int const window_size_left = -1, window_size_right = -1, attention_chunk = 0;
        float const softcap_val;
        int const num_splits;
        int const* const kv_batch_idx = nullptr;
        int const* const cu_seqlens_q = nullptr;
        int const* const cu_seqlens_k = nullptr;
        int const* const cu_seqlens_k_new = nullptr;
        int const* const seqused_q = nullptr;
        int const* const seqused_k = nullptr;
        int const* const leftpad_k = nullptr;
        int const* const seqlens_rotary = nullptr;
    };

    // Device side kernel params
    struct Params {
        Element const* const ptr_Q;
        ShapeQKV const shape_Q;
        StrideQK const stride_Q;
        ShapeQPacked const shape_Q_packed;
        StrideQPacked const stride_Q_packed;
        Element* const ptr_K;
        ShapeQKV const shape_K;
        StrideQK const stride_K;
        Element* const ptr_V;
        int32_t const headdim_v;
        StrideV const stride_V;
        Element const* const ptr_K_new;
        ShapeQKV const shape_K_new;
        StrideQK const stride_K_new;
        Element const* const ptr_V_new;
        StrideV const stride_V_new;
        Element const* const ptr_Qv;
        StrideV const stride_Qv;
        ShapeQPacked const shape_Qv_packed;
        StrideQPacked const stride_Qv_packed;
        Element const* const ptr_rotary_cos;
        ShapeRotary const shape_rotary;
        StrideRotary const stride_rotary_cos;
        Element const* const ptr_rotary_sin;
        StrideRotary const stride_rotary_sin;
        bool const is_rotary_interleaved;
        int const* const ptr_pagetable;
        ShapePageTable const shape_pagetable;
        StridePageTable const stride_pagetable;
        cutlass::FastDivmod page_size_divmod;
        cutlass::FastDivmod blockN_per_page_size_divmod;
        cutlass::FastDivmod qhead_per_khead_divmod;
        TMA_Q tma_load_Q;
        TMA_K tma_load_K;
        TMA_V tma_load_V;
        TMA_K tma_load_K_new;
        TMA_V tma_load_V_new;
        TMA_Qv tma_load_Qv;
        float const softmax_scale_log2;
        // ## FQ8: per-block fp32 scales ([batch][head][block] contiguous):
        // q8s one per 64-row m-block; k8s/v8s one per 32-row n-block.
        float const* ptr_q8s;
        float const* ptr_k8s;
        float const* ptr_v8s;
        int const nblk_q;
        int const nblk_k;
        float const softcap_val;
        int const window_size_left, window_size_right;
        cutlass::FastDivmod attention_chunk_divmod;
        int const num_splits;
        int const* const kv_batch_idx = nullptr;
        int const* const cu_seqlens_q = nullptr;
        int const* const cu_seqlens_k = nullptr;
        int const* const cu_seqlens_k_new = nullptr;
        int const* const seqused_q = nullptr;
        int const* const seqused_k = nullptr;
        int const* const leftpad_k = nullptr;
        int const *const seqlens_rotary = nullptr;
        // ## FQ8: dummy per-tensor descale fields the SHARED fwd driver reads
        // (it folds them into softmax_scale_log2; nullptr -> factor 1.0, a
        // no-op).  The recipe's descale is per-block, elementwise, inside mma().
        float const* ptr_q_descale = nullptr;
        float const* ptr_k_descale = nullptr;
        StrideDescale stride_q_descale = {};
        StrideDescale stride_k_descale = {};
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        Tensor mQ = make_tensor(make_gmem_ptr(args.ptr_Q), args.shape_Q, args.stride_Q);
        TMA_Q tma_load_Q = make_tma_copy_A_sm90(
            GmemTiledCopyQ{},
            mQ,
            SmemLayoutQ{},
            TileShape_MNK{},
            ClusterShape{}); // no mcast for Q
        Tensor mK = make_tensor(make_gmem_ptr(args.ptr_K), args.shape_K, args.stride_K);
        TMA_K tma_load_K = make_tma_copy_B_sm90(
            GmemTiledCopyKV{},
            mK,
            take<0, 2>(SmemLayoutK{}),
            TileShape_MNK{},
            ClusterShape{}); // mcast along M mode for this N load, if any
        Tensor mV = [&] {
            auto shape_v = make_shape(args.headdim_v, get<0>(args.shape_K), get<2>(args.shape_K), get<3>(args.shape_K));
            if constexpr (VTwin) { return make_tensor(make_gmem_ptr(args.ptr_V), shape_v, args.stride_V); }   // ## VT
            else { return make_tensor(make_gmem_ptr(args.ptr_V), shape_v, select<1, 0, 2, 3>(args.stride_V)); }
        }();
        TMA_V tma_load_V = make_tma_copy(
            GmemTiledCopyKV{},
            mV,
            take<0, 2>(std::conditional_t<VTwin, SmemLayoutVtMma, SmemLayoutVt>{}),
            select<1, 2>(TileShape_MNK_PV{}),
            size<0>(ClusterShape{})); // mcast along M mode for this N load, if any
        Tensor mKnew = make_tensor(make_gmem_ptr(args.ptr_K_new), args.shape_K_new, args.stride_K_new);
        TMA_K tma_load_K_new = make_tma_copy_B_sm90(
            GmemTiledCopyKV{},
            cute::conditional_return<AppendKV>(mKnew, mK),
            take<0, 2>(SmemLayoutK{}),
            TileShape_MNK{},
            ClusterShape{}); // mcast along M mode for this N load, if any
        Tensor mVnew = make_tensor(make_gmem_ptr(args.ptr_V_new),
                                   make_shape(args.headdim_v, get<0>(args.shape_K_new), get<2>(args.shape_K_new), get<3>(args.shape_K_new)),
                                   select<1, 0, 2, 3>(args.stride_V_new));
        TMA_V tma_load_V_new = [&] {
            if constexpr (VTwin) {
                static_assert(!AppendKV, "delta_matching fwd: AppendKV is not wired for the V twin");
                return tma_load_V;
            } else {
                return make_tma_copy(
                    GmemTiledCopyKV{},
                    cute::conditional_return<AppendKV>(mVnew, mV),
                    take<0, 2>(SmemLayoutVt{}),
                    select<1, 2>(TileShape_MNK_PV{}),
                    size<0>(ClusterShape{})); // mcast along M mode for this N load, if any
            }
        }();
        auto shape_Qv = make_shape(get<0>(args.shape_Q), args.headdim_v, get<2>(args.shape_Q), get<3>(args.shape_Q));
        Tensor mQv = make_tensor(make_gmem_ptr(args.ptr_Qv), shape_Qv, args.stride_Qv);
        TMA_Qv tma_load_Qv = [&] {
            if constexpr (HasQv) {
                return make_tma_copy_A_sm90(
                    GmemTiledCopyQ{},
                    mQv,
                    SmemLayoutQv{},
                    TileShape_MNK_QV{},
                    ClusterShape{}); // no mcast for Qv
            } else {
                return nullptr;
            }
        }();
        // If PackGQA, reshape Q to be ((qhead_per_khead, seqlen_q), head_size, nhead_k, batch_size)
        int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K));
        auto const shape_Q_packed = cute::conditional_return<!PackGQA>(
            args.shape_Q,
            make_shape(make_shape(qhead_per_khead, get<0>(args.shape_Q)), get<1>(args.shape_Q), get<2>(args.shape_K), get<3>(args.shape_Q))
        );
        auto const stride_Q_packed = cute::conditional_return<!PackGQA>(
            args.stride_Q,
            make_stride(make_stride(get<2>(args.stride_Q), get<0>(args.stride_Q)), get<1>(args.stride_Q), get<2>(args.stride_Q) * qhead_per_khead, get<3>(args.stride_Q))
        );
        auto const shape_Qv_packed = cute::conditional_return<!PackGQA>(
            shape_Qv,
            make_shape(make_shape(qhead_per_khead, get<0>(shape_Qv)), get<1>(shape_Qv), get<2>(args.shape_K), get<3>(shape_Qv))
        );
        auto const stride_Qv_packed = cute::conditional_return<!PackGQA>(
            args.stride_Qv,
            make_stride(make_stride(get<2>(args.stride_Qv), get<0>(args.stride_Qv)), get<1>(args.stride_Qv), get<2>(args.stride_Qv) * qhead_per_khead, get<3>(args.stride_Qv))
        );
        if (get<1>(args.shape_rotary) > 0) {
            assert(args.ptr_rotary_cos != nullptr && args.ptr_rotary_sin != nullptr);
        }
        assert(args.num_splits >= 1);
        int page_size = !args.ptr_pagetable ? 1 : get<0>(args.shape_K);
        if (!PagedKVNonTMA && args.ptr_pagetable != nullptr) {
            assert(page_size % kBlockN == 0);
            assert(!args.leftpad_k);
        }
        // Avoid dividing by zero
        cutlass::FastDivmod attention_chunk_divmod(args.attention_chunk >= 1 ? args.attention_chunk : 1);
        attention_chunk_divmod.divisor = args.attention_chunk;
        // If there's tanh softcapping, we do tanh(scores * softmax_scale / softcap_val) * softcap_val.
        // Right after this, we multiply by log2(e) before applying exp2.
        // To reduce the number of instructions, we instead pre-multiply softmax_scale / softcap_val
        // (assigning it to params.softcap_val) and pre-multiply softcap_val * log2(e)
        // (assigning it to params.softmax_scale_log2).
        return {args.ptr_Q, args.shape_Q, args.stride_Q, shape_Q_packed, stride_Q_packed,
                args.ptr_K, args.shape_K, args.stride_K, args.ptr_V, args.headdim_v, args.stride_V,
                args.ptr_K_new, args.shape_K_new, args.stride_K_new, args.ptr_V_new, args.stride_V_new,
                args.ptr_Qv, args.stride_Qv, shape_Qv_packed, stride_Qv_packed,
                args.ptr_rotary_cos, args.shape_rotary, args.stride_rotary_cos,
                args.ptr_rotary_sin, args.stride_rotary_sin, args.is_rotary_interleaved,
                args.ptr_pagetable, args.shape_pagetable, args.stride_pagetable,
                cutlass::FastDivmod(page_size),  // page_size_divmod
                cutlass::FastDivmod(!args.ptr_pagetable ? 1 : cute::ceil_div(page_size, kBlockN)),  // blockN_per_page_size_divmod
                cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
                tma_load_Q, tma_load_K, tma_load_V, tma_load_K_new, tma_load_V_new, tma_load_Qv,
                !Has_softcap ? float(args.softmax_scale * M_LOG2E) : float(args.softcap_val * M_LOG2E),
                args.ptr_q8s, args.ptr_k8s, args.ptr_v8s,
                args.nblk_q, args.nblk_k,
                !Has_softcap ? 0.f : args.softmax_scale / args.softcap_val,
                args.window_size_left, args.window_size_right, attention_chunk_divmod,
                !Split ? 1 : args.num_splits,
                args.kv_batch_idx,
                args.cu_seqlens_q, args.cu_seqlens_k, args.cu_seqlens_k_new,
                args.seqused_q, args.seqused_k, args.leftpad_k, args.seqlens_rotary};
    }

    /// Issue Tma Descriptor Prefetch -- ideally from a single thread for best performance
    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& params) {
        if constexpr (Use_TMA_Q) {
            cute::prefetch_tma_descriptor(params.tma_load_Q.get_tma_descriptor());
            if constexpr (HasQv) {
                cute::prefetch_tma_descriptor(params.tma_load_Qv.get_tma_descriptor());
            }
        }
        if constexpr (Use_TMA_KV) {
            cute::prefetch_tma_descriptor(params.tma_load_K.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_load_V.get_tma_descriptor());
        }
        if constexpr (AppendKV) {
            cute::prefetch_tma_descriptor(params.tma_load_K_new.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_load_V_new.get_tma_descriptor());
        }
    }

    template <typename SchedulerPrefetch, typename SharedStorage>
    CUTLASS_DEVICE void
    load(Params const& params,
         MainloopPipelineK pipeline_k,
         MainloopPipelineV pipeline_v,
         MainloopPipelineVt pipeline_vt,
         PipelineState& smem_pipe_write,
         SharedStorage &shared_storage,
         SchedulerPrefetch const& scheduler_prefetch,
         SeqlenInfo_t const& seqlen_info,
         cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
         int &work_idx
         ) {

        // some of these are captured in lambda so can't use structured binding
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        int const split_idx = get<3>(block_coord);
        auto [n_block_min, n_block_max] = BlockMN_t::get_n_block_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);
        // It's possible to have n_block_max <= n_block_min. Loading K can cause illegal memory access.
        if constexpr (Is_causal || Is_local || Varlen || Split) {
            if (n_block_max <= n_block_min) {
                scheduler_prefetch();
                return;
            }
        }

        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sK_pi = as_position_independent_swizzle_tensor(sK);
        // as_position_independent_swizzle_tensor makes address calculation easier when we do LDSM & STSM to transpose.
        // But it requires smem_vt and smem_v to be aligned to e.g 512 bytes.
        Tensor sVt = [&] {
            if constexpr (!Transpose_V) {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
            } else if constexpr (VTwin) {   // ## VT: the TMA destination is the wgmma V buffer itself
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
            } else {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVt{}));
            }
        }();
        // Only used if Transpose_V
        Tensor sV = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{}));
        // Only used if we're using cp.async to load V
        Tensor sVcpasync = [&] {
            if constexpr (!TransposeVSmem) {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVCpAsync{}));
            } else {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVCpAsync{}));
            }
        }();
        Tensor sQv = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_qv.data()), SmemLayoutQv{});

        int const thread_idx = threadIdx.x % NumProducerThreads;
        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
        int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];

        // Prepare the TMA loads
        uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
        constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
        uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};

        bool const is_varlen_q = Varlen && params.cu_seqlens_q;
        bool const is_varlen_k = Varlen && params.cu_seqlens_k;
        Tensor mQ = params.tma_load_Q.get_tma_tensor(params.shape_Q)(_, _, bidh, !is_varlen_q ? bidb : 0);
        Tensor mK_TMA = params.tma_load_K.get_tma_tensor(params.shape_K)(_, _, bidh_kv, _);
        auto shape_V = make_shape(params.headdim_v, get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
        Tensor mVt_TMA = params.tma_load_V.get_tma_tensor(shape_V)(_, _, bidh_kv, _);

        // A padded cluster mate consumes every K/V stage. Reuse the last
        // valid Q tile for the unused columns to avoid any whole-OOB TMA load.
        int q_load_block = m_block;
        if constexpr (kHeadDim == 128 && VTwin_ && !Is_causal && size<0>(ClusterShape{}) > 1) {
            q_load_block = min(m_block, (seqlen_info.seqlen_q - 1) / kBlockM);
        }
        Tensor gQ = local_tile(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQ), select<0, 2>(TileShape_MNK{}), make_coord(q_load_block, _0{}));  // (M, K)
        // if (cute::thread0()) { printf("Varlen = %d, params.leftpad_k = %p, leftpad_k = %d\n", Varlen, params.leftpad_k, leftpad_k); }
        Tensor gK_TMA = local_tile(domain_offset(make_coord(seqlen_info.offset_k, _0{}, _0{}), mK_TMA), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}, _));  // (N, K, _, _)
        Tensor gVt_TMA = local_tile(domain_offset(make_coord(_0{}, seqlen_info.offset_k, _0{}), mVt_TMA), select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _, _));  // (K, N, _, _)

        auto block_tma_Q = params.tma_load_Q.get_slice(_0{});
        Tensor tQgQ = group_modes<0, 3>(block_tma_Q.partition_S(gQ));  // (TMA)
        Tensor tQsQ = group_modes<0, 3>(block_tma_Q.partition_D(sQ));  // (TMA)
        if (Use_TMA_Q && thread_idx == 0) { prefetch(params.tma_load_Q, tQgQ); }
        // tma_partition doesn't handle position_independent_swizzle_tensor correctly, so we need to do it manually
        auto block_tma_K = params.tma_load_K.get_slice(cluster_local_block_id.x);
        Tensor tKgK_TMA = group_modes<0, 3>(block_tma_K.partition_S(gK_TMA));  // (TMA, k, batch)
        Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K.partition_D(sK));  // (TMA, PIPE)
        auto block_tma_V = params.tma_load_V.get_slice(cluster_local_block_id.x);
        Tensor tVgVt_TMA = group_modes<0, 3>(block_tma_V.partition_S(gVt_TMA));  // (TMA, k, batch)
        Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V.partition_D(sVt));  // (TMA, PIPE)
        auto [tQvgQv, tQvsQv] = [&] {
            if constexpr (HasQv) {
                auto shape_Qv = make_shape(get<0>(params.shape_Q), params.headdim_v, get<2>(params.shape_Q), get<3>(params.shape_Q));
                Tensor mQv = params.tma_load_Qv.get_tma_tensor(shape_Qv)(_, _, bidh, !is_varlen_q ? bidb : 0);
                Tensor gQv = local_tile(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQv), select<0, 2>(TileShape_MNK_QV{}), make_coord(m_block, _0{}));  // (M, Kv)
                auto block_tma_Qv = params.tma_load_Qv.get_slice(_0{});
                Tensor tQvgQv = group_modes<0, 3>(block_tma_Qv.partition_S(gQv));  // (TMA)
                Tensor tQvsQv = group_modes<0, 3>(block_tma_Qv.partition_D(sQv));  // (TMA)
                return cute::make_tuple(tQvgQv, tQvsQv);
            } else {
                return cute::make_tuple(nullptr, nullptr);
            }
        }();

        // This is used to index into the batch dimension of mK and mV
        int const bidb_kv_idx = !is_varlen_k && !params.ptr_pagetable ? bidb_kv : 0;

        using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumProducerThreads, Element, TransposeVSmem || !IntraWGOverlap /*KV_Same_Iter*/>;
        PagedKVManager_t paged_kv_manager(
            params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
            params.ptr_K, params.shape_K, params.stride_K,
            params.ptr_V, params.headdim_v, params.stride_V,
            params.page_size_divmod, params.blockN_per_page_size_divmod,
            bidb_kv, bidh_kv, thread_idx, seqlen_info.seqlen_k, seqlen_info.leftpad_k, bidb_kv_idx
        );

        // Set up for transposing V, only used if Transpose_V
        S2RTiledCopyVt s2r_tiled_copy_vt;
        R2STiledCopyV r2s_tiled_copy_v;
        auto s2r_thr_copy_vt = s2r_tiled_copy_vt.get_thread_slice(thread_idx);
        auto r2s_thr_copy_v = r2s_tiled_copy_v.get_thread_slice(thread_idx);
        // flat_divide(sVt, LDSM_divide_shape{}):  (64, 8, kHeadDim / 64, kBlockN / 8, kStages)
        Tensor tTranssVt_ = s2r_thr_copy_vt.partition_S(flat_divide(sVt, LDSM_divide_shape{}));  // ((16, 1), 1, 1, kHeadDim / 64, kBlockN / 32, kStages)
        // flat_divide(sV, STSM_divide_shape{}):  (8, 16, kHeadDim / 8, (4, kBlockN / 64), kStages)
        Tensor tTranssV_ = r2s_thr_copy_v.partition_D(flat_divide(sV, STSM_divide_shape{}));  // ((16, 1), 1, 1, kHeadDim / 64, (2, kBlockN / 64), kStages)
        CUTE_STATIC_ASSERT_V(rank(tTranssVt_) == rank(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<0>(tTranssVt_) == size<0>(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<1>(tTranssVt_) == size<1>(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<2>(tTranssVt_) == size<2>(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<3>(tTranssVt_) == size<3>(tTranssV_));
        CUTE_STATIC_ASSERT_V(size<4>(tTranssVt_) == size<4>(tTranssV_));
        // Faster to have 2 LDSM.T, byte permute, STSM for better ILP
        static constexpr int Transpose_ILP = (size<2>(tTranssVt_) * size<3>(tTranssVt_)) % 2 == 0 ? 2 : 1;
        Tensor tTranssVt = logical_divide(group_modes<1, rank(tTranssVt_) - 1>(tTranssVt_), Shape<Underscore, Int<Transpose_ILP>>{});  // ((16, 1), (2, kHeadDim / 64 * kBlockN / 32 / 2), kStages)
        Tensor tTranssV = logical_divide(group_modes<1, rank(tTranssV_) - 1>(tTranssV_), Shape<Underscore, Int<Transpose_ILP>>{});  // ((16, 1), (2, kHeadDim / 64 * kBlockN / 32 / 2), kStages)
        auto transpose_V = [&](int stage) {
            if constexpr (TransposeVSmem) {
                #pragma unroll
                for (int i = 0; i < size<1, 1>(tTranssVt); ++i) {
                    Tensor tTransrV = make_fragment_like(tTranssV(_, make_coord(_, _0{}), _0{}));
                    static_assert(size<0>(tTransrV) == 16);
                    Tensor tTransrV_64 = recast<uint2>(tTransrV);
                    cute::copy(s2r_tiled_copy_vt, tTranssVt(_, make_coord(_, i), stage), tTransrV);
                    #pragma unroll
                    for (int j = 0; j < size(tTransrV_64); ++j) {
                        uint32_t upper = tTransrV_64[j].x;
                        uint32_t lower = tTransrV_64[j].y;
                        tTransrV_64[j].x = __byte_perm(upper, lower, 0x6420);
                        tTransrV_64[j].y = __byte_perm(upper, lower, 0x7531);
                    }
                    cute::copy(r2s_tiled_copy_v, tTransrV, tTranssV(_, make_coord(_, i), stage));
                }
            }
        };

        uint16_t mcast_mask_kv = 0;
        if constexpr (cute::is_same_v<GmemTiledCopyKV, SM90_TMA_LOAD_MULTICAST>) {
            auto block_layout = Layout<ClusterShape>{}; // (m,n) -> block_id
            for (int m = 0; m < size<0>(block_layout); ++m) {
                mcast_mask_kv |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, _0{}));
            }
        }

        auto load_K = [&] (int const n_block, auto const& smem_pipe_write, auto need_seqlenk_masking_type) {
            pipeline_k.producer_acquire(smem_pipe_write);
            if constexpr (!PagedKVNonTMA) {
                auto [n_block_idx, bidb_kv_idx] = paged_kv_manager.get_indices_for_K_TMA();
                copy(params.tma_load_K.with(*pipeline_k.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_LAST),
                    tKgK_TMA(_, n_block_idx, bidb_kv_idx), tKsK_TMA(_, smem_pipe_write.index()));
                if constexpr (kSmemSc) {
                    int const sc_off = (bidb * get<2>(params.shape_K) + params.qhead_per_khead_divmod.divide(bidh)) * params.nblk_k + (kGroups == 4 ? 4 * n_block : 4 * (n_block >> 1));
                    float* sc_dst = shared_storage.tensors.mainloop.smem_kvsc.data() + 8 * smem_pipe_write.index();
                    cute::SM90_BULK_COPY_G2S::copy(params.ptr_k8s + sc_off, pipeline_k.producer_get_barrier(smem_pipe_write), sc_dst, 16);
                    cute::SM90_BULK_COPY_G2S::copy(params.ptr_v8s + sc_off, pipeline_k.producer_get_barrier(smem_pipe_write), sc_dst + 4, 16);
                }
            } else {
                constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
                paged_kv_manager.template load_K<Seqlenk_mask>(n_block, sK_pi(_, _, smem_pipe_write.index()));
                pipeline_k.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive);
            }
        };

        auto load_V = [&] (int const n_block, auto const& smem_pipe_write, auto need_seqlenk_masking_type) {
            auto pipeline_v_load = cute::conditional_return<!TransposeVSmem>(pipeline_v, pipeline_vt);
            pipeline_v_load.producer_acquire(smem_pipe_write);
            if constexpr (!PagedKVNonTMA) {
                auto [n_block_idx, bidb_kv_idx] = paged_kv_manager.get_indices_for_V_TMA();
                copy(params.tma_load_V.with(*pipeline_v_load.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_LAST),
                    tVgVt_TMA(_, n_block_idx, bidb_kv_idx), tVsVt_TMA(_, smem_pipe_write.index()));
            } else {
                constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
                paged_kv_manager.template load_V<Seqlenk_mask>(n_block, sVcpasync(_, _, smem_pipe_write.index()));
                pipeline_v_load.producer_commit(smem_pipe_write, cutlass::arch::cpasync_barrier_arrive);
            }
        };

        auto copy_Vt_to_V = [&] (auto const& smem_pipe_write) {
            // Instead of maintaining smem_pipe_read as a separate variable, we can just use smem_pipe_write,
            // and exploit the invariance that smem_pipe_write.phase() == smem_pipe_read.phase() ^ 1.
            // This saves 1 or 2 registers.
            PipelineState smem_pipe_read{smem_pipe_write.index(), smem_pipe_write.phase() ^ 1, smem_pipe_write.count()};
            pipeline_vt.consumer_wait(smem_pipe_read);
            pipeline_v.producer_acquire(smem_pipe_write);
            transpose_V(smem_pipe_write.index());
            // SMEM fence to make sure V is transposed before math
            cutlass::arch::fence_view_async_shared();
            pipeline_v.producer_commit(smem_pipe_write);
            // Very important: PipelineTmaAsync::consumer_release assumes that the warpgroup is synchronized
            // before calling. Without this we get race conditions.
            cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, cutlass::arch::ReservedNamedBarriers::TransposeBarrier /*id*/);
            pipeline_vt.consumer_release(smem_pipe_read);
        };

        int n_block = n_block_max - 1;

        int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        // If this is true, we're guaranteed that only the first warp will execute this function
        static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
        bool should_load_KV = !Use_TMA_KV || ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync());

        if (should_load_KV) {
            if constexpr (PagedKVNonTMA) {
                paged_kv_manager.template load_page_table<true /*Seqlenk_mask*/, true /*First_iter*/>(n_block);
            } else {
                paged_kv_manager.template load_page_table_TMA<true /*First_iter*/>(n_block);
            }
            if constexpr (TransposeVSmem) { load_V(n_block, smem_pipe_write, cute::true_type{} /*Seqlenk_mask*/); }
            // if (thread_idx == 0) { printf("Producer: main load, before load_K, index = %d\n", smem_pipe_write.index());}
            load_K(n_block, smem_pipe_write, cute::true_type{} /*Seqlenk_mask*/);
            // if (thread_idx == 0) { printf("Producer: main load, after load K, index = %d\n", smem_pipe_write.index());}
        }

        if constexpr (Use_TMA_Q) {
            // Wait for the MMA warpgroups to signal that smem_q is ready
            if (SingleProducerWarp || warp_idx_in_warpgroup == 0) {
                cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
            }

            if ((SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync()) {
                shared_storage.pipelines.barrier_Q.arrive_and_expect_tx(TmaTransactionBytesQ);
                copy(params.tma_load_Q.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Q), 0 /*mcast_mask*/, !Split ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_LAST),
                    tQgQ, tQsQ);
                if constexpr (HasQv) {
                    shared_storage.pipelines.barrier_Qv.arrive_and_expect_tx(TmaTransactionBytesQv);
                    copy(params.tma_load_Qv.with(reinterpret_cast<typename cutlass::arch::ClusterTransactionBarrier::ValueType&>(shared_storage.pipelines.barrier_Qv), 0 /*mcast_mask*/, !Split ? TMA::CacheHintSm90::EVICT_FIRST : TMA::CacheHintSm90::EVICT_LAST),
                        tQvgQv, tQvsQv);
                }
            }
        } else {  // Load Q with cp.async
            cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK + NumProducerThreads, static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
            Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
            Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
            using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumProducerThreads, Element>;
            PackGQAt::load_Q(mQ, sQ_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
            auto &barrier_Q = shared_storage.pipelines.barrier_Q;
            cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Q));
            barrier_Q.arrive();
            if constexpr (HasQv) {
                Tensor mQv = make_tensor(make_gmem_ptr(params.ptr_Qv + seqlen_info.offset_q * get<0>(params.stride_Qv)), params.shape_Qv_packed, params.stride_Qv_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
                Tensor sQv_pi = cute::as_position_independent_swizzle_tensor(sQv);
                using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK_QV{}), get<2>(TileShape_MNK_QV{}), NumProducerThreads, Element>;
                PackGQAt::load_Q(mQv, sQv_pi, params.qhead_per_khead_divmod, thread_idx, seqlen_info.seqlen_q, m_block);
                auto &barrier_Qv = shared_storage.pipelines.barrier_Qv;
                cutlass::arch::cpasync_barrier_arrive(reinterpret_cast<uint64_t*>(&barrier_Qv));
                barrier_Qv.arrive();
            }
        }

        // Wait for the MMA WGs to signal that smem_v are ready and V can be copied from gmem
        // Need ClusterBarrier, not just NamedBarrier. Otherwise we might have CTA 0 finishing the
        // TMA store on O first, call TMA multicast load on V, before CTA 1 can finishing TMA store on O.
        // if (thread_idx == 0) { printf("Producer: main load, before barrier_O, work_idx = %d\n", work_idx);}
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
        // if (thread_idx == 0) { printf("Producer: main load, after barrier_O\n");}

        if constexpr (!TransposeVSmem && !IntraWGOverlap) {
            if (should_load_KV) { load_V(n_block, smem_pipe_write, cute::true_type{} /*Seqlenk_mask*/); }
        }
        int n_block_prev = n_block;
        --n_block;
        #pragma unroll (!TransposeVSmem && Use_TMA_KV ? 2 : 1)
        for (; n_block >= n_block_min; --n_block) {
            PipelineState smem_pipe_write_v = smem_pipe_write; // copy the state, write_v is always 1 step behind
            ++smem_pipe_write;
            if (should_load_KV) {
                if constexpr (PagedKVNonTMA) {
                    paged_kv_manager.template load_page_table<false /*Seqlenk_mask*/>(n_block);
                } else {
                    paged_kv_manager.load_page_table_TMA(n_block);
                }
                if constexpr (TransposeVSmem) { load_V(n_block, smem_pipe_write, cute::false_type{} /*Seqlenk_mask*/); }
                load_K(n_block, smem_pipe_write, cute::false_type{} /*Seqlenk_mask*/);
                if constexpr (!TransposeVSmem) {
                    if constexpr (IntraWGOverlap) {
                        load_V(n_block_prev, smem_pipe_write_v, cute::true_type{} /*Seqlenk_mask*/);
                    } else {
                        load_V(n_block, smem_pipe_write, cute::false_type{} /*Seqlenk_mask*/);
                    }
                }
            }
            n_block_prev = n_block;
            if constexpr (TransposeVSmem) { copy_Vt_to_V(smem_pipe_write_v); }
        }
        scheduler_prefetch();
        if constexpr (!TransposeVSmem && IntraWGOverlap) {
            if (should_load_KV) { load_V(n_block_prev, smem_pipe_write, cute::true_type{} /*Seqlenk_mask*/); }
        }
        if constexpr (TransposeVSmem) { copy_Vt_to_V(smem_pipe_write); }
        ++smem_pipe_write;
        // At the end, all threads have the correct smem_pipe_write.
        ++work_idx;
    }

    template <typename SharedStorage>
    CUTLASS_DEVICE void
    load_tail(MainloopPipelineK pipeline_k, MainloopPipelineV pipeline_v, MainloopPipelineVt pipeline_vt,
              PipelineState& smem_pipe_write, SharedStorage &shared_storage, int const work_idx) {
        // If we don't wait for barrier_O here, when using Cluster, CTA0 might exit early and CTA1 will
        // try to arrive on barrier_O of CTA0, causing "unspecified launch failure".
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
        int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        // Issue the epilogue waits
        // TODO: check if this should be called by 1 thread or more
        if (warp_idx_in_warpgroup == 0 && cute::elect_one_sync()) {
            /* This helps avoid early exit of blocks in Cluster
            *  Waits for all stages to either be released (all Consumer UNLOCKs), or if the stage was never used
            *  then would just be acquired since the phase was still inverted from make_producer_start_state
            */
            pipeline_k.producer_tail(smem_pipe_write);
            pipeline_v.producer_tail(smem_pipe_write);
            if constexpr (TransposeVSmem) { pipeline_vt.producer_tail(smem_pipe_write); }
        }
    }

    CUTLASS_DEVICE void
    warp_scheduler_barrier_sync() {
        if constexpr (UseSchedulerBarrier) {
            cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync() /*id*/);
        }
    }

    CUTLASS_DEVICE void
    warp_scheduler_barrier_arrive() {
        if constexpr (UseSchedulerBarrier) {
            static_assert(NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);
            int const cur_WG = flash::canonical_warp_group_idx_nosync() - 1;
            int const next_WG = NumMmaWarpGroups == 2
                ? 1 - cur_WG
                : (cur_WG < NumMmaWarpGroups - 1 ? cur_WG + 1 : 0);
            cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) + next_WG /*id*/);
        }
    }

    CUTLASS_DEVICE void
    mma_init() {
        int warp_group_idx = flash::canonical_warp_group_idx_nosync();
        // Tell producers that smem_q is ready
        if (!LargeHeadDimV || warp_group_idx == 1) {
            cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
        }
        if (LargeHeadDimV && warp_group_idx > 1) {
            cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
        }
        if constexpr (UseSchedulerBarrier) {
            // We have NamedBarrier for up to 3 WGs
            static_assert(NumMmaWarpGroups == 2 || NumMmaWarpGroups == 3);
            // WG1 needs the very first signal to start
            if (warp_group_idx == 1) {
                cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) /*id*/);
            }
        }
    }

    // ## FQ8: flash::gemm with an explicit k-atom range [K0, K1): the PV splits
    // its contraction at the four 32-row V-scale groups (one fp8 k-atom each)
    // with accumulator basis rescales between (copy of the bwd fork's helper).
    template <bool zero_init, int wg_wait, int K0, int K1,
              typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
    CUTLASS_DEVICE static void fq8_gemm_krange(TiledMma& tiled_mma, Tensor0 const& tCrA, Tensor1 const& tCrB, Tensor2& tCrC) {
        constexpr bool Is_RS = !cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value;
        if constexpr (Is_RS) { warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA)); }
        warpgroup_fence_operand(tCrC);
        warpgroup_arrive();
        if constexpr (zero_init) { tiled_mma.accumulate_ = GMMA::ScaleOut::Zero; }
        CUTLASS_PRAGMA_UNROLL
        for (int k_block = K0; k_block < K1; ++k_block) {
            cute::gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
            tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        }
        warpgroup_commit_batch();
        if constexpr (wg_wait >= 0) { warpgroup_wait<wg_wait>(); }
        warpgroup_fence_operand(tCrC);
        if constexpr (Is_RS) { warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA)); }
    }

    template <typename SharedStorage, typename FrgTensorO, typename Softmax>
    CUTLASS_DEVICE bool
    mma(Params const& params,
        MainloopPipelineK pipeline_k,
        MainloopPipelineV pipeline_v,
        PipelineState& smem_pipe_read,
        FrgTensorO& tOrO,
        Softmax& softmax,
        int const thread_idx,
        int &work_idx,
        SeqlenInfo_t const& seqlen_info,
        cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
        SharedStorage& shared_storage
        ) {
        static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");
        static constexpr int kBlockM = get<0>(TileShape_MNK{});
        static constexpr int kBlockN = get<1>(TileShape_MNK{});

        // can't use auto [m_block, ...] = block_coord since structured binding cannot be captured in lambda
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        int const split_idx = get<3>(block_coord);
        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
        auto [n_block_min, n_block_max] = BlockMN_t::get_n_block_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);
        // It's possible to have n_block_max <= n_block_min. We don't want to load Q or change any barrier
        if constexpr (Is_causal || Is_local || Varlen || Split) {
            if (n_block_max <= n_block_min) { return false; }
        }

        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
        Tensor sP = [&] {
            if constexpr (MmaPV_is_RS) {
                // We might not have smem_p if !MmaPV_is_RS, just use smem_q as a placeholder since we don't use it
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutP{});
            } else {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_p.data()), SmemLayoutP{});
            }
        }();
        Tensor sScale = [&] {
            if constexpr (LargeHeadDimV) {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_scale.data()), SmemLayoutScale{});
            } else { // won't be used, just a placeholder
                return make_tensor(make_smem_ptr(static_cast<float*>(nullptr)), SmemLayoutScale{});
            }
        }();
        Tensor sQv = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_qv.data()), SmemLayoutQv{});
        Tensor sVMmaQV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVMmaQV{});

        if constexpr (!MmaQK_is_RS) {
            static_assert(stride<0>(typename TiledMmaQK::ALayout{}) == 0 and
                        stride<0>(typename TiledMmaQK::BLayout{}) == 0 and
                        size<0>(typename TiledMmaQK::ALayout{}) == cutlass::NumThreadsPerWarpGroup and
                        size<0>(typename TiledMmaQK::BLayout{}) == cutlass::NumThreadsPerWarpGroup,
                "Stride of the first mode must be 0 and the size of the mode must be NumThreadsPerWarpGroup");
        }
        static constexpr int MmaWarpGroups = size(TiledMmaPV{}) / cutlass::NumThreadsPerWarpGroup;
        Layout warp_group_thread_layout = make_layout(make_shape(Int<MmaWarpGroups>{}),
                                                      make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));

        int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
        TiledMmaQK tiled_mma_qk;
        TiledMmaPV tiled_mma_pv;
        TiledMmaQV tiled_mma_qv;
        auto wg_mma_qk = tiled_mma_qk.get_slice(warp_group_thread_layout(warp_group_idx));
        auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));
        auto wg_mma_qv = tiled_mma_qv.get_slice(warp_group_thread_layout(warp_group_idx));

        auto smem_tiled_copy_P = make_tiled_copy_C(SmemCopyAtomP{}, tiled_mma_qk);
        auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(thread_idx);

        // Allocate "fragments/descriptors"
        Tensor tSrQ = wg_mma_qk.partition_fragment_A(sQ);
        Tensor tSrK = wg_mma_qk.partition_fragment_B(sK);
        Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);
        Tensor tOsP = wg_mma_pv.partition_fragment_A(sP);
        Tensor tSrQv = wg_mma_qv.partition_fragment_A(sQv);
        Tensor tSrV = wg_mma_qv.partition_fragment_B(sVMmaQV);
        Tensor tPsP = smem_thr_copy_P.partition_D(cute::as_position_independent_swizzle_tensor(sP));

        // For storing scales to smem, only used when LargeHeadDimV
        auto thread_mma_pv = tiled_mma_pv.get_thread_slice(thread_idx);
        Tensor taccOcO = thread_mma_pv.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        auto store_scales = [&](auto& scales, int stage) {
            static_assert(CUTE_STATIC_V(size(scales)) == CUTE_STATIC_V(size(taccOcO_row)));
            #pragma unroll
            for (int mi = 0; mi < size(taccOcO_row); ++mi) {
                if (get<1>(taccOcO_row(_0{})) == 0) {
                    sScale(get<0>(taccOcO_row(mi)), stage) = scales(mi);
                }
            }
        };

        auto consumer_wait = [](auto& pipeline, auto& smem_pipe_read) {
            auto barrier_token = pipeline.consumer_try_wait(smem_pipe_read);
            pipeline.consumer_wait(smem_pipe_read, barrier_token);
        };

        int const seqlen_q = seqlen_info.seqlen_q;
        int const seqlen_k = seqlen_info.seqlen_k;
        int n_block = n_block_max - 1;

        flash::Mask<kBlockM, kBlockN, PackGQA, TiledMmaQK> mask(
            thread_idx, seqlen_q, seqlen_k, params.window_size_left, params.window_size_right, 0 /*sink_token_length*/,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod
        );

        float softcap_val = params.softcap_val;
        // ## FQ8: softcap is disabled; the recipe descale is per-block, applied
        // elementwise before the online softmax (see fq8_descale below).
        // Softcapping needs to happen before masking since if we apply after masking, softcapping
        // can turn -inf to e.g. -50.0, which can affect the attention softmax.
        auto scoremod_premask_fn = [&](auto& tSrS) {
            if constexpr (Has_softcap) { flash::apply_softcap(tSrS, softcap_val); }
        };

        auto write_P_to_smem = [&](auto& tOrP) {
            if constexpr (LargeHeadDimV) {
                cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
            }
            cute::copy(smem_tiled_copy_P, smem_thr_copy_P.retile_S(tOrP), tPsP);
        };

        auto arrive_on_P_write_barrier = [&] {
            cutlass::arch::fence_view_async_shared();
            __syncwarp();  // Only need syncwarp since each warp is using its own P values for MmaPV
            if constexpr (LargeHeadDimV) {
                cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
            }
        };

        auto &barrier_Q = shared_storage.pipelines.barrier_Q;
        if constexpr (!AppendKV) {
            barrier_Q.wait(work_idx % 2);
        } else {
            if (get<1>(params.shape_rotary) > 0) {  // Apply rotary to Q
                using Rotary_t = Rotary<kBlockM, kHeadDim, NumMmaThreadsQK, Element, !(Is_causal || Is_local) /*FixedPosition*/>;
                Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
                                params.ptr_rotary_sin, params.stride_rotary_sin,
                                params.is_rotary_interleaved, thread_idx, seqlen_q,
                                seqlen_info.seqlen_rotary);
                Tensor sQ_pi = cute::as_position_independent_swizzle_tensor(sQ);
                int const qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
                if (params.is_rotary_interleaved) {
                    auto [tRrCos, tRrSin] = cute::conditional_return<!PackGQA>(
                        rotary.template load_cos_sin<true /*kInterleaved*/>(m_block),
                        rotary.template load_cos_sin_packgqa<true /*kInterleaved*/>(m_block, params.qhead_per_khead_divmod)
                    );
                    barrier_Q.wait(work_idx % 2);
                    rotary.apply_Q_interleaved(sQ_pi, tRrCos, tRrSin, m_block, qhead_per_khead);
                } else {
                    auto [tRrCosCont, tRrSinCont] = cute::conditional_return<!PackGQA>(
                        rotary.template load_cos_sin<false /*kInterleaved*/>(m_block),
                        rotary.template load_cos_sin_packgqa<false /*kInterleaved*/>(m_block, params.qhead_per_khead_divmod)
                    );
                    barrier_Q.wait(work_idx % 2);
                    rotary.apply_Q_contiguous(sQ_pi, tRrCosCont, tRrSinCont, m_block, qhead_per_khead);
                }
                // SMEM fence to make sure the rotated Q is visible to GMMA
                cutlass::arch::fence_view_async_shared();
                cutlass::arch::NamedBarrier::sync(NumMmaThreadsQK, static_cast<uint32_t>(FwdNamedBarriers::QueryRotated) /*id*/);
            } else {
                barrier_Q.wait(work_idx % 2);
            }
        }

        if constexpr (MmaQK_is_RS) {
            using SmemCopyAtomQ = Copy_Atom<cute::SM75_U32x4_LDSM_N, Element>;
            auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma_qk);
            auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(thread_idx);
            Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
            Tensor tSsQ_copy_view = smem_thr_copy_Q.partition_S(cute::as_position_independent_swizzle_tensor(sQ));
            cute::copy(smem_tiled_copy_Q, tSsQ_copy_view, tSrQ_copy_view);
        }

        // ## FQ8: per-block scale bases and fragment helpers.  q8sc is a per-WG
        // scalar (kBlockM=128 splits 64/64 across the 2 consumer WGs); k8s/v8s are
        // per-32-row blocks, four per kBlockN=128 tile.  In the rowcol fragment
        // view the column group is exactly ni >> 3 (the within-thread low bits
        // never cross a 32-column boundary).
        int const fq8_bh = bidb * get<2>(params.shape_Q) + bidh;
        // ## Delta-Matching-128: one Q scale per 128-row m-block (both WGs); d256 keeps the per-WG 64-row block.
        float const fq8_q8sc = kQuantRowsQ == 64
            ? params.ptr_q8s[fq8_bh * params.nblk_q + 2 * m_block + warp_group_idx]
            : params.ptr_q8s[fq8_bh * params.nblk_q + (kBlockM % kQuantRowsQ == 0 ? m_block
                  : min((m_block * kBlockM + warp_group_idx * 64) / kQuantRowsQ, params.nblk_q - 1))];   // per-WG block
        // ## FP11-M16 (native GQA, READ side): k8s/v8s are per KV head
        // (b, h_k, nblk_k), matching the K/V TMA tensors (bidh_kv).  h_k == h
        // reproduces the M10 index arithmetic exactly.
        int const fq8_bh_k = (bidb * get<2>(params.shape_K) + bidh_kv) * params.nblk_k;
        float fq8_v[4] = {1.f, 1.f, 1.f, 1.f};
        // D256 SCPRE (bitwise): a step's four k-scales are loaded right after the QK issue (tOrD is dead there), so the
        // global-load latency hides under the QK gemm instead of sitting between the QK retire and the descale.
        static constexpr bool kD256ScPre = FA3FP11_D256_SCPRE && kHeadDim >= 256 && kGroups == 4 && kColsPerGroup == 8 && !kSmemSc;
        float fq8_kpre[4] = {1.f, 1.f, 1.f, 1.f};
        auto fq8_pre_sc = [&](int n_blk) __attribute__((always_inline)) {
            if constexpr (kD256ScPre) {
                #pragma unroll
                for (int g = 0; g < 4; ++g) { fq8_kpre[g] = params.ptr_k8s[fq8_bh_k + 4 * n_blk + g]; }
            }
        };
        float fq8_ksc[4] = {1.f, 1.f, 1.f, 1.f}, fq8_vsc[4] = {1.f, 1.f, 1.f, 1.f};   // from smem after the K wait
        auto fq8_read_sc = [&](int stage, int n_blk) {
            if constexpr (kSmemSc) {
                if constexpr (kGroups == 4) {
                    float const* sc = shared_storage.tensors.mainloop.smem_kvsc.data() + 8 * stage;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) { fq8_ksc[g] = sc[g]; fq8_vsc[g] = sc[4 + g]; }
                } else {
                float const* sc = shared_storage.tensors.mainloop.smem_kvsc.data() + 8 * stage + 2 * (n_blk & 1);
                fq8_ksc[0] = sc[0]; fq8_ksc[1] = sc[1]; fq8_vsc[0] = sc[4]; fq8_vsc[1] = sc[5];
                }
            }
        };
        // Descales S; may_mask_c marks a tile that may hold masked scores.
        auto fq8_descale = [&](auto& tSrS_, int n_blk, auto may_mask_c) {
            auto sc_ = make_tensor(tSrS_.data(), flash::convert_layout_acc_rowcol(tSrS_.layout()));
            static_assert(decltype(size<1>(sc_))::value == kRowcol, "delta_matching fwd: rowcol width must match kBlockN / 4");
            if constexpr (kGroups == 4 && kColsPerGroup == 8) {
            // d256: the descale is floored at FLT_MIN on the steps that may mask.
            auto gk = [&](int g) {
                float const x = fq8_q8sc * (kD256ScPre ? fq8_kpre[g] : params.ptr_k8s[fq8_bh_k + 4 * n_blk + g]);
                if constexpr (decltype(may_mask_c)::value) { return fmaxf(x, 1.17549435e-38f); } else { return x; }
            };
            float const g_[4] = {gk(0), gk(1), gk(2), gk(3)};
            #pragma unroll
            for (int mi = 0; mi < size<0>(sc_); ++mi) {
                #pragma unroll
                for (int ni = 0; ni < size<1>(sc_); ++ni) { sc_(mi, ni) *= g_[ni >> 3]; }
            }
            } else if constexpr (kGroups == 4) {
            // ## Delta-Matching-128 F3: four 64-key groups (16 rowcol columns each) per 256-key tile.
            // Scales floored at FLT_MIN: a zero Q / K scale would give -inf * 0 = NaN on masked scores.
            float const g_[4] = {
                fmaxf(fq8_q8sc * (kSmemSc ? fq8_ksc[0] : params.ptr_k8s[fq8_bh_k + 4 * n_blk + 0]), 1.17549435e-38f),
                fmaxf(fq8_q8sc * (kSmemSc ? fq8_ksc[1] : params.ptr_k8s[fq8_bh_k + 4 * n_blk + 1]), 1.17549435e-38f),
                fmaxf(fq8_q8sc * (kSmemSc ? fq8_ksc[2] : params.ptr_k8s[fq8_bh_k + 4 * n_blk + 2]), 1.17549435e-38f),
                fmaxf(fq8_q8sc * (kSmemSc ? fq8_ksc[3] : params.ptr_k8s[fq8_bh_k + 4 * n_blk + 3]), 1.17549435e-38f)};
            #pragma unroll
            for (int mi = 0; mi < size<0>(sc_); ++mi) {
                #pragma unroll
                for (int ni = 0; ni < size<1>(sc_); ++ni) { sc_(mi, ni) *= g_[ni >> 4]; }
            }
            } else {
            // ## Delta-Matching-128: two 64-key groups (16 rowcol columns each).
            float const g_[2] = {   // floored at FLT_MIN (see the F3 branch)
                fmaxf(fq8_q8sc * (kSmemSc ? fq8_ksc[0] : params.ptr_k8s[fq8_bh_k + 2 * n_blk + 0]), 1.17549435e-38f),
                fmaxf(fq8_q8sc * (kSmemSc ? fq8_ksc[1] : params.ptr_k8s[fq8_bh_k + 2 * n_blk + 1]), 1.17549435e-38f)};
            #pragma unroll
            for (int mi = 0; mi < size<0>(sc_); ++mi) {
                #pragma unroll
                for (int ni = 0; ni < size<1>(sc_); ++ni) { sc_(mi, ni) *= g_[ni >> 4]; }
            }
            }
        };
        auto fq8_gsc = [&](int n_blk, float (&g_)[kGroups]) {
            // Floored at FLT_MIN: a zero Q / K scale would give -inf * 0 = NaN on masked scores.
            #pragma unroll
            for (int g = 0; g < kGroups; ++g) { g_[g] = fmaxf(fq8_q8sc * (kSmemSc ? fq8_ksc[g] : params.ptr_k8s[fq8_bh_k + kGroups * n_blk + g]), 1.17549435e-38f); }
        };
        auto fq8_load_v = [&](int n_blk) {
            if constexpr (kGroups == 4 && kSmemSc) {
            fq8_v[0] = fq8_vsc[0]; fq8_v[1] = fq8_vsc[1]; fq8_v[2] = fq8_vsc[2]; fq8_v[3] = fq8_vsc[3];
            } else if constexpr (kGroups == 4) {
            fq8_v[0] = params.ptr_v8s[fq8_bh_k + 4 * n_blk + 0];
            fq8_v[1] = params.ptr_v8s[fq8_bh_k + 4 * n_blk + 1];
            fq8_v[2] = params.ptr_v8s[fq8_bh_k + 4 * n_blk + 2];
            fq8_v[3] = params.ptr_v8s[fq8_bh_k + 4 * n_blk + 3];
            } else if constexpr (kSmemSc) {
            fq8_v[0] = fq8_vsc[0]; fq8_v[1] = fq8_vsc[1];
            } else {
            fq8_v[0] = params.ptr_v8s[fq8_bh_k + 2 * n_blk + 0];
            fq8_v[1] = params.ptr_v8s[fq8_bh_k + 2 * n_blk + 1];
            }
        };
        // ## FQ8F: the within-tile basis ratio rho_g = w_{g-1}/w_g, per row.
        //     rho_g = (v8sc_{g-1} / v8sc_g) * 2^(ms_{g-1} - ms_g),   g = 1,2,3
        // ms_* are ABSOLUTE log2 offsets (softmax_fq8f.h), so the running max
        // cancels identically and no alpha appears.  Guarded at [1e-30, 1e30]:
        // the analytic bound is 2^B times the V-scale spread, so the guard is a
        // NaN/uninitialized tripwire, not part of the algebra.
        // ## V3-TILEPROMOTE: UNCHANGED, but it now rescales the TEMP tOrD, not
        // tOrO, and its chain is at most 3 steps long (one 128-key tile) instead
        // of the whole row.  Cross-tile there is no rho at all: tOrO is in true
        // exp(-m_run) units and takes alpha instead.
        auto fq8_rho = [&](auto& sm_, int g) {
            typename Softmax::TensorT r_;
            float const vr_ = fq8_v[g - 1] / fq8_v[g];
            #pragma unroll
            for (int mi = 0; mi < size(r_); ++mi) {
                r_(mi) = fminf(fmaxf(vr_ * exp2f(sm_.ms_[g - 1](mi) - sm_.ms_[g](mi)), 1e-30f), 1e30f);
            }
            return r_;
        };

        if constexpr (IntraWGOverlap) {
            Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
            consumer_wait(pipeline_k, smem_pipe_read);
            fq8_read_sc(smem_pipe_read.index(), n_block);
            fq8_pre_sc(n_block);
            flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
            warpgroup_wait<0>();
            pipeline_k.consumer_release(smem_pipe_read);
            if constexpr (HasQv) {
                shared_storage.pipelines.barrier_Qv.wait(work_idx % 2);
                consumer_wait(pipeline_v, smem_pipe_read);
                flash::gemm</*zero_init=*/false, /*wg_wait=*/0>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
            }
            scoremod_premask_fn(tSrS);
            mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
            // The first (masked) tile keeps the exact descale.
            fq8_descale(tSrS, n_block, cute::true_type{});   // ## FQ8: codes -> true S (mask's -inf survives)

            Tensor scores_scale = [&] {
                return softmax.template max_get_scale_grouped</*Is_first=*/true, /*Check_inf=*/true>(tSrS);
            }();
            // Don't need to store scales to send to WG1 (in the case of LargeHeadDimV) since it's 1.f

            // ## FQ8F: builds this tile's four per-row bases ms_[0..3] and the
            // e4m3-bound codes on them.  No V-fold: the per-32 V descale is
            // carried by the accumulator's basis instead (see rho above).
            if constexpr (kFwdLazy) { softmax.init_ref(); }
            softmax.template online_softmax_grouped</*Is_first=*/true, /*Check_inf=*/true>(tSrS);
            fq8_load_v(n_block);   // ## FQ8: this P-hat tile's four v-scales
            if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
            Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
            Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
            convert_type_out(tOrP_acc, tOrP);
            if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
            if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
            if constexpr (!MmaPV_is_RS) { arrive_on_P_write_barrier(); }
            --n_block;

            // Need to initialize tOrO in the case of RescaleOBeforeGemm where we will scale tOrO even in the 1st iter
            clear(tOrO);
            // tiled_mma_pv.accumulate_ = GMMA::ScaleOut::Zero;

            // ## V3-TILEPROMOTE: the per-TILE temp accumulator.  Every 128-key
            // tile's PV product is formed here from ZERO (the g=0 sub-gemm
            // carries zero_init=true), so the fp8 tensor core's ~14-bit
            // accumulate is committed relative to the TILE partial only.  The
            // four per-32-key P-hat bases are applied INSIDE the temp, by the
            // same three rho rescales the in-place rotation used, and the whole
            // tile is promoted into tOrO once, on CUDA cores, in fp32.
            // The temp accumulator type: ONE head-dim slab wide, 128/kPVNSplit
            // fp32 regs per thread.  It is declared as a LOCAL inside each user
            // (fwd_step and the tail) rather than captured by the helper
            // lambdas: capturing a register-backed cute Tensor by reference in a
            // lambda that nvcc then declines to inline puts the whole fragment
            // in local memory, which is exactly the C7510 failure mode this
            // variant hit at 37-94 ms.
            // ## FP11-M16 probe: NSPLIT 4 (32-reg temps) allowed; the certified pin is 2.
            static_assert(kPVNSplit == 1 || kPVNSplit == 2 || kPVNSplit == 4 || kPVNSplit == 8, "delta_matching fwd: kPVNSplit must be 1, 2, 4 or 8 (8 = FWDG4)");
            auto make_tOrD = [&] { return partition_fragment_C(tiled_mma_pv, Shape<Int<kBlockM>, Int<kHeadDimV / kPVNSplit>>{}); };

            // Slab views.  ni_c MUST be a compile-time constant: a runtime index
            // into a register-backed cute Tensor forces the whole fragment to
            // local memory.  Both helpers only re-wrap an existing slice with a
            // singleton MMA_N mode so fq8_gemm_krange and promote_o see the
            // rank-3 (frag, MMA_M, MMA_N) shape they expect, unmodified.
            auto pv_B_slab = [&](auto ni_c, auto tOrV_stage) {
                auto s = tOrV_stage(_, ni_c, _);                      // (frag, MMA_K)
                return make_tensor(s.data(), make_layout(get<0>(s.layout()), Layout<_1, _0>{}, get<1>(s.layout())));
            };
            auto pv_O_slab = [&](auto ni_c) {
                auto s = tOrO(_, _, ni_c);                            // (frag, MMA_M)
                return make_tensor(s.data(), make_layout(get<0>(s.layout()), get<1>(s.layout()), Layout<_1, _0>{}));
            };
            auto fq8_promote_slab = [&](auto ni_c, auto& D_) {
                auto O_ = pv_O_slab(ni_c);
                if constexpr (kFwdLazy) { softmax.promote_o(O_, D_, softmax.template basis_ref<kGroups - 1>(fq8_v[kGroups - 1])); }
                else { softmax.promote_o(O_, D_, softmax.basis_last(fq8_v[kGroups - 1])); }
            };
            // Helpers for the lazy O rescale, run on the consumed tile when its softmax ends.
            static constexpr bool kPreW = kFwdLazy && kGroups == 2 && kPVNSplit == 1 && kSchedPVFirst;
            float fq8_pre_r1[2] = {1.f, 1.f}, fq8_pre_w[2] = {0.f, 0.f};
            auto fq8_prep_w = [&]() __attribute__((always_inline)) {
                if constexpr (kPreW) {
                    auto w_ = softmax.template basis_ref<kGroups - 1>(fq8_v[kGroups - 1]);
                    fq8_pre_w[0] = w_(0); fq8_pre_w[1] = w_(1);
                }
            };
            auto fq8_prep = [&]() __attribute__((always_inline)) {
                if constexpr (kPreW) {
                    auto r_ = fq8_rho(softmax, 1);
                    fq8_pre_r1[0] = r_(0); fq8_pre_r1[1] = r_(1);
                    fq8_prep_w();
                }
            };
            auto fq8_lazy_rebase = [&](auto ci_c) __attribute__((always_inline)) {
                static constexpr bool kCi = decltype(ci_c)::value;
                if constexpr (kFwdLazy) {
                    bool need_ = false;
                    #pragma unroll
                    for (int mi = 0; mi < size(softmax.mref_); ++mi) {
                        need_ |= fabsf(softmax.template max_l2<kCi>(mi) - softmax.mref_(mi)) > 8.f;
                    }
                    if (__any_sync(0xffffffff, need_)) {
                        typename Softmax::TensorT f_;
                        #pragma unroll
                        for (int mi = 0; mi < size(f_); ++mi) {
                            float const m_ = softmax.template max_l2<true>(mi);
                            // <= 2^8: a row's first promote passes the |m l2 - mref| <= 8 test (a row masked in the
                            // first tile starts at mref 0 and may sit below it), and m only grows after that.  A larger
                            // factor is only met on a row still at O = 0; the clamp keeps it finite (no inf * 0).
                            f_(mi) = fminf(exp2f(softmax.mref_(mi) - m_), 256.f); softmax.mref_(mi) = m_;
                        }
                        softmax.rescale_o(tOrO, f_);
                        fq8_prep_w();   // the weight against the new reference
                    }
                }
            };

            fq8_prep();   // the prologue tile
            // Rebase the old output before either split PV slab is promoted.
            static constexpr bool kSplitRebase = kSchedPVFirst && kFwdLazy && kHeadDim == 128
                && kGroups == 2 && kPVNSplit == 2;

            // The four-group PV chain for ONE head-dim slab.  With Defer, the
            // group-3 sub-gemm is left IN FLIGHT and its promote is issued by
            // the caller, which is the only place that knows when ms_[3] and
            // row_max are about to die.
            auto fq8_pv_slab = [&](auto ni_c, auto tOrV_stage, auto defer_c, auto& D_) {
                static constexpr bool Defer = decltype(defer_c)::value;
                auto B_ = pv_B_slab(ni_c, tOrV_stage);
                auto O_ = pv_O_slab(ni_c);
                if constexpr (kGroups == 2) {
                    // ## Delta-Matching-128: two 64-key groups per 128-key tile = two 2-atom sub-gemms into the
                    // zero-init temp, ONE rho rescale (group 1 onto group 0's basis) and one promote per tile
                    // (the d256 chain below with 4 groups: three rho rescales).  Same realization class.
                    auto const rho1_ = fq8_rho(softmax, 1);
                    fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 0, 2>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.rescale_o(D_, rho1_);
                    fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/Defer ? -1 : 0, 2, 4>(tiled_mma_pv, tOrP, B_, D_);
                } else if constexpr (kGroups == 4 && kAtomsPerGroup == 2) {
                    // ## Delta-Matching-128 F3: four 64-key groups per 256-key tile (2 k-atoms each), the d256 chain's shape.
                    // The rho are computed before the chain, off the path from a sub-gemm's retire to the next issue.
                    auto const rho1_ = fq8_rho(softmax, 1);
                    auto const rho2_ = fq8_rho(softmax, 2);
                    auto const rho3_ = fq8_rho(softmax, 3);
                    fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 0, 2>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.rescale_o(D_, rho1_);
                    fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/0, 2, 4>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.rescale_o(D_, rho2_);
                    fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/0, 4, 6>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.rescale_o(D_, rho3_);
                    fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/Defer ? -1 : 0, 6, 8>(tiled_mma_pv, tOrP, B_, D_);
                } else if constexpr (kGroupsPerPromote == 4) {
                    fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 0, 1>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.rescale_o(D_, fq8_rho(softmax, 1));
                    fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/0, 1, 2>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.rescale_o(D_, fq8_rho(softmax, 2));
                    fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/0, 2, 3>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.rescale_o(D_, fq8_rho(softmax, 3));
                    fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/Defer ? -1 : 0, 3, 4>(tiled_mma_pv, tOrP, B_, D_);
                } else if constexpr (kGroupsPerPromote == 2) {
                    fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 0, 1>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.rescale_o(D_, fq8_rho(softmax, 1));
                    fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/0, 1, 2>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.promote_o(O_, D_, softmax.template basis<1>(fq8_v[1]));
                    fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 2, 3>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.rescale_o(D_, fq8_rho(softmax, 3));
                    fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/Defer ? -1 : 0, 3, 4>(tiled_mma_pv, tOrP, B_, D_);
                } else {
                    fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 0, 1>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.promote_o(O_, D_, softmax.template basis<0>(fq8_v[0]));
                    fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 1, 2>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.promote_o(O_, D_, softmax.template basis<1>(fq8_v[1]));
                    fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 2, 3>(tiled_mma_pv, tOrP, B_, D_);
                    softmax.promote_o(O_, D_, softmax.template basis<2>(fq8_v[2]));
                    fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/Defer ? -1 : 0, 3, 4>(tiled_mma_pv, tOrP, B_, D_);
                }
                if constexpr (!Defer) { fq8_promote_slab(ni_c, D_); }
            };

            // All slabs of one 128-key tile; the LAST slab's group-3 sub-gemm is
            // left in flight and its promote deferred to fq8_promote_last().
            // ## FP11-M16 FWDIL (scheduling only, bitwise): with kPVNSplit == 4 the
            // temp is 32 regs, so TWO slab temps fit in the 64 registers the M10
            // schedule spends on one; slabs (a, b) are driven as two interleaved
            // chains: while slab a's group-g gemm is in flight, slab b's group-(g-1)
            // result is rescaled, and vice versa (warpgroup_wait<1> retires only
            // the older of the two gemms).  Every temp still sees exactly the M10
            // sequence of ops (zero-init gemm, rho1, gemm, rho2, gemm, rho3, gemm,
            // promote) on its own elements; rho_g / w3 are per-row scalars shared
            // by the slabs.  Targets the 6 serialized rescale bubbles per tile
            // the ncu barrier/wait stalls come from.
            auto fq8_pv_pair = [&](auto na_c, auto nb_c, auto tOrV_stage, auto defer_b_c, auto& Da, auto& Db) __attribute__((always_inline)) {
                static constexpr bool DeferB = decltype(defer_b_c)::value;
                auto Ba = pv_B_slab(na_c, tOrV_stage);
                auto Bb = pv_B_slab(nb_c, tOrV_stage);
                auto Oa = pv_O_slab(na_c);
                fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/-1, 0, 1>(tiled_mma_pv, tOrP, Ba, Da);
                fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/-1, 0, 1>(tiled_mma_pv, tOrP, Bb, Db);
                warpgroup_wait<1>(); warpgroup_fence_operand(Da);
                softmax.rescale_o(Da, fq8_rho(softmax, 1));
                fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 1, 2>(tiled_mma_pv, tOrP, Ba, Da);
                warpgroup_wait<1>(); warpgroup_fence_operand(Db);
                softmax.rescale_o(Db, fq8_rho(softmax, 1));
                fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 1, 2>(tiled_mma_pv, tOrP, Bb, Db);
                warpgroup_wait<1>(); warpgroup_fence_operand(Da);
                softmax.rescale_o(Da, fq8_rho(softmax, 2));
                fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 2, 3>(tiled_mma_pv, tOrP, Ba, Da);
                warpgroup_wait<1>(); warpgroup_fence_operand(Db);
                softmax.rescale_o(Db, fq8_rho(softmax, 2));
                fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 2, 3>(tiled_mma_pv, tOrP, Bb, Db);
                warpgroup_wait<1>(); warpgroup_fence_operand(Da);
                softmax.rescale_o(Da, fq8_rho(softmax, 3));
                fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 3, 4>(tiled_mma_pv, tOrP, Ba, Da);
                warpgroup_wait<1>(); warpgroup_fence_operand(Db);
                softmax.rescale_o(Db, fq8_rho(softmax, 3));
                fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 3, 4>(tiled_mma_pv, tOrP, Bb, Db);
                warpgroup_wait<1>(); warpgroup_fence_operand(Da);
                softmax.promote_o(Oa, Da, softmax.basis_last(fq8_v[3]));
                if constexpr (!DeferB) {
                    warpgroup_wait<0>(); warpgroup_fence_operand(Db);
                    auto Ob = pv_O_slab(nb_c);
                    softmax.promote_o(Ob, Db, softmax.basis_last(fq8_v[3]));
                }
            };
// ## FP11-M17 FWDIL2: the interleaved pair as a MACRO (no function boundary, no captured fragments).  Temps
// Da / Db are locals of the CALLER's scope; each sees the M10 sequence: zero-init k0 gemm, rho1, k1, rho2, k2,
// rho3, k3, promote (Db's promote deferred when DEFERB so the caller's wait<0> + fq8_promote_last take it).
#define FQ8_PV_PAIR_INLINE(NA_C, NB_C, VSTAGE, DEFERB, Da, Db)                                              \
    {                                                                                                          \
        auto Ba_ = pv_B_slab(NA_C, VSTAGE);                                                                    \
        auto Bb_ = pv_B_slab(NB_C, VSTAGE);                                                                    \
        auto Oa_ = pv_O_slab(NA_C);                                                                            \
        fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/-1, 0, 1>(tiled_mma_pv, tOrP, Ba_, Da);               \
        fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/-1, 0, 1>(tiled_mma_pv, tOrP, Bb_, Db);               \
        auto rho1_ = fq8_rho(softmax, 1);                                                                      \
        warpgroup_wait<1>(); warpgroup_fence_operand(Da);                                                      \
        softmax.rescale_o(Da, rho1_);                                                                          \
        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 1, 2>(tiled_mma_pv, tOrP, Ba_, Da);               \
        warpgroup_wait<1>(); warpgroup_fence_operand(Db);                                                      \
        softmax.rescale_o(Db, rho1_);                                                                          \
        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 1, 2>(tiled_mma_pv, tOrP, Bb_, Db);               \
        auto rho2_ = fq8_rho(softmax, 2);                                                                      \
        warpgroup_wait<1>(); warpgroup_fence_operand(Da);                                                      \
        softmax.rescale_o(Da, rho2_);                                                                          \
        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 2, 3>(tiled_mma_pv, tOrP, Ba_, Da);               \
        warpgroup_wait<1>(); warpgroup_fence_operand(Db);                                                      \
        softmax.rescale_o(Db, rho2_);                                                                          \
        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 2, 3>(tiled_mma_pv, tOrP, Bb_, Db);               \
        auto rho3_ = fq8_rho(softmax, 3);                                                                      \
        warpgroup_wait<1>(); warpgroup_fence_operand(Da);                                                      \
        softmax.rescale_o(Da, rho3_);                                                                          \
        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 3, 4>(tiled_mma_pv, tOrP, Ba_, Da);               \
        warpgroup_wait<1>(); warpgroup_fence_operand(Db);                                                      \
        softmax.rescale_o(Db, rho3_);                                                                          \
        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 3, 4>(tiled_mma_pv, tOrP, Bb_, Db);               \
        warpgroup_wait<1>(); warpgroup_fence_operand(Da);                                                      \
        softmax.promote_o(Oa_, Da, softmax.basis_last(fq8_v[3]));                                              \
        if constexpr (!(DEFERB)) {                                                                             \
            warpgroup_wait<0>(); warpgroup_fence_operand(Db);                                                  \
            auto Ob_ = pv_O_slab(NB_C);                                                                        \
            softmax.promote_o(Ob_, Db, softmax.basis_last(fq8_v[3]));                                          \
        }                                                                                                      \
    }
            auto fq8_pv_tile = [&](auto tOrV_stage, auto& D_) {
                // slabs 0 .. kPVNSplit-2 promoted in place; the LAST slab deferred
                if constexpr (kPVNSplit >= 2) {
                    fq8_pv_slab(cute::Int<0>{}, tOrV_stage, cute::false_type{}, D_);
                }
                if constexpr (kPVNSplit >= 4) {
                    fq8_pv_slab(cute::Int<1>{}, tOrV_stage, cute::false_type{}, D_);
                    fq8_pv_slab(cute::Int<2>{}, tOrV_stage, cute::false_type{}, D_);
                }
                if constexpr (kPVNSplit >= 8) {
                    fq8_pv_slab(cute::Int<3>{}, tOrV_stage, cute::false_type{}, D_);
                    fq8_pv_slab(cute::Int<4>{}, tOrV_stage, cute::false_type{}, D_);
                    fq8_pv_slab(cute::Int<5>{}, tOrV_stage, cute::false_type{}, D_);
                    fq8_pv_slab(cute::Int<6>{}, tOrV_stage, cute::false_type{}, D_);
                }
                fq8_pv_slab(cute::Int<kPVNSplit - 1>{}, tOrV_stage, cute::true_type{}, D_);
            };
            auto fq8_promote_last = [&](auto& D_) { fq8_promote_slab(cute::Int<kPVNSplit - 1>{}, D_); };

            // ## V3-TILEPROMOTE: the step, with the PV chain moved AHEAD of the
            // QK gemm when kSchedPVFirst.  That reorder is the entire register
            // plan: tSrS (64 fp32/thread) is the QK wgmma's destination and is
            // live from the moment QK is issued, so with QK first the peak is
            //     tOrO 128 + tSrS 64 + tOrD 64 + tOrP 16 = 272
            // against a hard 240 (MmaRegisterRequirement, 2 consumer WGs), and
            // ptxas spills and then OUTLINES the whole body, serialising every
            // wgmma.  With PV first, tSrS is dead across the PV chain and tOrD
            // is dead across the QK gemm and the softmax, so the two 64-register
            // fragments have disjoint live ranges and the peak is
            //     tOrO 128 + max(tOrD, tSrS) 64 + tOrP 16 = 208,
            // exactly the parent's.  The price is the QK/PV wgmma overlap.
            // always_inline is load-bearing, not cosmetic: at this size nvcc
            // OUTLINES the causal instantiation of this lambda, and an outlined
            // call takes tOrO / tOrD / tOrP by reference, i.e. it puts all three
            // register fragments in LOCAL memory (measured: 1600 B stack frame)
            // and ptxas then reports C7510, "wgmma instructions are serialized
            // due to wgmma pipeline crossing function boundary".  Measured cost
            // of letting it outline: 37.5 ms vs 0.69 ms for the parent.
            static constexpr bool kD256AD = FA3FP11_D256_ALPHADEF && kHeadDim == 256 && kGroups == 4 && kAtomsPerGroup == 1
                && kGroupsPerPromote == 4 && kPVNSplit == 2 && !kFwdLazy && !LargeHeadDimV;
// One 128-wide slab of the D256 chain (zero-init k0, rho1, k1, rho2, k2, rho3, k3, promote) with a quarter of the
// slab's pending alpha rescale issued while each sub-gemm is in flight.
#define FQ8_D256_AQ(O_, Q_)                                                                                     \
    {                                                                                                          \
        auto orc_ = make_tensor(O_.data(), flash::convert_layout_acc_rowcol(O_.layout()));                    \
        _Pragma("unroll") for (int mi = 0; mi < size<0>(orc_); ++mi) {                                         \
            _Pragma("unroll") for (int ni = (Q_) * (size<1>(orc_) / 4); ni < ((Q_) + 1) * (size<1>(orc_) / 4); ++ni) { \
                orc_(mi, ni) *= scores_scale(mi); }                                                            \
        }                                                                                                      \
    }
#define FQ8_D256_SLAB_AD(NI_C, VST, LAST)                                                                       \
    {                                                                                                          \
        auto B_ = pv_B_slab(NI_C, VST);                                                                        \
        auto O_ = pv_O_slab(NI_C);                                                                             \
        fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/-1, 0, 1>(tiled_mma_pv, tOrP, B_, tOrD);              \
        FQ8_D256_AQ(O_, 0)                                                                                     \
        warpgroup_wait<0>(); warpgroup_fence_operand(tOrD);                                                    \
        softmax.rescale_o(tOrD, fq8_rho(softmax, 1));                                                          \
        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 1, 2>(tiled_mma_pv, tOrP, B_, tOrD);              \
        FQ8_D256_AQ(O_, 1)                                                                                     \
        warpgroup_wait<0>(); warpgroup_fence_operand(tOrD);                                                    \
        softmax.rescale_o(tOrD, fq8_rho(softmax, 2));                                                          \
        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 2, 3>(tiled_mma_pv, tOrP, B_, tOrD);              \
        FQ8_D256_AQ(O_, 2)                                                                                     \
        warpgroup_wait<0>(); warpgroup_fence_operand(tOrD);                                                    \
        softmax.rescale_o(tOrD, fq8_rho(softmax, 3));                                                          \
        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/-1, 3, 4>(tiled_mma_pv, tOrP, B_, tOrD);              \
        FQ8_D256_AQ(O_, 3)                                                                                     \
        warpgroup_wait<0>(); warpgroup_fence_operand(tOrD);                                                    \
        if constexpr (LAST) { fq8_lazy_rebase(cute::true_type{}); }                                            \
        softmax.promote_o(O_, tOrD, softmax.basis_last(fq8_v[3]));                                             \
    }
            // Scheduler-barrier ids, once per work tile.
            int const fq8_bar_sync_id = static_cast<int>(FwdNamedBarriers::WarpSchedulerWG1) + warp_group_idx;
            int const fq8_bar_arv_id = static_cast<int>(FwdNamedBarriers::WarpSchedulerWG1)
                + (NumMmaWarpGroups == 2 ? 1 - warp_group_idx : (warp_group_idx < NumMmaWarpGroups - 1 ? warp_group_idx + 1 : 0));
            auto fwd_step = [&](int const n_block, auto mask_fn, auto check_inf_type) __attribute__((always_inline)) {
                static constexpr bool Check_inf = decltype(check_inf_type)::value;
                PipelineState smem_pipe_read_v(smem_pipe_read.index(), smem_pipe_read.phase(), smem_pipe_read.count());
                ++smem_pipe_read;
                if constexpr (kSchedPVFirst) {
                    static_assert(!HasQv, "delta_matching fwd: PV-first schedule assumes !HasQv");
                    // ---- PV + promote for the CONSUMED tile (codes in tOrP) ----
                    consumer_wait(pipeline_v, smem_pipe_read_v);
                    // The lazy rebase, rho and promote weight depend only on the consumed tile, so they run before the
                    // ring turn; the turn keeps the PV sub-gemms, the rescale, the promote and the QK issue.
                    static constexpr bool kPreTurn = kFwdLazy && kGroups == 2 && kPVNSplit == 1;
                    if constexpr (kPreTurn || kSplitRebase) { fq8_lazy_rebase(cute::bool_constant<Check_inf>{}); }
                    static_assert(!kPreTurn || kPreW);
                    typename Softmax::TensorT pre_r1_, pre_w_;
                    pre_r1_(0) = fq8_pre_r1[0]; pre_r1_(1) = fq8_pre_r1[1]; pre_w_(0) = fq8_pre_w[0]; pre_w_(1) = fq8_pre_w[1];
                    // The same for the 256-key tile (three rho).  Without FWDLAZY the weight is basis_last: ms_[3]
                    // and the running max stay intact until max_get_scale_grouped below.
                    static constexpr bool kPreTurn4 = kGroups == 4 && kAtomsPerGroup == 2 && kPVNSplit == 1 && kHeadDim < 256;
                    if constexpr (kPreTurn4) { fq8_lazy_rebase(cute::bool_constant<Check_inf>{}); }
                    auto const p4r1_ = [&] { if constexpr (kPreTurn4) { return fq8_rho(softmax, 1); } else { return typename Softmax::TensorT{}; } }();
                    auto const p4r2_ = [&] { if constexpr (kPreTurn4) { return fq8_rho(softmax, 2); } else { return typename Softmax::TensorT{}; } }();
                    auto const p4r3_ = [&] { if constexpr (kPreTurn4) { return fq8_rho(softmax, 3); } else { return typename Softmax::TensorT{}; } }();
                    auto const p4w_ = [&] { if constexpr (kPreTurn4) { if constexpr (kFwdLazy) { return softmax.template basis_ref<kGroups - 1>(fq8_v[kGroups - 1]); } else { return softmax.basis_last(fq8_v[kGroups - 1]); } } else { return typename Softmax::TensorT{}; } }();
                    if constexpr (UseSchedulerBarrier) { cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, fq8_bar_sync_id); }
                    auto tOrD = make_tOrD();
                    if constexpr (kPreTurn4) {
                        auto B_ = pv_B_slab(cute::Int<0>{}, tOrV(_, _, _, smem_pipe_read_v.index()));
                        fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 0, 2>(tiled_mma_pv, tOrP, B_, tOrD);
                        softmax.rescale_o(tOrD, p4r1_);
                        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/0, 2, 4>(tiled_mma_pv, tOrP, B_, tOrD);
                        softmax.rescale_o(tOrD, p4r2_);
                        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/0, 4, 6>(tiled_mma_pv, tOrP, B_, tOrD);
                        softmax.rescale_o(tOrD, p4r3_);
                        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/0, 6, 8>(tiled_mma_pv, tOrP, B_, tOrD);
                        auto O0_ = pv_O_slab(cute::Int<0>{});
                        softmax.promote_o(O0_, tOrD, p4w_);
                    } else if constexpr (kPreTurn) {
                        auto B_ = pv_B_slab(cute::Int<0>{}, tOrV(_, _, _, smem_pipe_read_v.index()));
                        fq8_gemm_krange</*zero_init=*/true,  /*wg_wait=*/0, 0, 2>(tiled_mma_pv, tOrP, B_, tOrD);
                        softmax.rescale_o(tOrD, pre_r1_);
                        fq8_gemm_krange</*zero_init=*/false, /*wg_wait=*/0, 2, 4>(tiled_mma_pv, tOrP, B_, tOrD);
                        auto O0_ = pv_O_slab(cute::Int<0>{});
                        softmax.promote_o(O0_, tOrD, pre_w_);
                    } else if constexpr (kD256AD) {
                    // D256 ALPHADEF: the previous step's alpha (scores_scale) is applied to tOrO HERE, a quarter slab per
                    // in-flight sub-gemm, before that slab's promote: per element the op sequence (promote_{j-1},
                    // *alpha_j, promote_j) is unchanged, the multiplies just leave the softmax path for the gemm waits.
                    auto vst_ = tOrV(_, _, _, smem_pipe_read_v.index());
                    FQ8_D256_SLAB_AD(cute::Int<0>{}, vst_, false)
                    FQ8_D256_SLAB_AD(cute::Int<1>{}, vst_, true)
                    } else {
                    fq8_pv_tile(tOrV(_, _, _, smem_pipe_read_v.index()), tOrD);
                    warpgroup_wait<0>();
                    // w_3 = v8sc_3 * 2^(ms_3 - m*l2) needs the CONSUMED tile's
                    // ms_[3] AND its running max; max_get_scale_grouped below
                    // destroys both, so every promote of this tile must precede it.
                    if constexpr (!kSplitRebase) { fq8_lazy_rebase(cute::true_type{}); }
                    fq8_promote_last(tOrD);
                    }
                    pipeline_v.consumer_release(smem_pipe_read_v);  // release V
                    // ---- tOrD is dead here; QK reuses its registers ----
                    Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                    consumer_wait(pipeline_k, smem_pipe_read);
                    flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
                    if constexpr (UseSchedulerBarrier) { cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, fq8_bar_arv_id); }
                    fq8_read_sc(smem_pipe_read.index(), n_block);   // after the ring-turn arrive
                    fq8_pre_sc(n_block);   // this tile's k-scales, consumed after the QK retire
                    warpgroup_wait<0>();
                    pipeline_k.consumer_release(smem_pipe_read);  // release K
                    scoremod_premask_fn(tSrS);
                    mask_fn(tSrS, n_block);
                    float fq8_g_[kGroups];
                    if constexpr (kFwdDfold && !Check_inf) { fq8_gsc(n_block, fq8_g_); } else { fq8_descale(tSrS, n_block, cute::bool_constant<Check_inf>{}); }   // ## FQ8
                    if constexpr (kFwdDfold && !Check_inf) { cute::copy(softmax.template max_get_scale_grouped_raw</*Is_first=*/false, Check_inf>(tSrS, fq8_g_), scores_scale); }
                    else { cute::copy(softmax.template max_get_scale_grouped</*Is_first=*/false, Check_inf>(tSrS), scores_scale); }
                    if constexpr (LargeHeadDimV) { store_scales(scores_scale, smem_pipe_read_v.index()); }
                    // Cross-tile rescale: tOrO is in TRUE exp(-m_prev) units
                    // after the promote above; alpha = scores_scale rebases it
                    // onto this tile's running max, as upstream FA3 and
                    // the Triton reference forward do.  It is not a P-hat basis quantity, so the
                    // denominator invariant (row_sum *= scores_scale,
                    // softmax_fq8f.h:195) is untouched.
                    if constexpr (!kFwdLazy && !kD256AD) { softmax.rescale_o(tOrO, scores_scale); }
                    if constexpr (kFwdDfold && !Check_inf) { softmax.template online_softmax_grouped_raw</*Is_first=*/false, Check_inf>(tSrS, fq8_g_); }
                    else { softmax.template online_softmax_grouped</*Is_first=*/false, Check_inf>(tSrS); }
                    if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
                    convert_type_out(make_tensor(tSrS.data(), tOrP.layout()), tOrP);
                    if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
                    if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
                    fq8_load_v(n_block);           // this tile's four v-scales
                    if constexpr (!MmaPV_is_RS) { arrive_on_P_write_barrier(); }
                    fq8_prep();   // for the next step's PV chain
                } else {
                    Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                    if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_k, smem_pipe_read); }
                    warp_scheduler_barrier_sync();
                    flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
                    if constexpr (RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
                    if constexpr(!HasQv) {
                        if (!UseSchedulerBarrier || warp_group_idx == 0) { consumer_wait(pipeline_v, smem_pipe_read_v); }
                    }
                    auto tOrD = make_tOrD();
                    fq8_pv_tile(tOrV(_, _, _, smem_pipe_read_v.index()), tOrD);
                    warp_scheduler_barrier_arrive();
                    warpgroup_wait<1>();
                    pipeline_k.consumer_release(smem_pipe_read);  // release K
                    if constexpr (HasQv) {
                        warpgroup_wait<0>();
                        pipeline_v.consumer_release(smem_pipe_read_v);  // release V
                        consumer_wait(pipeline_v, smem_pipe_read);
                        flash::gemm</*zero_init=*/false, /*wg_wait=*/0>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
                    }
                    scoremod_premask_fn(tSrS);
                    mask_fn(tSrS, n_block);
                    fq8_descale(tSrS, n_block, cute::bool_constant<Check_inf>{});   // ## FQ8
                    warpgroup_wait<0>();
                    fq8_promote_last(tOrD);
                    if constexpr (!HasQv) { pipeline_v.consumer_release(smem_pipe_read_v); }  // release V
                    cute::copy(softmax.template max_get_scale_grouped</*Is_first=*/false, Check_inf>(tSrS), scores_scale);
                    if constexpr (LargeHeadDimV) { store_scales(scores_scale, smem_pipe_read_v.index()); }
                    softmax.rescale_o(tOrO, scores_scale);
                    softmax.template online_softmax_grouped</*Is_first=*/false, Check_inf>(tSrS);
                    if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
                    convert_type_out(make_tensor(tSrS.data(), tOrP.layout()), tOrP);
                    if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
                    if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
                    fq8_load_v(n_block);
                    if constexpr (!MmaPV_is_RS) { arrive_on_P_write_barrier(); }
                }
            };

            if constexpr (Is_causal || Is_local) { // Separate iterations with causal or local masking
                auto mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block); };
                int const n_block_min_causal_local_mask = BlockMN_t::get_n_block_min_causal_local_mask(
                    seqlen_info, m_block, n_block_min, params.window_size_right,
                    params.attention_chunk_divmod, params.qhead_per_khead_divmod);
                #pragma unroll 1
                for (; n_block >= n_block_min_causal_local_mask; --n_block) {
                    fwd_step(n_block, mask_fn, cute::true_type{} /*check_inf*/);
                }
            }

            int const n_block_min_before_local_mask = BlockMN_t::get_n_block_min_before_local_mask(
                seqlen_info, m_block, n_block_min, params.window_size_left,
                params.attention_chunk_divmod, params.qhead_per_khead_divmod);
            auto no_mask_fn = [](auto& tSrS, int n_block) { };
            #pragma unroll 1
            for (; n_block >= n_block_min_before_local_mask; --n_block) {
                fwd_step(n_block, no_mask_fn, cute::false_type{} /*check_inf*/);
            }
            // Separate masking iterations on the left for local attention
            if constexpr (Is_local) {
                auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, false /*Causal_mask*/, Is_local>(tSrS, m_block, n_block); };
                #pragma unroll 1
                for (; n_block >= n_block_min; --n_block) {
                    fwd_step(n_block, local_mask_fn, cute::bool_constant<Is_local>{} /*check_inf*/);
                }
            }
            // Tell producers that smem_q is ready
            cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
            if constexpr (RescaleOBeforeGemm) { softmax.rescale_o(tOrO, scores_scale); }
            if constexpr (!HasQv) { consumer_wait(pipeline_v, smem_pipe_read); }
            // ## V3-TILEPROMOTE: tail PV of the LAST P-hat, same four 1-atom
            // chains into the ZERO-INIT temp with three per-row rho rescales;
            // the final sub-gemm stays in flight through finalize (which
            // touches only row stats, never ms_ or row_max, so w_3 is still
            // valid after it).
            if constexpr (kD256AD) { softmax.rescale_o(tOrO, scores_scale); }   // the last step's deferred alpha
            if constexpr (kSplitRebase) { fq8_lazy_rebase(cute::true_type{}); }
            auto tOrD = make_tOrD();
            fq8_pv_tile(tOrV(_, _, _, smem_pipe_read.index()), tOrD);
            // ## V3-TILEPROMOTE: tOrO is in TRUE exp(-m) units, so finalize is
            // upstream's SCALAR form (final_scale = 1) and scores_scale is just
            // 1/l.  There is no constant 2^8 to unshift, so the LSE it writes is
            // the unmodified natural-log formula in true units, which is the
            // frozen v10 backward's contract.
            cute::copy(softmax.finalize(), scores_scale);
            if constexpr (LargeHeadDimV) {
                cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
                store_scales(scores_scale, smem_pipe_read.index());
                cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
            }
            warpgroup_wait<0>();
            // The last tile's promote: ms_[3] and row_max are final and finalize
            // did not touch them.
            if constexpr (!kSplitRebase) { fq8_lazy_rebase(cute::true_type{}); }
            fq8_promote_last(tOrD);
            pipeline_v.consumer_release(smem_pipe_read);  // release V, otherwise producers will hang
            if constexpr (kFwdLazy) {   // tOrO is in the reference basis: O = O_ref * 2^(mref - m l2) / l
                #pragma unroll
                for (int mi = 0; mi < size(scores_scale); ++mi) {
                    scores_scale(mi) *= exp2f(softmax.mref_(mi) - softmax.template max_l2<true>(mi));
                }
            }
            softmax.rescale_o(tOrO, scores_scale);
            if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
            ++smem_pipe_read;

        } else {  // No intra-WG overlap

            warp_scheduler_barrier_sync();

            auto fwd_step = [&](int const n_block, auto mask_fn, auto is_first_iter_type, auto check_inf_type) {
                static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
                static constexpr bool Check_inf = decltype(check_inf_type)::value;
                auto smem_pipe_read_prev = smem_pipe_read;
                if constexpr (!Is_first_iter) { ++smem_pipe_read; }
                Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                consumer_wait(pipeline_k, smem_pipe_read);
                flash::gemm</*zero_init=*/true, /*wg_wait=*/-1>(tiled_mma_qk, tSrQ, tSrK(_, _, _, smem_pipe_read.index()), tSrS);
                if constexpr (!HasQv) {
                    warp_scheduler_barrier_arrive();
                    warpgroup_wait<0>();
                    pipeline_k.consumer_release(smem_pipe_read);  // release K
                } else {
                    if constexpr (Is_first_iter) {
                        shared_storage.pipelines.barrier_Qv.wait(work_idx % 2);
                    }
                    consumer_wait(pipeline_v, smem_pipe_read);
                    flash::gemm</*zero_init=*/false, /*wg_wait=*/-1>(tiled_mma_qv, tSrQv, tSrV(_, _, _, smem_pipe_read.index()), tSrS);
                    warp_scheduler_barrier_arrive();
                    warpgroup_wait<1>();
                    pipeline_k.consumer_release(smem_pipe_read);  // release K
                    warpgroup_wait<0>();
                }
                scoremod_premask_fn(tSrS);
                mask_fn(tSrS, n_block);
                Tensor scores_scale = softmax.template max_get_scale</*Is_first=*/Is_first_iter, Check_inf>(tSrS);
                if constexpr (LargeHeadDimV && !Is_first_iter) { store_scales(scores_scale, smem_pipe_read_prev.index()); }
                softmax.template online_softmax</*Is_first=*/Is_first_iter, Check_inf>(tSrS);
                if constexpr (Is_FP8 && !V_colmajor) { flash::permute_Cregs_fp8(tSrS); }
                Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(tSrS.layout()));
                Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
                convert_type_out(tOrP_acc, tOrP);
                if constexpr (Is_FP8 && V_colmajor) { flash::permute_Aregs_fp8(tOrP); }
                if constexpr (!MmaPV_is_RS) { write_P_to_smem(tOrP); }
                if constexpr (!Is_first_iter) { softmax.rescale_o(tOrO, scores_scale); }
                if constexpr (!MmaPV_is_RS && !MmaPV_use_RS_WG1) { arrive_on_P_write_barrier(); }
                if constexpr (!HasQv) { consumer_wait(pipeline_v, smem_pipe_read); }
                warp_scheduler_barrier_sync();
                if constexpr (!MmaPV_use_RS_WG1) {
                    flash::gemm</*zero_init=*/Is_first_iter, /*wg_wait=*/-1>(tiled_mma_pv, cute::conditional_return<MmaPV_is_RS>(tOrP, tOsP), tOrV(_, _, _, smem_pipe_read.index()), tOrO);
                } else {
                    TiledMmaPV_RS tiled_mma_pv_rs;
                    flash::gemm</*zero_init=*/Is_first_iter, /*wg_wait=*/-1>(tiled_mma_pv_rs, tOrP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
                }
                if constexpr (!MmaPV_is_RS && MmaPV_use_RS_WG1) { arrive_on_P_write_barrier(); }
                warpgroup_wait<0>();
                pipeline_v.consumer_release(smem_pipe_read);  // release V
            };

            auto first_iter_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block); };
            fwd_step(n_block, first_iter_mask_fn, cute::true_type{} /*is_first_iter*/, cute::true_type{} /*check_inf*/);
            --n_block;
            if constexpr (Is_causal || Is_local) { // Separate iterations with causal or local masking
                auto mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block); };
                int const n_block_min_causal_local_mask = BlockMN_t::get_n_block_min_causal_local_mask(
                    seqlen_info, m_block, n_block_min, params.window_size_right,
                    params.attention_chunk_divmod, params.qhead_per_khead_divmod);
                #pragma unroll 1
                for (; n_block >= n_block_min_causal_local_mask; --n_block) {
                    fwd_step(n_block, mask_fn, cute::false_type{} /*is_first_iter*/, cute::true_type{} /*check_inf*/);
                }
            }
            int const n_block_min_before_local_mask = BlockMN_t::get_n_block_min_before_local_mask(
                seqlen_info, m_block, n_block_min, params.window_size_left,
                params.attention_chunk_divmod, params.qhead_per_khead_divmod);
            auto no_mask_fn = [](auto& tSrS, int n_block) { };
            #pragma unroll 1
            for (; n_block >= n_block_min_before_local_mask; --n_block) {
                fwd_step(n_block, no_mask_fn, cute::false_type{} /*is_first_iter*/, cute::false_type{} /*check_inf*/);
            }
            // Separate masking iterations on the left for local attention
            if constexpr (Is_local) {
                auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, false /*Causal_mask*/, Is_local>(tSrS, m_block, n_block); };
                #pragma unroll 1
                for (; n_block >= n_block_min; --n_block) {
                    fwd_step(n_block, local_mask_fn, cute::false_type{} /*is_first_iter*/, cute::bool_constant<Is_local>{} /*check_inf*/);
                }
            }
            warp_scheduler_barrier_arrive();
            // Tell producers that smem_q is ready
            cutlass::arch::NamedBarrier::arrive(NumMmaThreadsQK + (Use_TMA_Q ? cutlass::NumThreadsPerWarp : NumProducerThreads), static_cast<uint32_t>(FwdNamedBarriers::QueryEmpty) /*id*/);
            float const v_descale = 1.0f;   // ## FQ8: dead path (IntraWGOverlap asserted)
            Tensor scores_scale = softmax.finalize(v_descale);
            if constexpr (LargeHeadDimV) {
                cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
                store_scales(scores_scale, smem_pipe_read.index());
                cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
            }
            softmax.rescale_o(tOrO, scores_scale);
            if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
            ++smem_pipe_read;
        }
        ++work_idx;
        return true;
    }

    template <typename SharedStorage, typename FrgTensorO, typename Softmax>
    CUTLASS_DEVICE bool
    mma_pv(Params const& params,
           MainloopPipelineV pipeline_v,
           PipelineState& smem_pipe_read,
           FrgTensorO& tOrO,
           Softmax& softmax,
           int const thread_idx,
           SeqlenInfo_t const& seqlen_info,
           cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
           SharedStorage& shared_storage
           ) {
        static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");
        // can't use auto [m_block, ...] = block_coord since structured binding cannot be captured in lambda
        int const m_block = get<0>(block_coord);
        int const bidb = get<2>(block_coord);
        int const split_idx = get<3>(block_coord);
        auto [n_block_min, n_block_max] = BlockMN_t::get_n_block_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);
        // It's possible to have n_block_max <= n_block_min. We don't want to load Q or change any barrier
        if constexpr (Is_causal || Is_local || Varlen || Split) {
            if (n_block_max <= n_block_min) { return false; }
        }

        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVtMma{});
        Tensor sP = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_p.data()), SmemLayoutP{});
        Tensor sScale = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_scale.data()), SmemLayoutScale{});
        static constexpr int MmaWarpGroups = size(TiledMmaPV{}) / cutlass::NumThreadsPerWarpGroup;
        Layout warp_group_thread_layout = make_layout(make_shape(Int<MmaWarpGroups>{}),
                                                      make_stride(Int<cutlass::NumThreadsPerWarpGroup>{}));

        int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);
        TiledMmaPV tiled_mma_pv;
        auto wg_mma_pv = tiled_mma_pv.get_slice(warp_group_thread_layout(warp_group_idx));

        // Allocate "fragments/descriptors"
        Tensor tOrV = wg_mma_pv.partition_fragment_B(sV);
        Tensor tOsP = wg_mma_pv.partition_fragment_A(sP);

        // For load scales to smem, pretend thread_idx is thread_idx % 128
        auto thread_mma_pv = tiled_mma_pv.get_thread_slice(thread_idx % cutlass::NumThreadsPerWarpGroup);
        Tensor taccOcO = thread_mma_pv.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        auto load_scales = [&](auto& scales, int stage) {
            static_assert(CUTE_STATIC_V(size(scales)) == CUTE_STATIC_V(size(taccOcO_row)));
            #pragma unroll
            for (int mi = 0; mi < size(taccOcO_row); ++mi) {
                scales(mi) = sScale(get<0>(taccOcO_row(mi)), stage);
            }
        };

        // clear(tOrO);
        // tiled_mma_pv.accumulate_ = GMMA::ScaleOut::Zero;

        typename Softmax::TensorT scores_scale;

        int n_block = n_block_max - 1;
        // If HasQv, then by the time P is ready, V must have been ready as well
        if constexpr (!HasQv) { pipeline_v.consumer_wait(smem_pipe_read); }
        cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
        flash::gemm</*zero_init=*/true, /*wg_wait=*/0>(tiled_mma_pv, tOsP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
        cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
        pipeline_v.consumer_release(smem_pipe_read);  // release V
        --n_block;

        #pragma unroll 1
        for (; n_block >= n_block_min; --n_block) {
            cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
            load_scales(scores_scale, smem_pipe_read.index());
            softmax.rescale_o(tOrO, scores_scale);
            ++smem_pipe_read;
            if constexpr (!HasQv) {
                auto barrier_token = pipeline_v.consumer_try_wait(smem_pipe_read);
                pipeline_v.consumer_wait(smem_pipe_read, barrier_token);
            }
            flash::gemm</*zero_init=*/false, /*wg_wait=*/0>(tiled_mma_pv, tOsP, tOrV(_, _, _, smem_pipe_read.index()), tOrO);
            cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
            pipeline_v.consumer_release(smem_pipe_read);  // release V
        };
        cutlass::arch::NamedBarrier::sync(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PFull) /*id*/);
        load_scales(scores_scale, smem_pipe_read.index());
        cutlass::arch::NamedBarrier::arrive(NumMmaThreads, static_cast<uint32_t>(FwdNamedBarriers::PEmpty) /*id*/);
        softmax.rescale_o(tOrO, scores_scale);
        if constexpr (Is_FP8 && !V_colmajor) { flash::permute_output_fp8(tOrO); }
        ++smem_pipe_read;
        return true;
    }

    template <typename SharedStorage>
    CUTLASS_DEVICE bool
    load_kv_new(Params const& params,
         MainloopPipelineKVNew pipeline_k_new,
         MainloopPipelineKVNew pipeline_v_new,
         PipelineState& smem_pipe_write,
         SharedStorage &shared_storage,
         SeqlenInfo_t const& seqlen_info,
         cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
         int const work_idx
         ) {

        auto [m_block, bidh, bidb, split_idx] = block_coord;
        auto [n_block_new_min, n_block_new_max] = BlockMN_t::get_n_block_k_new_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);

        if (n_block_new_max <= n_block_new_min) { return false; }

        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sVt = [&] {
            if constexpr (!Transpose_V) {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
            } else {
                return make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVt{});
            }
        }();

        // int const thread_idx = threadIdx.x % NumProducerThreads;
        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;

        // Prepare the TMA loads
        uint32_t block_rank_in_cluster = cute::block_rank_in_cluster();
        constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
        uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x, block_rank_in_cluster / cluster_shape_x};

        bool const is_varlen_k_new = Varlen && params.cu_seqlens_k_new;
        Tensor mKnew_TMA = params.tma_load_K_new.get_tma_tensor(params.shape_K_new)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);
        auto shape_Vnew = make_shape(params.headdim_v, get<0>(params.shape_K_new), get<2>(params.shape_K_new), get<3>(params.shape_K_new));
        Tensor mVnewt_TMA = params.tma_load_V_new.get_tma_tensor(shape_Vnew)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);

        Tensor gKnew_TMA = local_tile(domain_offset(make_coord(seqlen_info.offset_k_new, _0{}), mKnew_TMA), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (N, K, _)
        Tensor gVnewt_TMA = local_tile(domain_offset(make_coord(_0{}, seqlen_info.offset_k_new), mVnewt_TMA), select<1, 2>(TileShape_MNK_PV{}), make_coord(_0{}, _));  // (K, N, _)

        auto block_tma_K_new = params.tma_load_K_new.get_slice(cluster_local_block_id.x);
        Tensor tKgKnew_TMA = group_modes<0, 3>(block_tma_K_new.partition_S(gKnew_TMA));  // (TMA, k)
        Tensor tKsK_TMA = group_modes<0, 3>(block_tma_K_new.partition_D(sK));  // (TMA, PIPE)
        auto block_tma_V_new = params.tma_load_V_new.get_slice(cluster_local_block_id.x);
        Tensor tVgVnewt_TMA = group_modes<0, 3>(block_tma_V_new.partition_S(gVnewt_TMA));  // (TMA, k)
        Tensor tVsVt_TMA = group_modes<0, 3>(block_tma_V_new.partition_D(sVt));  // (TMA, PIPE)

        uint16_t mcast_mask_kv = 0;
        if constexpr (cute::is_same_v<GmemTiledCopyKV, SM90_TMA_LOAD_MULTICAST>) {
            auto block_layout = Layout<ClusterShape>{}; // (m,n) -> block_id
            for (int m = 0; m < size<0>(block_layout); ++m) {
                mcast_mask_kv |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, _0{}));
            }
        }

        auto load_K_new = [&] (int const n_block, auto const& smem_pipe_write) {
            pipeline_k_new.producer_acquire(smem_pipe_write);
            copy(params.tma_load_K_new.with(*pipeline_k_new.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_FIRST),
                tKgKnew_TMA(_, n_block), tKsK_TMA(_, smem_pipe_write.index()));
        };

        auto load_V_new = [&] (int const n_block, auto const& smem_pipe_write) {
            pipeline_v_new.producer_acquire(smem_pipe_write);
            copy(params.tma_load_V_new.with(*pipeline_v_new.producer_get_barrier(smem_pipe_write), mcast_mask_kv, TMA::CacheHintSm90::EVICT_FIRST),
                tVgVnewt_TMA(_, n_block), tVsVt_TMA(_, smem_pipe_write.index()));
        };

        int warp_idx_in_warpgroup = __shfl_sync(0xffffffff, (threadIdx.x / 32) % 4, 0);
        // If this is true, we're guaranteed that only the first warp will execute this function
        static constexpr bool SingleProducerWarp = NumProducerThreads == cutlass::NumThreadsPerWarp;
        bool should_load_KV = (SingleProducerWarp || warp_idx_in_warpgroup == 0) && cute::elect_one_sync();

        int n_block = n_block_new_max - 1;
        // Need to wait for barrier_O even before load_K_new since the pipelines for AppendKV
        // and the main attention are not the same. We want to make sure the consumers
        // have finished reading all smem_k and smem_v for the previous iteration.
        shared_storage.pipelines.barrier_O.wait((work_idx + 1) % 2);
        if (should_load_KV) { load_K_new(n_block, smem_pipe_write); }
        // if (thread_idx == 0) { printf("Producer: Done loading K, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
        if (should_load_KV) { load_V_new(n_block, smem_pipe_write); }
        // if (thread_idx == 0) { printf("Producer: Done loading V, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
        ++smem_pipe_write;
        --n_block;
        // if (thread_idx == 0) { printf("Producer: before for loop\n"); }
        #pragma unroll 1
        for (; n_block >= n_block_new_min; --n_block) {
            if (should_load_KV) {
                load_K_new(n_block, smem_pipe_write);
                // if (thread_idx == 0) { printf("Producer: Done loading K, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
                load_V_new(n_block, smem_pipe_write);
                // if (thread_idx == 0) { printf("Producer: Done loading V, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
            }
            ++smem_pipe_write;
        }
        // if (thread_idx == 0) { printf("Producer: after for loop\n"); }
        // At the end, all threads have the correct smem_pipe_write.
        return true;
    }

    template <typename SharedStorage>
    CUTLASS_DEVICE bool
    store_kv_new(Params const& params,
                 MainloopPipelineKVNew pipeline_k_new,
                 MainloopPipelineKVNew pipeline_v_new,
                 PipelineState& smem_pipe_read,
                 int const thread_idx,
                 SharedStorage &shared_storage,
                 SeqlenInfo_t const& seqlen_info,
                 cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord
    ) {
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        auto [n_block_new_min, n_block_new_max] = BlockMN_t::get_n_block_k_new_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);
        if (n_block_new_max <= n_block_new_min) { return false; }

        // as_position_independent_swizzle_tensor makes address calculation easier
        Tensor sK = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{}));
        // We want to use SmemLayoutVCpAsync to have shape (kBlockN, kHeadDim) instead of (kHeadDim, kBlockN)
        Tensor sV = [&] {
            if constexpr (!Transpose_V) {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVCpAsync{}));
            } else {
                return cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_vt.data()), SmemLayoutVCpAsync{}));
            }
        }();

        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
        int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];

        bool const is_varlen_k = Varlen && params.cu_seqlens_k;
        Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
        auto shape_V = make_shape(params.headdim_v, get<0>(params.shape_K), get<2>(params.shape_K), get<3>(params.shape_K));
        Tensor mV = make_tensor(make_gmem_ptr(params.ptr_V), shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);

        int const offset_k = seqlen_info.offset_k + seqlen_info.seqlen_k_og;
        Tensor gK = local_tile(domain_offset(make_coord(offset_k, _0{}), mK), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (N, K, _)
        Tensor gV = local_tile(domain_offset(make_coord(offset_k, _0{}), mV), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));  // (N, K_v, _)

        static constexpr int kBlockN = get<1>(TileShape_MNK{});
        static constexpr int kHeadDim = get<2>(TileShape_MNK{});
        int const seqlen_k_new = seqlen_info.seqlen_k_new;
        using Rotary_t = Rotary<kBlockN, kHeadDim, NumMmaThreads, Element>;
        Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
                        params.ptr_rotary_sin, params.stride_rotary_sin,
                        params.is_rotary_interleaved, thread_idx, seqlen_k_new,
                        seqlen_info.seqlen_rotary);

        // This is used to index into the batch dimension of mK and mV
        int const bidb_kv_idx = !is_varlen_k && !params.ptr_pagetable ? bidb_kv : 0;

        using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumMmaThreads, Element, true /*KV_Same_Iter*/, 2 /*LoadsPerRow_LB*/>;
        PagedKVManager_t paged_kv_manager(
            params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
            params.ptr_K, params.shape_K, params.stride_K,
            params.ptr_V, params.headdim_v, params.stride_V,
            params.page_size_divmod, params.blockN_per_page_size_divmod,
            bidb_kv, bidh_kv, thread_idx, seqlen_k_new, offset_k, bidb_kv_idx
            // passing offset_k instead of leftpad_k will move the PageTable pointer to the right position
        );

        if constexpr (UseSchedulerBarrier) {
            // WG1 already got the very first signal from mma_init(), but we'll be using the same NamedBarrier.
            // So we'll need to "cancel it out" here and then re-signal it at the end.
            if (flash::canonical_warp_group_idx_nosync() == 1) {
                cutlass::arch::NamedBarrier::sync(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) /*id*/);
            }
        }

        static_assert(std::is_same_v<GmemLayoutAtom, typename Rotary_t::LayoutAtom>);
        static_assert(!PagedKVNonTMA || std::is_same_v<GmemLayoutAtom, typename PagedKVManager_t::GmemLayoutAtomKVCpAsync>);
        GmemTiledCopyAppendKV gmem_tiled_copy_kv;
        auto gmem_thr_copy_kv = gmem_tiled_copy_kv.get_thread_slice(thread_idx);
        Tensor tKsK = gmem_thr_copy_kv.partition_S(sK);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tKgK = gmem_thr_copy_kv.partition_D(gK);
        Tensor tVsV = gmem_thr_copy_kv.partition_S(sV);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tVgV = gmem_thr_copy_kv.partition_D(gV);
        Tensor cK = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tKcK = gmem_thr_copy_kv.partition_D(cK);
        Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));
        #pragma unroll
        for (int k = 0; k < size(tKpK); ++k) { tKpK(k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(params.shape_K); }
        Tensor cV = cute::make_identity_tensor(select<2, 1>(TileShape_MNK_PV{}));  // (BLK_N,BLK_K_V) -> (blk_n,blk_k_v)
        Tensor tVcV = cute::conditional_return<SameHeadDim>(tKcK, gmem_thr_copy_kv.partition_D(cV));
        Tensor tVpV_ = make_tensor<bool>(make_shape(size<2>(tVsV)));
        #pragma unroll
        for (int k = 0; k < size(tVpV_); ++k) { tVpV_(k) = get<1>(tVcV(_0{}, _0{}, k)) < params.headdim_v; }
        Tensor tVpV = cute::conditional_return<SameHeadDim>(tKpK, tVpV_);

        auto store_K = [&] (int const n_block, auto const& smem_pipe_read) {
            int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
            if (get<1>(params.shape_rotary) <= 0) {
                pipeline_k_new.consumer_wait(smem_pipe_read);
                Tensor tKsK_cur = tKsK(_, _, _, smem_pipe_read.index());
                if constexpr (!PagedKVNonTMA) {
                    Tensor tKgK_cur = tKgK(_, _, _, n_block);
                    // Clear_OOB_K must be false since we don't want to write zeros to gmem
                    flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                        gmem_tiled_copy_kv, tKsK_cur, tKgK_cur, tKcK, tKpK, std::min(seqlen_k_new - n_block * kBlockN, kBlockN)
                    );
                } else {
                    paged_kv_manager.store_K(n_block, tKsK_cur);
                }
            } else {
                Tensor gK_cur = gK(_, _, n_block);
                auto tPrKPtr = cute::conditional_return<PagedKVNonTMA>(paged_kv_manager.compute_K_ptr(), nullptr);
                if (params.is_rotary_interleaved) {
                    auto [tRrCos, tRrSin] = rotary.template load_cos_sin<true /*kInterleaved*/>(n_block);
                    pipeline_k_new.consumer_wait(smem_pipe_read);
                    rotary.template apply_K_interleaved<PagedKVNonTMA>(sK(_, _, smem_pipe_read.index()), gK_cur, tKpK, tRrCos, tRrSin, tPrKPtr, n_block);
                } else {
                    auto [tRrCosCont, tRrSinCont] = rotary.template load_cos_sin<false /*kInterleaved*/>(n_block);
                    pipeline_k_new.consumer_wait(smem_pipe_read);
                    rotary.template apply_K_contiguous<PagedKVNonTMA>(sK(_, _, smem_pipe_read.index()), gK_cur, tKpK, tRrCosCont, tRrSinCont, tPrKPtr, n_block, get<1>(params.shape_K));
                }
            }
            // Without this fence I'm getting race condition when seqlen_k is large
            cutlass::arch::fence_view_async_shared();
            // Very important: PipelineTmaAsync::consumer_release assumes that the warpgroup is synchronized
            // before calling.
            cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync() /*id*/);
            pipeline_k_new.consumer_release(smem_pipe_read);
            // if (thread_idx == 0) { print_tensor(tKpK); printf("\n"); printf("seqlen_limit = %d\n", seqlen_k_new - n_block * kBlockN);}
        };

        auto store_V = [&] (int const n_block, auto const& smem_pipe_read) {
            pipeline_v_new.consumer_wait(smem_pipe_read);
            int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
            Tensor tVsV_cur = tVsV(_, _, _, smem_pipe_read.index());
            if constexpr (!PagedKVNonTMA) {
                Tensor tVgV_cur = tVgV(_, _, _, n_block);
                // Clear_OOB_K must be false since we don't want to write zeros to gmem
                flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                    gmem_tiled_copy_kv, tVsV_cur, tVgV_cur, tVcV, tVpV, n_limit);
            } else {
                paged_kv_manager.store_V(n_block, tVsV_cur);
            }
            cutlass::arch::fence_view_async_shared();
            cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) - 1 + flash::canonical_warp_group_idx_nosync() /*id*/);
            pipeline_v_new.consumer_release(smem_pipe_read);
        };

        #pragma unroll 1
        for (int n_block = n_block_new_max - 1; n_block >= n_block_new_min; --n_block) {
            if constexpr (PagedKVNonTMA) { paged_kv_manager.template load_page_table<true /*Seqlenk_mask*/>(n_block); }
            store_K(n_block, smem_pipe_read);
            // if (thread_idx == 0) { printf("Done storing K, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
            store_V(n_block, smem_pipe_read);
            // if (thread_idx == 0) { printf("Done storing V, n_block = %d, n_block_new_min = %d\n", n_block, n_block_new_min); }
            ++smem_pipe_read;
        }
        // if (thread_idx == 0) { printf("After for loop\n"); }

        // Re-signaling the NamedBarrier that we "canceled out"
        if constexpr (UseSchedulerBarrier) {
            if (flash::canonical_warp_group_idx_nosync() == 1) {
                cutlass::arch::NamedBarrier::arrive(2 * cutlass::NumThreadsPerWarpGroup, static_cast<uint32_t>(FwdNamedBarriers::WarpSchedulerWG1) /*id*/);
            }
        }

        return true;

    }

};

} // namespace flash
