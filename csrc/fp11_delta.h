/******************************************************************************
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/
// ## FP11-M5 (in-kernel matched delta, the design notes): PASS 0 launch + the
// PASS 0.5 fixed-order reduce.
//
// PASS 0 = the pass-1 collective (mainloop_bwd_sm90_fp8v10.hpp) instantiated
// with DeltaPass0=true: the SAME grid (SingleTileBwdLPTScheduler over
// nbn*H*B for causal), the same 384-thread CTA with the same 40/232 register
// split, the same producer warp issuing the same TMA copies (Q, dO, K, V,
// the Kt twin, LSE, dPsum) with unchanged transaction-byte counts, and the
// same S-then-dP zero-init wgmma chains per tile: the realized fp32 P~ and
// raw dP~ fragments are bit-identical to pass 1's (checksum-verified in the
// FA3FP11_DBG build).  The consumer (mma_pass0) reduces the tile into the
// per-CTA per-row per-warpgroup-half partial delta workspace
// [BH, nbn, 2, N] fp32:
//
//   partial[bh][nb][wg][i] = 2^-8 * sum_{ni in wg's 32-key half of nb}
//                     P~(i,ni) * (dP~(i,ni) * do8sc(i-block)*v8s(ni-half))
//
// (the 2 warpgroup column halves are NOT combined in-CTA: the combine would
// need one 256-thread named barrier per tile, measured as a material part
// of the pass-0 tail; the fixed-order reduce below folds the halves
// instead -- a flagged deviation from D3's [BH, nbn, N] workspace shape,
// ~128 MB instead of ~64 MB at B2H8 N8192, still transient).
//
// The transpose warps idle and the epilogue is compiled out
// (DeltaNoEpilogue); occupancy stays register-bound at 1 CTA/SM (the 40/232
// setmaxnreg split fills the register file), so pass-0 speed comes from the
// consumer loop shape, not occupancy (iteration record in the mma_pass0
// loop comment).
//
// Dead-slot conventions the caller must honor (documented, load() runs its
// pass-1 instruction stream UNCHANGED): kt_ptr must be a real [BH, D, N]
// twin (its 16-KB one-shot load lands in smem_kt and is never consumed);
// dsoftmax_sum must be any valid (b, h, s) fp32 tensor (its 256-B bulk copy
// per tile keeps the dO pipeline transaction bytes identical; pass 0 never
// reads the values -- it is COMPUTING delta); ds8_ptr/psi_ptr need valid
// device pointers only for host-side TMA-descriptor construction and
// prefetch (never dereferenced: pass 0 issues no dS8 store and no psi
// publish).
//
// PASS 0.5 = fp11_delta_reduce_kernel: delta_i = sum over (n-tile j,
// warpgroup half w) of partial_i^(j,w), THE documented fixed order: one
// thread per row, j ascending with w = 0 then 1 inside each j (j < mb+1
// for causal, exactly the tile set pass 0 wrote; all nbn otherwise), fp64
// accumulator (summation ORDER and precision of delta are free by the derivation notes
// A.2 item 1 -- reassociation moves delta by round-off class only; fp64
// makes the cross-tile stage's own noise negligible against the fp32
// in-tile realization), rounded once to fp32 at the store.  Deterministic:
// one writer per row, one fixed order.
#pragma once

#include <cstdio>
#include <cstdlib>

#include "cuda_check.h"
#include "cute/tensor.hpp"
#include "cutlass/cluster_launch.hpp"
#include "cutlass/device_kernel.h"
#include "cutlass/kernel_launch.h"
#include "static_switch.h"
#include "flash.h"
#include "tile_scheduler.hpp"
#include "mainloop_bwd_sm90_fp8v10.hpp"
#include "flash_bwd_kernel_sm90_fp8v10.h"

#include "flash_bwd_fp8_params.h"

using namespace cute;

namespace flash {

// ## FP11-M5: the no-op epilogue for pass 0 (no dK/dV outputs).  Provides
// exactly the pieces FlashAttnBwdSm90Fp8V10 references unconditionally
// (Varlen, Arguments/Params, to_underlying_arguments, prefetch, default
// construction); store/store_zero/store_tail are only named in the
// constexpr-discarded pass-1 branch.
struct DeltaNoEpilogue {
    static constexpr bool Varlen = false;
    struct TensorStorage {};
    struct Arguments {};
    struct Params {};
    static Params to_underlying_arguments(Arguments const&) { return {}; }
    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const&) {}
};

}  // namespace flash

namespace fp11d {

// One thread per dQ row; ascending-(j, w) fp64 chain (header comment).
__global__ void __launch_bounds__(64, 1)
fp11_delta_reduce_kernel(float const* __restrict__ part, float* __restrict__ dlt,
                         int nbn, int seqlen_q, bool is_causal, int row_start = 0, int part_rows = 0) {
    int const mb = blockIdx.x + row_start / 64;
    int const bh = blockIdx.y;
    int const i = mb * 64 + threadIdx.x;
    if (i >= seqlen_q) { return; }
    int const jn = is_causal ? (mb + 1 < nbn ? mb + 1 : nbn) : nbn;
    int const stride = part_rows != 0 ? part_rows : seqlen_q;
    float const* col = part + int64_t(bh) * nbn * 2 * stride + (i - row_start);
    double acc = 0.0;
    // Unrolled for load-issue ILP only: the fp64 accumulation ORDER is the
    // documented (j ascending, half 0 then 1) chain, unchanged.
    #pragma unroll 4
    for (int j = 0; j < jn; ++j) {
        acc += double(col[int64_t(2 * j) * stride]);        // warpgroup half 0
        acc += double(col[int64_t(2 * j + 1) * stride]);    // warpgroup half 1
    }
    dlt[int64_t(bh) * seqlen_q + i] = float(acc);
}

}  // namespace fp11d

#include "fp11_delta_v4.h"   // ## FP11-M17 T2a: v3 with the wgmma issue software-pipelined across stages (precedence over P0V3)

// ## FP11-M5: v11-specific symbol (same no-weak-overlap rationale as
// run_flash_bwd_fp11_d256).  Launches pass 0 then the reduce, stream-ordered.
template <bool Is_causal>
void run_flash_delta_fp11_d256(Flash_bwd_fp8_params &params, cudaStream_t stream) {
    run_flash_delta_v4_fp11_d256<Is_causal>(params, stream);
}
