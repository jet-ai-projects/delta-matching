// Instantiation TU of the head_dim-128 matched-delta pass 0 (the row-CTA prepass of fp11_delta_v6.h). Its own TU on
// purpose: no fp11_delta.h here (the pass-0.5 reduce kernel is a non-template __global__ with one definition per
// library, and the head_dim-128 pass 0 needs no reduce).
#include "dm_flagset.h"   // stops a build outside the release flag set
#include "fp11_delta_v6.h"
#if !defined(FA3FP11_DBG) && !FA3FP11_P1R_SAGEDP
#include "fp11_delta_v6_paired_scale_leaf.h"
#include "fp11_delta_v6_paired_causal.h"
#endif

template <bool Is_causal>
void run_flash_delta_fp11_d128(Flash_bwd_fp8_params &params, cudaStream_t stream) {
#if !defined(FA3FP11_DBG) && !FA3FP11_P1R_SAGEDP
    if (params.dlt_mass_ptr != nullptr && params.b == 1) {
        int const queries = params.seqlen_q;
        int const keys = params.seqlen_k;
        if constexpr (Is_causal) {
            if (params.h == 24 && params.h_k == 4 && queries == 524288 && keys == 524288) {
                run_flash_delta_v6_fp11_hd128_w<true, 4, true, flash::DeltaV6PairedCausalScaleLeaf>(params, stream);
                return;
            }
        } else {
            bool const head_group = (params.h == 24 && params.h_k == 4) ||
                                    (params.h == 12 && params.h_k == 2);
            bool const rectangle = (queries == 262144 && keys == 524288) ||
                                   (queries == 524288 && keys == 262144);
            bool const smaller = params.h == 24 && params.h_k == 4 &&
                ((queries == 131072 && keys == 262144) || (queries == 262144 && keys == 131072));
            if ((head_group && rectangle) || smaller) {
                run_flash_delta_v6_fp11_hd128_w<false, 4, true, flash::DeltaV6PairedScaleLeafNormal>(params, stream);
                return;
            }
        }
    }
#endif
    run_flash_delta_v6_fp11_hd128<Is_causal>(params, stream);
}
template void run_flash_delta_fp11_d128<true>(Flash_bwd_fp8_params &params, cudaStream_t stream);
template void run_flash_delta_fp11_d128<false>(Flash_bwd_fp8_params &params, cudaStream_t stream);
