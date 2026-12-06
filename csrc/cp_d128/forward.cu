#include "dm_flagset.h"
#include "flash_fwd_fp8f_launch.h"

void run_flash_fwd_fp8f_d128_cp_vt(Flash_fwd_fp8_params& params, cudaStream_t stream) {
    if (params.is_causal) {
        run_flash_fwd_fp8f_impl<true, 128, true>(params, stream);
    } else if (params.seqlen_q == 524288 || params.seqlen_k == 524288) {
        run_flash_fwd_fp8f_impl<false, 128, true, true>(params, stream);
    } else {
        run_flash_fwd_fp8f_impl<false, 128, true>(params, stream);
    }
}
