// ## FQ8 (fa3fp8): params extension shared between the host api and the CUDA TU.
#pragma once
#include "flash.h"

struct Fp8BwdTwoAxis {
    int query_begin;
    int query_count;
    float* dk;
    float* dv;
    float* bases;
    void const* panel_kt;
};

struct Fp8BwdQueryBand {
    int begin;
    int count;
    int key_tiles;
    float* dk;
    float* dv;
    float* dk_max;
    int key_begin;
    float* dq_unscaled;
    float* dq_psi_max;
};

struct Flash_bwd_fp8_params : public Flash_bwd_params {
    void const* qt_ptr;
    void const* kt_ptr;
    void const* dot_ptr;
    float const* q8s_ptr;
    float const* k8s_ptr;
    float const* v8s_ptr;
    float const* do8s_ptr;
    int nblk_q;
    int nblk_k;
    // ## V10 (split bwd): pass-1 outputs for the pass-2 dQ GEMM.  dS' e4m3
    // codes, tile-contiguous [BH, nbm, nbn, 64, 64], plus the per-tile psi
    // scale [BH, nbm, nbn].  nullptr for every other op (zero-init struct).
    void* ds8_ptr;
    float* psi_ptr;
    // ## FP11-M5 (in-kernel matched delta): pass-0 partial workspace
    // [BH, nbn, 2, N] fp32 (per warpgroup column half) and the reduced
    // delta [B, H, N] fp32 (delta_fp8 op
    // only; nullptr in bwd_fp8).  The dbg_* trio is set only by the
    // FA3FP11_DBG build's *_dbg ops (rows/rowsabs: [BH, nbn, 2, N] fp32
    // per-(tile, warpgroup) dS row-sum partials; cks: [2, BH, nbm, nbn] u32
    // XOR checksums of the P~ / dP~ fragment bits).  The shipped build
    // carries the fields but compiles no code that reads them.
    float* dlt_part_ptr;
    float* dlt_ptr;
    // Only the CP pass-0 parts op supplies these. The old delta output is unchanged.
    float* dlt_mass_part_ptr;
    float* dlt_mass_ptr;
    int dlt_query_begin;   // Start row of the D256 reduction slab, in the full Q sequence.
    int dlt_query_rows;    // Scratch row extent, shared by the numerator and mass.
    float* dbg_rows_ptr;
    float* dbg_rowsabs_ptr;
    unsigned int* dbg_cks_ptr;
    // ## bf16-dP: the RAW (pre-quantization) bf16 V and dO that SageBwd's exempt matmul
    // dP = dO V^T reads instead of the e4m3 codes.  Same logical layouts as v_ptr / do_ptr
    // ((b, s_k, h_k, d) and (b, s_q, h, d), last dim contiguous), so only the row/head/batch strides
    // differ by element size.  nullptr in every non-SAGE op; read only by the P1-R hd128 pass 1
    // compiled with FA3FP11_P1R_SAGEDP=1.
    void const* vraw_ptr;
    void const* doraw_ptr;
    int64_t vraw_row_stride, vraw_head_stride, vraw_batch_stride;
    int64_t doraw_row_stride, doraw_head_stride, doraw_batch_stride;
    // ## CP ring (dm_cp): explicit twin strides (d-row, head, batch; s is unit-stride) so that a batch of ring blocks can
    // share one Q / dO (batch stride 0) and read K^T straight from the gathered buffers.  Zero-init = the contiguous
    // defaults (bwd_fp8_core fills them).  dq_acc_ptr != nullptr: pass 2 loops over the batch inside each CTA and
    // accumulates (dq_acc_mode 1) or stores (2) fp32 dQ into one (s_q, h, d) tensor (no bf16 dq is written).
    int64_t qt_d_stride, qt_head_stride, qt_batch_stride;
    int64_t kt_d_stride, kt_head_stride, kt_batch_stride;
    int64_t dot_d_stride, dot_head_stride, dot_batch_stride;
    float* dq_acc_ptr;
    int64_t dqa_row_stride, dqa_head_stride;
    int dq_acc_mode;
    bool kv_psi_only;  // Keep the realized tile scales, skip dS stores and pass 2.
    // D256 key-band workspace. Zero tile count selects the existing unbanded path.
    int ds_key_tile_begin;
    int ds_key_tile_count;
    float* dq_band_carry;
    float* dq_band_psi_max;
    Fp8BwdTwoAxis panel;
    Fp8BwdQueryBand query_band;
};

// ## FQ8: fwd params extension (per-block scales).
struct Flash_fwd_fp8_params : public Flash_fwd_params {
    float const* q8s_ptr;
    float const* k8s_ptr;
    float const* v8s_ptr;
    int nblk_q;
    int nblk_k;
};
