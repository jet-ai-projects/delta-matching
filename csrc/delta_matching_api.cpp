// delta_matching host API: the torch.library ops of the fp8 attention kernels (library `delta_matching`).
//   fwd_fp8          forward on e4m3 codes with per-block fp32 scales -> O (b, s, h, d) bf16, natural-log LSE (b, h, s) fp32
//   bwd_fp8_t        split backward on caller-made transposed twins (Q^T, dO^T): pass 1 = dK / dV and the dS' code tiles,
//                    pass 2 = dQ as a block-scaled e4m3 GEMM; the route the Python API uses
//   bwd_fp8          the same backward with the twins built here (twin_pi)
//   delta_fp8        the in-kernel matched delta: pass 0 on the backward's own fp8 P / dP, then a fixed-order fp64 reduce
//   bwd_fp8_bf16dp   (DM_BF16_DP=1 builds only) the backward with the dP = dO V^T matmul on the raw bf16 operands
//   twin_pi, build_gt, build_hd128, build_bf16dp: helpers and build flags; the *_dbg ops exist in DM_DBG=1 builds.
// Every op checks its inputs, runs on the inputs' device and that device's current stream, and is deterministic.
// Self-attention only (seqlen_q == seqlen_k when causal); head_dim 256, or 128 in a build with the head_dim-128 kernels.
// The module init and the parameter plumbing follow FlashAttention-3 (hopper/flash_api.cpp), Copyright (c) 2024,
// Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao; BSD 3-Clause (THIRD_PARTY_NOTICES.md).

#include "dm_flagset.h"   // stops a build outside the release flag set
#include <Python.h>
#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>

#include "flash_bwd_fp8_params.h"   // Flash_fwd_fp8_params / Flash_bwd_fp8_params (pulls flash.h)
#include "d256_panel_schedule.h"
// ## bf16-dP: the build (_buildcfg.py) passes -DFA3FP11_P1R_SAGEDP to every TU; this keeps the host TU compilable alone.
#ifndef FA3FP11_P1R_SAGEDP
#define FA3FP11_P1R_SAGEDP 0
#endif


extern "C" {
/* Dummy empty _C module so the .so is also importable as a Python module.
   torch.ops.load_library() only needs the TORCH_LIBRARY static initializers. */
PyObject* PyInit__C(void)
{
    static struct PyModuleDef module_def = {
        PyModuleDef_HEAD_INIT,
        "delta_matching._C",
        NULL,
        -1,
        NULL,
    };
    return PyModule_Create(&module_def);
}
}

template <bool Is_causal>
void run_flash_fwd_fp8f_d256(Flash_fwd_fp8_params &params, cudaStream_t stream);
template <bool Is_causal>
void run_flash_fwd_fp8f_d256_vt(Flash_fwd_fp8_params &params, cudaStream_t stream);   // ## VT
template <bool Is_causal>
void run_flash_bwd_fp11_d256(Flash_bwd_fp8_params &params, cudaStream_t stream);
template <bool Is_causal>
void run_flash_bwd_fp11_d256_panel(Flash_bwd_fp8_params &params, cudaStream_t stream, bool packed);
template <bool Is_causal>
void run_flash_delta_fp11_d256(Flash_bwd_fp8_params &params, cudaStream_t stream);
template <bool IsCausal>
void run_flash_delta_d256_row(Flash_bwd_fp8_params& params, cudaStream_t stream);
// ## Delta-Matching-128 (M19): the head_dim 128 instantiations (compiled when FA3FP11_HD128=1;
// the same ops dispatch on head_size, the block-scale contract is [128, 64] = the Triton reference's).
template <bool Is_causal>
void run_flash_fwd_fp8f_d128(Flash_fwd_fp8_params &params, cudaStream_t stream);

#if !defined(FA3FP11_DBG) && !FA3FP11_P1R_SAGEDP
void run_flash_fwd_fp8f_d128_cp_vt(Flash_fwd_fp8_params& params, cudaStream_t stream);
#endif
template <bool Is_causal>
void run_flash_bwd_fp11_d128(Flash_bwd_fp8_params &params, cudaStream_t stream);
template <bool Is_causal>
void run_flash_delta_fp11_d128(Flash_bwd_fp8_params &params, cudaStream_t stream);
// The block-scale contract per head dim (blocks()): Q/dO rows per scale, K/V keys per scale, pass-1 kBlockN.
inline int fp11_quant_rows_q(int d) { return d >= 256 ? 64 : 128; }
inline int fp11_quant_keys(int d) { return d >= 256 ? 32 : 64; }
inline int fp11_bwd_block_n(int d) { return d >= 256 ? 64 : 128; }
inline bool fp11_hd_supported(int d) { return d == 256 || (FA3FP11_HD128 && d == 128); }
// ## FP11-M17 GT: in-.so twin maker (fp11_twin_kernel.cu): x8 (b, s, h, d) e4m3 with strides
// -> xt8 (b, h, d, s) contiguous e4m3 with the s positions in the pass-1 transposer's pi order.
void fp11_make_twin_pi(void const* x8, void* xt8, int b, int s, int h, int d,
                       int64_t sb, int64_t ss, int64_t sh, cudaStream_t stream);
// ## VT: the forward's V twin (fp11_twin_kernel.cu): x8 (b, s, h, d) -> (b, h, d, s), sigma keys / tau head dims.
void fp11_make_twin_vt(void const* x8, void* xt8, int b, int s, int h, int d,
                       int64_t sb, int64_t ss, int64_t sh, cudaStream_t stream);

namespace {

// ---- input checks shared by the ops (host side only; the kernels are unchanged) ----
void dm_check_inputs(char const* op, at::Tensor const& ref, std::initializer_list<at::Tensor> ts) {
    TORCH_CHECK(ref.is_cuda(), "delta_matching ", op, ": inputs must be CUDA tensors");
    for (auto const& t : ts) {
        if (!t.defined()) { continue; }
        TORCH_CHECK(t.is_cuda() && t.device() == ref.device(), "delta_matching ", op, ": every tensor must be on ",
                    ref.device(), " (got one on ", t.device(), ")");
    }
    auto const* dprops = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(dprops->major == 9 && dprops->minor == 0, "delta_matching ", op,
                ": needs an sm90 (Hopper) GPU; this device is sm", dprops->major, dprops->minor);
}
void dm_check_codes(char const* op, std::initializer_list<at::Tensor> ts) {
    for (auto const& t : ts) {
        if (!t.defined()) { continue; }
        TORCH_CHECK(t.dim() == 4 && t.scalar_type() == at::kFloat8_e4m3fn, "delta_matching ", op, ": codes must be 4-D e4m3 tensors");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "delta_matching ", op, ": codes must be 16-byte aligned");
        for (int i = 0; i < 3; ++i) {
            TORCH_CHECK(t.stride(i) % 16 == 0, "delta_matching ", op, ": code strides must be 16-byte multiples (dim ", i, ")");
        }
    }
}
void dm_check_scales(char const* op, std::initializer_list<at::Tensor> ts) {
    for (auto const& t : ts) {
        TORCH_CHECK(t.dim() == 3 && t.scalar_type() == at::kFloat, "delta_matching ", op, ": scales must be 3-D fp32 tensors");
    }
}

void dm_check_cp_d256_tma(char const* op, std::initializer_list<at::Tensor> codes) {
    for (auto const& t : codes) {
        // The last dimension is contiguous in both raw BSHD operands and
        // BHDS twins. Sort the remaining modes to admit either physical head
        // order and padded or sliced views without allowing overlapping rows.
        TORCH_CHECK(t.dim() == 4 && t.stride(3) == 1 && t.size(3) > 0 && t.size(3) <= INT32_MAX,
                    "delta_matching ", op, ": invalid FP8 tensor map shape or inner stride");
        std::array<int, 3> dims{0, 1, 2};
        std::sort(dims.begin(), dims.end(), [&](int a, int b) { return t.stride(a) < t.stride(b); });
        int64_t extent = t.size(3);
        for (int const dim : dims) {
            int64_t const size = t.size(dim), stride = t.stride(dim);
            TORCH_CHECK(size > 0 && size <= INT32_MAX,
                        "delta_matching ", op, ": FP8 tensor map dimensions must be positive int32 values");
            if (size == 1) { continue; }
            TORCH_CHECK(stride >= extent && stride < (int64_t{1} << 40) && stride <= INT64_MAX / size,
                        "delta_matching ", op, ": FP8 tensor map rows must be non-overlapping with valid strides");
            extent = stride * size;
        }
    }
}

void dm_check_cp_d256_rows(char const* op, at::Tensor const& rows, at::IntArrayRef shape) {
    TORCH_CHECK(rows.scalar_type() == at::kFloat && rows.sizes() == shape && rows.is_contiguous()
                && reinterpret_cast<uintptr_t>(rows.data_ptr()) % 16 == 0,
                "delta_matching ", op, ": row statistics must be contiguous 16-byte aligned FP32 (b, h, s_q)");
}

void dm_check_cp_d256_scales(char const* op, at::Tensor const& q, at::Tensor const& k,
                            at::Tensor const& qs, at::Tensor const& ks, at::Tensor const& vs, at::Tensor const& dos) {
    std::array<int64_t, 3> const qs_shape{q.size(0), q.size(2), q.size(1) / fp11_quant_rows_q(256)};
    std::array<int64_t, 3> const ks_shape{k.size(0), k.size(2), k.size(1) / fp11_quant_keys(256)};
    TORCH_CHECK(qs.sizes() == at::IntArrayRef(qs_shape) && dos.sizes() == at::IntArrayRef(qs_shape)
                && ks.sizes() == at::IntArrayRef(ks_shape) && vs.sizes() == at::IntArrayRef(ks_shape),
                "delta_matching ", op, ": FP8 scales must match batch, heads and token blocks");
}

// ## FQ8F: the faithful recipe fp8 d256 forward on FA3's schedule (per-row,
// per-32-key P-hat basis; PV promoted once per 128-key tile).  Returns
// (O bf16 (b,s,h,d), LSE fp32 (b,h,s), natural log, centered-K convention).
// softmax_scale is passed as 1.0 to the kernel (sm is baked into the Q codes);
// the arg is kept for interface symmetry and ignored.
std::tuple<at::Tensor, at::Tensor> fwd_fp8_core(
    at::Tensor q8,      // (b, s_q, h, d) e4m3 (sm-scaled codes)
    at::Tensor k8,      // (b, s_k, h, d) e4m3 (smooth-K centered codes)
    at::Tensor v8,      // (b, s_k, h, d) e4m3
    at::Tensor q8s,     // (b, h, s_q/64) fp32
    at::Tensor k8s,     // (b, h, s_k/32) fp32
    at::Tensor v8s,     // (b, h, s_k/32) fp32
    double softmax_scale,
    bool is_causal,
    c10::optional<at::Tensor> const& vt8 = c10::nullopt   // ## VT: optional V twin (b, h_k, d, s_k) e4m3, see twins.py vtwin
) {
    c10::cuda::CUDAGuard device_guard(q8.device());
    dm_check_inputs("fwd", q8, {k8, v8, q8s, k8s, v8s});
    dm_check_codes("fwd", {q8, k8, v8});
    dm_check_scales("fwd", {q8s, k8s, v8s});
    auto const sizes = q8.sizes();
    int const batch_size = sizes[0], seqlen_q = sizes[1], num_heads = sizes[2], head_size = sizes[3];
    int const seqlen_k = k8.size(1);
    // ## FP11-M16 (native GQA, READ side): K/V (and their scales) may carry
    // h_k <= h heads; the kernels index them by KV head (h % h_k == 0).  With
    // h_k == h everything is the M10 path.
    int const num_heads_k = k8.size(2);
    TORCH_CHECK(batch_size > 0 && seqlen_q > 0 && seqlen_k > 0 && num_heads > 0 && num_heads_k > 0, "delta_matching fwd: empty input");
    TORCH_CHECK(k8.sizes() == v8.sizes() && k8.size(0) == batch_size && k8.size(3) == head_size,
                "delta_matching fwd: k8 and v8 must be (b, s_k, h_k, d) with q8's batch and head_dim");
    TORCH_CHECK(!is_causal || seqlen_q == seqlen_k, "delta_matching fwd: causal attention needs seqlen_q == seqlen_k (got ",
                seqlen_q, ", ", seqlen_k, ")");
    TORCH_CHECK(v8.size(2) == num_heads_k && num_heads % num_heads_k == 0,
                "delta_matching fwd: k8/v8 heads must divide q8 heads (native GQA)");
    TORCH_CHECK(fp11_hd_supported(head_size), "delta_matching fwd: head_dim must be 256 (or 128 in a Delta-Matching-128 build)");
    TORCH_CHECK(seqlen_q % 128 == 0 && seqlen_k % 128 == 0, "delta_matching fwd: seqlens must be 128-multiples");
    // The hd128 forward stages a 128-key tile's K / V scales by a 16-byte bulk copy of its 256-key pair's four scales:
    // aligned, and inside the head's scale row, only when seqlen_k is a 256-multiple.
    if (head_size == 128) {
        TORCH_CHECK(seqlen_k % 256 == 0, "delta_matching fwd (Delta-Matching-128): seqlen_k must be a 256-multiple (got ", seqlen_k, ")");
    }
    for (auto const& t : {q8, k8, v8}) { TORCH_CHECK(t.stride(-1) == 1); }
    for (auto const& t : {q8s, k8s, v8s}) { TORCH_CHECK(t.is_contiguous()); }
    // ## FQ8F: the two scale-granularity contracts the v10 backward reads
    // (mainloop_bwd_sm90_fp8v10.hpp:1182-1187) and that nothing else asserts.
    // ## Delta-Matching-128: [64, 32] blocks at d256, [128, 64] at hd128.
    int const rq = fp11_quant_rows_q(head_size), rk = fp11_quant_keys(head_size);
    TORCH_CHECK(q8s.size(0) == batch_size && q8s.size(1) == num_heads && q8s.size(2) == seqlen_q / rq, "delta_matching: q8s must be (b, h, s_q/", rq, ")");
    TORCH_CHECK(k8s.size(0) == batch_size && k8s.size(1) == num_heads_k && k8s.size(2) == seqlen_k / rk, "delta_matching: k8s must be (b, h_k, s_k/", rk, ")");
    TORCH_CHECK(v8s.size(0) == batch_size && v8s.size(1) == num_heads_k && v8s.size(2) == seqlen_k / rk, "delta_matching: v8s must be (b, h_k, s_k/", rk, ")");
    auto opts = q8.options();
    at::Tensor o = torch::empty({batch_size, seqlen_q, num_heads, head_size}, opts.dtype(at::kBFloat16));
    at::Tensor lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));
    at::Tensor tile_count_sem = torch::zeros({1}, opts.dtype(at::kInt));

    Flash_fwd_fp8_params params{};
    params.b = batch_size;
    params.h = num_heads;
    params.h_k = num_heads_k;   // ## FP11-M16: native GQA
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = seqlen_q;
    params.seqlen_k_rounded = seqlen_k;
    params.d = head_size;
    params.dv = head_size;
    params.d_rounded = head_size;
    params.dv_rounded = head_size;
    params.scale_softmax = 1.0f;   // sm is baked into the Q codes
    params.is_causal = is_causal;
    params.is_bf16 = true;
    params.q_ptr = q8.data_ptr(); params.k_ptr = k8.data_ptr(); params.v_ptr = v8.data_ptr();
    params.q_row_stride = q8.stride(1); params.q_head_stride = q8.stride(2); params.q_batch_stride = q8.stride(0);
    params.k_row_stride = k8.stride(1); params.k_head_stride = k8.stride(2); params.k_batch_stride = k8.stride(0);
    params.v_row_stride = v8.stride(1); params.v_head_stride = v8.stride(2); params.v_batch_stride = v8.stride(0);
    params.v_dim_stride = v8.stride(3);
    params.o_ptr = o.data_ptr();
    params.o_row_stride = o.stride(1); params.o_head_stride = o.stride(2); params.o_batch_stride = o.stride(0);
    params.softmax_lse_ptr = lse.data_ptr();
    params.tile_count_semaphore = tile_count_sem.data_ptr<int>();
    params.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    params.arch = 90;
    params.num_splits = 1;
    params.window_size_left = -1;
    params.window_size_right = -1;
    params.q8s_ptr = q8s.data_ptr<float>();
    params.k8s_ptr = k8s.data_ptr<float>();
    params.v8s_ptr = v8s.data_ptr<float>();
    params.nblk_q = q8s.size(2);
    params.nblk_k = k8s.size(2);

    bool const use_vt = vt8.has_value() && vt8->defined();
    if (use_vt) {   // ## VT: the forward TMA-loads the pre-transposed V twin instead of transposing V in smem
        at::Tensor const& vt = *vt8;
#if !defined(FA3FP11_DBG) && !FA3FP11_P1R_SAGEDP
        if (head_size == 128) {
            bool const primary_heads = num_heads == 24 && num_heads_k == 4;
            bool const rotated_heads = num_heads == 12 && num_heads_k == 2;
            bool const rectangle = (seqlen_q == 524288 && seqlen_k == 262144) ||
                                   (seqlen_q == 262144 && seqlen_k == 524288);
            bool const smaller_rectangle = (seqlen_q == 262144 && seqlen_k == 131072) ||
                                           (seqlen_q == 131072 && seqlen_k == 262144);
            bool const square = seqlen_q == seqlen_k && (seqlen_q == 524288 || seqlen_q == 262144);
            TORCH_CHECK(batch_size == 1 && ((is_causal && primary_heads && square) ||
                        (!is_causal && primary_heads && smaller_rectangle) ||
                        (!is_causal && (primary_heads || rotated_heads) && rectangle && params.num_sm >= 2)),
                        "delta_matching fwd: unsupported D128 CP V-twin geometry");
        }
#else
        TORCH_CHECK(head_size == 256, "delta_matching fwd: the V twin is a head_dim-256 path");
#endif
        dm_check_inputs("fwd", q8, {vt});
        dm_check_codes("fwd", {vt});
        TORCH_CHECK(vt.dim() == 4 && vt.size(0) == batch_size && vt.size(1) == num_heads_k && vt.size(2) == head_size
                    && vt.size(3) == seqlen_k && vt.is_contiguous(),
                    "delta_matching fwd: vt8 must be a contiguous (b, h_k, d, s_k) twin of v8");
        params.v_ptr = vt.data_ptr();
        params.v_row_stride = vt.stride(2); params.v_head_stride = vt.stride(1); params.v_batch_stride = vt.stride(0);
        params.v_dim_stride = vt.stride(3);
    }
    auto stream = at::cuda::getCurrentCUDAStream().stream();
#if !defined(FA3FP11_DBG) && !FA3FP11_P1R_SAGEDP
    if (head_size == 128 && use_vt) {
        run_flash_fwd_fp8f_d128_cp_vt(params, stream);
        return {o, lse};
    }
#endif
    if (head_size == 128) {
        if (is_causal) { run_flash_fwd_fp8f_d128<true>(params, stream); }   // ## Delta-Matching-128
        else { run_flash_fwd_fp8f_d128<false>(params, stream); }
    } else if (use_vt) {
        if (is_causal) { run_flash_fwd_fp8f_d256_vt<true>(params, stream); }
        else { run_flash_fwd_fp8f_d256_vt<false>(params, stream); }
    } else {
        if (is_causal) { run_flash_fwd_fp8f_d256<true>(params, stream); }
        else { run_flash_fwd_fp8f_d256<false>(params, stream); }
    }
    return {o, lse};
}

std::tuple<at::Tensor, at::Tensor> fwd_fp8(
    at::Tensor q8, at::Tensor k8, at::Tensor v8, at::Tensor q8s, at::Tensor k8s, at::Tensor v8s,
    double softmax_scale, bool is_causal, c10::optional<at::Tensor> vt8
) {
    return fwd_fp8_core(q8, k8, v8, q8s, k8s, v8s, softmax_scale, is_causal, vt8);
}

// ## FQ8-V10 (SPLIT): the 7/7-fp8 d256 backward.  Pass 1 (column-parallel):
// dK/dV + the dS' code tiles and per-tile psi; pass 2 (row-parallel): dQ as a
// block-scaled e4m3 GEMM, register-accumulated (deterministic).  Whole-op
// accounting: the workspace allocations, lse*log2e prep, and both kernel
// launches are inside this op.  Returns (dq, dk, dv) bf16 (b, s, h, d).
// ## FP11-M5: bwd_fp8's whole body lives in this core so the FA3FP11_DBG
// build's bwd_fp8_dbg can drive the identical launch with the debug
// workspaces attached.  The shipped op passes nullptrs (params fields exist
// but no kernel code reads them in the shipped build): host-side refactor
// only, same params, same launches (dq / dk / dv bitwise unchanged).
#ifdef FA3FP11_DBG
// ## DBG: capture of the pass-1 -> pass-2 workspaces (the realized dS' e4m3 codes and the per-tile psi) for
// bwd_fp8_dbg_ds (the row-sum residual AFTER dS quantization).  Null outside that op: every other op is unchanged.
static at::Tensor* g_dbg_ds8 = nullptr;
static at::Tensor* g_dbg_psi = nullptr;
#endif
// A (b, h, d, s) twin's batch (i = 0) / head (i = 1) stride for the TMA descriptor: a size-1 mode is never stepped, so it
// gets the contiguous value of the mode inside it (what a contiguous tensor has), whatever stride the view carries.
static int64_t dm_twin_stride(at::Tensor const& t, int i) {
    int64_t const head = t.size(1) == 1 ? int64_t(t.size(2)) * t.stride(2) : t.stride(1);
    if (i == 1) { return head; }
    return t.size(0) == 1 ? int64_t(t.size(1)) * head : t.stride(0);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> bwd_fp8_core(
    at::Tensor dout8,   // (b, s_q, h, d) e4m3 codes
    at::Tensor q8,      // (b, s_q, h, d) e4m3
    at::Tensor k8,      // (b, s_k, h, d) e4m3 (smooth-K centered)
    at::Tensor v8,      // (b, s_k, h, d) e4m3
    at::Tensor lse,     // (b, h, s_q) fp32 (natural-log LSE)
    at::Tensor delta,   // (b, h, s_q) fp32 (the recipe delta: stale or matched)
    at::Tensor kt8,     // (b, h, d, s_k) e4m3 transposed K twin (s unit-stride, 16-byte multiple strides)
    at::Tensor qt8,     // ## FP11-M17 GT: (b, h, d, s_q) e4m3 Q twin (pi-ordered s), strides as kt8
    at::Tensor dot8,    // ## FP11-M17 GT: (b, h, d, s_q) e4m3 dO twin (pi-ordered s), strides as kt8
    at::Tensor q8s,     // (b, h, s_q/64) fp32
    at::Tensor k8s,     // (b, h, s_k/32) fp32
    at::Tensor v8s,     // (b, h, s_k/32) fp32
    at::Tensor do8s,    // (b, h, s_q/64) fp32
    double softmax_scale,
    bool is_causal,
    float* dbg_rows_ptr,
    float* dbg_rowsabs_ptr,
    unsigned int* dbg_cks_ptr,
    // ## bf16-dP: the RAW bf16 V / dO for SageBwd's exempt matmul (5) dP = dO V^T.  Undefined on every
    // certified call; required, and required to be absent, exactly as FA3FP11_P1R_SAGEDP dictates.
    at::Tensor vraw = at::Tensor(),
    at::Tensor doraw = at::Tensor(),
    // ## CP ring (dm_cp): fp32 dQ (s_q, h, d) that pass 2 accumulates into (mode 1) or stores to (mode 2), the batch looped
    // inside each pass-2 CTA; the twins may then carry any (d-row, head, batch) strides with s unit-stride (batch 0 = shared).
    at::Tensor dq_acc = at::Tensor(),
    int64_t dq_acc_mode = 0,
    // ## WS (bwd_fp8_tw): caller-owned pass-1 -> pass-2 workspace (uint8, >= bwd_ws_bytes) and dq / dk / dv outputs, so a
    // caller that runs this op on a side stream can keep every large buffer in its own stream's allocator pool.  Same
    // kernels, same arguments otherwise (the workspace is never read before pass 1 writes it, as the fresh torch::empty).
    at::Tensor ws = at::Tensor(),
    at::Tensor dq_out = at::Tensor(),
    at::Tensor dk_out = at::Tensor(),
    at::Tensor dv_out = at::Tensor(),
    at::Tensor* psi_out = nullptr,
    int query_panel_rows = 0,
    int key_panel_rows = 0
) {
    bool const two_axis = query_panel_rows != 0;
    c10::cuda::CUDAGuard device_guard(q8.device());
    bool const ring = dq_acc.defined();
    dm_check_inputs("bwd", q8, {dout8, k8, v8, lse, delta, kt8, qt8, dot8, q8s, k8s, v8s, do8s, vraw, doraw, dq_acc});
    dm_check_codes("bwd", {dout8, q8, k8, v8, kt8, qt8, dot8});
    dm_check_scales("bwd", {q8s, k8s, v8s, do8s});
    if (two_axis) {
        constexpr char op[] = "bwd_fp8_panel_cp_d256";
        dm_check_cp_d256_tma(op, {dout8, q8, k8, v8, qt8, dot8});
        dm_check_cp_d256_rows(op, lse, {q8.size(0), q8.size(2), q8.size(1)});
        dm_check_cp_d256_rows(op, delta, {q8.size(0), q8.size(2), q8.size(1)});
        dm_check_cp_d256_scales(op, q8, k8, q8s, k8s, v8s, do8s);
    }
    auto const sizes = q8.sizes();
    int const batch_size = sizes[0], seqlen_q = sizes[1], num_heads = sizes[2], head_size = sizes[3];
    int const seqlen_k = k8.size(1);
    // ## FP11-M16 (native GQA, READ side): k8/v8/kt8 and k8s/v8s per KV head
    // (h_k <= h, h % h_k == 0); dk/dv stay per QUERY head (the caller folds).
    int const num_heads_k = k8.size(2);
    TORCH_CHECK(batch_size > 0 && seqlen_q > 0 && seqlen_k > 0 && num_heads > 0 && num_heads_k > 0, "delta_matching bwd: empty input");
    TORCH_CHECK(k8.sizes() == v8.sizes() && k8.size(0) == batch_size && k8.size(3) == head_size,
                "delta_matching bwd: k8 and v8 must be (b, s_k, h_k, d) with q8's batch and head_dim");
    TORCH_CHECK(!is_causal || seqlen_q == seqlen_k, "delta_matching bwd: causal attention needs seqlen_q == seqlen_k (got ",
                seqlen_q, ", ", seqlen_k, ")");
    TORCH_CHECK(dout8.sizes() == q8.sizes(), "delta_matching bwd: dout8 must have q8's shape");
    TORCH_CHECK(lse.scalar_type() == at::kFloat && delta.scalar_type() == at::kFloat
                && lse.numel() == int64_t(batch_size) * num_heads * seqlen_q && delta.numel() == lse.numel(),
                "delta_matching bwd: lse and delta must be (b, h, s_q) fp32");
    TORCH_CHECK(int64_t(batch_size) * num_heads <= 65535, "delta_matching bwd: batch * heads must be at most 65535");
    TORCH_CHECK(v8.size(2) == num_heads_k && num_heads % num_heads_k == 0,
                "delta_matching bwd: k8/v8 heads must divide q8 heads (native GQA)");
    TORCH_CHECK(((psi_out != nullptr || two_axis) && !kt8.defined()) || (kt8.defined() && kt8.size(0) == batch_size
                && kt8.size(1) == num_heads_k && kt8.size(2) == head_size && kt8.size(3) == seqlen_k),
                "delta_matching bwd: kt8 must be (b, h_k, d, s_k)");
    TORCH_CHECK(k8s.size(1) == num_heads_k && v8s.size(1) == num_heads_k && q8s.size(1) == num_heads && do8s.size(1) == num_heads,
                "delta_matching bwd: scale head counts (q/do: h, k/v: h_k)");
    if (ring) {
        // head_dim 256: pass 2 has no batch loop; each launch adds its own block (batch 1) into dq_acc.
        TORCH_CHECK(head_size == 128 || batch_size == 1, "delta_matching bwd (ring): head_dim 256 needs batch 1");
        TORCH_CHECK(!is_causal || batch_size == 1, "delta_matching bwd (ring): causal needs batch 1");
        TORCH_CHECK(dq_acc.scalar_type() == at::kFloat && dq_acc.dim() == 3 && dq_acc.size(0) == seqlen_q && dq_acc.size(1) == num_heads
                    && dq_acc.size(2) == head_size && dq_acc.stride(2) == 1 && dq_acc.stride(0) % 2 == 0 && dq_acc.stride(1) % 2 == 0,
                    "delta_matching bwd (ring): dq_acc must be fp32 (s_q, h, d) with d contiguous");
        TORCH_CHECK(dq_acc_mode == 1 || dq_acc_mode == 2, "delta_matching bwd (ring): dq_acc_mode 1 (accumulate) or 2 (store)");
        // pass 2 reads / writes dq_acc as float2 and each (row, head) is owned by one CTA warpgroup: 8-byte aligned and
        // non-overlapping ((s, h, d) or (h, s, d) order with no shared rows).
        TORCH_CHECK(reinterpret_cast<uintptr_t>(dq_acc.data_ptr()) % 8 == 0, "delta_matching bwd (ring): dq_acc must be 8-byte aligned");
        TORCH_CHECK((dq_acc.stride(1) >= head_size && dq_acc.stride(0) >= dq_acc.stride(1) * num_heads)
                    || (dq_acc.stride(0) >= head_size && dq_acc.stride(1) >= dq_acc.stride(0) * seqlen_q),
                    "delta_matching bwd (ring): dq_acc rows must not overlap");
        for (auto const& t : {kt8, qt8, dot8}) {
            TORCH_CHECK(t.stride(3) == 1 && t.stride(2) % 16 == 0 && t.stride(1) % 16 == 0 && t.stride(0) % 16 == 0,
                        "delta_matching bwd (ring): twins need s unit-stride and 16-byte multiple strides");
        }
    }
    TORCH_CHECK(fp11_hd_supported(head_size), "delta_matching bwd: head_dim must be 256 (or 128 in a Delta-Matching-128 build)");
    int const kbn = fp11_bwd_block_n(head_size);   // ## Delta-Matching-128: pass-1 key block (64 at d256, 128 at hd128)
    TORCH_CHECK(seqlen_q % 64 == 0 && seqlen_k % kbn == 0, "delta_matching bwd: seqlen_q must be a 64-multiple, seqlen_k a ", kbn, "-multiple");
    {
        int const rq = fp11_quant_rows_q(head_size), rk = fp11_quant_keys(head_size);
        TORCH_CHECK(seqlen_q % rq == 0 && q8s.size(2) == seqlen_q / rq && do8s.size(2) == seqlen_q / rq, "delta_matching bwd: q8s/do8s must be (b, h, s_q/", rq, ")");
        TORCH_CHECK(k8s.size(2) == seqlen_k / rk && v8s.size(2) == seqlen_k / rk, "delta_matching bwd: k8s/v8s must be (b, h_k, s_k/", rk, ")");
    }
    for (auto const& t : {dout8, q8, k8, v8}) { TORCH_CHECK(t.stride(-1) == 1); }
    for (auto const& t : {q8s, k8s, v8s, do8s, lse, delta}) { TORCH_CHECK(t.is_contiguous()); }
    // The twins: s unit-stride, every other stride a 16-byte multiple (the TMA descriptors take the strides).
    for (auto const& t : {kt8, qt8, dot8}) {
        if (!t.defined()) { continue; }
        TORCH_CHECK(t.stride(3) == 1 && t.stride(2) % 16 == 0 && dm_twin_stride(t, 1) % 16 == 0 && dm_twin_stride(t, 0) % 16 == 0,
                    "delta_matching bwd: twins need s unit-stride and 16-byte multiple strides");
    }
    auto opts = q8.options();
    int const seqlen_q_rounded = seqlen_q;    // 64-multiple asserted
    int const head_size_rounded = head_size;

    auto out_ok = [&](at::Tensor const& t, int64_t s) {
        return t.scalar_type() == at::kBFloat16 && t.is_contiguous() && t.device() == q8.device()
               && t.sizes() == at::IntArrayRef({batch_size, s, num_heads, head_size});
    };
    TORCH_CHECK(!dq_out.defined() || (!ring && out_ok(dq_out, seqlen_q)), "delta_matching bwd_fp8_tw: dq must be bf16 (b, s_q, h, d) contiguous");
    TORCH_CHECK(!dk_out.defined() || out_ok(dk_out, seqlen_k), "delta_matching bwd_fp8_tw: dk must be bf16 (b, s_k, h, d) contiguous");
    TORCH_CHECK(!dv_out.defined() || out_ok(dv_out, seqlen_k), "delta_matching bwd_fp8_tw: dv must be bf16 (b, s_k, h, d) contiguous");
    at::Tensor dq = dq_out.defined() ? dq_out
                  : (ring || psi_out != nullptr) ? torch::empty({1, 1, 1, 1}, opts.dtype(at::kBFloat16))
                         : torch::empty({batch_size, seqlen_q, num_heads, head_size}, opts.dtype(at::kBFloat16));
    at::Tensor dk = dk_out.defined() ? dk_out : torch::empty({batch_size, seqlen_k, num_heads, head_size}, opts.dtype(at::kBFloat16));
    at::Tensor dv = dv_out.defined() ? dv_out : torch::empty({batch_size, seqlen_k, num_heads, head_size}, opts.dtype(at::kBFloat16));
    // Dummy dq_accum: the split backward has no cross-CTA dQ reduction; the
    // pointer is never dereferenced (plumbing only).
    at::Tensor dq_accum = torch::empty({4}, opts.dtype(at::kFloat));
    // ## FP11-M17 LSEK: the kernels form lse*log2e in-register (bitwise the host prep).
    at::Tensor lse_log2 = lse;
    // The SingleTile schedulers never read the semaphore: no memset launch.
    at::Tensor tile_count_sem = torch::empty({1}, opts.dtype(at::kInt));
    // Pass-1 -> pass-2 workspaces: tile-contiguous dS' codes + per-tile psi.
    // For causal only nb <= mb tiles are written or read: no zeroing needed.
    int const nbm = seqlen_q / 64, nbn = seqlen_k / kbn;
#ifndef FA3FP11_HALFPSI
#define FA3FP11_HALFPSI 0
#endif
    // ## M23 HALFPSI: at head_dim 128 pass 1 publishes one psi per (tile, warpgroup half): [BH, nbm, nbn, 2].
    int const npsi_t = (FA3FP11_HALFPSI && head_size == 128) ? 2 : 1;
    int band_tiles = nbn;
    at::Tensor band_carry, band_psi_max;
    int query_tiles = nbm;
    at::Tensor dk_panel, dv_panel, panel_bases;
    if (two_axis) {
        TORCH_CHECK(head_size == 256 && batch_size == 1 && num_heads_k == 1 &&
                    !ring && !ws.defined() && psi_out == nullptr,
                    "D256 two-axis backward requires one batch and one KV head per call");
        constexpr int promote_rows = d256_panel::BlockRows * d256_panel::PromotionTiles;
        TORCH_CHECK(query_panel_rows >= 64 && key_panel_rows >= 64 &&
                    (query_panel_rows >= seqlen_q || query_panel_rows % promote_rows == 0) &&
                    (key_panel_rows >= seqlen_k || key_panel_rows % promote_rows == 0),
                    "D256 panel boundaries must follow the native 512-token promotion intervals");
        query_tiles = std::min(nbm, query_panel_rows / 64);
        band_tiles = std::min(nbn, key_panel_rows / 64);
        dk_panel = torch::empty({num_heads, band_tiles, 64, head_size}, opts.dtype(at::kFloat));
        dv_panel = torch::empty_like(dk_panel);
        panel_bases = torch::empty({num_heads, band_tiles, 2, 2}, opts.dtype(at::kFloat));
        band_carry = torch::empty({num_heads, nbm, 64, head_size}, opts.dtype(at::kFloat));
        band_psi_max = torch::empty({num_heads, nbm}, opts.dtype(at::kFloat));
    }
    at::Tensor ds8, psi;
    if (psi_out != nullptr) {
        // Pass 1 still constructs a TMA descriptor but issues no dS stores.
        ds8 = torch::empty({16}, opts);
        psi = torch::empty({int64_t(batch_size) * num_heads, nbm, nbn, npsi_t}, opts.dtype(at::kFloat));
        *psi_out = psi;
    } else if (ws.defined()) {   // ## WS: [ds8 tiles | psi] carved from the caller's buffer (layout = the two torch::empty below)
        int64_t const nds8 = int64_t(batch_size) * num_heads * nbm * nbn * 64 * kbn;
        int64_t const npsi = int64_t(batch_size) * num_heads * nbm * nbn * npsi_t;
        TORCH_CHECK(ws.scalar_type() == at::kByte && ws.is_contiguous() && ws.device() == q8.device()
                    && ws.numel() >= nds8 + 4 * npsi && reinterpret_cast<uintptr_t>(ws.data_ptr()) % 256 == 0,
                    "delta_matching bwd_fp8_tw: ws must be a contiguous 256-B aligned uint8 tensor of >= ", nds8 + 4 * npsi, " bytes");
        ds8 = ws.narrow(0, 0, nds8).view({int64_t(batch_size) * num_heads, nbm, nbn, 64, kbn});
        psi = ws.narrow(0, nds8, 4 * npsi).view(at::kFloat).view({int64_t(batch_size) * num_heads, nbm, nbn, npsi_t});
    } else {
        ds8 = torch::empty({int64_t(batch_size) * num_heads, query_tiles, band_tiles, 64, kbn}, opts);
        psi = torch::empty({int64_t(batch_size) * num_heads, query_tiles, band_tiles, npsi_t}, opts.dtype(at::kFloat));
    }
#ifdef FA3FP11_DBG
    if (g_dbg_ds8 != nullptr) { *g_dbg_ds8 = ds8; *g_dbg_psi = psi; }   // ## DBG (bwd_fp8_dbg_ds only)
#endif

    Flash_bwd_fp8_params params{};
    params.b = batch_size;
    params.h = num_heads;
    params.h_k = num_heads_k;   // ## FP11-M16: native GQA
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = seqlen_q_rounded;
    params.seqlen_k_rounded = seqlen_k;
    params.d = head_size;
    params.dv = head_size;
    params.d_rounded = head_size_rounded;
    params.dv_rounded = head_size_rounded;
    params.scale_softmax = float(softmax_scale);
    params.is_causal = is_causal;
    params.is_bf16 = true;
    params.q_ptr = q8.data_ptr(); params.k_ptr = k8.data_ptr(); params.v_ptr = v8.data_ptr();
    params.do_ptr = dout8.data_ptr();
    params.q_row_stride = q8.stride(1); params.q_head_stride = q8.stride(2); params.q_batch_stride = q8.stride(0);
    params.k_row_stride = k8.stride(1); params.k_head_stride = k8.stride(2); params.k_batch_stride = k8.stride(0);
    params.v_row_stride = v8.stride(1); params.v_head_stride = v8.stride(2); params.v_batch_stride = v8.stride(0);
    params.do_row_stride = dout8.stride(1); params.do_head_stride = dout8.stride(2); params.do_batch_stride = dout8.stride(0);
    params.dq_ptr = dq.data_ptr(); params.dk_ptr = dk.data_ptr(); params.dv_ptr = dv.data_ptr();
    // D256 pass 2 stores dQ rows as 16-B vectors. The ring writes dq_acc
    // instead, and the KV/psi-only launch leaves dQ to the recompute kernel.
    TORCH_CHECK(ring || psi_out != nullptr || head_size != 256 ||
                (reinterpret_cast<uintptr_t>(dq.data_ptr()) % 16 == 0 && dq.stride(1) % 8 == 0 && dq.stride(3) == 1),
                "bwd: head_dim 256 dq needs 16-B aligned rows (row stride % 8 elements)");
    params.dq_row_stride = dq.stride(1); params.dq_head_stride = dq.stride(2); params.dq_batch_stride = dq.stride(0);
    params.dk_row_stride = dk.stride(1); params.dk_head_stride = dk.stride(2); params.dk_batch_stride = dk.stride(0);
    params.dv_row_stride = dv.stride(1); params.dv_head_stride = dv.stride(2); params.dv_batch_stride = dv.stride(0);
    params.dq_accum_ptr = dq_accum.data_ptr();
    params.softmax_lse_ptr = lse.data_ptr();
    params.softmax_lse_log2_ptr = lse_log2.data_ptr();
    params.dsoftmax_sum = delta.data_ptr();
    params.tile_count_semaphore = tile_count_sem.data_ptr<int>();
    params.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    params.arch = 90;
    // ## FP11-M17 GT: the Q^T / dO^T gmem twins are REAL inputs (pi-ordered s positions).
    TORCH_CHECK(qt8.defined() && dot8.defined(), "delta_matching bwd: the qt8 / dot8 twins are required");
    TORCH_CHECK(qt8.size(0) == batch_size && qt8.size(1) == num_heads && qt8.size(2) == head_size && qt8.size(3) == seqlen_q,
                "delta_matching bwd: qt8 must be (b, h, d, s_q)");
    TORCH_CHECK(dot8.size(0) == batch_size && dot8.size(1) == num_heads && dot8.size(2) == head_size && dot8.size(3) == seqlen_q,
                "delta_matching bwd: dot8 must be (b, h, d, s_q)");
    params.qt_ptr = qt8.data_ptr(); params.kt_ptr = kt8.defined() ? kt8.data_ptr() : k8.data_ptr(); params.dot_ptr = dot8.data_ptr();
    // ## CP ring: the twin strides (contiguous tensors give exactly the former hard-coded values).  A size-1 batch / head
    // mode is never stepped; its stride is set to the contiguous value of the mode inside it (as a contiguous tensor's).
    params.qt_d_stride = qt8.stride(2); params.qt_head_stride = dm_twin_stride(qt8, 1); params.qt_batch_stride = dm_twin_stride(qt8, 0);
    if (kt8.defined()) {
        params.kt_d_stride = kt8.stride(2); params.kt_head_stride = dm_twin_stride(kt8, 1); params.kt_batch_stride = dm_twin_stride(kt8, 0);
    } else {
        // A descriptor-only placeholder in the certified GT build. No P1 loads Kt.
        params.kt_d_stride = seqlen_k;
        params.kt_head_stride = int64_t(head_size) * seqlen_k;
        params.kt_batch_stride = int64_t(num_heads_k) * params.kt_head_stride;
    }
    params.dot_d_stride = dot8.stride(2); params.dot_head_stride = dm_twin_stride(dot8, 1); params.dot_batch_stride = dm_twin_stride(dot8, 0);
    // head_dim 256 pass 2 reads Kt over one collapsed (b, h_k) mode.
    TORCH_CHECK(head_size != 256 || batch_size == 1 || params.kt_batch_stride == int64_t(num_heads_k) * params.kt_head_stride,
                "delta_matching bwd: at head_dim 256 a batched kt8 needs batch stride == h_k * head stride");
    if (ring) {
        params.dq_acc_ptr = dq_acc.data_ptr<float>();
        params.dqa_row_stride = dq_acc.stride(0); params.dqa_head_stride = dq_acc.stride(1);
        params.dq_acc_mode = int(dq_acc_mode);
    }
    params.q8s_ptr = q8s.data_ptr<float>(); params.k8s_ptr = k8s.data_ptr<float>();
    params.v8s_ptr = v8s.data_ptr<float>(); params.do8s_ptr = do8s.data_ptr<float>();
    params.nblk_q = q8s.size(2);
    params.nblk_k = k8s.size(2);
    params.ds8_ptr = ds8.data_ptr();
    params.psi_ptr = psi.data_ptr<float>();
    params.kv_psi_only = psi_out != nullptr;
#ifndef FA3FP11_HD128_P1X
#define FA3FP11_HD128_P1X 0
#endif
    // ## bf16-dP: the arm's numerics are decided by the BINARY, so a mismatch between the build flag and
    // the call is a hard error in both directions (a conflict is never silently resolved).
#if FA3FP11_P1R_SAGEDP
    TORCH_CHECK(vraw.defined() && doraw.defined(),
                "delta_matching bwd: this library is a bf16-dP build (DM_BF16_DP=1); call bwd_fp8_bf16dp with the raw bf16 v / dO");
    TORCH_CHECK(vraw.scalar_type() == at::kBFloat16 && doraw.scalar_type() == at::kBFloat16,
                "delta_matching bwd (bf16-dP): vraw/doraw must be bf16");
    TORCH_CHECK(vraw.sizes() == v8.sizes(), "delta_matching bwd (bf16-dP): vraw must have v8's shape (b, s_k, h_k, d)");
    TORCH_CHECK(doraw.sizes() == dout8.sizes(), "delta_matching bwd (bf16-dP): doraw must have dout8's shape (b, s_q, h, d)");
    TORCH_CHECK(vraw.stride(-1) == 1 && doraw.stride(-1) == 1, "delta_matching bwd (bf16-dP): vraw/doraw need a contiguous last dim");
    TORCH_CHECK(head_size == 128, "delta_matching bwd (bf16-dP): head_dim 128 only");
    params.vraw_ptr = vraw.data_ptr();
    params.doraw_ptr = doraw.data_ptr();
    params.vraw_row_stride = vraw.stride(1); params.vraw_head_stride = vraw.stride(2); params.vraw_batch_stride = vraw.stride(0);
    params.doraw_row_stride = doraw.stride(1); params.doraw_head_stride = doraw.stride(2); params.doraw_batch_stride = doraw.stride(0);
#else
    TORCH_CHECK(!vraw.defined() && !doraw.defined(),
                "delta_matching bwd: raw bf16 v / dO passed to a library built without DM_BF16_DP=1; use bwd_fp8_t with this library");
#endif
    // ## FP11-M5: DBG-only workspaces (nullptr from the shipped op).
    params.dbg_rows_ptr = dbg_rows_ptr;
    params.dbg_rowsabs_ptr = dbg_rowsabs_ptr;
    params.dbg_cks_ptr = dbg_cks_ptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (head_size == 128) {
        if (is_causal) { run_flash_bwd_fp11_d128<true>(params, stream); }   // ## Delta-Matching-128
        else { run_flash_bwd_fp11_d128<false>(params, stream); }
    } else if (two_axis) {
        params.dq_band_carry = band_carry.data_ptr<float>();
        params.dq_band_psi_max = band_psi_max.data_ptr<float>();
        params.panel.dk = dk_panel.data_ptr<float>();
        params.panel.dv = dv_panel.data_ptr<float>();
        params.panel.bases = panel_bases.data_ptr<float>();
        at::Tensor panel_kt;
        int previous_key = -1;
        bool const packed = d256_panel::packed_cp_p1(seqlen_q, seqlen_k, is_causal, num_heads);
        d256_panel::each(nbm, nbn, query_tiles, band_tiles, is_causal, [&](d256_panel::Bounds bounds) {
            params.panel.query_begin = bounds.query_begin;
            params.panel.query_count = bounds.query_count;
            params.ds_key_tile_begin = bounds.key_begin;
            params.ds_key_tile_count = bounds.key_count;
            if (previous_key != bounds.key_begin) {
                panel_kt = at::Tensor();
                panel_kt = k8.view(at::kByte).narrow(1, bounds.key_begin * 64, bounds.key_count * 64)
                    .permute({0, 2, 3, 1}).contiguous();
                params.panel.panel_kt = panel_kt.data_ptr();
                previous_key = bounds.key_begin;
            }
            if (is_causal) { run_flash_bwd_fp11_d256_panel<true>(params, stream, packed); }
            else { run_flash_bwd_fp11_d256_panel<false>(params, stream, packed); }
        });
    } else {
        if (is_causal) { run_flash_bwd_fp11_d256<true>(params, stream); }
        else { run_flash_bwd_fp11_d256<false>(params, stream); }
    }
    return {dq, dk, dv};
}

// ## FP11-M17 GT: twins from codes, in-.so (legacy-schema callers only; the
// fast path takes pre-made twins through bwd_fp8_t).  x8 (b, s, h, d) e4m3
// (any strides with d contiguous) -> (b, h, d, s) contiguous, s in pi order.
at::Tensor fp11_twin_pi(at::Tensor x8) {
    TORCH_CHECK(x8.is_cuda(), "delta_matching twin_pi: x8 must be a CUDA tensor");
    c10::cuda::CUDAGuard device_guard(x8.device());
    TORCH_CHECK(x8.dim() == 4 && x8.stride(3) == 1 && x8.dtype() == at::kFloat8_e4m3fn, "delta_matching twin_pi: (b, s, h, d) e4m3, d contiguous");
    TORCH_CHECK(int64_t(x8.size(0)) * x8.size(2) <= 65535, "delta_matching twin_pi: batch * heads must be at most 65535");
    int const b = x8.size(0), s = x8.size(1), h = x8.size(2), d = x8.size(3);
    TORCH_CHECK(s % 64 == 0 && d % 64 == 0, "delta_matching twin_pi: s and d must be 64-multiples");
    at::Tensor out = torch::empty({b, h, d, s}, x8.options());
    fp11_make_twin_pi(x8.data_ptr(), out.data_ptr(), b, s, h, d,
                      x8.stride(0), x8.stride(1), x8.stride(2),
                      at::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ## VT: the forward's V twin from the V codes: x8 (b, s, h_k, d) e4m3 (d contiguous) -> (b, h_k, d, s) contiguous.
at::Tensor fp11_twin_vt(at::Tensor x8) {
    TORCH_CHECK(x8.is_cuda(), "delta_matching twin_vt: x8 must be a CUDA tensor");
    c10::cuda::CUDAGuard device_guard(x8.device());
    TORCH_CHECK(x8.dim() == 4 && x8.stride(3) == 1 && x8.dtype() == at::kFloat8_e4m3fn, "delta_matching twin_vt: (b, s, h, d) e4m3, d contiguous");
    TORCH_CHECK(int64_t(x8.size(0)) * x8.size(2) <= 65535, "delta_matching twin_vt: batch * heads must be at most 65535");
    int const b = x8.size(0), s = x8.size(1), h = x8.size(2), d = x8.size(3);
    TORCH_CHECK(s % 64 == 0 && d % 64 == 0, "delta_matching twin_vt: s and d must be 64-multiples");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x8.data_ptr()) % 16 == 0 && x8.stride(0) % 16 == 0 && x8.stride(1) % 16 == 0
                && x8.stride(2) % 16 == 0, "delta_matching twin_vt: 16-byte aligned rows");
    at::Tensor out = torch::empty({b, h, d, s}, x8.options());
    fp11_make_twin_vt(x8.data_ptr(), out.data_ptr(), b, s, h, d,
                      x8.stride(0), x8.stride(1), x8.stride(2),
                      at::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> bwd_fp8(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor delta, at::Tensor kt8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    double softmax_scale, bool is_causal
) {
    // Legacy schema on the GT kernel: make the twins here (bitwise-neutral: the
    // kernel reads identical smem bytes), so callers of this schema run unchanged.
    at::Tensor qt8 = fp11_twin_pi(q8);
    at::Tensor dot8 = fp11_twin_pi(dout8);
    return bwd_fp8_core(dout8, q8, k8, v8, lse, delta, kt8, qt8, dot8, q8s, k8s, v8s,
                        do8s, softmax_scale, is_causal,
                        nullptr, nullptr, nullptr);
}

// ## FP11-M17 GT: the core op on pre-made twins (the L0 accounting op; the
// twins are quantizer outputs like kt8).  At GT=0 the twins are ignored.
std::tuple<at::Tensor, at::Tensor, at::Tensor> bwd_fp8_t(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor delta, at::Tensor kt8, at::Tensor qt8, at::Tensor dot8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    double softmax_scale, bool is_causal
) {
    return bwd_fp8_core(dout8, q8, k8, v8, lse, delta, kt8, qt8, dot8, q8s, k8s, v8s,
                        do8s, softmax_scale, is_causal,
                        nullptr, nullptr, nullptr);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> bwd_fp8_panel_cp_d256(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor delta, at::Tensor qt8, at::Tensor dot8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    double softmax_scale, bool is_causal, int64_t query_panel_rows, int64_t key_panel_rows
) {
    TORCH_CHECK(query_panel_rows > 0 && query_panel_rows <= INT32_MAX &&
                key_panel_rows > 0 && key_panel_rows <= INT32_MAX,
                "D256 two-axis panel lengths must be positive 32-bit token counts");
    return bwd_fp8_core(dout8, q8, k8, v8, lse, delta, {}, qt8, dot8, q8s, k8s, v8s, do8s,
                        softmax_scale, is_causal, nullptr, nullptr, nullptr, {}, {}, {}, 0,
                        {}, {}, {}, {}, nullptr, int(query_panel_rows), int(key_panel_rows));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> bwd_fp8_kv_psi(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor delta, at::Tensor qt8, at::Tensor dot8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    double softmax_scale, bool is_causal
) {
    at::Tensor psi;
    auto gradients = bwd_fp8_core(dout8, q8, k8, v8, lse, delta, at::Tensor(), qt8, dot8,
                                  q8s, k8s, v8s, do8s, softmax_scale, is_causal,
                                  nullptr, nullptr, nullptr, {}, {}, {}, 0, {}, {}, {}, {}, &psi);
    return {std::get<1>(gradients), std::get<2>(gradients), psi};
}

// ## WS: bwd_fp8_t into caller-owned buffers: ws (uint8, >= bwd_ws_bytes(b, h, s_q, s_k, d) bytes, 256-B aligned) holds the
// pass-1 -> pass-2 dS' tiles + psi; dq / dk / dv (bf16 (b, s, h, d) contiguous) receive the grads.  Bitwise bwd_fp8_t.
void bwd_fp8_tw(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor delta, at::Tensor kt8, at::Tensor qt8, at::Tensor dot8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    double softmax_scale, bool is_causal, at::Tensor ws, at::Tensor dq, at::Tensor dk, at::Tensor dv
) {
    TORCH_CHECK(ws.defined() && dq.defined() && dk.defined() && dv.defined(), "delta_matching bwd_fp8_tw: ws / dq / dk / dv required");
    bwd_fp8_core(dout8, q8, k8, v8, lse, delta, kt8, qt8, dot8, q8s, k8s, v8s, do8s, softmax_scale, is_causal,
                 nullptr, nullptr, nullptr, at::Tensor(), at::Tensor(), at::Tensor(), 0, ws, dq, dk, dv);
}

int64_t bwd_ws_bytes(int64_t b, int64_t h, int64_t s_q, int64_t s_k, int64_t d) {
    int64_t const kbn = fp11_bwd_block_n(int(d));
    int64_t const tiles = b * h * (s_q / 64) * (s_k / kbn);
    return tiles * 64 * kbn + 4 * tiles * ((FA3FP11_HALFPSI && d == 128) ? 2 : 1);
}

// ## CP ring (dm_cp): bwd_fp8_t with a batch of ring blocks (Q / dO side may be batch-broadcast, stride 0) whose dQ pass
// accumulates (mode 1) or stores (mode 2) fp32 into dq_acc (s_q, h, d).  Returns (dk, dv) bf16 (b, s_k, h, d).
std::tuple<at::Tensor, at::Tensor> bwd_fp8_g(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor delta, at::Tensor kt8, at::Tensor qt8, at::Tensor dot8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    double softmax_scale, bool is_causal, at::Tensor dq_acc, int64_t dq_acc_mode
) {
    auto r = bwd_fp8_core(dout8, q8, k8, v8, lse, delta, kt8, qt8, dot8, q8s, k8s, v8s, do8s, softmax_scale, is_causal,
                          nullptr, nullptr, nullptr, at::Tensor(), at::Tensor(), dq_acc, dq_acc_mode);
    return {std::get<1>(r), std::get<2>(r)};
}

// ## bf16-dP: bwd_fp8_t plus the RAW bf16 V and dO, i.e. SageBwd's single exemption among the
// seven attention matmuls (dP = dO V^T unquantized; S, dV, dQ, dK and the stale delta unchanged).  A SEPARATE op
// so bwd_fp8_t's schema stays unchanged, exactly as delta_fp8 was split out.
std::tuple<at::Tensor, at::Tensor, at::Tensor> bwd_fp8_bf16dp(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor delta, at::Tensor kt8, at::Tensor qt8, at::Tensor dot8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    at::Tensor vraw, at::Tensor doraw,
    double softmax_scale, bool is_causal
) {
    return bwd_fp8_core(dout8, q8, k8, v8, lse, delta, kt8, qt8, dot8, q8s, k8s, v8s,
                        do8s, softmax_scale, is_causal,
                        nullptr, nullptr, nullptr, vraw, doraw);
}

int64_t fp11_build_gt() { return FA3FP11_M17_GT; }
int64_t fp11_build_bf16dp() { return FA3FP11_P1R_SAGEDP; }   // ## bf16-dP: 1 only in a SageBwd-exemption build
int64_t fp11_build_hd128() { return FA3FP11_HD128; }   // ## Delta-Matching-128: 1 when the hd128 instantiations are compiled in

// ## FP11-M5 (in-kernel matched delta, the design notes): PASS 0 + PASS 0.5.
// delta[b,h,i] = sum_j P~(i,j) * dP~(i,j)*do8sc*v8sc, computed from the
// BACKWARD's own realized fp32 P~ (exp2 recompute, F1-clamped) and raw dP~
// wgmma fragments, bit-matching the pass-1 realization (mma_pass0 header in
// the mainloop).  Output units match what bwd_fp8's dS line consumes: delta
// rides in TRUE dP units (natural-log LSE was already folded into P~; the
// per-32-key k8s is applied by pass 1 AT USE, so it must NOT be in delta),
// exactly the units of the dO producer's stale rowsum(dO*O) and of the Triton
// reference delta.  A SEPARATE op (not a bwd_fp8 flag) so bwd_fp8's schema
// stays unchanged: callers drive bwd_fp8 positionally, and the wrapper already
// composes the delta producer in front of bwd_fp8: this op slots into that same
// composition point.
at::Tensor delta_fp8_core(
    at::Tensor dout8,   // (b, s_q, h, d) e4m3 codes
    at::Tensor q8,      // (b, s_q, h, d) e4m3
    at::Tensor k8,      // (b, s_k, h, d) e4m3 (smooth-K centered)
    at::Tensor v8,      // (b, s_k, h, d) e4m3
    at::Tensor lse,     // (b, h, s_q) fp32 (natural-log LSE)
    at::Tensor kt8,     // (b, h, d, s_k) e4m3 transposed K twin (loaded, unused)
    at::Tensor q8s,     // (b, h, s_q/64) fp32
    at::Tensor k8s,     // (b, h, s_k/32) fp32
    at::Tensor v8s,     // (b, h, s_k/32) fp32
    at::Tensor do8s,    // (b, h, s_q/64) fp32
    bool is_causal,
    unsigned int* dbg_cks_ptr,
    at::Tensor* mass_out = nullptr,
    int64_t scratch_bytes = 0,
    bool cp_d256 = false
) {
    c10::cuda::CUDAGuard device_guard(q8.device());
    dm_check_inputs("delta", q8, {dout8, k8, v8, lse, q8s, k8s, v8s, do8s});
    dm_check_codes("delta", {dout8, q8, k8, v8});
    if (kt8.defined()) {
        dm_check_inputs("delta", q8, {kt8});
        dm_check_codes("delta", {kt8});
    } else {
        TORCH_CHECK(mass_out != nullptr, "delta_matching delta: kt8 is required by the legacy API");
    }
    dm_check_scales("delta", {q8s, k8s, v8s, do8s});
    if (cp_d256) {
        constexpr char op[] = "delta_fp8_parts_cp_d256";
        TORCH_CHECK(q8.size(3) == 256, "delta_matching ", op, ": expected head_dim 256");
        dm_check_cp_d256_tma(op, {dout8, q8, k8, v8});
        dm_check_cp_d256_rows(op, lse, {q8.size(0), q8.size(2), q8.size(1)});
        dm_check_cp_d256_scales(op, q8, k8, q8s, k8s, v8s, do8s);
    }
    auto const sizes = q8.sizes();
    int const batch_size = sizes[0], seqlen_q = sizes[1], num_heads = sizes[2], head_size = sizes[3];
    int const seqlen_k = k8.size(1);
    // ## FP11-M16 (native GQA, READ side): as bwd_fp8.
    int const num_heads_k = k8.size(2);
    TORCH_CHECK(batch_size > 0 && seqlen_q > 0 && seqlen_k > 0 && num_heads > 0 && num_heads_k > 0, "delta_matching delta: empty input");
    TORCH_CHECK(k8.sizes() == v8.sizes() && k8.size(0) == batch_size && k8.size(3) == head_size,
                "delta_matching delta: k8 and v8 must be (b, s_k, h_k, d) with q8's batch and head_dim");
    TORCH_CHECK(!is_causal || seqlen_q == seqlen_k, "delta_matching delta: causal attention needs seqlen_q == seqlen_k (got ",
                seqlen_q, ", ", seqlen_k, ")");
    TORCH_CHECK(dout8.sizes() == q8.sizes(), "delta_matching delta: dout8 must have q8's shape");
    TORCH_CHECK(lse.scalar_type() == at::kFloat && lse.numel() == int64_t(batch_size) * num_heads * seqlen_q,
                "delta_matching delta: lse must be (b, h, s_q) fp32");
    TORCH_CHECK(int64_t(batch_size) * num_heads <= 65535, "delta_matching delta: batch * heads must be at most 65535");
    TORCH_CHECK(v8.size(2) == num_heads_k && num_heads % num_heads_k == 0,
                "delta_matching delta: k8/v8 heads must divide q8 heads (native GQA)");
    TORCH_CHECK(!kt8.defined() || (kt8.size(0) == batch_size && kt8.size(1) == num_heads_k && kt8.size(2) == head_size && kt8.size(3) == seqlen_k),
                "delta_matching delta: kt8 must be (b, h_k, d, s_k)");
    TORCH_CHECK(k8s.size(1) == num_heads_k && v8s.size(1) == num_heads_k && q8s.size(1) == num_heads && do8s.size(1) == num_heads,
                "delta_matching delta: scale head counts (q/do: h, k/v: h_k)");
    TORCH_CHECK(fp11_hd_supported(head_size), "delta_matching delta: head_dim must be 256 (or 128 in a Delta-Matching-128 build)");
    int const kbn_d = fp11_bwd_block_n(head_size);   // the pass-1 key block: pass 0 walks the same tiles
    TORCH_CHECK(seqlen_q % 64 == 0 && seqlen_k % kbn_d == 0, "delta_matching delta: seqlen_q must be a 64-multiple, seqlen_k a ",
                kbn_d, "-multiple");
    {
        int const rq = fp11_quant_rows_q(head_size), rk = fp11_quant_keys(head_size);
        TORCH_CHECK(seqlen_q % rq == 0 && q8s.size(2) == seqlen_q / rq && do8s.size(2) == seqlen_q / rq, "delta_matching delta: q8s/do8s must be (b, h, s_q/", rq, ")");
        TORCH_CHECK(k8s.size(2) == seqlen_k / rk && v8s.size(2) == seqlen_k / rk, "delta_matching delta: k8s/v8s must be (b, h_k, s_k/", rk, ")");
    }
    for (auto const& t : {dout8, q8, k8, v8}) { TORCH_CHECK(t.stride(-1) == 1); }
    for (auto const& t : {q8s, k8s, v8s, do8s, lse}) { TORCH_CHECK(t.is_contiguous()); }
    TORCH_CHECK(!kt8.defined() || kt8.stride(3) == 1, "delta_matching delta: kt8 needs s unit-stride");
    auto opts = q8.options();
    int const seqlen_q_rounded = seqlen_q;    // 64-multiple asserted
    int const head_size_rounded = head_size;
    int const nbm = seqlen_q / 64, nbn = seqlen_k / 64;

    at::Tensor dlt = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));
    // Pass-0 -> pass-0.5 workspace: per-CTA per-row per-warpgroup-half
    // partials [BH, nbn, 2, N] fp32 (~128 MB at B2 H8 N8192), transient like
    // the dS' workspace; causal leaves the j > mb tiles unwritten AND unread
    // (no zeroing needed).  The 2-half split (vs D3's [BH, nbn, N]) trades
    // 64 MB of transient workspace for the per-tile cross-warpgroup named
    // barrier (fp11_delta.h header).
    // Only the head_dim-256 pass 0 writes these partials; the head_dim-128 pass 0 folds in registers (it reads and
    // writes nothing but the delta), so it gets a one-element placeholder instead of B*H*N^2/8 bytes.
    // A row-owned CTA writes numerator and mass directly for its query rows.
    // Keep the existing slab reduction for other entry points and for batches.
    bool const row_owned = cp_d256 && head_size == 256 && batch_size == 1 && mass_out != nullptr
        && seqlen_q <= 65535 * 128;
    int part_rows = seqlen_q;
    if (head_size == 256 && !row_owned && mass_out != nullptr && scratch_bytes > 0) {
        int64_t const bytes_per_row = int64_t(batch_size) * num_heads * nbn * 2 * sizeof(float) * 2;
        int64_t const fits = scratch_bytes / bytes_per_row / 64 * 64;
        part_rows = int(std::min(int64_t(seqlen_q), std::max(int64_t(64), fits)));
    }
    at::Tensor part = head_size == 256 && !row_owned ? torch::empty({int64_t(batch_size) * num_heads, nbn, 2, part_rows}, opts.dtype(at::kFloat))
                                       : torch::empty({1}, opts.dtype(at::kFloat));
    at::Tensor mass_part;
    if (mass_out != nullptr) {
        *mass_out = torch::empty_like(dlt);
        if (head_size == 256 && !row_owned) { mass_part = torch::empty_like(part); }
    }
    // Same lse*log2e prep as bwd_fp8 (identical realized fp32 values, so the
    // pass-0 exp2 consumes the very bytes pass 1 will).
    at::Tensor lse_log2 = lse;   // ## FP11-M17 LSEK: in-register multiply in pass 0 (bitwise)
    // The SingleTile schedulers never dereference the semaphore (static tile
    // maps): empty, not zeros, saves the memset launch on the matched path.
    at::Tensor tile_count_sem = torch::empty({1}, opts.dtype(at::kInt));
    at::Tensor dq_accum = torch::empty({4}, opts.dtype(at::kFloat));

    Flash_bwd_fp8_params params{};
    params.b = batch_size;
    params.h = num_heads;
    params.h_k = num_heads_k;   // ## FP11-M16: native GQA
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = seqlen_q_rounded;
    params.seqlen_k_rounded = seqlen_k;
    params.d = head_size;
    params.dv = head_size;
    params.d_rounded = head_size_rounded;
    params.dv_rounded = head_size_rounded;
    params.scale_softmax = 1.0f;   // unused by pass 0 (sm is in the Q codes)
    params.is_causal = is_causal;
    params.is_bf16 = true;
    params.q_ptr = q8.data_ptr(); params.k_ptr = k8.data_ptr(); params.v_ptr = v8.data_ptr();
    params.do_ptr = dout8.data_ptr();
    params.q_row_stride = q8.stride(1); params.q_head_stride = q8.stride(2); params.q_batch_stride = q8.stride(0);
    params.k_row_stride = k8.stride(1); params.k_head_stride = k8.stride(2); params.k_batch_stride = k8.stride(0);
    params.v_row_stride = v8.stride(1); params.v_head_stride = v8.stride(2); params.v_batch_stride = v8.stride(0);
    params.do_row_stride = dout8.stride(1); params.do_head_stride = dout8.stride(2); params.do_batch_stride = dout8.stride(0);
    params.dq_accum_ptr = dq_accum.data_ptr();
    params.softmax_lse_ptr = lse.data_ptr();
    params.softmax_lse_log2_ptr = lse_log2.data_ptr();
    // Dead-value slot: the producer bulk-copies dPsum alongside dO exactly as
    // in pass 1 (identical pipeline transaction bytes); pass 0 never reads
    // it -- it is computing delta.  Any valid (b,h,s) fp32 works.
    params.dsoftmax_sum = lse_log2.data_ptr();
    params.tile_count_semaphore = tile_count_sem.data_ptr<int>();
    params.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    params.arch = 90;
    // The shipped V4 and V6 prepasses receive no twin descriptors.
    void const* unused_twin = kt8.defined() ? kt8.data_ptr() : k8.data_ptr();
    params.qt_ptr = unused_twin; params.kt_ptr = unused_twin; params.dot_ptr = unused_twin;
    params.q8s_ptr = q8s.data_ptr<float>(); params.k8s_ptr = k8s.data_ptr<float>();
    params.v8s_ptr = v8s.data_ptr<float>(); params.do8s_ptr = do8s.data_ptr<float>();
    params.nblk_q = q8s.size(2);
    params.nblk_k = k8s.size(2);
    // Descriptor-only dummies: valid device pointers for host-side TMA
    // construction/prefetch; pass 0 issues no dS8 store and no psi publish.
    params.ds8_ptr = part.data_ptr();
    params.psi_ptr = part.data_ptr<float>();
    params.dlt_part_ptr = part.data_ptr<float>();
    params.dlt_ptr = dlt.data_ptr<float>();
    params.dlt_mass_part_ptr = mass_part.defined() ? mass_part.data_ptr<float>() : nullptr;
    params.dlt_mass_ptr = mass_out != nullptr ? mass_out->data_ptr<float>() : nullptr;
    params.dlt_query_rows = part_rows;
    params.dbg_cks_ptr = dbg_cks_ptr;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (head_size == 128) {
        if (is_causal) { run_flash_delta_fp11_d128<true>(params, stream); }   // ## Delta-Matching-128
        else { run_flash_delta_fp11_d128<false>(params, stream); }
    } else if (row_owned) {
        if (is_causal) { run_flash_delta_d256_row<true>(params, stream); }
        else { run_flash_delta_d256_row<false>(params, stream); }
    } else {
        for (int begin = 0; begin < seqlen_q; begin += part_rows) {
            params.dlt_query_begin = begin;
            if (is_causal) { run_flash_delta_fp11_d256<true>(params, stream); }
            else { run_flash_delta_fp11_d256<false>(params, stream); }
        }
    }
    return dlt;
}

at::Tensor delta_fp8(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor kt8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    bool is_causal
) {
    return delta_fp8_core(dout8, q8, k8, v8, lse, kt8, q8s, k8s, v8s, do8s,
                          is_causal, nullptr);
}

template <bool CpD256 = false>
std::tuple<at::Tensor, at::Tensor> delta_fp8_parts(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8, at::Tensor lse,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s, bool is_causal, int64_t scratch_bytes
) {
    at::Tensor mass;
    auto numerator = delta_fp8_core(dout8, q8, k8, v8, lse, at::Tensor(), q8s, k8s, v8s, do8s,
                                    is_causal, nullptr, &mass, scratch_bytes, CpD256);
    return {numerator, mass};
}

#ifdef FA3FP11_DBG
// ## FP11-M5 DBG ops (compiled ONLY into the FA3FP11_DBG=1 build; the
// shipped binary has neither the ops nor any kernel code touching the
// workspaces).  bwd_fp8_dbg additionally returns
//   rows    [BH, nbn, 2, s_q] fp32: per-(n-tile, warpgroup) partial row sums
//           of the realized dS in true (un-k8s-folded) units,
//   rowsabs [BH, nbn, 2, s_q] fp32: same partials of |dS|,
//   cks     [2, BH, nbm, nbn] int32: XOR of the P~ (plane 0) / raw dP~
//           (plane 1) fragment bits per tile (zero-initialized; untouched
//           tiles stay 0).
// delta_fp8_dbg returns (delta, cks); the shipped pass-0 kernels write no checksums, so cks stays zero.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> bwd_fp8_dbg(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor delta, at::Tensor kt8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    double softmax_scale, bool is_causal
) {
    int const b = q8.size(0), sq = q8.size(1), h = q8.size(2);
    int const sk = k8.size(1);
    int const nbm = sq / 64, nbn = sk / fp11_bwd_block_n(q8.size(3));   // pass 1's key block: 64 at d256, 128 at hd128
    auto fopts = q8.options().dtype(at::kFloat);
    // zeros (not empty): causal leaves nb > mb tiles unwritten, and zeros are
    // additive-neutral for the test's fixed-order (nb, wg) reduction.
    at::Tensor rows = torch::zeros({int64_t(b) * h, nbn, 2, sq}, fopts);
    at::Tensor rowsabs = torch::zeros({int64_t(b) * h, nbn, 2, sq}, fopts);
    at::Tensor cks = torch::zeros({2, int64_t(b) * h, nbm, nbn}, q8.options().dtype(at::kInt));
    at::Tensor qt8 = fp11_twin_pi(q8);
    at::Tensor dot8 = fp11_twin_pi(dout8);
    auto [dq, dk, dv] = bwd_fp8_core(
        dout8, q8, k8, v8, lse, delta, kt8, qt8, dot8, q8s, k8s, v8s, do8s,
        softmax_scale, is_causal,
        rows.data_ptr<float>(), rowsabs.data_ptr<float>(),
        reinterpret_cast<unsigned int*>(cks.data_ptr<int>()));
    return {dq, dk, dv, rows, rowsabs, cks};
}

std::tuple<at::Tensor, at::Tensor> delta_fp8_dbg(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor kt8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    bool is_causal
) {
    int const b = q8.size(0), sq = q8.size(1), h = q8.size(2);
    int const sk = k8.size(1);
    int const nbm = sq / 64, nbn = sk / 64;
    at::Tensor cks = torch::zeros({2, int64_t(b) * h, nbm, nbn}, q8.options().dtype(at::kInt));
    at::Tensor dlt = delta_fp8_core(
        dout8, q8, k8, v8, lse, kt8, q8s, k8s, v8s, do8s, is_causal,
        reinterpret_cast<unsigned int*>(cks.data_ptr<int>()));
    return {dlt, cks};
}

// ## DBG: bwd_fp8_dbg plus the realized dS' of the SAME launch: ds8 [BH, nbm, nbn, 64, kbn] e4m3 codes
// (kbn = 128 at hd128, 64 at d256; natural rows x keys per tile; under causal only the tiles with nb * kbn <= 64 * mb + 63
// are written, the rest is uninitialized memory) and psi [BH, nbm, nbn, 1] fp32 (0 marks a zero tile).  True units:
// dS'(i, j) = code * psi / (2^8 * k8s(j)) (pass 1 stores e4m3(2^8 * P * (dP - delta) * k8s / psi)).
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> bwd_fp8_dbg_ds(
    at::Tensor dout8, at::Tensor q8, at::Tensor k8, at::Tensor v8,
    at::Tensor lse, at::Tensor delta, at::Tensor kt8,
    at::Tensor q8s, at::Tensor k8s, at::Tensor v8s, at::Tensor do8s,
    double softmax_scale, bool is_causal
) {
    at::Tensor ds8, psi;
    g_dbg_ds8 = &ds8; g_dbg_psi = &psi;
    auto r = bwd_fp8_dbg(dout8, q8, k8, v8, lse, delta, kt8, q8s, k8s, v8s, do8s, softmax_scale, is_causal);
    g_dbg_ds8 = nullptr; g_dbg_psi = nullptr;
    return {std::get<0>(r), std::get<1>(r), std::get<2>(r), std::get<3>(r), std::get<4>(r), std::get<5>(r), ds8, psi};
}
#endif  // FA3FP11_DBG

}  // namespace

TORCH_LIBRARY(delta_matching, m) {
    m.def("fwd_fp8(Tensor q8, Tensor k8, Tensor v8, Tensor q8s, Tensor k8s, Tensor v8s,"
          " float softmax_scale, bool is_causal, Tensor? vt8=None) -> (Tensor, Tensor)");
    m.def("bwd_fp8(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse, Tensor delta,"
          " Tensor kt8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " float softmax_scale, bool is_causal) -> (Tensor, Tensor, Tensor)");
    m.def("delta_fp8(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse,"
          " Tensor kt8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " bool is_causal) -> Tensor");
    m.def("delta_fp8_parts(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse,"
          " Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s, bool is_causal, int scratch_bytes=0) -> (Tensor, Tensor)");
    m.def("delta_fp8_parts_cp_d256(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse,"
          " Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s, bool is_causal, int scratch_bytes=0) -> (Tensor, Tensor)");
    // ## FP11-M17 GT
    m.def("bwd_fp8_t(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse, Tensor delta,"
          " Tensor kt8, Tensor qt8, Tensor dot8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " float softmax_scale, bool is_causal) -> (Tensor, Tensor, Tensor)");
    m.def("bwd_fp8_panel_cp_d256(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse, Tensor delta,"
          " Tensor qt8, Tensor dot8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s, float softmax_scale,"
          " bool is_causal, int query_panel_rows, int key_panel_rows) -> (Tensor, Tensor, Tensor)");
    m.def("bwd_fp8_kv_psi(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse, Tensor delta,"
          " Tensor qt8, Tensor dot8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " float softmax_scale, bool is_causal) -> (Tensor, Tensor, Tensor)");
    m.def("bwd_fp8_tw(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse, Tensor delta,"
          " Tensor kt8, Tensor qt8, Tensor dot8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " float softmax_scale, bool is_causal, Tensor(a!) ws, Tensor(b!) dq, Tensor(c!) dk, Tensor(d!) dv) -> ()");   // ## WS
    m.def("bwd_ws_bytes(int b, int h, int s_q, int s_k, int d) -> int");   // ## WS
    m.def("bwd_fp8_g(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse, Tensor delta,"
          " Tensor kt8, Tensor qt8, Tensor dot8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " float softmax_scale, bool is_causal, Tensor dq_acc, int dq_acc_mode) -> (Tensor, Tensor)");
    m.def("bwd_fp8_bf16dp(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse, Tensor delta,"
          " Tensor kt8, Tensor qt8, Tensor dot8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " Tensor vraw, Tensor doraw, float softmax_scale, bool is_causal)"
          " -> (Tensor, Tensor, Tensor)");
    m.def("build_bf16dp() -> int");
    m.def("twin_pi(Tensor x8) -> Tensor");
    m.def("twin_vt(Tensor x8) -> Tensor");   // ## VT
    m.def("build_gt() -> int");
    m.def("build_hd128() -> int");
#ifdef FA3FP11_DBG
    m.def("bwd_fp8_dbg(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse, Tensor delta,"
          " Tensor kt8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " float softmax_scale, bool is_causal) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("delta_fp8_dbg(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse,"
          " Tensor kt8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " bool is_causal) -> (Tensor, Tensor)");
    m.def("bwd_fp8_dbg_ds(Tensor dout8, Tensor q8, Tensor k8, Tensor v8, Tensor lse, Tensor delta,"
          " Tensor kt8, Tensor q8s, Tensor k8s, Tensor v8s, Tensor do8s,"
          " float softmax_scale, bool is_causal) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
#endif
}

TORCH_LIBRARY_IMPL(delta_matching, CompositeExplicitAutograd, m) {
    m.impl("build_gt", &fp11_build_gt);
    m.impl("build_bf16dp", &fp11_build_bf16dp);
    m.impl("build_hd128", &fp11_build_hd128);
    m.impl("bwd_ws_bytes", &bwd_ws_bytes);   // ## WS
}

TORCH_LIBRARY_IMPL(delta_matching, CUDA, m) {
    m.impl("fwd_fp8", &fwd_fp8);
    m.impl("bwd_fp8", &bwd_fp8);
    m.impl("delta_fp8", &delta_fp8);
    m.impl("delta_fp8_parts", &delta_fp8_parts<false>);
    m.impl("delta_fp8_parts_cp_d256", &delta_fp8_parts<true>);
    m.impl("bwd_fp8_t", &bwd_fp8_t);
    m.impl("bwd_fp8_panel_cp_d256", &bwd_fp8_panel_cp_d256);
    m.impl("bwd_fp8_kv_psi", &bwd_fp8_kv_psi);
    m.impl("bwd_fp8_tw", &bwd_fp8_tw);   // ## WS
    m.impl("bwd_fp8_g", &bwd_fp8_g);
    m.impl("bwd_fp8_bf16dp", &bwd_fp8_bf16dp);
    m.impl("twin_pi", &fp11_twin_pi);
    m.impl("twin_vt", &fp11_twin_vt);
#ifdef FA3FP11_DBG
    m.impl("bwd_fp8_dbg", &bwd_fp8_dbg);
    m.impl("delta_fp8_dbg", &delta_fp8_dbg);
    m.impl("bwd_fp8_dbg_ds", &bwd_fp8_dbg_ds);
#endif
}
