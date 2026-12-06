#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <cmath>
#include <limits>

#include "flash_bwd_fp8_params.h"
#include "operand_checks.h"
#include "panel_schedule.h"

void run_d128_two_axis_panel(Flash_bwd_fp8_params&, cudaStream_t);

namespace {

using at::Tensor;

std::tuple<Tensor, Tensor, Tensor> run(Tensor const& dout, Tensor const& q, Tensor const& k, Tensor const& v,
                                      Tensor const& lse, Tensor const& delta, Tensor const& kt,
                                      Tensor const& qt, Tensor const& dot, Tensor const& qs,
                                      Tensor const& ks, Tensor const& vs, Tensor const& dos,
                                      double scale, bool causal, int64_t query_rows, int64_t key_rows) {
    using namespace d128_panel;
    auto device = q.device();
    TORCH_CHECK(device.is_cuda(), "D128 panels need CUDA tensors");
    float const softmax_scale = static_cast<float>(scale);
    TORCH_CHECK(softmax_scale > 0 && std::isfinite(softmax_scale), "Expected a finite positive D128 scale");
    for (auto const& codes : {q, k, v, dout}) {
        TORCH_CHECK(valid_tma_rows(codes, device), "Expected aligned E4M3 operands with non-overlapping rows");
    }
    for (auto const& twin : {qt, kt, dot}) {
        TORCH_CHECK(valid_tma_twin(twin, device), "Expected aligned contiguous E4M3 twins");
    }
    for (auto const& statistics : {lse, delta, qs, ks, vs, dos}) {
        TORCH_CHECK(statistics.device() == device && statistics.scalar_type() == at::kFloat && statistics.is_contiguous(),
                    "Expected contiguous FP32 statistics on the input device");
    }
    TORCH_CHECK(aligned_16(lse) && aligned_16(delta), "Expected 16-byte-aligned D128 LSE and delta");
    for (auto const size : {q.size(0), q.size(1), q.size(2), k.size(1), k.size(2)}) {
        TORCH_CHECK(size > 0 && size <= std::numeric_limits<int>::max(), "Invalid D128 CP panel dimension");
    }
    int const batch = q.size(0), nq = q.size(1), h = q.size(2), nk = k.size(1), hk = k.size(2);
    TORCH_CHECK(batch > 0 && h > 0 && hk > 0 && nq > 0 && nk > 0 && nq % 128 == 0 && nk % 128 == 0
                && h % hk == 0 && int64_t(batch) * h <= 65535 && (!causal || nq == nk), "Invalid D128 geometry");
    TORCH_CHECK(query_rows > 0 && query_rows % (QueryBlock * ProducerWindow) == 0
                && key_rows > 0 && key_rows % (KeyBlock * ConsumerWindow) == 0,
                "D128 panels must align to 2,048 queries and 512 keys");
    TORCH_CHECK(q.size(3) == 128 && q.sizes() == dout.sizes()
                && k.sizes() == at::IntArrayRef({batch, nk, hk, 128}) && k.sizes() == v.sizes()
                && qt.sizes() == at::IntArrayRef({batch, h, 128, nq}) && qt.sizes() == dot.sizes()
                && kt.sizes() == at::IntArrayRef({batch, hk, 128, nk}), "D128 codes or twins have an invalid shape");
    TORCH_CHECK(qs.sizes() == at::IntArrayRef({batch, h, nq / 128}) && qs.sizes() == dos.sizes()
                && ks.sizes() == at::IntArrayRef({batch, hk, nk / 64}) && ks.sizes() == vs.sizes()
                && lse.sizes() == at::IntArrayRef({batch, h, nq}) && delta.sizes() == lse.sizes(),
                "Invalid D128 statistics shape");

    bool const large = nq == 524288 && query_rows == 65536 && key_rows == 32256;
    bool const small = nq == 262144 && query_rows == 32768 && key_rows == 50688;
    TORCH_CHECK(causal && batch == 1 && h == 1 && hk == 1 && (large || small),
                "Expected a supported causal D128 CP panel geometry");
    c10::cuda::CUDAGuard guard(device);
    auto const* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 9 && props->minor == 0, "D128 CP panels require SM90");
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto bf16 = q.options().dtype(at::kBFloat16);
    auto fp32 = q.options().dtype(at::kFloat);
    int const q_tiles = nq / QueryBlock, k_tiles = nk / KeyBlock;
    int const q_panel = std::min<int64_t>(q_tiles, query_rows / QueryBlock);
    int const k_panel = std::min<int64_t>(k_tiles, key_rows / KeyBlock);
    int64_t const bh = int64_t(batch) * h;
    Tensor dq = at::empty(q.sizes(), bf16);
    Tensor dk = at::empty({batch, nk, h, 128}, bf16);
    Tensor dv = at::empty_like(dk);
    auto ds = at::empty({bh, q_panel, k_panel, QueryBlock, KeyBlock}, q.options());
    auto psi = at::empty({bh, q_panel, k_panel, 1}, fp32);
    Tensor dk_saved, dv_saved, dk_max, dq_saved, dq_max;
    if (q_panel < q_tiles) {
        dk_saved = at::empty({bh, k_panel, KeyBlock, 128}, fp32);
        dv_saved = at::empty_like(dk_saved);
        dk_max = at::empty({bh, k_panel, 2}, fp32);
    }
    if (k_panel < k_tiles) {
        dq_saved = at::empty({bh, q_tiles, QueryBlock, 128}, fp32);
        dq_max = at::empty({bh, q_tiles}, fp32);
    }
    auto dq_accum_dummy = at::empty({4}, fp32);
    auto tile_count_dummy = at::empty({1}, q.options().dtype(at::kInt));

    Flash_bwd_fp8_params p{};
    p.b = batch; p.h = h; p.h_k = hk;
    p.seqlen_q = nq; p.seqlen_q_rounded = nq;
    p.seqlen_k = nk; p.seqlen_k_rounded = nk;
    p.d = 128; p.d_rounded = 128; p.dv = 128; p.dv_rounded = 128;
    p.is_causal = causal; p.is_bf16 = true; p.arch = 90;
    p.num_sm = props->multiProcessorCount;
    p.scale_softmax = softmax_scale;
    p.q_ptr = q.data_ptr(); p.q_row_stride = q.stride(1); p.q_head_stride = q.stride(2); p.q_batch_stride = q.stride(0);
    p.k_ptr = k.data_ptr(); p.k_row_stride = k.stride(1); p.k_head_stride = k.stride(2); p.k_batch_stride = k.stride(0);
    p.v_ptr = v.data_ptr(); p.v_row_stride = v.stride(1); p.v_head_stride = v.stride(2); p.v_batch_stride = v.stride(0);
    p.do_ptr = dout.data_ptr(); p.do_row_stride = dout.stride(1); p.do_head_stride = dout.stride(2); p.do_batch_stride = dout.stride(0);
    p.qt_ptr = qt.data_ptr(); p.qt_d_stride = qt.stride(2); p.qt_head_stride = qt.stride(1); p.qt_batch_stride = qt.stride(0);
    p.kt_ptr = kt.data_ptr(); p.kt_d_stride = kt.stride(2); p.kt_head_stride = kt.stride(1); p.kt_batch_stride = kt.stride(0);
    p.dot_ptr = dot.data_ptr(); p.dot_d_stride = dot.stride(2); p.dot_head_stride = dot.stride(1); p.dot_batch_stride = dot.stride(0);
    p.dq_ptr = dq.data_ptr(); p.dq_row_stride = dq.stride(1); p.dq_head_stride = dq.stride(2); p.dq_batch_stride = dq.stride(0);
    p.dk_ptr = dk.data_ptr(); p.dk_row_stride = dk.stride(1); p.dk_head_stride = dk.stride(2); p.dk_batch_stride = dk.stride(0);
    p.dv_ptr = dv.data_ptr(); p.dv_row_stride = dv.stride(1); p.dv_head_stride = dv.stride(2); p.dv_batch_stride = dv.stride(0);
    p.softmax_lse_log2_ptr = lse.data_ptr(); p.dsoftmax_sum = delta.data_ptr();
    p.q8s_ptr = qs.data_ptr<float>(); p.k8s_ptr = ks.data_ptr<float>();
    p.v8s_ptr = vs.data_ptr<float>(); p.do8s_ptr = dos.data_ptr<float>();
    p.nblk_q = nq / 128; p.nblk_k = nk / 64;
    p.ds8_ptr = ds.data_ptr(); p.psi_ptr = psi.data_ptr<float>();
    p.dq_accum_ptr = dq_accum_dummy.data_ptr(); p.tile_count_semaphore = tile_count_dummy.data_ptr<int>();
    if (dk_saved.defined()) {
        p.query_band.dk = dk_saved.data_ptr<float>();
        p.query_band.dv = dv_saved.data_ptr<float>();
        p.query_band.dk_max = dk_max.data_ptr<float>();
    }
    if (dq_saved.defined()) {
        p.query_band.dq_unscaled = dq_saved.data_ptr<float>();
        p.query_band.dq_psi_max = dq_max.data_ptr<float>();
    }
    each(q_tiles, k_tiles, q_panel, k_panel, causal, [&](Bounds const& panel) {
        p.query_band.begin = panel.query_begin;
        p.query_band.count = panel.query_count;
        p.query_band.key_begin = panel.key_begin;
        p.query_band.key_tiles = panel.key_count;
        run_d128_two_axis_panel(p, stream);
    });
    return {dq, dk, dv};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(delta_matching, module) {
    module.def("_cp_d128_panel(Tensor dout, Tensor q, Tensor k, Tensor v, Tensor lse, Tensor delta,"
               " Tensor kt, Tensor qt, Tensor dot, Tensor qs, Tensor ks, Tensor vs, Tensor dos,"
               " float scale, bool causal, int query_rows, int key_rows) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(delta_matching, CUDA, module) {
    module.impl("_cp_d128_panel", &run);
}
