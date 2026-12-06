"""Matched statistics for interleaved FP8 MLA query and gradient packets."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    mbarrier,
    tcgen05_mma,
    tma,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


@gluon.jit
def _stride_indices(indices, query, tile, valid_span, context: gl.constexpr, width: gl.constexpr,
                    block_n: gl.constexpr, gather_layout: gl.constexpr):
    slot = tile * block_n + gl.arange(0, block_n, layout=gather_layout)
    physical = gl.load(indices + query.to(gl.int64) * width + slot, slot < width, other=-1)
    valid = (physical >= 0) & (physical < context) & (physical <= valid_span)
    return gl.where(valid, physical, -1)


@gluon.jit
def _gather_tile(c_desc, physical, bar, tile, stage, block_n: gl.constexpr):
    mbarrier.expect(bar, 2 * block_n * 256)
    for k in gl.static_range(2):
        tma.async_gather(c_desc, physical, k * 256, bar, tile.index(2 * stage + k))


@gluon.jit
def _load_packet_half(qg_desc, query, half, bar, staging):
    mbarrier.expect(bar, 128 * 256)
    tma.async_load(qg_desc, [query * 128, half * 256], bar, staging)


@gluon.jit
def _packet_stats_kernel(
    qg_desc, c_desc, qscale, cscale, doscale, indices, lse, delta, ds_scale,
    queries: gl.constexpr, context: gl.constexpr, width: gl.constexpr,
    scale: gl.constexpr, causal: gl.constexpr,
):
    query = gl.program_id(0)
    valid_span = query + context - queries if causal else context - 1
    block_n: gl.constexpr = 128
    tiles: gl.constexpr = (width + block_n - 1) // block_n
    gather_layout: gl.constexpr = gl.SliceLayout(
        0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]),
    )
    split_layout: gl.constexpr = gl.BlockedLayout([1, 1, 2], [4, 8, 1], [gl.num_warps(), 1, 1], [2, 1, 0])
    matrix_layout: gl.constexpr = gl.SliceLayout(2, split_layout)
    row_layout: gl.constexpr = gl.SliceLayout(1, matrix_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, matrix_layout)
    head = gl.arange(0, 64, layout=row_layout)
    row_ptr = query.to(gl.int64) * 64 + head
    log_sum = gl.load(lse + row_ptr) * 1.4426950408889634
    c_scale = gl.load(cscale)
    score_scale = gl.load(qscale) * c_scale * (scale * 1.4426950408889634)
    grad_scale = gl.load(doscale) * c_scale

    # Hold the two 256-channel halves of the Q/G packet in tensor memory
    # while TMA gathers the selected latent tiles into shared memory.
    operand_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(operand_bar, count=1)
    tmp = gl.allocate_shared_memory(qg_desc.dtype, [128, 256], qg_desc.layout)
    lhs_layout: gl.constexpr = TensorMemoryLayout([128, 256], 1)
    lhs_a = allocate_tensor_memory(qg_desc.dtype, [128, 256], lhs_layout)
    lhs_b = allocate_tensor_memory(qg_desc.dtype, [128, 256], lhs_layout)
    _load_packet_half(qg_desc, query, 0, operand_bar, tmp)
    mbarrier.wait(operand_bar, phase=0)
    lhs_a.store(tmp.load(lhs_a.get_reg_layout()))
    gl.barrier()
    _load_packet_half(qg_desc, query, 1, operand_bar, tmp)
    mbarrier.wait(operand_bar, phase=1)
    lhs_b.store(tmp.load(lhs_b.get_reg_layout()))
    tmp._keep_alive()
    mbarrier.invalidate(operand_bar)

    rhs = gl.allocate_shared_memory(c_desc.dtype, [2, block_n, 256], c_desc.layout)
    rhs_bar = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout()).index(0)
    mma_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(mma_bar, count=1)
    mbarrier.init(rhs_bar, count=1)

    accum = allocate_tensor_memory(gl.float32, [128, block_n], TensorMemoryLayout([128, block_n], 1))
    mass = gl.full((64,), 0, gl.float32, layout=row_layout)
    numerator = gl.full((64,), 0, gl.float32, layout=row_layout)
    max_p = c_scale * 0.
    max_dp = c_scale * 0.
    for tile in range(tiles):
        physical = _stride_indices(indices, query, tile, valid_span, context, width, block_n, gather_layout)
        _gather_tile(c_desc, physical, rhs_bar, rhs, 0, block_n)
        mbarrier.wait(rhs_bar, phase=tile & 1)

        tcgen05_mma(lhs_a, rhs.index(0).permute((1, 0)), accum, use_acc=False)
        tcgen05_mma(lhs_b, rhs.index(1).permute((1, 0)), accum, mbarriers=[mma_bar])
        mbarrier.wait(mma_bar, phase=tile & 1)

        # The packet stores G0:32, Q0:32, G32:64, Q32:64. Split the
        # accumulator into dP and logits in logical head order.
        fragments = gl.reshape(accum.load(), (2, 2, 32, block_n))
        fragments = gl.reshape(gl.permute(fragments, (0, 2, 3, 1)), (64, block_n, 2))
        fragments = gl.convert_layout(fragments, split_layout)
        dp, logits = gl.split(fragments)
        valid = gl.convert_layout(physical >= 0, col_layout)[None, :] & (log_sum[:, None] != -float("inf"))
        p = gl.exp2(gl.where(valid, gl.fma(logits, score_scale, -log_sum[:, None]), -float("inf")))
        derivative = gl.where(valid, dp * grad_scale, 0)
        mass += gl.sum(p, axis=1)
        numerator += gl.sum(p * derivative, axis=1)
        max_p = gl.maximum(max_p, gl.max(gl.max(p, axis=1), axis=0))
        max_dp = gl.maximum(max_dp, gl.max(gl.max(gl.abs(derivative), axis=1), axis=0))

    gl.store(delta + row_ptr, numerator / gl.where(mass > 0, mass, 1))
    # The matched delta is a weighted average of dP, so |dP - delta|
    # is bounded by twice the maximum |dP| in this query.
    bound = gl.maximum(2 * max_p * max_dp * scale, 1e-20)
    gl.store(ds_scale + query, gl.exp2(gl.ceil(gl.log2(bound / 448))))
    mbarrier.invalidate(rhs_bar)
    mbarrier.invalidate(mma_bar)


def packet_statistics(qg, latent, scales, indices, lse, *, scale, causal):
    """Return the matched delta and E4M3 dS scale for each B1/H64/R512 query.

    The packet is [1, Q, 128, 512] with gradient and query codes interleaved
    in groups of 32 heads. The three scalars descale Q, latent, and dO.
    """
    if qg.ndim != 4 or qg.shape[0] != 1 or qg.shape[2:] != (128, 512) or not qg.size(1):
        raise ValueError("expected a nonempty [1, Q, 128, 512] query/gradient packet")
    if latent.ndim != 3 or latent.shape[0] != 1 or latent.shape[2] != 512 or not latent.size(1):
        raise ValueError("expected a nonempty [1, K, 512] latent tensor")
    queries, context = qg.size(1), latent.size(1)
    if indices.ndim != 3 or indices.shape[:2] != (1, queries) or lse.shape != (1, queries, 64):
        raise ValueError("expected [1, Q, width] selected indices and [1, Q, 64] LSE")
    if not indices.size(-1) or indices.dtype != torch.int32 or lse.dtype != torch.float32:
        raise ValueError("expected nonempty int32 indices and FP32 LSE")
    if qg.dtype != torch.float8_e4m3fn or latent.dtype != torch.float8_e4m3fn:
        raise TypeError("expected E4M3 packet and latent codes")
    if len(scales) != 3 or any(s.numel() != 1 or s.dtype != torch.float32 for s in scales):
        raise ValueError("expected three FP32 descales")
    if not all(x.is_cuda and x.device == qg.device and x.is_contiguous() for x in (qg, latent, indices, lse, *scales)):
        raise ValueError("expected contiguous packet statistics inputs on one CUDA device")

    layout = gl.NVMMASharedLayout.get_default_for([128, 256], gl.float8e4nv)
    qg_desc = TensorDescriptor.from_tensor(qg.reshape(-1, 512), [128, 256], layout)
    latent_desc = TensorDescriptor.from_tensor(latent.reshape(context, 512), [1, 256], layout)
    delta = torch.empty_like(lse)
    ds_scale = lse.new_empty((1, queries))
    with torch.cuda.device(qg.device):
        _packet_stats_kernel[(queries,)](
            qg_desc, latent_desc, *scales, indices, lse, delta, ds_scale,
            queries, context, indices.size(-1), scale, causal, num_warps=8,
        )
    return delta, ds_scale
