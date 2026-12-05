"""Query-stationary SM100 matched statistics using TMA gather and FP8 MMA."""

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, mbarrier, tcgen05_mma, tma,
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
def _load_query_half(q_desc, do_desc, query, half, bar, staging):
    mbarrier.expect(bar, 128 * 256)
    tma.async_load(q_desc, [query * 64, half * 256], bar, staging.slice(0, 64))
    tma.async_load(do_desc, [query * 64, half * 256], bar, staging.slice(64, 64))


@gluon.jit
def _delta_kernel(q_desc, c_desc, do_desc, qscale, cscale, doscale, indices, lse, delta,
                  queries: gl.constexpr, context: gl.constexpr, width: gl.constexpr,
                  block_n: gl.constexpr, scale: gl.constexpr, causal: gl.constexpr,
                  prefetch: gl.constexpr, tmem_lhs: gl.constexpr):
    query = gl.program_id(0)
    valid_span = query + context - queries if causal else context - 1
    buffers: gl.constexpr = 2 if prefetch else 1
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

    # Each half carries 256 latent channels. Hold Q and dO stationary while
    # the key tiles stream through the other operand.
    operand_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(operand_bar, count=1)
    if tmem_lhs:
        tmp = gl.allocate_shared_memory(q_desc.dtype, [128, 256], q_desc.layout)
        lhs_layout: gl.constexpr = TensorMemoryLayout([128, 256], 1)
        lhs_a = allocate_tensor_memory(q_desc.dtype, [128, 256], lhs_layout)
        lhs_b = allocate_tensor_memory(q_desc.dtype, [128, 256], lhs_layout)
        _load_query_half(q_desc, do_desc, query, 0, operand_bar, tmp)
        mbarrier.wait(operand_bar, phase=0)
        lhs_a.store(tmp.load(lhs_a.get_reg_layout()))
        gl.barrier()
        _load_query_half(q_desc, do_desc, query, 1, operand_bar, tmp)
        mbarrier.wait(operand_bar, phase=1)
        lhs_b.store(tmp.load(lhs_b.get_reg_layout()))
        tmp._keep_alive()
    else:
        lhs = gl.allocate_shared_memory(q_desc.dtype, [2, 128, 256], q_desc.layout)
        mbarrier.expect(operand_bar, 128 * 512)
        for k in gl.static_range(2):
            tma.async_load(q_desc, [query * 64, k * 256], operand_bar, lhs.index(k).slice(0, 64))
            tma.async_load(do_desc, [query * 64, k * 256], operand_bar, lhs.index(k).slice(64, 64))
        mbarrier.wait(operand_bar, phase=0)
        lhs_a = lhs.index(0)
        lhs_b = lhs.index(1)
    mbarrier.invalidate(operand_bar)

    rhs = gl.allocate_shared_memory(c_desc.dtype, [2 * buffers, block_n, 256], c_desc.layout)
    rhs_bars = gl.allocate_shared_memory(gl.int64, [buffers, 1], mbarrier.MBarrierLayout())
    mma_bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(mma_bar, count=1)
    for buffer_id in gl.static_range(buffers):
        mbarrier.init(rhs_bars.index(buffer_id), count=1)

    accum = allocate_tensor_memory(gl.float32, [128, block_n], TensorMemoryLayout([128, block_n], 1))
    mass = gl.full((64,), 0, gl.float32, layout=row_layout)
    numerator = gl.full((64,), 0, gl.float32, layout=row_layout)
    if prefetch:
        first = _stride_indices(indices, query, 0, valid_span, context, width, block_n, gather_layout)
        _gather_tile(c_desc, first, rhs_bars.index(0), rhs, 0, block_n)
    for tile in range(tiles):
        stage = tile % buffers
        physical = _stride_indices(indices, query, tile, valid_span, context, width, block_n, gather_layout)
        if not prefetch:
            _gather_tile(c_desc, physical, rhs_bars.index(stage), rhs, stage, block_n)
        mbarrier.wait(rhs_bars.index(stage), phase=(tile // buffers) & 1)
        if prefetch and tile + 1 < tiles:
            next_stage = (tile + 1) % buffers
            next_keys = _stride_indices(indices, query, tile + 1, valid_span, context, width, block_n, gather_layout)
            _gather_tile(c_desc, next_keys, rhs_bars.index(next_stage), rhs, next_stage, block_n)

        tcgen05_mma(lhs_a, rhs.index(2 * stage).permute((1, 0)), accum, use_acc=False)
        tcgen05_mma(lhs_b, rhs.index(2 * stage + 1).permute((1, 0)), accum, mbarriers=[mma_bar])
        mbarrier.wait(mma_bar, phase=tile & 1)

        fragments = gl.reshape(accum.load(), (2, 64, block_n))
        fragments = gl.convert_layout(gl.permute(fragments, (1, 2, 0)), split_layout)
        logits, dp = gl.split(fragments)
        valid = gl.convert_layout(physical >= 0, col_layout)[None, :] & (log_sum[:, None] != -float("inf"))
        p = gl.exp2(gl.where(valid, gl.fma(logits, score_scale, -log_sum[:, None]), -float("inf")))
        derivative = gl.where(valid, dp * grad_scale, 0)
        mass += gl.sum(p, axis=1)
        numerator += gl.sum(p * derivative, axis=1)

    gl.store(delta + row_ptr, numerator / gl.where(mass > 0, mass, 1))
    for buffer_id in gl.static_range(buffers):
        mbarrier.invalidate(rhs_bars.index(buffer_id))
    mbarrier.invalidate(mma_bar)


def tma_sparse_delta(q, latent, dout, scales, indices, lse, *, softmax_scale=1 / 16,
                     causal=True, block_n=128, num_warps=8, prefetch=False, tmem_lhs=False):
    """Reuse the FP8 score/gradient operands across all sparse tiles of each query."""
    queries, context, width = q.size(1), latent.size(1), indices.size(-1)
    if not (q.shape == dout.shape == (1, queries, 64, 512) and latent.shape == (1, context, 512)
            and indices.shape == (1, queries, width) and lse.shape == (1, queries, 64)):
        raise ValueError("expected the B1/H64/R512 sparse MLA geometry")
    if not all(x.is_cuda and x.device == q.device and x.is_contiguous()
               for x in (q, latent, dout, indices, lse, *scales)):
        raise ValueError("all sparse MLA statistics tensors must be contiguous on one CUDA device")
    if any(x.dtype != torch.float8_e4m3fn for x in (q, latent, dout)):
        raise TypeError("expected E4M3 Q, latent and dO codes")
    if block_n not in (32, 64, 128):
        raise ValueError("expected a 32-, 64-, or 128-key SM100 tile")
    lhs_layout = gl.NVMMASharedLayout.get_default_for([128, 256], gl.float8e4nv)
    rhs_layout = gl.NVMMASharedLayout.get_default_for([block_n, 256], gl.float8e4nv)
    q_desc = TensorDescriptor.from_tensor(q.reshape(-1, 512), [64, 256], lhs_layout)
    do_desc = TensorDescriptor.from_tensor(dout.reshape(-1, 512), [64, 256], lhs_layout)
    c_desc = TensorDescriptor.from_tensor(latent.reshape(context, 512), [1, 256], rhs_layout)
    delta = torch.empty_like(lse)
    _delta_kernel[(queries,)](q_desc, c_desc, do_desc, *scales, indices, lse, delta, queries, context, width,
                             block_n, softmax_scale, causal, prefetch, tmem_lhs, num_warps=num_warps)
    return delta
