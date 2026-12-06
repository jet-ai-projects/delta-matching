"""Grouped MLA statistics with independent latent, MMA, and reduction warps."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, mbarrier, tcgen05_mma, tma,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


@gluon.jit
def _tmem_fence(operation: gl.constexpr):
    gl.inline_asm_elementwise(operation + "; mov.b32 $0, 0;", "=r", [],
                             dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _visit_count(limit, keys: gl.constexpr):
    complete = gl.minimum((limit // 4) * 4, 2048)
    prefix = (complete + keys - 1) // keys
    return complete, prefix, prefix + (limit % 4 != 0).to(gl.int32)


@gluon.jit
def _physical_keys(indices, query, tile, complete, limit, width: gl.constexpr, keys: gl.constexpr):
    gather: gl.constexpr = gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, gl.num_warps()], [1, 0]))
    groups: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [gl.num_warps(), 1], [1, 0])
    group = gl.arange(0, keys // 4, layout=gl.SliceLayout(1, groups))
    inner = gl.arange(0, 4, layout=gl.SliceLayout(0, groups))
    slot = tile * keys + group * 4
    base = gl.load(indices + query.to(gl.int64) * width + slot, slot < complete, other=-1)
    expanded = gl.where(base[:, None] >= 0, base[:, None] + inner[None, :], -1)
    expanded = gl.convert_layout(gl.reshape(expanded, (keys,)), gather)
    offset = gl.arange(0, keys, layout=gather)
    tail = gl.where(offset < limit % 4, (limit // 4) * 4 + offset, -1)
    return gl.where(tile == 2048 // keys, tail, expanded)


@gluon.jit
def _load_latent(c_desc, indices, rhs, ready, free, context: gl.constexpr, queries: gl.constexpr,
                 width: gl.constexpr, keys: gl.constexpr, stages: gl.constexpr):
    query = gl.program_id(0)
    limit = query + context - queries + 1
    complete, prefix, visits = _visit_count(limit, keys)
    for visit in range(visits):
        tile = gl.where(visit < prefix, visit, 2048 // keys)
        physical = _physical_keys(indices, query, tile, complete, limit, width, keys)
        for half in gl.static_range(2):
            iteration = 2 * visit + half
            slot = iteration % stages
            if iteration >= stages:
                mbarrier.wait(free.index(slot), ((iteration // stages) - 1) & 1)
            mbarrier.expect(ready.index(slot), keys * 256)
            tma.async_gather(c_desc, physical, half * 256, ready.index(slot), rhs.index(slot))


@gluon.jit
def _issue_scores(lhs_a, lhs_b, rhs, k_ready, k_free, accumulator, score_ready, score_free,
                  context: gl.constexpr, queries: gl.constexpr, keys: gl.constexpr, stages: gl.constexpr):
    query = gl.program_id(0)
    _, _, visits = _visit_count(query + context - queries + 1, keys)
    for visit in range(visits):
        if visit:
            mbarrier.wait(score_free, (visit - 1) & 1)
            _tmem_fence("tcgen05.fence::after_thread_sync")
        start = 2 * visit
        first = start % stages
        second = (start + 1) % stages
        mbarrier.wait(k_ready.index(first), (start // stages) & 1)
        tcgen05_mma(lhs_a, rhs.index(first).permute((1, 0)), accumulator, use_acc=False,
                    mbarriers=[k_free.index(first)])
        mbarrier.wait(k_ready.index(second), ((start + 1) // stages) & 1)
        tcgen05_mma(lhs_b, rhs.index(second).permute((1, 0)), accumulator,
                    mbarriers=[k_free.index(second), score_ready])


@gluon.jit
def _combine(a_mass, a_num, a_p, a_dp, b_mass, b_num, b_p, b_dp):
    return a_mass + b_mass, a_num + b_num, gl.maximum(a_p, b_p), gl.maximum(a_dp, b_dp)


@gluon.jit
def _consume_scores(qscale, cscale, gscale, lse, delta, ds_scale, accumulator, ready, free,
                    context: gl.constexpr, queries: gl.constexpr, width: gl.constexpr,
                    keys: gl.constexpr, scale: gl.constexpr):
    query = gl.program_id(0)
    limit = query + context - queries + 1
    complete, prefix, visits = _visit_count(limit, keys)
    split: gl.constexpr = gl.BlockedLayout([1, 1, 2], [4, 8, 1], [gl.num_warps(), 1, 1], [2, 1, 0])
    matrix: gl.constexpr = gl.SliceLayout(2, split)
    row: gl.constexpr = gl.SliceLayout(1, matrix)
    col: gl.constexpr = gl.SliceLayout(0, matrix)
    local: gl.constexpr = gl.BlockedLayout([1, 1, 1], [4, 1, 8], [gl.num_warps(), 1, 1], [2, 1, 0])
    partial: gl.constexpr = gl.SliceLayout(1, local)
    row_ptr = query.to(gl.int64) * 64 + gl.arange(0, 64, layout=row)
    log2e: gl.constexpr = 1.4426950408889634
    log_sum = gl.load(lse + row_ptr) * log2e
    cs = gl.load(cscale)
    score_scale = gl.load(qscale) * cs * (scale * log2e)
    grad_scale = gl.load(gscale) * cs
    mass = gl.full((64, 8), 0., gl.float32, layout=partial)
    numerator = gl.full((64, 8), 0., gl.float32, layout=partial)
    max_p = gl.full((64, 8), 0., gl.float32, layout=partial)
    max_dp = gl.full((64, 8), 0., gl.float32, layout=partial)
    for visit in range(visits):
        mbarrier.wait(ready, visit & 1)
        _tmem_fence("tcgen05.fence::after_thread_sync")
        data = accumulator.load()
        # The next MMA can reuse tensor memory after this warp group loads it.
        _tmem_fence("tcgen05.fence::before_thread_sync")
        gl.barrier()
        _tmem_fence("tcgen05.fence::after_thread_sync")
        mbarrier.arrive(free, count=1)
        fragments = gl.reshape(data, (2, 2, 32, keys))
        fragments = gl.reshape(gl.permute(fragments, (0, 2, 3, 1)), (64, keys, 2))
        dp, logits = gl.split(gl.convert_layout(fragments, split))
        tile = gl.where(visit < prefix, visit, 2048 // keys)
        slots = tile * keys + gl.arange(0, keys, layout=col)
        live = (slots < complete) | ((slots >= 2048) & (slots < 2048 + limit % 4))
        valid = live[None, :] & (log_sum[:, None] != -float("inf"))
        p = gl.exp2(gl.where(valid, gl.fma(logits, score_scale, -log_sum[:, None]), -float("inf")))
        d = gl.where(valid, dp * grad_scale, 0.)
        p_lanes = gl.convert_layout(gl.reshape(p, (64, keys // 8, 8)), local)
        mass += gl.sum(p_lanes, axis=1)
        max_p = gl.maximum(max_p, gl.max(p_lanes, axis=1))
        d_lanes = gl.convert_layout(gl.reshape(d, (64, keys // 8, 8)), local)
        numerator += gl.sum(p_lanes * d_lanes, axis=1)
        max_dp = gl.maximum(max_dp, gl.max(gl.abs(d_lanes), axis=1))
    mass, numerator, max_p, max_dp = gl.reduce((mass, numerator, max_p, max_dp), 1, _combine)
    mass, numerator = gl.convert_layout(mass, row), gl.convert_layout(numerator, row)
    gl.store(delta + row_ptr, numerator / gl.where(mass > 0, mass, 1))
    bound = gl.maximum(2 * gl.max(max_p, axis=0) * gl.max(max_dp, axis=0) * scale, 1e-20)
    gl.store(ds_scale + query, gl.exp2(gl.ceil(gl.log2(bound / 448))))


@gluon.jit
def _statistics(qg_desc, c_desc, qscale, cscale, gscale, indices, lse, delta, ds_scale,
                queries: gl.constexpr, context: gl.constexpr, width: gl.constexpr, keys: gl.constexpr,
                scale: gl.constexpr, stages: gl.constexpr,
                load_warps: gl.constexpr, load_registers: gl.constexpr):
    query = gl.program_id(0)
    lhs_layout: gl.constexpr = TensorMemoryLayout([128, 256], 1)
    lhs_a = allocate_tensor_memory(qg_desc.dtype, [128, 256], lhs_layout)
    lhs_b = allocate_tensor_memory(qg_desc.dtype, [128, 256], lhs_layout)
    staging = gl.allocate_shared_memory(qg_desc.dtype, [128, 256], qg_desc.layout)
    operand = mbarrier.allocate_mbarrier()
    mbarrier.init(operand, count=1)
    mbarrier.expect(operand, 128 * 256)
    tma.async_load(qg_desc, [query * 128, 0], operand, staging)
    mbarrier.wait(operand, phase=0)
    lhs_a.store(staging.load(lhs_a.get_reg_layout()))
    gl.barrier()
    mbarrier.expect(operand, 128 * 256)
    tma.async_load(qg_desc, [query * 128, 256], operand, staging)
    mbarrier.wait(operand, phase=1)
    lhs_b.store(staging.load(lhs_b.get_reg_layout()))
    mbarrier.invalidate(operand)
    staging._keep_alive()

    rhs = gl.allocate_shared_memory(c_desc.dtype, [stages, keys, 256], c_desc.layout)
    k_ready = mbarrier.allocate_mbarrier(batch=stages)
    k_free = mbarrier.allocate_mbarrier(batch=stages)
    score_ready = mbarrier.allocate_mbarrier()
    score_free = mbarrier.allocate_mbarrier()
    for i in gl.static_range(stages):
        mbarrier.init(k_ready.index(i), count=1)
        mbarrier.init(k_free.index(i), count=1)
    mbarrier.init(score_ready, count=1)
    mbarrier.init(score_free, count=1)
    accumulator = allocate_tensor_memory(gl.float32, [128, keys], TensorMemoryLayout([128, keys], 1))
    gl.warp_specialize([
        (_consume_scores, (qscale, cscale, gscale, lse, delta, ds_scale, accumulator,
                          score_ready, score_free, context, queries, width, keys, scale)),
        (_load_latent, (c_desc, indices, rhs, k_ready, k_free, context, queries, width, keys, stages)),
        (_issue_scores, (lhs_a, lhs_b, rhs, k_ready, k_free, accumulator, score_ready,
                        score_free, context, queries, keys, stages)),
    ], [load_warps, 1], [load_registers, 32])
    for i in gl.static_range(stages):
        mbarrier.invalidate(k_ready.index(i))
        mbarrier.invalidate(k_free.index(i))
    mbarrier.invalidate(score_ready)
    mbarrier.invalidate(score_free)


def grouped_packet_statistics(packet, latent, scales, indices, lse, scale):
    """Compute matched delta and dS scales for a certified grouped causal slab."""
    queries, keys = packet.size(1), latent.size(1)
    left_layout = gl.NVMMASharedLayout.get_default_for([128, 256], gl.float8e4nv)
    right_layout = gl.NVMMASharedLayout.get_default_for([128, 256], gl.float8e4nv)
    left = TensorDescriptor.from_tensor(packet.reshape(-1, 512), [128, 256], left_layout)
    right = TensorDescriptor.from_tensor(latent.reshape(keys, 512), [1, 256], right_layout)
    delta = torch.empty_like(lse)
    ds_scale = lse.new_empty((1, queries))
    _statistics[(queries,)](
        left, right, *scales, indices, lse, delta, ds_scale,
        queries, keys, 2176, 128, scale, 3, 2, 88, num_warps=4, maxnreg=128,
    )
    return delta, ds_scale
