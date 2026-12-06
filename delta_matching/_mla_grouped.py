"""Joined-prefix replay for certified grouped sparse MLA on SM100."""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl

from ._mla_grouped_indices import grouped_hot_chunks
from ._mla_grouped_kernels import query_gradient, replay
from ._mla_grouped_quant import pack_gradient, propose_gradient_scales, quantize_forward, verify_gradient_scales
from ._mla_grouped_stats import grouped_packet_statistics
from ._mla_replay import _merge_half
from ._mla_sm100 import _forward


def default_chunk(queries):
    if queries <= 32768:
        return 8192
    if queries <= 65536:
        return 15360
    return 12288


def _slab_bounds(queries, chunk):
    bounds = [0, min(queries, chunk, 4096)]
    while bounds[-1] < queries:
        start = bounds[-1]
        limit = (start if start < 4096 else start * 6 // 5) // 128 * 128
        bounds.append(min(queries, start + min(chunk, max(128, limit))))
    return tuple(bounds)


@triton.jit
def _merge_banks(dc, source, overflow, count, block: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = offset < count
    key, channel = offset // 512, offset % 512
    bank = key * 1024 + channel
    a = tl.load(source + bank, valid, other=0.).to(tl.float32)
    b = tl.load(source + bank + 512, valid, other=0.).to(tl.float32)
    old = tl.load(dc + offset, valid, other=0.)
    tl.store(dc + offset, old + (a + b), valid)
    if tl.sum((valid & ~((tl.abs(a) <= 65504.) & (tl.abs(b) <= 65504.))).to(tl.int32), 0) > 0:
        tl.atomic_or(overflow, 1, sem="relaxed")


def _run_slabs(q8, c8, qs, cs, upstream, selected, lse, lse2, scale, bounds, workspace,
               gs, replay_scale, gain, dc, *, dq=None, half=None, hot=None, overflow=None, maxima=None):
    scales = qs, cs, replay_scale
    weights = torch.stack(((qs * cs).reshape(()), (replay_scale * cs).reshape(()),
                           replay_scale.reshape(()), qs.reshape(())))
    primary = torch.cuda.current_stream(q8.device)
    worker = torch.cuda.Stream(device=q8.device) if dq is not None else None
    finished = None

    def finish(rows, extent, codes, ds_scale, indices, scores, accumulator, packed, banks):
        if dq is not None:
            query_gradient(scores, ds_scale, codes, cs, indices, dq[:, rows], gain)
        if packed:
            count = extent * c8.size(-1)
            merge = _merge_banks if banks == 2 else _merge_half
            merge[(triton.cdiv(count, 2048),)](dc, accumulator, overflow, count, 2048)

    for slab, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        rows = slice(start, end)
        codes = c8[:, :end]
        q = q8[:, rows]
        grad = upstream[:, rows]
        packet, indices = pack_gradient(q, grad, gs, selected[:, rows], lse[:, rows], lse2[:, rows],
                                        None if maxima is None else maxima[rows])
        delta, ds_scale = grouped_packet_statistics(packet, codes, scales, indices, lse[:, rows], scale)
        if finished is not None:
            primary.wait_event(finished)
        packed = half is not None and not hot[slab]
        banks = 2 if packed and slab == 0 else 1
        if banks == 2:
            accumulator = half.new_zeros((1, end * banks, 1, c8.size(-1)))
        elif packed:
            accumulator = half[:, :end].zero_()
        else:
            accumulator = dc[:, :end]
        scores = workspace[:, :end - start]
        replay(grad, q, codes, packet, indices, accumulator, scores, delta, ds_scale, lse2[:, rows],
               weights, scale, packed, banks)
        del packet

        args = rows, end, codes, ds_scale, indices, scores, accumulator, packed, banks
        if worker is None:
            finish(*args)
        else:
            worker.wait_event(primary.record_event())
            for tensor in (codes, ds_scale, indices, scores, accumulator, dc, cs, dq, overflow, gain):
                if tensor is not None:
                    tensor.record_stream(worker)
            with torch.cuda.stream(worker):
                finish(*args)
                finished = worker.record_event()
    if finished is not None:
        primary.wait_event(finished)


class GroupedSparseMLA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, latent, selected, physical, scale, chunk, packed):
        with torch.cuda.device(q.device):
            q8, qs = quantize_forward(q.contiguous())
            c8, cs = quantize_forward(latent.contiguous())
            out, lse = _forward(q8, c8, physical, qs, cs, scale, causal=True)
        ctx.save_for_backward(q8, c8, qs, cs, selected, lse)
        ctx.options = scale, chunk, packed
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dout):
        q8, c8, qs, cs, selected, lse = ctx.saved_tensors
        scale, chunk, packed = ctx.options
        with torch.cuda.device(q8.device):
            dout = dout.contiguous()
            if dout.data_ptr() % 16:
                # Replay uses the BF16 tensor as a dtype and layout placeholder.
                dout = dout.clone()
            lse = lse.contiguous()
            lse2 = torch.empty_like(lse)
            bounds = _slab_bounds(q8.size(1), chunk)
            workspace = q8.new_empty((1, min(chunk, q8.size(1)), q8.size(2), 2176))
            dq = torch.empty_like(dout)
            dc = torch.zeros((*c8.shape[:2], 1, c8.size(-1)), device=c8.device, dtype=torch.float32)
            gs, replay_scale, gain, maxima, status = propose_gradient_scales(dout)
            hot = grouped_hot_chunks(selected, bounds) if packed else None
            half = torch.empty_like(dc, dtype=torch.float16) if packed and not all(hot) else None
            overflow = torch.zeros((), device=q8.device, dtype=torch.int32)

            def run(**options):
                _run_slabs(q8, c8, qs, cs, dout, selected, lse, lse2, scale, bounds, workspace,
                           gs, replay_scale, gain, dc, **options)

            run(dq=dq, half=half, hot=hot, overflow=overflow, maxima=maxima)
            flags, multiplier = verify_gradient_scales(maxima, gs, replay_scale, gain, overflow, status)
            packed_failed = bool(flags & 2)
            if flags & 1:
                # The scale check updates all three device scalars after the
                # worker joins. Rebuild both gradients with the exact scale.
                dc.zero_()
                overflow.zero_()
                run(dq=dq, half=half, hot=hot, overflow=overflow)
                packed_failed = half is not None and bool(overflow.item())
            if packed_failed:
                dc.zero_()
                run()
            if multiplier != 1.:
                dc.mul_(multiplier)
            return dq, dc.squeeze(2).to(torch.bfloat16), None, None, None, None, None
