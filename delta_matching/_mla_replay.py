"""Slab-bounded matched SM100 gradient replay."""

import torch
import triton
import triton.language as tl

from ._mla_fa4 import query_gradient, replay_gradient
from ._mla_packet_stats import packet_statistics


_HALF_EXACT_COUNT = 2048


@triton.jit
def _convert_lse(source, result, count, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(source + offset, offset < count, other=0)
    tl.store(result + offset, tl.where(value == -float("inf"), 0.0, value * 1.4426950408889634), offset < count)


@triton.jit
def _merge_half(accum, slab, overflow, count, block: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = offset < count
    part = tl.load(slab + offset, valid, other=0).to(tl.float32)
    value = tl.load(accum + offset, valid, other=0) + part
    tl.store(accum + offset, value, valid)
    if tl.sum((valid & ~(tl.abs(part) <= 65504)).to(tl.int32), axis=0) > 0:
        tl.atomic_or(overflow, 1, sem="relaxed")


@triton.jit
def _count_selected_groups(indices, counts, queries, context, width: tl.constexpr, chunk: tl.constexpr,
                           buckets: tl.constexpr, causal: tl.constexpr, block: tl.constexpr):
    group = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    row = group // (width // 4)
    slot = tl.arange(0, 4)
    keys = tl.load(indices + group[:, None] * 4 + slot[None, :], row[:, None] < queries, other=-1)
    valid = (keys >= 0) & (keys < context)
    if causal:
        valid = valid & (keys <= (row + context - queries)[:, None])

    # Aligned selector groups contribute one count to each of their four keys.
    # Mixed groups count individually, so the bucket count bounds every key.
    first = tl.sum(tl.where(slot[None, :] == 0, keys, 0), axis=1)
    complete = ((first & 3) == 0) & (
        tl.sum((valid & (keys == first[:, None] + slot[None, :])).to(tl.int32), axis=1) == 4
    )
    count_slot = valid & ((slot[None, :] == 0) | ~complete[:, None])
    destination = (row // chunk)[:, None] * buckets + (keys >> 2)
    tl.atomic_add(counts + destination, 1, count_slot, sem="relaxed")


@triton.jit
def _mark_hot_chunks(counts, hot, buckets: tl.constexpr, limit: tl.constexpr, block: tl.constexpr):
    chunk = tl.program_id(0)
    key = tl.program_id(1) * block + tl.arange(0, block)
    n = tl.load(counts + chunk * buckets + key, key < buckets, other=0)
    if tl.max(n, axis=0) > limit:
        tl.atomic_or(hot + chunk, 1, sem="relaxed")


def _hot_chunks(indices, context, chunk, causal):
    queries, width = indices.shape[1:]
    n_chunks = triton.cdiv(queries, chunk)
    if min(chunk, queries) * width <= _HALF_EXACT_COUNT:
        return [False] * n_chunks
    buckets = triton.cdiv(context, 4)
    counts = torch.zeros((n_chunks, buckets), device=indices.device, dtype=torch.int32)
    flags = torch.zeros(n_chunks, device=indices.device, dtype=torch.int32)
    _count_selected_groups[(triton.cdiv(indices.numel() // 4, 256),)](
        indices, counts, queries, context, width, chunk, buckets, causal, 256,
    )
    _mark_hot_chunks[(n_chunks, triton.cdiv(buckets, 2048))](counts, flags, buckets, _HALF_EXACT_COUNT, 2048)
    return flags.tolist()


@triton.jit
def _pack_gradient(q_codes, upstream, q_scale, grad_scale, q_bf16, packet, count, block: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    valid = index < count
    q_bytes = tl.load(q_codes.to(tl.pointer_type(tl.uint8)) + index, valid, other=0)
    q = q_bytes.to(tl.float8e4nv, bitcast=True)
    raw = tl.load(upstream + index, valid, other=0).to(tl.float32)
    scaled = tl.div_rn(raw, tl.load(grad_scale))
    grad = tl.clamp(scaled, -448., 448., propagate_nan=tl.PropagateNan.ALL).to(tl.float8e4nv)
    tl.store(q_bf16 + index, q.to(tl.float32) * tl.load(q_scale), valid)

    # Per query, put the 32-head halves of dO and Q in MMA operand order.
    query = index // (64 * 512)
    head_half = (index // (32 * 512)) % 2
    head_channel = index % (32 * 512)
    packet_index = query * (128 * 512) + head_half * (64 * 512) + head_channel
    packet = packet.to(tl.pointer_type(tl.uint8))
    tl.store(packet + packet_index, grad.to(tl.uint8, bitcast=True), valid)
    tl.store(packet + packet_index + 32 * 512, q_bytes, valid)


def _replay_slabs(q8, c8, qs, cs, dout, gs, replay_scale, indices, lse, lse_log2, scale, causal,
                  ds, dq, dc, half, overflow, hot, *, gain):
    count, context = q8.size(1), c8.size(1)
    chunk = ds.size(1)
    scales = qs, cs, replay_scale
    weights = torch.stack(((qs * cs).reshape(()), (replay_scale * cs).reshape(()), replay_scale.reshape(())))
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        extent = min(context, context - count + end) if causal else context
        rows = slice(start, end)
        if extent <= 0:
            if dq is not None:
                dq[:, rows].zero_()
            continue

        q = q8[:, rows]
        grad = dout[:, rows]
        q_bf16 = torch.empty_like(grad)
        packet = q.new_empty((1, end - start, 128, 512))
        _pack_gradient[(triton.cdiv(grad.numel(), 16384),)](
            q, grad, qs, gs, q_bf16, packet, grad.numel(), 16384, num_warps=8,
        )
        selected = indices[:, rows]
        c = c8[:, :extent]
        delta, ds_scale = packet_statistics(packet, c, scales, selected, lse[:, rows], scale=scale, causal=causal)
        packed = half is not None and not hot[start // chunk]
        acc = half[:, :extent].zero_() if packed else dc[:, :extent]
        ds8 = ds[:, :end - start]
        replay_gradient(q_bf16, q, c, packet, selected, acc, ds8, delta, ds_scale, lse_log2[:, rows],
                        weights, scale, causal, packed)
        del q_bf16, packet
        if packed:
            elements = acc.numel()
            _merge_half[(triton.cdiv(elements, 2048),)](dc, acc, overflow, elements, 2048)
        if dq is not None:
            query_gradient(ds8, ds_scale, c8, cs, selected, dq[:, rows], gain)


def replay(q8, c8, qs, cs, dout, gs, replay_scale, indices, lse, scale, causal, chunk, packed, *, gain):
    """Restore gain before casting dQ to BF16 and return FP32 dlatent in the replay scale."""
    dq = torch.empty_like(dout)
    dc = torch.zeros((*c8.shape[:2], 1, c8.size(-1)), dtype=torch.float32, device=c8.device)
    lse_log2 = torch.empty_like(lse)
    _convert_lse[(triton.cdiv(lse.numel(), 256),)](lse, lse_log2, lse.numel(), 256)
    work = min(chunk, q8.size(1))
    ds = q8.new_empty((1, work, q8.size(2), indices.size(-1)))
    hot = _hot_chunks(indices, c8.size(1), work, causal) if packed else None
    use_half = packed and not all(hot)
    half = torch.empty_like(dc, dtype=torch.float16) if use_half else None
    overflow = torch.zeros((), device=q8.device, dtype=torch.int32) if use_half else None
    args = q8, c8, qs, cs, dout, gs, replay_scale, indices, lse, lse_log2, scale, causal, ds
    _replay_slabs(*args, dq, dc, half, overflow, hot, gain=gain)
    if use_half and overflow.item():
        # Only the latent gradient depends on the accumulation dtype.
        _replay_slabs(*args, None, dc.zero_(), None, None, None, gain=gain)
    return dq, dc.squeeze(2)
