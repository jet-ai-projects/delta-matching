# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 PithTrain Contributors
# Adapted from pithtrain/operators/ring_attention.py and cp_sequence.py at 182422e.

"""Causal zigzag ring primitives shared by the matched operator and benchmarks."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch
import torch.distributed as dist

Payload = tuple[torch.Tensor, ...]


def zigzag_spans(rank: int, size: int, seq_len: int) -> tuple[range, range]:
    """Return the front and back global sequence spans owned by this rank."""
    if size < 1 or not 0 <= rank < size or seq_len < 1 or seq_len % (2 * size):
        raise ValueError("zigzag requires a valid rank and sequence divisible by 2 * CP size")
    block = seq_len // (2 * size)
    back = 2 * size - rank - 1
    return range(rank * block, (rank + 1) * block), range(back * block, (back + 1) * block)


def zigzag_indices(rank: int, size: int, seq_len: int, device=None) -> torch.Tensor:
    front, back = zigzag_spans(rank, size, seq_len)
    return torch.cat([torch.arange(s.start, s.stop, device=device) for s in (front, back)])


@dataclass(frozen=True)
class _Ring:
    group: dist.ProcessGroup | None
    rank: int
    size: int
    dst: int
    src: int

    @classmethod
    def create(cls, group):
        if group is None:
            if not dist.is_initialized():
                return cls(None, 0, 1, 0, 0)
            group = dist.group.WORLD
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        if not 0 <= rank < size:
            raise ValueError("caller must belong to the CP group")
        dst = dist.get_global_rank(group, (rank + 1) % size)
        src = dist.get_global_rank(group, (rank - 1) % size)
        return cls(group, rank, size, dst, src)

    def post(self, payload: Payload, recv: Payload | None = None):
        if recv is None:
            recv = tuple(torch.empty_like(t) for t in payload)
        return recv, self.exchange(((self.dst, payload),), ((self.src, recv),))

    def exchange(self, sends, receives):
        ops = [dist.P2POp(dist.isend, t, peer, group=self.group) for peer, payload in sends for t in payload]
        ops += [dist.P2POp(dist.irecv, t, peer, group=self.group) for peer, payload in receives for t in payload]
        return dist.batch_isend_irecv(ops)


def _wait(work) -> None:
    for req in work:
        req.wait()


def _rotate_kv(ring: _Ring, local: Payload, *, retained_steps=(), cache_slots=None) -> Iterator[Payload]:
    """Post the next receive before compute and reuse its buffer two hops later."""
    payload = local
    empty_slot = None
    for step in range(ring.size):
        if step + 1 < ring.size:
            receive = cache_slots.get(step + 1, empty_slot) if cache_slots is not None else empty_slot
            incoming, work = ring.post(payload, receive)
        yield payload
        if step + 1 < ring.size:
            _wait(work)
            empty_slot = None if step == 0 or step in retained_steps else payload
            payload = incoming


def _step_shape(step, rank, block):
    q_start = block if step > rank else 0
    k_end = block if 0 < step <= rank else 2 * block
    return q_start, k_end, step == 0


def _steps(ring: _Ring, payloads: Iterable[Payload], block: int) -> Iterator:
    for step, payload in enumerate(payloads):
        yield step, payload, *_step_shape(step, ring.rank, block)


def combine_partial(out, lse, partial_out, partial_lse, start=0):
    """Merge a partial softmax with natural-log BHS LSE and fp32 accumulators."""
    partial_out = partial_out.float()
    if out is None:
        return partial_out, partial_lse
    cur_out, cur_lse = out[:, start:], lse[:, :, start:]
    weight = torch.sigmoid(partial_lse - cur_lse).transpose(1, 2).unsqueeze(-1)
    cur_out.lerp_(partial_out, weight)
    cur_lse.copy_(torch.logaddexp(cur_lse, partial_lse))
    return out, lse


def _wire_bytes(payload: Payload) -> int:
    return sum(t.numel() * t.element_size() for t in payload)


def _count(stats, key, value) -> None:
    if stats is not None:
        stats[key] = stats.get(key, 0) + value


def _forward(backend, state, kv, ring, block, retained_steps, cache_slots=None):
    if ring.size == 1:
        out, lse = backend.forward_step(state, kv, 0, 2 * block, True)
        return out, lse.contiguous(), ()
    out, lse = None, None
    received = []
    payloads = _rotate_kv(ring, kv, retained_steps=retained_steps, cache_slots=cache_slots)
    for step, payload, q_start, k_end, causal in _steps(ring, payloads, block):
        if cache_slots is None and step in retained_steps:
            received.append(payload)
        partial, partial_lse = backend.forward_step(state, payload, q_start, k_end, causal)
        out, lse = combine_partial(out, lse, partial, partial_lse, q_start)
    return out, lse.contiguous(), received


def _diagnose_delta(stats, numerator, denominator, matched, stale):
    # Reconstruct from the native fp32 sums in double precision so a second
    # rounding does not hide the residual left by the fp32 division.
    numerator, denominator = numerator.double(), denominator.double()
    stats["delta_row_count"] = numerator.numel()
    for name, correction in (("matched", matched), ("stale", stale)):
        residual = numerator - correction.double() * denominator
        stats[f"delta_{name}_abs_sum"] = residual.abs().sum()
        stats[f"delta_{name}_squared_sum"] = residual.square().sum()
        stats[f"delta_{name}_abs_max"] = residual.abs().amax()


def _row_slices(tensor, ring, block):
    # A back-half BHS view needs a copy for native kernels. The last rank
    # always computes on all query rows and needs only the full view.
    back = tensor[..., block:].contiguous() if ring.rank + 1 < ring.size else None
    return tensor, back


def _matched_delta(backend, state, steps, lse_rows, cache, stats, stale):
    lse = lse_rows[0]
    numerator = torch.zeros_like(lse)
    denominator = torch.zeros_like(lse)
    saved = []
    for step in steps:
        _, payload, q_start, k_end, causal = step
        if cache:
            saved.append(step)
        num, den = backend.delta_step(
            state, payload, q_start, k_end, causal, lse_rows[bool(q_start)],
        )
        numerator[:, :, q_start:] += num
        denominator[:, :, q_start:] += den
    # Each valid causal row sees at least its own position. Guard the division for
    # zero-mass FP8 underflow or a padded row in a future packed implementation.
    delta = numerator / denominator.clamp_min(torch.finfo(denominator.dtype).tiny)
    if stale is not None:
        _diagnose_delta(stats, numerator, denominator, delta, stale)
    return delta, saved


def _block_gradients(backend, state, payload, shape, lse_rows, delta_rows, *, defer_dq=False, dq_sink=None):
    q_start, k_end, causal = shape
    back = bool(q_start)
    slices = q_start, k_end, causal, lse_rows[back]
    if delta_rows is None:
        return backend.backward_step(state, payload, *slices)
    if defer_dq:
        return backend.backward_step(state, payload, *slices, delta_rows[back], defer_dq=True)
    if dq_sink is not None:
        return backend.backward_step(state, payload, *slices, delta_rows[back], dq_sink=dq_sink)
    return backend.backward_step(state, payload, *slices, delta_rows[back])


def _flat_gradient_slot(dk, dv):
    packet = dk.new_empty(dk.numel() + dv.numel(), dtype=torch.float32)
    key, value = packet.split((dk.numel(), dv.numel()))
    return (packet,), (key.view_as(dk), value.view_as(dv))


def _backward(backend, state, steps, ring, lse_rows, delta_rows, stats, *,
              defer_dq=False, final_dtypes=None, flat_grad=False, direct_dq=False):
    incoming, grad_work, recv_grad = None, None, None
    defer_dq = defer_dq and ring.size > 1
    direct_dq = direct_dq and ring.size > 1
    if direct_dq and (defer_dq or delta_rows is None):
        raise ValueError("Direct dQ accumulation requires synchronous matched backward")
    for step, payload, q_start, k_end, causal in steps:
        dq_sink = None
        if direct_dq and step:
            dq_sink = dq_back if q_start else (dq_front, dq_back)
        gradients = _block_gradients(
            backend, state, payload, (q_start, k_end, causal), lse_rows, delta_rows,
            defer_dq=defer_dq, dq_sink=dq_sink,
        )
        dq_step, dk_step, dv_step = gradients[:3]

        if ring.size == 1:
            return dq_step, dk_step, dv_step

        if step == 0:
            if direct_dq:
                block = dq_step.shape[1] // 2
                front_dtype = torch.float32 if ring.rank else torch.bfloat16
                dq_front = dq_step[:, :block].to(front_dtype, copy=True, memory_format=torch.contiguous_format)
                dq_back = dq_step[:, block:].to(torch.float32, memory_format=torch.contiguous_format)
            elif not defer_dq:
                dq = dq_step.float().contiguous()
            if flat_grad:
                grad, grad_views = _flat_gradient_slot(dk_step, dv_step)
                recv_grad, recv_views = _flat_gradient_slot(dk_step, dv_step)
                grad_views[0].copy_(dk_step)
                grad_views[1].copy_(dv_step)
            else:
                grad = (dk_step.float().contiguous(), dv_step.float().contiguous())
                grad_views = grad
            _count(stats, "backward_grad_bytes_sent", ring.size * _wire_bytes(grad))
            _count(stats, "backward_grad_messages_sent", ring.size * len(grad))
        else:
            if not (defer_dq or direct_dq):
                dq[:, q_start:] += dq_step
            _wait(grad_work)
            recv_grad, grad = grad, incoming
            if flat_grad:
                grad_views, recv_views = recv_views, grad_views
            else:
                grad_views = grad
            grad_views[0][:, :k_end] += dk_step
            grad_views[1][:, :k_end] += dv_step
        if final_dtypes is not None and step == ring.size - 1:
            # This shard has made all FP32 additions and is returning to its
            # owner. Apply the same cast the owner would otherwise do.
            full_bytes = _wire_bytes(grad)
            recv_grad = tuple(buffer if buffer.dtype == dtype else None
                              for buffer, dtype in zip(recv_grad, final_dtypes, strict=True))
            incoming = None
            grad = tuple(t.to(dtype) for t, dtype in zip(grad, final_dtypes, strict=True))
            recv_grad = tuple(buffer if buffer is not None else torch.empty_like(t)
                              for t, buffer in zip(grad, recv_grad, strict=True))
            _count(stats, "backward_grad_bytes_sent", _wire_bytes(grad) - full_bytes)
        incoming, grad_work = ring.post(grad, recv_grad)
        if defer_dq:
            # dKV and dQ have independent outputs. Let the send wait on dKV
            # only, then join the dQ writer before its original-order add.
            ready = gradients[3]
            if ready is not None:
                ready.wait()
            if step == 0:
                dq = dq_step.float().contiguous()
            else:
                dq[:, q_start:] += dq_step
        # The accumulators own all of this block's contributions. Release the
        # partial outputs before allocating the next block's gradients.
        del gradients, dq_step, dk_step, dv_step, dq_sink
        if direct_dq and step and step == ring.rank:
            # The remaining zigzag hops contribute only to the back half.
            dq_front = dq_front.bfloat16()

    _wait(grad_work)
    if direct_dq:
        dq = dq_front.new_empty((dq_front.shape[0], block * 2, *dq_front.shape[2:]))
        dq[:, :block].copy_(dq_front)
        dq[:, block:].copy_(dq_back)
    return dq, *(recv_views if flat_grad else incoming)
