"""Balance the two GQA head groups of the long-context SM90 CP4 ring."""

from dataclasses import replace

import torch

from ._cp_ring import _block_gradients, _rotate_kv, _step_shape, _wait, combine_partial


_CHUNK_ROWS = 16_384
_HEADS = (slice(0, 12), slice(12, 24))
_KV_HEADS = (slice(0, 2), slice(2, 4))


def _rank(ring, role):
    return (ring.rank - role) % ring.size


def _query(query, role):
    heads = _HEADS[role]
    return replace(query, codes=query.codes[:, :, heads], scales=query.scales[:, heads])


def _wire(wire, role):
    return tuple(field[:, _KV_HEADS[role]] for field in wire)


def _state(state, role):
    heads = _HEADS[role]
    return replace(state, query=_query(state.query, role), dout=state.dout[:, :, heads],
                   dout_scales=state.dout_scales[:, heads])


def _shift(ring, fields):
    shifted = tuple(torch.empty_like(field) for field in fields)
    outbound, inbound = [], []
    for src, dst in zip(fields, shifted, strict=True):
        mid = src.shape[1] // 2
        dst[:, :mid].copy_(src[:, :mid])
        send, recv = src[:, mid:], dst[:, mid:]
        if send.dtype == torch.float8_e4m3fn:
            send, recv = send.view(torch.uint8), recv.view(torch.uint8)
        outbound.append(send)
        inbound.append(recv)
    _wait(ring.exchange(((ring.dst, tuple(outbound)),), ((ring.src, tuple(inbound)),)))
    return shifted


def _restore_output(ring, local, shifted):
    out = local.new_empty((*local.shape[:2], 24, local.shape[3]), dtype=torch.bfloat16)
    shape = (1, _CHUNK_ROWS, 12, local.shape[3])
    send, recv = (out.new_empty(shape) for _ in range(2))
    for start in range(0, local.shape[1], _CHUNK_ROWS):
        stop = min(start + _CHUNK_ROWS, local.shape[1])
        outbound, inbound = send[:, :stop - start], recv[:, :stop - start]
        outbound.copy_(shifted[:, start:stop])
        _wait(ring.exchange(((ring.src, (outbound,)),), ((ring.dst, (inbound,)),)))
        out[:, start:stop, :12].copy_(local[:, start:stop])
        out[:, start:stop, 12:].copy_(inbound)
    return out


def forward(backend, query, wire, ring):
    codes, scales, *wire = _shift(ring, (query.codes.transpose(1, 2), query.scales, *wire))
    query = replace(query, codes=codes.transpose(1, 2), scales=scales)
    wire = tuple(wire)
    queries = tuple(_query(query, role) for role in range(2))
    parts = [(None, None), (None, None)]
    block = codes.shape[2] // 2
    for step, payload in enumerate(_rotate_kv(ring, wire)):
        shapes = tuple(_step_shape(step, _rank(ring, role), block) for role in range(2))
        if shapes[0] == shapes[1]:
            out, lse = backend.forward_step(query, payload, *shapes[0])
            leaves = tuple((out[:, :, heads], lse[:, heads]) for heads in _HEADS)
            del out, lse
        else:
            leaves = tuple(backend.forward_step(queries[role], _wire(payload, role), *shapes[role])
                           for role in range(2))
        for role, (out, lse) in enumerate(leaves):
            parts[role] = combine_partial(*parts[role], out, lse, shapes[role][0])
        del leaves, out, lse
    del payload
    out = _restore_output(ring, parts[0][0], parts[1][0])
    lse = torch.cat((parts[0][1], parts[1][1]), dim=1).contiguous()
    return out, lse, query, wire


def _rows(tensor, block):
    return tuple((tensor[:, heads], tensor[:, heads, block:].contiguous()) for heads in _HEADS)


def _delta(backend, state, states, wire, lse, rows, ring, block):
    numerator, mass = torch.zeros_like(lse), torch.zeros_like(lse)
    back = lse[..., block:].contiguous()
    for step, payload in enumerate(_rotate_kv(ring, wire)):
        shapes = tuple(_step_shape(step, _rank(ring, role), block) for role in range(2))
        if shapes[0] == shapes[1]:
            start = shapes[0][0]
            num, den = backend.delta_step(state, payload, *shapes[0], back if start else lse)
            numerator[..., start:].add_(num)
            mass[..., start:].add_(den)
            del num, den
        else:
            for role, heads in enumerate(_HEADS):
                start = shapes[role][0]
                num, den = backend.delta_step(states[role], _wire(payload, role), *shapes[role], rows[role][bool(start)])
                numerator[:, heads, start:].add_(num)
                mass[:, heads, start:].add_(den)
                del num, den
    return numerator / mass.clamp_min(torch.finfo(mass.dtype).tiny)


def _restore_query_gradient(ring, shifted):
    converted = tuple(t.to(torch.bfloat16, memory_format=torch.contiguous_format) for t in shifted)
    device = converted[0].device
    endpoint = torch.cuda.Stream(device=device)
    endpoint.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(endpoint):
        for tensor in converted:
            tensor.record_stream(endpoint)
        slots = tuple(converted[0].new_empty((1, _CHUNK_ROWS, *converted[0].shape[2:])) for _ in range(2))
        pending = [None, None]
        index = 0
        for tensor in converted:
            for start in range(0, tensor.shape[1], _CHUNK_ROWS):
                slot = index % len(slots)
                if pending[slot] is not None:
                    previous, incoming, work = pending[slot]
                    _wait(work)
                    previous.copy_(incoming)
                send = tensor[:, start:start + _CHUNK_ROWS]
                recv = slots[slot][:, :send.shape[1]]
                work = ring.exchange(((ring.src, (send,)),), ((ring.dst, (recv,)),))
                pending[slot] = send, recv, work
                index += 1
        for send, recv, work in pending:
            _wait(work)
            send.copy_(recv)
        return converted, endpoint.record_event()


def _gradients(backend, states, wire, rows, delta, ring, block):
    fronts, backs = [None, None], [None, None]
    for step, payload in enumerate(_rotate_kv(ring, wire)):
        if step:
            grad, recv = incoming, grad
        last = step == ring.size - 1
        order = (1, 0) if last else (0, 1)
        for role in order:
            shape = _step_shape(step, _rank(ring, role), block)
            start, keys, _ = shape
            sink = None if not step else backs[role] if start else (fronts[role], backs[role])
            dq, dk, dv = _block_gradients(backend, states[role], _wire(payload, role), shape,
                                         rows[role], delta[role], dq_sink=sink)
            if not step:
                fronts[role] = dq[:, :block].to(torch.float32, memory_format=torch.contiguous_format)
                backs[role] = dq[:, block:].to(torch.float32, memory_format=torch.contiguous_format)
                if role == 0:
                    grad = tuple(leaf.new_empty((2, *leaf.shape), dtype=torch.float32) for leaf in (dk, dv))
                    recv = tuple(torch.empty_like(t) for t in grad)
                for total, leaf in zip(grad, (dk, dv), strict=True):
                    total[role].copy_(leaf)
            else:
                if role == order[0]:
                    _wait(work)
                for total, leaf in zip(grad, (dk, dv), strict=True):
                    total[role, :, :keys].add_(leaf)
            if step == _rank(ring, role):
                fronts[role] = fronts[role].bfloat16()
            del dq, dk, dv, sink
            if last and role == 1:
                restored, ready = _restore_query_gradient(ring, (fronts[1], backs[1]))
                fronts[1] = backs[1] = None
        if last:
            # The shifted group's completed dKV is already on its original owner.
            send, target = tuple(t[0] for t in grad), tuple(t[0] for t in recv)
            shifted = tuple(t[1] for t in grad)
        else:
            send, target = grad, recv
        incoming, work = ring.post(send, target)
    _wait(work)
    del payload
    torch.cuda.current_stream(backs[0].device).wait_event(ready)
    dq = fronts[0].new_empty((1, 2 * block, 24, fronts[0].shape[-1]))
    dq[:, :block, :12].copy_(fronts[0])
    dq[:, block:, :12].copy_(backs[0])
    dq[:, :block, 12:].copy_(restored[0])
    dq[:, block:, 12:].copy_(restored[1])
    grads = []
    for local, moved in zip(incoming, shifted, strict=True):
        result = local.new_empty((*local.shape[:2], 4, local.shape[-1]), dtype=torch.bfloat16)
        result[:, :, :2].copy_(local)
        result[:, :, 2:].copy_(moved)
        grads.append(result)
    return dq, *grads


def backward(backend, state, wire, lse, ring):
    dout, scales = _shift(ring, (state.dout.transpose(1, 2), state.dout_scales))
    state = replace(state, dout=dout.transpose(1, 2), dout_scales=scales)
    block = state.dout.shape[1] // 2
    states = tuple(_state(state, role) for role in range(2))
    rows = _rows(lse, block)
    delta = _delta(backend, state, states, wire, lse, rows, ring, block)
    return _gradients(backend, states, wire, rows, _rows(delta, block), ring, block)
